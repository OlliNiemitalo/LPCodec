//! Formally verified `exec` sub-chunk encoders (`SC_MODE_RAW`, `SC_MODE_ALL_NODATA`,
//! `SC_MODE_CONSTANT`, `SC_MODE_LP`) proved to round-trip bit-for-bit against
//! `lp_decode::spec_decode_one_subchunk` with zero `assume`, `admit`, `unsafe`, or FPU in `verus!`.

use crate::bitstream::BitWriter;
#[cfg(verus_only)]
use crate::bitstream::{
    align_zero_padded_spec, bits_of, bytes_bits, finish_exact_spec, is_bits, lemma_bits_of,
    lemma_bits_of_split, lemma_bytes_bits, lemma_finish_bits_exact, lemma_pow2_eq_u64_shift,
    lemma_wbits_bits_of, wbits,
};
use crate::cascade_exec::{
    apply_ar2_forward_layer, apply_channel_forward_layer, peel_undiff_forward,
};
#[cfg(verus_only)]
use crate::cascade_proofs::{
    ar2_layer_exec_forward_spec, ar2_layer_exec_inverse_spec, channel_layer_forward_spec,
    channel_layer_inverse_spec, eq_on_valid, lemma_ar2_coefs_prefix_roundtrip,
    lemma_ar2_exec_inverse_ext_valid, lemma_ar2_exec_roundtrip, lemma_channel_layer_inverse_ext_valid,
    lemma_channel_layer_roundtrip, lemma_eq_on_valid_refl, lemma_peel_layer_inverse_ext_valid,
    lemma_peel_layer_roundtrip, lemma_peel_validity_masks_len, peel_layer_forward_spec,
    peel_layer_inverse_spec, peel_validity_masks_spec, read_ar2_coefs_spec, write_ar2_coefs_bits,
};
use crate::decoder::{
    BodyPass, Layer, MAX_CHANNEL_SLICES, PassHeader, SC_MODE_ALL_NODATA, SC_MODE_CONSTANT,
    SC_MODE_LP, SC_MODE_RAW, clone_bool_slice, make_bool_vec, reverse_layers, shape_product_checked,
    write_ar2_coefs,
};
use crate::dtype::{Dtype, NodataValue, int_raw_to_signed};
#[cfg(verus_only)]
use crate::dtype::{lemma_int_raw_signed_roundtrip, shape_prod_spec};
use crate::float_map::{
    FloatTransformMeta, canonical_nan_bits, exp_bits, mantissa_bits, soft_ieee_mul_i64,
    total_order_encode,
};
#[cfg(verus_only)]
use crate::float_map::{
    canonical_nan_bits_spec, count_invalid_before, float_inverse_at_spec,
    lemma_decimal_scale_elem_roundtrip, lemma_sign_mag_elem_roundtrip,
    lemma_tz_squeeze_elem_roundtrip,
};
use crate::framing_proof::encode_subchunk_raw_verified;
use crate::layer_entropy::{LayerEntropyChoice, write_layer_residuals};
#[cfg(verus_only)]
use crate::layer_entropy::{layer_cw_ok, lemma_layer_cw_decode, masked_layer_vals_spec};
use crate::lp_decode::{BodyPassSpec, LayerSpec, LpPreamble, LpPreambleSpec, PassHeaderSpec};
#[cfg(verus_only)]
use crate::lp_decode::{
    check_fg_subset_spec, collect_float_inverse_spec, count_false_from_spec,
    decode_corner_spec, decode_layers_loop_spec, decode_lp_corner_and_layers_spec,
    decode_lp_preamble_spec, decode_one_pass_header_spec, decode_pass_headers_loop_spec,
    headers_to_spec, invert_cascade_from_spec, invert_one_pass_spec, layers_to_spec,
    lemma_collect_float_inverse_ok, map_ar2_inv_layers_spec, map_channel_inv_layers_spec,
    merge_constant_into_spec, merge_float_bg_into_spec, opt_layer_to_spec,
    read_channel_gains_into_spec, read_n_words_into_spec, read_ulp_errs_into_spec,
    reconstruct_lp_elements_spec, reverse_layer_specs, spec_decode_one_subchunk,
    spec_decode_one_subchunk_seq, spec_decode_subchunk_lp_body,
};
use crate::mask::encode_mask;
#[cfg(verus_only)]
use crate::mask::lemma_mask_cw_decode;
use crate::order::{DimPlan, permute_u64_checked};
#[cfg(verus_only)]
use crate::order::{
    effective_shape_checked_spec, lemma_shape_prod_eq_suffix_prod,
    lemma_unpermute_permute_roundtrip, permute_u64_spec, shape_suffix_prod, unpermute_u64_spec,
};
use crate::predictor::{Ar2Coefs, COEF_SHIFT, sanitize_ar2};
#[cfg(verus_only)]
use crate::subexp::{
    in_signed_width, k_header_bits_spec, lemma_signed_subexp_prefix_roundtrip, sign_extend_spec,
    signed_subexp_bits,
};
use crate::subexp::{
    k_header_bits, sign_extend, wrap_sub, write_signed_subexp,
};
use vstd::prelude::*;

verus! {

/// Sub-chunk mask predicate isolating `±Inf` alongside `NaN` whenever `nodata == FloatNaN` on floats
/// (so `SC_MODE_ALL_NODATA`, `SC_MODE_CONSTANT`, and `SC_MODE_LP` coast through `±Inf` singularities
/// with `ZeroReset` velocity and preserve `+Inf` / `-Inf` bit-for-bit via `nan_payloads`).
pub(crate) open spec fn is_lp_masked_raw_spec(dtype: Dtype, nodata: NodataValue, raw: u64) -> bool {
    if matches!(nodata, NodataValue::FloatNaN) && dtype.is_float_spec() {
        !crate::quant::float_is_finite_spec(dtype, raw)
    } else {
        nodata.is_nodata_raw_spec(dtype, raw)
    }
}

#[inline]
fn is_lp_masked_raw(dtype: Dtype, nodata: NodataValue, raw: u64) -> (res: bool)
    ensures
        res == is_lp_masked_raw_spec(dtype, nodata, raw),
{
    if matches!(nodata, NodataValue::FloatNaN) && dtype.is_float() {
        let m = mantissa_bits(dtype);
        let exp_mask: u64 = match dtype {
            Dtype::F16 => 0x1Fu64,
            Dtype::BF16 | Dtype::F32 => 0xFFu64,
            _ => 0x7FFu64,
        };
        let exp = (raw >> m) & exp_mask;
        proof {
            assert(exp <= exp_mask) by (bit_vector) requires exp == ((raw >> m) & exp_mask);
        }
        exp == exp_mask
    } else {
        nodata.is_nodata_raw(dtype, raw)
    }
}

/// Untrusted floating-point parameter hint returned by `float_lossless_hint`.
/// Every field is validated/clamped inside verified pure-integer `verus!` code before use.
pub(crate) enum FloatLosslessHint {
    TzSqueeze {
        tz: u32,
        e_min: u32,
    },
    Decimal {
        scale_bits: u64,
        qvals: Vec<i64>,
        q_width: u32,
    },
    SignMag {
        tz: u32,
        mag_ref: u64,
    },
    TryBothTzAndSignMag {
        tz: u32,
        e_min: u32,
        sm_tz: u32,
        mag_ref: u64,
    },
}

/// Untrusted ULP-residual `k` selector hint (clamped to `< w` inside `verus!`).
#[cfg_attr(verus_only, verifier::external_body)]
fn choose_ulp_k_hint(ulp_errs: &[i64], valid: &[bool], w: u32) -> u32 {
    let mut ucounts = [0u64; 65];
    let mut i = 0;
    while i < ulp_errs.len() {
        if valid[i] {
            let d = crate::subexp::signed_bit_depth(ulp_errs[i]).min(w) as usize;
            ucounts[d] += 1;
        }
        i += 1;
    }
    crate::subexp::best_signed_subexp_k(&ucounts, w, 0).0
}

pub open spec fn default_nodata_bits_spec(dtype: Dtype, nodata: NodataValue) -> u64 {
    match nodata {
        NodataValue::Bits(b) => b,
        NodataValue::FloatNaN => canonical_nan_bits_spec(dtype),
        NodataValue::None => 0u64,
    }
}

/// Untrusted heuristic oracle wrapping `float_map::float_forward` & `SignSplitCenteredMag` screening
/// (FPU stays strictly outside `verus!`).
/// `sign_mag_mode`: `0` = disabled, `1` = `AdaptiveSignMagFast`, `2` = `AdaptiveSignMag` (exhaustive).
#[cfg_attr(verus_only, verifier::external_body)]
fn float_lossless_hint(
    raw: &[u64],
    valid: &[bool],
    dtype: Dtype,
    enable_decimal: bool,
    sign_mag_mode: u8,
) -> FloatLosslessHint {
    let need_gate = sign_mag_mode == 1;
    let (tz, e_min, gate, dec_opt) =
        crate::float_map::probe_float_lossless_meta(raw, valid, dtype, enable_decimal, need_gate);
    if let Some((scale_bits, qvals, q_width)) = dec_opt {
        return FloatLosslessHint::Decimal {
            scale_bits,
            qvals,
            q_width,
        };
    }
    if sign_mag_mode == 0 {
        return FloatLosslessHint::TzSqueeze { tz, e_min };
    }
    if sign_mag_mode >= 2 {
        let mag_ref = crate::float_map::compute_sign_mag_ref_only(raw, valid, dtype, tz);
        return FloatLosslessHint::TryBothTzAndSignMag {
            tz,
            e_min,
            sm_tz: tz,
            mag_ref,
        };
    }
    match gate {
        crate::float_map::SignMagGate::OnlyTotalOrder => {
            FloatLosslessHint::TzSqueeze { tz, e_min }
        }
        crate::float_map::SignMagGate::OnlySignMag => {
            let mag_ref = crate::float_map::compute_sign_mag_ref_only(raw, valid, dtype, tz);
            FloatLosslessHint::SignMag { tz, mag_ref }
        }
        crate::float_map::SignMagGate::TryBoth => {
            let mag_ref = crate::float_map::compute_sign_mag_ref_only(raw, valid, dtype, tz);
            FloatLosslessHint::TryBothTzAndSignMag {
                tz,
                e_min,
                sm_tz: tz,
                mag_ref,
            }
        }
    }
}

// =========================================================================
// 1. Telescoping Bit-Stream Prefix Helpers (`write_n_words`, `write_ulp_errs`)
// =========================================================================

#[verifier::opaque]
pub open spec fn words_prefix_cw_ok(cw: Seq<nat>, done: Seq<u64>, w: u32) -> bool {
    forall|bb: Seq<nat>, p: int, acc_pre: Seq<u64>, rem_after: nat|
        #![trigger read_n_words_into_spec(bb, p, acc_pre, (done.len() + rem_after) as nat, w)]
        0 <= p && p + cw.len() <= bb.len() && bb.subrange(p, p + cw.len() as int) =~= cw
        ==> read_n_words_into_spec(bb, p, acc_pre, (done.len() + rem_after) as nat, w)
            == read_n_words_into_spec(bb, p + cw.len() as int, acc_pre + done, rem_after, w)
}

proof fn lemma_words_prefix_empty(w: u32)
    ensures
        words_prefix_cw_ok(Seq::empty(), Seq::empty(), w),
{
    reveal(words_prefix_cw_ok);
    assert forall|bb: Seq<nat>, p: int, acc_pre: Seq<u64>, rem_after: nat|
        #![trigger read_n_words_into_spec(bb, p, acc_pre, (Seq::<u64>::empty().len() + rem_after) as nat, w)]
        0 <= p && p + Seq::<nat>::empty().len() <= bb.len()
        && bb.subrange(p, p + Seq::<nat>::empty().len() as int) =~= Seq::<nat>::empty()
    implies read_n_words_into_spec(bb, p, acc_pre, (Seq::<u64>::empty().len() + rem_after) as nat, w)
        == read_n_words_into_spec(bb, p + Seq::<nat>::empty().len() as int, acc_pre + Seq::<u64>::empty(), rem_after, w)
    by {
        assert(acc_pre + Seq::<u64>::empty() =~= acc_pre);
        assert((Seq::<u64>::empty().len() + rem_after) as nat == rem_after);
    };
}

proof fn lemma_u64_mod_pow2_masked(v: u64, w: u32, wm: u64)
    requires
        (w == 8 && wm == 0xFFu64)
            || (w == 16 && wm == 0xFFFFu64)
            || (w == 32 && wm == 0xFFFF_FFFFu64)
            || (w == 64 && wm == 0xFFFF_FFFF_FFFF_FFFFu64),
        (v & wm) == v,
    ensures
        ((v as nat) % vstd::arithmetic::power2::pow2(w as nat)) as u64 == v,
{
    vstd::arithmetic::power2::lemma2_to64();
    if w == 8 {
        assert(v <= 0xFFu64) by (bit_vector) requires (v & 0xFFu64) == v;
        vstd::arithmetic::div_mod::lemma_small_mod(v as nat, 256);
    } else if w == 16 {
        assert(v <= 0xFFFFu64) by (bit_vector) requires (v & 0xFFFFu64) == v;
        vstd::arithmetic::div_mod::lemma_small_mod(v as nat, 65536);
    } else if w == 32 {
        assert(v <= 0xFFFF_FFFFu64) by (bit_vector) requires (v & 0xFFFF_FFFFu64) == v;
        vstd::arithmetic::div_mod::lemma_small_mod(v as nat, 0x1_0000_0000nat);
    } else {
        vstd::arithmetic::power2::lemma_pow2_unfold(64);
        assert((v as nat) < 0x1_0000_0000_0000_0000nat);
        vstd::arithmetic::div_mod::lemma_small_mod(v as nat, 0x1_0000_0000_0000_0000nat);
    }
}

proof fn lemma_words_prefix_step(
    cw_prev: Seq<nat>,
    done_prev: Seq<u64>,
    v: u64,
    dtype: Dtype,
)
    requires
        words_prefix_cw_ok(cw_prev, done_prev, dtype.bit_width_spec()),
        (v & dtype.width_mask_spec()) == v,
    ensures
        words_prefix_cw_ok(
            cw_prev + bits_of(v as nat, dtype.bit_width_spec() as nat),
            done_prev.push(v),
            dtype.bit_width_spec(),
        ),
{
    let w = dtype.bit_width_spec();
    let step_bits = bits_of(v as nat, w as nat);
    let cw_new = cw_prev + step_bits;
    let done_new = done_prev.push(v);
    lemma_bits_of(v as nat, w as nat);
    lemma_u64_mod_pow2_masked(v, w, dtype.width_mask_spec());
    reveal(words_prefix_cw_ok);
    assert forall|bb: Seq<nat>, p: int, acc_pre: Seq<u64>, rem_after: nat|
        #![trigger read_n_words_into_spec(bb, p, acc_pre, (done_new.len() + rem_after) as nat, w)]
        0 <= p && p + cw_new.len() <= bb.len() && bb.subrange(p, p + cw_new.len() as int) =~= cw_new
    implies read_n_words_into_spec(bb, p, acc_pre, (done_new.len() + rem_after) as nat, w)
        == read_n_words_into_spec(bb, p + cw_new.len() as int, acc_pre + done_new, rem_after, w)
    by {
        assert(bb.subrange(p, p + cw_prev.len() as int) =~= cw_prev) by {
            assert(cw_new.subrange(0, cw_prev.len() as int) =~= cw_prev);
            assert(bb.subrange(p, p + cw_new.len() as int).subrange(0, cw_prev.len() as int)
                =~= bb.subrange(p, p + cw_prev.len() as int));
        };
        let rem1: nat = (1 + rem_after) as nat;
        assert((done_new.len() + rem_after) as nat == (done_prev.len() + rem1) as nat);
        assert(read_n_words_into_spec(bb, p, acc_pre, (done_prev.len() + rem1) as nat, w)
            == read_n_words_into_spec(bb, p + cw_prev.len() as int, acc_pre + done_prev, rem1, w));
        let p_mid = p + cw_prev.len() as int;
        assert(bb.subrange(p_mid, p_mid + (w as int)) =~= step_bits) by {
            assert(cw_new.subrange(cw_prev.len() as int, cw_new.len() as int) =~= step_bits);
            assert(bb.subrange(p, p + cw_new.len() as int).subrange(cw_prev.len() as int, cw_new.len() as int)
                =~= bb.subrange(p_mid, p_mid + (w as int)));
        };
        lemma_wbits_bits_of(bb, p_mid, v, w as nat);
        reveal(read_n_words_into_spec);
        assert((acc_pre + done_prev).push(v) =~= acc_pre + done_new);
    };
}

proof fn lemma_words_prefix_finish(
    bb: Seq<nat>,
    p: int,
    cw: Seq<nat>,
    words: Seq<u64>,
    w: u32,
)
    requires
        words_prefix_cw_ok(cw, words, w),
        0 <= p,
        p + cw.len() <= bb.len(),
        bb.subrange(p, p + cw.len() as int) =~= cw,
    ensures
        read_n_words_into_spec(bb, p, Seq::empty(), words.len(), w)
            == Some((words, p + cw.len() as int)),
{
    reveal(words_prefix_cw_ok);
    assert((words.len() + 0nat) as nat == words.len());
    assert(read_n_words_into_spec(bb, p, Seq::empty(), (words.len() + 0nat) as nat, w)
        == read_n_words_into_spec(bb, p + cw.len() as int, Seq::<u64>::empty() + words, 0nat, w));
    assert(Seq::<u64>::empty() + words =~= words);
    reveal(read_n_words_into_spec);
}

fn write_n_words_exec(writer: &mut BitWriter, words: &[u64], dtype: Dtype) -> (cw: Ghost<Seq<nat>>)
    requires
        old(writer).wf(),
        forall|k: int| #![trigger words@[k]] 0 <= k < words@.len() ==>
            (words@[k] & dtype.width_mask_spec()) == words@[k],
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        cw@ =~= final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int),
        words_prefix_cw_ok(cw@, words@, dtype.bit_width_spec()),
{
    let w = dtype.bit_width();
    let ghost w0 = writer.bits();
    let mut cw: Ghost<Seq<nat>> = Ghost(Seq::empty());
    proof {
        lemma_words_prefix_empty(w);
        assert(words@.subrange(0, 0) =~= Seq::empty());
        assert(writer.bits() =~= w0 + cw@);
    }
    let mut j: usize = 0;
    while j < words.len()
        invariant
            0 <= j <= words@.len(),
            w == dtype.bit_width_spec(),
            writer.wf(),
            writer.bits() =~= w0 + cw@,
            words_prefix_cw_ok(cw@, words@.subrange(0, j as int), w),
            forall|k: int| #![trigger words@[k]] 0 <= k < words@.len() ==>
                (words@[k] & dtype.width_mask_spec()) == words@[k],
        decreases words@.len() - j,
    {
        let v = words[j];
        let ghost pre_cw = cw@;
        writer.write_bits(v, w);
        proof {
            lemma_words_prefix_step(pre_cw, words@.subrange(0, j as int), v, dtype);
            assert(words@.subrange(0, j as int).push(v) =~= words@.subrange(0, (j + 1) as int));
            assert(w0 + (pre_cw + bits_of(v as nat, w as nat))
                =~= (w0 + pre_cw) + bits_of(v as nat, w as nat));
        }
        cw = Ghost(pre_cw + bits_of(v as nat, w as nat));
        j += 1;
    }
    proof {
        assert(words@.subrange(0, words@.len() as int) =~= words@);
        assert(writer.bits().subrange(0, w0.len() as int) =~= w0);
        assert(writer.bits().subrange(w0.len() as int, writer.bits().len() as int) =~= cw@);
    }
    cw
}

pub open spec fn zero_i64_seq(n: nat) -> Seq<i64> {
    Seq::new(n, |_i: int| 0i64)
}

#[verifier::opaque]
pub open spec fn is_bits_opaque(bb: Seq<nat>) -> bool {
    is_bits(bb)
}

#[verifier::opaque]
pub open spec fn ulp_prefix_cw_ok(
    cw: Seq<nat>,
    cur_at_idx: Seq<i64>,
    valid: Seq<bool>,
    k_ulp: u32,
    w: u32,
    idx: int,
) -> bool {
    forall|bb: Seq<nat>, p: int|
        #![trigger read_ulp_errs_into_spec(bb, p, zero_i64_seq(valid.len()), valid, k_ulp, w, 0)]
        is_bits(bb) && 0 <= p && p + cw.len() <= bb.len() && bb.subrange(p, p + cw.len() as int) =~= cw
        ==> read_ulp_errs_into_spec(
            bb, p, zero_i64_seq(valid.len()), valid, k_ulp, w, 0,
        ) == read_ulp_errs_into_spec(bb, p + cw.len() as int, cur_at_idx, valid, k_ulp, w, idx)
}

proof fn lemma_ulp_prefix_empty(valid: Seq<bool>, k_ulp: u32, w: u32)
    ensures
        ulp_prefix_cw_ok(
            Seq::empty(),
            zero_i64_seq(valid.len()),
            valid,
            k_ulp,
            w,
            0,
        ),
{
    reveal(ulp_prefix_cw_ok);
}

proof fn lemma_ulp_prefix_step_invalid(
    cw: Seq<nat>,
    cur: Seq<i64>,
    valid: Seq<bool>,
    k_ulp: u32,
    w: u32,
    idx: int,
)
    requires
        0 <= idx < valid.len(),
        !valid[idx],
        ulp_prefix_cw_ok(cw, cur, valid, k_ulp, w, idx),
    ensures
        ulp_prefix_cw_ok(cw, cur, valid, k_ulp, w, idx + 1),
{
    reveal(ulp_prefix_cw_ok);
    assert forall|bb: Seq<nat>, p: int|
        #![trigger read_ulp_errs_into_spec(bb, p, zero_i64_seq(valid.len()), valid, k_ulp, w, 0)]
        is_bits(bb) && 0 <= p && p + cw.len() <= bb.len() && bb.subrange(p, p + cw.len() as int) =~= cw
    implies read_ulp_errs_into_spec(bb, p, zero_i64_seq(valid.len()), valid, k_ulp, w, 0)
        == read_ulp_errs_into_spec(bb, p + cw.len() as int, cur, valid, k_ulp, w, idx + 1)
    by {
        assert(read_ulp_errs_into_spec(bb, p, zero_i64_seq(valid.len()), valid, k_ulp, w, 0)
            == read_ulp_errs_into_spec(bb, p + cw.len() as int, cur, valid, k_ulp, w, idx));
        reveal(read_ulp_errs_into_spec);
    };
}

proof fn lemma_ulp_prefix_step_valid(
    cw_prev: Seq<nat>,
    cur: Seq<i64>,
    valid: Seq<bool>,
    e: i64,
    k_ulp: u32,
    w: u32,
    idx: int,
)
    requires
        1 <= w <= 64,
        k_ulp < w,
        0 <= idx < valid.len(),
        valid[idx],
        in_signed_width(e, w),
        ulp_prefix_cw_ok(cw_prev, cur, valid, k_ulp, w, idx),
    ensures
        ulp_prefix_cw_ok(
            cw_prev + signed_subexp_bits(e, k_ulp, w),
            cur.update(idx, e),
            valid,
            k_ulp,
            w,
            idx + 1,
        ),
{
    let step = signed_subexp_bits(e, k_ulp, w);
    let cw_new = cw_prev + step;
    reveal(ulp_prefix_cw_ok);
    assert forall|bb: Seq<nat>, p: int|
        #![trigger read_ulp_errs_into_spec(bb, p, zero_i64_seq(valid.len()), valid, k_ulp, w, 0)]
        is_bits(bb) && 0 <= p && p + cw_new.len() <= bb.len()
        && bb.subrange(p, p + cw_new.len() as int) =~= cw_new
    implies read_ulp_errs_into_spec(bb, p, zero_i64_seq(valid.len()), valid, k_ulp, w, 0)
        == read_ulp_errs_into_spec(bb, p + cw_new.len() as int, cur.update(idx, e), valid, k_ulp, w, idx + 1)
    by {
        assert(bb.subrange(p, p + cw_prev.len() as int) =~= cw_prev) by {
            assert(cw_new.subrange(0, cw_prev.len() as int) =~= cw_prev);
            assert(bb.subrange(p, p + cw_new.len() as int).subrange(0, cw_prev.len() as int)
                =~= bb.subrange(p, p + cw_prev.len() as int));
        };
        assert(read_ulp_errs_into_spec(bb, p, zero_i64_seq(valid.len()), valid, k_ulp, w, 0)
            == read_ulp_errs_into_spec(bb, p + cw_prev.len() as int, cur, valid, k_ulp, w, idx));
        let p_mid = p + cw_prev.len() as int;
        assert(bb.subrange(p_mid, p_mid + step.len() as int) =~= step) by {
            assert(cw_new.subrange(cw_prev.len() as int, cw_new.len() as int) =~= step);
            assert(bb.subrange(p, p + cw_new.len() as int).subrange(cw_prev.len() as int, cw_new.len() as int)
                =~= bb.subrange(p_mid, p_mid + step.len() as int));
        };
        lemma_signed_subexp_prefix_roundtrip(bb, p_mid, e, k_ulp, w);
        reveal(read_ulp_errs_into_spec);
    };
}

fn write_ulp_errs_exec(
    writer: &mut BitWriter,
    ulp_errs: &[i64],
    valid: &[bool],
    k_ulp: u32,
    w: u32,
) -> (cw: Ghost<Seq<nat>>)
    requires
        old(writer).wf(),
        ulp_errs@.len() == valid@.len(),
        1 <= w <= 64,
        k_ulp < w,
        forall|k: int| #![trigger ulp_errs@[k]] 0 <= k < ulp_errs@.len() ==> (
            (valid@[k] ==> in_signed_width(ulp_errs@[k], w))
            && (!valid@[k] ==> ulp_errs@[k] == 0i64)
        ),
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        ulp_prefix_cw_ok(
            final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int),
            ulp_errs@,
            valid@,
            k_ulp,
            w,
            valid@.len() as int,
        ),
{
    let n = valid.len();
    let ghost w0 = writer.bits();
    let mut cw: Ghost<Seq<nat>> = Ghost(Seq::empty());
    let ghost mut cur_seq: Seq<i64> = zero_i64_seq(n as nat);
    proof {
        lemma_ulp_prefix_empty(valid@, k_ulp, w);
        assert(writer.bits() =~= w0 + cw@);
    }
    let mut j: usize = 0;
    while j < n
        invariant
            0 <= j <= n,
            n == valid@.len(),
            ulp_errs@.len() == n,
            1 <= w <= 64,
            k_ulp < w,
            writer.wf(),
            writer.bits() =~= w0 + cw@,
            cur_seq.len() == n,
            ulp_prefix_cw_ok(cw@, cur_seq, valid@, k_ulp, w, j as int),
            forall|k: int| #![trigger cur_seq[k]] 0 <= k < j ==> cur_seq[k] == ulp_errs@[k],
            forall|k: int| #![trigger cur_seq[k]] j <= k < n ==> cur_seq[k] == 0i64,
            forall|k: int| #![trigger ulp_errs@[k]] 0 <= k < n ==> (
                (valid@[k] ==> in_signed_width(ulp_errs@[k], w))
                && (!valid@[k] ==> ulp_errs@[k] == 0i64)
            ),
        decreases n - j,
    {
        let ghost pre_cw = cw@;
        if valid[j] {
            let e = ulp_errs[j];
            write_signed_subexp(writer, e, k_ulp, w);
            proof {
                lemma_ulp_prefix_step_valid(pre_cw, cur_seq, valid@, e, k_ulp, w, j as int);
                assert(w0 + (pre_cw + signed_subexp_bits(e, k_ulp, w))
                    =~= (w0 + pre_cw) + signed_subexp_bits(e, k_ulp, w));
                cur_seq = cur_seq.update(j as int, e);
            }
            cw = Ghost(pre_cw + signed_subexp_bits(e, k_ulp, w));
        } else {
            proof {
                lemma_ulp_prefix_step_invalid(pre_cw, cur_seq, valid@, k_ulp, w, j as int);
                assert(ulp_errs@[j as int] == 0i64);
                assert(cur_seq[j as int] == 0i64);
            }
        }
        j += 1;
    }
    proof {
        assert(cur_seq =~= ulp_errs@);
        assert(writer.bits().subrange(0, w0.len() as int) =~= w0);
        assert(writer.bits().subrange(w0.len() as int, writer.bits().len() as int) =~= cw@);
    }
    cw
}

// =========================================================================
// 2. Link 3a: `SC_MODE_RAW`, `SC_MODE_ALL_NODATA`, `SC_MODE_CONSTANT`
// =========================================================================

proof fn lemma_unpermute_of_permute_spec(
    raw_orig: Seq<u64>,
    raw_perm: Seq<u64>,
    sc_shape: Seq<usize>,
    perm: Seq<usize>,
)
    requires
        crate::order::is_valid_perm(perm, sc_shape.len()),
        forall|d: int| 0 <= d < sc_shape.len() ==> #[trigger] sc_shape[d] >= 1,
        raw_orig.len() == shape_prod_spec(sc_shape, sc_shape.len() as int),
        raw_perm =~= permute_u64_spec(raw_orig, sc_shape, perm),
    ensures
        unpermute_u64_spec(raw_perm, sc_shape, perm) =~= raw_orig,
{
    lemma_shape_prod_eq_suffix_prod(sc_shape);
    let unp = unpermute_u64_spec(raw_perm, sc_shape, perm);
    assert forall|i: int| #![trigger unp[i]] 0 <= i < raw_orig.len() implies unp[i] == raw_orig[i] by {
        let j = crate::order::lemma_perm_to_orig_surjective(sc_shape, perm, i as nat);
        assert(raw_perm[j as int] == raw_orig[crate::order::perm_to_orig_flat(sc_shape, perm, j) as int]);
    };
}

pub proof fn lemma_raw_subchunk_spec_roundtrip(
    out: Seq<u8>,
    raw_orig: Seq<u64>,
    sc_shape: Seq<usize>,
    eff_shape: Seq<usize>,
    plan: DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
)
    requires
        plan.wf(sc_shape.len()),
        forall|d: int| 0 <= d < sc_shape.len() ==> #[trigger] sc_shape[d] >= 1,
        effective_shape_checked_spec(plan, sc_shape) == Some(eff_shape),
        raw_orig.len() == shape_prod_spec(sc_shape, sc_shape.len() as int),
        raw_orig.len() <= ((isize::MAX as usize) / 8) as nat,
        forall|i: int| #![trigger raw_orig[i]] 0 <= i < raw_orig.len() ==>
            (raw_orig[i] & dtype.width_mask_spec()) == raw_orig[i],
        out.len() == 1 + raw_orig.len() * dtype.byte_width_spec(),
        out.len() <= (usize::MAX / 8) as nat,
        out[0] == SC_MODE_RAW as u8,
        forall|i: int| #![trigger raw_orig[i]] 0 <= i < raw_orig.len() ==>
            crate::dtype::le_bytes_to_u64_spec(
                out.subrange(1, out.len() as int),
                dtype,
                i * dtype.byte_width_spec(),
            ) == (raw_orig[i] & dtype.width_mask_spec()),
    ensures
        spec_decode_one_subchunk(
            out,
            sc_shape,
            plan,
            dtype,
            nodata,
            default_nodata_bits_spec(dtype, nodata),
        ) == Some(raw_orig),
{
    reveal(spec_decode_one_subchunk_seq);
    assert(raw_orig.len() * dtype.byte_width_spec() <= usize::MAX as nat) by (nonlinear_arith)
        requires out.len() == 1 + raw_orig.len() * dtype.byte_width_spec(),
                 out.len() <= (usize::MAX / 8) as nat,
                 dtype.byte_width_spec() >= 1;
    assert(raw_orig.len() <= usize::MAX as nat) by (nonlinear_arith)
        requires raw_orig.len() * dtype.byte_width_spec() <= usize::MAX as nat,
                 dtype.byte_width_spec() >= 1;
    let bb = bytes_bits(out);
    lemma_bytes_bits(out);
    assert(bb.len() >= 8);
    assert(out[0] == 2u8);
    assert(wbits(bb, 8 * 0int, 8) == out[0] as nat);
    lemma_bits_of(2nat, 8nat);
    lemma_bits_of(2nat, 2nat);
    lemma_bits_of_split(2nat, 2nat, 6nat);
    assert(wbits(bb, 0, 8) == 2nat);
    crate::bitstream::lemma_wbits_split(bb, 0, 2, 6);
    crate::bitstream::lemma_wbits_bound(bb, 0, 2);
    vstd::arithmetic::power2::lemma2_to64();
    assert(wbits(bb, 0, 2) == 2nat && wbits(bb, 2, 6) == 0nat) by (nonlinear_arith)
        requires wbits(bb, 0, 8) == 2nat,
                 wbits(bb, 0, 8) == wbits(bb, 0, 2) + 4nat * wbits(bb, 2, 6),
                 wbits(bb, 0, 2) < 4nat;
    assert(align_zero_padded_spec(bb, 2));
    let b0 = bits_of(2nat, 8nat);
    let b_tail = bytes_bits(out.subrange(1, out.len() as int));
    assert(bb =~= b0 + b_tail);
    assert(bb.subrange(0, 8) =~= b0);
    assert(b0 =~= bits_of(2nat, 2nat) + bits_of(2nat / vstd::arithmetic::power2::pow2(2nat), 6nat));
    assert(b0.subrange(0, 2) =~= bits_of(2nat, 2nat));
    assert(bb.subrange(0, 8).subrange(0, 2) =~= bb.subrange(0, 2));
    assert(bb.subrange(0, 2) =~= bits_of(2nat, 2nat));
    vstd::arithmetic::power2::lemma2_to64();
    lemma_wbits_bits_of(bb, 0, 2u64, 2nat);
    assert(wbits(bb, 0, 2) == SC_MODE_RAW as nat);
    let raw_slice = out.subrange(1, out.len() as int);
    let dec = Seq::new(raw_orig.len(), |i: int| {
        crate::dtype::le_bytes_to_u64_spec(raw_slice, dtype, i * dtype.byte_width_spec())
    });
    assert forall|i: int| #![trigger dec[i]] 0 <= i < raw_orig.len() implies dec[i] == raw_orig[i] by {
        assert(raw_orig[i] == (raw_orig[i] & dtype.width_mask_spec()));
    };
    assert(dec =~= raw_orig);
}

fn encode_subchunk_all_nodata_verified(
    raw_orig: &[u64],
    raw_perm: &[u64],
    sc_shape: &[usize],
    eff_shape: Ghost<Seq<usize>>,
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    raw_byte_len: usize,
) -> (res: Option<Vec<u8>>)
    requires
        raw_orig@.len() >= 1,
        raw_perm@.len() == raw_orig@.len(),
        plan.wf(sc_shape@.len()),
        forall|d: int| 0 <= d < sc_shape@.len() ==> #[trigger] sc_shape@[d] >= 1,
        effective_shape_checked_spec(*plan, sc_shape@) == Some(eff_shape@),
        raw_orig@.len() == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
        raw_orig@.len() <= ((isize::MAX as usize) / 8) as nat,
        raw_perm@ =~= permute_u64_spec(raw_orig@, sc_shape@, plan.perm@),
        nodata.wf_for_dtype_spec(dtype),
        raw_byte_len == 1 + raw_orig@.len() * dtype.byte_width_spec(),
        raw_byte_len <= usize::MAX / 8,
        forall|i: int| #![trigger raw_orig@[i]] 0 <= i < raw_orig@.len() ==>
            (raw_orig@[i] & dtype.width_mask_spec()) == raw_orig@[i],
        forall|i: int| #![trigger raw_perm@[i]] 0 <= i < raw_perm@.len() ==> (
            (raw_perm@[i] & dtype.width_mask_spec()) == raw_perm@[i]
            && is_lp_masked_raw_spec(dtype, nodata, raw_perm@[i])
        ),
    ensures
        match res {
            Some(bytes) => {
                1 <= bytes@.len() <= raw_byte_len
                && spec_decode_one_subchunk(
                    bytes@,
                    sc_shape@,
                    *plan,
                    dtype,
                    nodata,
                    default_nodata_bits_spec(dtype, nodata),
                ) == Some(raw_orig@)
            }
            None => true,
        },
{
    let n = raw_perm.len();
    let mut trial = BitWriter::new();
    trial.write_bits(SC_MODE_ALL_NODATA, 2);
    let ghost mode_bits = trial.bits();
    let mut all_canon = true;
    if matches!(nodata, NodataValue::FloatNaN) && dtype.is_float() {
        let canon = canonical_nan_bits(dtype);
        let mut k: usize = 0;
        while k < n && all_canon
            invariant
                0 <= k <= n,
                n == raw_perm@.len(),
                canon == canonical_nan_bits_spec(dtype),
                all_canon ==> forall|j: int| #![trigger raw_perm@[j]] 0 <= j < k ==> raw_perm@[j] == canon,
            decreases n - k,
        {
            if raw_perm[k] != canon {
                all_canon = false;
            }
            k += 1;
        }
        trial.write_bit(all_canon);
        let ghost pre_words = trial.bits();
        if !all_canon {
            let cw_words = write_n_words_exec(&mut trial, raw_perm, dtype);
            let ghost w_end_nc = trial.bits();
            let bytes = trial.finish();
            if bytes.len() <= raw_byte_len {
                proof {
                    reveal(spec_decode_one_subchunk_seq);
                    let bb = bytes_bits(bytes@);
                    lemma_bytes_bits(bytes@);
                    lemma_bits_of(SC_MODE_ALL_NODATA as nat, 2);
                    assert(mode_bits =~= bits_of(SC_MODE_ALL_NODATA as nat, 2));
                    assert(pre_words =~= mode_bits + seq![0nat]);
                    assert(w_end_nc =~= pre_words + cw_words@);
                    assert(w_end_nc.subrange(0, 2) =~= mode_bits);
                    assert(bb.subrange(0, w_end_nc.len() as int) =~= w_end_nc);
                    assert(bb.subrange(0, w_end_nc.len() as int).subrange(0, 2) =~= bb.subrange(0, 2));
                    assert(bb.subrange(0, 2) =~= mode_bits);
                    vstd::arithmetic::power2::lemma2_to64();
                    lemma_wbits_bits_of(bb, 0, SC_MODE_ALL_NODATA, 2nat);
                    assert(w_end_nc[2] == 0nat);
                    assert(bb[2] == w_end_nc[2]);
                    assert(w_end_nc.subrange(3, 3 + cw_words@.len() as int) =~= cw_words@);
                    assert(bb.subrange(0, w_end_nc.len() as int).subrange(3, 3 + cw_words@.len() as int)
                        =~= bb.subrange(3, 3 + cw_words@.len() as int));
                    assert(bb.subrange(3, 3 + cw_words@.len() as int) =~= cw_words@);
                    lemma_words_prefix_finish(bb, 3, cw_words@, raw_perm@, dtype.bit_width_spec());
                    lemma_finish_bits_exact(bytes@, w_end_nc);
                    lemma_unpermute_of_permute_spec(raw_orig@, raw_perm@, sc_shape@, plan.perm@);
                }
                return Some(bytes);
            } else {
                return None;
            }
        }
    }
    let ghost final_w = trial.bits();
    let bytes = trial.finish();
    if bytes.len() <= raw_byte_len {
        proof {
            reveal(spec_decode_one_subchunk_seq);
            let bb = bytes_bits(bytes@);
            lemma_bytes_bits(bytes@);
            lemma_finish_bits_exact(bytes@, final_w);
            lemma_bits_of(SC_MODE_ALL_NODATA as nat, 2);
            assert(mode_bits =~= bits_of(SC_MODE_ALL_NODATA as nat, 2));
            assert(bb.subrange(0, final_w.len() as int) =~= final_w);
            if matches!(nodata, NodataValue::FloatNaN) && dtype.is_float_spec() {
                assert(final_w =~= mode_bits + seq![1nat]);
                assert(final_w.subrange(0, 2) =~= mode_bits);
                assert(bb.subrange(0, final_w.len() as int).subrange(0, 2) =~= bb.subrange(0, 2));
                assert(final_w[2] == 1nat);
                assert(bb[2] == final_w[2]);
            } else {
                assert(final_w =~= mode_bits);
            }
            assert(bb.subrange(0, 2) =~= mode_bits);
            vstd::arithmetic::power2::lemma2_to64();
            lemma_wbits_bits_of(bb, 0, SC_MODE_ALL_NODATA, 2nat);
            lemma_unpermute_of_permute_spec(raw_orig@, raw_perm@, sc_shape@, plan.perm@);
            let def_nd = default_nodata_bits_spec(dtype, nodata);
            assert forall|j: int| #![trigger raw_perm@[j]] 0 <= j < n implies raw_perm@[j] == def_nd by {
                assert(is_lp_masked_raw_spec(dtype, nodata, raw_perm@[j]));
                if matches!(nodata, NodataValue::FloatNaN) && dtype.is_float_spec() {
                    assert(all_canon);
                    assert(raw_perm@[j] == canonical_nan_bits_spec(dtype));
                }
            };
            lemma_shape_prod_eq_suffix_prod(sc_shape@);
            assert forall|i: int| #![trigger raw_orig@[i]] 0 <= i < n implies raw_orig@[i] == def_nd by {
                assert(raw_orig@[i] == unpermute_u64_spec(raw_perm@, sc_shape@, plan.perm@)[i]);
                let pi = crate::order::lemma_perm_to_orig_surjective(sc_shape@, plan.perm@, i as nat) as int;
                assert(0 <= pi < n);
                assert(raw_perm@[pi] == def_nd);
            };
            assert(Seq::new(n as nat, |_i: int| def_nd) =~= raw_orig@);
        }
        Some(bytes)
    } else {
        None
    }
}

proof fn lemma_merge_constant_exact(
    acc: Seq<u64>,
    raw_perm: Seq<u64>,
    valid: Seq<bool>,
    val_raw: u64,
    all_canon: bool,
    nan_payloads: Seq<u64>,
    default_nodata_bits: u64,
    ni: nat,
    i: int,
)
    requires
        raw_perm.len() == valid.len(),
        0 <= i <= valid.len(),
        acc =~= raw_perm.subrange(0, i),
        !all_canon ==> ni == count_invalid_before(valid, i),
        !all_canon ==> nan_payloads.len() == count_false_from_spec(valid, 0),
        forall|k: int| #![trigger raw_perm[k]] #![trigger valid[k]] 0 <= k < valid.len() ==> (
            (valid[k] ==> raw_perm[k] == val_raw)
            && (!valid[k] && all_canon ==> raw_perm[k] == default_nodata_bits)
            && (!valid[k] && !all_canon ==> (
                (count_invalid_before(valid, k) as int) < nan_payloads.len()
                && nan_payloads[count_invalid_before(valid, k) as int] == raw_perm[k]
            ))
        ),
    ensures
        merge_constant_into_spec(
            acc, valid, val_raw, all_canon, nan_payloads, default_nodata_bits, ni, i,
        ) == Some(raw_perm),
    decreases valid.len() - i,
{
    reveal(merge_constant_into_spec);
    if i == valid.len() {
        assert(raw_perm.subrange(0, valid.len() as int) =~= raw_perm);
    } else {
        let rpi = raw_perm[i];
        assert(rpi == raw_perm[i]);
        if valid[i] {
            assert(raw_perm[i] == val_raw);
            assert(acc.push(val_raw) =~= raw_perm.subrange(0, i + 1));
            if !all_canon {
                assert(count_invalid_before(valid, i + 1) == ni);
            }
            lemma_merge_constant_exact(
                acc.push(val_raw), raw_perm, valid, val_raw, all_canon, nan_payloads, default_nodata_bits, ni, i + 1,
            );
        } else if !all_canon {
            assert((ni as int) < nan_payloads.len());
            assert(nan_payloads[ni as int] == raw_perm[i]);
            assert(acc.push(nan_payloads[ni as int]) =~= raw_perm.subrange(0, i + 1));
            assert(count_invalid_before(valid, i + 1) == ni + 1);
            lemma_merge_constant_exact(
                acc.push(nan_payloads[ni as int]), raw_perm, valid, val_raw, all_canon, nan_payloads, default_nodata_bits, ni + 1, i + 1,
            );
        } else {
            assert(raw_perm[i] == default_nodata_bits);
            assert(acc.push(default_nodata_bits) =~= raw_perm.subrange(0, i + 1));
            lemma_merge_constant_exact(
                acc.push(default_nodata_bits), raw_perm, valid, val_raw, all_canon, nan_payloads, default_nodata_bits, ni, i + 1,
            );
        }
    }
}

#[verifier::rlimit(20)]
#[allow(clippy::too_many_arguments)]
proof fn lemma_constant_decode_ok(
    bytes: Seq<u8>,
    w_end: Seq<nat>,
    w_mode: Seq<nat>,
    cw_mask: Seq<nat>,
    cw_pay: Seq<nat>,
    raw_orig: Seq<u64>,
    raw_perm: Seq<u64>,
    valid: Seq<bool>,
    eff_shape: Seq<usize>,
    sc_shape: Seq<usize>,
    plan: DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    has_nodata: bool,
    need_nan_flag: bool,
    wrote_canon_flag: bool,
    all_nans_canonical: bool,
    first_raw: u64,
    nan_payloads: Seq<u64>,
)
    requires
        raw_orig.len() >= 1,
        raw_perm.len() == raw_orig.len(),
        valid.len() == raw_orig.len(),
        bytes.len() <= (usize::MAX / 8) as nat,
        raw_orig.len() <= ((isize::MAX as usize) / 8) as nat,
        plan.wf(sc_shape.len()),
        forall|d: int| 0 <= d < sc_shape.len() ==> #[trigger] sc_shape[d] >= 1,
        effective_shape_checked_spec(plan, sc_shape) == Some(eff_shape),
        raw_orig.len() == shape_prod_spec(sc_shape, sc_shape.len() as int),
        raw_perm =~= permute_u64_spec(raw_orig, sc_shape, plan.perm@),
        nodata.wf_for_dtype_spec(dtype),
        (first_raw & dtype.width_mask_spec()) == first_raw,
        !has_nodata ==> forall|i: int| #![trigger valid[i]] 0 <= i < valid.len() ==> valid[i],
        has_nodata ==> crate::mask::mask_cw_ok(cw_mask, valid, eff_shape),
        !has_nodata ==> cw_mask.len() == 0,
        !need_nan_flag ==> (wrote_canon_flag && cw_pay.len() == 0),
        need_nan_flag ==> (
            wrote_canon_flag == all_nans_canonical
            && (wrote_canon_flag ==> cw_pay.len() == 0)
            && (!wrote_canon_flag ==> words_prefix_cw_ok(cw_pay, nan_payloads, dtype.bit_width_spec()))
        ),
        need_nan_flag == (dtype.is_float_spec() && has_nodata && matches!(nodata, NodataValue::FloatNaN)),
        forall|i: int| #![trigger raw_perm[i]] #![trigger valid[i]] 0 <= i < raw_perm.len() ==> (
            (valid[i] ==> raw_perm[i] == first_raw)
            && (!valid[i] ==> is_lp_masked_raw_spec(dtype, nodata, raw_perm[i]))
        ),
        need_nan_flag ==> (
            (all_nans_canonical ==> forall|i: int| #![trigger raw_perm[i]] #![trigger valid[i]] 0 <= i < raw_perm.len() && !valid[i] ==>
                raw_perm[i] == canonical_nan_bits_spec(dtype))
            && (!all_nans_canonical ==> (
                nan_payloads.len() == count_false_from_spec(valid, 0)
                && (forall|i: int| #![trigger raw_perm[i]] #![trigger valid[i]] 0 <= i < raw_perm.len() && !valid[i] ==> (
                    (count_invalid_before(valid, i) as int) < nan_payloads.len()
                    && nan_payloads[count_invalid_before(valid, i) as int] == raw_perm[i]
                ))
            ))
        ),
        w_mode =~= bits_of(SC_MODE_CONSTANT as nat, 2),
        ({
            let pay_seg: Seq<nat> = if need_nan_flag {
                seq![if wrote_canon_flag { 1nat } else { 0nat }] + cw_pay
            } else {
                Seq::empty()
            };
            w_end =~= w_mode + seq![if has_nodata { 1nat } else { 0nat }] + cw_mask + pay_seg + bits_of(first_raw as nat, dtype.bit_width_spec() as nat)
        }),
        w_end.len() <= bytes_bits(bytes).len(),
        bytes_bits(bytes).subrange(0, w_end.len() as int) =~= w_end,
        finish_exact_spec(bytes_bits(bytes), w_end.len() as int),
    ensures
        spec_decode_one_subchunk(
            bytes,
            sc_shape,
            plan,
            dtype,
            nodata,
            default_nodata_bits_spec(dtype, nodata),
        ) == Some(raw_orig),
{
    reveal(spec_decode_one_subchunk_seq);
    let n = raw_orig.len();
    let w = dtype.bit_width_spec();
    let bb = bytes_bits(bytes);
    lemma_bytes_bits(bytes);
    vstd::arithmetic::power2::lemma2_to64();
    lemma_bits_of(SC_MODE_CONSTANT as nat, 2);
    lemma_bits_of(first_raw as nat, w as nat);
    let pay_seg: Seq<nat> = if need_nan_flag {
        seq![if wrote_canon_flag { 1nat } else { 0nat }] + cw_pay
    } else {
        Seq::empty()
    };
    let val_seg = bits_of(first_raw as nat, w as nat);
    let w_before_val = w_mode + seq![if has_nodata { 1nat } else { 0nat }] + cw_mask + pay_seg;
    assert(w_end =~= w_before_val + val_seg);
    assert(w_end.subrange(0, 2) =~= w_mode);
    assert(bb.subrange(0, w_end.len() as int).subrange(0, 2) =~= bb.subrange(0, 2));
    assert(bb.subrange(0, 2) =~= w_mode);
    lemma_wbits_bits_of(bb, 0, SC_MODE_CONSTANT, 2nat);
    assert(wbits(bb, 0, 2) == SC_MODE_CONSTANT as nat);
    assert(w_end[2] == (if has_nodata { 1nat } else { 0nat }));
    assert(bb[2] == w_end[2]);

    let p1: int = 3 + cw_mask.len() as int;
    if has_nodata {
        assert(w_end.subrange(3, p1) =~= cw_mask);
        assert(bb.subrange(0, w_end.len() as int).subrange(3, p1) =~= bb.subrange(3, p1));
        assert(bb.subrange(3, p1) =~= cw_mask);
        lemma_mask_cw_decode(bb, 3, cw_mask, valid, eff_shape);
    } else {
        assert(valid =~= Seq::new(n, |_i: int| true));
    }

    let p2: int = if need_nan_flag {
        if wrote_canon_flag {
            assert(w_end[p1] == 1nat);
            assert(bb[p1] == w_end[p1]);
            p1 + 1
        } else {
            assert(w_end[p1] == 0nat);
            assert(bb[p1] == w_end[p1]);
            let p_pay_end = p1 + 1 + cw_pay.len() as int;
            assert(w_end.subrange(p1 + 1, p_pay_end) =~= cw_pay);
            assert(bb.subrange(0, w_end.len() as int).subrange(p1 + 1, p_pay_end) =~= bb.subrange(p1 + 1, p_pay_end));
            assert(bb.subrange(p1 + 1, p_pay_end) =~= cw_pay);
            lemma_words_prefix_finish(bb, p1 + 1, cw_pay, nan_payloads, w);
            p_pay_end
        }
    } else {
        p1
    };
    assert(p2 == w_before_val.len() as int);
    assert(w_end.subrange(p2, p2 + (w as int)) =~= val_seg);
    assert(bb.subrange(0, w_end.len() as int).subrange(p2, p2 + (w as int)) =~= bb.subrange(p2, p2 + (w as int)));
    assert(bb.subrange(p2, p2 + (w as int)) =~= val_seg);
    lemma_wbits_bits_of(bb, p2, first_raw, w as nat);
    lemma_u64_mod_pow2_masked(first_raw, w, dtype.width_mask_spec());
    assert(wbits(bb, p2, w as nat) as u64 == first_raw);

    let def_nd = default_nodata_bits_spec(dtype, nodata);
    assert forall|k: int| #![trigger raw_perm[k]] #![trigger valid[k]] 0 <= k < n implies (
        (valid[k] ==> raw_perm[k] == first_raw)
        && (!valid[k] && wrote_canon_flag ==> raw_perm[k] == def_nd)
        && (!valid[k] && !wrote_canon_flag ==> (
            (count_invalid_before(valid, k) as int) < nan_payloads.len()
            && nan_payloads[count_invalid_before(valid, k) as int] == raw_perm[k]
        ))
    ) by {
        if !valid[k] && wrote_canon_flag {
            assert(has_nodata);
            assert(is_lp_masked_raw_spec(dtype, nodata, raw_perm[k]));
            if matches!(nodata, NodataValue::FloatNaN) && dtype.is_float_spec() {
                assert(need_nan_flag);
                assert(all_nans_canonical);
                assert(raw_perm[k] == canonical_nan_bits_spec(dtype));
            }
        }
    };
    lemma_merge_constant_exact(
        Seq::empty(),
        raw_perm,
        valid,
        first_raw,
        wrote_canon_flag,
        if wrote_canon_flag { Seq::empty() } else { nan_payloads },
        def_nd,
        0nat,
        0int,
    );
    lemma_unpermute_of_permute_spec(raw_orig, raw_perm, sc_shape, plan.perm@);
}

proof fn lemma_check_fg_subset_from(fg: Seq<bool>, nd_valid: Seq<bool>, i: int)
    requires
        fg.len() == nd_valid.len(),
        0 <= i <= fg.len(),
        forall|k: int| #![trigger fg[k]] i <= k < fg.len() ==> (fg[k] ==> nd_valid[k]),
    ensures
        check_fg_subset_spec(fg, nd_valid, i),
    decreases fg.len() - i,
{
    if i < fg.len() {
        assert(fg[i] ==> nd_valid[i]);
        lemma_check_fg_subset_from(fg, nd_valid, i + 1);
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_subchunk_constant_verified(
    raw_orig: &[u64],
    raw_perm: &[u64],
    valid: &[bool],
    eff_shape: &[usize],
    sc_shape: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    has_nodata: bool,
    first_raw: u64,
    nan_payloads: &[u64],
    all_nans_canonical: bool,
    raw_byte_len: usize,
) -> (res: Option<Vec<u8>>)
    requires
        raw_orig@.len() >= 1,
        raw_perm@.len() == raw_orig@.len(),
        valid@.len() == raw_orig@.len(),
        plan.wf(sc_shape@.len()),
        forall|d: int| 0 <= d < sc_shape@.len() ==> #[trigger] sc_shape@[d] >= 1,
        forall|p: int| 0 <= p < eff_shape@.len() ==> #[trigger] eff_shape@[p] >= 1,
        effective_shape_checked_spec(*plan, sc_shape@) == Some(eff_shape@),
        shape_suffix_prod(eff_shape@, 0) == raw_orig@.len(),
        raw_orig@.len() == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
        raw_orig@.len() <= ((isize::MAX as usize) / 8) as nat,
        raw_perm@ =~= permute_u64_spec(raw_orig@, sc_shape@, plan.perm@),
        nodata.wf_for_dtype_spec(dtype),
        raw_byte_len == 1 + raw_orig@.len() * dtype.byte_width_spec(),
        raw_byte_len <= usize::MAX / 8,
        (first_raw & dtype.width_mask_spec()) == first_raw,
        !has_nodata ==> forall|i: int| #![trigger valid@[i]] 0 <= i < valid@.len() ==> valid@[i],
        forall|i: int| #![trigger raw_perm@[i]] #![trigger valid@[i]] 0 <= i < raw_perm@.len() ==> (
            (valid@[i] ==> raw_perm@[i] == first_raw)
            && (!valid@[i] ==> is_lp_masked_raw_spec(dtype, nodata, raw_perm@[i]))
        ),
        (dtype.is_float_spec() && has_nodata && matches!(nodata, NodataValue::FloatNaN)) ==> (
            (all_nans_canonical ==> forall|i: int| #![trigger raw_perm@[i]] #![trigger valid@[i]] 0 <= i < raw_perm@.len() && !valid@[i] ==>
                raw_perm@[i] == canonical_nan_bits_spec(dtype))
            && (!all_nans_canonical ==> (
                nan_payloads@.len() == count_false_from_spec(valid@, 0)
                && (forall|k: int| #![trigger nan_payloads@[k]] 0 <= k < nan_payloads@.len() ==>
                    (nan_payloads@[k] & dtype.width_mask_spec()) == nan_payloads@[k])
                && (forall|i: int| #![trigger raw_perm@[i]] #![trigger valid@[i]] 0 <= i < raw_perm@.len() && !valid@[i] ==> (
                    (count_invalid_before(valid@, i) as int) < nan_payloads@.len()
                    && nan_payloads@[count_invalid_before(valid@, i) as int] == raw_perm@[i]
                ))
            ))
        ),
    ensures
        match res {
            Some(bytes) => {
                1 <= bytes@.len() <= raw_byte_len
                && spec_decode_one_subchunk(
                    bytes@,
                    sc_shape@,
                    *plan,
                    dtype,
                    nodata,
                    default_nodata_bits_spec(dtype, nodata),
                ) == Some(raw_orig@)
            }
            None => true,
        },
{
    let n = raw_orig.len();
    let w = dtype.bit_width();
    let mut trial = BitWriter::new();
    trial.write_bits(SC_MODE_CONSTANT, 2);
    let ghost w_mode = trial.bits();
    trial.write_bit(has_nodata);
    let ghost w_hnd = trial.bits();
    let cw_mask: Ghost<Seq<nat>> = if has_nodata {
        let ghost pre_len = trial.bits().len() as int;
        encode_mask(&mut trial, valid, eff_shape);
        let ghost cm = trial.bits().subrange(pre_len, trial.bits().len() as int);
        proof { assert(trial.bits() =~= w_hnd + cm); }
        Ghost(cm)
    } else {
        Ghost(Seq::empty())
    };
    let ghost w_after_mask = trial.bits();

    let need_nan_flag = dtype.is_float() && has_nodata && matches!(nodata, NodataValue::FloatNaN);
    let mut wrote_canon_flag = true;
    let mut cw_pay: Ghost<Seq<nat>> = Ghost(Seq::empty());
    let ghost mut w_after_flag: Seq<nat> = w_after_mask;
    if need_nan_flag {
        wrote_canon_flag = all_nans_canonical;
        trial.write_bit(all_nans_canonical);
        proof { w_after_flag = trial.bits(); }
        if !all_nans_canonical {
            cw_pay = write_n_words_exec(&mut trial, nan_payloads, dtype);
            proof { assert(trial.bits() =~= w_after_flag + cw_pay@); }
        }
    }
    let ghost w_before_val = trial.bits();
    trial.write_bits(first_raw, w);
    let ghost w_end = trial.bits();
    let bytes = trial.finish();
    if bytes.len() <= raw_byte_len {
        proof {
            let pay_seg: Seq<nat> = if need_nan_flag {
                seq![if wrote_canon_flag { 1nat } else { 0nat }] + cw_pay@
            } else {
                Seq::empty()
            };
            lemma_bits_of(SC_MODE_CONSTANT as nat, 2);
            assert(w_end =~= w_mode + seq![if has_nodata { 1nat } else { 0nat }] + cw_mask@ + pay_seg + bits_of(first_raw as nat, w as nat));
            assert(bytes_bits(bytes@).subrange(0, w_end.len() as int) =~= w_end);
            lemma_finish_bits_exact(bytes@, w_end);
            lemma_constant_decode_ok(
                bytes@, w_end, w_mode, cw_mask@, cw_pay@,
                raw_orig@, raw_perm@, valid@, eff_shape@, sc_shape@, *plan, dtype, nodata,
                has_nodata, need_nan_flag, wrote_canon_flag, all_nans_canonical, first_raw, nan_payloads@,
            );
        }
        Some(bytes)
    } else {
        None
    }
}

// =========================================================================
// 3. Stage E⁻¹: Verified FPU-Free Lossless Sub-Chunk Mapping
// =========================================================================

#[verifier::opaque]
pub open spec fn tz_squeeze_pre_ok(raw: u64, dtype: Dtype, tz: u32, e_min: u32) -> bool {
    let w = dtype.bit_width_spec();
    let m = crate::float_map::mantissa_bits_spec(dtype);
    let mag_mask: u64 = ((1u64 << ((w - 1) as u32)) - 1) as u64;
    let mag: u64 = raw & mag_mask;
    let mag_s: u64 = mag >> tz;
    let m_eff: u32 = (m - tz) as u32;
    let offset_s: u64 = if e_min > 0 {
        (((e_min as u64) << m_eff) - 1) as u64
    } else {
        0u64
    };
    ((mag_s << tz) == mag) && (mag_s == 0u64 || mag_s > offset_s)
}

#[verifier::opaque]
pub open spec fn tz_squeeze_inv_ok(raw: u64, v: i64, dtype: Dtype, tz: u32, e_min: u32) -> bool {
    let w = dtype.bit_width_spec();
    let m = crate::float_map::mantissa_bits_spec(dtype);
    let eff_w = (w - tz) as u32;
    let m_eff = (m - tz) as u32;
    let offset_s: u64 = if e_min > 0 {
        (((e_min as u64) << m_eff) - 1) as u64
    } else {
        0u64
    };
    let sign: u64 = if v >= 0 { 0u64 } else { 1u64 };
    let mag_sq: u64 = if v >= 0 { v as u64 } else { (!v) as u64 };
    let mag_s: u64 = if mag_sq == 0 { 0u64 } else { add(mag_sq, offset_s) };
    let mag_s_limit: u64 = 1u64 << ((eff_w - 1) as u32);
    in_signed_width(v, eff_w)
        && mag_s < mag_s_limit
        && (((sign << ((w - 1) as u32)) | (mag_s << tz)) == raw)
}

proof fn lemma_tz_squeeze_pre_zero(raw: u64, dtype: Dtype)
    requires
        dtype.is_float_spec(),
    ensures
        tz_squeeze_pre_ok(raw, dtype, 0u32, 0u32),
{
    reveal(tz_squeeze_pre_ok);
    let w = dtype.bit_width_spec();
    #[verifier::truncate]
    let mm: u64 = ((1u64 << ((w - 1) as u32)) - 1) as u64;
    assert((((raw & mm) >> 0u32) << 0u32) == (raw & mm)) by (bit_vector);
}

fn validate_tz_squeeze(
    raw: &[u64],
    valid: &[bool],
    dtype: Dtype,
    tz: u32,
    e_min: u32,
) -> (ok: bool)
    requires
        dtype.is_float_spec(),
        raw@.len() == valid@.len(),
        forall|i: int| #![trigger raw@[i]] 0 <= i < raw@.len() ==>
            (raw@[i] & dtype.width_mask_spec()) == raw@[i],
    ensures
        ok ==> (
            tz <= crate::float_map::mantissa_bits_spec(dtype)
            && e_min < (1u32 << crate::float_map::exp_bits_spec(dtype))
            && forall|i: int| #![trigger raw@[i]] 0 <= i < raw@.len() && valid@[i] ==>
                tz_squeeze_pre_ok(raw@[i], dtype, tz, e_min)
        ),
{
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let eb = exp_bits(dtype);
    if tz > m || e_min >= (1u32 << eb) {
        return false;
    }
    proof {
        assert((1u64 << ((w - 1) as u32)) >= 1u64) by (bit_vector)
            requires w == 16u32 || w == 32u32 || w == 64u32;
    }
    let mag_mask: u64 = (1u64 << (w - 1)) - 1;
    let m_eff: u32 = m - tz;
    proof {
        assert(m_eff <= 52);
        assert(eb <= 11);
        assert(((e_min as u64) << m_eff) >= 1u64 || e_min == 0u32) by (bit_vector)
            requires m_eff <= 52u32, eb <= 11u32, e_min < (1u32 << eb);
    }
    let offset_s: u64 = if e_min > 0 {
        ((e_min as u64) << m_eff) - 1
    } else {
        0u64
    };
    let mut k: usize = 0;
    while k < raw.len()
        invariant
            0 <= k <= raw@.len(),
            raw@.len() == valid@.len(),
            dtype.is_float_spec(),
            w == dtype.bit_width_spec(),
            m == crate::float_map::mantissa_bits_spec(dtype),
            tz <= m,
            m_eff == (m - tz) as u32,
            mag_mask == sub(1u64 << ((w - 1) as u32), 1u64),
            offset_s == (if e_min > 0 { sub((e_min as u64) << m_eff, 1u64) } else { 0u64 }),
            forall|j: int| #![trigger raw@[j]] 0 <= j < k && valid@[j] ==>
                tz_squeeze_pre_ok(raw@[j], dtype, tz, e_min),
        decreases raw@.len() - k,
    {
        if valid[k] {
            let mag: u64 = raw[k] & mag_mask;
            let mag_s: u64 = mag >> tz;
            if (mag_s << tz) != mag || (mag_s != 0 && mag_s <= offset_s) {
                return false;
            }
            proof { reveal(tz_squeeze_pre_ok); }
        }
        k += 1;
    }
    true
}

proof fn lemma_merge_float_bg_exact(
    acc: Seq<u64>,
    raw_perm: Seq<u64>,
    nodata_valid: Seq<bool>,
    valid: Seq<bool>,
    fg_vals: Seq<u64>,
    nan_payloads: Seq<u64>,
    use_payloads: bool,
    default_nd: u64,
    bg: u64,
    ni: nat,
    i: int,
)
    requires
        raw_perm.len() == nodata_valid.len(),
        valid.len() == nodata_valid.len(),
        fg_vals.len() == nodata_valid.len(),
        0 <= i <= nodata_valid.len(),
        acc =~= raw_perm.subrange(0, i),
        use_payloads ==> ni == count_invalid_before(nodata_valid, i),
        forall|k: int| #![trigger raw_perm[k]] #![trigger nodata_valid[k]] 0 <= k < nodata_valid.len() ==> (
            (!nodata_valid[k] && use_payloads ==> (
                (count_invalid_before(nodata_valid, k) as int) < nan_payloads.len()
                && nan_payloads[count_invalid_before(nodata_valid, k) as int] == raw_perm[k]
            ))
            && (!nodata_valid[k] && !use_payloads ==> raw_perm[k] == default_nd)
            && (nodata_valid[k] && !valid[k] ==> raw_perm[k] == bg)
            && (nodata_valid[k] && valid[k] ==> fg_vals[k] == raw_perm[k])
        ),
    ensures
        merge_float_bg_into_spec(
            acc, nodata_valid, valid, fg_vals, nan_payloads, use_payloads, default_nd, bg, ni, i,
        ) == Some(raw_perm),
    decreases nodata_valid.len() - i,
{
    reveal(merge_float_bg_into_spec);
    if i == nodata_valid.len() {
        assert(raw_perm.subrange(0, nodata_valid.len() as int) =~= raw_perm);
    } else {
        let rpi = raw_perm[i];
        assert(rpi == raw_perm[i]);
        if !nodata_valid[i] {
            if use_payloads {
                assert((ni as int) < nan_payloads.len());
                assert(nan_payloads[ni as int] == raw_perm[i]);
                assert(acc.push(nan_payloads[ni as int]) =~= raw_perm.subrange(0, i + 1));
                assert(count_invalid_before(nodata_valid, i + 1) == ni + 1);
                lemma_merge_float_bg_exact(
                    acc.push(nan_payloads[ni as int]), raw_perm, nodata_valid, valid, fg_vals,
                    nan_payloads, use_payloads, default_nd, bg, ni + 1, i + 1,
                );
            } else {
                assert(raw_perm[i] == default_nd);
                assert(acc.push(default_nd) =~= raw_perm.subrange(0, i + 1));
                lemma_merge_float_bg_exact(
                    acc.push(default_nd), raw_perm, nodata_valid, valid, fg_vals,
                    nan_payloads, use_payloads, default_nd, bg, ni, i + 1,
                );
            }
        } else if !valid[i] {
            assert(raw_perm[i] == bg);
            assert(acc.push(bg) =~= raw_perm.subrange(0, i + 1));
            if use_payloads {
                assert(count_invalid_before(nodata_valid, i + 1) == ni);
            }
            lemma_merge_float_bg_exact(
                acc.push(bg), raw_perm, nodata_valid, valid, fg_vals,
                nan_payloads, use_payloads, default_nd, bg, ni, i + 1,
            );
        } else {
            assert(fg_vals[i] == raw_perm[i]);
            assert(acc.push(fg_vals[i]) =~= raw_perm.subrange(0, i + 1));
            if use_payloads {
                assert(count_invalid_before(nodata_valid, i + 1) == ni);
            }
            lemma_merge_float_bg_exact(
                acc.push(fg_vals[i]), raw_perm, nodata_valid, valid, fg_vals,
                nan_payloads, use_payloads, default_nd, bg, ni, i + 1,
            );
        }
    }
}

/// Verified lossless mapping of `raw_perm` into `(LpPreamble, vals)`:
/// - Zero hardware FPU in `verus!` (calls untrusted `float_lossless_hint` and validates/computes
///   every mapped integer & ULP residual in verified pure-integer code).
/// - Guarantees that ANY `rec_vals` matching `vals` on `pre.valid` reconstructs `raw_perm` bit-exact!
#[allow(clippy::too_many_arguments)]
#[verifier::opaque]
pub open spec fn mapped_subchunk_ok(
    pre: LpPreambleSpec,
    vals: Seq<i64>,
    raw_perm: Seq<u64>,
    nodata_valid: Seq<bool>,
    has_nodata: bool,
    bg_opt: Option<u64>,
    dtype: Dtype,
    nodata: NodataValue,
) -> bool {
    let n = raw_perm.len();
    pre.nodata_valid =~= nodata_valid
        && pre.has_nodata == has_nodata
        && pre.bg_raw == bg_opt
        && 1u64 <= pre.int_step
        && pre.int_step <= dtype.width_mask_spec()
        && (dtype.is_float_spec() ==> pre.int_step == 1u64)
        && pre.nodata_valid.len() == n
        && pre.valid.len() == n
        && vals.len() == n
        && 1 <= pre.eff_width <= 64
        && (dtype.is_float_spec() ==> match pre.float_meta {
            Some(fm) => fm.wf(dtype) && fm.eff_width == pre.eff_width,
            None => false,
        })
        && (!dtype.is_float_spec() ==> pre.float_meta.is_none() && pre.eff_width == crate::quant::int_quant_eff_width_spec(dtype, pre.int_step))
        && (!has_nodata ==> forall|i: int| #![trigger pre.nodata_valid[i]] 0 <= i < n ==> pre.nodata_valid[i])
        && check_fg_subset_spec(pre.valid, pre.nodata_valid, 0)
        && (match pre.bg_raw {
            Some(bg) => (bg & dtype.width_mask_spec()) == bg,
            None => pre.valid =~= pre.nodata_valid,
        })
        && (forall|k: int| #![trigger pre.nan_payloads[k]] 0 <= k < pre.nan_payloads.len() ==>
            (pre.nan_payloads[k] & dtype.width_mask_spec()) == pre.nan_payloads[k])
        && (match pre.float_meta {
            Some(fm) => {
                let has_nan_nd = has_nodata && matches!(nodata, NodataValue::FloatNaN);
                (!has_nan_nd ==> fm.all_nans_canonical)
                && (has_nan_nd && !fm.all_nans_canonical
                    ==> pre.nan_payloads.len() == count_false_from_spec(pre.nodata_valid, 0))
                && (!(has_nan_nd && !fm.all_nans_canonical) ==> pre.nan_payloads.len() == 0)
                && (fm.is_decimal_scale && !fm.all_ulp_zero ==> (
                    pre.ulp_errs.len() == n
                    && forall|k: int| #![trigger pre.ulp_errs[k]] 0 <= k < n ==> (
                        (pre.valid[k] ==> in_signed_width(pre.ulp_errs[k], dtype.bit_width_spec()))
                        && (!pre.valid[k] ==> pre.ulp_errs[k] == 0i64)
                    )
                ))
                && (!(fm.is_decimal_scale && !fm.all_ulp_zero) ==> pre.ulp_errs.len() == 0)
                && (fm.is_sign_mag ==> pre.float_signs.len() == n)
                && (!fm.is_sign_mag ==> pre.float_signs.len() == 0)
            }
            None => pre.nan_payloads.len() == 0 && pre.ulp_errs.len() == 0 && pre.float_signs.len() == 0,
        })
        && (forall|k: int| #![trigger vals[k]] 0 <= k < n && pre.valid[k] ==>
            in_signed_width(vals[k], pre.eff_width))
        && (forall|rec_vals: Seq<i64>|
            #![trigger reconstruct_lp_elements_spec(pre, rec_vals, dtype, nodata)]
            eq_on_valid(rec_vals, vals, pre.valid)
            ==> reconstruct_lp_elements_spec(pre, rec_vals, dtype, nodata) == Some(raw_perm))
}

#[allow(clippy::too_many_arguments)]
fn map_float_decimal_verified(
    raw_perm: &[u64],
    nd_vec: Vec<bool>,
    valid: Vec<bool>,
    payloads_vec: Vec<u64>,
    has_nodata: bool,
    bg_opt: Option<u64>,
    canon_flag: bool,
    dtype: Dtype,
    nodata: NodataValue,
    sb_hint: u64,
    q_hint: &[i64],
    qw_hint: u32,
) -> (res: (LpPreamble, Vec<i64>))
    requires
        dtype.is_float_spec(),
        nodata.wf_for_dtype_spec(dtype),
        nd_vec@.len() == raw_perm@.len(),
        valid@.len() == raw_perm@.len(),
        q_hint@.len() == raw_perm@.len(),
        !has_nodata ==> forall|i: int| #![trigger nd_vec@[i]] 0 <= i < nd_vec@.len() ==> nd_vec@[i],
        check_fg_subset_spec(valid@, nd_vec@, 0),
        match bg_opt {
            Some(bg) => (
                (bg & dtype.width_mask_spec()) == bg
                && forall|j: int| #![trigger valid@[j]] 0 <= j < valid@.len() ==>
                    valid@[j] == (nd_vec@[j] && raw_perm@[j] != bg)
            ),
            None => valid@ =~= nd_vec@,
        },
        forall|i: int| #![trigger raw_perm@[i]] #![trigger nd_vec@[i]] 0 <= i < raw_perm@.len() ==> (
            (raw_perm@[i] & dtype.width_mask_spec()) == raw_perm@[i]
            && (!nd_vec@[i] ==> is_lp_masked_raw_spec(dtype, nodata, raw_perm@[i]))
        ),
        !(has_nodata && matches!(nodata, NodataValue::FloatNaN)) ==> canon_flag,
        (has_nodata && matches!(nodata, NodataValue::FloatNaN)) ==> (
            (canon_flag ==> forall|i: int| #![trigger raw_perm@[i]] #![trigger nd_vec@[i]] 0 <= i < raw_perm@.len() && !nd_vec@[i] ==>
                raw_perm@[i] == canonical_nan_bits_spec(dtype))
            && (!canon_flag ==> (
                payloads_vec@.len() == count_false_from_spec(nd_vec@, 0)
                && (forall|i: int| #![trigger raw_perm@[i]] #![trigger nd_vec@[i]] 0 <= i < raw_perm@.len() && !nd_vec@[i] ==> (
                    (count_invalid_before(nd_vec@, i) as int) < payloads_vec@.len()
                    && payloads_vec@[count_invalid_before(nd_vec@, i) as int] == raw_perm@[i]
                ))
            ))
        ),
        !(has_nodata && matches!(nodata, NodataValue::FloatNaN) && !canon_flag) ==> payloads_vec@.len() == 0,
        forall|k: int| #![trigger payloads_vec@[k]] 0 <= k < payloads_vec@.len() ==>
            (payloads_vec@[k] & dtype.width_mask_spec()) == payloads_vec@[k],
    ensures
        mapped_subchunk_ok(
            res.0.spec_view(),
            res.1@,
            raw_perm@,
            nd_vec@,
            has_nodata,
            bg_opt,
            dtype,
            nodata,
        ),
{
    let n = raw_perm.len();
    let w = dtype.bit_width();
    let wm = dtype.width_mask();
    let scale_bits: u64 = sb_hint & wm;
    proof {
        assert(((sb_hint & wm) & wm) == (sb_hint & wm)) by (bit_vector);
    }
    let eff_width: u32 = if qw_hint < 1 {
        1
    } else if qw_hint > 64 {
        64
    } else {
        qw_hint
    };
    let ghost valid_seq = valid@;
    let ghost nd_seq = nd_vec@;
    let ghost pay_seq = payloads_vec@;
    let mut vals: Vec<i64> = Vec::with_capacity(n);
    let mut ulp_errs: Vec<i64> = Vec::with_capacity(n);
    let mut all_ulp_zero = true;
    let mut idx: usize = 0;
    while idx < n
        invariant
            0 <= idx <= n,
            n == raw_perm@.len(),
            valid@.len() == n,
            q_hint@.len() == n,
            dtype.is_float_spec(),
            w == dtype.bit_width_spec(),
            1 <= eff_width <= 64,
            (scale_bits & dtype.width_mask_spec()) == scale_bits,
            vals@.len() == idx,
            ulp_errs@.len() == idx,
            forall|k: int| #![trigger vals@[k]] 0 <= k < idx ==> (
                (valid@[k] ==> in_signed_width(vals@[k], eff_width))
                && (!valid@[k] ==> vals@[k] == 0i64)
            ),
            forall|k: int| #![trigger ulp_errs@[k]] 0 <= k < idx ==> (
                (valid@[k] ==> (
                    in_signed_width(ulp_errs@[k], w)
                    && ulp_errs@[k] == crate::subexp::wrap_sub_spec(
                        crate::float_map::total_order_encode_spec(raw_perm@[k], w),
                        crate::float_map::total_order_encode_spec(
                            crate::float_map::soft_ieee_mul_i64_spec(vals@[k], scale_bits, dtype),
                            w,
                        ),
                        w,
                    )
                ))
                && (!valid@[k] ==> ulp_errs@[k] == 0i64)
            ),
            all_ulp_zero ==> forall|k: int| #![trigger ulp_errs@[k]] #![trigger vals@[k]] 0 <= k < idx && valid@[k] ==> (
                ulp_errs@[k] == 0i64
                && crate::float_map::soft_ieee_mul_i64_spec(vals@[k], scale_bits, dtype) == raw_perm@[k]
            ),
        decreases n - idx,
    {
        let ghost pre_vals = vals@;
        let ghost pre_ulps = ulp_errs@;
        if valid[idx] {
            #[cfg_attr(verus_only, verifier::truncate)]
            let q_u64 = q_hint[idx] as u64;
            let q = sign_extend(q_u64, eff_width);
            let hat = soft_ieee_mul_i64(q, scale_bits, dtype);
            let r = raw_perm[idx];
            let ord_r = total_order_encode(r, w);
            let ord_h = total_order_encode(hat, w);
            let err = wrap_sub(ord_r, ord_h, w);
            if err != 0 || hat != r {
                all_ulp_zero = false;
            }
            vals.push(q);
            ulp_errs.push(err);
            proof {
                assert(vals@ =~= pre_vals.push(q));
                assert(ulp_errs@ =~= pre_ulps.push(err));
            }
        } else {
            vals.push(0);
            ulp_errs.push(0);
            proof {
                assert(vals@ =~= pre_vals.push(0i64));
                assert(ulp_errs@ =~= pre_ulps.push(0i64));
            }
        }
        idx += 1;
    }
    let final_ulps: Vec<i64> = if all_ulp_zero { Vec::new() } else { ulp_errs };
    let fmeta = FloatTransformMeta {
        tz: 0,
        e_min: 0,
        eff_width,
        all_nans_canonical: canon_flag,
        is_decimal_scale: true,
        is_sign_mag: false,
        scale_bits,
        all_ulp_zero,
    };
    let pre = LpPreamble {
        has_nodata,
        nodata_valid: nd_vec,
        bg_raw: bg_opt,
        valid,
        eff_width,
        float_meta: Some(fmeta),
        int_step: 1u64,
        nan_payloads: payloads_vec,
        ulp_errs: final_ulps,
        float_signs: Vec::new(),
    };
    proof {
        reveal(mapped_subchunk_ok);
        let ps = pre.spec_view();
        assert(ps.valid == valid_seq && ps.nodata_valid == nd_seq && ps.nan_payloads == pay_seq);
        assert forall|rec_vals: Seq<i64>|
            #![trigger reconstruct_lp_elements_spec(ps, rec_vals, dtype, nodata)]
            eq_on_valid(rec_vals, vals@, ps.valid)
        implies reconstruct_lp_elements_spec(ps, rec_vals, dtype, nodata) == Some(raw_perm@)
        by {
            reveal(eq_on_valid);
            reveal(reconstruct_lp_elements_spec);
            assert(rec_vals.len() == n);
            match ps.bg_raw {
                Some(bg) => {
                    let fg_target = Seq::new(n as nat, |k: int| {
                        if ps.valid[k] { raw_perm@[k] } else { 0u64 }
                    });
                    assert forall|k: int| #![trigger fg_target[k]] 0 <= k < n
                    implies float_inverse_at_spec(
                        rec_vals, ps.valid, dtype, NodataValue::None, fmeta, Seq::empty(), ps.ulp_errs, ps.float_signs, k,
                    ) == Some(fg_target[k]) by {
                        if ps.valid[k] {
                            let rvk = rec_vals[k];
                            assert(rvk == vals@[k]);
                            lemma_decimal_scale_elem_roundtrip(
                                raw_perm@[k], vals@[k], scale_bits, dtype,
                            );
                        }
                    };
                    lemma_collect_float_inverse_ok(
                        rec_vals, ps.valid, dtype, NodataValue::None, fmeta, Seq::empty(), ps.ulp_errs, ps.float_signs, fg_target, 0,
                    );
                    assert(fg_target.subrange(0, n as int) =~= fg_target);
                    let def_nd = default_nodata_bits_spec(dtype, nodata);
                    let use_pay = matches!(nodata, NodataValue::FloatNaN) && !fmeta.all_nans_canonical;
                    lemma_merge_float_bg_exact(
                        Seq::empty(), raw_perm@, ps.nodata_valid, ps.valid, fg_target,
                        ps.nan_payloads, use_pay, def_nd, bg, 0nat, 0int,
                    );
                }
                None => {
                    assert(ps.valid =~= ps.nodata_valid);
                    assert forall|k: int| #![trigger raw_perm@[k]] 0 <= k < n
                    implies float_inverse_at_spec(
                        rec_vals, ps.valid, dtype, nodata, fmeta, ps.nan_payloads, ps.ulp_errs, ps.float_signs, k,
                    ) == Some(raw_perm@[k]) by {
                        if ps.valid[k] {
                            let rvk = rec_vals[k];
                            assert(rvk == vals@[k]);
                            lemma_decimal_scale_elem_roundtrip(
                                raw_perm@[k], vals@[k], scale_bits, dtype,
                            );
                        } else {
                            assert(has_nodata);
                            assert(is_lp_masked_raw_spec(dtype, nodata, raw_perm@[k]));
                        }
                    };
                    lemma_collect_float_inverse_ok(
                        rec_vals, ps.valid, dtype, nodata, fmeta, ps.nan_payloads, ps.ulp_errs, ps.float_signs, raw_perm@, 0,
                    );
                    assert(raw_perm@.subrange(0, n as int) =~= raw_perm@);
                }
            }
        };
    }
    (pre, vals)
}

#[allow(clippy::too_many_arguments)]
fn map_float_tz_squeeze_verified(
    raw_perm: &[u64],
    nd_vec: Vec<bool>,
    valid: Vec<bool>,
    payloads_vec: Vec<u64>,
    has_nodata: bool,
    bg_opt: Option<u64>,
    canon_flag: bool,
    dtype: Dtype,
    nodata: NodataValue,
    tz_try: u32,
    emin_try: u32,
) -> (res: (LpPreamble, Vec<i64>))
    requires
        dtype.is_float_spec(),
        nodata.wf_for_dtype_spec(dtype),
        nd_vec@.len() == raw_perm@.len(),
        valid@.len() == raw_perm@.len(),
        !has_nodata ==> forall|i: int| #![trigger nd_vec@[i]] 0 <= i < nd_vec@.len() ==> nd_vec@[i],
        check_fg_subset_spec(valid@, nd_vec@, 0),
        match bg_opt {
            Some(bg) => (
                (bg & dtype.width_mask_spec()) == bg
                && forall|j: int| #![trigger valid@[j]] 0 <= j < valid@.len() ==>
                    valid@[j] == (nd_vec@[j] && raw_perm@[j] != bg)
            ),
            None => valid@ =~= nd_vec@,
        },
        forall|i: int| #![trigger raw_perm@[i]] #![trigger nd_vec@[i]] 0 <= i < raw_perm@.len() ==> (
            (raw_perm@[i] & dtype.width_mask_spec()) == raw_perm@[i]
            && (!nd_vec@[i] ==> is_lp_masked_raw_spec(dtype, nodata, raw_perm@[i]))
        ),
        !(has_nodata && matches!(nodata, NodataValue::FloatNaN)) ==> canon_flag,
        (has_nodata && matches!(nodata, NodataValue::FloatNaN)) ==> (
            (canon_flag ==> forall|i: int| #![trigger raw_perm@[i]] #![trigger nd_vec@[i]] 0 <= i < raw_perm@.len() && !nd_vec@[i] ==>
                raw_perm@[i] == canonical_nan_bits_spec(dtype))
            && (!canon_flag ==> (
                payloads_vec@.len() == count_false_from_spec(nd_vec@, 0)
                && (forall|i: int| #![trigger raw_perm@[i]] #![trigger nd_vec@[i]] 0 <= i < raw_perm@.len() && !nd_vec@[i] ==> (
                    (count_invalid_before(nd_vec@, i) as int) < payloads_vec@.len()
                    && payloads_vec@[count_invalid_before(nd_vec@, i) as int] == raw_perm@[i]
                ))
            ))
        ),
        !(has_nodata && matches!(nodata, NodataValue::FloatNaN) && !canon_flag) ==> payloads_vec@.len() == 0,
        forall|k: int| #![trigger payloads_vec@[k]] 0 <= k < payloads_vec@.len() ==>
            (payloads_vec@[k] & dtype.width_mask_spec()) == payloads_vec@[k],
    ensures
        mapped_subchunk_ok(
            res.0.spec_view(),
            res.1@,
            raw_perm@,
            nd_vec@,
            has_nodata,
            bg_opt,
            dtype,
            nodata,
        ),
{
    let n = raw_perm.len();
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let eb = exp_bits(dtype);
    let ghost valid_seq = valid@;
    let ghost nd_seq = nd_vec@;
    let ghost pay_seq = payloads_vec@;
    let (tz, e_min) = if validate_tz_squeeze(raw_perm, valid.as_slice(), dtype, tz_try, emin_try) {
        (tz_try, emin_try)
    } else {
        proof {
            assert forall|j: int| #![trigger raw_perm@[j]] 0 <= j < raw_perm@.len() && valid@[j]
            implies tz_squeeze_pre_ok(raw_perm@[j], dtype, 0u32, 0u32) by {
                lemma_tz_squeeze_pre_zero(raw_perm@[j], dtype);
            };
            assert(1u32 << eb >= 1u32) by (bit_vector) requires eb <= 11u32;
        }
        (0u32, 0u32)
    };
    let eff_width: u32 = w - tz;
    proof {
        assert((1u64 << ((w - 1) as u32)) >= 1u64) by (bit_vector)
            requires w == 16u32 || w == 32u32 || w == 64u32;
        assert((e_min as u64) < (1u64 << eb)) by (bit_vector)
            requires eb <= 11u32, e_min < (1u32 << eb);
    }
    let mag_mask: u64 = (1u64 << (w - 1)) - 1;
    let m_eff: u32 = m - tz;
    proof {
        assert(m_eff <= 52);
        assert(eb <= 11);
        assert(((e_min as u64) << m_eff) >= 1u64 || e_min == 0u32) by (bit_vector)
            requires m_eff <= 52u32, eb <= 11u32, e_min < (1u32 << eb);
    }
    let offset_s: u64 = if e_min > 0 {
        ((e_min as u64) << m_eff) - 1
    } else {
        0u64
    };
    let mut vals: Vec<i64> = Vec::with_capacity(n);
    let mut idx: usize = 0;
    while idx < n
        invariant
            0 <= idx <= n,
            n == raw_perm@.len(),
            valid@.len() == n,
            dtype.is_float_spec(),
            w == dtype.bit_width_spec(),
            m == crate::float_map::mantissa_bits_spec(dtype),
            eb == crate::float_map::exp_bits_spec(dtype),
            tz <= m,
            e_min < (1u32 << eb),
            (e_min as u64) < (1u64 << eb),
            eff_width == (w - tz) as u32,
            m_eff == (m - tz) as u32,
            mag_mask == sub(1u64 << ((w - 1) as u32), 1u64),
            offset_s == (if e_min > 0 { sub((e_min as u64) << m_eff, 1u64) } else { 0u64 }),
            vals@.len() == idx,
            forall|j: int| #![trigger raw_perm@[j]] #![trigger nd_vec@[j]] 0 <= j < n ==> (
                (raw_perm@[j] & dtype.width_mask_spec()) == raw_perm@[j]
                && (valid@[j] ==> tz_squeeze_pre_ok(raw_perm@[j], dtype, tz, e_min))
            ),
            forall|k: int| #![trigger vals@[k]] #![trigger raw_perm@[k]] 0 <= k < idx && valid@[k] ==> (
                in_signed_width(vals@[k], eff_width)
                && tz_squeeze_inv_ok(raw_perm@[k], vals@[k], dtype, tz, e_min)
            ),
        decreases n - idx,
    {
        if valid[idx] {
            let r = raw_perm[idx];
            proof {
                assert(tz_squeeze_pre_ok(r, dtype, tz, e_min));
                reveal(tz_squeeze_pre_ok);
            }
            let sign: u64 = (r >> (w - 1)) & 1;
            let mag_s: u64 = (r & mag_mask) >> tz;
            let mag_sq: u64 = if mag_s == 0 { 0 } else { mag_s - offset_s };
            let v: i64 = if sign == 0 {
                mag_sq as i64
            } else {
                !(mag_sq as i64)
            };
            proof {
                reveal(tz_squeeze_pre_ok);
                reveal(tz_squeeze_inv_ok);
                lemma_tz_squeeze_elem_roundtrip(r, dtype, tz, e_min);
            }
            vals.push(v);
        } else {
            vals.push(0);
        }
        idx += 1;
    }
    let fmeta = FloatTransformMeta {
        tz,
        e_min,
        eff_width,
        all_nans_canonical: canon_flag,
        is_decimal_scale: false,
        is_sign_mag: false,
        scale_bits: 0,
        all_ulp_zero: true,
    };
    let pre = LpPreamble {
        has_nodata,
        nodata_valid: nd_vec,
        bg_raw: bg_opt,
        valid,
        eff_width,
        float_meta: Some(fmeta),
        int_step: 1u64,
        nan_payloads: payloads_vec,
        ulp_errs: Vec::new(),
        float_signs: Vec::new(),
    };
    proof {
        reveal(mapped_subchunk_ok);
        let ps = pre.spec_view();
        assert(ps.valid == valid_seq && ps.nodata_valid == nd_seq && ps.nan_payloads == pay_seq);
        assert forall|rec_vals: Seq<i64>|
            #![trigger reconstruct_lp_elements_spec(ps, rec_vals, dtype, nodata)]
            eq_on_valid(rec_vals, vals@, ps.valid)
        implies reconstruct_lp_elements_spec(ps, rec_vals, dtype, nodata) == Some(raw_perm@)
        by {
            reveal(eq_on_valid);
            reveal(reconstruct_lp_elements_spec);
            assert(rec_vals.len() == n);
            match ps.bg_raw {
                Some(bg) => {
                    let fg_target = Seq::new(n as nat, |k: int| {
                        if ps.valid[k] { raw_perm@[k] } else { 0u64 }
                    });
                    assert forall|k: int| #![trigger fg_target[k]] 0 <= k < n
                    implies float_inverse_at_spec(
                        rec_vals, ps.valid, dtype, NodataValue::None, fmeta, Seq::empty(), ps.ulp_errs, ps.float_signs, k,
                    ) == Some(fg_target[k]) by {
                        if ps.valid[k] {
                            let rvk = rec_vals[k];
                            assert(rvk == vals@[k]);
                            assert(tz_squeeze_inv_ok(raw_perm@[k], vals@[k], dtype, tz, e_min));
                            reveal(tz_squeeze_inv_ok);
                        }
                    };
                    lemma_collect_float_inverse_ok(
                        rec_vals, ps.valid, dtype, NodataValue::None, fmeta, Seq::empty(), ps.ulp_errs, ps.float_signs, fg_target, 0,
                    );
                    assert(fg_target.subrange(0, n as int) =~= fg_target);
                    let def_nd = default_nodata_bits_spec(dtype, nodata);
                    let use_pay = matches!(nodata, NodataValue::FloatNaN) && !fmeta.all_nans_canonical;
                    lemma_merge_float_bg_exact(
                        Seq::empty(), raw_perm@, ps.nodata_valid, ps.valid, fg_target,
                        ps.nan_payloads, use_pay, def_nd, bg, 0nat, 0int,
                    );
                }
                None => {
                    assert(ps.valid =~= ps.nodata_valid);
                    assert forall|k: int| #![trigger raw_perm@[k]] 0 <= k < n
                    implies float_inverse_at_spec(
                        rec_vals, ps.valid, dtype, nodata, fmeta, ps.nan_payloads, ps.ulp_errs, ps.float_signs, k,
                    ) == Some(raw_perm@[k]) by {
                        if ps.valid[k] {
                            let rvk = rec_vals[k];
                            assert(rvk == vals@[k]);
                            assert(tz_squeeze_inv_ok(raw_perm@[k], vals@[k], dtype, tz, e_min));
                            reveal(tz_squeeze_inv_ok);
                        } else {
                            assert(has_nodata);
                            assert(is_lp_masked_raw_spec(dtype, nodata, raw_perm@[k]));
                        }
                    };
                    lemma_collect_float_inverse_ok(
                        rec_vals, ps.valid, dtype, nodata, fmeta, ps.nan_payloads, ps.ulp_errs, ps.float_signs, raw_perm@, 0,
                    );
                    assert(raw_perm@.subrange(0, n as int) =~= raw_perm@);
                }
            }
        };
    }
    (pre, vals)
}

#[verifier::opaque]
pub open spec fn sign_mag_inv_ok(
    raw: u64,
    v: i64,
    sign_b: bool,
    dtype: Dtype,
    tz: u32,
    mag_ref: u64,
) -> bool {
    let w = dtype.bit_width_spec();
    let eff_w = (w - 1 - tz) as u32;
    let dec_sign: u64 = if sign_b { 1u64 } else { 0u64 };
    let mag_mask_s: u64 = ((1u64 << eff_w) - 1) as u64;
    let dec_mag_s: u64 =
        (crate::subexp::wrap_add_spec(v, mag_ref as i64, eff_w) as u64) & mag_mask_s;
    in_signed_width(v, eff_w) && (((dec_sign << ((w - 1) as u32)) | (dec_mag_s << tz)) == raw)
}

#[allow(clippy::too_many_arguments)]
fn map_float_sign_mag_verified(
    raw_perm: &[u64],
    nd_vec: Vec<bool>,
    valid: Vec<bool>,
    payloads_vec: Vec<u64>,
    has_nodata: bool,
    bg_opt: Option<u64>,
    canon_flag: bool,
    dtype: Dtype,
    nodata: NodataValue,
    tz_try: u32,
    mag_ref_try: u64,
) -> (res: (LpPreamble, Vec<i64>))
    requires
        dtype.is_float_spec(),
        nodata.wf_for_dtype_spec(dtype),
        nd_vec@.len() == raw_perm@.len(),
        valid@.len() == raw_perm@.len(),
        !has_nodata ==> forall|i: int| #![trigger nd_vec@[i]] 0 <= i < nd_vec@.len() ==> nd_vec@[i],
        check_fg_subset_spec(valid@, nd_vec@, 0),
        match bg_opt {
            Some(bg) => (
                (bg & dtype.width_mask_spec()) == bg
                && forall|j: int| #![trigger valid@[j]] 0 <= j < valid@.len() ==>
                    valid@[j] == (nd_vec@[j] && raw_perm@[j] != bg)
            ),
            None => valid@ =~= nd_vec@,
        },
        forall|i: int| #![trigger raw_perm@[i]] #![trigger nd_vec@[i]] 0 <= i < raw_perm@.len() ==> (
            (raw_perm@[i] & dtype.width_mask_spec()) == raw_perm@[i]
            && (!nd_vec@[i] ==> is_lp_masked_raw_spec(dtype, nodata, raw_perm@[i]))
        ),
        !(has_nodata && matches!(nodata, NodataValue::FloatNaN)) ==> canon_flag,
        (has_nodata && matches!(nodata, NodataValue::FloatNaN)) ==> (
            (canon_flag ==> forall|i: int| #![trigger raw_perm@[i]] #![trigger nd_vec@[i]] 0 <= i < raw_perm@.len() && !nd_vec@[i] ==>
                raw_perm@[i] == canonical_nan_bits_spec(dtype))
            && (!canon_flag ==> (
                payloads_vec@.len() == count_false_from_spec(nd_vec@, 0)
                && (forall|i: int| #![trigger raw_perm@[i]] #![trigger nd_vec@[i]] 0 <= i < raw_perm@.len() && !nd_vec@[i] ==> (
                    (count_invalid_before(nd_vec@, i) as int) < payloads_vec@.len()
                    && payloads_vec@[count_invalid_before(nd_vec@, i) as int] == raw_perm@[i]
                ))
            ))
        ),
        !(has_nodata && matches!(nodata, NodataValue::FloatNaN) && !canon_flag) ==> payloads_vec@.len() == 0,
        forall|k: int| #![trigger payloads_vec@[k]] 0 <= k < payloads_vec@.len() ==>
            (payloads_vec@[k] & dtype.width_mask_spec()) == payloads_vec@[k],
    ensures
        mapped_subchunk_ok(
            res.0.spec_view(),
            res.1@,
            raw_perm@,
            nd_vec@,
            has_nodata,
            bg_opt,
            dtype,
            nodata,
        ),
{
    let n = raw_perm.len();
    let w = dtype.bit_width();
    let ghost valid_seq = valid@;
    let ghost nd_seq = nd_vec@;
    let ghost pay_seq = payloads_vec@;
    let tz: u32 = if validate_tz_squeeze(raw_perm, valid.as_slice(), dtype, tz_try, 0) {
        tz_try
    } else {
        proof {
            assert forall|j: int| #![trigger raw_perm@[j]] 0 <= j < raw_perm@.len() && valid@[j]
            implies tz_squeeze_pre_ok(raw_perm@[j], dtype, 0u32, 0u32) by {
                lemma_tz_squeeze_pre_zero(raw_perm@[j], dtype);
            };
        }
        0u32
    };
    let eff_width: u32 = w - 1 - tz;
    proof {
        let m = crate::float_map::mantissa_bits_spec(dtype);
        assert((1u64 << ((w - 1) as u32)) >= 1u64 && (1u64 << eff_width) >= 1u64) by (bit_vector)
            requires
                (w == 16 && m == 10) || (w == 16 && m == 7) || (w == 32 && m == 23) || (w == 64 && m == 52),
                tz <= m,
                eff_width == (w - 1 - tz) as u32;
    }
    let mag_mask: u64 = (1u64 << (w - 1)) - 1;
    let ref_mask: u64 = (1u64 << eff_width) - 1;
    let mag_ref: u64 = mag_ref_try & ref_mask;
    proof {
        assert(mag_ref < (1u64 << eff_width)) by (bit_vector)
            requires eff_width < 64u32, ref_mask == sub(1u64 << eff_width, 1u64), mag_ref == (mag_ref_try & ref_mask);
    }
    #[cfg_attr(verus_only, verifier::truncate)]
    let ref_i64: i64 = mag_ref as i64;

    let mut vals: Vec<i64> = Vec::with_capacity(n);
    let mut signs: Vec<bool> = Vec::with_capacity(n);
    let mut hold_sign = false;
    let mut idx: usize = 0;
    while idx < n
        invariant
            0 <= idx <= n,
            n == raw_perm@.len(),
            valid@.len() == n,
            dtype.is_float_spec(),
            w == dtype.bit_width_spec(),
            tz <= crate::float_map::mantissa_bits_spec(dtype),
            eff_width == (w - 1 - tz) as u32,
            1 <= eff_width <= 63,
            mag_mask == sub(1u64 << ((w - 1) as u32), 1u64),
            mag_ref < (1u64 << eff_width),
            ref_i64 == mag_ref as i64,
            vals@.len() == idx,
            signs@.len() == idx,
            forall|j: int| #![trigger raw_perm@[j]] 0 <= j < n ==> (
                (raw_perm@[j] & dtype.width_mask_spec()) == raw_perm@[j]
                && (valid@[j] ==> tz_squeeze_pre_ok(raw_perm@[j], dtype, tz, 0u32))
            ),
            forall|k: int| #![trigger vals@[k]] #![trigger signs@[k]] #![trigger raw_perm@[k]]
                0 <= k < idx && valid@[k] ==> (
                    in_signed_width(vals@[k], eff_width)
                    && sign_mag_inv_ok(raw_perm@[k], vals@[k], signs@[k], dtype, tz, mag_ref)
                ),
        decreases n - idx,
    {
        if valid[idx] {
            let r = raw_perm[idx];
            proof {
                assert(tz_squeeze_pre_ok(r, dtype, tz, 0u32));
                reveal(tz_squeeze_pre_ok);
            }
            let sign_b: bool = ((r >> (w - 1)) & 1) != 0;
            hold_sign = sign_b;
            let mag_s: u64 = (r & mag_mask) >> tz;
            #[cfg_attr(verus_only, verifier::truncate)]
            let ms_i64: i64 = mag_s as i64;
            let v: i64 = wrap_sub(ms_i64, ref_i64, eff_width);
            proof {
                reveal(sign_mag_inv_ok);
                lemma_sign_mag_elem_roundtrip(r, dtype, tz, mag_ref);
            }
            vals.push(v);
            signs.push(sign_b);
        } else {
            vals.push(0);
            signs.push(hold_sign);
        }
        idx += 1;
    }

    let fmeta = FloatTransformMeta {
        tz,
        e_min: 0,
        eff_width,
        all_nans_canonical: canon_flag,
        is_decimal_scale: false,
        is_sign_mag: true,
        scale_bits: mag_ref,
        all_ulp_zero: true,
    };
    let pre = LpPreamble {
        has_nodata,
        nodata_valid: nd_vec,
        bg_raw: bg_opt,
        valid,
        eff_width,
        float_meta: Some(fmeta),
        int_step: 1u64,
        nan_payloads: payloads_vec,
        ulp_errs: Vec::new(),
        float_signs: signs,
    };
    proof {
        reveal(mapped_subchunk_ok);
        let ps = pre.spec_view();
        assert(ps.valid == valid_seq && ps.nodata_valid == nd_seq && ps.nan_payloads == pay_seq);
        assert forall|rec_vals: Seq<i64>|
            #![trigger reconstruct_lp_elements_spec(ps, rec_vals, dtype, nodata)]
            eq_on_valid(rec_vals, vals@, ps.valid)
        implies reconstruct_lp_elements_spec(ps, rec_vals, dtype, nodata) == Some(raw_perm@)
        by {
            reveal(eq_on_valid);
            reveal(reconstruct_lp_elements_spec);
            assert(rec_vals.len() == n);
            match ps.bg_raw {
                Some(bg) => {
                    let fg_target = Seq::new(n as nat, |k: int| {
                        if ps.valid[k] { raw_perm@[k] } else { 0u64 }
                    });
                    assert forall|k: int| #![trigger fg_target[k]] 0 <= k < n
                    implies float_inverse_at_spec(
                        rec_vals, ps.valid, dtype, NodataValue::None, fmeta, Seq::empty(), ps.ulp_errs, ps.float_signs, k,
                    ) == Some(fg_target[k]) by {
                        if ps.valid[k] {
                            let rvk = rec_vals[k];
                            assert(rvk == vals@[k]);
                            assert(sign_mag_inv_ok(raw_perm@[k], vals@[k], ps.float_signs[k], dtype, tz, mag_ref));
                            reveal(sign_mag_inv_ok);
                        }
                    };
                    lemma_collect_float_inverse_ok(
                        rec_vals, ps.valid, dtype, NodataValue::None, fmeta, Seq::empty(), ps.ulp_errs, ps.float_signs, fg_target, 0,
                    );
                    assert(fg_target.subrange(0, n as int) =~= fg_target);
                    let def_nd = default_nodata_bits_spec(dtype, nodata);
                    let use_pay = matches!(nodata, NodataValue::FloatNaN) && !fmeta.all_nans_canonical;
                    lemma_merge_float_bg_exact(
                        Seq::empty(), raw_perm@, ps.nodata_valid, ps.valid, fg_target,
                        ps.nan_payloads, use_pay, def_nd, bg, 0nat, 0int,
                    );
                }
                None => {
                    assert(ps.valid =~= ps.nodata_valid);
                    assert forall|k: int| #![trigger raw_perm@[k]] 0 <= k < n
                    implies float_inverse_at_spec(
                        rec_vals, ps.valid, dtype, nodata, fmeta, ps.nan_payloads, ps.ulp_errs, ps.float_signs, k,
                    ) == Some(raw_perm@[k]) by {
                        if ps.valid[k] {
                            let rvk = rec_vals[k];
                            assert(rvk == vals@[k]);
                            assert(sign_mag_inv_ok(raw_perm@[k], vals@[k], ps.float_signs[k], dtype, tz, mag_ref));
                            reveal(sign_mag_inv_ok);
                        } else {
                            assert(has_nodata);
                            assert(is_lp_masked_raw_spec(dtype, nodata, raw_perm@[k]));
                        }
                    };
                    lemma_collect_float_inverse_ok(
                        rec_vals, ps.valid, dtype, nodata, fmeta, ps.nan_payloads, ps.ulp_errs, ps.float_signs, raw_perm@, 0,
                    );
                    assert(raw_perm@.subrange(0, n as int) =~= raw_perm@);
                }
            }
        };
    }
    (pre, vals)
}

fn map_int_lossless_verified(
    raw_perm: &[u64],
    nd_vec: Vec<bool>,
    valid: Vec<bool>,
    has_nodata: bool,
    bg_opt: Option<u64>,
    dtype: Dtype,
    nodata: NodataValue,
) -> (res: (LpPreamble, Vec<i64>))
    requires
        !dtype.is_float_spec(),
        nodata.wf_for_dtype_spec(dtype),
        nd_vec@.len() == raw_perm@.len(),
        valid@.len() == raw_perm@.len(),
        !has_nodata ==> forall|i: int| #![trigger nd_vec@[i]] 0 <= i < nd_vec@.len() ==> nd_vec@[i],
        check_fg_subset_spec(valid@, nd_vec@, 0),
        match bg_opt {
            Some(bg) => (
                (bg & dtype.width_mask_spec()) == bg
                && forall|j: int| #![trigger valid@[j]] 0 <= j < valid@.len() ==>
                    valid@[j] == (nd_vec@[j] && raw_perm@[j] != bg)
            ),
            None => valid@ =~= nd_vec@,
        },
        forall|i: int| #![trigger raw_perm@[i]] #![trigger nd_vec@[i]] 0 <= i < raw_perm@.len() ==> (
            (raw_perm@[i] & dtype.width_mask_spec()) == raw_perm@[i]
            && (!nd_vec@[i] ==> nodata.is_nodata_raw_spec(dtype, raw_perm@[i]))
        ),
    ensures
        mapped_subchunk_ok(
            res.0.spec_view(),
            res.1@,
            raw_perm@,
            nd_vec@,
            has_nodata,
            bg_opt,
            dtype,
            nodata,
        ),
{
    let n = raw_perm.len();
    let eff_width = dtype.bit_width();
    let ghost valid_seq = valid@;
    let ghost nd_seq = nd_vec@;
    let mut vals: Vec<i64> = Vec::with_capacity(n);
    let mut idx: usize = 0;
    while idx < n
        invariant
            0 <= idx <= n,
            n == raw_perm@.len(),
            valid@.len() == n,
            !dtype.is_float_spec(),
            eff_width == dtype.bit_width_spec(),
            vals@.len() == idx,
            forall|k: int| #![trigger vals@[k]] 0 <= k < idx && valid@[k] ==> (
                in_signed_width(vals@[k], eff_width)
                && vals@[k] == crate::dtype::int_raw_to_signed_spec(dtype, raw_perm@[k])
            ),
        decreases n - idx,
    {
        if valid[idx] {
            vals.push(int_raw_to_signed(dtype, raw_perm[idx]));
        } else {
            vals.push(0);
        }
        idx += 1;
    }
    let pre = LpPreamble {
        has_nodata,
        nodata_valid: nd_vec,
        bg_raw: bg_opt,
        valid,
        eff_width,
        float_meta: None,
        int_step: 1u64,
        nan_payloads: Vec::new(),
        ulp_errs: Vec::new(),
        float_signs: Vec::new(),
    };
    proof {
        reveal(mapped_subchunk_ok);
        let ps = pre.spec_view();
        assert(ps.valid == valid_seq && ps.nodata_valid == nd_seq);
        assert forall|rec_vals: Seq<i64>|
            #![trigger reconstruct_lp_elements_spec(ps, rec_vals, dtype, nodata)]
            eq_on_valid(rec_vals, vals@, ps.valid)
        implies reconstruct_lp_elements_spec(ps, rec_vals, dtype, nodata) == Some(raw_perm@)
        by {
            reveal(eq_on_valid);
            reveal(reconstruct_lp_elements_spec);
            assert(rec_vals.len() == n);
            let nodata_bits: u64 = match nodata {
                NodataValue::Bits(b) => b,
                _ => 0u64,
            };
            let bg_fill: u64 = match ps.bg_raw {
                Some(b) => b,
                None => nodata_bits,
            };
            let out_seq = Seq::new(n as nat, |k: int| {
                if !ps.nodata_valid[k] {
                    nodata_bits
                } else if !ps.valid[k] {
                    bg_fill
                } else {
                    crate::quant::int_quant_inverse_spec(dtype, rec_vals[k], ps.int_step)
                }
            });
            assert forall|k: int| #![trigger out_seq[k]] 0 <= k < n implies out_seq[k] == raw_perm@[k] by {
                if !ps.nodata_valid[k] {
                    assert(has_nodata);
                    assert(nodata.is_nodata_raw_spec(dtype, raw_perm@[k]));
                } else if !ps.valid[k] {
                    assert(ps.bg_raw.is_some());
                } else {
                    let rvk = rec_vals[k];
                    assert(rvk == vals@[k]);
                    lemma_int_raw_signed_roundtrip(dtype, raw_perm@[k]);
                    assert(raw_perm@[k] == (raw_perm@[k] & dtype.width_mask_spec()));
                }
            };
            assert(out_seq =~= raw_perm@);
        };
    }
    (pre, vals)
}

fn clone_u64_slice_exec(src: &[u64]) -> (out: Vec<u64>)
    ensures
        out@ == src@,
{
    let n = src.len();
    let mut out: Vec<u64> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == src@.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == src@[k],
        decreases n - i,
    {
        out.push(src[i]);
        i += 1;
    }
    proof { assert(out@ =~= src@); }
    out
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn map_subchunk_lossless_verified(
    raw_perm: &[u64],
    nodata_valid: &[bool],
    has_nodata: bool,
    bg_opt: Option<u64>,
    nan_payloads: &[u64],
    all_nans_canonical: bool,
    dtype: Dtype,
    nodata: NodataValue,
    enable_decimal: bool,
    sign_mag_mode: u8,
) -> (res: (LpPreamble, Vec<i64>, Option<(LpPreamble, Vec<i64>)>))
    requires
        raw_perm@.len() == nodata_valid@.len(),
        nodata.wf_for_dtype_spec(dtype),
        !has_nodata ==> forall|i: int| #![trigger nodata_valid@[i]] 0 <= i < nodata_valid@.len() ==> nodata_valid@[i],
        match bg_opt {
            Some(bg) => (bg & dtype.width_mask_spec()) == bg,
            None => true,
        },
        forall|i: int| #![trigger raw_perm@[i]] #![trigger nodata_valid@[i]] 0 <= i < raw_perm@.len() ==> (
            (raw_perm@[i] & dtype.width_mask_spec()) == raw_perm@[i]
            && (!nodata_valid@[i] ==> is_lp_masked_raw_spec(dtype, nodata, raw_perm@[i]))
        ),
        (dtype.is_float_spec() && has_nodata && matches!(nodata, NodataValue::FloatNaN)) ==> (
            (all_nans_canonical ==> forall|i: int| #![trigger raw_perm@[i]] #![trigger nodata_valid@[i]] 0 <= i < raw_perm@.len() && !nodata_valid@[i] ==>
                raw_perm@[i] == canonical_nan_bits_spec(dtype))
            && (!all_nans_canonical ==> (
                nan_payloads@.len() == count_false_from_spec(nodata_valid@, 0)
                && (forall|k: int| #![trigger nan_payloads@[k]] 0 <= k < nan_payloads@.len() ==>
                    (nan_payloads@[k] & dtype.width_mask_spec()) == nan_payloads@[k])
                && (forall|i: int| #![trigger raw_perm@[i]] #![trigger nodata_valid@[i]] 0 <= i < raw_perm@.len() && !nodata_valid@[i] ==> (
                    (count_invalid_before(nodata_valid@, i) as int) < nan_payloads@.len()
                    && nan_payloads@[count_invalid_before(nodata_valid@, i) as int] == raw_perm@[i]
                ))
            ))
        ),
        !(dtype.is_float_spec() && has_nodata && matches!(nodata, NodataValue::FloatNaN) && !all_nans_canonical)
            ==> nan_payloads@.len() == 0,
    ensures
        mapped_subchunk_ok(
            res.0.spec_view(),
            res.1@,
            raw_perm@,
            nodata_valid@,
            has_nodata,
            bg_opt,
            dtype,
            nodata,
        ),
        match res.2 {
            Some(alt) => mapped_subchunk_ok(
                alt.0.spec_view(),
                alt.1@,
                raw_perm@,
                nodata_valid@,
                has_nodata,
                bg_opt,
                dtype,
                nodata,
            ),
            None => true,
        },
{
    let n = raw_perm.len();
    let nd_vec = clone_bool_slice(nodata_valid);
    let valid: Vec<bool> = match bg_opt {
        Some(bg) => {
            let mut fg: Vec<bool> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    n == raw_perm@.len(),
                    nodata_valid@.len() == n,
                    fg@.len() == i,
                    forall|j: int| #![trigger fg@[j]] 0 <= j < i ==>
                        fg@[j] == (nodata_valid@[j] && raw_perm@[j] != bg),
                decreases n - i,
            {
                fg.push(nodata_valid[i] && raw_perm[i] != bg);
                i += 1;
            }
            fg
        }
        None => clone_bool_slice(nodata_valid),
    };
    proof {
        assert(valid@.len() == n && nd_vec@.len() == n);
        lemma_check_fg_subset_from(valid@, nd_vec@, 0);
    }

    if dtype.is_float() {
        let payloads_vec = clone_u64_slice_exec(nan_payloads);
        let has_nan_nd = has_nodata && matches!(nodata, NodataValue::FloatNaN);
        let canon_flag = if has_nan_nd { all_nans_canonical } else { true };
        let hint = float_lossless_hint(
            raw_perm,
            valid.as_slice(),
            dtype,
            enable_decimal,
            sign_mag_mode,
        );
        match hint {
            FloatLosslessHint::Decimal {
                scale_bits: sb_hint,
                qvals: q_hint,
                q_width: qw_hint,
            } if q_hint.len() == n => {
                let (p, v) = map_float_decimal_verified(
                    raw_perm,
                    nd_vec,
                    valid,
                    payloads_vec,
                    has_nodata,
                    bg_opt,
                    canon_flag,
                    dtype,
                    nodata,
                    sb_hint,
                    q_hint.as_slice(),
                    qw_hint,
                );
                (p, v, None)
            }
            FloatLosslessHint::SignMag { tz, mag_ref } => {
                let (p, v) = map_float_sign_mag_verified(
                    raw_perm,
                    nd_vec,
                    valid,
                    payloads_vec,
                    has_nodata,
                    bg_opt,
                    canon_flag,
                    dtype,
                    nodata,
                    tz,
                    mag_ref,
                );
                (p, v, None)
            }
            FloatLosslessHint::TryBothTzAndSignMag {
                tz,
                e_min,
                sm_tz,
                mag_ref,
            } => {
                let nd_vec2 = clone_bool_slice(nd_vec.as_slice());
                let valid2 = clone_bool_slice(valid.as_slice());
                let payloads_vec2 = clone_u64_slice_exec(payloads_vec.as_slice());
                let (p1, v1) = map_float_tz_squeeze_verified(
                    raw_perm,
                    nd_vec,
                    valid,
                    payloads_vec,
                    has_nodata,
                    bg_opt,
                    canon_flag,
                    dtype,
                    nodata,
                    tz,
                    e_min,
                );
                let (p2, v2) = map_float_sign_mag_verified(
                    raw_perm,
                    nd_vec2,
                    valid2,
                    payloads_vec2,
                    has_nodata,
                    bg_opt,
                    canon_flag,
                    dtype,
                    nodata,
                    sm_tz,
                    mag_ref,
                );
                (p1, v1, Some((p2, v2)))
            }
            hint_other => {
                let (tz_try, emin_try) = match hint_other {
                    FloatLosslessHint::TzSqueeze { tz, e_min } => (tz, e_min),
                    _ => (0u32, 0u32),
                };
                let (p, v) = map_float_tz_squeeze_verified(
                    raw_perm,
                    nd_vec,
                    valid,
                    payloads_vec,
                    has_nodata,
                    bg_opt,
                    canon_flag,
                    dtype,
                    nodata,
                    tz_try,
                    emin_try,
                );
                (p, v, None)
            }
        }
    } else {
        let (p, v) =
            map_int_lossless_verified(raw_perm, nd_vec, valid, has_nodata, bg_opt, dtype, nodata);
        (p, v, None)
    }
}

// =========================================================================
// 4. Stage A⁻¹: `write_lp_preamble_verified` <-> `decode_lp_preamble_spec`
// =========================================================================

pub open spec fn decode_lp_preamble_masks_spec(
    bb: Seq<nat>,
    pos: int,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
) -> Option<(bool, Seq<bool>, Option<u64>, Seq<bool>, int)> {
    if pos < 0 || pos + 1 > bb.len() {
        None
    } else {
        let has_nodata = bb[pos] != 0;
        let nd_opt: Option<(Seq<bool>, int)> = if has_nodata {
            crate::mask::decode_mask_spec(bb, pos + 1, n as nat, eff_shape)
        } else {
            Some((Seq::new(n as nat, |_i: int| true), pos + 1))
        };
        match nd_opt {
            None => None,
            Some((nodata_valid, p1)) => {
                if p1 < 0 || p1 + 1 > bb.len() {
                    None
                } else {
                    let has_bg = bb[p1] != 0;
                    let w = dtype.bit_width_spec();
                    if has_bg {
                        if p1 + 1 + (w as int) > bb.len() {
                            None
                        } else {
                            let bg = wbits(bb, p1 + 1, w as nat) as u64;
                            match crate::mask::decode_mask_spec(bb, p1 + 1 + (w as int), n as nat, eff_shape) {
                                None => None,
                                Some((fg_mask, p2)) => {
                                    if !check_fg_subset_spec(fg_mask, nodata_valid, 0) {
                                        None
                                    } else {
                                        Some((has_nodata, nodata_valid, Some(bg), fg_mask, p2))
                                    }
                                }
                            }
                        }
                    } else {
                        Some((has_nodata, nodata_valid, None, nodata_valid, p1 + 1))
                    }
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn preamble_masks_cw_ok(
    cw: Seq<nat>,
    has_nodata: bool,
    nodata_valid: Seq<bool>,
    bg_raw: Option<u64>,
    valid: Seq<bool>,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
) -> bool {
    forall|bb: Seq<nat>, p: int|
        #![trigger decode_lp_preamble_masks_spec(bb, p, eff_shape, n, dtype)]
        is_bits_opaque(bb) && 0 <= p && p + cw.len() <= bb.len() && bb.subrange(p, p + cw.len() as int) =~= cw
        ==> decode_lp_preamble_masks_spec(bb, p, eff_shape, n, dtype)
            == Some((has_nodata, nodata_valid, bg_raw, valid, p + cw.len() as int))
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_preamble_masks_with_bg_ok(
    cw_m: Seq<nat>,
    cw_nd: Seq<nat>,
    cw_fg: Seq<nat>,
    has_nodata: bool,
    nodata_valid: Seq<bool>,
    bg: u64,
    valid: Seq<bool>,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
    o2: int,
    o4: int,
    o5: int,
)
    requires
        nodata_valid.len() == n,
        valid.len() == n,
        (bg & dtype.width_mask_spec()) == bg,
        check_fg_subset_spec(valid, nodata_valid, 0),
        1 <= o2,
        o4 == o2 + 1 + (dtype.bit_width_spec() as int),
        o4 <= o5,
        cw_m.len() == o5,
        cw_m[0] == (if has_nodata { 1nat } else { 0nat }),
        has_nodata ==> (cw_nd.len() == o2 - 1 && cw_m.subrange(1, o2) =~= cw_nd && crate::mask::mask_cw_ok(cw_nd, nodata_valid, eff_shape)),
        !has_nodata ==> (o2 == 1 && forall|i: int| #![trigger nodata_valid[i]] 0 <= i < n ==> nodata_valid[i]),
        cw_m[o2] == 1nat,
        cw_m.subrange(o2 + 1, o4) =~= bits_of(bg as nat, dtype.bit_width_spec() as nat),
        cw_fg.len() == o5 - o4,
        cw_m.subrange(o4, o5) =~= cw_fg,
        crate::mask::mask_cw_ok(cw_fg, valid, eff_shape),
    ensures
        preamble_masks_cw_ok(cw_m, has_nodata, nodata_valid, Some(bg), valid, eff_shape, n, dtype),
{
    let w = dtype.bit_width_spec();
    lemma_bits_of(bg as nat, w as nat);
    lemma_u64_mod_pow2_masked(bg, w, dtype.width_mask_spec());
    reveal(preamble_masks_cw_ok);
    assert forall|bb: Seq<nat>, p: int|
        #![trigger decode_lp_preamble_masks_spec(bb, p, eff_shape, n, dtype)]
        is_bits_opaque(bb) && 0 <= p && p + cw_m.len() <= bb.len()
        && bb.subrange(p, p + cw_m.len() as int) =~= cw_m
    implies decode_lp_preamble_masks_spec(bb, p, eff_shape, n, dtype)
        == Some((has_nodata, nodata_valid, Some(bg), valid, p + cw_m.len() as int))
    by {
        assert(bb[p] == cw_m[0]);
        let p1 = p + o2;
        if has_nodata {
            assert(bb.subrange(p, p + o5).subrange(1, o2) =~= bb.subrange(p + 1, p1));
            assert(bb.subrange(p + 1, p1) =~= cw_nd);
            reveal(is_bits_opaque);
            lemma_mask_cw_decode(bb, p + 1, cw_nd, nodata_valid, eff_shape);
        } else {
            assert(nodata_valid =~= Seq::new(n as nat, |_i: int| true));
        }
        assert(bb[p1] == cw_m[o2]);
        assert(bb.subrange(p, p + o5).subrange(o2 + 1, o4) =~= bb.subrange(p1 + 1, p1 + 1 + (w as int)));
        assert(bb.subrange(p1 + 1, p1 + 1 + (w as int)) =~= bits_of(bg as nat, w as nat));
        lemma_wbits_bits_of(bb, p1 + 1, bg, w as nat);
        assert(wbits(bb, p1 + 1, w as nat) as u64 == bg);
        assert(bb.subrange(p, p + o5).subrange(o4, o5) =~= bb.subrange(p1 + 1 + (w as int), p + o5));
        assert(bb.subrange(p1 + 1 + (w as int), p + o5) =~= cw_fg);
        reveal(is_bits_opaque);
        lemma_mask_cw_decode(bb, p1 + 1 + (w as int), cw_fg, valid, eff_shape);
    };
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_preamble_masks_no_bg_ok(
    cw_m: Seq<nat>,
    cw_nd: Seq<nat>,
    has_nodata: bool,
    nodata_valid: Seq<bool>,
    valid: Seq<bool>,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
    o2: int,
)
    requires
        nodata_valid.len() == n,
        valid =~= nodata_valid,
        1 <= o2,
        cw_m.len() == o2 + 1,
        cw_m[0] == (if has_nodata { 1nat } else { 0nat }),
        has_nodata ==> (cw_nd.len() == o2 - 1 && cw_m.subrange(1, o2) =~= cw_nd && crate::mask::mask_cw_ok(cw_nd, nodata_valid, eff_shape)),
        !has_nodata ==> (o2 == 1 && forall|i: int| #![trigger nodata_valid[i]] 0 <= i < n ==> nodata_valid[i]),
        cw_m[o2] == 0nat,
    ensures
        preamble_masks_cw_ok(cw_m, has_nodata, nodata_valid, None, valid, eff_shape, n, dtype),
{
    reveal(preamble_masks_cw_ok);
    assert forall|bb: Seq<nat>, p: int|
        #![trigger decode_lp_preamble_masks_spec(bb, p, eff_shape, n, dtype)]
        is_bits_opaque(bb) && 0 <= p && p + cw_m.len() <= bb.len()
        && bb.subrange(p, p + cw_m.len() as int) =~= cw_m
    implies decode_lp_preamble_masks_spec(bb, p, eff_shape, n, dtype)
        == Some((has_nodata, nodata_valid, None, valid, p + cw_m.len() as int))
    by {
        assert(bb[p] == cw_m[0]);
        let p1 = p + o2;
        if has_nodata {
            assert(bb.subrange(p, p + o2 + 1).subrange(1, o2) =~= bb.subrange(p + 1, p1));
            assert(bb.subrange(p + 1, p1) =~= cw_nd);
            reveal(is_bits_opaque);
            lemma_mask_cw_decode(bb, p + 1, cw_nd, nodata_valid, eff_shape);
        } else {
            assert(nodata_valid =~= Seq::new(n as nat, |_i: int| true));
        }
        assert(bb[p1] == cw_m[o2]);
    };
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(120))]
fn write_lp_preamble_masks_with_bg(
    writer: &mut BitWriter,
    pre: &LpPreamble,
    bg: u64,
    eff_shape: &[usize],
    n: usize,
    dtype: Dtype,
)
    requires
        old(writer).wf(),
        pre.nodata_valid@.len() == n,
        pre.valid@.len() == n,
        pre.bg_raw == Some(bg),
        (bg & dtype.width_mask_spec()) == bg,
        !pre.has_nodata ==> forall|i: int| #![trigger pre.nodata_valid@[i]] 0 <= i < n ==> pre.nodata_valid@[i],
        check_fg_subset_spec(pre.valid@, pre.nodata_valid@, 0),
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        preamble_masks_cw_ok(
            final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int),
            pre.has_nodata,
            pre.nodata_valid@,
            pre.bg_raw,
            pre.valid@,
            eff_shape@,
            n,
            dtype,
        ),
{
    let ghost w0 = writer.bits();
    let ghost q0 = w0.len() as int;
    let w = dtype.bit_width();
    writer.write_bit(pre.has_nodata);
    let ghost w1 = writer.bits();
    let ghost q1 = w1.len() as int;
    if pre.has_nodata {
        encode_mask(writer, pre.nodata_valid.as_slice(), eff_shape);
    }
    let ghost w2 = writer.bits();
    let ghost q2 = w2.len() as int;
    writer.write_bit(true);
    let ghost w3 = writer.bits();
    let ghost q3 = w3.len() as int;
    writer.write_bits(bg, w);
    let ghost w4 = writer.bits();
    let ghost q4 = w4.len() as int;
    encode_mask(writer, pre.valid.as_slice(), eff_shape);
    let ghost w5 = writer.bits();
    let ghost q5 = w5.len() as int;
    let ghost cw_m = w5.subrange(q0, q5);
    let ghost cw_nd = w2.subrange(q1, q2);
    let ghost cw_fg = w5.subrange(q4, q5);
    proof {
        lemma_bits_of(bg as nat, w as nat);
        assert(q1 == q0 + 1 && w1[q0] == (if pre.has_nodata { 1nat } else { 0nat }) && w1.subrange(0, q0) =~= w0);
        assert(q1 <= q2 && w2.subrange(0, q1) =~= w1);
        assert(q3 == q2 + 1 && w3[q2] == 1nat && w3.subrange(0, q2) =~= w2);
        assert(q4 == q3 + (w as int) && w4.subrange(0, q3) =~= w3 && w4.subrange(q3, q4) =~= bits_of(bg as nat, w as nat));
        assert(q4 <= q5 && w5.subrange(0, q4) =~= w4);
        assert(w5.subrange(0, q3) =~= w3) by { assert(w5.subrange(0, q4).subrange(0, q3) =~= w5.subrange(0, q3)); };
        assert(w5.subrange(0, q2) =~= w2) by { assert(w5.subrange(0, q3).subrange(0, q2) =~= w5.subrange(0, q2)); };
        assert(w5.subrange(0, q1) =~= w1) by { assert(w5.subrange(0, q2).subrange(0, q1) =~= w5.subrange(0, q1)); };
        assert(w5.subrange(0, q0) =~= w0) by { assert(w5.subrange(0, q1).subrange(0, q0) =~= w5.subrange(0, q0)); };
        assert(cw_m[0] == w1[q0]);
        if pre.has_nodata {
            assert(cw_m.subrange(1, q2 - q0) =~= cw_nd) by {
                assert(w5.subrange(q1, q2) =~= w2.subrange(q1, q2)) by {
                    assert(w5.subrange(0, q2).subrange(q1, q2) =~= w5.subrange(q1, q2));
                };
                assert(w5.subrange(q0, q5).subrange(1, q2 - q0) =~= w5.subrange(q1, q2));
            };
        }
        assert(cw_m[q2 - q0] == 1nat) by { assert(w5[q2] == w3[q2]); };
        assert(cw_m.subrange((q2 - q0) + 1, q4 - q0) =~= bits_of(bg as nat, w as nat)) by {
            assert(w5.subrange(q3, q4) =~= w4.subrange(q3, q4)) by {
                assert(w5.subrange(0, q4).subrange(q3, q4) =~= w5.subrange(q3, q4));
            };
            assert(w5.subrange(q0, q5).subrange((q2 - q0) + 1, q4 - q0) =~= w5.subrange(q3, q4));
        };
        assert(cw_m.subrange(q4 - q0, q5 - q0) =~= cw_fg) by {
            assert(w5.subrange(q0, q5).subrange(q4 - q0, q5 - q0) =~= w5.subrange(q4, q5));
        };
        lemma_preamble_masks_with_bg_ok(
            cw_m, cw_nd, cw_fg, pre.has_nodata, pre.nodata_valid@, bg, pre.valid@,
            eff_shape@, n, dtype, q2 - q0, q4 - q0, q5 - q0,
        );
    }
}

fn write_lp_preamble_masks_no_bg(
    writer: &mut BitWriter,
    pre: &LpPreamble,
    eff_shape: &[usize],
    n: usize,
    dtype: Dtype,
)
    requires
        old(writer).wf(),
        pre.nodata_valid@.len() == n,
        pre.valid@ =~= pre.nodata_valid@,
        pre.bg_raw.is_none(),
        !pre.has_nodata ==> forall|i: int| #![trigger pre.nodata_valid@[i]] 0 <= i < n ==> pre.nodata_valid@[i],
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        preamble_masks_cw_ok(
            final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int),
            pre.has_nodata,
            pre.nodata_valid@,
            pre.bg_raw,
            pre.valid@,
            eff_shape@,
            n,
            dtype,
        ),
{
    let ghost w0 = writer.bits();
    let ghost q0 = w0.len() as int;
    writer.write_bit(pre.has_nodata);
    let ghost w1 = writer.bits();
    let ghost q1 = w1.len() as int;
    if pre.has_nodata {
        encode_mask(writer, pre.nodata_valid.as_slice(), eff_shape);
    }
    let ghost w2 = writer.bits();
    let ghost q2 = w2.len() as int;
    writer.write_bit(false);
    let ghost w3 = writer.bits();
    let ghost q3 = w3.len() as int;
    let ghost cw_m = w3.subrange(q0, q3);
    let ghost cw_nd = w2.subrange(q1, q2);
    proof {
        assert(q1 == q0 + 1 && w1[q0] == (if pre.has_nodata { 1nat } else { 0nat }) && w1.subrange(0, q0) =~= w0);
        assert(q1 <= q2 && w2.subrange(0, q1) =~= w1);
        assert(q3 == q2 + 1 && w3[q2] == 0nat && w3.subrange(0, q2) =~= w2);
        assert(w3.subrange(0, q1) =~= w1) by { assert(w3.subrange(0, q2).subrange(0, q1) =~= w3.subrange(0, q1)); };
        assert(w3.subrange(0, q0) =~= w0) by { assert(w3.subrange(0, q1).subrange(0, q0) =~= w3.subrange(0, q0)); };
        assert(cw_m[0] == w1[q0]);
        if pre.has_nodata {
            assert(cw_m.subrange(1, q2 - q0) =~= cw_nd) by {
                assert(w3.subrange(q1, q2) =~= w2.subrange(q1, q2)) by {
                    assert(w3.subrange(0, q2).subrange(q1, q2) =~= w3.subrange(q1, q2));
                };
                assert(w3.subrange(q0, q3).subrange(1, q2 - q0) =~= w3.subrange(q1, q2));
            };
        }
        assert(cw_m[q2 - q0] == 0nat);
        lemma_preamble_masks_no_bg_ok(
            cw_m, cw_nd, pre.has_nodata, pre.nodata_valid@, pre.valid@, eff_shape@, n, dtype, q2 - q0,
        );
    }
}

fn write_lp_preamble_masks(
    writer: &mut BitWriter,
    pre: &LpPreamble,
    eff_shape: &[usize],
    n: usize,
    dtype: Dtype,
)
    requires
        old(writer).wf(),
        pre.nodata_valid@.len() == n,
        pre.valid@.len() == n,
        !pre.has_nodata ==> forall|i: int| #![trigger pre.nodata_valid@[i]] 0 <= i < n ==> pre.nodata_valid@[i],
        check_fg_subset_spec(pre.valid@, pre.nodata_valid@, 0),
        match pre.bg_raw {
            Some(bg) => (bg & dtype.width_mask_spec()) == bg,
            None => pre.valid@ =~= pre.nodata_valid@,
        },
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        preamble_masks_cw_ok(
            final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int),
            pre.has_nodata,
            pre.nodata_valid@,
            pre.bg_raw,
            pre.valid@,
            eff_shape@,
            n,
            dtype,
        ),
{
    if let Some(bg) = pre.bg_raw {
        write_lp_preamble_masks_with_bg(writer, pre, bg, eff_shape, n, dtype);
    } else {
        write_lp_preamble_masks_no_bg(writer, pre, eff_shape, n, dtype);
    }
}

pub open spec fn decode_lp_preamble_float_tail_spec(
    bb: Seq<nat>,
    p2: int,
    n_inv: nat,
    valid: Seq<bool>,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
    has_nan_nodata: bool,
) -> Option<(FloatTransformMeta, Seq<u64>, Seq<i64>, Seq<bool>, int)> {
    let w = dtype.bit_width_spec();
    match FloatTransformMeta::decode_spec(bb, p2, dtype, has_nan_nodata) {
        None => None,
        Some((fmeta, p3)) => {
            let pay_opt: Option<(Seq<u64>, int)> = if has_nan_nodata && !fmeta.all_nans_canonical {
                read_n_words_into_spec(bb, p3, Seq::empty(), n_inv, w)
            } else {
                Some((Seq::empty(), p3))
            };
            match pay_opt {
                None => None,
                Some((nan_payloads, p4)) => {
                    let ulp_opt: Option<(Seq<i64>, int)> = if fmeta.is_decimal_scale && !fmeta.all_ulp_zero {
                        let khb = k_header_bits_spec(w, 0);
                        if p4 < 0 || p4 + (khb as int) > bb.len() {
                            None
                        } else {
                            let k_ulp_nat = wbits(bb, p4, khb as nat);
                            if k_ulp_nat >= w as nat {
                                None
                            } else {
                                read_ulp_errs_into_spec(
                                    bb,
                                    p4 + (khb as int),
                                    Seq::new(n as nat, |_i: int| 0i64),
                                    valid,
                                    k_ulp_nat as u32,
                                    w,
                                    0,
                                )
                            }
                        }
                    } else {
                        Some((Seq::empty(), p4))
                    };
                    match ulp_opt {
                        None => None,
                        Some((ulp_errs, p5)) => {
                            let signs_opt: Option<(Seq<bool>, int)> = if fmeta.is_sign_mag {
                                crate::mask::decode_mask_spec(bb, p5, n as nat, eff_shape)
                            } else {
                                Some((Seq::empty(), p5))
                            };
                            match signs_opt {
                                None => None,
                                Some((float_signs, p6)) => {
                                    Some((fmeta, nan_payloads, ulp_errs, float_signs, p6))
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[verifier::opaque]
pub open spec fn preamble_float_tail_cw_ok(
    cw: Seq<nat>,
    fmeta: FloatTransformMeta,
    nan_payloads: Seq<u64>,
    ulp_errs: Seq<i64>,
    float_signs: Seq<bool>,
    n_inv: nat,
    valid: Seq<bool>,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
    has_nan_nodata: bool,
) -> bool {
    forall|bb: Seq<nat>, p2: int|
        #![trigger decode_lp_preamble_float_tail_spec(bb, p2, n_inv, valid, eff_shape, n, dtype, has_nan_nodata)]
        is_bits_opaque(bb) && 0 <= p2 && p2 + cw.len() <= bb.len() && bb.subrange(p2, p2 + cw.len() as int) =~= cw
        ==> decode_lp_preamble_float_tail_spec(bb, p2, n_inv, valid, eff_shape, n, dtype, has_nan_nodata)
            == Some((fmeta, nan_payloads, ulp_errs, float_signs, p2 + cw.len() as int))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(40))]
#[allow(clippy::too_many_arguments)]
proof fn lemma_float_tail_with_ulp_ok(
    cw_t: Seq<nat>,
    cw_fm: Seq<nat>,
    cw_pay: Seq<nat>,
    cw_ulp: Seq<nat>,
    fmeta: FloatTransformMeta,
    nan_payloads: Seq<u64>,
    ulp_errs: Seq<i64>,
    float_signs: Seq<bool>,
    n_inv: nat,
    valid: Seq<bool>,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
    has_nan_nodata: bool,
    k_ulp_val: u32,
    khb_val: u32,
    o1: int,
    o2: int,
    o3: int,
    o4: int,
)
    requires
        dtype.is_float_spec(),
        valid.len() == n,
        fmeta.is_decimal_scale && !fmeta.all_ulp_zero,
        !fmeta.is_sign_mag,
        float_signs.len() == 0,
        0 <= o1 <= o2 <= o3 <= o4,
        cw_t.len() == o4,
        cw_fm.len() == o1,
        cw_t.subrange(0, o1) =~= cw_fm,
        fmeta.cw_ok(cw_fm, dtype, has_nan_nodata),
        (has_nan_nodata && !fmeta.all_nans_canonical) ==> (
            cw_pay.len() == o2 - o1
            && cw_t.subrange(o1, o2) =~= cw_pay
            && nan_payloads.len() == n_inv
            && words_prefix_cw_ok(cw_pay, nan_payloads, dtype.bit_width_spec())
        ),
        !(has_nan_nodata && !fmeta.all_nans_canonical) ==> (o2 == o1 && nan_payloads.len() == 0),
        khb_val == k_header_bits_spec(dtype.bit_width_spec(), 0),
        khb_val <= 6,
        (dtype.bit_width_spec() as nat) <= vstd::arithmetic::power2::pow2(khb_val as nat),
        k_ulp_val < dtype.bit_width_spec(),
        o3 == o2 + (khb_val as int),
        cw_t.subrange(o2, o3) =~= bits_of(k_ulp_val as nat, khb_val as nat),
        cw_ulp.len() == o4 - o3,
        cw_t.subrange(o3, o4) =~= cw_ulp,
        ulp_errs.len() == n,
        ulp_prefix_cw_ok(cw_ulp, ulp_errs, valid, k_ulp_val, dtype.bit_width_spec(), n as int),
    ensures
        preamble_float_tail_cw_ok(
            cw_t, fmeta, nan_payloads, ulp_errs, float_signs, n_inv, valid, eff_shape, n, dtype, has_nan_nodata,
        ),
{
    let w = dtype.bit_width_spec();
    lemma_bits_of(k_ulp_val as nat, khb_val as nat);
    reveal(preamble_float_tail_cw_ok);
    assert forall|bb: Seq<nat>, p2: int|
        #![trigger decode_lp_preamble_float_tail_spec(bb, p2, n_inv, valid, eff_shape, n, dtype, has_nan_nodata)]
        is_bits_opaque(bb) && 0 <= p2 && p2 + cw_t.len() <= bb.len()
        && bb.subrange(p2, p2 + cw_t.len() as int) =~= cw_t
    implies decode_lp_preamble_float_tail_spec(bb, p2, n_inv, valid, eff_shape, n, dtype, has_nan_nodata)
        == Some((fmeta, nan_payloads, ulp_errs, float_signs, p2 + cw_t.len() as int))
    by {
        let p3 = p2 + o1;
        assert(bb.subrange(p2, p2 + o4).subrange(0, o1) =~= bb.subrange(p2, p3));
        assert(bb.subrange(p2, p3) =~= cw_fm);
        let p4 = p2 + o2;
        if has_nan_nodata && !fmeta.all_nans_canonical {
            assert(bb.subrange(p2, p2 + o4).subrange(o1, o2) =~= bb.subrange(p3, p4));
            assert(bb.subrange(p3, p4) =~= cw_pay);
            lemma_words_prefix_finish(bb, p3, cw_pay, nan_payloads, w);
        } else {
            assert(nan_payloads =~= Seq::empty());
        }
        let p_ulp = p2 + o3;
        let p5 = p2 + o4;
        assert(bb.subrange(p2, p2 + o4).subrange(o2, o3) =~= bb.subrange(p4, p_ulp));
        assert(bb.subrange(p4, p_ulp) =~= bits_of(k_ulp_val as nat, khb_val as nat));
        lemma_wbits_bits_of(bb, p4, k_ulp_val as u64, khb_val as nat);
        vstd::arithmetic::div_mod::lemma_small_mod(
            k_ulp_val as nat,
            vstd::arithmetic::power2::pow2(khb_val as nat),
        );
        assert(wbits(bb, p4, khb_val as nat) == k_ulp_val as nat);
        assert(bb.subrange(p2, p2 + o4).subrange(o3, o4) =~= bb.subrange(p_ulp, p5));
        assert(bb.subrange(p_ulp, p5) =~= cw_ulp);
        assert(float_signs =~= Seq::empty());
        reveal(is_bits_opaque);
        fmeta.lemma_cw_decode(bb, p2, cw_fm, dtype, has_nan_nodata);
        reveal(ulp_prefix_cw_ok);
        assert(Seq::new(n as nat, |_i: int| 0i64) =~= zero_i64_seq(n as nat));
        assert(read_ulp_errs_into_spec(bb, p_ulp, zero_i64_seq(n as nat), valid, k_ulp_val, w, 0)
            == read_ulp_errs_into_spec(bb, p5, ulp_errs, valid, k_ulp_val, w, n as int));
        reveal(read_ulp_errs_into_spec);
    };
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_float_tail_with_signs_ok(
    cw_t: Seq<nat>,
    cw_fm: Seq<nat>,
    cw_pay: Seq<nat>,
    cw_signs: Seq<nat>,
    fmeta: FloatTransformMeta,
    nan_payloads: Seq<u64>,
    ulp_errs: Seq<i64>,
    float_signs: Seq<bool>,
    n_inv: nat,
    valid: Seq<bool>,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
    has_nan_nodata: bool,
    o1: int,
    o2: int,
    o3: int,
)
    requires
        dtype.is_float_spec(),
        fmeta.is_sign_mag,
        !fmeta.is_decimal_scale,
        ulp_errs.len() == 0,
        float_signs.len() == n,
        0 <= o1 <= o2 <= o3,
        cw_t.len() == o3,
        cw_fm.len() == o1,
        cw_t.subrange(0, o1) =~= cw_fm,
        fmeta.cw_ok(cw_fm, dtype, has_nan_nodata),
        (has_nan_nodata && !fmeta.all_nans_canonical) ==> (
            cw_pay.len() == o2 - o1
            && cw_t.subrange(o1, o2) =~= cw_pay
            && nan_payloads.len() == n_inv
            && words_prefix_cw_ok(cw_pay, nan_payloads, dtype.bit_width_spec())
        ),
        !(has_nan_nodata && !fmeta.all_nans_canonical) ==> (o2 == o1 && nan_payloads.len() == 0),
        cw_signs.len() == o3 - o2,
        cw_t.subrange(o2, o3) =~= cw_signs,
        crate::mask::mask_cw_ok(cw_signs, float_signs, eff_shape),
    ensures
        preamble_float_tail_cw_ok(
            cw_t, fmeta, nan_payloads, ulp_errs, float_signs, n_inv, valid, eff_shape, n, dtype, has_nan_nodata,
        ),
{
    let w = dtype.bit_width_spec();
    reveal(preamble_float_tail_cw_ok);
    assert forall|bb: Seq<nat>, p2: int|
        #![trigger decode_lp_preamble_float_tail_spec(bb, p2, n_inv, valid, eff_shape, n, dtype, has_nan_nodata)]
        is_bits_opaque(bb) && 0 <= p2 && p2 + cw_t.len() <= bb.len()
        && bb.subrange(p2, p2 + cw_t.len() as int) =~= cw_t
    implies decode_lp_preamble_float_tail_spec(bb, p2, n_inv, valid, eff_shape, n, dtype, has_nan_nodata)
        == Some((fmeta, nan_payloads, ulp_errs, float_signs, p2 + cw_t.len() as int))
    by {
        let p3 = p2 + o1;
        assert(bb.subrange(p2, p2 + o3).subrange(0, o1) =~= bb.subrange(p2, p3));
        assert(bb.subrange(p2, p3) =~= cw_fm);
        let p4 = p2 + o2;
        if has_nan_nodata && !fmeta.all_nans_canonical {
            assert(bb.subrange(p2, p2 + o3).subrange(o1, o2) =~= bb.subrange(p3, p4));
            assert(bb.subrange(p3, p4) =~= cw_pay);
            lemma_words_prefix_finish(bb, p3, cw_pay, nan_payloads, w);
        } else {
            assert(nan_payloads =~= Seq::empty());
        }
        assert(ulp_errs =~= Seq::empty());
        assert(bb.subrange(p2, p2 + o3).subrange(o2, o3) =~= bb.subrange(p4, p2 + o3));
        assert(bb.subrange(p4, p2 + o3) =~= cw_signs);
        reveal(is_bits_opaque);
        fmeta.lemma_cw_decode(bb, p2, cw_fm, dtype, has_nan_nodata);
        lemma_mask_cw_decode(bb, p4, cw_signs, float_signs, eff_shape);
    };
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_float_tail_no_ulp_ok(
    cw_t: Seq<nat>,
    cw_fm: Seq<nat>,
    cw_pay: Seq<nat>,
    fmeta: FloatTransformMeta,
    nan_payloads: Seq<u64>,
    ulp_errs: Seq<i64>,
    float_signs: Seq<bool>,
    n_inv: nat,
    valid: Seq<bool>,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
    has_nan_nodata: bool,
    o1: int,
    o2: int,
)
    requires
        dtype.is_float_spec(),
        !(fmeta.is_decimal_scale && !fmeta.all_ulp_zero),
        !fmeta.is_sign_mag,
        ulp_errs.len() == 0,
        float_signs.len() == 0,
        0 <= o1 <= o2,
        cw_t.len() == o2,
        cw_fm.len() == o1,
        cw_t.subrange(0, o1) =~= cw_fm,
        fmeta.cw_ok(cw_fm, dtype, has_nan_nodata),
        (has_nan_nodata && !fmeta.all_nans_canonical) ==> (
            cw_pay.len() == o2 - o1
            && cw_t.subrange(o1, o2) =~= cw_pay
            && nan_payloads.len() == n_inv
            && words_prefix_cw_ok(cw_pay, nan_payloads, dtype.bit_width_spec())
        ),
        !(has_nan_nodata && !fmeta.all_nans_canonical) ==> (o2 == o1 && nan_payloads.len() == 0),
    ensures
        preamble_float_tail_cw_ok(
            cw_t, fmeta, nan_payloads, ulp_errs, float_signs, n_inv, valid, eff_shape, n, dtype, has_nan_nodata,
        ),
{
    let w = dtype.bit_width_spec();
    reveal(preamble_float_tail_cw_ok);
    assert forall|bb: Seq<nat>, p2: int|
        #![trigger decode_lp_preamble_float_tail_spec(bb, p2, n_inv, valid, eff_shape, n, dtype, has_nan_nodata)]
        is_bits_opaque(bb) && 0 <= p2 && p2 + cw_t.len() <= bb.len()
        && bb.subrange(p2, p2 + cw_t.len() as int) =~= cw_t
    implies decode_lp_preamble_float_tail_spec(bb, p2, n_inv, valid, eff_shape, n, dtype, has_nan_nodata)
        == Some((fmeta, nan_payloads, ulp_errs, float_signs, p2 + cw_t.len() as int))
    by {
        let p3 = p2 + o1;
        assert(bb.subrange(p2, p2 + o2).subrange(0, o1) =~= bb.subrange(p2, p3));
        assert(bb.subrange(p2, p3) =~= cw_fm);
        let p4 = p2 + o2;
        if has_nan_nodata && !fmeta.all_nans_canonical {
            assert(bb.subrange(p2, p2 + o2).subrange(o1, o2) =~= bb.subrange(p3, p4));
            assert(bb.subrange(p3, p4) =~= cw_pay);
            lemma_words_prefix_finish(bb, p3, cw_pay, nan_payloads, w);
        } else {
            assert(nan_payloads =~= Seq::empty());
        }
        assert(ulp_errs =~= Seq::empty());
        assert(float_signs =~= Seq::empty());
        reveal(is_bits_opaque);
        fmeta.lemma_cw_decode(bb, p2, cw_fm, dtype, has_nan_nodata);
    };
}

fn write_lp_preamble_float_tail(
    writer: &mut BitWriter,
    pre: &LpPreamble,
    fmeta: FloatTransformMeta,
    eff_shape: &[usize],
    n: usize,
    dtype: Dtype,
    has_nan_nodata: bool,
)
    requires
        old(writer).wf(),
        dtype.is_float_spec(),
        fmeta.wf(dtype),
        pre.valid@.len() == n,
        !has_nan_nodata ==> fmeta.all_nans_canonical,
        (has_nan_nodata && !fmeta.all_nans_canonical)
            ==> pre.nan_payloads@.len() == count_false_from_spec(pre.nodata_valid@, 0),
        !(has_nan_nodata && !fmeta.all_nans_canonical) ==> pre.nan_payloads@.len() == 0,
        forall|k: int| #![trigger pre.nan_payloads@[k]] 0 <= k < pre.nan_payloads@.len() ==>
            (pre.nan_payloads@[k] & dtype.width_mask_spec()) == pre.nan_payloads@[k],
        (fmeta.is_decimal_scale && !fmeta.all_ulp_zero) ==> (
            pre.ulp_errs@.len() == n
            && forall|k: int| #![trigger pre.ulp_errs@[k]] 0 <= k < n ==> (
                (pre.valid@[k] ==> in_signed_width(pre.ulp_errs@[k], dtype.bit_width_spec()))
                && (!pre.valid@[k] ==> pre.ulp_errs@[k] == 0i64)
            )
        ),
        !(fmeta.is_decimal_scale && !fmeta.all_ulp_zero) ==> pre.ulp_errs@.len() == 0,
        fmeta.is_sign_mag ==> pre.float_signs@.len() == n,
        !fmeta.is_sign_mag ==> pre.float_signs@.len() == 0,
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        preamble_float_tail_cw_ok(
            final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int),
            fmeta,
            pre.nan_payloads@,
            pre.ulp_errs@,
            pre.float_signs@,
            count_false_from_spec(pre.nodata_valid@, 0),
            pre.valid@,
            eff_shape@,
            n,
            dtype,
            has_nan_nodata,
        ),
{
    let ghost w0 = writer.bits();
    let ghost q0 = w0.len() as int;
    let w = dtype.bit_width();
    fmeta.write(writer, dtype, has_nan_nodata);
    let ghost w1 = writer.bits();
    let ghost q1 = w1.len() as int;

    if has_nan_nodata && !fmeta.all_nans_canonical {
        let _cw_p = write_n_words_exec(writer, pre.nan_payloads.as_slice(), dtype);
    }
    let ghost w2 = writer.bits();
    let ghost q2 = w2.len() as int;
    proof {
        assert(q0 <= q1 <= q2);
        assert(w1.subrange(0, q0) =~= w0);
        assert(w2.subrange(0, q1) =~= w1);
        assert(w2.subrange(0, q0) =~= w0) by {
            assert(w2.subrange(0, q1).subrange(0, q0) =~= w2.subrange(0, q0));
        };
    }

    let need_ulp = fmeta.is_decimal_scale && !fmeta.all_ulp_zero;
    let ghost n_inv = count_false_from_spec(pre.nodata_valid@, 0);
    if need_ulp {
        let k_hint = choose_ulp_k_hint(pre.ulp_errs.as_slice(), pre.valid.as_slice(), w);
        let k_ulp_val: u32 = if k_hint < w { k_hint } else { 0 };
        let khb_val = k_header_bits(w, 0);
        writer.write_bits(k_ulp_val as u64, khb_val);
        let ghost w3 = writer.bits();
        let ghost q3 = w3.len() as int;
        let _cw_u = write_ulp_errs_exec(writer, pre.ulp_errs.as_slice(), pre.valid.as_slice(), k_ulp_val, w);
        let ghost w4 = writer.bits();
        let ghost q4 = w4.len() as int;
        let ghost cw_t = w4.subrange(q0, q4);
        let ghost cw_fm = w1.subrange(q0, q1);
        let ghost cw_pay = w2.subrange(q1, q2);
        let ghost cw_ulp = w4.subrange(q3, q4);
        proof {
            lemma_bits_of(k_ulp_val as nat, khb_val as nat);
            assert(q3 == q2 + (khb_val as int) && w3.subrange(0, q2) =~= w2 && w3.subrange(q2, q3) =~= bits_of(k_ulp_val as nat, khb_val as nat));
            assert(q3 <= q4 && w4.subrange(0, q3) =~= w3);
            assert(w4.subrange(0, q2) =~= w2) by { assert(w4.subrange(0, q3).subrange(0, q2) =~= w4.subrange(0, q2)); };
            assert(w4.subrange(0, q1) =~= w1) by { assert(w4.subrange(0, q2).subrange(0, q1) =~= w4.subrange(0, q1)); };
            assert(w4.subrange(0, q0) =~= w0) by { assert(w4.subrange(0, q1).subrange(0, q0) =~= w4.subrange(0, q0)); };
            assert(cw_t.subrange(0, q1 - q0) =~= cw_fm) by {
                assert(w4.subrange(q0, q1) =~= w1.subrange(q0, q1)) by {
                    assert(w4.subrange(0, q1).subrange(q0, q1) =~= w4.subrange(q0, q1));
                };
                assert(w4.subrange(q0, q4).subrange(0, q1 - q0) =~= w4.subrange(q0, q1));
            };
            if has_nan_nodata && !fmeta.all_nans_canonical {
                assert(cw_t.subrange(q1 - q0, q2 - q0) =~= cw_pay) by {
                    assert(w4.subrange(q1, q2) =~= w2.subrange(q1, q2)) by {
                        assert(w4.subrange(0, q2).subrange(q1, q2) =~= w4.subrange(q1, q2));
                    };
                    assert(w4.subrange(q0, q4).subrange(q1 - q0, q2 - q0) =~= w4.subrange(q1, q2));
                };
            }
            assert(cw_t.subrange(q2 - q0, q3 - q0) =~= bits_of(k_ulp_val as nat, khb_val as nat)) by {
                assert(w4.subrange(q2, q3) =~= w3.subrange(q2, q3)) by {
                    assert(w4.subrange(0, q3).subrange(q2, q3) =~= w4.subrange(q2, q3));
                };
                assert(w4.subrange(q0, q4).subrange(q2 - q0, q3 - q0) =~= w4.subrange(q2, q3));
            };
            assert(cw_t.subrange(q3 - q0, q4 - q0) =~= cw_ulp) by {
                assert(w4.subrange(q0, q4).subrange(q3 - q0, q4 - q0) =~= w4.subrange(q3, q4));
            };
            lemma_float_tail_with_ulp_ok(
                cw_t, cw_fm, cw_pay, cw_ulp, fmeta, pre.nan_payloads@, pre.ulp_errs@, pre.float_signs@,
                n_inv, pre.valid@, eff_shape@, n, dtype, has_nan_nodata, k_ulp_val, khb_val,
                q1 - q0, q2 - q0, q3 - q0, q4 - q0,
            );
        }
    } else if fmeta.is_sign_mag {
        encode_mask(writer, pre.float_signs.as_slice(), eff_shape);
        let ghost w3 = writer.bits();
        let ghost q3 = w3.len() as int;
        let ghost cw_t = w3.subrange(q0, q3);
        let ghost cw_fm = w1.subrange(q0, q1);
        let ghost cw_pay = w2.subrange(q1, q2);
        let ghost cw_signs = w3.subrange(q2, q3);
        proof {
            assert(q2 <= q3 && w3.subrange(0, q2) =~= w2);
            assert(w3.subrange(0, q1) =~= w1) by { assert(w3.subrange(0, q2).subrange(0, q1) =~= w3.subrange(0, q1)); };
            assert(w3.subrange(0, q0) =~= w0) by { assert(w3.subrange(0, q1).subrange(0, q0) =~= w3.subrange(0, q0)); };
            assert(cw_t.subrange(0, q1 - q0) =~= cw_fm) by {
                assert(w3.subrange(q0, q1) =~= w1.subrange(q0, q1)) by {
                    assert(w3.subrange(0, q1).subrange(q0, q1) =~= w3.subrange(q0, q1));
                };
                assert(w3.subrange(q0, q3).subrange(0, q1 - q0) =~= w3.subrange(q0, q1));
            };
            if has_nan_nodata && !fmeta.all_nans_canonical {
                assert(cw_t.subrange(q1 - q0, q2 - q0) =~= cw_pay) by {
                    assert(w3.subrange(q1, q2) =~= w2.subrange(q1, q2)) by {
                        assert(w3.subrange(0, q2).subrange(q1, q2) =~= w3.subrange(q1, q2));
                    };
                    assert(w3.subrange(q0, q3).subrange(q1 - q0, q2 - q0) =~= w3.subrange(q1, q2));
                };
            }
            assert(cw_t.subrange(q2 - q0, q3 - q0) =~= cw_signs) by {
                assert(w3.subrange(q0, q3).subrange(q2 - q0, q3 - q0) =~= w3.subrange(q2, q3));
            };
            lemma_float_tail_with_signs_ok(
                cw_t, cw_fm, cw_pay, cw_signs, fmeta, pre.nan_payloads@, pre.ulp_errs@, pre.float_signs@,
                n_inv, pre.valid@, eff_shape@, n, dtype, has_nan_nodata, q1 - q0, q2 - q0, q3 - q0,
            );
        }
    } else {
        let ghost cw_t = w2.subrange(q0, q2);
        let ghost cw_fm = w1.subrange(q0, q1);
        let ghost cw_pay = w2.subrange(q1, q2);
        proof {
            assert(cw_t.subrange(0, q1 - q0) =~= cw_fm) by {
                assert(w2.subrange(q0, q1) =~= w1.subrange(q0, q1)) by {
                    assert(w2.subrange(0, q1).subrange(q0, q1) =~= w2.subrange(q0, q1));
                };
                assert(w2.subrange(q0, q2).subrange(0, q1 - q0) =~= w2.subrange(q0, q1));
            };
            if has_nan_nodata && !fmeta.all_nans_canonical {
                assert(cw_t.subrange(q1 - q0, q2 - q0) =~= cw_pay) by {
                    assert(w2.subrange(q0, q2).subrange(q1 - q0, q2 - q0) =~= w2.subrange(q1, q2));
                };
            }
            lemma_float_tail_no_ulp_ok(
                cw_t, cw_fm, cw_pay, fmeta, pre.nan_payloads@, pre.ulp_errs@, pre.float_signs@,
                n_inv, pre.valid@, eff_shape@, n, dtype, has_nan_nodata, q1 - q0, q2 - q0,
            );
        }
    }
}

#[verifier::opaque]
pub open spec fn preamble_cw_ok(
    cw: Seq<nat>,
    pre: LpPreambleSpec,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
) -> bool {
    forall|bb: Seq<nat>, p: int|
        #![trigger decode_lp_preamble_spec(bb, p, eff_shape, n, dtype, nodata)]
        is_bits(bb) && 0 <= p && p + cw.len() <= bb.len() && bb.subrange(p, p + cw.len() as int) =~= cw
        ==> decode_lp_preamble_spec(bb, p, eff_shape, n, dtype, nodata)
            == Some((pre, p + cw.len() as int))
}

pub proof fn lemma_preamble_cw_decode(
    bb: Seq<nat>,
    p: int,
    cw: Seq<nat>,
    pre: LpPreambleSpec,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
)
    requires
        preamble_cw_ok(cw, pre, eff_shape, n, dtype, nodata),
        is_bits(bb),
        0 <= p,
        p + cw.len() <= bb.len(),
        bb.subrange(p, p + cw.len() as int) =~= cw,
    ensures
        decode_lp_preamble_spec(bb, p, eff_shape, n, dtype, nodata)
            == Some((pre, p + cw.len() as int)),
{
    reveal(preamble_cw_ok);
}

pub(crate) fn write_lp_preamble_verified(
    writer: &mut BitWriter,
    pre: &LpPreamble,
    eff_shape: &[usize],
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
)
    requires
        old(writer).wf(),
        pre.wf(n, dtype),
        1u64 <= pre.int_step && pre.int_step <= dtype.width_mask_spec(),
        dtype.is_float_spec() ==> pre.int_step == 1u64,
        !dtype.is_float_spec() ==> pre.eff_width == crate::quant::int_quant_eff_width_spec(dtype, pre.int_step),
        !pre.has_nodata ==> forall|i: int| #![trigger pre.nodata_valid@[i]] 0 <= i < n ==> pre.nodata_valid@[i],
        check_fg_subset_spec(pre.valid@, pre.nodata_valid@, 0),
        match pre.bg_raw {
            Some(bg) => (bg & dtype.width_mask_spec()) == bg,
            None => pre.valid@ =~= pre.nodata_valid@,
        },
        forall|k: int| #![trigger pre.nan_payloads@[k]] 0 <= k < pre.nan_payloads@.len() ==>
            (pre.nan_payloads@[k] & dtype.width_mask_spec()) == pre.nan_payloads@[k],
        match pre.float_meta {
            Some(fm) => {
                let has_nan_nd = pre.has_nodata && matches!(nodata, NodataValue::FloatNaN);
                (!has_nan_nd ==> fm.all_nans_canonical)
                && (has_nan_nd && !fm.all_nans_canonical
                    ==> pre.nan_payloads@.len() == count_false_from_spec(pre.nodata_valid@, 0))
                && (!(has_nan_nd && !fm.all_nans_canonical) ==> pre.nan_payloads@.len() == 0)
                && (fm.is_decimal_scale && !fm.all_ulp_zero ==> (
                    pre.ulp_errs@.len() == n
                    && forall|k: int| #![trigger pre.ulp_errs@[k]] 0 <= k < n ==> (
                        (pre.valid@[k] ==> in_signed_width(pre.ulp_errs@[k], dtype.bit_width_spec()))
                        && (!pre.valid@[k] ==> pre.ulp_errs@[k] == 0i64)
                    )
                ))
                && (!(fm.is_decimal_scale && !fm.all_ulp_zero) ==> pre.ulp_errs@.len() == 0)
                && (fm.is_sign_mag ==> pre.float_signs@.len() == n)
                && (!fm.is_sign_mag ==> pre.float_signs@.len() == 0)
            }
            None => pre.nan_payloads@.len() == 0 && pre.ulp_errs@.len() == 0 && pre.float_signs@.len() == 0,
        },
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        preamble_cw_ok(
            final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int),
            pre.spec_view(),
            eff_shape@,
            n,
            dtype,
            nodata,
        ),
{
    let ghost w0 = writer.bits();
    let ghost q0 = w0.len() as int;
    write_lp_preamble_masks(writer, pre, eff_shape, n, dtype);
    let ghost wm = writer.bits();
    let ghost qm = wm.len() as int;
    let ghost cw_m = wm.subrange(q0, qm);

    if let Some(fmeta) = pre.float_meta {
        let has_nan_nodata = pre.has_nodata && matches!(nodata, NodataValue::FloatNaN);
        write_lp_preamble_float_tail(writer, pre, fmeta, eff_shape, n, dtype, has_nan_nodata);
        let ghost w_end = writer.bits();
        let ghost qe = w_end.len() as int;
        let ghost cw_all = w_end.subrange(q0, qe);
        let ghost cw_t = w_end.subrange(qm, qe);
        proof {
            assert(w_end.subrange(0, qm) =~= wm);
            assert(w_end.subrange(0, q0) =~= w0) by {
                assert(w_end.subrange(0, qm).subrange(0, q0) =~= w_end.subrange(0, q0));
            };
            assert(cw_all.subrange(0, qm - q0) =~= cw_m) by {
                assert(w_end.subrange(q0, qm) =~= wm.subrange(q0, qm)) by {
                    assert(w_end.subrange(0, qm).subrange(q0, qm) =~= w_end.subrange(q0, qm));
                };
                assert(w_end.subrange(q0, qe).subrange(0, qm - q0) =~= w_end.subrange(q0, qm));
            };
            assert(cw_all.subrange(qm - q0, qe - q0) =~= cw_t) by {
                assert(w_end.subrange(q0, qe).subrange(qm - q0, qe - q0) =~= w_end.subrange(qm, qe));
            };
            lemma_combine_preamble_float(
                cw_all, cw_m, cw_t, pre.spec_view(), fmeta, eff_shape@, n, dtype, nodata, has_nan_nodata, qm - q0, qe - q0,
            );
        }
    } else {
        if pre.int_step <= 1 {
            writer.write_bit(false);
            let ghost w_end = writer.bits();
            let ghost qe = w_end.len() as int;
            let ghost cw_all = w_end.subrange(q0, qe);
            proof {
                assert(qe == qm + 1 && w_end[qm] == 0nat && w_end.subrange(0, qm) =~= wm);
                assert(w_end.subrange(0, q0) =~= w0) by {
                    assert(w_end.subrange(0, qm).subrange(0, q0) =~= w_end.subrange(0, q0));
                };
                assert(cw_all.subrange(0, qm - q0) =~= cw_m) by {
                    assert(w_end.subrange(q0, qm) =~= wm.subrange(q0, qm)) by {
                        assert(w_end.subrange(0, qm).subrange(q0, qm) =~= w_end.subrange(q0, qm));
                    };
                    assert(w_end.subrange(q0, qe).subrange(0, qm - q0) =~= w_end.subrange(q0, qm));
                };
                assert(cw_all[qm - q0] == 0nat);
                lemma_combine_preamble_int(cw_all, cw_m, pre.spec_view(), eff_shape@, n, dtype, nodata, qm - q0);
            }
        } else {
            writer.write_bit(true);
            let ghost w_flag = writer.bits();
            let w = dtype.bit_width();
            let k_step: u32 = if w - 1 < 2 { w - 1 } else { 2 };
            let step_u: u64 = pre.int_step;
            let m2: u64 = step_u - 2;
            proof {
                let wm_d = dtype.width_mask_spec();
                assert(m2 <= wm_d) by (bit_vector)
                    requires step_u >= 2u64, step_u <= wm_d, m2 == sub(step_u, 2u64);
                if w < 64 {
                    lemma_pow2_eq_u64_shift(w);
                    assert(m2 < (1u64 << w)) by (bit_vector)
                        requires m2 <= wm_d,
                                 (w == 8 && wm_d == 0xFFu64)
                                 || (w == 16 && wm_d == 0xFFFFu64)
                                 || (w == 32 && wm_d == 0xFFFF_FFFFu64);
                }
            }
            crate::subexp::write_unsigned_subexp(writer, m2, k_step, w);
            let ghost w_end = writer.bits();
            let ghost qe = w_end.len() as int;
            let ghost cw_all = w_end.subrange(q0, qe);
            let ghost cw_step = w_end.subrange(qm + 1, qe);
            proof {
                assert(w_flag.len() == qm + 1 && w_flag[qm] == 1nat && w_flag.subrange(0, qm) =~= wm);
                assert(w_end.subrange(0, qm + 1) =~= w_flag);
                assert(w_end.subrange(0, qm) =~= wm) by {
                    assert(w_end.subrange(0, qm + 1).subrange(0, qm) =~= w_end.subrange(0, qm));
                };
                assert(w_end.subrange(0, q0) =~= w0) by {
                    assert(w_end.subrange(0, qm).subrange(0, q0) =~= w_end.subrange(0, q0));
                };
                assert(cw_all.subrange(0, qm - q0) =~= cw_m) by {
                    assert(w_end.subrange(q0, qm) =~= wm.subrange(q0, qm)) by {
                        assert(w_end.subrange(0, qm).subrange(q0, qm) =~= w_end.subrange(q0, qm));
                    };
                    assert(w_end.subrange(q0, qe).subrange(0, qm - q0) =~= w_end.subrange(q0, qm));
                };
                assert(cw_all[qm - q0] == 1nat) by {
                    assert(w_end[qm] == w_flag[qm]);
                };
                assert(cw_all.subrange(qm - q0 + 1, qe - q0) =~= cw_step) by {
                    assert(w_end.subrange(q0, qe).subrange(qm - q0 + 1, qe - q0) =~= w_end.subrange(qm + 1, qe));
                };
                lemma_combine_preamble_int_step(
                    cw_all, cw_m, cw_step, pre.spec_view(), eff_shape@, n, dtype, nodata, qm - q0, qe - q0, k_step,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_unpack_preamble_masks_cw(
    bb: Seq<nat>,
    p: int,
    cw_m: Seq<nat>,
    has_nodata: bool,
    nodata_valid: Seq<bool>,
    bg_raw: Option<u64>,
    valid: Seq<bool>,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
)
    requires
        is_bits_opaque(bb),
        0 <= p,
        p + cw_m.len() <= bb.len(),
        bb.subrange(p, p + cw_m.len() as int) =~= cw_m,
        preamble_masks_cw_ok(cw_m, has_nodata, nodata_valid, bg_raw, valid, eff_shape, n, dtype),
    ensures
        decode_lp_preamble_masks_spec(bb, p, eff_shape, n, dtype)
            == Some((has_nodata, nodata_valid, bg_raw, valid, p + cw_m.len() as int)),
{
    reveal(preamble_masks_cw_ok);
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_unpack_preamble_float_tail_cw(
    bb: Seq<nat>,
    p: int,
    cw_t: Seq<nat>,
    fmeta: FloatTransformMeta,
    nan_payloads: Seq<u64>,
    ulp_errs: Seq<i64>,
    float_signs: Seq<bool>,
    n_inv: nat,
    valid: Seq<bool>,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
    has_nan_nodata: bool,
)
    requires
        is_bits_opaque(bb),
        0 <= p,
        p + cw_t.len() <= bb.len(),
        bb.subrange(p, p + cw_t.len() as int) =~= cw_t,
        preamble_float_tail_cw_ok(
            cw_t, fmeta, nan_payloads, ulp_errs, float_signs, n_inv, valid, eff_shape, n, dtype, has_nan_nodata,
        ),
    ensures
        decode_lp_preamble_float_tail_spec(bb, p, n_inv, valid, eff_shape, n, dtype, has_nan_nodata)
            == Some((fmeta, nan_payloads, ulp_errs, float_signs, p + cw_t.len() as int)),
{
    reveal(preamble_float_tail_cw_ok);
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_combine_preamble_float(
    cw_all: Seq<nat>,
    cw_m: Seq<nat>,
    cw_t: Seq<nat>,
    ps: LpPreambleSpec,
    fmeta: FloatTransformMeta,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
    has_nan_nodata: bool,
    m_len: int,
    tot_len: int,
)
    requires
        dtype.is_float_spec(),
        ps.float_meta == Some(fmeta),
        ps.eff_width == fmeta.eff_width,
        ps.int_step == 1u64,
        has_nan_nodata == (ps.has_nodata && matches!(nodata, NodataValue::FloatNaN)),
        0 <= m_len <= tot_len,
        cw_all.len() == tot_len,
        cw_m.len() == m_len,
        cw_t.len() == tot_len - m_len,
        cw_all.subrange(0, m_len) =~= cw_m,
        cw_all.subrange(m_len, tot_len) =~= cw_t,
        preamble_masks_cw_ok(cw_m, ps.has_nodata, ps.nodata_valid, ps.bg_raw, ps.valid, eff_shape, n, dtype),
        preamble_float_tail_cw_ok(
            cw_t, fmeta, ps.nan_payloads, ps.ulp_errs, ps.float_signs,
            count_false_from_spec(ps.nodata_valid, 0), ps.valid, eff_shape, n, dtype, has_nan_nodata,
        ),
    ensures
        preamble_cw_ok(cw_all, ps, eff_shape, n, dtype, nodata),
{
    reveal(preamble_cw_ok);
    let n_inv = count_false_from_spec(ps.nodata_valid, 0);
    assert forall|bb: Seq<nat>, p: int|
        #![trigger decode_lp_preamble_spec(bb, p, eff_shape, n, dtype, nodata)]
        is_bits(bb) && 0 <= p && p + cw_all.len() <= bb.len()
        && bb.subrange(p, p + cw_all.len() as int) =~= cw_all
    implies decode_lp_preamble_spec(bb, p, eff_shape, n, dtype, nodata)
        == Some((ps, p + cw_all.len() as int))
    by {
        assert(is_bits_opaque(bb)) by { reveal(is_bits_opaque); };
        let p2 = p + m_len;
        assert(bb.subrange(p, p + tot_len).subrange(0, m_len) =~= bb.subrange(p, p2));
        lemma_unpack_preamble_masks_cw(
            bb, p, cw_m, ps.has_nodata, ps.nodata_valid, ps.bg_raw, ps.valid, eff_shape, n, dtype,
        );
        assert(bb.subrange(p, p + tot_len).subrange(m_len, tot_len) =~= bb.subrange(p2, p + tot_len));
        lemma_unpack_preamble_float_tail_cw(
            bb, p2, cw_t, fmeta, ps.nan_payloads, ps.ulp_errs, ps.float_signs, n_inv, ps.valid, eff_shape, n, dtype, has_nan_nodata,
        );
        reveal(decode_lp_preamble_spec);
    };
}

proof fn lemma_combine_preamble_int(
    cw_all: Seq<nat>,
    cw_m: Seq<nat>,
    ps: LpPreambleSpec,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
    m_len: int,
)
    requires
        !dtype.is_float_spec(),
        ps.float_meta.is_none(),
        ps.int_step == 1u64,
        ps.eff_width == dtype.bit_width_spec(),
        ps.nan_payloads.len() == 0,
        ps.ulp_errs.len() == 0,
        ps.float_signs.len() == 0,
        0 <= m_len,
        cw_all.len() == m_len + 1,
        cw_m.len() == m_len,
        cw_all.subrange(0, m_len) =~= cw_m,
        cw_all[m_len] == 0nat,
        preamble_masks_cw_ok(cw_m, ps.has_nodata, ps.nodata_valid, ps.bg_raw, ps.valid, eff_shape, n, dtype),
    ensures
        preamble_cw_ok(cw_all, ps, eff_shape, n, dtype, nodata),
{
    reveal(preamble_cw_ok);
    assert forall|bb: Seq<nat>, p: int|
        #![trigger decode_lp_preamble_spec(bb, p, eff_shape, n, dtype, nodata)]
        is_bits(bb) && 0 <= p && p + cw_all.len() <= bb.len()
        && bb.subrange(p, p + cw_all.len() as int) =~= cw_all
    implies decode_lp_preamble_spec(bb, p, eff_shape, n, dtype, nodata)
        == Some((ps, p + cw_all.len() as int))
    by {
        assert(is_bits_opaque(bb)) by { reveal(is_bits_opaque); };
        reveal(decode_lp_preamble_spec);
        reveal(preamble_masks_cw_ok);
        let p2 = p + m_len;
        assert(bb.subrange(p, p + m_len + 1).subrange(0, m_len) =~= bb.subrange(p, p2));
        assert(bb.subrange(p, p2) =~= cw_m);
        assert(decode_lp_preamble_masks_spec(bb, p, eff_shape, n, dtype)
            == Some((ps.has_nodata, ps.nodata_valid, ps.bg_raw, ps.valid, p2)));
        assert(bb[p2] == cw_all[m_len]);
        assert(ps.nan_payloads =~= Seq::empty());
        assert(ps.ulp_errs =~= Seq::empty());
        assert(ps.float_signs =~= Seq::empty());
        assert(crate::quant::int_quant_eff_width_spec(dtype, 1u64) == ps.eff_width);
    };
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_combine_preamble_int_step(
    cw_all: Seq<nat>,
    cw_m: Seq<nat>,
    cw_step: Seq<nat>,
    ps: LpPreambleSpec,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
    m_len: int,
    tot_len: int,
    k_step: u32,
)
    requires
        !dtype.is_float_spec(),
        ps.float_meta.is_none(),
        2u64 <= ps.int_step && ps.int_step <= dtype.width_mask_spec(),
        ps.eff_width == crate::quant::int_quant_eff_width_spec(dtype, ps.int_step),
        ps.nan_payloads.len() == 0,
        ps.ulp_errs.len() == 0,
        ps.float_signs.len() == 0,
        k_step == (if dtype.bit_width_spec() - 1 < 2 { (dtype.bit_width_spec() - 1) as u32 } else { 2u32 }),
        0 <= m_len,
        m_len + 1 <= tot_len,
        cw_all.len() == tot_len,
        cw_m.len() == m_len,
        cw_step.len() == tot_len - (m_len + 1),
        cw_all.subrange(0, m_len) =~= cw_m,
        cw_all[m_len] == 1nat,
        cw_all.subrange(m_len + 1, tot_len) =~= cw_step,
        cw_step =~= crate::subexp::unsigned_subexp_bits((ps.int_step - 2) as u64, k_step, dtype.bit_width_spec()),
        preamble_masks_cw_ok(cw_m, ps.has_nodata, ps.nodata_valid, ps.bg_raw, ps.valid, eff_shape, n, dtype),
    ensures
        preamble_cw_ok(cw_all, ps, eff_shape, n, dtype, nodata),
{
    reveal(preamble_cw_ok);
    let w = dtype.bit_width_spec();
    let step_u: u64 = ps.int_step;
    let m2: u64 = (step_u - 2) as u64;
    vstd::arithmetic::power2::lemma2_to64();
    vstd::arithmetic::power2::lemma2_to64_rest();
    if w < 64 {
        lemma_pow2_eq_u64_shift(w);
        let wm_d = dtype.width_mask_spec();
        assert(m2 < (1u64 << w)) by (bit_vector)
            requires step_u >= 2u64, step_u <= wm_d, m2 == sub(step_u, 2u64),
                     (w == 8 && wm_d == 0xFFu64)
                     || (w == 16 && wm_d == 0xFFFFu64)
                     || (w == 32 && wm_d == 0xFFFF_FFFFu64);
    }
    assert forall|bb: Seq<nat>, p: int|
        #![trigger decode_lp_preamble_spec(bb, p, eff_shape, n, dtype, nodata)]
        is_bits(bb) && 0 <= p && p + cw_all.len() <= bb.len()
        && bb.subrange(p, p + cw_all.len() as int) =~= cw_all
    implies decode_lp_preamble_spec(bb, p, eff_shape, n, dtype, nodata)
        == Some((ps, p + cw_all.len() as int))
    by {
        assert(is_bits_opaque(bb)) by { reveal(is_bits_opaque); };
        reveal(decode_lp_preamble_spec);
        reveal(preamble_masks_cw_ok);
        let p2 = p + m_len;
        assert(bb.subrange(p, p + tot_len).subrange(0, m_len) =~= bb.subrange(p, p2));
        assert(bb.subrange(p, p2) =~= cw_m);
        assert(decode_lp_preamble_masks_spec(bb, p, eff_shape, n, dtype)
            == Some((ps.has_nodata, ps.nodata_valid, ps.bg_raw, ps.valid, p2)));
        assert(bb[p2] == cw_all[m_len]);
        assert(bb.subrange(p, p + tot_len).subrange(m_len + 1, tot_len) =~= bb.subrange(p2 + 1, p + tot_len));
        assert(bb.subrange(p2 + 1, p + tot_len) =~= cw_step);
        assert(p2 + 1 + cw_step.len() as int == p + tot_len);
        crate::subexp::lemma_unsigned_subexp_prefix_roundtrip(bb, p2 + 1, m2, k_step, w);
        assert(ps.nan_payloads =~= Seq::empty());
        assert(ps.ulp_errs =~= Seq::empty());
        assert(ps.float_signs =~= Seq::empty());
    };
}

// =========================================================================
// 5. Stage D⁻¹: `run_lp_forward_cascade_verified` <-> `invert_cascade_from_spec`
// =========================================================================

#[cfg_attr(verus_only, verifier::external_body)]
fn choose_pass_hint(
    p: usize,
    eff_shape: &[usize],
    undiff: &Option<Layer>,
    diff_layers: &[Layer],
    eff_width: u32,
    enable_rice: bool,
    enable_slice_k: bool,
) -> (BodyPass, bool, Ar2Coefs) {
    crate::nd::choose_pass_hint_outside(
        p,
        eff_shape,
        undiff,
        diff_layers,
        eff_width,
        enable_rice,
        enable_slice_k,
    )
}

#[cfg_attr(verus_only, verifier::external_body)]
fn choose_layer_entropy_hint(
    layer: &Layer,
    eff_shape: &[usize],
    eff_width: u32,
    k_hdr_bits: u32,
    allow_rice: bool,
    allow_slice: bool,
    allow_sparse: bool,
) -> LayerEntropyChoice {
    crate::nd::choose_layer_entropy_choice(
        layer,
        eff_shape,
        eff_width,
        k_hdr_bits,
        allow_rice,
        allow_slice,
        allow_sparse,
    )
}

pub open spec fn layer_eq_on_valid(a: LayerSpec, b: LayerSpec) -> bool {
    a.start_axis == b.start_axis
        && a.valid =~= b.valid
        && eq_on_valid(a.vals, b.vals, a.valid)
}

pub open spec fn opt_layer_eq_on_valid(a: Option<LayerSpec>, b: Option<LayerSpec>) -> bool {
    match (a, b) {
        (Some(la), Some(lb)) => layer_eq_on_valid(la, lb),
        (None, None) => true,
        _ => false,
    }
}

#[verifier::opaque]
pub open spec fn layers_eq_on_valid(a: Seq<LayerSpec>, b: Seq<LayerSpec>) -> bool {
    a.len() == b.len()
        && forall|k: int| #![trigger a[k]] #![trigger b[k]] 0 <= k < a.len() ==>
            layer_eq_on_valid(a[k], b[k])
}

#[verifier::opaque]
pub open spec fn layer_vals_in_width(l: LayerSpec, eff_width: u32) -> bool {
    l.vals.len() == l.valid.len()
        && forall|idx: int| #![trigger l.vals[idx]] #![trigger l.valid[idx]]
            0 <= idx < l.vals.len() && l.valid[idx] ==> in_signed_width(l.vals[idx], eff_width)
}

pub open spec fn empty_of_layer_spec(l: LayerSpec) -> LayerSpec {
    LayerSpec {
        start_axis: l.start_axis,
        vals: Seq::new(l.valid.len(), |_i: int| 0i64),
        valid: l.valid,
    }
}

#[verifier::opaque]
pub open spec fn empty_layers_match_spec(empties: Seq<LayerSpec>, diffs: Seq<LayerSpec>) -> bool {
    empties.len() == diffs.len()
        && forall|k: int| #![trigger empties[k]] #![trigger diffs[k]] 0 <= k < diffs.len() ==> (
            empties[k].start_axis == diffs[k].start_axis
            && empties[k].valid == diffs[k].valid
            && empties[k].vals =~= Seq::new(diffs[k].valid.len(), |_i: int| 0i64)
        )
}

#[verifier::opaque]
pub open spec fn cascade_inv_ok(
    headers: Seq<PassHeaderSpec>,
    saved_valids: Seq<Option<Seq<bool>>>,
    undiff: Option<LayerSpec>,
    diff_layers: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    eff_width: u32,
    p: int,
    init_vals: Seq<i64>,
    init_valid: Seq<bool>,
) -> bool {
    forall|u_cand: Option<LayerSpec>, d_cand: Seq<LayerSpec>|
        #![trigger invert_cascade_from_spec(headers, saved_valids, u_cand, d_cand, eff_shape, eff_width, p)]
        opt_layer_eq_on_valid(u_cand, undiff) && layers_eq_on_valid(d_cand, diff_layers)
        ==> match invert_cascade_from_spec(headers, saved_valids, u_cand, d_cand, eff_shape, eff_width, p) {
            Some((Some(rec), rem)) => {
                rem.len() == 0
                && rec.valid =~= init_valid
                && eq_on_valid(rec.vals, init_vals, init_valid)
            }
            _ => false,
        }
}

proof fn lemma_eq_on_valid_trans(a: Seq<i64>, b: Seq<i64>, c: Seq<i64>, valid: Seq<bool>)
    requires
        eq_on_valid(a, b, valid),
        eq_on_valid(b, c, valid),
    ensures
        eq_on_valid(a, c, valid),
{
    reveal(eq_on_valid);
    assert forall|idx: int| #![trigger a[idx]] #![trigger c[idx]] #![trigger valid[idx]]
        0 <= idx < valid.len() && valid[idx] implies a[idx] == c[idx]
    by {
        let bv = b[idx];
        assert(a[idx] == bv && bv == c[idx]);
    };
}

proof fn lemma_eq_on_valid_ext_mask(a: Seq<i64>, b: Seq<i64>, v1: Seq<bool>, v2: Seq<bool>)
    requires
        v1 =~= v2,
        eq_on_valid(a, b, v1),
    ensures
        eq_on_valid(a, b, v2),
{
    assert(v1 == v2);
}

proof fn lemma_invert_cascade_prefix_eq(
    h1: Seq<PassHeaderSpec>,
    h2: Seq<PassHeaderSpec>,
    sv1: Seq<Option<Seq<bool>>>,
    sv2: Seq<Option<Seq<bool>>>,
    u: Option<LayerSpec>,
    d: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    eff_width: u32,
    p_top: int,
)
    requires
        0 <= p_top <= h1.len(),
        p_top <= h2.len(),
        p_top <= sv1.len(),
        p_top <= sv2.len(),
        h1.subrange(0, p_top) =~= h2.subrange(0, p_top),
        sv1.subrange(0, p_top) =~= sv2.subrange(0, p_top),
    ensures
        invert_cascade_from_spec(h1, sv1, u, d, eff_shape, eff_width, p_top)
            == invert_cascade_from_spec(h2, sv2, u, d, eff_shape, eff_width, p_top),
    decreases p_top,
{
    reveal(invert_cascade_from_spec);
    if p_top > 0 {
        assert(h1[p_top - 1] == h1.subrange(0, p_top)[p_top - 1]);
        assert(h2[p_top - 1] == h2.subrange(0, p_top)[p_top - 1]);
        assert(sv1[p_top - 1] == sv1.subrange(0, p_top)[p_top - 1]);
        assert(sv2[p_top - 1] == sv2.subrange(0, p_top)[p_top - 1]);
        assert(h1.subrange(0, p_top - 1) =~= h2.subrange(0, p_top - 1)) by {
            assert(h1.subrange(0, p_top).subrange(0, p_top - 1) =~= h1.subrange(0, p_top - 1));
            assert(h2.subrange(0, p_top).subrange(0, p_top - 1) =~= h2.subrange(0, p_top - 1));
        };
        assert(sv1.subrange(0, p_top - 1) =~= sv2.subrange(0, p_top - 1)) by {
            assert(sv1.subrange(0, p_top).subrange(0, p_top - 1) =~= sv1.subrange(0, p_top - 1));
            assert(sv2.subrange(0, p_top).subrange(0, p_top - 1) =~= sv2.subrange(0, p_top - 1));
        };
        match invert_one_pass_spec(h1[p_top - 1], sv1[p_top - 1], u, d, eff_shape, (p_top - 1) as usize, eff_width) {
            Some((u_prev, d_prev)) => {
                lemma_invert_cascade_prefix_eq(
                    h1, h2, sv1, sv2, u_prev, d_prev, eff_shape, eff_width, p_top - 1,
                );
            }
            None => {}
        }
    }
}

proof fn lemma_suffix_prod_step_le(eff_shape: Seq<usize>, p: int)
    requires
        0 <= p < eff_shape.len(),
        forall|d: int| 0 <= d < eff_shape.len() ==> #[trigger] eff_shape[d] >= 1,
    ensures
        shape_suffix_prod(eff_shape, p + 1) >= 1,
        shape_suffix_prod(eff_shape, p) == (eff_shape[p] as nat) * shape_suffix_prod(eff_shape, p + 1),
        shape_suffix_prod(eff_shape, p) <= shape_suffix_prod(eff_shape, 0),
        shape_suffix_prod(eff_shape, p + 1) <= shape_suffix_prod(eff_shape, p),
    decreases p,
{
    crate::order::lemma_suffix_prod_pos(eff_shape, p + 1);
    let sp1 = shape_suffix_prod(eff_shape, p + 1);
    assert(sp1 <= (eff_shape[p] as nat) * sp1) by (nonlinear_arith)
        requires eff_shape[p] >= 1, sp1 >= 1;
    if p > 0 {
        lemma_suffix_prod_step_le(eff_shape, p - 1);
    }
}

proof fn lemma_tail_slice_prod_eq_suffix(eff_shape: Seq<usize>, p: int)
    requires
        0 <= p <= eff_shape.len(),
    ensures
        ({
            let tail = eff_shape.subrange(p, eff_shape.len() as int);
            shape_prod_spec(tail, tail.len() as int) == shape_suffix_prod(eff_shape, p)
        }),
{
    let m = eff_shape.len() as int;
    let tail = eff_shape.subrange(p, m);
    lemma_shape_prod_eq_suffix_prod(tail);
    lemma_suffix_prod_subrange(eff_shape, p);
}

proof fn lemma_suffix_prod_subrange(s: Seq<usize>, k: int)
    requires
        0 <= k <= s.len(),
    ensures
        shape_suffix_prod(s, k) == shape_suffix_prod(s.subrange(k, s.len() as int), 0),
    decreases s.len() - k,
{
    if k < s.len() {
        lemma_suffix_prod_subrange(s, k + 1);
        let sub = s.subrange(k, s.len() as int);
        let sub1 = s.subrange(k + 1, s.len() as int);
        assert(sub.subrange(1, sub.len() as int) =~= sub1);
        lemma_suffix_prod_subrange_step1(sub);
    }
}

proof fn lemma_suffix_prod_subrange_step1(s: Seq<usize>)
    requires
        s.len() >= 1,
    ensures
        shape_suffix_prod(s, 1) == shape_suffix_prod(s.subrange(1, s.len() as int), 0),
{
    lemma_suffix_prod_subrange_shift(s, s.subrange(1, s.len() as int), 1);
}

proof fn lemma_suffix_prod_subrange_shift(s: Seq<usize>, sub: Seq<usize>, i: int)
    requires
        1 <= i <= s.len(),
        sub == s.subrange(1, s.len() as int),
    ensures
        shape_suffix_prod(s, i) == shape_suffix_prod(sub, i - 1),
    decreases s.len() - i,
{
    if i < s.len() {
        lemma_suffix_prod_subrange_shift(s, sub, i + 1);
        assert(s[i] == sub[i - 1]);
    }
}

fn map_ar2_fwd_layers_exec(
    diff_layers: Vec<Layer>,
    eff_shape: &[usize],
    p: usize,
    coef: Ar2Coefs,
    eff_width: u32,
) -> (updated: Vec<Layer>)
    requires
        p < eff_shape@.len(),
        1 <= eff_width <= 64,
        coef.is_valid_q4(),
        forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==> (
            layer_vals_in_width(diff_layers@[k].spec_view(), eff_width)
            && diff_layers@[k].start_axis <= eff_shape@.len()
        ),
    ensures
        updated@.len() == diff_layers@.len(),
        forall|k: int| #![trigger updated@[k]] 0 <= k < updated@.len() ==> (
            updated@[k].start_axis == diff_layers@[k].start_axis
            && updated@[k].valid@ == diff_layers@[k].valid@
            && layer_vals_in_width(updated@[k].spec_view(), eff_width)
            && updated@[k].start_axis <= eff_shape@.len()
            && updated@[k].vals@ =~= ar2_layer_exec_forward_spec(
                diff_layers@[k].vals@, diff_layers@[k].valid@, eff_shape@, p as int, coef, eff_width,
            )
        ),
        forall|cand: Seq<LayerSpec>|
            #![trigger map_ar2_inv_layers_spec(cand, eff_shape@, p as int, coef, eff_width)]
            layers_eq_on_valid(cand, layers_to_spec(updated@))
            ==> layers_eq_on_valid(
                map_ar2_inv_layers_spec(cand, eff_shape@, p as int, coef, eff_width),
                layers_to_spec(diff_layers@),
            ),
{
    let ghost orig_layers = diff_layers@;
    let n_l = diff_layers.len();
    let mut rev = reverse_layers(diff_layers);
    let mut updated: Vec<Layer> = Vec::with_capacity(n_l);
    while rev.len() > 0
        invariant
            p < eff_shape@.len(),
            1 <= eff_width <= 64,
            coef.is_valid_q4(),
            n_l == orig_layers.len(),
            updated@.len() + rev@.len() == n_l,
            forall|k: int| #![trigger orig_layers[k]] 0 <= k < n_l ==> (
                layer_vals_in_width(orig_layers[k].spec_view(), eff_width)
                && orig_layers[k].start_axis <= eff_shape@.len()
            ),
            forall|k: int| #![trigger rev@[k]] 0 <= k < rev@.len() ==> rev@[k] == orig_layers[n_l - 1 - k],
            forall|k: int| #![trigger updated@[k]] 0 <= k < updated@.len() ==> (
                updated@[k].start_axis == orig_layers[k].start_axis
                && updated@[k].valid@ == orig_layers[k].valid@
                && layer_vals_in_width(updated@[k].spec_view(), eff_width)
                && updated@[k].start_axis <= eff_shape@.len()
                && updated@[k].vals@ =~= ar2_layer_exec_forward_spec(
                    orig_layers[k].vals@, orig_layers[k].valid@, eff_shape@, p as int, coef, eff_width,
                )
            ),
        decreases rev@.len(),
    {
        if let Some(mut lt) = rev.pop() {
            let ghost idx = updated@.len() as int;
            proof {
                assert(lt == orig_layers[idx]);
                reveal(layer_vals_in_width);
            }
            apply_ar2_forward_layer(&mut lt, eff_shape, p, coef, eff_width);
            proof {
                reveal(layer_vals_in_width);
            }
            updated.push(lt);
        }
    }
    proof {
        assert forall|cand: Seq<LayerSpec>|
            #![trigger map_ar2_inv_layers_spec(cand, eff_shape@, p as int, coef, eff_width)]
            layers_eq_on_valid(cand, layers_to_spec(updated@))
        implies layers_eq_on_valid(
            map_ar2_inv_layers_spec(cand, eff_shape@, p as int, coef, eff_width),
            layers_to_spec(orig_layers),
        ) by {
            reveal(layers_eq_on_valid);
            let inv_c = map_ar2_inv_layers_spec(cand, eff_shape@, p as int, coef, eff_width);
            let orig_s = layers_to_spec(orig_layers);
            assert forall|j: int| #![trigger inv_c[j]] #![trigger orig_s[j]]
                0 <= j < inv_c.len() implies layer_eq_on_valid(inv_c[j], orig_s[j])
            by {
                assert(layer_eq_on_valid(cand[j], layers_to_spec(updated@)[j]));
                assert(cand[j].valid == orig_layers[j].valid@);
                lemma_eq_on_valid_ext_mask(cand[j].vals, updated@[j].vals@, cand[j].valid, orig_layers[j].valid@);
                lemma_ar2_exec_inverse_ext_valid(
                    cand[j].vals, updated@[j].vals@, orig_layers[j].valid@, eff_shape@, p as int, coef, eff_width,
                );
                assert(layer_vals_in_width(orig_layers[j].spec_view(), eff_width));
                reveal(layer_vals_in_width);
                lemma_ar2_exec_roundtrip(
                    orig_layers[j].vals@, orig_layers[j].valid@, eff_shape@, p as int, coef, eff_width,
                );
                lemma_eq_on_valid_refl(orig_layers[j].vals@, orig_layers[j].valid@);
                lemma_eq_on_valid_trans(
                    inv_c[j].vals,
                    ar2_layer_exec_inverse_spec(updated@[j].vals@, orig_layers[j].valid@, eff_shape@, p as int, coef, eff_width),
                    orig_layers[j].vals@,
                    orig_layers[j].valid@,
                );
            };
        };
    }
    updated
}

fn map_channel_fwd_layers_exec(
    diff_layers: Vec<Layer>,
    axis_len: usize,
    gains: &[i32],
    eff_width: u32,
    m_axes: Ghost<usize>,
) -> (updated: Vec<Layer>)
    requires
        axis_len >= 2,
        gains@.len() == axis_len - 1,
        forall|gi: int| #![trigger gains@[gi]] 0 <= gi < gains@.len() ==> -64 <= gains@[gi] <= 63,
        1 <= eff_width <= 64,
        forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==> (
            layer_vals_in_width(diff_layers@[k].spec_view(), eff_width)
            && diff_layers@[k].start_axis <= m_axes@
        ),
    ensures
        updated@.len() == diff_layers@.len(),
        forall|k: int| #![trigger updated@[k]] 0 <= k < updated@.len() ==> (
            updated@[k].start_axis == diff_layers@[k].start_axis
            && updated@[k].valid@ == diff_layers@[k].valid@
            && layer_vals_in_width(updated@[k].spec_view(), eff_width)
            && updated@[k].start_axis <= m_axes@
            && updated@[k].vals@ =~= channel_layer_forward_spec(
                diff_layers@[k].vals@, diff_layers@[k].valid@, axis_len as nat, gains@, eff_width,
            )
        ),
        forall|cand: Seq<LayerSpec>|
            #![trigger map_channel_inv_layers_spec(cand, axis_len as nat, gains@, eff_width)]
            layers_eq_on_valid(cand, layers_to_spec(updated@))
            ==> layers_eq_on_valid(
                map_channel_inv_layers_spec(cand, axis_len as nat, gains@, eff_width),
                layers_to_spec(diff_layers@),
            ),
{
    let ghost orig_layers = diff_layers@;
    let n_l = diff_layers.len();
    let mut rev = reverse_layers(diff_layers);
    let mut updated: Vec<Layer> = Vec::with_capacity(n_l);
    while rev.len() > 0
        invariant
            axis_len >= 2,
            gains@.len() == axis_len - 1,
            forall|gi: int| #![trigger gains@[gi]] 0 <= gi < gains@.len() ==> -64 <= gains@[gi] <= 63,
            1 <= eff_width <= 64,
            n_l == orig_layers.len(),
            updated@.len() + rev@.len() == n_l,
            forall|k: int| #![trigger orig_layers[k]] 0 <= k < n_l ==> (
                layer_vals_in_width(orig_layers[k].spec_view(), eff_width)
                && orig_layers[k].start_axis <= m_axes@
            ),
            forall|k: int| #![trigger rev@[k]] 0 <= k < rev@.len() ==> rev@[k] == orig_layers[n_l - 1 - k],
            forall|k: int| #![trigger updated@[k]] 0 <= k < updated@.len() ==> (
                updated@[k].start_axis == orig_layers[k].start_axis
                && updated@[k].valid@ == orig_layers[k].valid@
                && layer_vals_in_width(updated@[k].spec_view(), eff_width)
                && updated@[k].start_axis <= m_axes@
                && updated@[k].vals@ =~= channel_layer_forward_spec(
                    orig_layers[k].vals@, orig_layers[k].valid@, axis_len as nat, gains@, eff_width,
                )
            ),
        decreases rev@.len(),
    {
        if let Some(mut lt) = rev.pop() {
            let ghost idx = updated@.len() as int;
            proof {
                assert(lt == orig_layers[idx]);
                reveal(layer_vals_in_width);
            }
            apply_channel_forward_layer(&mut lt, axis_len, gains, eff_width);
            proof {
                reveal(layer_vals_in_width);
            }
            updated.push(lt);
        }
    }
    proof {
        assert forall|cand: Seq<LayerSpec>|
            #![trigger map_channel_inv_layers_spec(cand, axis_len as nat, gains@, eff_width)]
            layers_eq_on_valid(cand, layers_to_spec(updated@))
        implies layers_eq_on_valid(
            map_channel_inv_layers_spec(cand, axis_len as nat, gains@, eff_width),
            layers_to_spec(orig_layers),
        ) by {
            reveal(layers_eq_on_valid);
            let inv_c = map_channel_inv_layers_spec(cand, axis_len as nat, gains@, eff_width);
            let orig_s = layers_to_spec(orig_layers);
            assert forall|j: int| #![trigger inv_c[j]] #![trigger orig_s[j]]
                0 <= j < inv_c.len() implies layer_eq_on_valid(inv_c[j], orig_s[j])
            by {
                assert(layer_eq_on_valid(cand[j], layers_to_spec(updated@)[j]));
                assert(cand[j].valid == orig_layers[j].valid@);
                lemma_eq_on_valid_ext_mask(cand[j].vals, updated@[j].vals@, cand[j].valid, orig_layers[j].valid@);
                lemma_channel_layer_inverse_ext_valid(
                    cand[j].vals, updated@[j].vals@, orig_layers[j].valid@, axis_len as nat, gains@, eff_width,
                );
                assert(layer_vals_in_width(orig_layers[j].spec_view(), eff_width));
                reveal(layer_vals_in_width);
                lemma_channel_layer_roundtrip(
                    orig_layers[j].vals@, orig_layers[j].valid@, axis_len as nat, gains@, eff_width,
                );
                lemma_eq_on_valid_refl(orig_layers[j].vals@, orig_layers[j].valid@);
                lemma_eq_on_valid_trans(
                    inv_c[j].vals,
                    channel_layer_inverse_spec(updated@[j].vals@, orig_layers[j].valid@, axis_len as nat, gains@, eff_width),
                    orig_layers[j].vals@,
                    orig_layers[j].valid@,
                );
            };
        };
    }
    updated
}

fn sanitize_channel_gains_exec(hint: &[i32], g_len: usize) -> (out: Vec<i32>)
    requires
        hint@.len() == g_len,
    ensures
        out@.len() == g_len,
        forall|gi: int| #![trigger out@[gi]] 0 <= gi < g_len ==> (
            -64 <= out@[gi] <= 63
            && in_signed_width(out@[gi] as i64, (COEF_SHIFT + 3) as u32)
        ),
{
    let mut out: Vec<i32> = Vec::with_capacity(g_len);
    let mut i: usize = 0;
    while i < g_len
        invariant
            0 <= i <= g_len,
            hint@.len() == g_len,
            out@.len() == i,
            forall|gi: int| #![trigger out@[gi]] 0 <= gi < i ==> (
                -64 <= out@[gi] <= 63
                && in_signed_width(out@[gi] as i64, (COEF_SHIFT + 3) as u32)
            ),
        decreases g_len - i,
    {
        let h = hint[i];
        let g: i32 = if h < -64 {
            -64
        } else if h > 63 {
            63
        } else {
            h
        };
        proof {
            let g64: i64 = g as i64;
            assert((((g64 as u64) << 57u32) as i64) >> 57u32 == g64) by (bit_vector)
                requires -64i64 <= g64 && g64 <= 63i64;
        }
        out.push(g);
        i += 1;
    }
    out
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_cascade_step_axis1(
    h_prev: Seq<PassHeaderSpec>,
    sv_prev: Seq<Option<Seq<bool>>>,
    hdr: PassHeaderSpec,
    u_prev: Option<LayerSpec>,
    u_next: Option<LayerSpec>,
    d_specs: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    eff_width: u32,
    p: usize,
    init_vals: Seq<i64>,
    init_valid: Seq<bool>,
)
    requires
        (p as int) < eff_shape.len(),
        h_prev.len() == p,
        sv_prev.len() == p,
        hdr == (PassHeaderSpec {
            axis_len: eff_shape[p as int],
            has_undiff: u_prev.is_some(),
            use_delta: false,
            body: BodyPassSpec::Identity,
            undiff_coefs: None,
        }),
        eff_shape[p as int] <= 1,
        forall|d: int| 0 <= d < eff_shape.len() ==> #[trigger] eff_shape[d] >= 1,
        shape_suffix_prod(eff_shape, 0) <= usize::MAX as nat,
        match (u_prev, u_next) {
            (Some(up), Some(un)) => up.start_axis == p && un.start_axis == p + 1 && un.vals == up.vals && un.valid == up.valid,
            (None, None) => true,
            _ => false,
        },
        cascade_inv_ok(h_prev, sv_prev, u_prev, d_specs, eff_shape, eff_width, p as int, init_vals, init_valid),
    ensures
        cascade_inv_ok(
            h_prev.push(hdr),
            sv_prev.push(None),
            u_next,
            d_specs,
            eff_shape,
            eff_width,
            (p + 1) as int,
            init_vals,
            init_valid,
        ),
{
    let h_new = h_prev.push(hdr);
    let sv_new = sv_prev.push(None);
    lemma_suffix_prod_step_le(eff_shape, p as int);
    lemma_tail_slice_prod_eq_suffix(eff_shape, (p + 1) as int);
    assert(h_new.subrange(0, p as int) =~= h_prev);
    assert(sv_new.subrange(0, p as int) =~= sv_prev);
    reveal(cascade_inv_ok);
    assert forall|u_cand: Option<LayerSpec>, d_cand: Seq<LayerSpec>|
        #![trigger invert_cascade_from_spec(h_new, sv_new, u_cand, d_cand, eff_shape, eff_width, (p + 1) as int)]
        opt_layer_eq_on_valid(u_cand, u_next) && layers_eq_on_valid(d_cand, d_specs)
    implies match invert_cascade_from_spec(h_new, sv_new, u_cand, d_cand, eff_shape, eff_width, (p + 1) as int) {
        Some((Some(rec), rem)) => rem.len() == 0 && rec.valid =~= init_valid && eq_on_valid(rec.vals, init_vals, init_valid),
        _ => false,
    } by {
        reveal(invert_cascade_from_spec);
        let u_back = match u_cand {
            Some(uc) => Some(LayerSpec { start_axis: p, vals: uc.vals, valid: uc.valid }),
            None => None,
        };
        assert(opt_layer_eq_on_valid(u_back, u_prev));
        lemma_invert_cascade_prefix_eq(
            h_new, h_prev, sv_new, sv_prev, u_back, d_cand, eff_shape, eff_width, p as int,
        );
    };
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_cascade_step_gt1(
    h_prev: Seq<PassHeaderSpec>,
    sv_prev: Seq<Option<Seq<bool>>>,
    hdr: PassHeaderSpec,
    sv_slot: Option<Seq<bool>>,
    u_prev: Option<LayerSpec>,
    u_next: Option<LayerSpec>,
    d_before: Seq<LayerSpec>,
    d_after_body: Seq<LayerSpec>,
    d_next: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    eff_width: u32,
    p: usize,
    tail_len: usize,
    init_vals: Seq<i64>,
    init_valid: Seq<bool>,
)
    requires
        (p as int) < eff_shape.len(),
        1 <= eff_width <= 64,
        h_prev.len() == p,
        sv_prev.len() == p,
        hdr.axis_len == eff_shape[p as int],
        hdr.axis_len >= 2,
        forall|d: int| 0 <= d < eff_shape.len() ==> #[trigger] eff_shape[d] >= 1,
        shape_suffix_prod(eff_shape, 0) <= usize::MAX as nat,
        tail_len as nat == shape_suffix_prod(eff_shape, (p + 1) as int),
        // Body inverse recovers `d_before` modulo `layers_eq_on_valid`:
        forall|rem_cand: Seq<LayerSpec>|
            #![trigger layers_eq_on_valid(rem_cand, d_after_body)]
            layers_eq_on_valid(rem_cand, d_after_body)
            ==> layers_eq_on_valid(
                match hdr.body {
                    BodyPassSpec::Identity => rem_cand,
                    BodyPassSpec::Homogeneous(c) => map_ar2_inv_layers_spec(rem_cand, eff_shape, p as int, c, eff_width),
                    BodyPassSpec::Channel(gains) => map_channel_inv_layers_spec(rem_cand, hdr.axis_len as nat, gains, eff_width),
                },
                d_before,
            ),
        // Undiff relation:
        hdr.has_undiff == u_prev.is_some(),
        !hdr.has_undiff ==> (sv_slot.is_none() && u_next.is_none() && d_next == d_after_body),
        hdr.has_undiff ==> ({
            let up = u_prev.unwrap();
            let c_u = hdr.undiff_coefs.unwrap();
            up.start_axis == p
            && layer_vals_in_width(up, eff_width)
            && up.vals.len() == (hdr.axis_len as nat) * (tail_len as nat)
            && hdr.undiff_coefs == Some(c_u)
            && c_u.is_valid_q4()
            && (hdr.use_delta ==> match (u_next, sv_slot) {
                (Some(un), Some(sv)) => {
                    sv == up.valid
                    && un.vals.len() == tail_len
                    && un.valid.len() == tail_len
                    && d_next.len() == d_after_body.len() + 1
                    && d_next.subrange(0, d_after_body.len() as int) =~= d_after_body
                    && ({
                        let bp = d_next[d_after_body.len() as int];
                        bp.vals.len() == (hdr.axis_len as nat) * (tail_len as nat)
                        && bp.valid.len() == (hdr.axis_len as nat) * (tail_len as nat)
                        && (un.vals, un.valid, bp.vals, bp.valid)
                            == peel_layer_forward_spec(
                                up.vals, up.valid, hdr.axis_len as nat, tail_len as nat, c_u, eff_width,
                            )
                    })
                }
                _ => false,
            })
            && (!hdr.use_delta ==> (
                u_next.is_none()
                && sv_slot.is_none()
                && d_next.len() == d_after_body.len() + 1
                && d_next.subrange(0, d_after_body.len() as int) =~= d_after_body
                && ({
                    let bp = d_next[d_after_body.len() as int];
                    bp.start_axis == p
                    && bp.valid == up.valid
                    && bp.vals =~= ar2_layer_exec_forward_spec(
                        up.vals, up.valid, eff_shape, p as int, c_u, eff_width,
                    )
                })
            ))
        }),
        cascade_inv_ok(h_prev, sv_prev, u_prev, d_before, eff_shape, eff_width, p as int, init_vals, init_valid),
    ensures
        cascade_inv_ok(
            h_prev.push(hdr),
            sv_prev.push(sv_slot),
            u_next,
            d_next,
            eff_shape,
            eff_width,
            (p + 1) as int,
            init_vals,
            init_valid,
        ),
{
    let h_new = h_prev.push(hdr);
    let sv_new = sv_prev.push(sv_slot);
    lemma_suffix_prod_step_le(eff_shape, p as int);
    lemma_tail_slice_prod_eq_suffix(eff_shape, (p + 1) as int);
    assert(tail_len >= 1);
    assert((hdr.axis_len as nat) * (tail_len as nat) == shape_suffix_prod(eff_shape, p as int));
    assert((hdr.axis_len as nat) * (tail_len as nat) <= usize::MAX as nat);
    assert(h_new.subrange(0, p as int) =~= h_prev);
    assert(sv_new.subrange(0, p as int) =~= sv_prev);
    reveal(cascade_inv_ok);
    assert forall|u_cand: Option<LayerSpec>, d_cand: Seq<LayerSpec>|
        #![trigger invert_cascade_from_spec(h_new, sv_new, u_cand, d_cand, eff_shape, eff_width, (p + 1) as int)]
        opt_layer_eq_on_valid(u_cand, u_next) && layers_eq_on_valid(d_cand, d_next)
    implies match invert_cascade_from_spec(h_new, sv_new, u_cand, d_cand, eff_shape, eff_width, (p + 1) as int) {
        Some((Some(rec), rem)) => rem.len() == 0 && rec.valid =~= init_valid && eq_on_valid(rec.vals, init_vals, init_valid),
        _ => false,
    } by {
        reveal(invert_cascade_from_spec);
        reveal(layers_eq_on_valid);
        let (u_mid, rem_cand): (Option<LayerSpec>, Seq<LayerSpec>) = if hdr.has_undiff {
            let up = u_prev.unwrap();
            let c_u = hdr.undiff_coefs.unwrap();
            let k_last = d_after_body.len() as int;
            assert(d_cand.len() == k_last + 1);
            let body_cand = d_cand[k_last];
            let bp = d_next[k_last];
            assert(layer_eq_on_valid(body_cand, bp));
            let rem_c = d_cand.subrange(0, k_last);
            assert(layers_eq_on_valid(rem_c, d_after_body)) by {
                reveal(layers_eq_on_valid);
                assert forall|j: int| #![trigger rem_c[j]] #![trigger d_after_body[j]]
                    0 <= j < k_last implies layer_eq_on_valid(rem_c[j], d_after_body[j])
                by {
                    assert(rem_c[j] == d_cand[j]);
                    assert(d_after_body[j] == d_next[j]);
                    assert(layer_eq_on_valid(d_cand[j], d_next[j]));
                };
            };
            reveal(layer_vals_in_width);
            if hdr.use_delta {
                let un = u_next.unwrap();
                let uc = u_cand.unwrap();
                assert(layer_eq_on_valid(uc, un));
                assert(uc.valid == un.valid && body_cand.valid == bp.valid);
                lemma_eq_on_valid_ext_mask(uc.vals, un.vals, uc.valid, un.valid);
                lemma_eq_on_valid_ext_mask(body_cand.vals, bp.vals, body_cand.valid, bp.valid);
                assert(
                    uc.vals.len() == tail_len
                    && body_cand.vals.len() == (hdr.axis_len as nat) * (tail_len as nat)
                ) by {
                    reveal(eq_on_valid);
                };
                lemma_peel_layer_roundtrip(
                    up.vals, up.valid, hdr.axis_len as nat, tail_len as nat, c_u, eff_width,
                );
                lemma_peel_layer_inverse_ext_valid(
                    uc.vals, un.vals, un.valid,
                    body_cand.vals, bp.vals, bp.valid,
                    up.valid, hdr.axis_len as nat, tail_len as nat, c_u, eff_width,
                );
                let rec_vals = peel_layer_inverse_spec(
                    uc.vals, uc.valid, body_cand.vals, up.valid, hdr.axis_len as nat, tail_len as nat, c_u, eff_width,
                );
                lemma_eq_on_valid_refl(up.vals, up.valid);
                lemma_eq_on_valid_trans(
                    rec_vals,
                    peel_layer_inverse_spec(un.vals, un.valid, bp.vals, up.valid, hdr.axis_len as nat, tail_len as nat, c_u, eff_width),
                    up.vals,
                    up.valid,
                );
                (Some(LayerSpec { start_axis: p, vals: rec_vals, valid: up.valid }), rem_c)
            } else {
                assert(body_cand.valid == up.valid);
                lemma_eq_on_valid_ext_mask(body_cand.vals, bp.vals, body_cand.valid, up.valid);
                lemma_ar2_exec_roundtrip(
                    up.vals, up.valid, eff_shape, p as int, c_u, eff_width,
                );
                lemma_ar2_exec_inverse_ext_valid(
                    body_cand.vals, bp.vals, up.valid, eff_shape, p as int, c_u, eff_width,
                );
                let rec_vals = ar2_layer_exec_inverse_spec(
                    body_cand.vals, body_cand.valid, eff_shape, p as int, c_u, eff_width,
                );
                lemma_eq_on_valid_refl(up.vals, up.valid);
                lemma_eq_on_valid_trans(
                    rec_vals,
                    ar2_layer_exec_inverse_spec(bp.vals, up.valid, eff_shape, p as int, c_u, eff_width),
                    up.vals,
                    up.valid,
                );
                (Some(LayerSpec { start_axis: body_cand.start_axis, vals: rec_vals, valid: body_cand.valid }), rem_c)
            }
        } else {
            assert(layers_eq_on_valid(d_cand, d_after_body)) by {
                reveal(layers_eq_on_valid);
            };
            (u_cand, d_cand)
        };
        assert(opt_layer_eq_on_valid(u_mid, u_prev));
        assert(layers_eq_on_valid(rem_cand, d_after_body));
        let d_out = match hdr.body {
            BodyPassSpec::Identity => rem_cand,
            BodyPassSpec::Homogeneous(c) => map_ar2_inv_layers_spec(rem_cand, eff_shape, p as int, c, eff_width),
            BodyPassSpec::Channel(gains) => map_channel_inv_layers_spec(rem_cand, hdr.axis_len as nat, gains, eff_width),
        };
        assert(layers_eq_on_valid(d_out, d_before));
        assert(invert_one_pass_spec(hdr, sv_slot, u_cand, d_cand, eff_shape, p, eff_width) == Some((u_mid, d_out)));
        lemma_invert_cascade_prefix_eq(
            h_new, h_prev, sv_new, sv_prev, u_mid, d_out, eff_shape, eff_width, p as int,
        );
    };
}

/// Spec describing the exact structural invariant between `headers` and `(saved_valids, empty_layers, cur_uv)`
/// at pass `p` so `write_lp_pass_headers_verified` matches `decode_pass_headers_loop_spec` 1-to-1!
pub(crate) open spec fn header_wire_valid_spec(hdr: PassHeaderSpec, p: usize, m: nat, had_diff_before: bool) -> bool {
    PassHeader::wf_spec(hdr)
        && (hdr.axis_len <= 1 ==> (!hdr.use_delta && matches!(hdr.body, BodyPassSpec::Identity) && hdr.undiff_coefs.is_none()))
        && (hdr.axis_len > 1 ==> (
            (!had_diff_before ==> matches!(hdr.body, BodyPassSpec::Identity))
            && (match hdr.body {
                BodyPassSpec::Homogeneous(c) => c.c1 != 0 || c.c2 != 0,
                BodyPassSpec::Channel(g) => (
                    p + 1 == m
                    && hdr.axis_len <= MAX_CHANNEL_SLICES
                    && had_diff_before
                    && g.len() == hdr.axis_len - 1
                    && forall|gi: int| #![trigger g[gi]] 0 <= gi < g.len() ==> (
                        -64 <= g[gi] <= 63
                        && in_signed_width(g[gi] as i64, (COEF_SHIFT + 3) as u32)
                    )
                ),
                BodyPassSpec::Identity => true,
            })
            && (hdr.has_undiff ==> hdr.undiff_coefs.is_some())
            && (!hdr.has_undiff ==> (!hdr.use_delta && hdr.undiff_coefs.is_none()))
        ))
}

#[allow(clippy::type_complexity)]
pub(crate) fn run_lp_forward_cascade_verified(
    vals: Vec<i64>,
    valid: Vec<bool>,
    eff_shape: &[usize],
    eff_width: u32,
    enable_rice: bool,
    enable_slice_k: bool,
) -> (res: (
    Vec<PassHeader>,
    Option<Layer>,
    Vec<Layer>,
    Ghost<Seq<Option<Seq<bool>>>>,
    Ghost<Seq<Option<Seq<bool>>>>,
    Ghost<Seq<Seq<LayerSpec>>>,
))
    requires
        vals@.len() == valid@.len(),
        1 <= eff_width <= 64,
        forall|d: int| 0 <= d < eff_shape@.len() ==> #[trigger] eff_shape@[d] >= 1,
        shape_suffix_prod(eff_shape@, 0) == vals@.len(),
        forall|k: int| #![trigger vals@[k]] #![trigger valid@[k]]
            0 <= k < vals@.len() && valid@[k] ==> in_signed_width(vals@[k], eff_width),
    ensures
        ({
            let (headers, undiff, diff_layers, sv_g, uvs_g, emps_g) = res;
            let m = eff_shape@.len();
            headers@.len() == m
            && sv_g@.len() == m
            && uvs_g@.len() == m + 1
            && emps_g@.len() == m + 1
            && (match undiff {
                Some(ref u) => (
                    u.start_axis == m
                    && u.vals@.len() == 1
                    && u.valid@.len() == 1
                    && layer_vals_in_width(u.spec_view(), eff_width)
                ),
                None => true,
            })
            && (forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==> (
                layer_vals_in_width(diff_layers@[k].spec_view(), eff_width)
                && diff_layers@[k].start_axis <= m
            ))
            && empty_layers_match_spec(emps_g@[m as int], layers_to_spec(diff_layers@))
            && cascade_inv_ok(
                headers_to_spec(headers@),
                sv_g@,
                opt_layer_to_spec(undiff),
                layers_to_spec(diff_layers@),
                eff_shape@,
                eff_width,
                m as int,
                vals@,
                valid@,
            )
            && headers_trace_seq_ok(
                headers_to_spec(headers@),
                eff_shape@,
                valid@,
                sv_g@,
                uvs_g@,
                emps_g@,
                match undiff {
                    Some(ref u) => Some(u.valid@),
                    None => None,
                },
                m as int,
            )
        }),
{
    let m = eff_shape.len();
    let n_elems = vals.len();
    let ghost init_vals = vals@;
    let ghost init_valid = valid@;
    let mut undiff: Option<Layer> = Some(Layer {
        start_axis: 0,
        vals,
        valid,
    });
    let mut diff_layers: Vec<Layer> = Vec::new();
    let mut headers: Vec<PassHeader> = Vec::with_capacity(m);
    let ghost mut sv_acc: Seq<Option<Seq<bool>>> = Seq::empty();
    let ghost mut emp_acc: Seq<LayerSpec> = Seq::empty();
    let ghost mut uvs_acc: Seq<Option<Seq<bool>>> = seq![Some(init_valid)];
    let ghost mut emps_acc: Seq<Seq<LayerSpec>> = seq![Seq::empty()];

    proof {
        assert(n_elems == init_vals.len());
        reveal(layer_vals_in_width);
        reveal(empty_layers_match_spec);
        reveal(cascade_inv_ok);
        reveal(headers_trace_seq_ok);
        assert(headers_to_spec(headers@) =~= Seq::empty());
        assert(layers_to_spec(diff_layers@) =~= Seq::empty());
        assert forall|u_cand: Option<LayerSpec>, d_cand: Seq<LayerSpec>|
            #![trigger invert_cascade_from_spec(Seq::empty(), Seq::empty(), u_cand, d_cand, eff_shape@, eff_width, 0)]
            opt_layer_eq_on_valid(u_cand, opt_layer_to_spec(undiff))
            && layers_eq_on_valid(d_cand, Seq::empty())
        implies match invert_cascade_from_spec(Seq::empty(), Seq::empty(), u_cand, d_cand, eff_shape@, eff_width, 0) {
            Some((Some(rec), rem)) => rem.len() == 0 && rec.valid =~= init_valid && eq_on_valid(rec.vals, init_vals, init_valid),
            _ => false,
        } by {
            reveal(invert_cascade_from_spec);
            reveal(layers_eq_on_valid);
        };
    }

    let mut p: usize = 0;
    while p < m
        invariant
            0 <= p <= m,
            m == eff_shape@.len(),
            1 <= eff_width <= 64,
            forall|d: int| 0 <= d < m ==> #[trigger] eff_shape@[d] >= 1,
            shape_suffix_prod(eff_shape@, 0) == init_vals.len(),
            init_vals.len() <= usize::MAX as nat,
            headers@.len() == p,
            sv_acc.len() == p,
            uvs_acc.len() == p + 1,
            emps_acc.len() == p + 1,
            emps_acc[p as int] == emp_acc,
            match undiff {
                Some(ref u) => (
                    u.start_axis == p
                    && u.vals@.len() == shape_suffix_prod(eff_shape@, p as int)
                    && layer_vals_in_width(u.spec_view(), eff_width)
                ),
                None => true,
            },
            forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==> (
                layer_vals_in_width(diff_layers@[k].spec_view(), eff_width)
                && diff_layers@[k].start_axis <= m
            ),
            empty_layers_match_spec(emp_acc, layers_to_spec(diff_layers@)),
            cascade_inv_ok(
                headers_to_spec(headers@),
                sv_acc,
                opt_layer_to_spec(undiff),
                layers_to_spec(diff_layers@),
                eff_shape@,
                eff_width,
                p as int,
                init_vals,
                init_valid,
            ),
            headers_trace_seq_ok(
                headers_to_spec(headers@),
                eff_shape@,
                init_valid,
                sv_acc,
                uvs_acc,
                emps_acc,
                match undiff {
                    Some(ref u) => Some(u.valid@),
                    None => None,
                },
                p as int,
            ),
        decreases m - p,
    {
        let axis_len = eff_shape[p];
        proof {
            lemma_suffix_prod_step_le(eff_shape@, p as int);
            lemma_tail_slice_prod_eq_suffix(eff_shape@, (p + 1) as int);
        }
        let tail_len = shape_product_checked(&eff_shape[p + 1..]).unwrap();
        let ghost pre_h = headers_to_spec(headers@);
        let ghost pre_sv = sv_acc;
        let ghost pre_emp = emp_acc;
        let ghost pre_uvs = uvs_acc;
        let ghost pre_emps = emps_acc;
        let ghost pre_u = opt_layer_to_spec(undiff);
        let ghost pre_d = layers_to_spec(diff_layers@);
        let ghost cur_uv_pre: Option<Seq<bool>> = match pre_u {
            Some(u) => Some(u.valid),
            None => None,
        };

        if axis_len <= 1 {
            let has_u = undiff.is_some();
            if let Some(mut u) = undiff.take() {
                let ghost u_vals_orig = u.vals@;
                let ghost u_valid_orig = u.valid@;
                proof {
                    reveal(layer_vals_in_width);
                    assert(eff_shape@[p as int] == 1usize);
                    assert(shape_suffix_prod(eff_shape@, p as int) == shape_suffix_prod(eff_shape@, (p + 1) as int));
                }
                u.start_axis = p + 1;
                proof {
                    reveal(layer_vals_in_width);
                    assert(u.vals@ == u_vals_orig && u.valid@ == u_valid_orig);
                    assert(layer_vals_in_width(u.spec_view(), eff_width));
                }
                undiff = Some(u);
            }
            let hdr_exec = PassHeader {
                axis_len,
                has_undiff: has_u,
                use_delta: false,
                body: BodyPass::Identity,
                undiff_coefs: None,
            };
            let ghost hdr_s = hdr_exec.spec_view();
            headers.push(hdr_exec);
            proof {
                assert(headers_to_spec(headers@) =~= pre_h.push(hdr_s));
                lemma_cascade_step_axis1(
                    pre_h, pre_sv, hdr_s, pre_u, opt_layer_to_spec(undiff), pre_d,
                    eff_shape@, eff_width, p, init_vals, init_valid,
                );
                let next_uv: Option<Seq<bool>> = match undiff {
                    Some(ref u) => Some(u.valid@),
                    None => None,
                };
                assert(next_uv == cur_uv_pre);
                assert(one_pass_trace_step_spec(
                    hdr_s, eff_shape@, p, cur_uv_pre, pre_emp, None, pre_emp, next_uv,
                ));
                lemma_headers_trace_seq_extend(
                    pre_h, hdr_s, eff_shape@, init_valid, pre_sv, None,
                    pre_uvs, next_uv, pre_emps, pre_emp, cur_uv_pre, p,
                );
                sv_acc = pre_sv.push(None);
                uvs_acc = pre_uvs.push(next_uv);
                emps_acc = pre_emps.push(pre_emp);
            }
            p += 1;
        } else {
            let (body_hint, use_delta_hint, uc_hint) = choose_pass_hint(
                p, eff_shape, &undiff, diff_layers.as_slice(), eff_width, enable_rice, enable_slice_k,
            );
            let had_diff_before = diff_layers.len() > 0;
            let can_channel = p + 1 == m && axis_len <= MAX_CHANNEL_SLICES && had_diff_before;

            let body_pass = if !had_diff_before {
                proof {
                    assert forall|rem_cand: Seq<LayerSpec>|
                        #![trigger layers_eq_on_valid(rem_cand, pre_d)]
                        layers_eq_on_valid(rem_cand, pre_d)
                    implies layers_eq_on_valid(rem_cand, pre_d) by {};
                }
                BodyPass::Identity
            } else {
                match body_hint {
                    BodyPass::Channel(g_raw) if can_channel && g_raw.len() == axis_len - 1 => {
                        let gains = sanitize_channel_gains_exec(g_raw.as_slice(), axis_len - 1);
                        diff_layers = map_channel_fwd_layers_exec(
                            diff_layers, axis_len, gains.as_slice(), eff_width, Ghost(m),
                        );
                        BodyPass::Channel(gains)
                    }
                    other_body => {
                        let c_raw = match other_body {
                            BodyPass::Homogeneous(c) => c,
                            _ => Ar2Coefs { c1: 0, c2: 0 },
                        };
                        let coefs = sanitize_ar2(c_raw.c1, c_raw.c2);
                        if coefs.is_zero() {
                            BodyPass::Identity
                        } else {
                            diff_layers = map_ar2_fwd_layers_exec(
                                diff_layers, eff_shape, p, coefs, eff_width,
                            );
                            BodyPass::Homogeneous(coefs)
                        }
                    }
                }
            };
            let ghost d_after_body = layers_to_spec(diff_layers@);
            proof {
                reveal(empty_layers_match_spec);
                assert(empty_layers_match_spec(pre_emp, d_after_body));
            }

            let mut has_undiff_here = false;
            let mut use_delta = false;
            let mut undiff_coefs = None;
            let ghost mut sv_slot: Option<Seq<bool>> = None;
            let ghost mut next_emp: Seq<LayerSpec> = pre_emp;

            if let Some(u) = undiff.take() {
                has_undiff_here = true;
                let c_u = sanitize_ar2(uc_hint.c1, uc_hint.c2);
                undiff_coefs = Some(c_u);
                if use_delta_hint {
                    use_delta = true;
                    proof {
                        reveal(layer_vals_in_width);
                        assert((axis_len as nat) * (tail_len as nat) <= usize::MAX as nat);
                        assert(axis_len <= usize::MAX / tail_len) by (nonlinear_arith)
                            requires tail_len >= 1, (axis_len as nat) * (tail_len as nat) <= usize::MAX as nat;
                    }
                    let ghost u_valid_saved = u.valid@;
                    let (next_u_d, body_d) =
                        peel_undiff_forward(&u, p, axis_len, tail_len, c_u, eff_width);
                    let ghost body_spec = body_d.spec_view();
                    diff_layers.push(body_d);
                    undiff = Some(next_u_d);
                    proof {
                        reveal(layer_vals_in_width);
                        reveal(empty_layers_match_spec);
                        assert(layers_to_spec(diff_layers@) =~= d_after_body.push(body_spec));
                        sv_slot = Some(u_valid_saved);
                        next_emp = pre_emp.push(empty_of_layer_spec(body_spec));
                    }
                } else {
                    use_delta = false;
                    let mut u_nd = u;
                    proof { reveal(layer_vals_in_width); }
                    apply_ar2_forward_layer(&mut u_nd, eff_shape, p, c_u, eff_width);
                    let ghost body_spec = u_nd.spec_view();
                    diff_layers.push(u_nd);
                    undiff = None;
                    proof {
                        reveal(layer_vals_in_width);
                        reveal(empty_layers_match_spec);
                        assert(layers_to_spec(diff_layers@) =~= d_after_body.push(body_spec));
                        sv_slot = None;
                        next_emp = pre_emp.push(empty_of_layer_spec(body_spec));
                    }
                }
            }

            let hdr_exec = PassHeader {
                axis_len,
                has_undiff: has_undiff_here,
                use_delta,
                body: body_pass,
                undiff_coefs,
            };
            let ghost hdr_s = hdr_exec.spec_view();
            headers.push(hdr_exec);
            proof {
                assert(headers_to_spec(headers@) =~= pre_h.push(hdr_s));
                lemma_cascade_step_gt1(
                    pre_h, pre_sv, hdr_s, sv_slot, pre_u, opt_layer_to_spec(undiff),
                    pre_d, d_after_body, layers_to_spec(diff_layers@),
                    eff_shape@, eff_width, p, tail_len, init_vals, init_valid,
                );
                let next_uv: Option<Seq<bool>> = match undiff {
                    Some(ref u) => Some(u.valid@),
                    None => None,
                };
                assert(one_pass_trace_step_spec(
                    hdr_s, eff_shape@, p, cur_uv_pre, pre_emp, sv_slot, next_emp, next_uv,
                ));
                lemma_headers_trace_seq_extend(
                    pre_h, hdr_s, eff_shape@, init_valid, pre_sv, sv_slot,
                    pre_uvs, next_uv, pre_emps, next_emp, cur_uv_pre, p,
                );
                sv_acc = pre_sv.push(sv_slot);
                emp_acc = next_emp;
                uvs_acc = pre_uvs.push(next_uv);
                emps_acc = pre_emps.push(next_emp);
            }
            p += 1;
        }
    }

    proof {
        if let Some(ref u) = undiff {
            assert(shape_suffix_prod(eff_shape@, m as int) == 1nat);
            reveal(layer_vals_in_width);
        }
    }
    (headers, undiff, diff_layers, Ghost(sv_acc), Ghost(uvs_acc), Ghost(emps_acc))
}

// =========================================================================
// 6. Stage B⁻¹: `write_lp_pass_headers_verified` <-> `decode_pass_headers_loop_spec`
// =========================================================================

pub(crate) open spec fn one_pass_trace_step_spec(
    hdr: PassHeaderSpec,
    eff_shape: Seq<usize>,
    p: usize,
    cur_uv_pre: Option<Seq<bool>>,
    emp_pre: Seq<LayerSpec>,
    sv_slot: Option<Seq<bool>>,
    emp_post: Seq<LayerSpec>,
    cur_uv_post: Option<Seq<bool>>,
) -> bool {
    let m = eff_shape.len();
    let tail_len = shape_suffix_prod(eff_shape, (p + 1) as int);
    hdr.axis_len == eff_shape[p as int]
        && header_wire_valid_spec(hdr, p, m, emp_pre.len() > 0)
        && hdr.has_undiff == cur_uv_pre.is_some()
        && (if hdr.axis_len <= 1 {
            sv_slot.is_none() && emp_post == emp_pre && cur_uv_post == cur_uv_pre
        } else {
            match cur_uv_pre {
                None => sv_slot.is_none() && emp_post == emp_pre && cur_uv_post.is_none(),
                Some(u_valid) => {
                    if hdr.use_delta {
                        u_valid.len() == (hdr.axis_len as nat) * tail_len
                        && ({
                            let (next_v, body_v) = peel_validity_masks_spec(u_valid, hdr.axis_len as nat, tail_len);
                            let pushed = LayerSpec {
                                start_axis: p,
                                vals: Seq::new(u_valid.len(), |_i: int| 0i64),
                                valid: body_v,
                            };
                            sv_slot == Some(u_valid)
                            && emp_post =~= emp_pre.push(pushed)
                            && cur_uv_post == Some(next_v)
                        })
                    } else {
                        let pushed = LayerSpec {
                            start_axis: p,
                            vals: Seq::new(u_valid.len(), |_i: int| 0i64),
                            valid: u_valid,
                        };
                        sv_slot.is_none()
                        && emp_post =~= emp_pre.push(pushed)
                        && cur_uv_post.is_none()
                    }
                }
            }
        })
}

#[verifier::opaque]
pub(crate) open spec fn headers_trace_seq_ok(
    headers: Seq<PassHeaderSpec>,
    eff_shape: Seq<usize>,
    init_valid: Seq<bool>,
    sv: Seq<Option<Seq<bool>>>,
    uvs: Seq<Option<Seq<bool>>>,
    emps: Seq<Seq<LayerSpec>>,
    cur_uv: Option<Seq<bool>>,
    p_len: int,
) -> bool {
    0 <= p_len <= eff_shape.len()
        && headers.len() == p_len
        && sv.len() == p_len
        && uvs.len() == p_len + 1
        && emps.len() == p_len + 1
        && uvs[0] == Some(init_valid)
        && emps[0] =~= Seq::<LayerSpec>::empty()
        && uvs[p_len] == cur_uv
        && forall|k: int| #![trigger headers[k]] 0 <= k < p_len ==>
            one_pass_trace_step_spec(
                headers[k], eff_shape, k as usize, uvs[k], emps[k], sv[k], emps[k + 1], uvs[k + 1],
            )
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_headers_trace_seq_extend(
    h_prev: Seq<PassHeaderSpec>,
    hdr: PassHeaderSpec,
    eff_shape: Seq<usize>,
    init_valid: Seq<bool>,
    sv_prev: Seq<Option<Seq<bool>>>,
    sv_slot: Option<Seq<bool>>,
    uvs_prev: Seq<Option<Seq<bool>>>,
    uv_post: Option<Seq<bool>>,
    emps_prev: Seq<Seq<LayerSpec>>,
    emp_post: Seq<LayerSpec>,
    uv_pre: Option<Seq<bool>>,
    p: usize,
)
    requires
        (p as int) < eff_shape.len(),
        emps_prev.len() == p + 1,
        headers_trace_seq_ok(h_prev, eff_shape, init_valid, sv_prev, uvs_prev, emps_prev, uv_pre, p as int),
        one_pass_trace_step_spec(hdr, eff_shape, p, uv_pre, emps_prev[p as int], sv_slot, emp_post, uv_post),
    ensures
        headers_trace_seq_ok(
            h_prev.push(hdr),
            eff_shape,
            init_valid,
            sv_prev.push(sv_slot),
            uvs_prev.push(uv_post),
            emps_prev.push(emp_post),
            uv_post,
            (p + 1) as int,
        ),
{
    reveal(headers_trace_seq_ok);
    let h_new = h_prev.push(hdr);
    let sv_new = sv_prev.push(sv_slot);
    let uvs_new = uvs_prev.push(uv_post);
    let emps_new = emps_prev.push(emp_post);
    assert forall|k: int| #![trigger h_new[k]] 0 <= k < p + 1 implies
        one_pass_trace_step_spec(
            h_new[k], eff_shape, k as usize, uvs_new[k], emps_new[k], sv_new[k], emps_new[k + 1], uvs_new[k + 1],
        )
    by {
        if k < p {
            assert(h_new[k] == h_prev[k]);
            assert(sv_new[k] == sv_prev[k]);
            assert(uvs_new[k] == uvs_prev[k] && uvs_new[k + 1] == uvs_prev[k + 1]);
            assert(emps_new[k] == emps_prev[k] && emps_new[k + 1] == emps_prev[k + 1]);
        }
    };
}

#[verifier::opaque]
pub open spec fn gains_prefix_cw_ok(cw: Seq<nat>, done: Seq<i32>) -> bool {
    forall|bb: Seq<nat>, p: int, acc_pre: Seq<i32>, rem_after: nat|
        #![trigger read_channel_gains_into_spec(bb, p, acc_pre, (done.len() + rem_after) as nat)]
        is_bits_opaque(bb) && 0 <= p && p + cw.len() <= bb.len() && bb.subrange(p, p + cw.len() as int) =~= cw
        ==> read_channel_gains_into_spec(bb, p, acc_pre, (done.len() + rem_after) as nat)
            == read_channel_gains_into_spec(bb, p + cw.len() as int, acc_pre + done, rem_after)
}

proof fn lemma_gains_prefix_empty()
    ensures
        gains_prefix_cw_ok(Seq::empty(), Seq::empty()),
{
    reveal(gains_prefix_cw_ok);
    assert forall|bb: Seq<nat>, p: int, acc_pre: Seq<i32>, rem_after: nat|
        #![trigger read_channel_gains_into_spec(bb, p, acc_pre, (Seq::<i32>::empty().len() + rem_after) as nat)]
        is_bits_opaque(bb) && 0 <= p && p + Seq::<nat>::empty().len() <= bb.len()
        && bb.subrange(p, p + Seq::<nat>::empty().len() as int) =~= Seq::<nat>::empty()
    implies read_channel_gains_into_spec(bb, p, acc_pre, (Seq::<i32>::empty().len() + rem_after) as nat)
        == read_channel_gains_into_spec(bb, p + Seq::<nat>::empty().len() as int, acc_pre + Seq::<i32>::empty(), rem_after)
    by {
        assert(acc_pre + Seq::<i32>::empty() =~= acc_pre);
        assert((Seq::<i32>::empty().len() + rem_after) as nat == rem_after);
    };
}

proof fn lemma_gains_prefix_step(cw_prev: Seq<nat>, done_prev: Seq<i32>, g: i32)
    requires
        gains_prefix_cw_ok(cw_prev, done_prev),
        in_signed_width(g as i64, (COEF_SHIFT + 3) as u32),
    ensures
        gains_prefix_cw_ok(
            cw_prev + (if g == 0 {
                seq![0nat]
            } else {
                seq![1nat] + signed_subexp_bits(g as i64, COEF_SHIFT, (COEF_SHIFT + 3) as u32)
            }),
            done_prev.push(g),
        ),
{
    let step: Seq<nat> = if g == 0 {
        seq![0nat]
    } else {
        seq![1nat] + signed_subexp_bits(g as i64, COEF_SHIFT, (COEF_SHIFT + 3) as u32)
    };
    let cw_new = cw_prev + step;
    let done_new = done_prev.push(g);
    reveal(gains_prefix_cw_ok);
    assert forall|bb: Seq<nat>, p: int, acc_pre: Seq<i32>, rem_after: nat|
        #![trigger read_channel_gains_into_spec(bb, p, acc_pre, (done_new.len() + rem_after) as nat)]
        is_bits_opaque(bb) && 0 <= p && p + cw_new.len() <= bb.len()
        && bb.subrange(p, p + cw_new.len() as int) =~= cw_new
    implies read_channel_gains_into_spec(bb, p, acc_pre, (done_new.len() + rem_after) as nat)
        == read_channel_gains_into_spec(bb, p + cw_new.len() as int, acc_pre + done_new, rem_after)
    by {
        assert(bb.subrange(p, p + cw_prev.len() as int) =~= cw_prev) by {
            assert(cw_new.subrange(0, cw_prev.len() as int) =~= cw_prev);
            assert(bb.subrange(p, p + cw_new.len() as int).subrange(0, cw_prev.len() as int)
                =~= bb.subrange(p, p + cw_prev.len() as int));
        };
        let rem1: nat = (1 + rem_after) as nat;
        assert((done_new.len() + rem_after) as nat == (done_prev.len() + rem1) as nat);
        assert(read_channel_gains_into_spec(bb, p, acc_pre, (done_prev.len() + rem1) as nat)
            == read_channel_gains_into_spec(bb, p + cw_prev.len() as int, acc_pre + done_prev, rem1));
        let p_mid = p + cw_prev.len() as int;
        assert(bb.subrange(p_mid, p_mid + step.len() as int) =~= step) by {
            assert(cw_new.subrange(cw_prev.len() as int, cw_new.len() as int) =~= step);
            assert(bb.subrange(p, p + cw_new.len() as int).subrange(cw_prev.len() as int, cw_new.len() as int)
                =~= bb.subrange(p_mid, p_mid + step.len() as int));
        };
        if g == 0 {
            assert(bb[p_mid] == 0nat) by { assert(bb[p_mid] == step[0]); };
            reveal(read_channel_gains_into_spec);
        } else {
            let sub_cw = signed_subexp_bits(g as i64, COEF_SHIFT, (COEF_SHIFT + 3) as u32);
            assert(bb[p_mid] == 1nat) by { assert(bb[p_mid] == step[0]); };
            assert(bb.subrange(p_mid + 1, p_mid + step.len() as int) =~= sub_cw) by {
                assert(step.subrange(1, step.len() as int) =~= sub_cw);
                assert(bb.subrange(p_mid, p_mid + step.len() as int).subrange(1, step.len() as int)
                    =~= bb.subrange(p_mid + 1, p_mid + step.len() as int));
            };
            reveal(is_bits_opaque);
            lemma_signed_subexp_prefix_roundtrip(bb, p_mid + 1, g as i64, COEF_SHIFT, (COEF_SHIFT + 3) as u32);
            assert(((g as i64) as i32) == g);
            reveal(read_channel_gains_into_spec);
        }
        assert((acc_pre + done_prev).push(g) =~= acc_pre + done_new);
    };
}

fn write_channel_gains_exec(writer: &mut BitWriter, gains: &[i32])
    requires
        old(writer).wf(),
        forall|gi: int| #![trigger gains@[gi]] 0 <= gi < gains@.len() ==>
            in_signed_width(gains@[gi] as i64, (COEF_SHIFT + 3) as u32),
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        gains_prefix_cw_ok(
            final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int),
            gains@,
        ),
{
    let ghost w0 = writer.bits();
    let mut cw: Ghost<Seq<nat>> = Ghost(Seq::empty());
    proof {
        lemma_gains_prefix_empty();
        assert(gains@.subrange(0, 0) =~= Seq::empty());
        assert(writer.bits() =~= w0 + cw@);
    }
    let mut gi: usize = 0;
    while gi < gains.len()
        invariant
            0 <= gi <= gains@.len(),
            writer.wf(),
            writer.bits() =~= w0 + cw@,
            gains_prefix_cw_ok(cw@, gains@.subrange(0, gi as int)),
            forall|k: int| #![trigger gains@[k]] 0 <= k < gains@.len() ==>
                in_signed_width(gains@[k] as i64, (COEF_SHIFT + 3) as u32),
        decreases gains@.len() - gi,
    {
        let g = gains[gi];
        let ghost pre_cw = cw@;
        if g == 0 {
            writer.write_bit(false);
            proof {
                lemma_gains_prefix_step(pre_cw, gains@.subrange(0, gi as int), g);
                assert(gains@.subrange(0, gi as int).push(g) =~= gains@.subrange(0, (gi + 1) as int));
                assert((w0 + pre_cw).push(0nat) =~= w0 + (pre_cw + seq![0nat]));
            }
            cw = Ghost(pre_cw + seq![0nat]);
        } else {
            writer.write_bit(true);
            write_signed_subexp(writer, g as i64, COEF_SHIFT, COEF_SHIFT + 3);
            let ghost step = seq![1nat] + signed_subexp_bits(g as i64, COEF_SHIFT, (COEF_SHIFT + 3) as u32);
            proof {
                lemma_gains_prefix_step(pre_cw, gains@.subrange(0, gi as int), g);
                assert(gains@.subrange(0, gi as int).push(g) =~= gains@.subrange(0, (gi + 1) as int));
                assert(((w0 + pre_cw).push(1nat)) + signed_subexp_bits(g as i64, COEF_SHIFT, (COEF_SHIFT + 3) as u32)
                    =~= w0 + (pre_cw + step));
            }
            cw = Ghost(pre_cw + step);
        }
        gi += 1;
    }
    proof {
        assert(gains@.subrange(0, gains@.len() as int) =~= gains@);
        assert(writer.bits().subrange(0, w0.len() as int) =~= w0);
        assert(writer.bits().subrange(w0.len() as int, writer.bits().len() as int) =~= cw@);
    }
}

#[verifier::opaque]
pub open spec fn one_pass_hdr_cw_ok(
    cw: Seq<nat>,
    eff_shape: Seq<usize>,
    p: usize,
    uv_pre: Option<Seq<bool>>,
    emp_pre: Seq<LayerSpec>,
    had_diff: bool,
    hdr: PassHeaderSpec,
    sv_slot: Option<Seq<bool>>,
    emp_post: Seq<LayerSpec>,
    uv_post: Option<Seq<bool>>,
) -> bool {
    forall|bb: Seq<nat>, pos: int|
        #![trigger decode_one_pass_header_spec(bb, pos, eff_shape, p, uv_pre, had_diff)]
        is_bits_opaque(bb) && 0 <= pos && pos + cw.len() <= bb.len()
        && bb.subrange(pos, pos + cw.len() as int) =~= cw
        ==> match decode_one_pass_header_spec(bb, pos, eff_shape, p, uv_pre, had_diff) {
            Some((h_dec, sv_dec, pushed_opt, uv_dec, pos_end)) => {
                h_dec == hdr
                && sv_dec == sv_slot
                && uv_dec == uv_post
                && pos_end == pos + cw.len() as int
                && (match pushed_opt {
                    Some(l) => emp_post == emp_pre.push(l),
                    None => emp_post == emp_pre,
                })
            }
            None => false,
        }
}

#[verifier::opaque]
pub open spec fn ar2_coefs_cw_ok(cw: Seq<nat>, decoded: Ar2Coefs) -> bool {
    forall|bb: Seq<nat>, pos: int|
        #![trigger read_ar2_coefs_spec(bb, pos)]
        is_bits_opaque(bb) && 0 <= pos && pos + cw.len() <= bb.len()
        && bb.subrange(pos, pos + cw.len() as int) =~= cw
        ==> read_ar2_coefs_spec(bb, pos) == Some((decoded, pos + cw.len() as int))
}

proof fn lemma_ar2_coefs_cw_decode(bb: Seq<nat>, pos: int, cw: Seq<nat>, decoded: Ar2Coefs)
    requires
        ar2_coefs_cw_ok(cw, decoded),
        is_bits_opaque(bb),
        0 <= pos,
        pos + cw.len() <= bb.len(),
        bb.subrange(pos, pos + cw.len() as int) =~= cw,
    ensures
        read_ar2_coefs_spec(bb, pos) == Some((decoded, pos + cw.len() as int)),
{
    reveal(ar2_coefs_cw_ok);
}

fn write_ar2_coefs_subrange(writer: &mut BitWriter, coefs: Option<Ar2Coefs>)
    requires
        old(writer).wf(),
        match coefs {
            None => true,
            Some(c) => c.is_valid_q4(),
        },
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        ar2_coefs_cw_ok(
            final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int),
            match coefs {
                None => Ar2Coefs { c1: 0, c2: 0 },
                Some(c) => c,
            },
        ),
{
    let ghost w0 = writer.bits();
    let ghost q0 = w0.len() as int;
    write_ar2_coefs(writer, coefs);
    let ghost w1 = writer.bits();
    let ghost cw = w1.subrange(q0, w1.len() as int);
    proof {
        assert(w1.subrange(0, q0) =~= w0);
        assert(cw =~= write_ar2_coefs_bits(coefs));
        reveal(ar2_coefs_cw_ok);
        assert forall|bb: Seq<nat>, pos: int|
            #![trigger read_ar2_coefs_spec(bb, pos)]
            is_bits_opaque(bb) && 0 <= pos && pos + cw.len() <= bb.len()
            && bb.subrange(pos, pos + cw.len() as int) =~= cw
        implies read_ar2_coefs_spec(bb, pos) == Some((
            match coefs { None => Ar2Coefs { c1: 0, c2: 0 }, Some(c) => c },
            pos + cw.len() as int,
        )) by {
            reveal(is_bits_opaque);
            lemma_ar2_coefs_prefix_roundtrip(bb, pos, coefs);
        };
    }
}

#[verifier::opaque]
pub open spec fn body_pass_cw_ok(
    cw: Seq<nat>,
    body: BodyPassSpec,
    axis_len: usize,
    is_ch: bool,
) -> bool {
    forall|bb: Seq<nat>, p2: int|
        #![trigger read_channel_gains_into_spec(bb, p2, Seq::empty(), (axis_len - 1) as nat)]
        #![trigger read_ar2_coefs_spec(bb, p2)]
        is_bits_opaque(bb) && 0 <= p2 && p2 + cw.len() <= bb.len()
        && bb.subrange(p2, p2 + cw.len() as int) =~= cw
        ==> (if is_ch {
            match read_channel_gains_into_spec(bb, p2, Seq::empty(), (axis_len - 1) as nat) {
                Some((gains, p3)) => BodyPassSpec::Channel(gains) == body && p3 == p2 + cw.len() as int,
                None => false,
            }
        } else {
            match read_ar2_coefs_spec(bb, p2) {
                Some((c, p3)) => {
                    let b_dec = if c.c1 == 0 && c.c2 == 0 {
                        BodyPassSpec::Identity
                    } else {
                        BodyPassSpec::Homogeneous(c)
                    };
                    b_dec == body && p3 == p2 + cw.len() as int
                }
                None => false,
            }
        })
}

proof fn lemma_body_pass_cw_decode(
    bb: Seq<nat>,
    p2: int,
    cw: Seq<nat>,
    body: BodyPassSpec,
    axis_len: usize,
    is_ch: bool,
)
    requires
        body_pass_cw_ok(cw, body, axis_len, is_ch),
        is_bits_opaque(bb),
        0 <= p2,
        p2 + cw.len() <= bb.len(),
        bb.subrange(p2, p2 + cw.len() as int) =~= cw,
    ensures
        if is_ch {
            match read_channel_gains_into_spec(bb, p2, Seq::empty(), (axis_len - 1) as nat) {
                Some((gains, p3)) => BodyPassSpec::Channel(gains) == body && p3 == p2 + cw.len() as int,
                None => false,
            }
        } else {
            match read_ar2_coefs_spec(bb, p2) {
                Some((c, p3)) => {
                    let b_dec = if c.c1 == 0 && c.c2 == 0 {
                        BodyPassSpec::Identity
                    } else {
                        BodyPassSpec::Homogeneous(c)
                    };
                    b_dec == body && p3 == p2 + cw.len() as int
                }
                None => false,
            }
        },
{
    reveal(body_pass_cw_ok);
}

fn write_body_pass_subrange(writer: &mut BitWriter, body: &BodyPass, axis_len: usize)
    requires
        old(writer).wf(),
        axis_len >= 2,
        match body.spec_view() {
            BodyPassSpec::Identity => true,
            BodyPassSpec::Homogeneous(c) => c.is_valid_q4() && (c.c1 != 0 || c.c2 != 0),
            BodyPassSpec::Channel(g) => (
                g.len() == axis_len - 1
                && forall|gi: int| #![trigger g[gi]] 0 <= gi < g.len() ==>
                    in_signed_width(g[gi] as i64, (COEF_SHIFT + 3) as u32)
            ),
        },
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        body_pass_cw_ok(
            final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int),
            body.spec_view(),
            axis_len,
            matches!(body.spec_view(), BodyPassSpec::Channel(_)),
        ),
{
    let ghost q0 = writer.bits().len() as int;
    match body {
        BodyPass::Identity => write_ar2_coefs_subrange(writer, None),
        BodyPass::Homogeneous(c) => write_ar2_coefs_subrange(writer, Some(*c)),
        BodyPass::Channel(gains) => write_channel_gains_exec(writer, gains.as_slice()),
    }
    let ghost cw = writer.bits().subrange(q0, writer.bits().len() as int);
    proof {
        reveal(body_pass_cw_ok);
        assert forall|bb: Seq<nat>, p2: int|
            #![trigger read_channel_gains_into_spec(bb, p2, Seq::empty(), (axis_len - 1) as nat)]
            #![trigger read_ar2_coefs_spec(bb, p2)]
            is_bits_opaque(bb) && 0 <= p2 && p2 + cw.len() <= bb.len()
            && bb.subrange(p2, p2 + cw.len() as int) =~= cw
        implies (if matches!(body.spec_view(), BodyPassSpec::Channel(_)) {
            match read_channel_gains_into_spec(bb, p2, Seq::empty(), (axis_len - 1) as nat) {
                Some((gains, p3)) => BodyPassSpec::Channel(gains) == body.spec_view() && p3 == p2 + cw.len() as int,
                None => false,
            }
        } else {
            match read_ar2_coefs_spec(bb, p2) {
                Some((c, p3)) => {
                    let b_dec = if c.c1 == 0 && c.c2 == 0 {
                        BodyPassSpec::Identity
                    } else {
                        BodyPassSpec::Homogeneous(c)
                    };
                    b_dec == body.spec_view() && p3 == p2 + cw.len() as int
                }
                None => false,
            }
        }) by {
            match body.spec_view() {
                BodyPassSpec::Identity => {
                    reveal(ar2_coefs_cw_ok);
                    assert(read_ar2_coefs_spec(bb, p2) == Some((Ar2Coefs { c1: 0, c2: 0 }, p2 + cw.len() as int)));
                }
                BodyPassSpec::Homogeneous(c) => {
                    reveal(ar2_coefs_cw_ok);
                    assert(read_ar2_coefs_spec(bb, p2) == Some((c, p2 + cw.len() as int)));
                }
                BodyPassSpec::Channel(g) => {
                    reveal(gains_prefix_cw_ok);
                    assert((g.len() + 0nat) as nat == g.len());
                    assert(read_channel_gains_into_spec(bb, p2, Seq::empty(), (g.len() + 0nat) as nat)
                        == read_channel_gains_into_spec(bb, p2 + cw.len() as int, Seq::<i32>::empty() + g, 0nat));
                    assert(Seq::<i32>::empty() + g =~= g);
                    reveal(read_channel_gains_into_spec);
                }
            }
        };
    }
}

#[cfg_attr(verus_only, verifier::rlimit(20))]
#[allow(clippy::too_many_arguments)]
fn write_one_pass_header_exec(
    writer: &mut BitWriter,
    hdr: &PassHeader,
    eff_shape: &[usize],
    p: usize,
    had_diff_before: bool,
    uv_pre: Ghost<Option<Seq<bool>>>,
    emp_pre: Ghost<Seq<LayerSpec>>,
    sv_slot: Ghost<Option<Seq<bool>>>,
    emp_post: Ghost<Seq<LayerSpec>>,
    uv_post: Ghost<Option<Seq<bool>>>,
)
    requires
        old(writer).wf(),
        p < eff_shape@.len(),
        forall|d: int| 0 <= d < eff_shape@.len() ==> #[trigger] eff_shape@[d] >= 1,
        shape_suffix_prod(eff_shape@, 0) <= usize::MAX as nat,
        had_diff_before == (emp_pre@.len() > 0),
        one_pass_trace_step_spec(
            hdr.spec_view(), eff_shape@, p, uv_pre@, emp_pre@, sv_slot@, emp_post@, uv_post@,
        ),
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        one_pass_hdr_cw_ok(
            final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int),
            eff_shape@,
            p,
            uv_pre@,
            emp_pre@,
            had_diff_before,
            hdr.spec_view(),
            sv_slot@,
            emp_post@,
            uv_post@,
        ),
{
    let m = eff_shape.len();
    let ghost w0 = writer.bits();
    let ghost q0 = w0.len() as int;
    proof {
        lemma_suffix_prod_step_le(eff_shape@, p as int);
        lemma_tail_slice_prod_eq_suffix(eff_shape@, (p + 1) as int);
    }
    if hdr.axis_len <= 1 {
        proof {
            assert(writer.bits().subrange(0, q0) =~= w0);
            reveal(one_pass_hdr_cw_ok);
        }
        return;
    }

    let can_channel = p + 1 == m && hdr.axis_len <= MAX_CHANNEL_SLICES && had_diff_before;
    let is_ch = matches!(hdr.body, BodyPass::Channel(_));
    if can_channel {
        writer.write_bit(is_ch);
    }
    let ghost w1 = writer.bits();
    let ghost q1 = w1.len() as int;

    if hdr.has_undiff {
        writer.write_bit(hdr.use_delta);
    }
    let ghost w2 = writer.bits();
    let ghost q2 = w2.len() as int;

    if had_diff_before {
        write_body_pass_subrange(writer, &hdr.body, hdr.axis_len);
    }
    let ghost w3 = writer.bits();
    let ghost q3 = w3.len() as int;

    if hdr.has_undiff {
        write_ar2_coefs_subrange(writer, hdr.undiff_coefs);
    }
    let ghost w4 = writer.bits();
    let ghost q4 = w4.len() as int;
    let ghost cw = w4.subrange(q0, q4);
    let ghost cw_body = w3.subrange(q2, q3);
    let ghost cw_uc = w4.subrange(q3, q4);

    proof {
        assert(0 <= q0 <= q1 <= q2 <= q3 <= q4);
        assert(w1.subrange(0, q0) =~= w0);
        assert(w2.subrange(0, q1) =~= w1);
        assert(w3.subrange(0, q2) =~= w2);
        assert(w4.subrange(0, q3) =~= w3);
        assert(w4.subrange(0, q2) =~= w2) by { assert(w4.subrange(0, q3).subrange(0, q2) =~= w4.subrange(0, q2)); };
        assert(w4.subrange(0, q1) =~= w1) by { assert(w4.subrange(0, q2).subrange(0, q1) =~= w4.subrange(0, q1)); };
        assert(w4.subrange(0, q0) =~= w0) by { assert(w4.subrange(0, q1).subrange(0, q0) =~= w4.subrange(0, q0)); };
        if can_channel {
            assert(q1 == q0 + 1 && cw[0] == (if is_ch { 1nat } else { 0nat })) by { assert(w4[q0] == w1[q0]); };
        } else {
            assert(q1 == q0 && !is_ch);
        }
        if hdr.has_undiff {
            assert(q2 == q1 + 1 && cw[q1 - q0] == (if hdr.use_delta { 1nat } else { 0nat })) by { assert(w4[q1] == w2[q1]); };
        } else {
            assert(q2 == q1 && !hdr.use_delta);
        }
        if had_diff_before {
            assert(cw.subrange(q2 - q0, q3 - q0) =~= cw_body) by {
                assert(w4.subrange(q2, q3) =~= w3.subrange(q2, q3)) by {
                    assert(w4.subrange(0, q3).subrange(q2, q3) =~= w4.subrange(q2, q3));
                };
                assert(w4.subrange(q0, q4).subrange(q2 - q0, q3 - q0) =~= w4.subrange(q2, q3));
            };
        }
        if hdr.has_undiff {
            assert(cw.subrange(q3 - q0, q4 - q0) =~= cw_uc) by {
                assert(w4.subrange(q0, q4).subrange(q3 - q0, q4 - q0) =~= w4.subrange(q3, q4));
            };
        }
        lemma_one_pass_hdr_cw_ok(
            cw, cw_body, cw_uc, eff_shape@, p, uv_pre@, emp_pre@, had_diff_before,
            hdr.spec_view(), sv_slot@, emp_post@, uv_post@,
            can_channel, is_ch, q1 - q0, q2 - q0, q3 - q0, q4 - q0,
        );
    }
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_one_pass_hdr_cw_ok(
    cw: Seq<nat>,
    cw_body: Seq<nat>,
    cw_uc: Seq<nat>,
    eff_shape: Seq<usize>,
    p: usize,
    uv_pre: Option<Seq<bool>>,
    emp_pre: Seq<LayerSpec>,
    had_diff: bool,
    hdr: PassHeaderSpec,
    sv_slot: Option<Seq<bool>>,
    emp_post: Seq<LayerSpec>,
    uv_post: Option<Seq<bool>>,
    can_channel: bool,
    is_ch: bool,
    o1: int,
    o2: int,
    o3: int,
    o4: int,
)
    requires
        (p as int) < eff_shape.len(),
        forall|d: int| 0 <= d < eff_shape.len() ==> #[trigger] eff_shape[d] >= 1,
        shape_suffix_prod(eff_shape, 0) <= usize::MAX as nat,
        hdr.axis_len >= 2,
        had_diff == (emp_pre.len() > 0),
        one_pass_trace_step_spec(hdr, eff_shape, p, uv_pre, emp_pre, sv_slot, emp_post, uv_post),
        can_channel == ((p + 1 == eff_shape.len()) && hdr.axis_len <= MAX_CHANNEL_SLICES && had_diff),
        is_ch == matches!(hdr.body, BodyPassSpec::Channel(_)),
        0 <= o1 <= o2 <= o3 <= o4,
        cw.len() == o4,
        can_channel ==> (o1 == 1 && cw[0] == (if is_ch { 1nat } else { 0nat })),
        !can_channel ==> (o1 == 0 && !is_ch),
        hdr.has_undiff ==> (o2 == o1 + 1 && cw[o1] == (if hdr.use_delta { 1nat } else { 0nat })),
        !hdr.has_undiff ==> (o2 == o1 && !hdr.use_delta),
        !had_diff ==> o3 == o2,
        had_diff ==> (
            cw_body.len() == o3 - o2
            && cw.subrange(o2, o3) =~= cw_body
            && body_pass_cw_ok(cw_body, hdr.body, hdr.axis_len, is_ch)
        ),
        !hdr.has_undiff ==> o4 == o3,
        hdr.has_undiff ==> (
            cw_uc.len() == o4 - o3
            && cw.subrange(o3, o4) =~= cw_uc
            && ar2_coefs_cw_ok(cw_uc, hdr.undiff_coefs.unwrap())
        ),
    ensures
        one_pass_hdr_cw_ok(cw, eff_shape, p, uv_pre, emp_pre, had_diff, hdr, sv_slot, emp_post, uv_post),
{
    lemma_suffix_prod_step_le(eff_shape, p as int);
    lemma_tail_slice_prod_eq_suffix(eff_shape, (p + 1) as int);
    let tail_slice = eff_shape.subrange((p + 1) as int, eff_shape.len() as int);
    let tail_prod = shape_prod_spec(tail_slice, tail_slice.len() as int);
    let tail_len = shape_suffix_prod(eff_shape, (p + 1) as int);
    assert(tail_prod == tail_len && 1 <= tail_prod <= usize::MAX as nat);
    let tl_usize: usize = tail_prod as usize;
    assert(tl_usize >= 1 && (tl_usize as nat) == tail_len);
    assert(hdr.axis_len == eff_shape[p as int]);
    assert((hdr.axis_len as nat) * (tl_usize as nat) == shape_suffix_prod(eff_shape, p as int));
    assert((hdr.axis_len as nat) * (tl_usize as nat) <= usize::MAX as nat);
    reveal(one_pass_hdr_cw_ok);
    assert forall|bb: Seq<nat>, pos: int|
        #![trigger decode_one_pass_header_spec(bb, pos, eff_shape, p, uv_pre, had_diff)]
        is_bits_opaque(bb) && 0 <= pos && pos + cw.len() <= bb.len()
        && bb.subrange(pos, pos + cw.len() as int) =~= cw
    implies match decode_one_pass_header_spec(bb, pos, eff_shape, p, uv_pre, had_diff) {
        Some((h_dec, sv_dec, pushed_opt, uv_dec, pos_end)) => {
            h_dec == hdr && sv_dec == sv_slot && uv_dec == uv_post && pos_end == pos + cw.len() as int
            && (match pushed_opt { Some(l) => emp_post == emp_pre.push(l), None => emp_post == emp_pre })
        }
        None => false,
    } by {
        let p1 = pos + o1;
        if can_channel {
            assert(bb[pos] == cw[0]);
        }
        let p2 = pos + o2;
        if hdr.has_undiff {
            assert(bb[p1] == cw[o1]);
        }
        let p3 = pos + o3;
        if had_diff {
            assert(bb.subrange(pos, pos + o4).subrange(o2, o3) =~= bb.subrange(p2, p3));
            assert(bb.subrange(p2, p3) =~= cw_body);
            lemma_body_pass_cw_decode(bb, p2, cw_body, hdr.body, hdr.axis_len, is_ch);
        }
        let p4 = pos + o4;
        if hdr.has_undiff {
            assert(bb.subrange(pos, pos + o4).subrange(o3, o4) =~= bb.subrange(p3, p4));
            assert(bb.subrange(p3, p4) =~= cw_uc);
            lemma_ar2_coefs_cw_decode(bb, p3, cw_uc, hdr.undiff_coefs.unwrap());
        }
        let res = decode_one_pass_header_spec(bb, pos, eff_shape, p, uv_pre, had_diff);
        assert(res.is_some());
        let (h_dec, sv_dec, pushed_opt, uv_dec, pos_end) = res.unwrap();
        assert(h_dec == hdr);
        assert(sv_dec == sv_slot);
        assert(uv_dec == uv_post);
        assert(pos_end == pos + cw.len() as int);
        match pushed_opt {
            Some(dec_pushed) => {
                assert(dec_pushed.vals =~= emp_post[emp_pre.len() as int].vals);
                assert(emp_post =~= emp_pre.push(dec_pushed));
            }
            None => {
                assert(emp_post == emp_pre);
            }
        }
    };
}

#[verifier::opaque]
pub open spec fn pass_hdrs_prefix_cw_ok(
    cw: Seq<nat>,
    eff_shape: Seq<usize>,
    init_valid: Seq<bool>,
    h_done: Seq<PassHeaderSpec>,
    sv_done: Seq<Option<Seq<bool>>>,
    emp_done: Seq<LayerSpec>,
    cur_uv: Option<Seq<bool>>,
    p_idx: int,
) -> bool {
    forall|bb: Seq<nat>, pos: int|
        #![trigger decode_pass_headers_loop_spec(bb, pos, eff_shape, Some(init_valid), Seq::empty(), Seq::empty(), Seq::empty(), 0)]
        is_bits_opaque(bb) && 0 <= pos && pos + cw.len() <= bb.len()
        && bb.subrange(pos, pos + cw.len() as int) =~= cw
        ==> decode_pass_headers_loop_spec(
            bb, pos, eff_shape, Some(init_valid), Seq::empty(), Seq::empty(), Seq::empty(), 0,
        ) == decode_pass_headers_loop_spec(
            bb, pos + cw.len() as int, eff_shape, cur_uv, h_done, sv_done, emp_done, p_idx,
        )
}

#[verifier::opaque]
pub open spec fn pass_headers_cw_ok(
    cw: Seq<nat>,
    eff_shape: Seq<usize>,
    init_valid: Seq<bool>,
    headers: Seq<PassHeaderSpec>,
    sv: Seq<Option<Seq<bool>>>,
    emp: Seq<LayerSpec>,
    cur_uv: Option<Seq<bool>>,
) -> bool {
    forall|bb: Seq<nat>, pos: int|
        #![trigger decode_pass_headers_loop_spec(bb, pos, eff_shape, Some(init_valid), Seq::empty(), Seq::empty(), Seq::empty(), 0)]
        is_bits(bb) && 0 <= pos && pos + cw.len() <= bb.len()
        && bb.subrange(pos, pos + cw.len() as int) =~= cw
        ==> decode_pass_headers_loop_spec(
            bb, pos, eff_shape, Some(init_valid), Seq::empty(), Seq::empty(), Seq::empty(), 0,
        ) == Some((headers, sv, emp, cur_uv, pos + cw.len() as int))
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_pass_hdrs_prefix_step(
    cw_prev: Seq<nat>,
    cw_step: Seq<nat>,
    cw_new: Seq<nat>,
    eff_shape: Seq<usize>,
    init_valid: Seq<bool>,
    h_pre: Seq<PassHeaderSpec>,
    sv_pre: Seq<Option<Seq<bool>>>,
    emp_pre: Seq<LayerSpec>,
    uv_pre: Option<Seq<bool>>,
    had_diff: bool,
    hdr: PassHeaderSpec,
    sv_slot: Option<Seq<bool>>,
    emp_post: Seq<LayerSpec>,
    uv_post: Option<Seq<bool>>,
    p: usize,
)
    requires
        (p as int) < eff_shape.len(),
        had_diff == (emp_pre.len() > 0),
        cw_new.len() == cw_prev.len() + cw_step.len(),
        cw_new.subrange(0, cw_prev.len() as int) =~= cw_prev,
        cw_new.subrange(cw_prev.len() as int, cw_new.len() as int) =~= cw_step,
        pass_hdrs_prefix_cw_ok(cw_prev, eff_shape, init_valid, h_pre, sv_pre, emp_pre, uv_pre, p as int),
        one_pass_hdr_cw_ok(cw_step, eff_shape, p, uv_pre, emp_pre, had_diff, hdr, sv_slot, emp_post, uv_post),
    ensures
        pass_hdrs_prefix_cw_ok(
            cw_new, eff_shape, init_valid, h_pre.push(hdr), sv_pre.push(sv_slot), emp_post, uv_post, (p + 1) as int,
        ),
{
    reveal(pass_hdrs_prefix_cw_ok);
    reveal(one_pass_hdr_cw_ok);
    assert forall|bb: Seq<nat>, pos: int|
        #![trigger decode_pass_headers_loop_spec(bb, pos, eff_shape, Some(init_valid), Seq::empty(), Seq::empty(), Seq::empty(), 0)]
        is_bits_opaque(bb) && 0 <= pos && pos + cw_new.len() <= bb.len()
        && bb.subrange(pos, pos + cw_new.len() as int) =~= cw_new
    implies decode_pass_headers_loop_spec(
        bb, pos, eff_shape, Some(init_valid), Seq::empty(), Seq::empty(), Seq::empty(), 0,
    ) == decode_pass_headers_loop_spec(
        bb, pos + cw_new.len() as int, eff_shape, uv_post, h_pre.push(hdr), sv_pre.push(sv_slot), emp_post, (p + 1) as int,
    ) by {
        let p_mid = pos + cw_prev.len() as int;
        assert(bb.subrange(pos, pos + cw_new.len() as int).subrange(0, cw_prev.len() as int) =~= bb.subrange(pos, p_mid));
        assert(bb.subrange(pos, p_mid) =~= cw_prev);
        assert(bb.subrange(pos, pos + cw_new.len() as int).subrange(cw_prev.len() as int, cw_new.len() as int)
            =~= bb.subrange(p_mid, pos + cw_new.len() as int));
        assert(bb.subrange(p_mid, pos + cw_new.len() as int) =~= cw_step);
        assert(decode_pass_headers_loop_spec(
            bb, pos, eff_shape, Some(init_valid), Seq::empty(), Seq::empty(), Seq::empty(), 0,
        ) == decode_pass_headers_loop_spec(
            bb, p_mid, eff_shape, uv_pre, h_pre, sv_pre, emp_pre, p as int,
        ));
        let dec1 = decode_one_pass_header_spec(bb, p_mid, eff_shape, p, uv_pre, had_diff);
        assert(dec1.is_some());
        reveal(decode_pass_headers_loop_spec);
    };
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_lp_pass_headers_verified(
    writer: &mut BitWriter,
    headers: &[PassHeader],
    eff_shape: &[usize],
    init_valid: Ghost<Seq<bool>>,
    sv: Ghost<Seq<Option<Seq<bool>>>>,
    uvs: Ghost<Seq<Option<Seq<bool>>>>,
    emps: Ghost<Seq<Seq<LayerSpec>>>,
    cur_uv: Ghost<Option<Seq<bool>>>,
)
    requires
        old(writer).wf(),
        headers@.len() == eff_shape@.len(),
        forall|d: int| 0 <= d < eff_shape@.len() ==> #[trigger] eff_shape@[d] >= 1,
        shape_suffix_prod(eff_shape@, 0) <= usize::MAX as nat,
        headers_trace_seq_ok(
            headers_to_spec(headers@), eff_shape@, init_valid@, sv@, uvs@, emps@, cur_uv@, eff_shape@.len() as int,
        ),
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        pass_headers_cw_ok(
            final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int),
            eff_shape@,
            init_valid@,
            headers_to_spec(headers@),
            sv@,
            emps@[eff_shape@.len() as int],
            cur_uv@,
        ),
{
    let m = headers.len();
    let ghost w0 = writer.bits();
    let ghost q0 = w0.len() as int;
    let ghost h_all = headers_to_spec(headers@);
    let ghost uvs_seq = uvs@;
    let ghost emps_seq = emps@;
    proof {
        reveal(headers_trace_seq_ok);
        reveal(pass_hdrs_prefix_cw_ok);
        assert(h_all.subrange(0, 0) =~= Seq::empty());
        assert(sv@.subrange(0, 0) =~= Seq::empty());
    }

    let mut had_diff_before = false;
    let mut p: usize = 0;
    while p < m
        invariant
            0 <= p <= m,
            m == headers@.len(),
            eff_shape@.len() == m,
            forall|d: int| 0 <= d < m ==> #[trigger] eff_shape@[d] >= 1,
            shape_suffix_prod(eff_shape@, 0) <= usize::MAX as nat,
            h_all == headers_to_spec(headers@),
            sv@.len() == m,
            uvs_seq.len() == m + 1,
            emps_seq.len() == m + 1,
            uvs_seq[m as int] == cur_uv@,
            forall|k: int| #![trigger h_all[k]] 0 <= k < m ==>
                one_pass_trace_step_spec(
                    h_all[k], eff_shape@, k as usize, uvs_seq[k], emps_seq[k], sv@[k], emps_seq[k + 1], uvs_seq[k + 1],
                ),
            had_diff_before == (emps_seq[p as int].len() > 0),
            writer.wf(),
            0 <= q0 <= writer.bits().len(),
            writer.bits().subrange(0, q0) =~= w0,
            pass_hdrs_prefix_cw_ok(
                writer.bits().subrange(q0, writer.bits().len() as int),
                eff_shape@,
                init_valid@,
                h_all.subrange(0, p as int),
                sv@.subrange(0, p as int),
                emps_seq[p as int],
                uvs_seq[p as int],
                p as int,
            ),
        decreases m - p,
    {
        let hdr = &headers[p];
        let ghost w_pre = writer.bits();
        let ghost q_pre = w_pre.len() as int;
        let ghost cw_prev = w_pre.subrange(q0, q_pre);
        proof {
            assert(hdr.spec_view() == h_all[p as int]);
            assert(one_pass_trace_step_spec(
                h_all[p as int], eff_shape@, p, uvs_seq[p as int], emps_seq[p as int], sv@[p as int], emps_seq[(p + 1) as int], uvs_seq[(p + 1) as int],
            ));
        }
        let pre_hd = had_diff_before;
        write_one_pass_header_exec(
            writer,
            hdr,
            eff_shape,
            p,
            pre_hd,
            Ghost(uvs_seq[p as int]),
            Ghost(emps_seq[p as int]),
            Ghost(sv@[p as int]),
            Ghost(emps_seq[(p + 1) as int]),
            Ghost(uvs_seq[(p + 1) as int]),
        );
        if hdr.axis_len > 1 && hdr.has_undiff {
            had_diff_before = true;
        }
        let ghost w_post = writer.bits();
        let ghost q_post = w_post.len() as int;
        let ghost cw_step = w_post.subrange(q_pre, q_post);
        let ghost cw_new = w_post.subrange(q0, q_post);
        proof {
            assert(0 <= q0 <= q_pre <= q_post);
            assert(w_post.subrange(0, q0) =~= w0) by {
                assert(w_post.subrange(0, q_pre).subrange(0, q0) =~= w_post.subrange(0, q0));
            };
            assert(cw_new.subrange(0, q_pre - q0) =~= cw_prev) by {
                assert(w_post.subrange(q0, q_pre) =~= w_pre.subrange(q0, q_pre)) by {
                    assert(w_post.subrange(0, q_pre).subrange(q0, q_pre) =~= w_post.subrange(q0, q_pre));
                };
                assert(w_post.subrange(q0, q_post).subrange(0, q_pre - q0) =~= w_post.subrange(q0, q_pre));
            };
            assert(cw_new.subrange(q_pre - q0, q_post - q0) =~= cw_step) by {
                assert(w_post.subrange(q0, q_post).subrange(q_pre - q0, q_post - q0) =~= w_post.subrange(q_pre, q_post));
            };
        lemma_pass_hdrs_prefix_step(
            cw_prev, cw_step, cw_new, eff_shape@, init_valid@,
            h_all.subrange(0, p as int), sv@.subrange(0, p as int),
            emps_seq[p as int], uvs_seq[p as int], pre_hd,
            h_all[p as int], sv@[p as int],
            emps_seq[(p + 1) as int], uvs_seq[(p + 1) as int], p,
        );
            assert(h_all.subrange(0, p as int).push(h_all[p as int]) =~= h_all.subrange(0, (p + 1) as int));
            assert(sv@.subrange(0, p as int).push(sv@[p as int]) =~= sv@.subrange(0, (p + 1) as int));
        }
        p += 1;
    }

    let ghost cw_final = writer.bits().subrange(q0, writer.bits().len() as int);
    proof {
        assert(h_all.subrange(0, m as int) =~= h_all);
        assert(sv@.subrange(0, m as int) =~= sv@);
        let emp_m = emps_seq[m as int];
        reveal(pass_headers_cw_ok);
        assert forall|bb: Seq<nat>, pos: int|
            #![trigger decode_pass_headers_loop_spec(bb, pos, eff_shape@, Some(init_valid@), Seq::empty(), Seq::empty(), Seq::empty(), 0)]
            is_bits(bb) && 0 <= pos && pos + cw_final.len() <= bb.len()
            && bb.subrange(pos, pos + cw_final.len() as int) =~= cw_final
        implies decode_pass_headers_loop_spec(
            bb, pos, eff_shape@, Some(init_valid@), Seq::empty(), Seq::empty(), Seq::empty(), 0,
        ) == Some((h_all, sv@, emp_m, cur_uv@, pos + cw_final.len() as int))
        by {
            assert(is_bits_opaque(bb)) by { reveal(is_bits_opaque); };
            reveal(pass_hdrs_prefix_cw_ok);
            assert(decode_pass_headers_loop_spec(
                bb, pos, eff_shape@, Some(init_valid@), Seq::empty(), Seq::empty(), Seq::empty(), 0,
            ) == decode_pass_headers_loop_spec(
                bb, pos + cw_final.len() as int, eff_shape@, cur_uv@, h_all, sv@, emp_m, m as int,
            ));
            reveal(decode_pass_headers_loop_spec);
        };
    }
}

// =========================================================================
// 7. Stage C⁻¹: `write_lp_corner_and_residuals_verified`
// =========================================================================

proof fn lemma_corner_word_roundtrip(v0: i64, raw_masked: u64, eff_width: u32)
    requires
        1 <= eff_width <= 64,
        in_signed_width(v0, eff_width),
        raw_masked == (if eff_width == 64 {
            v0 as u64
        } else {
            (v0 as u64) & sub(1u64 << eff_width, 1u64)
        }),
    ensures
        (raw_masked as nat) < vstd::arithmetic::power2::pow2(eff_width as nat),
        sign_extend_spec(raw_masked, eff_width) == v0,
{
    if eff_width == 64 {
        vstd::arithmetic::power2::lemma2_to64();
        vstd::arithmetic::power2::lemma_pow2_unfold(64);
        assert((raw_masked as nat) < 0x1_0000_0000_0000_0000nat);
        assert(((v0 as u64) as i64) == v0) by (bit_vector);
    } else {
        lemma_pow2_eq_u64_shift(eff_width);
        let mask: u64 = sub(1u64 << eff_width, 1u64);
        let sh: u32 = (64 - eff_width) as u32;
        assert(
            ((v0 as u64) & mask) < (1u64 << eff_width)
            && (((((v0 as u64) & mask) << sh) as i64) >> sh) == v0
        ) by (bit_vector)
            requires
                1u32 <= eff_width && eff_width < 64u32,
                sh == sub(64u32, eff_width),
                mask == sub(1u64 << eff_width, 1u64),
                (((v0 as u64) << sh) as i64) >> sh == v0;
    }
}

#[verifier::opaque]
pub open spec fn layers_prefix_cw_ok(
    cw: Seq<nat>,
    emp_done: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    eff_width: u32,
    k_hdr_bits: u32,
    dec_done: Seq<LayerSpec>,
) -> bool {
    forall|bb: Seq<nat>, p: int, emp_after: Seq<LayerSpec>|
        #![trigger decode_layers_loop_spec(bb, p, reverse_layer_specs(emp_done + emp_after), Seq::empty(), eff_shape, eff_width, k_hdr_bits)]
        is_bits_opaque(bb) && 0 <= p && p + cw.len() <= bb.len()
        && bb.subrange(p, p + cw.len() as int) =~= cw
        ==> decode_layers_loop_spec(
            bb, p, reverse_layer_specs(emp_done + emp_after), Seq::empty(), eff_shape, eff_width, k_hdr_bits,
        ) == decode_layers_loop_spec(
            bb, p + cw.len() as int, reverse_layer_specs(emp_after), dec_done, eff_shape, eff_width, k_hdr_bits,
        )
}

#[verifier::opaque]
pub open spec fn corner_layers_cw_ok(
    cw: Seq<nat>,
    cur_uv: Option<Seq<bool>>,
    empty_layers: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    eff_width: u32,
    k_hdr_bits: u32,
    u_dec: Option<LayerSpec>,
    d_dec: Seq<LayerSpec>,
) -> bool {
    forall|bb: Seq<nat>, pos: int|
        #![trigger decode_lp_corner_and_layers_spec(bb, pos, cur_uv, empty_layers, eff_shape, eff_width, k_hdr_bits)]
        is_bits(bb) && 0 <= pos && pos + cw.len() <= bb.len()
        && bb.subrange(pos, pos + cw.len() as int) =~= cw
        ==> decode_lp_corner_and_layers_spec(
            bb, pos, cur_uv, empty_layers, eff_shape, eff_width, k_hdr_bits,
        ) == Some((u_dec, d_dec, pos + cw.len() as int))
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_layers_prefix_step(
    cw_prev: Seq<nat>,
    cw_step: Seq<nat>,
    cw_new: Seq<nat>,
    emp_done: Seq<LayerSpec>,
    e_li: LayerSpec,
    vals_li: Seq<i64>,
    eff_shape: Seq<usize>,
    eff_width: u32,
    k_hdr_bits: u32,
    dec_done: Seq<LayerSpec>,
)
    requires
        e_li.start_axis <= eff_shape.len(),
        cw_new.len() == cw_prev.len() + cw_step.len(),
        cw_new.subrange(0, cw_prev.len() as int) =~= cw_prev,
        cw_new.subrange(cw_prev.len() as int, cw_new.len() as int) =~= cw_step,
        layers_prefix_cw_ok(cw_prev, emp_done, eff_shape, eff_width, k_hdr_bits, dec_done),
        layer_cw_ok(
            cw_step,
            vals_li,
            e_li.valid,
            eff_shape.subrange(e_li.start_axis as int, eff_shape.len() as int),
            eff_width,
            k_hdr_bits,
        ),
    ensures
        layers_prefix_cw_ok(
            cw_new,
            emp_done.push(e_li),
            eff_shape,
            eff_width,
            k_hdr_bits,
            dec_done.push(LayerSpec {
                start_axis: e_li.start_axis,
                vals: masked_layer_vals_spec(vals_li, e_li.valid),
                valid: e_li.valid,
            }),
        ),
{
    let emp_new = emp_done.push(e_li);
    let dec_li = LayerSpec {
        start_axis: e_li.start_axis,
        vals: masked_layer_vals_spec(vals_li, e_li.valid),
        valid: e_li.valid,
    };
    reveal(layers_prefix_cw_ok);
    assert forall|bb: Seq<nat>, p: int, emp_after: Seq<LayerSpec>|
        #![trigger decode_layers_loop_spec(bb, p, reverse_layer_specs(emp_new + emp_after), Seq::empty(), eff_shape, eff_width, k_hdr_bits)]
        is_bits_opaque(bb) && 0 <= p && p + cw_new.len() <= bb.len()
        && bb.subrange(p, p + cw_new.len() as int) =~= cw_new
    implies decode_layers_loop_spec(
        bb, p, reverse_layer_specs(emp_new + emp_after), Seq::empty(), eff_shape, eff_width, k_hdr_bits,
    ) == decode_layers_loop_spec(
        bb, p + cw_new.len() as int, reverse_layer_specs(emp_after), dec_done.push(dec_li), eff_shape, eff_width, k_hdr_bits,
    ) by {
        let mid_after = seq![e_li] + emp_after;
        assert(emp_new + emp_after =~= emp_done + mid_after);
        let p_mid = p + cw_prev.len() as int;
        assert(bb.subrange(p, p + cw_new.len() as int).subrange(0, cw_prev.len() as int) =~= bb.subrange(p, p_mid));
        assert(bb.subrange(p, p_mid) =~= cw_prev);
        assert(decode_layers_loop_spec(
            bb, p, reverse_layer_specs(emp_done + mid_after), Seq::empty(), eff_shape, eff_width, k_hdr_bits,
        ) == decode_layers_loop_spec(
            bb, p_mid, reverse_layer_specs(mid_after), dec_done, eff_shape, eff_width, k_hdr_bits,
        ));
        let rev_mid = reverse_layer_specs(mid_after);
        assert(rev_mid.len() == 1 + emp_after.len());
        assert(rev_mid[rev_mid.len() - 1] == e_li);
        assert(rev_mid.subrange(0, (rev_mid.len() - 1) as int) =~= reverse_layer_specs(emp_after));
        assert(bb.subrange(p, p + cw_new.len() as int).subrange(cw_prev.len() as int, cw_new.len() as int)
            =~= bb.subrange(p_mid, p + cw_new.len() as int));
        assert(bb.subrange(p_mid, p + cw_new.len() as int) =~= cw_step);
        reveal(is_bits_opaque);
        lemma_layer_cw_decode(
            bb,
            p_mid,
            cw_step,
            vals_li,
            e_li.valid,
            eff_shape.subrange(e_li.start_axis as int, eff_shape.len() as int),
            eff_width,
            k_hdr_bits,
        );
        reveal(decode_layers_loop_spec);
    };
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_lp_corner_and_residuals_verified(
    writer: &mut BitWriter,
    undiff: &Option<Layer>,
    diff_layers: &[Layer],
    emp: Ghost<Seq<LayerSpec>>,
    eff_shape: &[usize],
    eff_width: u32,
    k_hdr_bits: u32,
    enable_rice: bool,
    enable_slice_k: bool,
    enable_sparse_bg: bool,
) -> (dec_pair: Ghost<(Option<LayerSpec>, Seq<LayerSpec>)>)
    requires
        old(writer).wf(),
        1 <= eff_width <= 64,
        k_hdr_bits <= 6,
        (eff_width as nat) <= vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
        match undiff {
            Some(u) => (
                u.start_axis == eff_shape@.len()
                && u.vals@.len() == 1
                && u.valid@.len() == 1
                && layer_vals_in_width(u.spec_view(), eff_width)
            ),
            None => true,
        },
        forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==> (
            layer_vals_in_width(diff_layers@[k].spec_view(), eff_width)
            && diff_layers@[k].start_axis <= eff_shape@.len()
        ),
        empty_layers_match_spec(emp@, layers_to_spec(diff_layers@)),
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        opt_layer_eq_on_valid(dec_pair@.0, opt_layer_to_spec(*undiff)),
        layers_eq_on_valid(dec_pair@.1, layers_to_spec(diff_layers@)),
        corner_layers_cw_ok(
            final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int),
            match undiff {
                Some(u) => Some(u.valid@),
                None => None,
            },
            emp@,
            eff_shape@,
            eff_width,
            k_hdr_bits,
            dec_pair@.0,
            dec_pair@.1,
        ),
{
    let m = eff_shape.len();
    let ghost w0 = writer.bits();
    let ghost q0 = w0.len() as int;
    let mut wrote_corner = false;
    let mut corner_raw: u64 = 0;
    if let Some(u) = undiff {
        if u.valid[0] {
            wrote_corner = true;
            let v0 = u.vals[0];
            corner_raw = if eff_width == 64 {
                v0 as u64
            } else {
                proof {
                    assert((1u64 << eff_width) >= 2u64) by (bit_vector)
                        requires 1u32 <= eff_width && eff_width < 64u32;
                }
                (v0 as u64) & ((1u64 << eff_width) - 1)
            };
            proof {
                reveal(layer_vals_in_width);
                assert(in_signed_width(v0, eff_width));
                lemma_corner_word_roundtrip(v0, corner_raw, eff_width);
            }
            writer.write_bits(corner_raw, eff_width);
        }
    }
    let ghost w_c = writer.bits();
    let ghost qc = w_c.len() as int;
    let ghost u_dec_spec: Option<LayerSpec> = match undiff {
        None => None,
        Some(u) => {
            let zeros = Seq::new(u.valid@.len(), |_i: int| 0i64);
            if u.valid@[0] {
                Some(LayerSpec {
                    start_axis: m,
                    vals: zeros.update(0, u.vals@[0]),
                    valid: u.valid@,
                })
            } else {
                Some(LayerSpec {
                    start_axis: m,
                    vals: zeros,
                    valid: u.valid@,
                })
            }
        }
    };
    proof {
        assert(q0 <= qc && w_c.subrange(0, q0) =~= w0);
        if let Some(u) = undiff {
            reveal(eq_on_valid);
            assert(opt_layer_eq_on_valid(u_dec_spec, opt_layer_to_spec(*undiff)));
        }
        reveal(layers_prefix_cw_ok);
        assert forall|bb: Seq<nat>, p: int, emp_after: Seq<LayerSpec>|
            #![trigger decode_layers_loop_spec(bb, p, reverse_layer_specs(Seq::<LayerSpec>::empty() + emp_after), Seq::empty(), eff_shape@, eff_width, k_hdr_bits)]
            is_bits_opaque(bb) && 0 <= p && p + 0 <= bb.len()
        implies decode_layers_loop_spec(
            bb, p, reverse_layer_specs(Seq::<LayerSpec>::empty() + emp_after), Seq::empty(), eff_shape@, eff_width, k_hdr_bits,
        ) == decode_layers_loop_spec(
            bb, p, reverse_layer_specs(emp_after), Seq::empty(), eff_shape@, eff_width, k_hdr_bits,
        ) by {
            assert(Seq::<LayerSpec>::empty() + emp_after =~= emp_after);
        };
        assert(emp@.subrange(0, 0) =~= Seq::empty());
        reveal(empty_layers_match_spec);
        reveal(layers_eq_on_valid);
        assert(layers_to_spec(diff_layers@).subrange(0, 0) =~= Seq::empty());
    }

    let n_l = diff_layers.len();
    let ghost d_specs = layers_to_spec(diff_layers@);
    let ghost mut dec_acc: Seq<LayerSpec> = Seq::empty();
    let mut li: usize = 0;
    while li < n_l
        invariant
            0 <= li <= n_l,
            n_l == diff_layers@.len(),
            d_specs == layers_to_spec(diff_layers@),
            1 <= eff_width <= 64,
            k_hdr_bits <= 6,
            (eff_width as nat) <= vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
            empty_layers_match_spec(emp@, d_specs),
            emp@.len() == n_l,
            forall|k: int| #![trigger diff_layers@[k]] 0 <= k < n_l ==> (
                layer_vals_in_width(diff_layers@[k].spec_view(), eff_width)
                && diff_layers@[k].start_axis <= eff_shape@.len()
            ),
            writer.wf(),
            0 <= qc <= writer.bits().len(),
            writer.bits().subrange(0, qc) =~= w_c,
            layers_eq_on_valid(dec_acc, d_specs.subrange(0, li as int)),
            layers_prefix_cw_ok(
                writer.bits().subrange(qc, writer.bits().len() as int),
                emp@.subrange(0, li as int),
                eff_shape@,
                eff_width,
                k_hdr_bits,
                dec_acc,
            ),
        decreases n_l - li,
    {
        let layer = &diff_layers[li];
        let choice = choose_layer_entropy_hint(
            layer,
            eff_shape,
            eff_width,
            k_hdr_bits,
            enable_rice,
            enable_slice_k,
            enable_sparse_bg,
        );
        let ghost w_pre = writer.bits();
        let ghost q_pre = w_pre.len() as int;
        let ghost cw_prev = w_pre.subrange(qc, q_pre);
        proof {
            assert(layer_vals_in_width(layer.spec_view(), eff_width));
            reveal(layer_vals_in_width);
        }
        write_layer_residuals(writer, layer, eff_shape, eff_width, k_hdr_bits, choice);
        let ghost w_post = writer.bits();
        let ghost q_post = w_post.len() as int;
        let ghost cw_step = w_post.subrange(q_pre, q_post);
        let ghost cw_new = w_post.subrange(qc, q_post);
        let ghost e_li = emp@[li as int];
        let ghost dec_li = LayerSpec {
            start_axis: e_li.start_axis,
            vals: masked_layer_vals_spec(layer.vals@, e_li.valid),
            valid: e_li.valid,
        };
        proof {
            assert(0 <= qc <= q_pre <= q_post);
            reveal(empty_layers_match_spec);
            assert(e_li.start_axis == layer.start_axis && e_li.valid == layer.valid@);
            assert(w_post.subrange(0, qc) =~= w_c) by {
                assert(w_post.subrange(0, q_pre).subrange(0, qc) =~= w_post.subrange(0, qc));
            };
            assert(cw_new.subrange(0, q_pre - qc) =~= cw_prev) by {
                assert(w_post.subrange(qc, q_pre) =~= w_pre.subrange(qc, q_pre)) by {
                    assert(w_post.subrange(0, q_pre).subrange(qc, q_pre) =~= w_post.subrange(qc, q_pre));
                };
                assert(w_post.subrange(qc, q_post).subrange(0, q_pre - qc) =~= w_post.subrange(qc, q_pre));
            };
            assert(cw_new.subrange(q_pre - qc, q_post - qc) =~= cw_step) by {
                assert(w_post.subrange(qc, q_post).subrange(q_pre - qc, q_post - qc) =~= w_post.subrange(q_pre, q_post));
            };
            lemma_layers_prefix_step(
                cw_prev, cw_step, cw_new, emp@.subrange(0, li as int),
                e_li, layer.vals@, eff_shape@, eff_width, k_hdr_bits, dec_acc,
            );
            assert(emp@.subrange(0, li as int).push(e_li) =~= emp@.subrange(0, (li + 1) as int));
            reveal(eq_on_valid);
            assert(layer_eq_on_valid(dec_li, d_specs[li as int]));
            let prev_dec = dec_acc;
            let next_dec = prev_dec.push(dec_li);
            assert(layers_eq_on_valid(next_dec, d_specs.subrange(0, (li + 1) as int))) by {
                reveal(layers_eq_on_valid);
                assert forall|k: int| #![trigger next_dec[k]] #![trigger d_specs.subrange(0, (li + 1) as int)[k]]
                    0 <= k < li + 1 implies layer_eq_on_valid(next_dec[k], d_specs.subrange(0, (li + 1) as int)[k])
                by {
                    if k < li {
                        assert(next_dec[k] == prev_dec[k]);
                        assert(d_specs.subrange(0, (li + 1) as int)[k] == d_specs.subrange(0, li as int)[k]);
                        assert(layer_eq_on_valid(prev_dec[k], d_specs.subrange(0, li as int)[k]));
                    }
                };
            };
            dec_acc = next_dec;
        }
        li += 1;
    }

    let ghost w_end = writer.bits();
    let ghost qe = w_end.len() as int;
    let ghost cw_all = w_end.subrange(q0, qe);
    let ghost cw_layers = w_end.subrange(qc, qe);
    let ghost cur_uv_spec: Option<Seq<bool>> = match undiff {
        Some(u) => Some(u.valid@),
        None => None,
    };
    proof {
        assert(emp@.subrange(0, n_l as int) =~= emp@);
        assert(d_specs.subrange(0, n_l as int) =~= d_specs);
        assert(w_end.subrange(0, q0) =~= w0) by {
            assert(w_end.subrange(0, qc).subrange(0, q0) =~= w_end.subrange(0, q0));
        };
        assert(cw_all.subrange(qc - q0, qe - q0) =~= cw_layers) by {
            assert(w_end.subrange(q0, qe).subrange(qc - q0, qe - q0) =~= w_end.subrange(qc, qe));
        };
        if wrote_corner {
            lemma_bits_of(corner_raw as nat, eff_width as nat);
            assert(qc == q0 + (eff_width as int));
            assert(w_c.subrange(q0, qc) =~= bits_of(corner_raw as nat, eff_width as nat));
            assert(cw_all.subrange(0, qc - q0) =~= bits_of(corner_raw as nat, eff_width as nat)) by {
                assert(w_end.subrange(q0, qc) =~= w_c.subrange(q0, qc)) by {
                    assert(w_end.subrange(0, qc).subrange(q0, qc) =~= w_end.subrange(q0, qc));
                };
                assert(w_end.subrange(q0, qe).subrange(0, qc - q0) =~= w_end.subrange(q0, qc));
            };
        } else {
            assert(qc == q0);
        }
        lemma_corner_layers_combine(
            cw_all, cw_layers, cur_uv_spec, emp@, eff_shape@, eff_width, k_hdr_bits,
            u_dec_spec, dec_acc, wrote_corner, corner_raw, qc - q0, qe - q0,
        );
    }
    Ghost((u_dec_spec, dec_acc))
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_corner_layers_combine(
    cw_all: Seq<nat>,
    cw_layers: Seq<nat>,
    cur_uv: Option<Seq<bool>>,
    emp: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    eff_width: u32,
    k_hdr_bits: u32,
    u_dec: Option<LayerSpec>,
    d_dec: Seq<LayerSpec>,
    wrote_corner: bool,
    corner_raw: u64,
    oc: int,
    oe: int,
)
    requires
        1 <= eff_width <= 64,
        0 <= oc <= oe,
        cw_all.len() == oe,
        cw_layers.len() == oe - oc,
        cw_all.subrange(oc, oe) =~= cw_layers,
        match cur_uv {
            None => (!wrote_corner && oc == 0 && u_dec.is_none()),
            Some(uv) => {
                uv.len() == 1
                && (uv[0] ==> (
                    wrote_corner
                    && oc == eff_width as int
                    && cw_all.subrange(0, oc) =~= bits_of(corner_raw as nat, eff_width as nat)
                    && (corner_raw as nat) < vstd::arithmetic::power2::pow2(eff_width as nat)
                    && u_dec == Some(LayerSpec {
                        start_axis: eff_shape.len() as usize,
                        vals: Seq::new(1nat, |_i: int| 0i64).update(0, sign_extend_spec(corner_raw, eff_width)),
                        valid: uv,
                    })
                ))
                && (!uv[0] ==> (
                    !wrote_corner
                    && oc == 0
                    && u_dec == Some(LayerSpec {
                        start_axis: eff_shape.len() as usize,
                        vals: Seq::new(1nat, |_i: int| 0i64),
                        valid: uv,
                    })
                ))
            }
        },
        layers_prefix_cw_ok(cw_layers, emp, eff_shape, eff_width, k_hdr_bits, d_dec),
    ensures
        corner_layers_cw_ok(cw_all, cur_uv, emp, eff_shape, eff_width, k_hdr_bits, u_dec, d_dec),
{
    reveal(corner_layers_cw_ok);
    assert forall|bb: Seq<nat>, pos: int|
        #![trigger decode_lp_corner_and_layers_spec(bb, pos, cur_uv, emp, eff_shape, eff_width, k_hdr_bits)]
        is_bits(bb) && 0 <= pos && pos + cw_all.len() <= bb.len()
        && bb.subrange(pos, pos + cw_all.len() as int) =~= cw_all
    implies decode_lp_corner_and_layers_spec(
        bb, pos, cur_uv, emp, eff_shape, eff_width, k_hdr_bits,
    ) == Some((u_dec, d_dec, pos + cw_all.len() as int))
    by {
        reveal(decode_lp_corner_and_layers_spec);
        let p1 = pos + oc;
        if wrote_corner {
            assert(bb.subrange(pos, pos + oe).subrange(0, oc) =~= bb.subrange(pos, p1));
            assert(bb.subrange(pos, p1) =~= bits_of(corner_raw as nat, eff_width as nat));
            lemma_wbits_bits_of(bb, pos, corner_raw, eff_width as nat);
            vstd::arithmetic::div_mod::lemma_small_mod(
                corner_raw as nat,
                vstd::arithmetic::power2::pow2(eff_width as nat),
            );
            assert(wbits(bb, pos, eff_width as nat) as u64 == corner_raw);
        }
        assert(decode_corner_spec(bb, pos, cur_uv, eff_shape.len() as usize, eff_width) == Some((u_dec, p1)));
        assert(bb.subrange(pos, pos + oe).subrange(oc, oe) =~= bb.subrange(p1, pos + oe));
        assert(bb.subrange(p1, pos + oe) =~= cw_layers);
        assert(is_bits_opaque(bb)) by { reveal(is_bits_opaque); };
        reveal(layers_prefix_cw_ok);
        assert(emp + Seq::<LayerSpec>::empty() =~= emp);
        assert(decode_layers_loop_spec(
            bb, p1, reverse_layer_specs(emp + Seq::<LayerSpec>::empty()), Seq::empty(), eff_shape, eff_width, k_hdr_bits,
        ) == decode_layers_loop_spec(
            bb, pos + oe, reverse_layer_specs(Seq::<LayerSpec>::empty()), d_dec, eff_shape, eff_width, k_hdr_bits,
        ));
        assert(reverse_layer_specs(Seq::<LayerSpec>::empty()).len() == 0);
        reveal(decode_layers_loop_spec);
    };
}

// =========================================================================
// 8. Complete Sub-Chunk Round-Trip (`SC_MODE_LP` + All-4-Mode Selector)
// =========================================================================

#[cfg_attr(verus_only, verifier::external_body)]
fn find_dominant_bg_hint(raw_perm: &[u64], valid: &[bool]) -> Option<u64> {
    match crate::nd::find_dominant_background(raw_perm, valid) {
        Some((bg, _)) => Some(bg),
        None => None,
    }
}

proof fn lemma_pass_headers_cw_decode(
    bb: Seq<nat>,
    pos: int,
    cw: Seq<nat>,
    eff_shape: Seq<usize>,
    init_valid: Seq<bool>,
    headers: Seq<PassHeaderSpec>,
    sv: Seq<Option<Seq<bool>>>,
    emp: Seq<LayerSpec>,
    cur_uv: Option<Seq<bool>>,
)
    requires
        pass_headers_cw_ok(cw, eff_shape, init_valid, headers, sv, emp, cur_uv),
        is_bits(bb),
        0 <= pos,
        pos + cw.len() <= bb.len(),
        bb.subrange(pos, pos + cw.len() as int) =~= cw,
    ensures
        decode_pass_headers_loop_spec(
            bb, pos, eff_shape, Some(init_valid), Seq::empty(), Seq::empty(), Seq::empty(), 0,
        ) == Some((headers, sv, emp, cur_uv, pos + cw.len() as int)),
{
    reveal(pass_headers_cw_ok);
}

proof fn lemma_corner_layers_cw_decode(
    bb: Seq<nat>,
    pos: int,
    cw: Seq<nat>,
    cur_uv: Option<Seq<bool>>,
    emp: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    eff_width: u32,
    k_hdr_bits: u32,
    u_dec: Option<LayerSpec>,
    d_dec: Seq<LayerSpec>,
)
    requires
        corner_layers_cw_ok(cw, cur_uv, emp, eff_shape, eff_width, k_hdr_bits, u_dec, d_dec),
        is_bits(bb),
        0 <= pos,
        pos + cw.len() <= bb.len(),
        bb.subrange(pos, pos + cw.len() as int) =~= cw,
    ensures
        decode_lp_corner_and_layers_spec(
            bb, pos, cur_uv, emp, eff_shape, eff_width, k_hdr_bits,
        ) == Some((u_dec, d_dec, pos + cw.len() as int)),
{
    reveal(corner_layers_cw_ok);
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_lp_subchunk_decode_ok(
    lp_bytes: Seq<u8>,
    w_end: Seq<nat>,
    cw_pre: Seq<nat>,
    cw_hdrs: Seq<nat>,
    cw_cl: Seq<nat>,
    pre: LpPreambleSpec,
    vals: Seq<i64>,
    raw_orig: Seq<u64>,
    raw_perm: Seq<u64>,
    nodata_valid: Seq<bool>,
    has_nodata: bool,
    bg_opt: Option<u64>,
    eff_shape: Seq<usize>,
    sc_shape: Seq<usize>,
    plan: DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    headers: Seq<PassHeaderSpec>,
    sv: Seq<Option<Seq<bool>>>,
    emp: Seq<LayerSpec>,
    cur_uv: Option<Seq<bool>>,
    u_enc: Option<LayerSpec>,
    d_enc: Seq<LayerSpec>,
    u_dec: Option<LayerSpec>,
    d_dec: Seq<LayerSpec>,
    k_hdr_bits: u32,
    q1: int,
    q2: int,
    q3: int,
)
    requires
        raw_orig.len() >= 1,
        raw_perm.len() == raw_orig.len(),
        raw_orig.len() <= ((isize::MAX as usize) / 8) as nat,
        lp_bytes.len() <= (usize::MAX / 8) as nat,
        plan.wf(sc_shape.len()),
        forall|d: int| 0 <= d < sc_shape.len() ==> #[trigger] sc_shape[d] >= 1,
        effective_shape_checked_spec(plan, sc_shape) == Some(eff_shape),
        raw_orig.len() == shape_prod_spec(sc_shape, sc_shape.len() as int),
        raw_perm =~= permute_u64_spec(raw_orig, sc_shape, plan.perm@),
        2 <= q1 <= q2 <= q3,
        w_end.len() == q3,
        w_end.len() <= bytes_bits(lp_bytes).len(),
        bytes_bits(lp_bytes).subrange(0, q3) =~= w_end,
        finish_exact_spec(bytes_bits(lp_bytes), q3),
        w_end.subrange(0, 2) =~= bits_of(SC_MODE_LP as nat, 2),
        cw_pre.len() == q1 - 2,
        w_end.subrange(2, q1) =~= cw_pre,
        cw_hdrs.len() == q2 - q1,
        w_end.subrange(q1, q2) =~= cw_hdrs,
        cw_cl.len() == q3 - q2,
        w_end.subrange(q2, q3) =~= cw_cl,
        k_hdr_bits == k_header_bits_spec(pre.eff_width, 0),
        preamble_cw_ok(cw_pre, pre, eff_shape, raw_orig.len() as usize, dtype, nodata),
        pass_headers_cw_ok(cw_hdrs, eff_shape, pre.valid, headers, sv, emp, cur_uv),
        corner_layers_cw_ok(cw_cl, cur_uv, emp, eff_shape, pre.eff_width, k_hdr_bits, u_dec, d_dec),
        opt_layer_eq_on_valid(u_dec, u_enc),
        layers_eq_on_valid(d_dec, d_enc),
        cascade_inv_ok(headers, sv, u_enc, d_enc, eff_shape, pre.eff_width, eff_shape.len() as int, vals, pre.valid),
        mapped_subchunk_ok(pre, vals, raw_perm, nodata_valid, has_nodata, bg_opt, dtype, nodata),
    ensures
        spec_decode_one_subchunk(
            lp_bytes,
            sc_shape,
            plan,
            dtype,
            nodata,
            default_nodata_bits_spec(dtype, nodata),
        ) == Some(raw_orig),
{
    reveal(spec_decode_one_subchunk_seq);
    reveal(spec_decode_subchunk_lp_body);
    let n: usize = raw_orig.len() as usize;
    let bb = bytes_bits(lp_bytes);
    lemma_bytes_bits(lp_bytes);
    vstd::arithmetic::power2::lemma2_to64();
    lemma_bits_of(SC_MODE_LP as nat, 2);
    assert(bb.subrange(0, q3).subrange(0, 2) =~= bb.subrange(0, 2));
    assert(bb.subrange(0, 2) =~= bits_of(SC_MODE_LP as nat, 2));
    lemma_wbits_bits_of(bb, 0, SC_MODE_LP, 2nat);
    assert(wbits(bb, 0, 2) == SC_MODE_LP as nat);

    assert(bb.subrange(0, q3).subrange(2, q1) =~= bb.subrange(2, q1));
    assert(bb.subrange(2, q1) =~= cw_pre);
    lemma_preamble_cw_decode(bb, 2, cw_pre, pre, eff_shape, n, dtype, nodata);

    assert(bb.subrange(0, q3).subrange(q1, q2) =~= bb.subrange(q1, q2));
    assert(bb.subrange(q1, q2) =~= cw_hdrs);
    lemma_pass_headers_cw_decode(bb, q1, cw_hdrs, eff_shape, pre.valid, headers, sv, emp, cur_uv);

    assert(bb.subrange(0, q3).subrange(q2, q3) =~= bb.subrange(q2, q3));
    assert(bb.subrange(q2, q3) =~= cw_cl);
    lemma_corner_layers_cw_decode(bb, q2, cw_cl, cur_uv, emp, eff_shape, pre.eff_width, k_hdr_bits, u_dec, d_dec);

    reveal(cascade_inv_ok);
    let inv_res = invert_cascade_from_spec(headers, sv, u_dec, d_dec, eff_shape, pre.eff_width, eff_shape.len() as int);
    match inv_res {
        Some((Some(rec), _rem)) => {
            assert(eq_on_valid(rec.vals, vals, pre.valid));
            reveal(mapped_subchunk_ok);
            assert(reconstruct_lp_elements_spec(pre, rec.vals, dtype, nodata) == Some(raw_perm));
            lemma_unpermute_of_permute_spec(raw_orig, raw_perm, sc_shape, plan.perm@);
        }
        _ => {
            assert(false);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_mapped_subchunk_lp_verified(
    pre: LpPreamble,
    vals: Vec<i64>,
    raw_orig: &[u64],
    raw_perm: &[u64],
    nodata_valid: &[bool],
    has_nodata: bool,
    bg_opt: Option<u64>,
    eff_shape: &[usize],
    sc_shape: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    enable_rice: bool,
    enable_slice_k: bool,
    enable_sparse_bg: bool,
    raw_byte_len: usize,
) -> (res: Option<(Vec<u8>, usize)>)
    requires
        raw_orig@.len() >= 1,
        raw_perm@.len() == raw_orig@.len(),
        nodata_valid@.len() == raw_orig@.len(),
        plan.wf(sc_shape@.len()),
        forall|d: int| 0 <= d < sc_shape@.len() ==> #[trigger] sc_shape@[d] >= 1,
        forall|p: int| 0 <= p < eff_shape@.len() ==> #[trigger] eff_shape@[p] >= 1,
        effective_shape_checked_spec(*plan, sc_shape@) == Some(eff_shape@),
        shape_suffix_prod(eff_shape@, 0) == raw_orig@.len(),
        raw_orig@.len() == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
        raw_orig@.len() <= ((isize::MAX as usize) / 8) as nat,
        raw_perm@ =~= permute_u64_spec(raw_orig@, sc_shape@, plan.perm@),
        nodata.wf_for_dtype_spec(dtype),
        raw_byte_len == 1 + raw_orig@.len() * dtype.byte_width_spec(),
        raw_byte_len <= usize::MAX / 8,
        mapped_subchunk_ok(
            pre.spec_view(),
            vals@,
            raw_perm@,
            nodata_valid@,
            has_nodata,
            bg_opt,
            dtype,
            nodata,
        ),
    ensures
        match res {
            Some((bytes, _bl)) => {
                1 <= bytes@.len() <= raw_byte_len
                && spec_decode_one_subchunk(
                    bytes@,
                    sc_shape@,
                    *plan,
                    dtype,
                    nodata,
                    default_nodata_bits_spec(dtype, nodata),
                ) == Some(raw_orig@)
            }
            None => true,
        },
{
    let n = raw_orig.len();
    let m = eff_shape.len();
    let ghost ps = pre.spec_view();
    let ghost init_vals = vals@;
    let eff_width = pre.eff_width;
    let valid_for_cascade = clone_bool_slice(pre.valid.as_slice());

    let mut writer = BitWriter::with_capacity_bytes(raw_byte_len);
    writer.write_bits(SC_MODE_LP, 2);
    let ghost w0 = writer.bits();
    proof {
        lemma_bits_of(SC_MODE_LP as nat, 2);
        assert(w0 =~= bits_of(SC_MODE_LP as nat, 2) && w0.len() == 2);
        reveal(mapped_subchunk_ok);
    }
    write_lp_preamble_verified(&mut writer, &pre, eff_shape, n, dtype, nodata);
    let ghost w1 = writer.bits();
    let ghost q1 = w1.len() as int;

    let k_hdr_bits = k_header_bits(eff_width, 0);
    let (headers, undiff, diff_layers, sv_g, uvs_g, emps_g) = run_lp_forward_cascade_verified(
        vals,
        valid_for_cascade,
        eff_shape,
        eff_width,
        enable_rice,
        enable_slice_k,
    );
    let ghost cur_uv: Option<Seq<bool>> = match &undiff {
        Some(u) => Some(u.valid@),
        None => None,
    };
    write_lp_pass_headers_verified(
        &mut writer,
        headers.as_slice(),
        eff_shape,
        Ghost(ps.valid),
        sv_g,
        uvs_g,
        emps_g,
        Ghost(cur_uv),
    );
    let ghost w2 = writer.bits();
    let ghost q2 = w2.len() as int;

    let dec_pair = write_lp_corner_and_residuals_verified(
        &mut writer,
        &undiff,
        diff_layers.as_slice(),
        Ghost(emps_g@[m as int]),
        eff_shape,
        eff_width,
        k_hdr_bits,
        enable_rice,
        enable_slice_k,
        enable_sparse_bg,
    );
    let ghost w3 = writer.bits();
    let ghost q3 = w3.len() as int;
    let bit_len = writer.bit_len_saturating();
    let lp_bytes = writer.finish();
    if lp_bytes.len() <= raw_byte_len {
        let ghost cw_pre = w1.subrange(2, q1);
        let ghost cw_hdrs = w2.subrange(q1, q2);
        let ghost cw_cl = w3.subrange(q2, q3);
        proof {
            assert(2 <= q1 <= q2 <= q3);
            assert(lp_bytes@.len() >= 1);
            assert(w1.subrange(0, 2) =~= w0);
            assert(w2.subrange(0, q1) =~= w1);
            assert(w3.subrange(0, q2) =~= w2);
            assert(w3.subrange(0, q1) =~= w1) by { assert(w3.subrange(0, q2).subrange(0, q1) =~= w3.subrange(0, q1)); };
            assert(w3.subrange(0, 2) =~= w0) by { assert(w3.subrange(0, q1).subrange(0, 2) =~= w3.subrange(0, 2)); };
            assert(w3.subrange(2, q1) =~= cw_pre) by { assert(w3.subrange(0, q1).subrange(2, q1) =~= w3.subrange(2, q1)); };
            assert(w3.subrange(q1, q2) =~= cw_hdrs) by { assert(w3.subrange(0, q2).subrange(q1, q2) =~= w3.subrange(q1, q2)); };
            assert(bytes_bits(lp_bytes@).subrange(0, q3) =~= w3);
            lemma_finish_bits_exact(lp_bytes@, w3);
            lemma_lp_subchunk_decode_ok(
                lp_bytes@,
                w3,
                cw_pre,
                cw_hdrs,
                cw_cl,
                ps,
                init_vals,
                raw_orig@,
                raw_perm@,
                nodata_valid@,
                has_nodata,
                bg_opt,
                eff_shape@,
                sc_shape@,
                *plan,
                dtype,
                nodata,
                headers_to_spec(headers@),
                sv_g@,
                emps_g@[m as int],
                cur_uv,
                opt_layer_to_spec(undiff),
                layers_to_spec(diff_layers@),
                dec_pair@.0,
                dec_pair@.1,
                k_hdr_bits,
                q1,
                q2,
                q3,
            );
        }
        Some((lp_bytes, bit_len))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_subchunk_lp_candidate(
    raw_orig: &[u64],
    raw_perm: &[u64],
    nodata_valid: &[bool],
    has_nodata: bool,
    bg_opt: Option<u64>,
    nan_payloads: &[u64],
    all_nans_canonical: bool,
    eff_shape: &[usize],
    sc_shape: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    enable_decimal: bool,
    sign_mag_mode: u8,
    enable_rice: bool,
    enable_slice_k: bool,
    enable_sparse_bg: bool,
    raw_byte_len: usize,
) -> (res: Option<(Vec<u8>, usize)>)
    requires
        raw_orig@.len() >= 1,
        raw_perm@.len() == raw_orig@.len(),
        nodata_valid@.len() == raw_orig@.len(),
        plan.wf(sc_shape@.len()),
        forall|d: int| 0 <= d < sc_shape@.len() ==> #[trigger] sc_shape@[d] >= 1,
        forall|p: int| 0 <= p < eff_shape@.len() ==> #[trigger] eff_shape@[p] >= 1,
        effective_shape_checked_spec(*plan, sc_shape@) == Some(eff_shape@),
        shape_suffix_prod(eff_shape@, 0) == raw_orig@.len(),
        raw_orig@.len() == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
        raw_orig@.len() <= ((isize::MAX as usize) / 8) as nat,
        raw_perm@ =~= permute_u64_spec(raw_orig@, sc_shape@, plan.perm@),
        nodata.wf_for_dtype_spec(dtype),
        raw_byte_len == 1 + raw_orig@.len() * dtype.byte_width_spec(),
        raw_byte_len <= usize::MAX / 8,
        !has_nodata ==> forall|i: int| #![trigger nodata_valid@[i]] 0 <= i < nodata_valid@.len() ==> nodata_valid@[i],
        match bg_opt {
            Some(bg) => (bg & dtype.width_mask_spec()) == bg,
            None => true,
        },
        forall|i: int| #![trigger raw_perm@[i]] #![trigger nodata_valid@[i]] 0 <= i < raw_perm@.len() ==> (
            (raw_perm@[i] & dtype.width_mask_spec()) == raw_perm@[i]
            && (!nodata_valid@[i] ==> is_lp_masked_raw_spec(dtype, nodata, raw_perm@[i]))
        ),
        (dtype.is_float_spec() && has_nodata && matches!(nodata, NodataValue::FloatNaN)) ==> (
            (all_nans_canonical ==> forall|i: int| #![trigger raw_perm@[i]] #![trigger nodata_valid@[i]] 0 <= i < raw_perm@.len() && !nodata_valid@[i] ==>
                raw_perm@[i] == canonical_nan_bits_spec(dtype))
            && (!all_nans_canonical ==> (
                nan_payloads@.len() == count_false_from_spec(nodata_valid@, 0)
                && (forall|k: int| #![trigger nan_payloads@[k]] 0 <= k < nan_payloads@.len() ==>
                    (nan_payloads@[k] & dtype.width_mask_spec()) == nan_payloads@[k])
                && (forall|i: int| #![trigger raw_perm@[i]] #![trigger nodata_valid@[i]] 0 <= i < raw_perm@.len() && !nodata_valid@[i] ==> (
                    (count_invalid_before(nodata_valid@, i) as int) < nan_payloads@.len()
                    && nan_payloads@[count_invalid_before(nodata_valid@, i) as int] == raw_perm@[i]
                ))
            ))
        ),
        !(dtype.is_float_spec() && has_nodata && matches!(nodata, NodataValue::FloatNaN) && !all_nans_canonical)
            ==> nan_payloads@.len() == 0,
    ensures
        match res {
            Some((bytes, _bl)) => {
                1 <= bytes@.len() <= raw_byte_len
                && spec_decode_one_subchunk(
                    bytes@,
                    sc_shape@,
                    *plan,
                    dtype,
                    nodata,
                    default_nodata_bits_spec(dtype, nodata),
                ) == Some(raw_orig@)
            }
            None => true,
        },
{
    let (pre, vals, alt_opt) = map_subchunk_lossless_verified(
        raw_perm,
        nodata_valid,
        has_nodata,
        bg_opt,
        nan_payloads,
        all_nans_canonical,
        dtype,
        nodata,
        enable_decimal,
        sign_mag_mode,
    );
    let mut best = encode_mapped_subchunk_lp_verified(
        pre,
        vals,
        raw_orig,
        raw_perm,
        nodata_valid,
        has_nodata,
        bg_opt,
        eff_shape,
        sc_shape,
        plan,
        dtype,
        nodata,
        enable_rice,
        enable_slice_k,
        enable_sparse_bg,
        raw_byte_len,
    );
    if let Some((pre2, vals2)) = alt_opt {
        let cand2 = encode_mapped_subchunk_lp_verified(
            pre2,
            vals2,
            raw_orig,
            raw_perm,
            nodata_valid,
            has_nodata,
            bg_opt,
            eff_shape,
            sc_shape,
            plan,
            dtype,
            nodata,
            enable_rice,
            enable_slice_k,
            enable_sparse_bg,
            raw_byte_len,
        );
        match (&best, cand2) {
            (None, Some(c2)) => best = Some(c2),
            (Some((_, b1)), Some((bytes2, b2))) => {
                if b2 < *b1 {
                    best = Some((bytes2, b2));
                }
            }
            _ => {}
        }
    }
    best
}

proof fn lemma_collect_nan_payloads_step(
    valid: Seq<bool>,
    payloads: Seq<u64>,
    raw_val: u64,
    i: int,
)
    requires
        0 <= i < valid.len(),
        !valid[i],
        payloads.len() == count_invalid_before(valid, i),
    ensures
        payloads.push(raw_val).len() == count_invalid_before(valid, i + 1),
        payloads.push(raw_val)[count_invalid_before(valid, i) as int] == raw_val,
{
    assert(count_invalid_before(valid, i + 1) == count_invalid_before(valid, i) + 1);
}

proof fn lemma_count_invalid_eq_count_false(valid: Seq<bool>, i: int)
    requires
        0 <= i <= valid.len(),
    ensures
        count_false_from_spec(valid, 0)
            == count_invalid_before(valid, i) + count_false_from_spec(valid, i),
    decreases i,
{
    if i > 0 {
        lemma_count_invalid_eq_count_false(valid, i - 1);
    }
}

/// Complete, verified lossless sub-chunk encoder across ALL 4 wire modes
/// (`SC_MODE_ALL_NODATA`, `SC_MODE_CONSTANT`, `SC_MODE_LP` + optional `dominant_bg`, `SC_MODE_RAW` fallback)!
///
/// Proves both:
/// 1. Exact byte-size upper bound `1 <= sc_bytes.len() <= 1 + n * dtype.byte_width()`, and
/// 2. Exact deductive round-trip `spec_decode_one_subchunk(sc_bytes@, ...) == Some(raw_orig@)`!
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_one_subchunk_lossless(
    raw_orig: &[u64],
    sc_shape: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    enable_decimal: bool,
    sign_mag_mode: u8,
    enable_rice: bool,
    enable_slice_k: bool,
    enable_sparse_bg: bool,
) -> (res: (u64, Vec<u8>))
    requires
        raw_orig@.len() >= 1,
        plan.wf(sc_shape@.len()),
        forall|d: int| 0 <= d < sc_shape@.len() ==> #[trigger] sc_shape@[d] >= 1,
        raw_orig@.len() == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
        raw_orig@.len() <= ((isize::MAX as usize) / 8) as nat,
        1 + raw_orig@.len() * dtype.byte_width_spec() <= (usize::MAX / 8) as nat,
        nodata.wf_for_dtype_spec(dtype),
        forall|i: int| #![trigger raw_orig@[i]] 0 <= i < raw_orig@.len() ==>
            (raw_orig@[i] & dtype.width_mask_spec()) == raw_orig@[i],
    ensures
        1 <= res.1@.len() <= 1 + raw_orig@.len() * dtype.byte_width_spec(),
        res.1@.len() <= (usize::MAX / 8) as nat,
        spec_decode_one_subchunk(
            res.1@,
            sc_shape@,
            *plan,
            dtype,
            nodata,
            default_nodata_bits_spec(dtype, nodata),
        ) == Some(raw_orig@),
{
    let n = raw_orig.len();
    let bw = dtype.byte_width();
    proof {
        lemma_shape_prod_eq_suffix_prod(sc_shape@);
        assert(1 + (n as nat) * (bw as nat) <= (usize::MAX / 8) as nat);
    }
    let raw_byte_len: usize = 1 + n * bw;
    let eff_shape = plan.effective_shape_checked_wf(sc_shape).unwrap();
    let raw_perm = permute_u64_checked(raw_orig, sc_shape, plan.perm.as_slice()).unwrap();
    proof {
        assert forall|j: int| #![trigger raw_perm@[j]] 0 <= j < n implies
            (raw_perm@[j] & dtype.width_mask_spec()) == raw_perm@[j]
        by {
            crate::order::lemma_perm_to_orig_bound(sc_shape@, plan.perm@, j as nat);
            let oi = crate::order::perm_to_orig_flat(sc_shape@, plan.perm@, j as nat) as int;
            assert(raw_perm@[j] == raw_orig@[oi]);
            assert((raw_orig@[oi] & dtype.width_mask_spec()) == raw_orig@[oi]);
        };
    }

    let (nodata_valid, num_valid, first_valid_idx) =
        if matches!(nodata, NodataValue::None) && !dtype.is_float() {
            let nv = make_bool_vec(n, true);
            proof {
                assert forall|k: int| #![trigger nv@[k]] #![trigger raw_perm@[k]] 0 <= k < n implies
                    nv@[k] == !is_lp_masked_raw_spec(dtype, nodata, raw_perm@[k])
                by {};
            }
            (nv, n, 0usize)
        } else {
            let mut nodata_valid: Vec<bool> = Vec::with_capacity(n);
            let mut num_valid: usize = 0;
            let mut first_valid_idx: usize = 0;
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    n == raw_perm@.len(),
                    nodata_valid@.len() == i,
                    num_valid <= i,
                    num_valid > 0 ==> (first_valid_idx < i && nodata_valid@[first_valid_idx as int]),
                    num_valid == 0 ==> forall|k: int| #![trigger nodata_valid@[k]] 0 <= k < i ==> !nodata_valid@[k],
                    num_valid == i ==> forall|k: int| #![trigger nodata_valid@[k]] 0 <= k < i ==> nodata_valid@[k],
                    forall|k: int| #![trigger nodata_valid@[k]] #![trigger raw_perm@[k]] 0 <= k < i ==>
                        nodata_valid@[k] == !is_lp_masked_raw_spec(dtype, nodata, raw_perm@[k]),
                decreases n - i,
            {
                let is_v = !is_lp_masked_raw(dtype, nodata, raw_perm[i]);
                let ghost pre_nv = nodata_valid@;
                nodata_valid.push(is_v);
                proof { assert(nodata_valid@ =~= pre_nv.push(is_v)); }
                if is_v {
                    if num_valid == 0 {
                        first_valid_idx = i;
                    }
                    num_valid += 1;
                }
                i += 1;
            }
            (nodata_valid, num_valid, first_valid_idx)
        };
    let has_nodata = num_valid < n;

    // 1. ALL_NODATA mode.
    if num_valid == 0 {
        if let Some(bytes) = encode_subchunk_all_nodata_verified(
            raw_orig,
            raw_perm.as_slice(),
            sc_shape,
            Ghost(eff_shape@),
            plan,
            dtype,
            nodata,
            raw_byte_len,
        ) {
            return (SC_MODE_ALL_NODATA, bytes);
        }
    }

    // Collect non-canonical NaN payloads if `dtype.is_float() && has_nodata && FloatNaN`.
    let need_nan_check = dtype.is_float() && has_nodata && matches!(nodata, NodataValue::FloatNaN);
    let mut all_nans_canonical = true;
    let mut nan_payloads: Vec<u64> = Vec::new();
    if need_nan_check {
        let canon = canonical_nan_bits(dtype);
        let mut k: usize = 0;
        while k < n && all_nans_canonical
            invariant
                0 <= k <= n,
                n == raw_perm@.len(),
                nodata_valid@.len() == n,
                canon == canonical_nan_bits_spec(dtype),
                all_nans_canonical ==> forall|j: int| #![trigger raw_perm@[j]] #![trigger nodata_valid@[j]]
                    0 <= j < k && !nodata_valid@[j] ==> raw_perm@[j] == canon,
            decreases n - k,
        {
            if !nodata_valid[k] && raw_perm[k] != canon {
                all_nans_canonical = false;
            }
            k += 1;
        }
        if !all_nans_canonical {
            let mut m_idx: usize = 0;
            while m_idx < n
                invariant
                    0 <= m_idx <= n,
                    n == raw_perm@.len(),
                    nodata_valid@.len() == n,
                    nan_payloads@.len() == count_invalid_before(nodata_valid@, m_idx as int),
                    forall|j: int| #![trigger raw_perm@[j]] 0 <= j < n ==>
                        (raw_perm@[j] & dtype.width_mask_spec()) == raw_perm@[j],
                    forall|q: int| #![trigger nan_payloads@[q]] 0 <= q < nan_payloads@.len() ==>
                        (nan_payloads@[q] & dtype.width_mask_spec()) == nan_payloads@[q],
                    forall|j: int| #![trigger raw_perm@[j]] #![trigger nodata_valid@[j]]
                        0 <= j < m_idx && !nodata_valid@[j] ==> (
                            (count_invalid_before(nodata_valid@, j) as int) < nan_payloads@.len()
                            && nan_payloads@[count_invalid_before(nodata_valid@, j) as int] == raw_perm@[j]
                        ),
                decreases n - m_idx,
            {
                let ghost pre_pay = nan_payloads@;
                if !nodata_valid[m_idx] {
                    let rv = raw_perm[m_idx];
                    nan_payloads.push(rv);
                    proof {
                        assert(nan_payloads@ =~= pre_pay.push(rv));
                        lemma_collect_nan_payloads_step(nodata_valid@, pre_pay, rv, m_idx as int);
                    }
                } else {
                    proof {
                        assert(count_invalid_before(nodata_valid@, (m_idx + 1) as int)
                            == count_invalid_before(nodata_valid@, m_idx as int));
                    }
                }
                m_idx += 1;
            }
            proof {
                lemma_count_invalid_eq_count_false(nodata_valid@, n as int);
                assert(count_false_from_spec(nodata_valid@, n as int) == 0);
            }
        }
    }

    // 2. CONSTANT mode.
    if num_valid > 0 {
        let first_raw = raw_perm[first_valid_idx];
        let mut is_const = true;
        let mut c_idx: usize = 0;
        while c_idx < n && is_const
            invariant
                0 <= c_idx <= n,
                n == raw_perm@.len(),
                nodata_valid@.len() == n,
                is_const ==> forall|j: int| #![trigger raw_perm@[j]] #![trigger nodata_valid@[j]]
                    0 <= j < c_idx && nodata_valid@[j] ==> raw_perm@[j] == first_raw,
            decreases n - c_idx,
        {
            if nodata_valid[c_idx] && raw_perm[c_idx] != first_raw {
                is_const = false;
            }
            c_idx += 1;
        }
        if is_const {
            if let Some(bytes) = encode_subchunk_constant_verified(
                raw_orig,
                raw_perm.as_slice(),
                nodata_valid.as_slice(),
                eff_shape.as_slice(),
                sc_shape,
                plan,
                dtype,
                nodata,
                has_nodata,
                first_raw,
                nan_payloads.as_slice(),
                all_nans_canonical,
                raw_byte_len,
            ) {
                return (SC_MODE_CONSTANT, bytes);
            }
        }
    }

    // 3. LP mode (plus optional dominant-background pre-masked LP).
    let mut best_lp = encode_subchunk_lp_candidate(
        raw_orig,
        raw_perm.as_slice(),
        nodata_valid.as_slice(),
        has_nodata,
        None,
        nan_payloads.as_slice(),
        all_nans_canonical,
        eff_shape.as_slice(),
        sc_shape,
        plan,
        dtype,
        nodata,
        enable_decimal,
        sign_mag_mode,
        enable_rice,
        enable_slice_k,
        enable_sparse_bg,
        raw_byte_len,
    );

    if enable_sparse_bg {
        if let Some(bg_hint) = find_dominant_bg_hint(raw_perm.as_slice(), nodata_valid.as_slice()) {
            let wm = dtype.width_mask();
            let bg = bg_hint & wm;
            proof {
                assert(((bg_hint & wm) & wm) == (bg_hint & wm)) by (bit_vector);
            }
            let bg_cand = encode_subchunk_lp_candidate(
                raw_orig,
                raw_perm.as_slice(),
                nodata_valid.as_slice(),
                has_nodata,
                Some(bg),
                nan_payloads.as_slice(),
                all_nans_canonical,
                eff_shape.as_slice(),
                sc_shape,
                plan,
                dtype,
                nodata,
                enable_decimal,
                sign_mag_mode,
                enable_rice,
                enable_slice_k,
                enable_sparse_bg,
                raw_byte_len,
            );
            match (&best_lp, bg_cand) {
                (None, Some(bc)) => best_lp = Some(bc),
                (Some((_, best_bl)), Some((bc_bytes, bc_bl))) => {
                    if bc_bl < *best_bl {
                        best_lp = Some((bc_bytes, bc_bl));
                    }
                }
                _ => {}
            }
        }
    }

    if let Some((lp_bytes, _)) = best_lp {
        (SC_MODE_LP, lp_bytes)
    } else {
        // 4. Verified `SC_MODE_RAW` fallback (`1 + n * bw == raw_byte_len <= usize::MAX / 8`).
        proof {
            assert((n as nat) <= ((usize::MAX - 1) as nat) / (bw as nat)) by (nonlinear_arith)
                requires bw >= 1, 1 + (n as nat) * (bw as nat) <= (usize::MAX / 8) as nat;
        }
        let raw_bytes = encode_subchunk_raw_verified(raw_orig, dtype).unwrap();
        proof {
            lemma_raw_subchunk_spec_roundtrip(
                raw_bytes@, raw_orig@, sc_shape@, eff_shape@, *plan, dtype, nodata,
            );
        }
        (SC_MODE_RAW, raw_bytes)
    }
}

// =========================================================================
// 9. Link 4: Verified End-to-End `encode_array_lossless` -> `spec_decode_array`
// =========================================================================

#[cfg_attr(verus_only, verifier::external_body)]
fn choose_subchunk_shape_hint(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    target_elems: usize,
    corr_aware: bool,
    max_subchunk_shape: &Option<Vec<usize>>,
) -> Vec<usize> {
    crate::nd::choose_subchunk_shape_outside(
        data,
        dtype,
        shape,
        nodata,
        target_elems,
        corr_aware,
        max_subchunk_shape,
    )
}

fn count_dithered_subchunks_exec(sc_bufs: &[Vec<u8>]) -> (cnt: usize)
    ensures
        cnt <= sc_bufs@.len(),
{
    let n = sc_bufs.len();
    let mut cnt: usize = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == sc_bufs@.len(),
            cnt <= i,
        decreases n - i,
    {
        if sc_bufs[i].len() > 0 && sc_bufs[i][0] == crate::dither::SC_TAG_DITHERED {
            cnt += 1;
        }
        i += 1;
    }
    cnt
}

#[cfg_attr(verus_only, verifier::external_body)]
fn choose_order_plan_hint(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    sc_shape: &[usize],
    nodata: NodataValue,
    config: &crate::nd::EncodeConfig,
    resolve_now: bool,
) -> (Vec<DimPlan>, Vec<usize>) {
    crate::nd::choose_order_candidates_outside(
        data,
        dtype,
        shape,
        sc_shape,
        nodata,
        config,
        resolve_now,
    )
}

fn choose_single_order_plan_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    sc_shape: &[usize],
    nodata: NodataValue,
    config: &crate::nd::EncodeConfig,
) -> (res: DimPlan)
    requires
        shape@.len() <= 15,
    ensures
        res.wf(shape@.len()),
{
    let ndim = shape.len();
    let (mut cands, _) = choose_order_plan_hint(data, dtype, shape, sc_shape, nodata, config, true);
    if cands.len() > 0 {
        let p_try = cands.pop().unwrap();
        if p_try.validate(ndim).is_ok() {
            return p_try;
        }
    }
    DimPlan::identity_verified(ndim)
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_decode_all_subchunks_exact(
    encoded: Seq<u8>,
    sc_bufs: Seq<Seq<u8>>,
    raw_tiles: Seq<Seq<u64>>,
    acc: Seq<Seq<u64>>,
    data_offset: usize,
    sc_lens: Seq<usize>,
    full_shape: Seq<usize>,
    grid_seq: Seq<usize>,
    csc_seq: Seq<usize>,
    perm: Seq<usize>,
    groups: Seq<usize>,
    dtype: Dtype,
    nodata: NodataValue,
    def_nd: u64,
    si: int,
)
    requires
        sc_bufs.len() == sc_lens.len(),
        raw_tiles.len() == sc_lens.len(),
        0 <= si <= sc_lens.len(),
        acc =~= raw_tiles.subrange(0, si),
        (data_offset as nat) + crate::decoder::seq_usize_prefix_sum(sc_lens, sc_lens.len() as int) <= encoded.len(),
        forall|k: int| #![trigger sc_bufs[k]] #![trigger sc_lens[k]] 0 <= k < sc_lens.len() ==> (
            sc_bufs[k].len() == sc_lens[k]
            && encoded.subrange(
                (data_offset as int) + (crate::decoder::seq_usize_prefix_sum(sc_lens, k) as int),
                (data_offset as int) + (crate::decoder::seq_usize_prefix_sum(sc_lens, k) as int) + (sc_lens[k] as int),
            ) =~= sc_bufs[k]
            && spec_decode_one_subchunk_seq(
                sc_bufs[k],
                crate::tile_proof::grid_tile_clipped_spec(full_shape, grid_seq, csc_seq, k as nat),
                perm,
                groups,
                dtype,
                nodata,
                def_nd,
            ) == Some(raw_tiles[k])
        ),
    ensures
        crate::decoder::decode_all_subchunks_spec(
            encoded, data_offset, sc_lens, full_shape, grid_seq, csc_seq,
            perm, groups, dtype, nodata, def_nd, acc, si,
        ) == Some(raw_tiles),
    decreases sc_lens.len() - si,
{
    reveal(crate::decoder::decode_all_subchunks_spec);
    if si == sc_lens.len() {
        assert(raw_tiles.subrange(0, sc_lens.len() as int) =~= raw_tiles);
    } else {
        crate::decoder::lemma_prefix_sum_monotone_pub(sc_lens, si + 1, sc_lens.len() as int);
        let sc_off: int = (data_offset as int) + (crate::decoder::seq_usize_prefix_sum(sc_lens, si) as int);
        let sc_len: int = sc_lens[si] as int;
        assert(crate::decoder::seq_usize_prefix_sum(sc_lens, si + 1)
            == crate::decoder::seq_usize_prefix_sum(sc_lens, si) + (sc_lens[si] as nat));
        assert(sc_off >= 0 && sc_len >= 0 && sc_off + sc_len <= encoded.len() as int);
        let buf_si = sc_bufs[si];
        assert(encoded.subrange(sc_off, sc_off + sc_len) =~= buf_si);
        assert(acc.push(raw_tiles[si]) =~= raw_tiles.subrange(0, si + 1));
        lemma_decode_all_subchunks_exact(
            encoded, sc_bufs, raw_tiles, acc.push(raw_tiles[si]),
            data_offset, sc_lens, full_shape, grid_seq, csc_seq,
            perm, groups, dtype, nodata, def_nd, si + 1,
        );
    }
}

#[verifier::opaque]
pub open spec fn extracted_tile_ok_spec(
    raw_si: Seq<u64>,
    data: Seq<u8>,
    full_shape: Seq<usize>,
    grid_seq: Seq<usize>,
    csc_seq: Seq<usize>,
    dtype: Dtype,
    si: nat,
) -> bool {
    let orig_si = crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, si);
    let clip_si = crate::tile_proof::grid_tile_clipped_spec(full_shape, grid_seq, csc_seq, si);
    let bwi = dtype.byte_width_spec() as int;
    raw_si.len() == shape_suffix_prod(clip_si, 0)
        && forall|k: int| #![trigger raw_si[k]] 0 <= k < raw_si.len() ==> (
            (raw_si[k] & dtype.width_mask_spec()) == raw_si[k]
            && raw_si[k] == crate::dtype::le_bytes_to_u64_spec(
                data,
                dtype,
                (crate::tile_proof::tile_global_idx(full_shape, orig_si, clip_si, k as nat) as int) * bwi,
            )
        )
}

proof fn lemma_reconstruct_data_from_extracted_tiles(
    data: Seq<u8>,
    raw_tiles: Seq<Seq<u64>>,
    full_shape: Seq<usize>,
    grid_seq: Seq<usize>,
    csc_seq: Seq<usize>,
    dtype: Dtype,
    num_elems: usize,
)
    requires
        grid_seq.len() == full_shape.len(),
        csc_seq.len() == full_shape.len(),
        data.len() == num_elems * dtype.byte_width_spec(),
        num_elems as nat == shape_suffix_prod(full_shape, 0),
        raw_tiles.len() >= 1,
        raw_tiles.len() == shape_suffix_prod(grid_seq, 0),
        forall|d: int|
            #![trigger full_shape[d]]
            #![trigger grid_seq[d]]
            #![trigger csc_seq[d]]
            0 <= d < full_shape.len() ==> (
            full_shape[d] >= 1
            && 1 <= csc_seq[d] <= full_shape[d]
            && grid_seq[d] >= 1
            && grid_seq[d] as nat == ((full_shape[d] - 1) as nat) / (csc_seq[d] as nat) + 1
            && ((grid_seq[d] - 1) as nat) * (csc_seq[d] as nat) < (full_shape[d] as nat)
        ),
        forall|si: int| #![trigger raw_tiles[si]] 0 <= si < raw_tiles.len() ==>
            extracted_tile_ok_spec(raw_tiles[si], data, full_shape, grid_seq, csc_seq, dtype, si as nat),
    ensures
        crate::tile_proof::u64_elems_to_le_bytes_spec(
            crate::decoder::global_elems_seq_spec(raw_tiles, full_shape, grid_seq, csc_seq, num_elems),
            dtype,
        ) =~= data,
{
    let elems = crate::decoder::global_elems_seq_spec(raw_tiles, full_shape, grid_seq, csc_seq, num_elems);
    let packed = crate::tile_proof::u64_elems_to_le_bytes_spec(elems, dtype);
    assert(packed.len() == data.len()) by {
        reveal(crate::tile_proof::u64_elems_to_le_bytes_spec);
    };
    let bwi = dtype.byte_width_spec() as int;
    assert forall|g: nat| g < num_elems as nat implies
        #[trigger] crate::dtype::le_bytes_to_u64_spec(packed, dtype, (g as int) * bwi)
            == (crate::dtype::le_bytes_to_u64_spec(data, dtype, (g as int) * bwi) & dtype.width_mask_spec())
    by {
        crate::tile_proof::lemma_elem_in_tile_iff_id_eq(full_shape, grid_seq, csc_seq, g, 0nat);
        let tid = crate::tile_proof::elem_tile_id_spec(full_shape, grid_seq, csc_seq, g);
        assert(tid < raw_tiles.len());
        crate::tile_proof::lemma_elem_in_tile_iff_id_eq(full_shape, grid_seq, csc_seq, g, tid);
        let orig_t = crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tid);
        let clip_t = crate::tile_proof::grid_tile_clipped_spec(full_shape, grid_seq, csc_seq, tid);
        assert forall|d: int| #![trigger clip_t[d]] 0 <= d < full_shape.len() implies (
            clip_t[d] >= 1 && (orig_t[d] as nat) + (clip_t[d] as nat) <= (full_shape[d] as nat)
        ) by {
            assert(full_shape[d] >= 1 || full_shape[d] == 0);
            crate::order::lemma_suffix_prod_pos(grid_seq, d + 1);
            let tc_d = crate::order::coord_at(tid, grid_seq, d);
            assert(grid_seq[d] >= 1);
            assert(tc_d < grid_seq[d] as nat);
            let s = csc_seq[d] as nat;
            assert(tc_d * s <= ((grid_seq[d] - 1) as nat) * s) by (nonlinear_arith)
                requires tc_d <= (grid_seq[d] - 1) as nat, s >= 1;
        };
        crate::tile_proof::lemma_tile_local_global_bijection(full_shape, orig_t, clip_t, g);
        let k = crate::tile_proof::tile_local_idx_spec(full_shape, orig_t, clip_t, g);
        let raw_t = raw_tiles[tid as int];
        assert(extracted_tile_ok_spec(raw_t, data, full_shape, grid_seq, csc_seq, dtype, tid));
        reveal(extracted_tile_ok_spec);
        assert(0 <= (k as int) && (k as int) < raw_t.len());
        let rk = raw_t[k as int];
        reveal(crate::decoder::global_elem_from_tiles_spec);
        assert(elems[g as int] == rk);
        crate::tile_proof::lemma_u64_elems_to_le_bytes_at(elems, dtype, g);
    };
    crate::tile_proof::lemma_all_elems_bytes_eq(data, packed, dtype, num_elems);
}

fn clone_usize_slice_exec(src: &[usize]) -> (out: Vec<usize>)
    ensures
        out@ == src@,
{
    let n = src.len();
    let mut out: Vec<usize> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == src@.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == src@[k],
        decreases n - i,
    {
        out.push(src[i]);
        i += 1;
    }
    proof { assert(out@ =~= src@); }
    out
}

fn choose_sc_shape_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    num_elems: usize,
    config: &crate::nd::EncodeConfig,
) -> (res: Result<Vec<usize>, crate::error::LpcodecError>)
    requires
        num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
        forall|k: int| 0 <= k < shape@.len() ==> #[trigger] shape@[k] <= u32::MAX as usize,
    ensures
        match config.subchunk_shape {
            None => res.is_ok(),
            Some(s) => (s@.len() == shape@.len()
                && forall|k: int| 0 <= k < shape@.len() ==> (
                    #[trigger] s@[k] <= u32::MAX as usize
                    && (num_elems > 0 ==> s@[k] >= 1)
                )) ==> res.is_ok(),
        },
        match res {
            Ok(sc) => {
                sc@.len() == shape@.len()
                && forall|k: int| 0 <= k < sc@.len() ==> (
                    #[trigger] sc@[k] <= u32::MAX as usize
                    && (num_elems > 0 ==> sc@[k] >= 1)
                )
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    let ndim = shape.len();
    match &config.subchunk_shape {
        Some(s) => {
            if s.len() != ndim {
                return Err(LpcodecError::InvalidConfig("invalid explicit subchunk_shape"));
            }
            let mut si: usize = 0;
            while si < ndim
                invariant
                    0 <= si <= ndim,
                    ndim == shape@.len(),
                    s@.len() == ndim,
                    config.subchunk_shape == Some(*s),
                    forall|k: int| 0 <= k < si ==> (
                        #[trigger] s@[k] <= u32::MAX as usize
                        && (num_elems > 0 ==> s@[k] >= 1)
                    ),
                decreases ndim - si,
            {
                if (num_elems > 0 && s[si] == 0) || s[si] > u32::MAX as usize {
                    proof {
                        let k_bad: int = si as int;
                        assert(0 <= k_bad < shape@.len());
                        assert(config.subchunk_shape.is_some());
                        let sv = config.subchunk_shape.unwrap();
                        assert(sv@[k_bad] == s@[k_bad]);
                    }
                    return Err(LpcodecError::InvalidConfig("invalid explicit subchunk_shape"));
                }
                si += 1;
            }
            Ok(clone_usize_slice_exec(s.as_slice()))
        }
        None => {
            let hint_sc = choose_subchunk_shape_hint(
                data,
                dtype,
                shape,
                nodata,
                config.subchunk_target_elems,
                config.enable_corr_aware_subchunk,
                &config.max_subchunk_shape,
            );
            proof {
                if num_elems > 0 {
                    crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape@, ndim as int);
                }
            }
            let mut clamped: Vec<usize> = Vec::with_capacity(ndim);
            let mut si: usize = 0;
            while si < ndim
                invariant
                    0 <= si <= ndim,
                    ndim == shape@.len(),
                    clamped@.len() == si,
                    forall|k: int| 0 <= k < ndim ==> #[trigger] shape@[k] <= u32::MAX as usize,
                    num_elems > 0 ==> forall|k: int| 0 <= k < ndim ==> #[trigger] shape@[k] >= 1,
                    forall|k: int| 0 <= k < si ==> (
                        #[trigger] clamped@[k] <= u32::MAX as usize
                        && (num_elems > 0 ==> clamped@[k] >= 1)
                    ),
                decreases ndim - si,
            {
                let raw_s: usize = if si < hint_sc.len() { hint_sc[si] } else { shape[si] };
                let mut v: usize = if num_elems > 0 {
                    let v1 = if raw_s < 1 { 1 } else { raw_s };
                    if v1 > shape[si] { shape[si] } else { v1 }
                } else {
                    if raw_s > u32::MAX as usize { u32::MAX as usize } else { raw_s }
                };
                if let Some(ref ms) = config.max_subchunk_shape {
                    if si < ms.len() && ms[si] >= 1 && v > ms[si] {
                        v = ms[si];
                    }
                }
                clamped.push(v);
                si += 1;
            }
            Ok(clamped)
        }
    }
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_assembled_chunk_decodes(
    out: Seq<u8>,
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    sc_shape: Seq<usize>,
    nodata: NodataValue,
    perm: Seq<usize>,
    groups: Seq<usize>,
    sc_seqs_acc: Seq<Seq<u8>>,
    raw_tiles_acc: Seq<Seq<u64>>,
    num_elems: usize,
)
    requires
        num_elems > 0,
        num_elems as nat == shape_prod_spec(shape, shape.len() as int),
        num_elems as nat == shape_suffix_prod(shape, 0),
        data.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        data.len() <= isize::MAX as nat,
        sc_shape.len() == shape.len(),
        forall|d: int| 0 <= d < shape.len() ==> #[trigger] shape[d] >= 1,
        forall|d: int| 0 <= d < sc_shape.len() ==> #[trigger] sc_shape[d] >= 1,
        sc_seqs_acc.len() >= 1,
        sc_seqs_acc.len() == shape_suffix_prod(crate::tile_proof::grid_dims_spec(shape, sc_shape), 0),
        raw_tiles_acc.len() == sc_seqs_acc.len(),
        match crate::decoder::parse_chunk_header_spec(out, num_elems) {
            Some(hdr) => {
                hdr.dtype == dtype
                && hdr.shape == shape
                && hdr.sc_shape == sc_shape
                && hdr.nodata == nodata
                && hdr.perm == perm
                && hdr.groups == groups
                && hdr.num_elems == num_elems
                && hdr.sc_lens.len() == sc_seqs_acc.len()
                && (hdr.data_offset as nat)
                    + crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, hdr.sc_lens.len() as int)
                    <= out.len()
                && forall|k: int| #![trigger sc_seqs_acc[k]] #![trigger hdr.sc_lens[k]]
                    0 <= k < hdr.sc_lens.len() ==> (
                        sc_seqs_acc[k].len() == hdr.sc_lens[k]
                        && out.subrange(
                            (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int),
                            (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int) + (hdr.sc_lens[k] as int),
                        ) =~= sc_seqs_acc[k]
                    )
            }
            None => false,
        },
        ({
            let grid_seq = crate::tile_proof::grid_dims_spec(shape, sc_shape);
            let csc_seq = crate::tile_proof::clamped_sc_spec(shape, sc_shape);
            let def_nd = default_nodata_bits_spec(dtype, nodata);
            (forall|k: int| #![trigger sc_seqs_acc[k]] 0 <= k < sc_seqs_acc.len() ==>
                spec_decode_one_subchunk_seq(
                    sc_seqs_acc[k],
                    crate::tile_proof::grid_tile_clipped_spec(shape, grid_seq, csc_seq, k as nat),
                    perm,
                    groups,
                    dtype,
                    nodata,
                    def_nd,
                ) == Some(raw_tiles_acc[k]))
            && (forall|k: int| #![trigger raw_tiles_acc[k]] 0 <= k < raw_tiles_acc.len() ==>
                extracted_tile_ok_spec(raw_tiles_acc[k], data, shape, grid_seq, csc_seq, dtype, k as nat))
        }),
    ensures
        crate::decoder::spec_decode_array(out, num_elems) == Some((dtype, shape, data)),
        forall|max_elems: usize|
            #![trigger crate::decoder::spec_decode_array(out, max_elems)]
            max_elems >= num_elems ==>
                crate::decoder::spec_decode_array(out, max_elems) == Some((dtype, shape, data)),
{
    reveal(crate::decoder::spec_decode_array);
    let hdr = crate::decoder::parse_chunk_header_spec(out, num_elems).unwrap();
    let grid_seq = crate::tile_proof::grid_dims_spec(shape, sc_shape);
    let csc_seq = crate::tile_proof::clamped_sc_spec(shape, sc_shape);
    let def_nd = default_nodata_bits_spec(dtype, nodata);
    assert forall|d: int|
        #![trigger shape[d]]
        #![trigger grid_seq[d]]
        #![trigger csc_seq[d]]
        0 <= d < shape.len() implies (
        shape[d] >= 1
        && 1 <= csc_seq[d] <= shape[d]
        && grid_seq[d] >= 1
        && grid_seq[d] as nat == ((shape[d] - 1) as nat) / (csc_seq[d] as nat) + 1
        && ((grid_seq[d] - 1) as nat) * (csc_seq[d] as nat) < (shape[d] as nat)
    ) by {
        let s = csc_seq[d] as nat;
        let f = (shape[d] - 1) as nat;
        assert(1 <= s && s <= shape[d] as nat);
        assert((f / s) * s <= f) by (nonlinear_arith)
            requires s >= 1;
        assert(f < shape[d] as nat);
    };
    assert(raw_tiles_acc.subrange(0, 0) =~= Seq::empty());
    lemma_decode_all_subchunks_exact(
        out, sc_seqs_acc, raw_tiles_acc, Seq::empty(),
        hdr.data_offset, hdr.sc_lens, shape, grid_seq, csc_seq,
        perm, groups, dtype, nodata, def_nd, 0,
    );
    lemma_reconstruct_data_from_extracted_tiles(
        data, raw_tiles_acc, shape, grid_seq, csc_seq, dtype, num_elems,
    );
    assert(crate::decoder::spec_decode_array(out, num_elems) == Some((dtype, shape, data)));
    assert forall|max_elems: usize|
        #![trigger crate::decoder::spec_decode_array(out, max_elems)]
        max_elems >= num_elems
    implies crate::decoder::spec_decode_array(out, max_elems) == Some((dtype, shape, data))
    by {
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(out, num_elems, max_elems);
    };
}

proof fn lemma_empty_chunk_decodes(
    out: Seq<u8>,
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
)
    requires
        data.len() == 0,
        match crate::decoder::parse_chunk_header_spec(out, 0usize) {
            Some(hdr) => hdr.dtype == dtype && hdr.shape == shape && hdr.num_elems == 0,
            None => false,
        },
    ensures
        crate::decoder::spec_decode_array(out, 0usize) == Some((dtype, shape, data)),
        forall|max_elems: usize|
            #![trigger crate::decoder::spec_decode_array(out, max_elems)]
            max_elems >= 0usize ==>
                crate::decoder::spec_decode_array(out, max_elems) == Some((dtype, shape, data)),
{
    reveal(crate::decoder::spec_decode_array);
    assert(data =~= Seq::empty());
    assert(crate::decoder::spec_decode_array(out, 0usize) == Some((dtype, shape, data)));
    assert forall|max_elems: usize|
        #![trigger crate::decoder::spec_decode_array(out, max_elems)]
        max_elems >= 0usize
    implies crate::decoder::spec_decode_array(out, max_elems) == Some((dtype, shape, data))
    by {
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(out, 0usize, max_elems);
    };
}

fn collect_tile_coords_verified(
    shape: &[usize],
    sc_shape: &[usize],
) -> (res: Result<Vec<crate::decoder::TileCoord15>, crate::error::LpcodecError>)
    requires
        shape@.len() <= 15,
        sc_shape@.len() == shape@.len(),
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] >= 1,
        forall|d: int| 0 <= d < sc_shape@.len() ==> #[trigger] sc_shape@[d] >= 1,
        shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat,
    ensures
        res.is_ok(),
        match res {
            Ok(coords) => {
                let ndim = shape@.len() as usize;
                let grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
                let csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
                coords@.len() >= 1
                && coords@.len() as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, shape@.len() as int)
                && coords@.len() as nat == shape_suffix_prod(grid_seq, 0)
                && forall|k: int| #![trigger coords@[k]] 0 <= k < coords@.len() ==> (
                    coords@[k].orig_seq(ndim) == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, k as nat)
                    && coords@[k].clip_seq(ndim) == crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat)
                    && forall|d: int| 0 <= d < shape@.len() ==> #[trigger] coords@[k].clip_seq(ndim)[d] >= 1
                        && (coords@[k].orig_seq(ndim)[d] as nat) + (coords@[k].clip_seq(ndim)[d] as nat) <= (shape@[d] as nat)
                )
            }
            Err(_) => false,
        },
{
    let ndim = shape.len();
    proof {
        crate::tile_proof::lemma_grid_tile_count_le_shape_prod(shape@, sc_shape@, ndim as int);
        crate::decoder::lemma_grid_tile_count_pos_pub(shape@, sc_shape@, ndim as int);
    }
    let mut grid = crate::decoder::SubchunkGrid::new(shape, sc_shape)?;
    let num_subchunks = grid.total_tiles;
    let ghost grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
    let ghost csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
    let mut origin: Vec<usize> = Vec::with_capacity(ndim);
    let mut clipped: Vec<usize> = Vec::with_capacity(ndim);
    let mut oi: usize = 0;
    while oi < ndim
        invariant
            0 <= oi <= ndim,
            origin@.len() == oi,
            clipped@.len() == oi,
        decreases ndim - oi,
    {
        origin.push(0);
        clipped.push(0);
        oi += 1;
    }
    let mut coords: Vec<crate::decoder::TileCoord15> = Vec::with_capacity(num_subchunks);
    while grid.next_tile(&mut origin, &mut clipped)
        invariant
            grid.wf(),
            grid.full_shape@ == shape@,
            grid.grid@ == grid_seq,
            grid.sc_shape@ == csc_seq,
            grid.total_tiles == num_subchunks,
            num_subchunks >= 1,
            num_subchunks as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, ndim as int),
            num_subchunks as nat == shape_suffix_prod(grid_seq, 0),
            ndim == shape@.len(),
            ndim <= 15,
            origin@.len() == ndim,
            clipped@.len() == ndim,
            coords@.len() == grid.emitted,
            forall|k: int| #![trigger coords@[k]] 0 <= k < coords@.len() ==> (
                coords@[k].orig_seq(ndim) == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, k as nat)
                && coords@[k].clip_seq(ndim) == crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat)
                && forall|d: int| 0 <= d < ndim ==> #[trigger] coords@[k].clip_seq(ndim)[d] >= 1
                    && (coords@[k].orig_seq(ndim)[d] as nat) + (coords@[k].clip_seq(ndim)[d] as nat) <= (shape@[d] as nat)
            ),
        decreases grid.total_tiles - grid.emitted,
    {
        let tc = crate::decoder::make_tile_coord15(origin.as_slice(), clipped.as_slice());
        coords.push(tc);
    }
    Ok(coords)
}

#[allow(clippy::too_many_arguments)]
fn encode_tile_lossless_at(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    clipped: &[usize],
    num_elems: usize,
    chosen_plan: &DimPlan,
    nodata: NodataValue,
    config: &crate::nd::EncodeConfig,
    sm_mode: u8,
    Ghost(grid_seq): Ghost<Seq<usize>>,
    Ghost(csc_seq): Ghost<Seq<usize>>,
    Ghost(si_nat): Ghost<nat>,
) -> (res: Result<(u64, Vec<u8>, Ghost<Seq<u64>>), crate::error::LpcodecError>)
    requires
        shape@.len() <= 15,
        chosen_plan.wf(shape@.len()),
        nodata.wf_for_dtype_spec(dtype),
        num_elems > 0,
        num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
        num_elems as nat == shape_suffix_prod(shape@, 0),
        data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        data@.len() <= (usize::MAX / 16) as nat,
        full_strides@.len() == shape@.len(),
        origin@.len() == shape@.len(),
        clipped@.len() == shape@.len(),
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] clipped@[d] >= 1
            && (origin@[d] as nat) + (clipped@[d] as nat) <= (shape@[d] as nat),
        origin@ == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, si_nat),
        clipped@ == crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, si_nat),
    ensures
        (data@.len() < u32::MAX as nat) ==> res.is_ok(),
        match res {
            Ok((_mode, sc_bytes, raw_g)) => {
                1 <= sc_bytes@.len() <= u32::MAX as usize
                && raw_g@.len() == shape_suffix_prod(clipped@, 0)
                && sc_bytes@.len() <= 1 + raw_g@.len() * (dtype.byte_width_spec() as nat)
                && spec_decode_one_subchunk_seq(
                    sc_bytes@,
                    clipped@,
                    chosen_plan.perm_spec(),
                    chosen_plan.groups_spec(),
                    dtype,
                    nodata,
                    default_nodata_bits_spec(dtype, nodata),
                ) == Some(raw_g@)
                && extracted_tile_ok_spec(raw_g@, data@, shape@, grid_seq, csc_seq, dtype, si_nat)
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    proof {
        crate::tile_proof::lemma_establish_tile_valid(shape@, full_strides@, origin@, clipped@, num_elems);
        lemma_shape_prod_eq_suffix_prod(clipped@);
        crate::order::lemma_suffix_prod_pos(clipped@, 0);
        crate::order::lemma_suffix_prod_mono_pointwise(clipped@, shape@, 0);
    }
    let raw = crate::tile_proof::extract_subchunk_raw_verified(
        data, dtype, shape, full_strides, origin, clipped, num_elems,
    )?;
    proof {
        let bw_n = dtype.byte_width_spec() as nat;
        let rlen = raw@.len();
        assert(rlen >= 1 && rlen <= num_elems as nat);
        assert(rlen * bw_n <= (num_elems as nat) * bw_n) by (nonlinear_arith)
            requires rlen <= num_elems as nat, bw_n >= 1;
        assert(rlen <= data@.len()) by (nonlinear_arith)
            requires rlen * bw_n <= data@.len(), bw_n >= 1;
        assert(rlen <= ((isize::MAX as usize) / 8) as nat);
        assert(usize::MAX >= 0xffff_ffffusize);
        assert(1 + rlen * bw_n <= (usize::MAX / 8) as nat);
        assert(extracted_tile_ok_spec(raw@, data@, shape@, grid_seq, csc_seq, dtype, si_nat)) by {
            reveal(extracted_tile_ok_spec);
        };
    }
    let (mode, sc_bytes) = encode_one_subchunk_lossless(
        raw.as_slice(),
        clipped,
        chosen_plan,
        dtype,
        nodata,
        config.enable_decimal_float,
        sm_mode,
        config.enable_rice,
        config.enable_slice_k,
        config.enable_sparse_bg,
    );
    if sc_bytes.len() > u32::MAX as usize {
        proof {
            assert(sc_bytes@.len() <= 1 + raw@.len() * (dtype.byte_width_spec() as nat));
            assert(raw@.len() * (dtype.byte_width_spec() as nat) <= data@.len());
            assert(data@.len() >= u32::MAX as nat);
        }
        return Err(LpcodecError::InvalidConfig("single subchunk exceeds 4 GiB limit"));
    }
    Ok((mode, sc_bytes, Ghost(raw@)))
}

#[inline]
fn sat_add_usize(a: usize, b: usize) -> usize {
    if a <= usize::MAX - b { a + b } else { usize::MAX }
}

#[inline]
fn sat_mul_usize(a: usize, b: usize) -> usize {
    match a.checked_mul(b) {
        Some(p) => p,
        None => usize::MAX,
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_extracted_tile_lossless(
    raw: &[u64],
    clipped: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    config: &crate::nd::EncodeConfig,
    sm_mode: u8,
    Ghost(data_len): Ghost<nat>,
) -> (res: Result<(u64, Vec<u8>), crate::error::LpcodecError>)
    requires
        clipped@.len() <= 15,
        plan.wf(clipped@.len()),
        nodata.wf_for_dtype_spec(dtype),
        raw@.len() >= 1,
        raw@.len() == shape_suffix_prod(clipped@, 0),
        forall|d: int| 0 <= d < clipped@.len() ==> #[trigger] clipped@[d] >= 1,
        forall|i: int| #![trigger raw@[i]] 0 <= i < raw@.len() ==>
            (raw@[i] & dtype.width_mask_spec()) == raw@[i],
        raw@.len() <= ((isize::MAX as usize) / 8) as nat,
        1 + raw@.len() * (dtype.byte_width_spec() as nat) <= (usize::MAX / 8) as nat,
        raw@.len() * (dtype.byte_width_spec() as nat) <= data_len,
    ensures
        (data_len < u32::MAX as nat) ==> res.is_ok(),
        match res {
            Ok((_mode, sc_bytes)) => {
                1 <= sc_bytes@.len() <= u32::MAX as usize
                && sc_bytes@.len() <= 1 + raw@.len() * (dtype.byte_width_spec() as nat)
                && spec_decode_one_subchunk_seq(
                    sc_bytes@,
                    clipped@,
                    plan.perm_spec(),
                    plan.groups_spec(),
                    dtype,
                    nodata,
                    default_nodata_bits_spec(dtype, nodata),
                ) == Some(raw@)
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    proof {
        lemma_shape_prod_eq_suffix_prod(clipped@);
    }
    let (mode, sc_bytes) = encode_one_subchunk_lossless(
        raw,
        clipped,
        plan,
        dtype,
        nodata,
        config.enable_decimal_float,
        sm_mode,
        config.enable_rice,
        config.enable_slice_k,
        config.enable_sparse_bg,
    );
    if sc_bytes.len() > u32::MAX as usize {
        proof {
            assert(sc_bytes@.len() <= 1 + raw@.len() * (dtype.byte_width_spec() as nat));
            assert(data_len >= u32::MAX as nat);
        }
        return Err(LpcodecError::InvalidConfig("single subchunk exceeds 4 GiB limit"));
    }
    Ok((mode, sc_bytes))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn select_plan_and_cached_tiles_lossless(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    sc_shape: &[usize],
    full_strides: &[usize],
    tile_coords: &[crate::decoder::TileCoord15],
    nodata: NodataValue,
    config: &crate::nd::EncodeConfig,
    num_elems: usize,
    sm_mode: u8,
) -> (res: Result<
    (
        DimPlan,
        Vec<Option<(u64, Vec<u8>, Ghost<Seq<u64>>)>>,
    ),
    crate::error::LpcodecError,
>)
    requires
        shape@.len() <= 15,
        sc_shape@.len() == shape@.len(),
        nodata.wf_for_dtype_spec(dtype),
        num_elems > 0,
        num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
        num_elems as nat == shape_suffix_prod(shape@, 0),
        data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        data@.len() <= (usize::MAX / 16) as nat,
        full_strides@.len() == shape@.len(),
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
        tile_coords@.len() >= 1,
        forall|k: int| #![trigger tile_coords@[k]] 0 <= k < tile_coords@.len() ==> (
            tile_coords@[k].orig_seq(shape@.len() as usize)
                == crate::tile_proof::grid_tile_origin_spec(
                    crate::tile_proof::grid_dims_spec(shape@, sc_shape@),
                    crate::tile_proof::clamped_sc_spec(shape@, sc_shape@),
                    k as nat,
                )
            && tile_coords@[k].clip_seq(shape@.len() as usize)
                == crate::tile_proof::grid_tile_clipped_spec(
                    shape@,
                    crate::tile_proof::grid_dims_spec(shape@, sc_shape@),
                    crate::tile_proof::clamped_sc_spec(shape@, sc_shape@),
                    k as nat,
                )
            && forall|d: int| 0 <= d < shape@.len() ==>
                #[trigger] tile_coords@[k].clip_seq(shape@.len() as usize)[d] >= 1
                && (tile_coords@[k].orig_seq(shape@.len() as usize)[d] as nat)
                    + (tile_coords@[k].clip_seq(shape@.len() as usize)[d] as nat)
                    <= (shape@[d] as nat)
        ),
    ensures
        (data@.len() < u32::MAX as nat
            && match config.order_strategy {
                crate::order::OrderStrategy::Fixed(p) => p.wf(shape@.len()),
                _ => true,
            }) ==> res.is_ok(),
        match res {
            Ok((chosen_plan, pre_slots)) => {
                let ndim = shape@.len() as usize;
                let grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
                let csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
                let def_nd = default_nodata_bits_spec(dtype, nodata);
                chosen_plan.wf(shape@.len())
                && pre_slots@.len() == tile_coords@.len()
                && forall|k: int| #![trigger pre_slots@[k]] 0 <= k < pre_slots@.len() ==> match pre_slots@[k] {
                    Some((_mode, sc_bytes, raw_g)) => {
                        1 <= sc_bytes@.len() <= u32::MAX as usize
                        && raw_g@.len() == shape_suffix_prod(tile_coords@[k].clip_seq(ndim), 0)
                        && sc_bytes@.len() <= 1 + raw_g@.len() * (dtype.byte_width_spec() as nat)
                        && spec_decode_one_subchunk_seq(
                            sc_bytes@,
                            tile_coords@[k].clip_seq(ndim),
                            chosen_plan.perm_spec(),
                            chosen_plan.groups_spec(),
                            dtype,
                            nodata,
                            def_nd,
                        ) == Some(raw_g@)
                        && extracted_tile_ok_spec(raw_g@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                    }
                    None => true,
                }
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    let ndim = shape.len();
    let num_subchunks = tile_coords.len();
    let ghost grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
    let ghost csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
    let ghost def_nd = default_nodata_bits_spec(dtype, nodata);

    let mut pre_slots: Vec<Option<(u64, Vec<u8>, Ghost<Seq<u64>>)>> =
        Vec::with_capacity(num_subchunks);
    let mut zi: usize = 0;
    while zi < num_subchunks
        invariant
            0 <= zi <= num_subchunks,
            pre_slots@.len() == zi,
            forall|k: int| 0 <= k < zi ==> (#[trigger] pre_slots@[k]).is_none(),
        decreases num_subchunks - zi,
    {
        pre_slots.push(None);
        zi += 1;
    }

    if let crate::order::OrderStrategy::Fixed(ref p) = config.order_strategy {
        p.validate(ndim)?;
        return Ok((p.clone_verified(), pre_slots));
    }

    let (raw_cands, raw_idxs) =
        choose_order_plan_hint(data, dtype, shape, sc_shape, nodata, config, false);
    let mut valid_plans: Vec<DimPlan> = Vec::with_capacity(raw_cands.len());
    let mut cpi: usize = 0;
    while cpi < raw_cands.len()
        invariant
            0 <= cpi <= raw_cands@.len(),
            ndim == shape@.len(),
            ndim <= 15,
            forall|p: int| 0 <= p < valid_plans@.len() ==> (#[trigger] valid_plans@[p]).wf(ndim as nat),
        decreases raw_cands@.len() - cpi,
    {
        if raw_cands[cpi].validate(ndim).is_ok() {
            valid_plans.push(raw_cands[cpi].clone_verified());
        }
        cpi += 1;
    }
    if valid_plans.len() == 0 {
        return Ok((DimPlan::identity_verified(ndim), pre_slots));
    }
    if valid_plans.len() == 1 {
        return Ok((valid_plans[0].clone_verified(), pre_slots));
    }

    let mut sample_raws: Vec<(usize, Vec<u64>)> = Vec::with_capacity(raw_idxs.len());
    let mut sample_elems: usize = 0;
    let mut rii: usize = 0;
    while rii < raw_idxs.len()
        invariant
            0 <= rii <= raw_idxs@.len(),
            ndim == shape@.len(),
            ndim <= 15,
            num_subchunks == tile_coords@.len(),
            num_elems > 0,
            num_elems as nat == shape_prod_spec(shape@, ndim as int),
            num_elems as nat == shape_suffix_prod(shape@, 0),
            data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
            data@.len() <= (usize::MAX / 16) as nat,
            full_strides@.len() == ndim,
            forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
            forall|k: int| #![trigger tile_coords@[k]] 0 <= k < num_subchunks ==> (
                tile_coords@[k].orig_seq(ndim) == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, k as nat)
                && tile_coords@[k].clip_seq(ndim) == crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat)
                && forall|d: int| 0 <= d < ndim ==> #[trigger] tile_coords@[k].clip_seq(ndim)[d] >= 1
                    && (tile_coords@[k].orig_seq(ndim)[d] as nat) + (tile_coords@[k].clip_seq(ndim)[d] as nat) <= (shape@[d] as nat)
            ),
            forall|s: int| #![trigger sample_raws@[s]] 0 <= s < sample_raws@.len() ==> ({
                let k = sample_raws@[s].0;
                let ref r = sample_raws@[s].1;
                k < num_subchunks
                && r@.len() >= 1
                && r@.len() == shape_suffix_prod(tile_coords@[k as int].clip_seq(ndim), 0)
                && (forall|i: int| #![trigger r@[i]] 0 <= i < r@.len() ==>
                    (r@[i] & dtype.width_mask_spec()) == r@[i])
                && r@.len() <= ((isize::MAX as usize) / 8) as nat
                && 1 + r@.len() * (dtype.byte_width_spec() as nat) <= (usize::MAX / 8) as nat
                && r@.len() * (dtype.byte_width_spec() as nat) <= data@.len()
                && extracted_tile_ok_spec(r@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
            }),
        decreases raw_idxs@.len() - rii,
    {
        let k = raw_idxs[rii];
        if k < num_subchunks {
            let os = crate::decoder::orig_slice(&tile_coords[k], ndim);
            let cs = crate::decoder::clip_slice(&tile_coords[k], ndim);
            proof {
                crate::tile_proof::lemma_establish_tile_valid(shape@, full_strides@, os@, cs@, num_elems);
                lemma_shape_prod_eq_suffix_prod(cs@);
                crate::order::lemma_suffix_prod_pos(cs@, 0);
                crate::order::lemma_suffix_prod_mono_pointwise(cs@, shape@, 0);
            }
            let raw_k = crate::tile_proof::extract_subchunk_raw_verified(
                data, dtype, shape, full_strides, os, cs, num_elems,
            )?;
            proof {
                let bw_n = dtype.byte_width_spec() as nat;
                let rlen = raw_k@.len();
                assert(rlen >= 1 && rlen <= num_elems as nat);
                assert(rlen * bw_n <= (num_elems as nat) * bw_n) by (nonlinear_arith)
                    requires rlen <= num_elems as nat, bw_n >= 1;
                assert(rlen <= data@.len()) by (nonlinear_arith)
                    requires rlen * bw_n <= data@.len(), bw_n >= 1;
                assert(rlen <= ((isize::MAX as usize) / 8) as nat);
                assert(usize::MAX >= 0xffff_ffffusize);
                assert(1 + rlen * bw_n <= (usize::MAX / 8) as nat);
                assert(extracted_tile_ok_spec(raw_k@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)) by {
                    reveal(extracted_tile_ok_spec);
                };
            }
            sample_elems = sat_add_usize(sample_elems, raw_k.len());
            sample_raws.push((k, raw_k));
        }
        rii += 1;
    }

    let n_plans = valid_plans.len();
    let n_samp = sample_raws.len();
    if n_samp == 0 {
        return Ok((valid_plans[0].clone_verified(), pre_slots));
    }
    let total_tasks = match n_plans.checked_mul(n_samp) {
        Some(t) => t,
        None => return Ok((valid_plans[0].clone_verified(), pre_slots)),
    };
    proof {
        assert((n_plans as nat) * (n_samp as nat) == total_tasks as nat);
    }

    let trial_threads =
        crate::par::effective_threads(config.num_threads, sat_mul_usize(sample_elems, n_plans));
    let vp_ref = valid_plans.as_slice();
    let sr_ref = sample_raws.as_slice();
    let ghost data_len_nat = data@.len();

    let trial_slots: Vec<Option<Result<(u64, Vec<u8>), LpcodecError>>> =
        if trial_threads > 1 && total_tasks > 1 {
            crate::par::run(
                total_tasks,
                trial_threads,
                &|ti: usize| -> (r: Result<(u64, Vec<u8>), LpcodecError>)
                    requires
                        ti < total_tasks,
                    ensures
                        (data_len_nat < u32::MAX as nat) ==> r.is_ok(),
                        match r {
                            Ok((_mode, sc_bytes)) => {
                                let pi: int = (ti / n_samp) as int;
                                let si: int = (ti % n_samp) as int;
                                let k: int = sr_ref@[si].0 as int;
                                0 <= pi < vp_ref@.len()
                                && 0 <= si < sr_ref@.len()
                                && 1 <= sc_bytes@.len() <= u32::MAX as usize
                                && sc_bytes@.len() <= 1 + sr_ref@[si].1@.len() * (dtype.byte_width_spec() as nat)
                                && spec_decode_one_subchunk_seq(
                                    sc_bytes@,
                                    tile_coords@[k].clip_seq(ndim),
                                    vp_ref@[pi].perm_spec(),
                                    vp_ref@[pi].groups_spec(),
                                    dtype,
                                    nodata,
                                    def_nd,
                                ) == Some(sr_ref@[si].1@)
                            }
                            Err(_) => true,
                        },
                {
                    let pi = ti / n_samp;
                    let si = ti % n_samp;
                    proof {
                        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(ti as int, n_samp as int);
                        assert(pi < n_plans) by (nonlinear_arith)
                            requires
                                ti < total_tasks,
                                total_tasks == n_plans * n_samp,
                                n_samp >= 1,
                                ti as int == (n_samp as int) * (pi as int) + (si as int),
                                0 <= si < n_samp;
                    }
                    let k = sr_ref[si].0;
                    let cs = crate::decoder::clip_slice(&tile_coords[k], ndim);
                    encode_extracted_tile_lossless(
                        sr_ref[si].1.as_slice(),
                        cs,
                        &vp_ref[pi],
                        dtype,
                        nodata,
                        config,
                        sm_mode,
                        Ghost(data_len_nat),
                    )
                },
            )
        } else {
            let mut empty_ts: Vec<Option<Result<(u64, Vec<u8>), LpcodecError>>> =
                Vec::with_capacity(total_tasks);
            let mut eti: usize = 0;
            while eti < total_tasks
                invariant
                    0 <= eti <= total_tasks,
                    empty_ts@.len() == eti,
                    forall|j: int| 0 <= j < eti ==> (#[trigger] empty_ts@[j]).is_none(),
                decreases total_tasks - eti,
            {
                empty_ts.push(None);
                eti += 1;
            }
            empty_ts
        };

    let mut rev_ts = crate::decoder::reverse_vec(trial_slots);
    let mut best_pi: usize = 0;
    let mut best_bytes: usize = usize::MAX;
    let mut has_best: bool = false;
    let mut best_tiles: Vec<(usize, u64, Vec<u8>, Ghost<Seq<u64>>)> = Vec::new();

    let mut pi: usize = 0;
    while pi < n_plans
        invariant
            0 <= pi <= n_plans,
            n_plans == valid_plans@.len(),
            n_plans >= 2,
            n_samp == sample_raws@.len(),
            n_samp >= 1,
            total_tasks as nat == (n_plans as nat) * (n_samp as nat),
            rev_ts@.len() as nat == ((n_plans - pi) as nat) * (n_samp as nat),
            best_pi < n_plans,
            ndim == shape@.len(),
            ndim <= 15,
            num_subchunks == tile_coords@.len(),
            nodata.wf_for_dtype_spec(dtype),
            data_len_nat == data@.len(),
            def_nd == default_nodata_bits_spec(dtype, nodata),
            forall|p: int| 0 <= p < n_plans ==> (#[trigger] valid_plans@[p]).wf(ndim as nat),
            forall|k: int| #![trigger tile_coords@[k]] 0 <= k < num_subchunks ==> (
                tile_coords@[k].orig_seq(ndim) == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, k as nat)
                && tile_coords@[k].clip_seq(ndim) == crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat)
                && forall|d: int| 0 <= d < ndim ==> #[trigger] tile_coords@[k].clip_seq(ndim)[d] >= 1
            ),
            forall|s: int| #![trigger sample_raws@[s]] 0 <= s < n_samp ==> ({
                let k = sample_raws@[s].0;
                let ref r = sample_raws@[s].1;
                k < num_subchunks
                && r@.len() >= 1
                && r@.len() == shape_suffix_prod(tile_coords@[k as int].clip_seq(ndim), 0)
                && (forall|i: int| #![trigger r@[i]] 0 <= i < r@.len() ==>
                    (r@[i] & dtype.width_mask_spec()) == r@[i])
                && r@.len() <= ((isize::MAX as usize) / 8) as nat
                && 1 + r@.len() * (dtype.byte_width_spec() as nat) <= (usize::MAX / 8) as nat
                && r@.len() * (dtype.byte_width_spec() as nat) <= data_len_nat
                && extracted_tile_ok_spec(r@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
            }),
            forall|j: int| #![trigger rev_ts@[j]] 0 <= j < rev_ts@.len() ==> ({
                let ti_idx: int = total_tasks as int - 1 - j;
                match rev_ts@[j] {
                    Some(r) => ((data_len_nat < u32::MAX as nat) ==> r.is_ok()) && match r {
                        Ok((_mode, sc_bytes)) => {
                            let p_i: int = ti_idx / (n_samp as int);
                            let s_i: int = ti_idx % (n_samp as int);
                            let k: int = sample_raws@[s_i].0 as int;
                            0 <= p_i < n_plans
                            && 0 <= s_i < n_samp
                            && 1 <= sc_bytes@.len() <= u32::MAX as usize
                            && sc_bytes@.len() <= 1 + sample_raws@[s_i].1@.len() * (dtype.byte_width_spec() as nat)
                            && spec_decode_one_subchunk_seq(
                                sc_bytes@,
                                tile_coords@[k].clip_seq(ndim),
                                valid_plans@[p_i].perm_spec(),
                                valid_plans@[p_i].groups_spec(),
                                dtype,
                                nodata,
                                def_nd,
                            ) == Some(sample_raws@[s_i].1@)
                        }
                        Err(_) => true,
                    },
                    None => true,
                }
            }),
            forall|b: int| #![trigger best_tiles@[b]] 0 <= b < best_tiles@.len() ==> ({
                let (k, _mode, sc_bytes, raw_g) = best_tiles@[b];
                k < num_subchunks
                && 1 <= sc_bytes@.len() <= u32::MAX as usize
                && raw_g@.len() == shape_suffix_prod(tile_coords@[k as int].clip_seq(ndim), 0)
                && sc_bytes@.len() <= 1 + raw_g@.len() * (dtype.byte_width_spec() as nat)
                && spec_decode_one_subchunk_seq(
                    sc_bytes@,
                    tile_coords@[k as int].clip_seq(ndim),
                    valid_plans@[best_pi as int].perm_spec(),
                    valid_plans@[best_pi as int].groups_spec(),
                    dtype,
                    nodata,
                    def_nd,
                ) == Some(raw_g@)
                && extracted_tile_ok_spec(raw_g@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
            }),
        decreases n_plans - pi,
    {
        let mut cur_bytes: usize = 0;
        let mut cur_tiles: Vec<(usize, u64, Vec<u8>, Ghost<Seq<u64>>)> = Vec::with_capacity(n_samp);
        let mut si: usize = 0;
        proof {
            assert(((n_plans - pi) as nat) * (n_samp as nat)
                == ((n_plans - pi - 1) as nat) * (n_samp as nat) + (n_samp as nat))
                by (nonlinear_arith)
                requires pi < n_plans;
        }
        while si < n_samp
            invariant
                0 <= si <= n_samp,
                0 <= pi < n_plans,
                n_plans == valid_plans@.len(),
                n_samp == sample_raws@.len(),
                n_samp >= 1,
                total_tasks as nat == (n_plans as nat) * (n_samp as nat),
                rev_ts@.len() as nat == ((n_plans - pi - 1) as nat) * (n_samp as nat) + ((n_samp - si) as nat),
                cur_tiles@.len() == si,
                ndim == shape@.len(),
                ndim <= 15,
                num_subchunks == tile_coords@.len(),
                nodata.wf_for_dtype_spec(dtype),
                data_len_nat == data@.len(),
                def_nd == default_nodata_bits_spec(dtype, nodata),
                valid_plans@[pi as int].wf(ndim as nat),
                forall|k: int| #![trigger tile_coords@[k]] 0 <= k < num_subchunks ==> (
                    tile_coords@[k].orig_seq(ndim) == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, k as nat)
                    && tile_coords@[k].clip_seq(ndim) == crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat)
                    && forall|d: int| 0 <= d < ndim ==> #[trigger] tile_coords@[k].clip_seq(ndim)[d] >= 1
                ),
                forall|s: int| #![trigger sample_raws@[s]] 0 <= s < n_samp ==> ({
                    let k = sample_raws@[s].0;
                    let ref r = sample_raws@[s].1;
                    k < num_subchunks
                    && r@.len() >= 1
                    && r@.len() == shape_suffix_prod(tile_coords@[k as int].clip_seq(ndim), 0)
                    && (forall|i: int| #![trigger r@[i]] 0 <= i < r@.len() ==>
                        (r@[i] & dtype.width_mask_spec()) == r@[i])
                    && r@.len() <= ((isize::MAX as usize) / 8) as nat
                    && 1 + r@.len() * (dtype.byte_width_spec() as nat) <= (usize::MAX / 8) as nat
                    && r@.len() * (dtype.byte_width_spec() as nat) <= data_len_nat
                    && extracted_tile_ok_spec(r@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                }),
                forall|j: int| #![trigger rev_ts@[j]] 0 <= j < rev_ts@.len() ==> ({
                    let ti_idx: int = total_tasks as int - 1 - j;
                    match rev_ts@[j] {
                        Some(r) => ((data_len_nat < u32::MAX as nat) ==> r.is_ok()) && match r {
                            Ok((_mode, sc_bytes)) => {
                                let p_i: int = ti_idx / (n_samp as int);
                                let s_i: int = ti_idx % (n_samp as int);
                                let k: int = sample_raws@[s_i].0 as int;
                                0 <= p_i < n_plans
                                && 0 <= s_i < n_samp
                                && 1 <= sc_bytes@.len() <= u32::MAX as usize
                                && sc_bytes@.len() <= 1 + sample_raws@[s_i].1@.len() * (dtype.byte_width_spec() as nat)
                                && spec_decode_one_subchunk_seq(
                                    sc_bytes@,
                                    tile_coords@[k].clip_seq(ndim),
                                    valid_plans@[p_i].perm_spec(),
                                    valid_plans@[p_i].groups_spec(),
                                    dtype,
                                    nodata,
                                    def_nd,
                                ) == Some(sample_raws@[s_i].1@)
                            }
                            Err(_) => true,
                        },
                        None => true,
                    }
                }),
                forall|c: int| #![trigger cur_tiles@[c]] 0 <= c < cur_tiles@.len() ==> ({
                    let (k, _mode, sc_bytes, raw_g) = cur_tiles@[c];
                    k < num_subchunks
                    && 1 <= sc_bytes@.len() <= u32::MAX as usize
                    && raw_g@.len() == shape_suffix_prod(tile_coords@[k as int].clip_seq(ndim), 0)
                    && sc_bytes@.len() <= 1 + raw_g@.len() * (dtype.byte_width_spec() as nat)
                    && spec_decode_one_subchunk_seq(
                        sc_bytes@,
                        tile_coords@[k as int].clip_seq(ndim),
                        valid_plans@[pi as int].perm_spec(),
                        valid_plans@[pi as int].groups_spec(),
                        dtype,
                        nodata,
                        def_nd,
                    ) == Some(raw_g@)
                    && extracted_tile_ok_spec(raw_g@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                }),
            decreases n_samp - si,
        {
            proof {
                let top_j: int = rev_ts@.len() - 1;
                let ti_idx: int = total_tasks as int - 1 - top_j;
                let cur_len: int = rev_ts@.len() as int;
                assert(ti_idx == (pi as int) * (n_samp as int) + (si as int)) by (nonlinear_arith)
                    requires
                        total_tasks as int == (n_plans as int) * (n_samp as int),
                        cur_len == ((n_plans - pi - 1) as int) * (n_samp as int) + ((n_samp - si) as int),
                        top_j == cur_len - 1,
                        ti_idx == (total_tasks as int) - 1 - top_j,
                        pi < n_plans,
                        si < n_samp;
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                    ti_idx,
                    n_samp as int,
                    pi as int,
                    si as int,
                );
                assert(ti_idx / (n_samp as int) == pi as int);
                assert(ti_idx % (n_samp as int) == si as int);
            }
            let slot = rev_ts.pop().unwrap();
            let k = sample_raws[si].0;
            let cs = crate::decoder::clip_slice(&tile_coords[k], ndim);
            let (mode, sc_bytes) = match slot {
                Some(r) => r?,
                None => encode_extracted_tile_lossless(
                    sample_raws[si].1.as_slice(),
                    cs,
                    &valid_plans[pi],
                    dtype,
                    nodata,
                    config,
                    sm_mode,
                    Ghost(data_len_nat),
                )?,
            };
            cur_bytes = sat_add_usize(cur_bytes, sc_bytes.len());
            let ghost raw_seq = sample_raws@[si as int].1@;
            cur_tiles.push((k, mode, sc_bytes, Ghost(raw_seq)));
            si += 1;
        }

        if !has_best || cur_bytes < best_bytes {
            best_pi = pi;
            best_bytes = cur_bytes;
            best_tiles = cur_tiles;
            has_best = true;
        }
        pi += 1;
    }

    let chosen_plan = valid_plans[best_pi].clone_verified();
    let mut rev_best = crate::decoder::reverse_vec(best_tiles);
    while rev_best.len() > 0
        invariant
            pre_slots@.len() == num_subchunks,
            num_subchunks == tile_coords@.len(),
            ndim == shape@.len(),
            ndim <= 15,
            chosen_plan.wf(ndim as nat),
            chosen_plan.perm_spec() == valid_plans@[best_pi as int].perm_spec(),
            chosen_plan.groups_spec() == valid_plans@[best_pi as int].groups_spec(),
            def_nd == default_nodata_bits_spec(dtype, nodata),
            forall|b: int| #![trigger rev_best@[b]] 0 <= b < rev_best@.len() ==> ({
                let (k, _mode, sc_bytes, raw_g) = rev_best@[b];
                k < num_subchunks
                && 1 <= sc_bytes@.len() <= u32::MAX as usize
                && raw_g@.len() == shape_suffix_prod(tile_coords@[k as int].clip_seq(ndim), 0)
                && sc_bytes@.len() <= 1 + raw_g@.len() * (dtype.byte_width_spec() as nat)
                && spec_decode_one_subchunk_seq(
                    sc_bytes@,
                    tile_coords@[k as int].clip_seq(ndim),
                    chosen_plan.perm_spec(),
                    chosen_plan.groups_spec(),
                    dtype,
                    nodata,
                    def_nd,
                ) == Some(raw_g@)
                && extracted_tile_ok_spec(raw_g@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
            }),
            forall|k: int| #![trigger pre_slots@[k]] 0 <= k < num_subchunks ==> match pre_slots@[k] {
                Some((_mode, sc_bytes, raw_g)) => {
                    1 <= sc_bytes@.len() <= u32::MAX as usize
                    && raw_g@.len() == shape_suffix_prod(tile_coords@[k].clip_seq(ndim), 0)
                    && sc_bytes@.len() <= 1 + raw_g@.len() * (dtype.byte_width_spec() as nat)
                    && spec_decode_one_subchunk_seq(
                        sc_bytes@,
                        tile_coords@[k].clip_seq(ndim),
                        chosen_plan.perm_spec(),
                        chosen_plan.groups_spec(),
                        dtype,
                        nodata,
                        def_nd,
                    ) == Some(raw_g@)
                    && extracted_tile_ok_spec(raw_g@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                }
                None => true,
            },
        decreases rev_best@.len(),
    {
        let (k, mode, sc_bytes, raw_g) = rev_best.pop().unwrap();
        pre_slots.set(k, Some((mode, sc_bytes, raw_g)));
    }

    Ok((chosen_plan, pre_slots))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn encode_nonempty_subchunks_lossless(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    sc_shape: &[usize],
    nodata: NodataValue,
    config: &crate::nd::EncodeConfig,
    num_elems: usize,
) -> (res: Result<
    (
        DimPlan,
        Vec<Vec<u8>>,
        Ghost<Seq<Seq<u8>>>,
        Ghost<Seq<Seq<u64>>>,
        usize,
        usize,
        usize,
        usize,
        usize,
    ),
    crate::error::LpcodecError,
>)
    requires
        shape@.len() <= 15,
        sc_shape@.len() == shape@.len(),
        nodata.wf_for_dtype_spec(dtype),
        num_elems > 0,
        num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
        data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        data@.len() <= (usize::MAX / 16) as nat,
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] <= u32::MAX as usize,
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] sc_shape@[d] >= 1 && sc_shape@[d] <= u32::MAX as usize,
    ensures
        (data@.len() < u32::MAX as nat
            && match config.order_strategy {
                crate::order::OrderStrategy::Fixed(p) => p.wf(shape@.len()),
                _ => true,
            }) ==> res.is_ok(),
        match res {
            Ok((chosen_plan, sc_bufs, sc_seqs_g, raw_tiles_g, num_subchunks, _, _, _, _)) => {
                let grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
                let csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
                let def_nd = default_nodata_bits_spec(dtype, nodata);
                let lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
                chosen_plan.wf(shape@.len())
                && num_subchunks >= 1
                && (num_subchunks as nat) <= (num_elems as nat)
                && num_subchunks as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, shape@.len() as int)
                && num_subchunks as nat == shape_suffix_prod(grid_seq, 0)
                && sc_bufs@.len() == num_subchunks
                && sc_seqs_g@.len() == num_subchunks
                && raw_tiles_g@.len() == num_subchunks
                && crate::decoder::seq_usize_prefix_sum(lens, num_subchunks as int)
                    <= (num_subchunks as nat) + data@.len()
                && forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==> (
                    1 <= sc_bufs@[k]@.len() <= u32::MAX as usize
                    && sc_seqs_g@[k] == sc_bufs@[k]@
                    && spec_decode_one_subchunk_seq(
                        sc_seqs_g@[k],
                        crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                        chosen_plan.perm_spec(),
                        chosen_plan.groups_spec(),
                        dtype,
                        nodata,
                        def_nd,
                    ) == Some(raw_tiles_g@[k])
                )
                && forall|k: int| #![trigger raw_tiles_g@[k]] 0 <= k < raw_tiles_g@.len() ==>
                    extracted_tile_ok_spec(raw_tiles_g@[k], data@, shape@, grid_seq, csc_seq, dtype, k as nat)
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    let ndim = shape.len();
    proof {
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape@, ndim as int);
        crate::tile_proof::lemma_grid_tile_count_le_shape_prod(shape@, sc_shape@, ndim as int);
        lemma_shape_prod_eq_suffix_prod(shape@);
        crate::decoder::lemma_grid_tile_count_pos_pub(shape@, sc_shape@, ndim as int);
    }
    let _grid = crate::decoder::SubchunkGrid::new(shape, sc_shape)?;
    let full_strides = crate::order::compute_strides_checked(shape).unwrap();
    let tile_coords = collect_tile_coords_verified(shape, sc_shape)?;
    let num_subchunks = tile_coords.len();
    let ghost grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
    let ghost csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
    let ghost def_nd = default_nodata_bits_spec(dtype, nodata);
    proof {
        assert(_grid.grid@ == grid_seq && _grid.sc_shape@ == csc_seq);
        assert((num_subchunks as nat) <= (num_elems as nat));
    }

    let sm_mode: u8 = if !config.enable_sign_mag_float {
        0
    } else if matches!(config.order_strategy, crate::order::OrderStrategy::Exhaustive) {
        2
    } else {
        1
    };

    let (chosen_plan, mut pre_slots) = select_plan_and_cached_tiles_lossless(
        data,
        dtype,
        shape,
        sc_shape,
        full_strides.as_slice(),
        tile_coords.as_slice(),
        nodata,
        config,
        num_elems,
        sm_mode,
    )?;

    let mut rem_indices: Vec<usize> = Vec::with_capacity(num_subchunks);
    let mut rem_elems: usize = 0;
    let mut rki: usize = 0;
    while rki < num_subchunks
        invariant
            0 <= rki <= num_subchunks,
            num_subchunks == pre_slots@.len(),
            num_subchunks == tile_coords@.len(),
            ndim == shape@.len(),
            ndim <= 15,
            forall|r: int| 0 <= r < rem_indices@.len() ==> (#[trigger] rem_indices@[r]) < num_subchunks,
        decreases num_subchunks - rki,
    {
        if pre_slots[rki].is_none() {
            rem_indices.push(rki);
            let cs = crate::decoder::clip_slice(&tile_coords[rki], ndim);
            let mut t_elems: usize = 1;
            let mut di: usize = 0;
            while di < ndim
                invariant
                    0 <= di <= ndim,
                    cs@.len() == ndim,
                decreases ndim - di,
            {
                t_elems = sat_mul_usize(t_elems, cs[di]);
                di += 1;
            }
            rem_elems = sat_add_usize(rem_elems, t_elems);
        }
        rki += 1;
    }

    let rem_len = rem_indices.len();
    let eff_threads = crate::par::effective_threads(config.num_threads, rem_elems);
    if eff_threads > 1 && rem_len > 1 {
        let tc_ref = tile_coords.as_slice();
        let fs_ref = full_strides.as_slice();
        let ri_ref = rem_indices.as_slice();
        let plan_ref = &chosen_plan;
        let par_slots = crate::par::run(
            rem_len,
            eff_threads,
            &|ri: usize| -> (r: Result<(u64, Vec<u8>, Ghost<Seq<u64>>), LpcodecError>)
                requires
                    ri < rem_len,
                ensures
                    (data@.len() < u32::MAX as nat) ==> r.is_ok(),
                    match r {
                        Ok((_mode, sc_bytes, raw_g)) => {
                            let k: int = ri_ref@[ri as int] as int;
                            0 <= k < num_subchunks
                            && 1 <= sc_bytes@.len() <= u32::MAX as usize
                            && raw_g@.len() == shape_suffix_prod(tc_ref@[k].clip_seq(ndim), 0)
                            && sc_bytes@.len() <= 1 + raw_g@.len() * (dtype.byte_width_spec() as nat)
                            && spec_decode_one_subchunk_seq(
                                sc_bytes@,
                                tc_ref@[k].clip_seq(ndim),
                                plan_ref.perm_spec(),
                                plan_ref.groups_spec(),
                                dtype,
                                nodata,
                                def_nd,
                            ) == Some(raw_g@)
                            && extracted_tile_ok_spec(raw_g@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                        }
                        Err(_) => true,
                    },
            {
                let k = ri_ref[ri];
                let tc = &tc_ref[k];
                let os = crate::decoder::orig_slice(tc, ndim);
                let cs = crate::decoder::clip_slice(tc, ndim);
                encode_tile_lossless_at(
                    data, dtype, shape, fs_ref, os, cs,
                    num_elems, plan_ref, nodata, config, sm_mode,
                    Ghost(grid_seq), Ghost(csc_seq), Ghost(k as nat),
                )
            },
        );
        let mut rev_par = crate::decoder::reverse_vec(par_slots);
        let mut r_idx: usize = 0;
        while r_idx < rem_len
            invariant
                0 <= r_idx <= rem_len,
                rem_len == rem_indices@.len(),
                rev_par@.len() == rem_len - r_idx,
                pre_slots@.len() == num_subchunks,
                tile_coords@.len() == num_subchunks,
                ndim == shape@.len(),
                ndim <= 15,
                chosen_plan.wf(ndim as nat),
                def_nd == default_nodata_bits_spec(dtype, nodata),
                forall|r: int| 0 <= r < rem_len ==> (#[trigger] rem_indices@[r]) < num_subchunks,
                forall|j: int| #![trigger rev_par@[j]] 0 <= j < rev_par@.len() ==> ({
                    let r_i: int = rem_len as int - 1 - j;
                    let k: int = rem_indices@[r_i] as int;
                    match rev_par@[j] {
                        Some(r) => ((data@.len() < u32::MAX as nat) ==> r.is_ok()) && match r {
                            Ok((_mode, sc_bytes, raw_g)) => {
                                0 <= k < num_subchunks
                                && 1 <= sc_bytes@.len() <= u32::MAX as usize
                                && raw_g@.len() == shape_suffix_prod(tile_coords@[k].clip_seq(ndim), 0)
                                && sc_bytes@.len() <= 1 + raw_g@.len() * (dtype.byte_width_spec() as nat)
                                && spec_decode_one_subchunk_seq(
                                    sc_bytes@,
                                    tile_coords@[k].clip_seq(ndim),
                                    chosen_plan.perm_spec(),
                                    chosen_plan.groups_spec(),
                                    dtype,
                                    nodata,
                                    def_nd,
                                ) == Some(raw_g@)
                                && extracted_tile_ok_spec(raw_g@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                            }
                            Err(_) => true,
                        },
                        None => true,
                    }
                }),
                forall|k: int| #![trigger pre_slots@[k]] 0 <= k < num_subchunks ==> match pre_slots@[k] {
                    Some((_mode, sc_bytes, raw_g)) => {
                        1 <= sc_bytes@.len() <= u32::MAX as usize
                        && raw_g@.len() == shape_suffix_prod(tile_coords@[k].clip_seq(ndim), 0)
                        && sc_bytes@.len() <= 1 + raw_g@.len() * (dtype.byte_width_spec() as nat)
                        && spec_decode_one_subchunk_seq(
                            sc_bytes@,
                            tile_coords@[k].clip_seq(ndim),
                            chosen_plan.perm_spec(),
                            chosen_plan.groups_spec(),
                            dtype,
                            nodata,
                            def_nd,
                        ) == Some(raw_g@)
                        && extracted_tile_ok_spec(raw_g@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                    }
                    None => true,
                },
            decreases rem_len - r_idx,
        {
            proof {
                assert(rem_len as int - 1 - (rev_par@.len() - 1) == r_idx as int);
            }
            let slot = rev_par.pop().unwrap();
            let k = rem_indices[r_idx];
            if let Some(r) = slot {
                let triple = r?;
                pre_slots.set(k, Some(triple));
            }
            r_idx += 1;
        }
    }

    let mut sc_bufs: Vec<Vec<u8>> = Vec::with_capacity(num_subchunks);
    let ghost mut sc_seqs_acc: Seq<Seq<u8>> = Seq::empty();
    let ghost mut raw_tiles_acc: Seq<Seq<u64>> = Seq::empty();
    let mut cnt_all_nodata: usize = 0;
    let mut cnt_constant: usize = 0;
    let mut cnt_raw: usize = 0;
    let mut cnt_lp: usize = 0;

    let mut rev_slots = crate::decoder::reverse_vec(pre_slots);
    let mut si: usize = 0;
    while si < num_subchunks
        invariant
            0 <= si <= num_subchunks,
            num_subchunks >= 1,
            (num_subchunks as nat) <= (num_elems as nat),
            num_subchunks as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, ndim as int),
            num_subchunks as nat == shape_suffix_prod(grid_seq, 0),
            tile_coords@.len() == num_subchunks,
            rev_slots@.len() == num_subchunks - si,
            ndim == shape@.len(),
            ndim <= 15,
            sc_shape@.len() == ndim,
            chosen_plan.wf(ndim as nat),
            nodata.wf_for_dtype_spec(dtype),
            num_elems > 0,
            num_elems as nat == shape_prod_spec(shape@, ndim as int),
            num_elems as nat == shape_suffix_prod(shape@, 0),
            data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
            data@.len() <= (usize::MAX / 16) as nat,
            full_strides@.len() == ndim,
            forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
            grid_seq == crate::tile_proof::grid_dims_spec(shape@, sc_shape@),
            csc_seq == crate::tile_proof::clamped_sc_spec(shape@, sc_shape@),
            def_nd == default_nodata_bits_spec(dtype, nodata),
            sc_bufs@.len() == si,
            sc_seqs_acc.len() == si,
            raw_tiles_acc.len() == si,
            forall|k: int| #![trigger tile_coords@[k]] 0 <= k < num_subchunks ==> (
                tile_coords@[k].orig_seq(ndim) == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, k as nat)
                && tile_coords@[k].clip_seq(ndim) == crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat)
                && forall|d: int| 0 <= d < ndim ==> #[trigger] tile_coords@[k].clip_seq(ndim)[d] >= 1
                    && (tile_coords@[k].orig_seq(ndim)[d] as nat) + (tile_coords@[k].clip_seq(ndim)[d] as nat) <= (shape@[d] as nat)
            ),
            forall|j: int| #![trigger rev_slots@[j]] 0 <= j < rev_slots@.len() ==> ({
                let k: int = num_subchunks as int - 1 - j;
                match rev_slots@[j] {
                    Some((_mode, sc_bytes, raw_g)) => {
                        1 <= sc_bytes@.len() <= u32::MAX as usize
                        && raw_g@.len() == shape_suffix_prod(tile_coords@[k].clip_seq(ndim), 0)
                        && sc_bytes@.len() <= 1 + raw_g@.len() * (dtype.byte_width_spec() as nat)
                        && spec_decode_one_subchunk_seq(
                            sc_bytes@,
                            tile_coords@[k].clip_seq(ndim),
                            chosen_plan.perm_spec(),
                            chosen_plan.groups_spec(),
                            dtype,
                            nodata,
                            def_nd,
                        ) == Some(raw_g@)
                        && extracted_tile_ok_spec(raw_g@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                    }
                    None => true,
                }
            }),
            crate::decoder::seq_usize_prefix_sum(
                Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize),
                sc_bufs@.len() as int,
            ) <= (si as nat)
                + crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, si as nat)
                    * (dtype.byte_width_spec() as nat),
            forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==> (
                1 <= sc_bufs@[k]@.len() <= u32::MAX as usize
                && sc_seqs_acc[k] == sc_bufs@[k]@
                && spec_decode_one_subchunk_seq(
                    sc_seqs_acc[k],
                    crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                    chosen_plan.perm_spec(),
                    chosen_plan.groups_spec(),
                    dtype,
                    nodata,
                    def_nd,
                ) == Some(raw_tiles_acc[k])
            ),
            forall|k: int| #![trigger raw_tiles_acc[k]] 0 <= k < raw_tiles_acc.len() ==>
                extracted_tile_ok_spec(raw_tiles_acc[k], data@, shape@, grid_seq, csc_seq, dtype, k as nat),
        decreases num_subchunks - si,
    {
        proof {
            assert(num_subchunks as int - 1 - (rev_slots@.len() - 1) == si as int);
        }
        let tc = &tile_coords[si];
        let os = crate::decoder::orig_slice(tc, ndim);
        let cs = crate::decoder::clip_slice(tc, ndim);
        let slot = rev_slots.pop().unwrap();
        let (mode, sc_bytes, Ghost(raw_seq)) = match slot {
            Some(triple) => triple,
            None => encode_tile_lossless_at(
                data, dtype, shape, full_strides.as_slice(), os, cs,
                num_elems, &chosen_plan, nodata, config, sm_mode,
                Ghost(grid_seq), Ghost(csc_seq), Ghost(si as nat),
            )?,
        };
        let ghost sc_seq = sc_bytes@;
        let ghost pre_bufs = sc_bufs@;
        let ghost pre_seqs = sc_seqs_acc;
        let ghost pre_raws = raw_tiles_acc;
        let ghost pre_lens = Seq::new(pre_bufs.len(), |i: int| pre_bufs[i]@.len() as usize);
        sc_bufs.push(sc_bytes);
        proof {
            assert(sc_bufs@ =~= pre_bufs.push(sc_bufs@[pre_bufs.len() as int]));
            let new_lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
            assert(new_lens =~= pre_lens.push(sc_seq.len() as usize));
            lemma_prefix_sum_push_local(pre_lens, sc_seq.len() as usize);
            let bw_n = dtype.byte_width_spec() as nat;
            let t_prev = crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, si as nat);
            let t_cur = shape_suffix_prod(cs@, 0);
            assert(t_cur == raw_seq.len());
            assert((t_prev + t_cur) * bw_n == t_prev * bw_n + t_cur * bw_n) by (nonlinear_arith);
            assert(crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, (si + 1) as nat)
                == t_prev + t_cur);
            sc_seqs_acc = pre_seqs.push(sc_seq);
            raw_tiles_acc = pre_raws.push(raw_seq);
        }
        if mode == SC_MODE_ALL_NODATA {
            cnt_all_nodata = cnt_all_nodata.saturating_add(1);
        } else if mode == SC_MODE_CONSTANT {
            cnt_constant = cnt_constant.saturating_add(1);
        } else if mode == SC_MODE_RAW {
            cnt_raw = cnt_raw.saturating_add(1);
        } else if mode == SC_MODE_LP {
            cnt_lp = cnt_lp.saturating_add(1);
        }
        si += 1;
    }

    proof {
        assert forall|d: int| #![trigger shape@[d]] 0 <= d < shape@.len() implies (
            shape@[d] >= 1
            && 1 <= csc_seq[d] <= shape@[d]
            && grid_seq[d] >= 1
            && grid_seq[d] as nat == ((shape@[d] - 1) as nat) / (csc_seq[d] as nat) + 1
            && ((grid_seq[d] - 1) as nat) * (csc_seq[d] as nat) < (shape@[d] as nat)
        ) by {
            assert(_grid.full_shape@[d] == shape@[d]);
        };
        crate::tile_proof::lemma_tile_elems_sum_eq_total(shape@, grid_seq, csc_seq);
    }

    Ok((
        chosen_plan,
        sc_bufs,
        Ghost(sc_seqs_acc),
        Ghost(raw_tiles_acc),
        num_subchunks,
        cnt_all_nodata,
        cnt_constant,
        cnt_raw,
        cnt_lp,
    ))
}

proof fn lemma_prefix_sum_push_local(s: Seq<usize>, v: usize)
    ensures
        crate::decoder::seq_usize_prefix_sum(s.push(v), s.len() as int + 1)
            == crate::decoder::seq_usize_prefix_sum(s, s.len() as int) + (v as nat),
{
    lemma_prefix_sum_eq_local(s.push(v), s, s.len() as int);
}

proof fn lemma_prefix_sum_eq_local(a: Seq<usize>, b: Seq<usize>, k: int)
    requires
        0 <= k <= a.len(),
        k <= b.len(),
        forall|i: int| 0 <= i < k ==> a[i] == b[i],
    ensures
        crate::decoder::seq_usize_prefix_sum(a, k) == crate::decoder::seq_usize_prefix_sum(b, k),
    decreases k,
{
    if k > 0 {
        lemma_prefix_sum_eq_local(a, b, k - 1);
    }
}

fn validate_encode_shape_and_len(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &crate::nd::EncodeConfig,
) -> (res: Result<usize, crate::error::LpcodecError>)
    ensures
        crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config) ==> res.is_ok(),
        match res {
            Ok(num_elems) => {
                shape@.len() <= 15
                && (forall|k: int| 0 <= k < shape@.len() ==> #[trigger] shape@[k] <= u32::MAX as usize)
                && num_elems as nat == shape_prod_spec(shape@, shape@.len() as int)
                && data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat)
                && data@.len() <= (usize::MAX / 16) as nat
                && data@.len() <= isize::MAX as nat
                && (num_elems == 0 ==> data@.len() == 0)
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    let ndim = shape.len();
    if ndim > 15 {
        return Err(LpcodecError::InvalidConfig("ndim must be <= 15"));
    }
    let mut di: usize = 0;
    while di < ndim
        invariant
            0 <= di <= ndim,
            ndim == shape@.len(),
            forall|k: int| 0 <= k < di ==> #[trigger] shape@[k] <= u32::MAX as usize,
        decreases ndim - di,
    {
        if shape[di] > u32::MAX as usize {
            proof {
                let k_bad: int = di as int;
                assert(0 <= k_bad < shape@.len() && shape@[k_bad] > u32::MAX as usize);
            }
            return Err(LpcodecError::InvalidConfig("dimension exceeds u32::MAX"));
        }
        di += 1;
    }
    proof {
        if crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config) {
            let bw_n = dtype.byte_width_spec() as nat;
            let ne_n = shape_prod_spec(shape@, shape@.len() as int);
            assert(ne_n <= data@.len()) by (nonlinear_arith)
                requires data@.len() == ne_n * bw_n, bw_n >= 1;
            assert(ne_n <= usize::MAX as nat);
            assert(ne_n <= (usize::MAX as nat) / bw_n) by (nonlinear_arith)
                requires ne_n * bw_n <= (usize::MAX / 16) as nat, bw_n >= 1;
        }
    }
    let num_elems = crate::dtype::checked_num_elements(shape)?;
    let bw = dtype.byte_width();
    if num_elems > usize::MAX / bw {
        return Err(LpcodecError::InvalidConfig("byte length overflow"));
    }
    proof {
        assert((num_elems as nat) * (bw as nat) <= usize::MAX as nat) by (nonlinear_arith)
            requires bw >= 1, num_elems <= usize::MAX / bw;
    }
    let expected_bytes = num_elems * bw;
    if data.len() != expected_bytes {
        return Err(LpcodecError::ShapeMismatch {
            expected: expected_bytes,
            actual: data.len(),
        });
    }
    if data.len() > usize::MAX / 16 {
        return Err(LpcodecError::InvalidConfig(
            "input array exceeds max bit-stream capacity",
        ));
    }
    proof {
        assert(usize::MAX >= 0xffff_ffffusize);
        assert((usize::MAX / 16) <= (isize::MAX as usize));
        if num_elems == 0 {
            assert(0nat * (bw as nat) == 0nat) by (nonlinear_arith);
        }
    }
    Ok(num_elems)
}

#[allow(clippy::too_many_arguments)]
fn encode_tile_rel_dither_at(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    clipped: &[usize],
    num_elems: usize,
    chosen_plan: &DimPlan,
    nodata: NodataValue,
    keepbits: u32,
    dither_key_opt: Option<[u32; 4]>,
    sc_plan: Option<&[crate::dither::SubchunkDither]>,
    tile_idx: usize,
    config: &crate::nd::EncodeConfig,
    sm_mode: u8,
    Ghost(grid_seq): Ghost<Seq<usize>>,
    Ghost(csc_seq): Ghost<Seq<usize>>,
) -> (res: Result<(u64, Vec<u8>, Ghost<Seq<u64>>, Ghost<Seq<u64>>), crate::error::LpcodecError>)
    requires
        shape@.len() <= 15,
        dtype.is_float_spec(),
        chosen_plan.wf(shape@.len()),
        nodata.wf_for_dtype_spec(dtype),
        num_elems > 0,
        num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
        num_elems as nat == shape_suffix_prod(shape@, 0),
        data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        data@.len() <= (usize::MAX / 16) as nat,
        full_strides@.len() == shape@.len(),
        origin@.len() == shape@.len(),
        clipped@.len() == shape@.len(),
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] clipped@[d] >= 1
            && (origin@[d] as nat) + (clipped@[d] as nat) <= (shape@[d] as nat),
        origin@ == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tile_idx as nat),
        clipped@ == crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, tile_idx as nat),
    ensures
        (data@.len() < u32::MAX as nat) ==> res.is_ok(),
        match res {
            Ok((_mode, sc_bytes, orig_g, dec_g)) => {
                1 <= sc_bytes@.len() <= u32::MAX as usize
                && orig_g@.len() == shape_suffix_prod(clipped@, 0)
                && dec_g@.len() == orig_g@.len()
                && sc_bytes@.len() <= 1 + orig_g@.len() * (dtype.byte_width_spec() as nat)
                && spec_decode_one_subchunk_seq(
                    sc_bytes@,
                    clipped@,
                    chosen_plan.perm_spec(),
                    chosen_plan.groups_spec(),
                    dtype,
                    nodata,
                    default_nodata_bits_spec(dtype, nodata),
                ) == Some(dec_g@)
                && extracted_tile_ok_spec(orig_g@, data@, shape@, grid_seq, csc_seq, dtype, tile_idx as nat)
                && crate::dither::tile_float_rel_dither_integrity_spec(
                    dtype, nodata, orig_g@, dec_g@, keepbits, config.exact_special_bits,
                    dither_key_opt, sc_plan.is_none(), tile_idx as nat,
                )
                && forall|j: int| #![trigger dec_g@[j]] 0 <= j < dec_g@.len() ==>
                    crate::quant::float_rel_elem_ok(dtype, nodata, orig_g@[j], dec_g@[j], keepbits)
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    proof {
        crate::tile_proof::lemma_establish_tile_valid(shape@, full_strides@, origin@, clipped@, num_elems);
        lemma_shape_prod_eq_suffix_prod(clipped@);
        crate::order::lemma_suffix_prod_pos(clipped@, 0);
        crate::order::lemma_suffix_prod_mono_pointwise(clipped@, shape@, 0);
    }
    let raw = crate::tile_proof::extract_subchunk_raw_verified(
        data, dtype, shape, full_strides, origin, clipped, num_elems,
    )?;
    proof {
        let bw_n = dtype.byte_width_spec() as nat;
        let rlen = raw@.len();
        assert(rlen >= 1 && rlen <= num_elems as nat);
        assert(rlen * bw_n <= (num_elems as nat) * bw_n) by (nonlinear_arith)
            requires rlen <= num_elems as nat, bw_n >= 1;
        assert(rlen <= data@.len()) by (nonlinear_arith)
            requires rlen * bw_n <= data@.len(), bw_n >= 1;
        assert(rlen <= ((isize::MAX as usize) / 8) as nat);
        assert(1 + rlen * bw_n <= (usize::MAX / 8) as nat);
        assert(extracted_tile_ok_spec(raw@, data@, shape@, grid_seq, csc_seq, dtype, tile_idx as nat)) by {
            reveal(extracted_tile_ok_spec);
        };
    }
    let tile_dither = crate::dither::resolve_tile_dither(dither_key_opt, sc_plan, tile_idx);
    let (mode, sc_bytes, Ghost(dec_tile)) = match tile_dither {
        crate::dither::SubchunkDither::LosslessPassthrough => {
            let (lm, lb) = encode_one_subchunk_lossless(
                raw.as_slice(),
                clipped,
                chosen_plan,
                dtype,
                nodata,
                config.enable_decimal_float,
                sm_mode,
                config.enable_rice,
                config.enable_slice_k,
                config.enable_sparse_bg,
            );
            proof {
                assert forall|k: int| #![trigger raw@[k]] 0 <= k < raw@.len() implies
                    crate::quant::float_rel_elem_ok(dtype, nodata, raw@[k], raw@[k], keepbits)
                by {
                    let r0 = raw@[k];
                    if !nodata.is_nodata_raw_spec(dtype, r0)
                        && crate::quant::float_is_finite_spec(dtype, r0)
                        && !crate::quant::float_is_zero_spec(dtype, r0)
                    {
                        let s0 = crate::quant::float_sig_spec(dtype, r0);
                        assert(0nat * (vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1nat) == 0nat)
                            by (nonlinear_arith);
                        assert(0nat <= s0);
                    }
                };
            }
            (lm, lb, Ghost(raw@))
        }
        crate::dither::SubchunkDither::Key(sc_key) => {
            match crate::dither::encode_one_subchunk_float_rel_dither_verified(
                raw.as_slice(),
                clipped,
                chosen_plan,
                dtype,
                nodata,
                keepbits,
                sc_key,
                config.exact_special_bits,
                config.enable_decimal_float,
                sm_mode,
                config.enable_rice,
                config.enable_slice_k,
                config.enable_sparse_bg,
            ) {
                Some(dres) => dres,
                None => {
                    // Strictly lossless fallback (`dec_tile == raw@` — zero quantization error,
                    // zero error autocorrelation, never undithered `bitround_raw`!).
                    let (lm, lb) = encode_one_subchunk_lossless(
                        raw.as_slice(),
                        clipped,
                        chosen_plan,
                        dtype,
                        nodata,
                        config.enable_decimal_float,
                        sm_mode,
                        config.enable_rice,
                        config.enable_slice_k,
                        config.enable_sparse_bg,
                    );
                    proof {
                        assert forall|k: int| #![trigger raw@[k]] 0 <= k < raw@.len() implies
                            crate::quant::float_rel_elem_ok(dtype, nodata, raw@[k], raw@[k], keepbits)
                        by {
                            let r0 = raw@[k];
                            if !nodata.is_nodata_raw_spec(dtype, r0)
                                && crate::quant::float_is_finite_spec(dtype, r0)
                                && !crate::quant::float_is_zero_spec(dtype, r0)
                            {
                                let s0 = crate::quant::float_sig_spec(dtype, r0);
                                assert(0nat * (vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1nat) == 0nat)
                                    by (nonlinear_arith);
                                assert(0nat <= s0);
                            }
                        };
                    }
                    (lm, lb, Ghost(raw@))
                }
            }
        }
        crate::dither::SubchunkDither::Undithered => {
            let wm = dtype.width_mask();
            let mut r_tile: Vec<u64> = Vec::with_capacity(raw.len());
            let mut ri: usize = 0;
            while ri < raw.len()
                invariant
                    0 <= ri <= raw@.len(),
                    dtype.is_float_spec(),
                    wm == dtype.width_mask_spec(),
                    r_tile@.len() == ri,
                    forall|k: int| #![trigger raw@[k]] 0 <= k < raw@.len() ==> (raw@[k] & wm) == raw@[k],
                    forall|k: int| #![trigger raw@[k]] #![trigger r_tile@[k]] 0 <= k < ri ==> (
                        (r_tile@[k] & wm) == r_tile@[k]
                        && crate::quant::float_rel_elem_ok(dtype, nodata, raw@[k], r_tile@[k], keepbits)
                    ),
                decreases raw@.len() - ri,
            {
                let r0 = raw[ri];
                let is_sp = match config.exact_special_bits {
                    Some(sb) => r0 == (sb & wm),
                    None => false,
                };
                let rv: u64 = if nodata.is_nodata_raw(dtype, r0) || is_sp {
                    r0
                } else {
                    crate::quant::bitround_raw(dtype, r0, keepbits)
                };
                let rv_m = rv & wm;
                proof {
                    assert(((rv & wm) & wm) == (rv & wm)) by (bit_vector);
                }
                let final_rv = if !nodata.is_nodata_raw(dtype, r0)
                    && !is_sp
                    && crate::quant::float_rel_bound_check_exec(dtype, r0, rv_m, keepbits)
                {
                    rv_m
                } else {
                    proof {
                        if !nodata.is_nodata_raw_spec(dtype, r0)
                            && crate::quant::float_is_finite_spec(dtype, r0)
                            && !crate::quant::float_is_zero_spec(dtype, r0)
                        {
                            let s0 = crate::quant::float_sig_spec(dtype, r0);
                            assert(0nat * (vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1nat) == 0nat)
                                by (nonlinear_arith);
                            assert(0nat <= s0);
                        }
                    }
                    r0
                };
                r_tile.push(final_rv);
                ri += 1;
            }
            let (lm, lb) = encode_one_subchunk_lossless(
                r_tile.as_slice(),
                clipped,
                chosen_plan,
                dtype,
                nodata,
                config.enable_decimal_float,
                sm_mode,
                config.enable_rice,
                config.enable_slice_k,
                config.enable_sparse_bg,
            );
            (lm, lb, Ghost(r_tile@))
        }
    };
    if sc_bytes.len() > u32::MAX as usize {
        proof {
            assert(sc_bytes@.len() <= 1 + raw@.len() * (dtype.byte_width_spec() as nat));
            assert(raw@.len() * (dtype.byte_width_spec() as nat) <= data@.len());
            assert(data@.len() >= u32::MAX as nat);
        }
        return Err(LpcodecError::InvalidConfig("single subchunk exceeds 4 GiB limit"));
    }
    Ok((mode, sc_bytes, Ghost(raw@), Ghost(dec_tile)))
}

#[cfg_attr(verus_only, verifier::rlimit(50))]
pub(crate) fn encode_array_lossless(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &crate::nd::EncodeConfig,
) -> (res: Result<(Vec<u8>, crate::nd::EncodeStats), crate::error::LpcodecError>)
    ensures
        crate::nd::valid_lossless_encode_input(data@, dtype, shape@, *config) ==> res.is_ok(),
        match res {
            Ok((encoded, stats)) => {
                shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                && ({
                    let num_elems = shape_prod_spec(shape@, shape@.len() as int) as usize;
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && crate::decoder::spec_decode_array(encoded@, num_elems)
                        == Some((dtype, shape@, data@))
                    && forall|max_elems: usize|
                        #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                        max_elems >= num_elems ==>
                            crate::decoder::spec_decode_array(encoded@, max_elems)
                                == Some((dtype, shape@, data@))
                })
            }
            Err(_) => true,
        },
{
    let ndim = shape.len();
    let num_elems = validate_encode_shape_and_len(data, dtype, shape, config)?;
    let nodata = config.nodata.normalize_for_dtype(dtype);
    let sc_shape = choose_sc_shape_verified(data, dtype, shape, nodata, num_elems, config)?;

    if num_elems == 0 {
        let empty_plan: DimPlan = match &config.order_strategy {
            crate::order::OrderStrategy::Fixed(p) => {
                p.validate(ndim)?;
                p.clone_verified()
            }
            _ => DimPlan::identity_verified(ndim),
        };
        let empty_bufs: Vec<Vec<u8>> = Vec::new();
        proof { assert(empty_bufs@.len() == 0); }
        let sc_stats = clone_usize_slice_exec(sc_shape.as_slice());
        let plan_stats = empty_plan.clone_verified();
        let out = crate::framing_proof::assemble_chunk_frame(
            dtype,
            shape,
            sc_shape.as_slice(),
            nodata,
            &empty_plan,
            empty_bufs.as_slice(),
        )?;
        proof {
            lemma_empty_chunk_decodes(out@, data@, dtype, shape@);
        }
        return Ok((
            out,
            crate::nd::EncodeStats {
                chosen_plan: plan_stats,
                subchunk_shape: sc_stats,
                num_subchunks: 0,
                mode_all_nodata: 0,
                mode_constant: 0,
                mode_raw: 0,
                mode_lp: 0,
                mode_dithered: 0,
                dither_chunk_key: None,
            },
        ));
    }

    let (
        chosen_plan,
        sc_bufs,
        Ghost(sc_seqs_acc),
        Ghost(raw_tiles_acc),
        num_subchunks,
        cnt_all_nodata,
        cnt_constant,
        cnt_raw,
        cnt_lp,
    ) = encode_nonempty_subchunks_lossless(
        data,
        dtype,
        shape,
        sc_shape.as_slice(),
        nodata,
        config,
        num_elems,
    )?;

    let sc_stats = clone_usize_slice_exec(sc_shape.as_slice());
    let plan_stats = chosen_plan.clone_verified();
    let out = crate::framing_proof::assemble_chunk_frame(
        dtype,
        shape,
        sc_shape.as_slice(),
        nodata,
        &chosen_plan,
        sc_bufs.as_slice(),
    )?;

    proof {
        let hdr = crate::decoder::parse_chunk_header_spec(out@, num_elems).unwrap();
        assert forall|k: int| #![trigger sc_seqs_acc[k]] #![trigger hdr.sc_lens[k]]
            0 <= k < hdr.sc_lens.len() implies (
                sc_seqs_acc[k].len() == hdr.sc_lens[k]
                && out@.subrange(
                    (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int),
                    (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int) + (hdr.sc_lens[k] as int),
                ) =~= sc_seqs_acc[k]
            )
        by {
            let b_k = sc_bufs@[k];
            assert(sc_seqs_acc[k] == b_k@);
        };
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape@, ndim as int);
        lemma_shape_prod_eq_suffix_prod(shape@);
        lemma_assembled_chunk_decodes(
            out@, data@, dtype, shape@, sc_shape@, nodata,
            chosen_plan.perm_spec(), chosen_plan.groups_spec(), sc_seqs_acc, raw_tiles_acc, num_elems,
        );
    }

    Ok((
        out,
        crate::nd::EncodeStats {
            chosen_plan: plan_stats,
            subchunk_shape: sc_stats,
            num_subchunks,
            mode_all_nodata: cnt_all_nodata,
            mode_constant: cnt_constant,
            mode_raw: cnt_raw,
            mode_lp: cnt_lp,
            mode_dithered: 0,
            dither_chunk_key: None,
        },
    ))
}

// =========================================================================
// 10. Verified Bounded-Error Sub-Chunk & Array Encoders (`int_step`, `Relative`, Float `Absolute`)
// =========================================================================

#[allow(clippy::too_many_arguments)]
fn map_int_step_verified(
    raw_perm: &[u64],
    eff_raw_perm: &[u64],
    nd_vec: Vec<bool>,
    valid: Vec<bool>,
    has_nodata: bool,
    bg_opt: Option<u64>,
    dtype: Dtype,
    nodata: NodataValue,
    int_step: u64,
) -> (res: (LpPreamble, Vec<i64>))
    requires
        !dtype.is_float_spec(),
        nodata.wf_for_dtype_spec(dtype),
        crate::quant::int_step_valid_for_dtype_spec(dtype, int_step),
        2u64 <= int_step && int_step <= dtype.width_mask_spec(),
        raw_perm@.len() == eff_raw_perm@.len(),
        nd_vec@.len() == raw_perm@.len(),
        valid@.len() == raw_perm@.len(),
        !has_nodata ==> forall|i: int| #![trigger nd_vec@[i]] 0 <= i < nd_vec@.len() ==> nd_vec@[i],
        check_fg_subset_spec(valid@, nd_vec@, 0),
        match bg_opt {
            Some(bg) => (
                (bg & dtype.width_mask_spec()) == bg
                && forall|j: int| #![trigger valid@[j]] 0 <= j < valid@.len() ==>
                    valid@[j] == (nd_vec@[j] && eff_raw_perm@[j] != bg)
            ),
            None => valid@ =~= nd_vec@,
        },
        forall|i: int| #![trigger raw_perm@[i]] #![trigger eff_raw_perm@[i]] #![trigger nd_vec@[i]]
            0 <= i < raw_perm@.len() ==> (
                (raw_perm@[i] & dtype.width_mask_spec()) == raw_perm@[i]
                && (eff_raw_perm@[i] & dtype.width_mask_spec()) == eff_raw_perm@[i]
                && (!nd_vec@[i] ==> (nodata.is_nodata_raw_spec(dtype, raw_perm@[i]) && eff_raw_perm@[i] == raw_perm@[i]))
                && (nd_vec@[i] ==> eff_raw_perm@[i] == crate::quant::int_quant_inverse_spec(
                    dtype,
                    crate::quant::int_quant_forward_spec(dtype, raw_perm@[i], int_step),
                    int_step,
                ))
            ),
    ensures
        mapped_subchunk_ok(
            res.0.spec_view(),
            res.1@,
            eff_raw_perm@,
            nd_vec@,
            has_nodata,
            bg_opt,
            dtype,
            nodata,
        ),
{
    let n = raw_perm.len();
    let eff_width = crate::quant::int_quant_eff_width(dtype, int_step);
    let ghost nd_seq = nd_vec@;
    let ghost valid_seq = valid@;
    let mut vals: Vec<i64> = Vec::with_capacity(n);
    let mut idx: usize = 0;
    while idx < n
        invariant
            0 <= idx <= n,
            n == raw_perm@.len(),
            eff_raw_perm@.len() == n,
            nd_vec@.len() == n,
            valid@.len() == n,
            !dtype.is_float_spec(),
            crate::quant::int_step_valid_for_dtype_spec(dtype, int_step),
            2u64 <= int_step && int_step <= dtype.width_mask_spec(),
            eff_width == crate::quant::int_quant_eff_width_spec(dtype, int_step),
            1 <= eff_width <= dtype.bit_width_spec(),
            vals@.len() == idx,
            forall|i: int| #![trigger raw_perm@[i]] 0 <= i < n ==> (raw_perm@[i] & dtype.width_mask_spec()) == raw_perm@[i],
            forall|k: int| #![trigger vals@[k]] 0 <= k < idx && valid@[k] ==> (
                in_signed_width(vals@[k], eff_width)
                && vals@[k] == crate::quant::int_quant_forward_spec(dtype, raw_perm@[k], int_step)
            ),
        decreases n - idx,
    {
        if valid[idx] {
            let r = raw_perm[idx];
            let q = crate::quant::int_quant_forward(dtype, r, int_step);
            proof {
                crate::quant::lemma_int_quant_props(dtype, r, int_step);
            }
            vals.push(q);
        } else {
            vals.push(0);
        }
        idx += 1;
    }
    let pre = LpPreamble {
        has_nodata,
        nodata_valid: nd_vec,
        bg_raw: bg_opt,
        valid,
        eff_width,
        float_meta: None,
        int_step,
        nan_payloads: Vec::new(),
        ulp_errs: Vec::new(),
        float_signs: Vec::new(),
    };
    proof {
        reveal(mapped_subchunk_ok);
        let ps = pre.spec_view();
        assert(ps.valid == valid_seq && ps.nodata_valid == nd_seq);
        assert forall|rec_vals: Seq<i64>|
            #![trigger reconstruct_lp_elements_spec(ps, rec_vals, dtype, nodata)]
            eq_on_valid(rec_vals, vals@, ps.valid)
        implies reconstruct_lp_elements_spec(ps, rec_vals, dtype, nodata) == Some(eff_raw_perm@)
        by {
            reveal(eq_on_valid);
            reveal(reconstruct_lp_elements_spec);
            assert(rec_vals.len() == n);
            let nodata_bits: u64 = match nodata {
                NodataValue::Bits(b) => b,
                _ => 0u64,
            };
            let bg_fill: u64 = match ps.bg_raw {
                Some(b) => b,
                None => nodata_bits,
            };
            let out_seq = Seq::new(n as nat, |k: int| {
                if !ps.nodata_valid[k] {
                    nodata_bits
                } else if !ps.valid[k] {
                    bg_fill
                } else {
                    crate::quant::int_quant_inverse_spec(dtype, rec_vals[k], ps.int_step)
                }
            });
            assert forall|k: int| #![trigger out_seq[k]] 0 <= k < n implies out_seq[k] == eff_raw_perm@[k] by {
                if !ps.nodata_valid[k] {
                    assert(has_nodata);
                    assert(nodata.is_nodata_raw_spec(dtype, raw_perm@[k]));
                    assert(eff_raw_perm@[k] == raw_perm@[k]);
                } else if !ps.valid[k] {
                    assert(ps.bg_raw.is_some());
                } else {
                    let rvk = rec_vals[k];
                    assert(rvk == vals@[k]);
                }
            };
            assert(out_seq =~= eff_raw_perm@);
        };
    }
    (pre, vals)
}

#[allow(clippy::too_many_arguments)]
fn encode_subchunk_int_step_lp_candidate(
    eff_raw_orig: &[u64],
    raw_perm: &[u64],
    eff_raw_perm: &[u64],
    nodata_valid: &[bool],
    has_nodata: bool,
    bg_opt: Option<u64>,
    eff_shape: &[usize],
    sc_shape: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    int_step: u64,
    enable_rice: bool,
    enable_slice_k: bool,
    enable_sparse_bg: bool,
    raw_byte_len: usize,
) -> (res: Option<(Vec<u8>, usize)>)
    requires
        !dtype.is_float_spec(),
        crate::quant::int_step_valid_for_dtype_spec(dtype, int_step),
        2u64 <= int_step && int_step <= dtype.width_mask_spec(),
        eff_raw_orig@.len() >= 1,
        raw_perm@.len() == eff_raw_orig@.len(),
        eff_raw_perm@.len() == eff_raw_orig@.len(),
        nodata_valid@.len() == eff_raw_orig@.len(),
        plan.wf(sc_shape@.len()),
        forall|d: int| 0 <= d < sc_shape@.len() ==> #[trigger] sc_shape@[d] >= 1,
        forall|p: int| 0 <= p < eff_shape@.len() ==> #[trigger] eff_shape@[p] >= 1,
        effective_shape_checked_spec(*plan, sc_shape@) == Some(eff_shape@),
        shape_suffix_prod(eff_shape@, 0) == eff_raw_orig@.len(),
        eff_raw_orig@.len() == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
        eff_raw_orig@.len() <= ((isize::MAX as usize) / 8) as nat,
        eff_raw_perm@ =~= permute_u64_spec(eff_raw_orig@, sc_shape@, plan.perm@),
        nodata.wf_for_dtype_spec(dtype),
        raw_byte_len == 1 + eff_raw_orig@.len() * dtype.byte_width_spec(),
        raw_byte_len <= usize::MAX / 8,
        !has_nodata ==> forall|i: int| #![trigger nodata_valid@[i]] 0 <= i < nodata_valid@.len() ==> nodata_valid@[i],
        match bg_opt {
            Some(bg) => (bg & dtype.width_mask_spec()) == bg,
            None => true,
        },
        forall|i: int| #![trigger raw_perm@[i]] #![trigger eff_raw_perm@[i]] #![trigger nodata_valid@[i]]
            0 <= i < raw_perm@.len() ==> (
                (raw_perm@[i] & dtype.width_mask_spec()) == raw_perm@[i]
                && (eff_raw_perm@[i] & dtype.width_mask_spec()) == eff_raw_perm@[i]
                && (!nodata_valid@[i] ==> (nodata.is_nodata_raw_spec(dtype, raw_perm@[i]) && eff_raw_perm@[i] == raw_perm@[i]))
                && (nodata_valid@[i] ==> eff_raw_perm@[i] == crate::quant::int_quant_inverse_spec(
                    dtype,
                    crate::quant::int_quant_forward_spec(dtype, raw_perm@[i], int_step),
                    int_step,
                ))
            ),
    ensures
        match res {
            Some((bytes, _bl)) => {
                1 <= bytes@.len() <= raw_byte_len
                && spec_decode_one_subchunk(
                    bytes@,
                    sc_shape@,
                    *plan,
                    dtype,
                    nodata,
                    default_nodata_bits_spec(dtype, nodata),
                ) == Some(eff_raw_orig@)
            }
            None => true,
        },
{
    let n = eff_raw_orig.len();
    let nd_vec = clone_bool_slice(nodata_valid);
    let valid: Vec<bool> = match bg_opt {
        Some(bg) => {
            let mut fg: Vec<bool> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    n == eff_raw_perm@.len(),
                    nodata_valid@.len() == n,
                    fg@.len() == i,
                    forall|j: int| #![trigger fg@[j]] 0 <= j < i ==>
                        fg@[j] == (nodata_valid@[j] && eff_raw_perm@[j] != bg),
                decreases n - i,
            {
                fg.push(nodata_valid[i] && eff_raw_perm[i] != bg);
                i += 1;
            }
            fg
        }
        None => clone_bool_slice(nodata_valid),
    };
    proof {
        lemma_check_fg_subset_from(valid@, nd_vec@, 0);
    }
    let (pre, vals) = map_int_step_verified(
        raw_perm,
        eff_raw_perm,
        nd_vec,
        valid,
        has_nodata,
        bg_opt,
        dtype,
        nodata,
        int_step,
    );
    encode_mapped_subchunk_lp_verified(
        pre,
        vals,
        eff_raw_orig,
        eff_raw_perm,
        nodata_valid,
        has_nodata,
        bg_opt,
        eff_shape,
        sc_shape,
        plan,
        dtype,
        nodata,
        enable_rice,
        enable_slice_k,
        enable_sparse_bg,
        raw_byte_len,
    )
}

#[cfg_attr(verus_only, verifier::rlimit(25))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_one_subchunk_int_step_verified(
    raw_orig: &[u64],
    sc_shape: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    int_step: u64,
    enable_rice: bool,
    enable_slice_k: bool,
    enable_sparse_bg: bool,
) -> (res: (u64, Vec<u8>, Ghost<Seq<u64>>))
    requires
        !dtype.is_float_spec(),
        crate::quant::int_step_valid_for_dtype_spec(dtype, int_step),
        1u64 <= int_step && int_step <= dtype.width_mask_spec(),
        raw_orig@.len() >= 1,
        plan.wf(sc_shape@.len()),
        forall|d: int| 0 <= d < sc_shape@.len() ==> #[trigger] sc_shape@[d] >= 1,
        raw_orig@.len() == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
        raw_orig@.len() <= ((isize::MAX as usize) / 8) as nat,
        1 + raw_orig@.len() * dtype.byte_width_spec() <= (usize::MAX / 8) as nat,
        nodata.wf_for_dtype_spec(dtype),
        forall|i: int| #![trigger raw_orig@[i]] 0 <= i < raw_orig@.len() ==>
            (raw_orig@[i] & dtype.width_mask_spec()) == raw_orig@[i],
    ensures
        1 <= res.1@.len() <= 1 + raw_orig@.len() * dtype.byte_width_spec(),
        res.1@.len() <= (usize::MAX / 8) as nat,
        res.2@.len() == raw_orig@.len(),
        spec_decode_one_subchunk(
            res.1@,
            sc_shape@,
            *plan,
            dtype,
            nodata,
            default_nodata_bits_spec(dtype, nodata),
        ) == Some(res.2@),
        forall|i: int| #![trigger raw_orig@[i]] #![trigger res.2@[i]] 0 <= i < raw_orig@.len() ==>
            crate::quant::int_abs_elem_ok(dtype, nodata, raw_orig@[i], res.2@[i], int_step),
{
    if int_step <= 1 {
        let (m, b) = encode_one_subchunk_lossless(
            raw_orig, sc_shape, plan, dtype, nodata, false, 0, enable_rice, enable_slice_k, enable_sparse_bg,
        );
        return (m, b, Ghost(raw_orig@));
    }
    let n = raw_orig.len();
    let bw = dtype.byte_width();
    proof {
        lemma_shape_prod_eq_suffix_prod(sc_shape@);
        assert(1 + (n as nat) * (bw as nat) <= (usize::MAX / 8) as nat);
    }
    let raw_byte_len: usize = 1 + n * bw;
    let eff_shape = plan.effective_shape_checked_wf(sc_shape).unwrap();

    // Build post-quantized original-order elements `eff_raw_orig` with proved error bound.
    let mut eff_raw_orig: Vec<u64> = Vec::with_capacity(n);
    let mut oi: usize = 0;
    while oi < n
        invariant
            0 <= oi <= n,
            n == raw_orig@.len(),
            !dtype.is_float_spec(),
            crate::quant::int_step_valid_for_dtype_spec(dtype, int_step),
            2u64 <= int_step && int_step <= dtype.width_mask_spec(),
            eff_raw_orig@.len() == oi,
            forall|k: int| #![trigger raw_orig@[k]] 0 <= k < n ==> (raw_orig@[k] & dtype.width_mask_spec()) == raw_orig@[k],
            forall|k: int| #![trigger eff_raw_orig@[k]] 0 <= k < oi ==> (
                crate::quant::int_abs_elem_ok(dtype, nodata, raw_orig@[k], eff_raw_orig@[k], int_step)
                && (nodata.is_nodata_raw_spec(dtype, raw_orig@[k]) ==> eff_raw_orig@[k] == raw_orig@[k])
                && (!nodata.is_nodata_raw_spec(dtype, raw_orig@[k]) ==> eff_raw_orig@[k]
                    == crate::quant::int_quant_inverse_spec(
                        dtype,
                        crate::quant::int_quant_forward_spec(dtype, raw_orig@[k], int_step),
                        int_step,
                    ))
            ),
        decreases n - oi,
    {
        let r = raw_orig[oi];
        let er = if nodata.is_nodata_raw(dtype, r) {
            r
        } else {
            let q = crate::quant::int_quant_forward(dtype, r, int_step);
            let rh = crate::quant::int_quant_inverse(dtype, q, int_step);
            proof {
                crate::quant::lemma_int_quant_props(dtype, r, int_step);
            }
            rh
        };
        eff_raw_orig.push(er);
        oi += 1;
    }

    let raw_perm = permute_u64_checked(raw_orig, sc_shape, plan.perm.as_slice()).unwrap();
    let eff_raw_perm = permute_u64_checked(eff_raw_orig.as_slice(), sc_shape, plan.perm.as_slice()).unwrap();
    proof {
        assert forall|j: int| #![trigger raw_perm@[j]] #![trigger eff_raw_perm@[j]] 0 <= j < n implies (
            (raw_perm@[j] & dtype.width_mask_spec()) == raw_perm@[j]
            && (eff_raw_perm@[j] & dtype.width_mask_spec()) == eff_raw_perm@[j]
            && (nodata.is_nodata_raw_spec(dtype, raw_perm@[j]) ==> eff_raw_perm@[j] == raw_perm@[j])
            && (!nodata.is_nodata_raw_spec(dtype, raw_perm@[j]) ==> eff_raw_perm@[j]
                == crate::quant::int_quant_inverse_spec(
                    dtype,
                    crate::quant::int_quant_forward_spec(dtype, raw_perm@[j], int_step),
                    int_step,
                ))
        ) by {
            crate::order::lemma_perm_to_orig_bound(sc_shape@, plan.perm@, j as nat);
            let idx_o = crate::order::perm_to_orig_flat(sc_shape@, plan.perm@, j as nat) as int;
            assert(raw_perm@[j] == raw_orig@[idx_o] && eff_raw_perm@[j] == eff_raw_orig@[idx_o]);
        };
    }

    let mut nodata_valid: Vec<bool> = Vec::with_capacity(n);
    let mut num_valid: usize = 0;
    let mut first_valid_idx: usize = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == raw_perm@.len(),
            nodata_valid@.len() == i,
            num_valid <= i,
            num_valid > 0 ==> (first_valid_idx < i && nodata_valid@[first_valid_idx as int]),
            num_valid == 0 ==> forall|k: int| #![trigger nodata_valid@[k]] 0 <= k < i ==> !nodata_valid@[k],
            num_valid == i ==> forall|k: int| #![trigger nodata_valid@[k]] 0 <= k < i ==> nodata_valid@[k],
            forall|k: int| #![trigger nodata_valid@[k]] #![trigger raw_perm@[k]] 0 <= k < i ==>
                nodata_valid@[k] == !nodata.is_nodata_raw_spec(dtype, raw_perm@[k]),
        decreases n - i,
    {
        let is_v = !nodata.is_nodata_raw(dtype, raw_perm[i]);
        nodata_valid.push(is_v);
        if is_v {
            if num_valid == 0 {
                first_valid_idx = i;
            }
            num_valid += 1;
        }
        i += 1;
    }
    let has_nodata = num_valid < n;

    // 1. ALL_NODATA shortcut.
    if num_valid == 0 {
        if let Some(bytes) = encode_subchunk_all_nodata_verified(
            eff_raw_orig.as_slice(),
            eff_raw_perm.as_slice(),
            sc_shape,
            Ghost(eff_shape@),
            plan,
            dtype,
            nodata,
            raw_byte_len,
        ) {
            return (SC_MODE_ALL_NODATA, bytes, Ghost(eff_raw_orig@));
        }
    }

    // 2. CONSTANT shortcut (fires on post-quantized values!).
    let empty_pay: Vec<u64> = Vec::new();
    if num_valid > 0 {
        let first_raw = eff_raw_perm[first_valid_idx];
        let mut is_const = true;
        let mut c_idx: usize = 0;
        while c_idx < n && is_const
            invariant
                0 <= c_idx <= n,
                n == eff_raw_perm@.len(),
                nodata_valid@.len() == n,
                is_const ==> forall|j: int| #![trigger eff_raw_perm@[j]] #![trigger nodata_valid@[j]]
                    0 <= j < c_idx && nodata_valid@[j] ==> eff_raw_perm@[j] == first_raw,
            decreases n - c_idx,
        {
            if nodata_valid[c_idx] && eff_raw_perm[c_idx] != first_raw {
                is_const = false;
            }
            c_idx += 1;
        }
        if is_const {
            if let Some(bytes) = encode_subchunk_constant_verified(
                eff_raw_orig.as_slice(),
                eff_raw_perm.as_slice(),
                nodata_valid.as_slice(),
                eff_shape.as_slice(),
                sc_shape,
                plan,
                dtype,
                nodata,
                has_nodata,
                first_raw,
                empty_pay.as_slice(),
                true,
                raw_byte_len,
            ) {
                return (SC_MODE_CONSTANT, bytes, Ghost(eff_raw_orig@));
            }
        }
    }

    // 3. LP mode with `int_step` (plus optional dominant-background pre-masked LP).
    let mut best_lp = encode_subchunk_int_step_lp_candidate(
        eff_raw_orig.as_slice(),
        raw_perm.as_slice(),
        eff_raw_perm.as_slice(),
        nodata_valid.as_slice(),
        has_nodata,
        None,
        eff_shape.as_slice(),
        sc_shape,
        plan,
        dtype,
        nodata,
        int_step,
        enable_rice,
        enable_slice_k,
        enable_sparse_bg,
        raw_byte_len,
    );

    if enable_sparse_bg {
        if let Some(bg_hint) = find_dominant_bg_hint(eff_raw_perm.as_slice(), nodata_valid.as_slice()) {
            let wm = dtype.width_mask();
            let bg = bg_hint & wm;
            proof {
                assert(((bg_hint & wm) & wm) == (bg_hint & wm)) by (bit_vector);
            }
            let bg_cand = encode_subchunk_int_step_lp_candidate(
                eff_raw_orig.as_slice(),
                raw_perm.as_slice(),
                eff_raw_perm.as_slice(),
                nodata_valid.as_slice(),
                has_nodata,
                Some(bg),
                eff_shape.as_slice(),
                sc_shape,
                plan,
                dtype,
                nodata,
                int_step,
                enable_rice,
                enable_slice_k,
                enable_sparse_bg,
                raw_byte_len,
            );
            match (&best_lp, bg_cand) {
                (None, Some(bc)) => best_lp = Some(bc),
                (Some((_, best_bl)), Some((bc_bytes, bc_bl))) => {
                    if bc_bl < *best_bl {
                        best_lp = Some((bc_bytes, bc_bl));
                    }
                }
                _ => {}
            }
        }
    }

    if let Some((lp_bytes, _)) = best_lp {
        (SC_MODE_LP, lp_bytes, Ghost(eff_raw_orig@))
    } else {
        // 4. Verified RAW fallback on original raw bits (0 error <= int_step / 2!).
        proof {
            assert((n as nat) <= ((usize::MAX - 1) as nat) / (bw as nat)) by (nonlinear_arith)
                requires bw >= 1, 1 + (n as nat) * (bw as nat) <= (usize::MAX / 8) as nat;
        }
        let raw_bytes = encode_subchunk_raw_verified(raw_orig, dtype).unwrap();
        proof {
            lemma_raw_subchunk_spec_roundtrip(
                raw_bytes@, raw_orig@, sc_shape@, eff_shape@, *plan, dtype, nodata,
            );
        }
        (SC_MODE_RAW, raw_bytes, Ghost(raw_orig@))
    }
}

/// Untrusted `f64` heuristic hint for float `Tolerance::Absolute`: returns both the undithered
/// `(scale_bits, qvals, q_width)` `DecimalScale` hint (even when `!all_ulp_zero` due to `±Inf` or
/// bright-star outliers) and, when `dither_sc_key` is `Some(sc_key)`, the `Threefry-4x32-12`
/// subtractive dither hint `(scale_sub_bits, b_bits, q_id, q_cands)`.
/// Every single element is checked inside `verus!` by pure-integer `float_abs_error_check_exec`!
#[cfg_attr(verus_only, verifier::external_body)]
fn float_abs_decimal_hint(
    raw_orig: &[u64],
    raw_perm: &[u64],
    nodata_valid: &[bool],
    dtype: Dtype,
    nodata: NodataValue,
    max_err_f64_bits: u64,
    dither_sc_key: Option<[u32; 4]>,
) -> (
    Option<(u64, Vec<i64>, u32)>,
    Option<(u64, u32, u8, Vec<i64>)>,
) {
    let max_error = f64::from_bits(max_err_f64_bits);
    let dith = match dither_sc_key {
        Some(sc_key) => {
            crate::float_map::compute_float_abs_dither_hint(raw_orig, dtype, nodata, max_error, sc_key)
        }
        None => None,
    };
    if dith.is_some() {
        return (None, dith);
    }
    let (fmeta, qvals, _nans, _ulps) = crate::float_map::float_forward_with_tolerance(
        raw_perm,
        nodata_valid,
        dtype,
        NodataValue::None,
        true,
        crate::quant::Tolerance::Absolute { max_error },
    );
    let undith = if fmeta.is_decimal_scale {
        Some((fmeta.scale_bits, qvals, fmeta.eff_width))
    } else {
        None
    };
    (undith, None)
}

#[allow(clippy::too_many_arguments)]
fn map_float_abs_decimal_verified(
    eff_raw_perm: &[u64],
    q_clean: &[i64],
    nd_vec: Vec<bool>,
    valid: Vec<bool>,
    payloads_vec: Vec<u64>,
    has_nodata: bool,
    bg_opt: Option<u64>,
    canon_flag: bool,
    dtype: Dtype,
    nodata: NodataValue,
    scale_bits: u64,
    eff_width: u32,
) -> (res: (LpPreamble, Vec<i64>))
    requires
        dtype.is_float_spec(),
        nodata.wf_for_dtype_spec(dtype),
        1 <= eff_width <= 64,
        (scale_bits & dtype.width_mask_spec()) == scale_bits,
        q_clean@.len() == eff_raw_perm@.len(),
        nd_vec@.len() == eff_raw_perm@.len(),
        valid@.len() == eff_raw_perm@.len(),
        !has_nodata ==> forall|i: int| #![trigger nd_vec@[i]] 0 <= i < nd_vec@.len() ==> nd_vec@[i],
        check_fg_subset_spec(valid@, nd_vec@, 0),
        match bg_opt {
            Some(bg) => (
                (bg & dtype.width_mask_spec()) == bg
                && forall|j: int| #![trigger valid@[j]] 0 <= j < valid@.len() ==>
                    valid@[j] == (nd_vec@[j] && eff_raw_perm@[j] != bg)
            ),
            None => valid@ =~= nd_vec@,
        },
        forall|i: int| #![trigger eff_raw_perm@[i]] #![trigger q_clean@[i]] #![trigger nd_vec@[i]]
            0 <= i < eff_raw_perm@.len() ==> (
                (eff_raw_perm@[i] & dtype.width_mask_spec()) == eff_raw_perm@[i]
                && (!nd_vec@[i] ==> nodata.is_nodata_raw_spec(dtype, eff_raw_perm@[i]))
                && (nd_vec@[i] ==> (
                    in_signed_width(q_clean@[i], eff_width)
                    && eff_raw_perm@[i] == crate::float_map::soft_ieee_mul_i64_spec(q_clean@[i], scale_bits, dtype)
                ))
            ),
        !(has_nodata && matches!(nodata, NodataValue::FloatNaN)) ==> canon_flag,
        (has_nodata && matches!(nodata, NodataValue::FloatNaN)) ==> (
            (canon_flag ==> forall|i: int| #![trigger eff_raw_perm@[i]] #![trigger nd_vec@[i]] 0 <= i < eff_raw_perm@.len() && !nd_vec@[i] ==>
                eff_raw_perm@[i] == canonical_nan_bits_spec(dtype))
            && (!canon_flag ==> (
                payloads_vec@.len() == count_false_from_spec(nd_vec@, 0)
                && (forall|i: int| #![trigger eff_raw_perm@[i]] #![trigger nd_vec@[i]] 0 <= i < eff_raw_perm@.len() && !nd_vec@[i] ==> (
                    (count_invalid_before(nd_vec@, i) as int) < payloads_vec@.len()
                    && payloads_vec@[count_invalid_before(nd_vec@, i) as int] == eff_raw_perm@[i]
                ))
            ))
        ),
        !(has_nodata && matches!(nodata, NodataValue::FloatNaN) && !canon_flag) ==> payloads_vec@.len() == 0,
        forall|k: int| #![trigger payloads_vec@[k]] 0 <= k < payloads_vec@.len() ==>
            (payloads_vec@[k] & dtype.width_mask_spec()) == payloads_vec@[k],
    ensures
        mapped_subchunk_ok(
            res.0.spec_view(),
            res.1@,
            eff_raw_perm@,
            nd_vec@,
            has_nodata,
            bg_opt,
            dtype,
            nodata,
        ),
{
    let n = eff_raw_perm.len();
    let ghost nd_seq = nd_vec@;
    let ghost valid_seq = valid@;
    let ghost pay_seq = payloads_vec@;
    let mut vals: Vec<i64> = Vec::with_capacity(n);
    let mut idx: usize = 0;
    while idx < n
        invariant
            0 <= idx <= n,
            n == eff_raw_perm@.len(),
            q_clean@.len() == n,
            nd_vec@.len() == n,
            valid@.len() == n,
            vals@.len() == idx,
            forall|k: int| 0 <= k < n && valid@[k] ==> nd_vec@[k],
            forall|k: int| #![trigger q_clean@[k]] 0 <= k < n && nd_vec@[k] ==> in_signed_width(q_clean@[k], eff_width),
            forall|k: int| #![trigger vals@[k]] 0 <= k < idx && valid@[k] ==> (
                vals@[k] == q_clean@[k]
                && in_signed_width(vals@[k], eff_width)
            ),
        decreases n - idx,
    {
        if valid[idx] {
            proof {
                assert(nd_vec@[idx as int]);
            }
            vals.push(q_clean[idx]);
        } else {
            vals.push(0);
        }
        idx += 1;
    }
    let fmeta = FloatTransformMeta {
        tz: 0,
        e_min: 0,
        eff_width,
        all_nans_canonical: canon_flag,
        is_decimal_scale: true,
        is_sign_mag: false,
        scale_bits,
        all_ulp_zero: true,
    };
    let pre = LpPreamble {
        has_nodata,
        nodata_valid: nd_vec,
        bg_raw: bg_opt,
        valid,
        eff_width,
        float_meta: Some(fmeta),
        int_step: 1u64,
        nan_payloads: payloads_vec,
        ulp_errs: Vec::new(),
        float_signs: Vec::new(),
    };
    proof {
        reveal(mapped_subchunk_ok);
        let ps = pre.spec_view();
        assert(ps.valid == valid_seq && ps.nodata_valid == nd_seq && ps.nan_payloads == pay_seq);
        assert forall|rec_vals: Seq<i64>|
            #![trigger reconstruct_lp_elements_spec(ps, rec_vals, dtype, nodata)]
            eq_on_valid(rec_vals, vals@, ps.valid)
        implies reconstruct_lp_elements_spec(ps, rec_vals, dtype, nodata) == Some(eff_raw_perm@)
        by {
            reveal(eq_on_valid);
            reveal(reconstruct_lp_elements_spec);
            assert(rec_vals.len() == n);
            match ps.bg_raw {
                Some(bg) => {
                    let fg_target = Seq::new(n as nat, |k: int| {
                        if ps.valid[k] { eff_raw_perm@[k] } else { 0u64 }
                    });
                    assert forall|k: int| #![trigger fg_target[k]] 0 <= k < n
                    implies float_inverse_at_spec(
                        rec_vals, ps.valid, dtype, NodataValue::None, fmeta, Seq::empty(), ps.ulp_errs, ps.float_signs, k,
                    ) == Some(fg_target[k]) by {
                        if ps.valid[k] {
                            assert(ps.nodata_valid[k]);
                            assert(rec_vals[k] == vals@[k]);
                        }
                    };
                    lemma_collect_float_inverse_ok(
                        rec_vals, ps.valid, dtype, NodataValue::None, fmeta, Seq::empty(), ps.ulp_errs, ps.float_signs, fg_target, 0,
                    );
                    assert(fg_target.subrange(0, n as int) =~= fg_target);
                    let def_nd = default_nodata_bits_spec(dtype, nodata);
                    let use_pay = matches!(nodata, NodataValue::FloatNaN) && !fmeta.all_nans_canonical;
                    lemma_merge_float_bg_exact(
                        Seq::empty(), eff_raw_perm@, ps.nodata_valid, ps.valid, fg_target,
                        ps.nan_payloads, use_pay, def_nd, bg, 0nat, 0int,
                    );
                }
                None => {
                    assert(ps.valid =~= ps.nodata_valid);
                    assert forall|k: int| #![trigger eff_raw_perm@[k]] 0 <= k < n
                    implies float_inverse_at_spec(
                        rec_vals, ps.valid, dtype, nodata, fmeta, ps.nan_payloads, ps.ulp_errs, ps.float_signs, k,
                    ) == Some(eff_raw_perm@[k]) by {
                        if ps.valid[k] {
                            assert(rec_vals[k] == vals@[k]);
                        } else {
                            assert(has_nodata);
                            assert(nodata.is_nodata_raw_spec(dtype, eff_raw_perm@[k]));
                        }
                    };
                    lemma_collect_float_inverse_ok(
                        rec_vals, ps.valid, dtype, nodata, fmeta, ps.nan_payloads, ps.ulp_errs, ps.float_signs, eff_raw_perm@, 0,
                    );
                    assert(eff_raw_perm@.subrange(0, n as int) =~= eff_raw_perm@);
                }
            }
        };
    }
    (pre, vals)
}

#[allow(clippy::too_many_arguments)]
fn encode_subchunk_float_abs_lp_candidate(
    eff_raw_orig: &[u64],
    eff_raw_perm: &[u64],
    q_clean: &[i64],
    nodata_valid: &[bool],
    has_nodata: bool,
    bg_opt: Option<u64>,
    nan_payloads: &[u64],
    all_nans_canonical: bool,
    eff_shape: &[usize],
    sc_shape: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    scale_bits: u64,
    eff_width: u32,
    enable_rice: bool,
    enable_slice_k: bool,
    enable_sparse_bg: bool,
    raw_byte_len: usize,
) -> (res: Option<(Vec<u8>, usize)>)
    requires
        dtype.is_float_spec(),
        1 <= eff_width <= 64,
        (scale_bits & dtype.width_mask_spec()) == scale_bits,
        eff_raw_orig@.len() >= 1,
        eff_raw_perm@.len() == eff_raw_orig@.len(),
        q_clean@.len() == eff_raw_orig@.len(),
        nodata_valid@.len() == eff_raw_orig@.len(),
        plan.wf(sc_shape@.len()),
        forall|d: int| 0 <= d < sc_shape@.len() ==> #[trigger] sc_shape@[d] >= 1,
        forall|p: int| 0 <= p < eff_shape@.len() ==> #[trigger] eff_shape@[p] >= 1,
        effective_shape_checked_spec(*plan, sc_shape@) == Some(eff_shape@),
        shape_suffix_prod(eff_shape@, 0) == eff_raw_orig@.len(),
        eff_raw_orig@.len() == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
        eff_raw_orig@.len() <= ((isize::MAX as usize) / 8) as nat,
        eff_raw_perm@ =~= permute_u64_spec(eff_raw_orig@, sc_shape@, plan.perm@),
        nodata.wf_for_dtype_spec(dtype),
        raw_byte_len == 1 + eff_raw_orig@.len() * dtype.byte_width_spec(),
        raw_byte_len <= usize::MAX / 8,
        !has_nodata ==> forall|i: int| #![trigger nodata_valid@[i]] 0 <= i < nodata_valid@.len() ==> nodata_valid@[i],
        match bg_opt {
            Some(bg) => (bg & dtype.width_mask_spec()) == bg,
            None => true,
        },
        forall|i: int| #![trigger eff_raw_perm@[i]] #![trigger nodata_valid@[i]]
            0 <= i < eff_raw_perm@.len() ==> (
                (eff_raw_perm@[i] & dtype.width_mask_spec()) == eff_raw_perm@[i]
                && (!nodata_valid@[i] ==> is_lp_masked_raw_spec(dtype, nodata, eff_raw_perm@[i]))
            ),
        (has_nodata && matches!(nodata, NodataValue::FloatNaN)) ==> (
            (all_nans_canonical ==> forall|i: int| #![trigger eff_raw_perm@[i]] #![trigger nodata_valid@[i]] 0 <= i < eff_raw_perm@.len() && !nodata_valid@[i] ==>
                eff_raw_perm@[i] == canonical_nan_bits_spec(dtype))
            && (!all_nans_canonical ==> (
                nan_payloads@.len() == count_false_from_spec(nodata_valid@, 0)
                && (forall|k: int| #![trigger nan_payloads@[k]] 0 <= k < nan_payloads@.len() ==>
                    (nan_payloads@[k] & dtype.width_mask_spec()) == nan_payloads@[k])
                && (forall|i: int| #![trigger eff_raw_perm@[i]] #![trigger nodata_valid@[i]] 0 <= i < eff_raw_perm@.len() && !nodata_valid@[i] ==> (
                    (count_invalid_before(nodata_valid@, i) as int) < nan_payloads@.len()
                    && nan_payloads@[count_invalid_before(nodata_valid@, i) as int] == eff_raw_perm@[i]
                ))
            ))
        ),
        !(has_nodata && matches!(nodata, NodataValue::FloatNaN) && !all_nans_canonical)
            ==> nan_payloads@.len() == 0,
    ensures
        match res {
            Some((bytes, _bl)) => {
                1 <= bytes@.len() <= raw_byte_len
                && spec_decode_one_subchunk(
                    bytes@,
                    sc_shape@,
                    *plan,
                    dtype,
                    nodata,
                    default_nodata_bits_spec(dtype, nodata),
                ) == Some(eff_raw_orig@)
            }
            None => true,
        },
{
    let n = eff_raw_orig.len();
    let nd_vec = clone_bool_slice(nodata_valid);
    let valid: Vec<bool> = match bg_opt {
        Some(bg) => {
            let mut fg: Vec<bool> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    n == eff_raw_perm@.len(),
                    nodata_valid@.len() == n,
                    fg@.len() == i,
                    forall|j: int| #![trigger fg@[j]] 0 <= j < i ==>
                        fg@[j] == (nodata_valid@[j] && eff_raw_perm@[j] != bg),
                decreases n - i,
            {
                fg.push(nodata_valid[i] && eff_raw_perm[i] != bg);
                i += 1;
            }
            fg
        }
        None => clone_bool_slice(nodata_valid),
    };
    let mut payloads_vec: Vec<u64> = Vec::with_capacity(nan_payloads.len());
    let mut pi: usize = 0;
    while pi < nan_payloads.len()
        invariant
            0 <= pi <= nan_payloads@.len(),
            payloads_vec@.len() == pi,
            forall|k: int| #![trigger payloads_vec@[k]] 0 <= k < pi ==> payloads_vec@[k] == nan_payloads@[k],
        decreases nan_payloads@.len() - pi,
    {
        payloads_vec.push(nan_payloads[pi]);
        pi += 1;
    }
    proof {
        assert(payloads_vec@ =~= nan_payloads@);
        lemma_check_fg_subset_from(valid@, nd_vec@, 0);
    }
    let has_nan_nd = has_nodata && matches!(nodata, NodataValue::FloatNaN);
    let canon_flag = if has_nan_nd { all_nans_canonical } else { true };
    let (pre, vals) = map_float_decimal_verified(
        eff_raw_perm,
        nd_vec,
        valid,
        payloads_vec,
        has_nodata,
        bg_opt,
        canon_flag,
        dtype,
        nodata,
        scale_bits,
        q_clean,
        eff_width,
    );
    encode_mapped_subchunk_lp_verified(
        pre,
        vals,
        eff_raw_orig,
        eff_raw_perm,
        nodata_valid,
        has_nodata,
        bg_opt,
        eff_shape,
        sc_shape,
        plan,
        dtype,
        nodata,
        enable_rice,
        enable_slice_k,
        enable_sparse_bg,
        raw_byte_len,
    )
}

#[cfg_attr(verus_only, verifier::rlimit(20))]
fn collect_nan_payloads_if_needed(
    eff_raw_perm: &[u64],
    nodata_valid: &[bool],
    dtype: Dtype,
    nodata: NodataValue,
    has_nodata: bool,
) -> (res: (bool, Vec<u64>))
    requires
        nodata_valid@.len() == eff_raw_perm@.len(),
        forall|i: int| #![trigger eff_raw_perm@[i]] 0 <= i < eff_raw_perm@.len() ==>
            (eff_raw_perm@[i] & dtype.width_mask_spec()) == eff_raw_perm@[i],
    ensures
        !(has_nodata && matches!(nodata, NodataValue::FloatNaN)) ==> (res.0 && res.1@.len() == 0),
        (has_nodata && matches!(nodata, NodataValue::FloatNaN)) ==> (
            (res.0 ==> (
                res.1@.len() == 0
                && forall|i: int| #![trigger eff_raw_perm@[i]] #![trigger nodata_valid@[i]]
                    0 <= i < eff_raw_perm@.len() && !nodata_valid@[i] ==>
                        eff_raw_perm@[i] == canonical_nan_bits_spec(dtype)
            ))
            && (!res.0 ==> (
                res.1@.len() == count_false_from_spec(nodata_valid@, 0)
                && (forall|k: int| #![trigger res.1@[k]] 0 <= k < res.1@.len() ==>
                    (res.1@[k] & dtype.width_mask_spec()) == res.1@[k])
                && (forall|i: int| #![trigger eff_raw_perm@[i]] #![trigger nodata_valid@[i]]
                    0 <= i < eff_raw_perm@.len() && !nodata_valid@[i] ==> (
                        (count_invalid_before(nodata_valid@, i) as int) < res.1@.len()
                        && res.1@[count_invalid_before(nodata_valid@, i) as int] == eff_raw_perm@[i]
                    ))
            ))
        ),
{
    let n = eff_raw_perm.len();
    let need_nan_check = has_nodata && matches!(nodata, NodataValue::FloatNaN);
    let mut all_nans_canonical = true;
    let mut nan_payloads: Vec<u64> = Vec::new();
    if need_nan_check {
        let canon = canonical_nan_bits(dtype);
        let mut k: usize = 0;
        while k < n && all_nans_canonical
            invariant
                0 <= k <= n,
                n == eff_raw_perm@.len(),
                nodata_valid@.len() == n,
                canon == canonical_nan_bits_spec(dtype),
                all_nans_canonical ==> forall|m_i: int| #![trigger eff_raw_perm@[m_i]] #![trigger nodata_valid@[m_i]]
                    0 <= m_i < k && !nodata_valid@[m_i] ==> eff_raw_perm@[m_i] == canon,
            decreases n - k,
        {
            if !nodata_valid[k] && eff_raw_perm[k] != canon {
                all_nans_canonical = false;
            }
            k += 1;
        }
        if !all_nans_canonical {
            let mut m_idx: usize = 0;
            while m_idx < n
                invariant
                    0 <= m_idx <= n,
                    n == eff_raw_perm@.len(),
                    nodata_valid@.len() == n,
                    nan_payloads@.len() == count_invalid_before(nodata_valid@, m_idx as int),
                    forall|m_i: int| #![trigger eff_raw_perm@[m_i]] 0 <= m_i < n ==>
                        (eff_raw_perm@[m_i] & dtype.width_mask_spec()) == eff_raw_perm@[m_i],
                    forall|q_i: int| #![trigger nan_payloads@[q_i]] 0 <= q_i < nan_payloads@.len() ==>
                        (nan_payloads@[q_i] & dtype.width_mask_spec()) == nan_payloads@[q_i],
                    forall|m_i: int| #![trigger eff_raw_perm@[m_i]] #![trigger nodata_valid@[m_i]]
                        0 <= m_i < m_idx && !nodata_valid@[m_i] ==> (
                            (count_invalid_before(nodata_valid@, m_i) as int) < nan_payloads@.len()
                            && nan_payloads@[count_invalid_before(nodata_valid@, m_i) as int] == eff_raw_perm@[m_i]
                        ),
                decreases n - m_idx,
            {
                let ghost pre_pay = nan_payloads@;
                if !nodata_valid[m_idx] {
                    let rv = eff_raw_perm[m_idx];
                    nan_payloads.push(rv);
                    proof {
                        assert(nan_payloads@ =~= pre_pay.push(rv));
                        lemma_collect_nan_payloads_step(nodata_valid@, pre_pay, rv, m_idx as int);
                    }
                } else {
                    proof {
                        assert(count_invalid_before(nodata_valid@, (m_idx + 1) as int)
                            == count_invalid_before(nodata_valid@, m_idx as int));
                    }
                }
                m_idx += 1;
            }
            proof {
                lemma_count_invalid_eq_count_false(nodata_valid@, n as int);
                assert(count_false_from_spec(nodata_valid@, n as int) == 0);
            }
        }
    }
    (all_nans_canonical, nan_payloads)
}

#[allow(clippy::too_many_arguments)]
fn encode_float_abs_validated_subchunk(
    eff_raw_orig: &[u64],
    eff_raw_perm: &[u64],
    q_clean: &[i64],
    nodata_valid: &[bool],
    has_nodata: bool,
    first_valid_idx: usize,
    eff_shape: &[usize],
    sc_shape: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    scale_bits: u64,
    qw_hint: u32,
    enable_rice: bool,
    enable_slice_k: bool,
    enable_sparse_bg: bool,
    raw_byte_len: usize,
) -> (res: Option<(u64, Vec<u8>)>)
    requires
        dtype.is_float_spec(),
        1 <= qw_hint <= 64,
        (scale_bits & dtype.width_mask_spec()) == scale_bits,
        eff_raw_orig@.len() >= 1,
        eff_raw_perm@.len() == eff_raw_orig@.len(),
        q_clean@.len() == eff_raw_orig@.len(),
        nodata_valid@.len() == eff_raw_orig@.len(),
        first_valid_idx < eff_raw_orig@.len(),
        nodata_valid@[first_valid_idx as int],
        plan.wf(sc_shape@.len()),
        forall|d: int| 0 <= d < sc_shape@.len() ==> #[trigger] sc_shape@[d] >= 1,
        forall|p: int| 0 <= p < eff_shape@.len() ==> #[trigger] eff_shape@[p] >= 1,
        effective_shape_checked_spec(*plan, sc_shape@) == Some(eff_shape@),
        shape_suffix_prod(eff_shape@, 0) == eff_raw_orig@.len(),
        eff_raw_orig@.len() == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
        eff_raw_orig@.len() <= ((isize::MAX as usize) / 8) as nat,
        eff_raw_perm@ =~= permute_u64_spec(eff_raw_orig@, sc_shape@, plan.perm@),
        nodata.wf_for_dtype_spec(dtype),
        raw_byte_len == 1 + eff_raw_orig@.len() * dtype.byte_width_spec(),
        raw_byte_len <= usize::MAX / 8,
        !has_nodata ==> forall|i: int| #![trigger nodata_valid@[i]] 0 <= i < nodata_valid@.len() ==> nodata_valid@[i],
        forall|i: int| #![trigger eff_raw_perm@[i]] #![trigger nodata_valid@[i]]
            0 <= i < eff_raw_perm@.len() ==> (
                (eff_raw_perm@[i] & dtype.width_mask_spec()) == eff_raw_perm@[i]
                && (!nodata_valid@[i] ==> is_lp_masked_raw_spec(dtype, nodata, eff_raw_perm@[i]))
            ),
    ensures
        match res {
            Some((_mode, bytes)) => {
                1 <= bytes@.len() <= raw_byte_len
                && spec_decode_one_subchunk(
                    bytes@,
                    sc_shape@,
                    *plan,
                    dtype,
                    nodata,
                    default_nodata_bits_spec(dtype, nodata),
                ) == Some(eff_raw_orig@)
            }
            None => true,
        },
{
    let n = eff_raw_orig.len();
    let wm = dtype.width_mask();
    let (all_nans_canonical, nan_payloads) =
        collect_nan_payloads_if_needed(eff_raw_perm, nodata_valid, dtype, nodata, has_nodata);

    let first_raw = eff_raw_perm[first_valid_idx];
    let mut is_const = true;
    let mut c_idx: usize = 0;
    while c_idx < n && is_const
        invariant
            0 <= c_idx <= n,
            n == eff_raw_perm@.len(),
            nodata_valid@.len() == n,
            is_const ==> forall|m_i: int| #![trigger eff_raw_perm@[m_i]] #![trigger nodata_valid@[m_i]]
                0 <= m_i < c_idx && nodata_valid@[m_i] ==> eff_raw_perm@[m_i] == first_raw,
        decreases n - c_idx,
    {
        if nodata_valid[c_idx] && eff_raw_perm[c_idx] != first_raw {
            is_const = false;
        }
        c_idx += 1;
    }
    if is_const {
        if let Some(bytes) = encode_subchunk_constant_verified(
            eff_raw_orig,
            eff_raw_perm,
            nodata_valid,
            eff_shape,
            sc_shape,
            plan,
            dtype,
            nodata,
            has_nodata,
            first_raw,
            nan_payloads.as_slice(),
            all_nans_canonical,
            raw_byte_len,
        ) {
            return Some((SC_MODE_CONSTANT, bytes));
        }
    }

    let mut best_lp = encode_subchunk_float_abs_lp_candidate(
        eff_raw_orig,
        eff_raw_perm,
        q_clean,
        nodata_valid,
        has_nodata,
        None,
        nan_payloads.as_slice(),
        all_nans_canonical,
        eff_shape,
        sc_shape,
        plan,
        dtype,
        nodata,
        scale_bits,
        qw_hint,
        enable_rice,
        enable_slice_k,
        enable_sparse_bg,
        raw_byte_len,
    );
    if enable_sparse_bg {
        if let Some(bg_hint) = find_dominant_bg_hint(eff_raw_perm, nodata_valid) {
            let bg = bg_hint & wm;
            proof {
                assert(((bg_hint & wm) & wm) == (bg_hint & wm)) by (bit_vector);
            }
            let bg_cand = encode_subchunk_float_abs_lp_candidate(
                eff_raw_orig,
                eff_raw_perm,
                q_clean,
                nodata_valid,
                has_nodata,
                Some(bg),
                nan_payloads.as_slice(),
                all_nans_canonical,
                eff_shape,
                sc_shape,
                plan,
                dtype,
                nodata,
                scale_bits,
                qw_hint,
                enable_rice,
                enable_slice_k,
                enable_sparse_bg,
                raw_byte_len,
            );
            match (&best_lp, bg_cand) {
                (None, Some(bc)) => best_lp = Some(bc),
                (Some((_, best_bl)), Some((bc_bytes, bc_bl))) => {
                    if bc_bl < *best_bl {
                        best_lp = Some((bc_bytes, bc_bl));
                    }
                }
                _ => {}
            }
        }
    }
    match best_lp {
        Some((lp_bytes, _)) => Some((SC_MODE_LP, lp_bytes)),
        None => None,
    }
}

#[cfg_attr(verus_only, verifier::rlimit(25))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_one_subchunk_float_abs_verified(
    raw_orig: &[u64],
    sc_shape: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    max_err_f64_bits: u64,
    preserve_signed_zero: bool,
    exact_special_bits: Option<u64>,
    enable_decimal: bool,
    sign_mag_mode: u8,
    enable_rice: bool,
    enable_slice_k: bool,
    enable_sparse_bg: bool,
) -> (res: (u64, Vec<u8>, Ghost<Seq<u64>>))
    requires
        dtype.is_float_spec(),
        crate::quant::float_is_finite_spec(Dtype::F64, max_err_f64_bits),
        !crate::quant::float_sign_bit_spec(Dtype::F64, max_err_f64_bits),
        raw_orig@.len() >= 1,
        plan.wf(sc_shape@.len()),
        forall|d: int| 0 <= d < sc_shape@.len() ==> #[trigger] sc_shape@[d] >= 1,
        raw_orig@.len() == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
        raw_orig@.len() <= ((isize::MAX as usize) / 8) as nat,
        1 + raw_orig@.len() * dtype.byte_width_spec() <= (usize::MAX / 8) as nat,
        nodata.wf_for_dtype_spec(dtype),
        forall|i: int| #![trigger raw_orig@[i]] 0 <= i < raw_orig@.len() ==>
            (raw_orig@[i] & dtype.width_mask_spec()) == raw_orig@[i],
    ensures
        1 <= res.1@.len() <= 1 + raw_orig@.len() * dtype.byte_width_spec(),
        res.1@.len() <= (usize::MAX / 8) as nat,
        res.2@.len() == raw_orig@.len(),
        spec_decode_one_subchunk(
            res.1@,
            sc_shape@,
            *plan,
            dtype,
            nodata,
            default_nodata_bits_spec(dtype, nodata),
        ) == Some(res.2@),
        forall|i: int| #![trigger raw_orig@[i]] #![trigger res.2@[i]] 0 <= i < raw_orig@.len() ==>
            crate::quant::float_abs_elem_ok(dtype, nodata, raw_orig@[i], res.2@[i], max_err_f64_bits),
{
    let n = raw_orig.len();
    let bw = dtype.byte_width();
    proof {
        lemma_shape_prod_eq_suffix_prod(sc_shape@);
        assert(1 + (n as nat) * (bw as nat) <= (usize::MAX / 8) as nat);
    }
    let raw_byte_len: usize = 1 + n * bw;
    let eff_shape = plan.effective_shape_checked_wf(sc_shape).unwrap();
    let raw_perm = permute_u64_checked(raw_orig, sc_shape, plan.perm.as_slice()).unwrap();
    proof {
        assert forall|j: int| #![trigger raw_perm@[j]] 0 <= j < n implies
            (raw_perm@[j] & dtype.width_mask_spec()) == raw_perm@[j]
        by {
            crate::order::lemma_perm_to_orig_bound(sc_shape@, plan.perm@, j as nat);
            let idx_o = crate::order::perm_to_orig_flat(sc_shape@, plan.perm@, j as nat) as int;
            assert(raw_perm@[j] == raw_orig@[idx_o]);
        };
    }

    let mut nodata_valid: Vec<bool> = Vec::with_capacity(n);
    let mut num_valid: usize = 0;
    let mut first_valid_idx: usize = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == raw_perm@.len(),
            nodata_valid@.len() == i,
            num_valid <= i,
            num_valid > 0 ==> (first_valid_idx < i && nodata_valid@[first_valid_idx as int]),
            num_valid == 0 ==> forall|k: int| #![trigger nodata_valid@[k]] 0 <= k < i ==> !nodata_valid@[k],
            num_valid == i ==> forall|k: int| #![trigger nodata_valid@[k]] 0 <= k < i ==> nodata_valid@[k],
            forall|k: int| #![trigger nodata_valid@[k]] #![trigger raw_perm@[k]] 0 <= k < i ==>
                nodata_valid@[k] == !is_lp_masked_raw_spec(dtype, nodata, raw_perm@[k]),
        decreases n - i,
    {
        let is_v = !is_lp_masked_raw(dtype, nodata, raw_perm[i]);
        nodata_valid.push(is_v);
        if is_v {
            if num_valid == 0 {
                first_valid_idx = i;
            }
            num_valid += 1;
        }
        i += 1;
    }
    let has_nodata = num_valid < n;
    let wm = dtype.width_mask();
    let w = dtype.bit_width();
    let neg_zero_bits: u64 = 1u64 << (w - 1);

    // Prepare zero-canonicalized fallback slice when `!preserve_signed_zero`:
    let ll_orig_vec: Vec<u64> = if !preserve_signed_zero {
        let mut v: Vec<u64> = Vec::with_capacity(n);
        let mut zi: usize = 0;
        while zi < n
            invariant
                0 <= zi <= n,
                n == raw_orig@.len(),
                dtype.is_float_spec(),
                crate::quant::float_is_finite_spec(Dtype::F64, max_err_f64_bits),
                !crate::quant::float_sign_bit_spec(Dtype::F64, max_err_f64_bits),
                wm == dtype.width_mask_spec(),
                v@.len() == zi,
                forall|k: int| #![trigger raw_orig@[k]] 0 <= k < n ==> (raw_orig@[k] & wm) == raw_orig@[k],
                forall|k: int| #![trigger raw_orig@[k]] #![trigger v@[k]] 0 <= k < zi ==> (
                    (v@[k] & wm) == v@[k]
                    && crate::quant::float_abs_elem_ok(dtype, nodata, raw_orig@[k], v@[k], max_err_f64_bits)
                ),
            decreases n - zi,
        {
            let r = raw_orig[zi];
            let is_spec = match exact_special_bits {
                Some(sb) => r == (sb & wm),
                None => false,
            };
            let rc = if nodata.is_nodata_raw(dtype, r) || is_spec {
                proof {
                    assert(crate::quant::float_scaled_int_spec(Dtype::F64, max_err_f64_bits) >= 0);
                }
                r
            } else {
                let c0 = crate::quant::canonicalize_float_zero_raw(dtype, r);
                proof {
                    assert(crate::quant::float_scaled_int_spec(Dtype::F64, max_err_f64_bits) >= 0);
                }
                c0
            };
            v.push(rc);
            zi += 1;
        }
        v
    } else {
        proof {
            assert(crate::quant::float_scaled_int_spec(Dtype::F64, max_err_f64_bits) >= 0);
        }
        clone_u64_slice_exec(raw_orig)
    };

    // Try untrusted decimal-step hint and verify EVERY single element via pure-integer dyadic arithmetic!
    if num_valid > 0 {
        if let (Some((sb_hint, q_hint, qw_hint)), _) = float_abs_decimal_hint(
            raw_orig,
            raw_perm.as_slice(),
            nodata_valid.as_slice(),
            dtype,
            nodata,
            max_err_f64_bits,
            None,
        ) {
            if qw_hint >= 1 && qw_hint <= 64 && q_hint.len() == n {
                let scale_bits = sb_hint & wm;
                proof {
                    assert(((sb_hint & wm) & wm) == (sb_hint & wm)) by (bit_vector);
                }
                let mut q_clean: Vec<i64> = Vec::with_capacity(n);
                let mut eff_raw_perm: Vec<u64> = Vec::with_capacity(n);
                let mut j: usize = 0;
                while j < n
                    invariant
                        0 <= j <= n,
                        dtype.is_float_spec(),
                        crate::quant::float_is_finite_spec(Dtype::F64, max_err_f64_bits),
                        !crate::quant::float_sign_bit_spec(Dtype::F64, max_err_f64_bits),
                        n == raw_perm@.len(),
                        q_hint@.len() == n,
                        nodata_valid@.len() == n,
                        wm == dtype.width_mask_spec(),
                        1 <= qw_hint <= 64,
                        (scale_bits & wm) == scale_bits,
                        q_clean@.len() == j,
                        eff_raw_perm@.len() == j,
                        forall|k: int| #![trigger raw_perm@[k]] 0 <= k < n ==> (raw_perm@[k] & wm) == raw_perm@[k],
                        forall|k: int| #![trigger nodata_valid@[k]] #![trigger raw_perm@[k]] 0 <= k < n ==>
                            nodata_valid@[k] == !is_lp_masked_raw_spec(dtype, nodata, raw_perm@[k]),
                        forall|k: int| #![trigger eff_raw_perm@[k]] #![trigger raw_perm@[k]] 0 <= k < j ==> (
                            (eff_raw_perm@[k] & wm) == eff_raw_perm@[k]
                            && crate::quant::float_abs_elem_ok(dtype, nodata, raw_perm@[k], eff_raw_perm@[k], max_err_f64_bits)
                            && (!nodata_valid@[k] ==> eff_raw_perm@[k] == raw_perm@[k])
                        ),
                    decreases n - j,
                {
                    let r = raw_perm[j];
                    if nodata_valid[j] {
                        #[cfg_attr(verus_only, verifier::truncate)]
                        let q_u = q_hint[j] as u64;
                        let q = sign_extend(q_u, qw_hint);
                        let is_spec = match exact_special_bits {
                            Some(sb) => r == (sb & wm),
                            None => false,
                        };
                        let keep_neg_z = preserve_signed_zero && r == neg_zero_bits;
                        let recon = soft_ieee_mul_i64(q, scale_bits, dtype);
                        let er = if !is_spec
                            && !keep_neg_z
                            && !nodata.is_nodata_raw(dtype, r)
                            && crate::quant::float_abs_error_check_exec(
                                dtype,
                                r,
                                recon,
                                max_err_f64_bits,
                            )
                        {
                            recon
                        } else if !is_spec && !preserve_signed_zero && !nodata.is_nodata_raw(dtype, r) {
                            let c0 = crate::quant::canonicalize_float_zero_raw(dtype, r);
                            proof {
                                assert(crate::quant::float_scaled_int_spec(Dtype::F64, max_err_f64_bits) >= 0);
                            }
                            c0
                        } else {
                            proof {
                                assert(crate::quant::float_scaled_int_spec(Dtype::F64, max_err_f64_bits) >= 0);
                            }
                            r
                        };
                        q_clean.push(q);
                        eff_raw_perm.push(er);
                    } else {
                        proof {
                            assert(crate::quant::float_scaled_int_spec(Dtype::F64, max_err_f64_bits) >= 0);
                        }
                        q_clean.push(0);
                        eff_raw_perm.push(r);
                    }
                    j += 1;
                }

                let eff_raw_orig = crate::order::unpermute_u64_checked(
                    eff_raw_perm.as_slice(),
                    sc_shape,
                    plan.perm.as_slice(),
                )
                .unwrap();
                proof {
                    lemma_permute_of_unpermute_spec(eff_raw_perm@, eff_raw_orig@, sc_shape@, plan.perm@);
                    assert forall|idx_o: int| #![trigger raw_orig@[idx_o]] #![trigger eff_raw_orig@[idx_o]] 0 <= idx_o < n implies
                        crate::quant::float_abs_elem_ok(dtype, nodata, raw_orig@[idx_o], eff_raw_orig@[idx_o], max_err_f64_bits)
                    by {
                        let pj = crate::order::lemma_perm_to_orig_surjective(sc_shape@, plan.perm@, idx_o as nat) as int;
                        assert(eff_raw_orig@[idx_o] == eff_raw_perm@[pj]);
                        assert(raw_perm@[pj] == raw_orig@[idx_o]);
                    };
                }

                let best_cand = encode_float_abs_validated_subchunk(
                    eff_raw_orig.as_slice(),
                    eff_raw_perm.as_slice(),
                    q_clean.as_slice(),
                    nodata_valid.as_slice(),
                    has_nodata,
                    first_valid_idx,
                    eff_shape.as_slice(),
                    sc_shape,
                    plan,
                    dtype,
                    nodata,
                    scale_bits,
                    qw_hint,
                    enable_rice,
                    enable_slice_k,
                    enable_sparse_bg,
                    raw_byte_len,
                );

                // Never regress vs lossless (e.g. overly fine `max_error` on pre-quantized float data):
                let (ll_mode, ll_bytes) = encode_one_subchunk_lossless(
                    ll_orig_vec.as_slice(),
                    sc_shape,
                    plan,
                    dtype,
                    nodata,
                    enable_decimal,
                    sign_mag_mode,
                    enable_rice,
                    enable_slice_k,
                    enable_sparse_bg,
                );
                if let Some((b_mode, b_bytes)) = best_cand {
                    if b_bytes.len() <= ll_bytes.len() {
                        return (b_mode, b_bytes, Ghost(eff_raw_orig@));
                    }
                }
                return (ll_mode, ll_bytes, Ghost(ll_orig_vec@));
            }
        }
    }

    let (ll_mode, ll_bytes) = encode_one_subchunk_lossless(
        ll_orig_vec.as_slice(),
        sc_shape,
        plan,
        dtype,
        nodata,
        enable_decimal,
        sign_mag_mode,
        enable_rice,
        enable_slice_k,
        enable_sparse_bg,
    );
    (ll_mode, ll_bytes, Ghost(ll_orig_vec@))
}

proof fn lemma_permute_of_unpermute_spec(
    perm_vals: Seq<u64>,
    orig_vals: Seq<u64>,
    sc_shape: Seq<usize>,
    perm: Seq<usize>,
)
    requires
        crate::order::is_valid_perm(perm, sc_shape.len()),
        forall|d: int| 0 <= d < sc_shape.len() ==> sc_shape[d] >= 1,
        perm_vals.len() == shape_suffix_prod(sc_shape, 0),
        orig_vals =~= crate::order::unpermute_u64_spec(perm_vals, sc_shape, perm),
    ensures
        perm_vals =~= permute_u64_spec(orig_vals, sc_shape, perm),
{
    let n = perm_vals.len();
    assert forall|j: int| 0 <= j < n implies perm_vals[j] == permute_u64_spec(orig_vals, sc_shape, perm)[j] by {
        crate::order::lemma_perm_to_orig_bound(sc_shape, perm, j as nat);
        let oi = crate::order::perm_to_orig_flat(sc_shape, perm, j as nat);
        let j2 = crate::order::lemma_perm_to_orig_surjective(sc_shape, perm, oi);
        crate::order::lemma_perm_to_orig_injective(sc_shape, perm, j as nat, j2);
        assert(j2 == j as nat);
        assert(orig_vals[oi as int] == perm_vals[j]);
    };
}

#[cfg_attr(verus_only, verifier::rlimit(25))]
#[allow(clippy::too_many_arguments)]
proof fn lemma_assembled_bounded_chunk_decodes(
    out: Seq<u8>,
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    sc_shape: Seq<usize>,
    nodata: NodataValue,
    perm: Seq<usize>,
    groups: Seq<usize>,
    sc_seqs_acc: Seq<Seq<u8>>,
    orig_tiles_acc: Seq<Seq<u64>>,
    dec_tiles_acc: Seq<Seq<u64>>,
    num_elems: usize,
) -> (dec_bytes: Seq<u8>)
    requires
        num_elems > 0,
        num_elems as nat == shape_prod_spec(shape, shape.len() as int),
        num_elems as nat == shape_suffix_prod(shape, 0),
        data.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        data.len() <= isize::MAX as nat,
        sc_shape.len() == shape.len(),
        forall|d: int| 0 <= d < shape.len() ==> #[trigger] shape[d] >= 1,
        forall|d: int| 0 <= d < sc_shape.len() ==> #[trigger] sc_shape[d] >= 1,
        sc_seqs_acc.len() >= 1,
        sc_seqs_acc.len() == shape_suffix_prod(crate::tile_proof::grid_dims_spec(shape, sc_shape), 0),
        orig_tiles_acc.len() == sc_seqs_acc.len(),
        dec_tiles_acc.len() == sc_seqs_acc.len(),
        match crate::decoder::parse_chunk_header_spec(out, num_elems) {
            Some(hdr) => {
                hdr.dtype == dtype
                && hdr.shape == shape
                && hdr.sc_shape == sc_shape
                && hdr.nodata == nodata
                && hdr.perm == perm
                && hdr.groups == groups
                && hdr.num_elems == num_elems
                && hdr.sc_lens.len() == sc_seqs_acc.len()
                && (hdr.data_offset as nat)
                    + crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, hdr.sc_lens.len() as int)
                    <= out.len()
                && forall|k: int| #![trigger sc_seqs_acc[k]] #![trigger hdr.sc_lens[k]]
                    0 <= k < hdr.sc_lens.len() ==> (
                        sc_seqs_acc[k].len() == hdr.sc_lens[k]
                        && out.subrange(
                            (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int),
                            (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int) + (hdr.sc_lens[k] as int),
                        ) =~= sc_seqs_acc[k]
                    )
            }
            None => false,
        },
        ({
            let grid_seq = crate::tile_proof::grid_dims_spec(shape, sc_shape);
            let csc_seq = crate::tile_proof::clamped_sc_spec(shape, sc_shape);
            let def_nd = default_nodata_bits_spec(dtype, nodata);
            (forall|k: int| #![trigger sc_seqs_acc[k]] 0 <= k < sc_seqs_acc.len() ==> (
                dec_tiles_acc[k].len() == orig_tiles_acc[k].len()
                && spec_decode_one_subchunk_seq(
                    sc_seqs_acc[k],
                    crate::tile_proof::grid_tile_clipped_spec(shape, grid_seq, csc_seq, k as nat),
                    perm,
                    groups,
                    dtype,
                    nodata,
                    def_nd,
                ) == Some(dec_tiles_acc[k])
                && (forall|j: int| #![trigger dec_tiles_acc[k][j]] 0 <= j < dec_tiles_acc[k].len() ==>
                    (dec_tiles_acc[k][j] & dtype.width_mask_spec()) == dec_tiles_acc[k][j])
            ))
            && (forall|k: int| #![trigger orig_tiles_acc[k]] 0 <= k < orig_tiles_acc.len() ==>
                extracted_tile_ok_spec(orig_tiles_acc[k], data, shape, grid_seq, csc_seq, dtype, k as nat))
        }),
    ensures
        dec_bytes.len() == data.len(),
        forall|max_elems: usize|
            #![trigger crate::decoder::spec_decode_array(out, max_elems)]
            max_elems >= num_elems ==>
                crate::decoder::spec_decode_array(out, max_elems) == Some((dtype, shape, dec_bytes)),
        forall|g: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, g * (dtype.byte_width_spec() as int))]
            0 <= g < num_elems as int ==> ({
                let grid_seq = crate::tile_proof::grid_dims_spec(shape, sc_shape);
                let csc_seq = crate::tile_proof::clamped_sc_spec(shape, sc_shape);
                let tid = crate::tile_proof::elem_tile_id_spec(shape, grid_seq, csc_seq, g as nat) as int;
                let orig = crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tid as nat);
                let clip = crate::tile_proof::grid_tile_clipped_spec(shape, grid_seq, csc_seq, tid as nat);
                let loc = crate::tile_proof::tile_local_idx_spec(shape, orig, clip, g as nat) as int;
                0 <= tid < dec_tiles_acc.len()
                && 0 <= loc < dec_tiles_acc[tid].len()
                && crate::dtype::le_bytes_to_u64_spec(data, dtype, g * (dtype.byte_width_spec() as int)) == orig_tiles_acc[tid][loc]
                && crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, g * (dtype.byte_width_spec() as int)) == dec_tiles_acc[tid][loc]
            }),
{
    reveal(crate::decoder::spec_decode_array);
    let hdr = crate::decoder::parse_chunk_header_spec(out, num_elems).unwrap();
    let grid_seq = crate::tile_proof::grid_dims_spec(shape, sc_shape);
    let csc_seq = crate::tile_proof::clamped_sc_spec(shape, sc_shape);
    let def_nd = default_nodata_bits_spec(dtype, nodata);
    lemma_decode_all_subchunks_exact(
        out, sc_seqs_acc, dec_tiles_acc, Seq::empty(),
        hdr.data_offset, hdr.sc_lens, shape, grid_seq, csc_seq,
        perm, groups, dtype, nodata, def_nd, 0,
    );
    let elems = crate::decoder::global_elems_seq_spec(dec_tiles_acc, shape, grid_seq, csc_seq, num_elems);
    let dec_bytes = crate::tile_proof::u64_elems_to_le_bytes_spec(elems, dtype);
    assert(dec_bytes.len() == data.len()) by {
        reveal(crate::tile_proof::u64_elems_to_le_bytes_spec);
    };
    let bw = dtype.byte_width_spec() as int;
    assert forall|d: int| #![trigger shape[d]] 0 <= d < shape.len() implies (
        shape[d] >= 1
        && 1 <= csc_seq[d] <= shape[d]
        && grid_seq[d] >= 1
        && grid_seq[d] as nat == ((shape[d] - 1) as nat) / (csc_seq[d] as nat) + 1
        && ((grid_seq[d] - 1) as nat) * (csc_seq[d] as nat) < (shape[d] as nat)
    ) by {
        assert(shape[d] >= 1 && sc_shape[d] >= 1);
        let s = csc_seq[d];
        let f = shape[d];
        let g = grid_seq[d];
        assert(((f - 1) / (s as int)) * (s as int) <= f - 1) by (nonlinear_arith)
            requires f >= 1, s >= 1;
        assert((g - 1) * s < f);
    };
    assert forall|g: int|
        #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, g * (dtype.byte_width_spec() as int))]
        #![trigger crate::tile_proof::elem_tile_id_spec(shape, grid_seq, csc_seq, g as nat)]
        0 <= g < num_elems as int
    implies ({
        let grid_seq = crate::tile_proof::grid_dims_spec(shape, sc_shape);
        let csc_seq = crate::tile_proof::clamped_sc_spec(shape, sc_shape);
        let tid = crate::tile_proof::elem_tile_id_spec(shape, grid_seq, csc_seq, g as nat) as int;
        let orig = crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tid as nat);
        let clip = crate::tile_proof::grid_tile_clipped_spec(shape, grid_seq, csc_seq, tid as nat);
        let loc = crate::tile_proof::tile_local_idx_spec(shape, orig, clip, g as nat) as int;
        0 <= tid < dec_tiles_acc.len()
        && 0 <= loc < dec_tiles_acc[tid].len()
        && crate::dtype::le_bytes_to_u64_spec(data, dtype, g * (dtype.byte_width_spec() as int)) == orig_tiles_acc[tid][loc]
        && crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, g * (dtype.byte_width_spec() as int)) == dec_tiles_acc[tid][loc]
    }) by {
        let gn: nat = g as nat;
        crate::tile_proof::lemma_elem_in_tile_iff_id_eq(shape, grid_seq, csc_seq, gn, 0nat);
        let tid_n = crate::tile_proof::elem_tile_id_spec(shape, grid_seq, csc_seq, gn);
        crate::tile_proof::lemma_elem_in_tile_iff_id_eq(shape, grid_seq, csc_seq, gn, tid_n);
        let orig = crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tid_n);
        let clip = crate::tile_proof::grid_tile_clipped_spec(shape, grid_seq, csc_seq, tid_n);
        let tid: int = tid_n as int;
        assert(extracted_tile_ok_spec(orig_tiles_acc[tid], data, shape, grid_seq, csc_seq, dtype, tid_n));
        reveal(extracted_tile_ok_spec);
        assert forall|d: int| 0 <= d < shape.len() implies #[trigger] clip[d] >= 1
            && (orig[d] as nat) + (clip[d] as nat) <= (shape[d] as nat)
        by {
            assert(shape[d] >= 1 && 1 <= csc_seq[d] <= shape[d]);
            crate::order::lemma_suffix_prod_pos(grid_seq, d + 1);
            let tc_d = crate::order::coord_at(tid_n, grid_seq, d);
            assert(tc_d * (csc_seq[d] as nat) <= ((grid_seq[d] - 1) as nat) * (csc_seq[d] as nat)) by (nonlinear_arith)
                requires tc_d <= (grid_seq[d] - 1) as nat, csc_seq[d] >= 1;
        };
        crate::tile_proof::lemma_tile_local_global_bijection(shape, orig, clip, gn);
        let loc_n = crate::tile_proof::tile_local_idx_spec(shape, orig, clip, gn);
        let loc: int = loc_n as int;
        let _ = sc_seqs_acc[tid];
        assert(0 <= tid < dec_tiles_acc.len() && tid as nat == tid_n);
        assert(0 <= loc < dec_tiles_acc[tid].len());
        reveal(crate::decoder::global_elem_from_tiles_spec);
        crate::tile_proof::lemma_u64_elems_to_le_bytes_at(elems, dtype, gn);
        assert(elems[g] == dec_tiles_acc[tid][loc]);
        assert(orig_tiles_acc[tid][loc] == crate::dtype::le_bytes_to_u64_spec(data, dtype, g * bw));
        assert((dec_tiles_acc[tid][loc] & dtype.width_mask_spec()) == dec_tiles_acc[tid][loc]);
        assert(crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, g * bw) == dec_tiles_acc[tid][loc]);
    };
    assert forall|max_elems: usize|
        #![trigger crate::decoder::spec_decode_array(out, max_elems)]
        max_elems >= num_elems
    implies crate::decoder::spec_decode_array(out, max_elems) == Some((dtype, shape, dec_bytes))
    by {
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(out, num_elems, max_elems);
    };
    dec_bytes
}

/// Verified `Tolerance::Relative { keepbits }` array encoder:
/// pre-rounds via verified `bitround_buffer_with_nodata` and encodes via verified `encode_array_lossless`!
pub(crate) fn encode_array_relative_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &crate::nd::EncodeConfig,
    keepbits: u32,
) -> (res: Result<(Vec<u8>, crate::nd::EncodeStats), crate::error::LpcodecError>)
    ensures
        (dtype.is_float_spec() && crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config))
            ==> res.is_ok(),
        match res {
            Ok((encoded, stats)) => {
                dtype.is_float_spec()
                && shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                && ({
                    let num_elems = shape_prod_spec(shape@, shape@.len() as int) as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    crate::decoder::spec_decode_array(encoded@, max_elems)
                                        == Some((dtype, shape@, dec_bytes)))
                                && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                    0 <= i < num_elems as int ==> crate::quant::float_rel_elem_ok(
                                        dtype,
                                        nd,
                                        crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                                        crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw),
                                        keepbits,
                                    ))
                                && crate::dither::chunk_rel_dither_integrity_spec(
                                    data@, dec_bytes, dtype, nd, shape@, stats.subchunk_shape@,
                                    keepbits, true, config.exact_special_bits, config.dither, stats.dither_chunk_key,
                                )
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    encode_array_relative_with_plan_verified(data, dtype, shape, config, keepbits, None)
}

pub(crate) fn encode_array_relative_with_plan_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &crate::nd::EncodeConfig,
    keepbits: u32,
    sc_plan: Option<&[crate::dither::SubchunkDither]>,
) -> (res: Result<(Vec<u8>, crate::nd::EncodeStats), crate::error::LpcodecError>)
    ensures
        (sc_plan.is_none()
            && dtype.is_float_spec()
            && crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config))
            ==> res.is_ok(),
        match res {
            Ok((encoded, stats)) => {
                dtype.is_float_spec()
                && shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                && ({
                    let num_elems = shape_prod_spec(shape@, shape@.len() as int) as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    crate::decoder::spec_decode_array(encoded@, max_elems)
                                        == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> crate::quant::float_rel_elem_ok(
                                    dtype,
                                    nd,
                                    crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                                    crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw),
                                    keepbits,
                                ))
                            && (sc_plan.is_none() ==> crate::dither::chunk_rel_dither_integrity_spec(
                                data@, dec_bytes, dtype, nd, shape@, stats.subchunk_shape@,
                                keepbits, true, config.exact_special_bits, config.dither, stats.dither_chunk_key,
                            ))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    if !dtype.is_float() {
        return Err(LpcodecError::InvalidConfig(
            "Tolerance::Relative requires a floating-point dtype",
        ));
    }
    proof {
        if crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config) {
            let bw_n = dtype.byte_width_spec() as nat;
            let ne_n = shape_prod_spec(shape@, shape@.len() as int);
            assert(ne_n <= data@.len()) by (nonlinear_arith)
                requires data@.len() == ne_n * bw_n, bw_n >= 1;
            assert(ne_n <= usize::MAX as nat);
            assert(ne_n <= (usize::MAX as nat) / bw_n) by (nonlinear_arith)
                requires ne_n * bw_n <= (usize::MAX / 16) as nat, bw_n >= 1;
        }
    }
    let nodata = config.nodata.normalize_for_dtype(dtype);
    let num_elems = crate::dtype::checked_num_elements(shape)?;
    let bw = dtype.byte_width();
    if num_elems > usize::MAX / bw {
        return Err(LpcodecError::InvalidConfig("byte length overflow"));
    }
    proof {
        assert((num_elems as nat) * (bw as nat) <= usize::MAX as nat) by (nonlinear_arith)
            requires bw >= 1, num_elems <= usize::MAX / bw;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            ((num_elems * bw) as nat) as int, bw as int, num_elems as int, 0int,
        );
    }
    let expected_bytes = num_elems * bw;
    if data.len() != expected_bytes {
        return Err(LpcodecError::ShapeMismatch {
            expected: expected_bytes,
            actual: data.len(),
        });
    }
    let rel_dither_key: Option<[u32; 4]> = if sc_plan.is_some() {
        None
    } else {
        match config.dither {
            crate::dither::DitherMode::AutoWithRelative => {
                Some(crate::dither::auto_dither_key_hint(data))
            }
            crate::dither::DitherMode::SeededWithRelative(k) => Some(k),
            _ => None,
        }
    };
    if rel_dither_key.is_some() || sc_plan.is_some() {
        let _ = validate_encode_shape_and_len(data, dtype, shape, config)?;
        if num_elems > 0 {
            return encode_array_relative_dither_verified(
                data, dtype, shape, config, nodata, num_elems, keepbits, rel_dither_key, sc_plan,
            );
        } else if let Some(dp) = sc_plan {
            if dp.len() != 0 {
                return Err(LpcodecError::InvalidConfig(
                    "subchunk_dither slice length does not match subchunk count",
                ));
            }
        }
    }
    let mut rounded = crate::quant::bitround_buffer_with_nodata(data, dtype, nodata, keepbits)?;
    if let Some(sb) = config.exact_special_bits {
        let sb_m = sb & dtype.width_mask();
        let mut idx_e: usize = 0;
        while idx_e < num_elems
            invariant
                0 <= idx_e <= num_elems,
                dtype.is_float_spec(),
                bw == dtype.byte_width_spec(),
                data@.len() == num_elems * bw,
                rounded@.len() == data@.len(),
                forall|j: int| #![trigger crate::dtype::le_bytes_to_u64_spec(rounded@, dtype, j * (bw as int))]
                    0 <= j < num_elems ==> crate::quant::float_rel_elem_ok(
                        dtype,
                        nodata,
                        crate::dtype::le_bytes_to_u64_spec(data@, dtype, j * (bw as int)),
                        crate::dtype::le_bytes_to_u64_spec(rounded@, dtype, j * (bw as int)),
                        keepbits,
                    ),
            decreases num_elems - idx_e,
        {
            proof {
                assert((idx_e as nat) * (bw as nat) + (bw as nat) <= (num_elems as nat) * (bw as nat))
                    by (nonlinear_arith)
                    requires idx_e < num_elems, bw >= 1;
            }
            let r0 = crate::dtype::read_raw_element(data, dtype, idx_e);
            if r0 == sb_m && !nodata.is_nodata_raw(dtype, r0) {
                let ghost pre_r = rounded@;
                crate::dtype::write_raw_element(&mut rounded, dtype, idx_e, r0);
                proof {
                    assert(crate::quant::float_rel_elem_ok(dtype, nodata, r0, r0, keepbits)) by {
                        if !crate::quant::float_is_finite_spec(dtype, r0)
                            || crate::quant::float_is_zero_spec(dtype, r0)
                        {
                        } else {
                            let s0 = crate::quant::float_sig_spec(dtype, r0);
                            assert(0nat * (vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1nat) == 0nat)
                                by (nonlinear_arith);
                            assert(0nat <= s0);
                        }
                    };
                    assert forall|j: int| #![trigger crate::dtype::le_bytes_to_u64_spec(rounded@, dtype, j * (bw as int))]
                        0 <= j < num_elems && j != idx_e as int
                    implies crate::dtype::le_bytes_to_u64_spec(rounded@, dtype, j * (bw as int))
                        == crate::dtype::le_bytes_to_u64_spec(pre_r, dtype, j * (bw as int))
                    by {
                        let off_j = j * (bw as int);
                        let off_i = (idx_e as int) * (bw as int);
                        assert(((idx_e * bw) as int) == off_i
                            && 0 <= off_j
                            && off_j + (bw as int) <= (num_elems as int) * (bw as int)
                            && (off_j + (bw as int) <= off_i || off_i + (bw as int) <= off_j))
                            by (nonlinear_arith)
                            requires 0 <= j < num_elems, j != idx_e as int, 0 <= idx_e < num_elems, bw >= 1,
                                     off_j == j * (bw as int), off_i == (idx_e as int) * (bw as int);
                        assert forall|bi: int| off_j <= bi < off_j + (bw as int)
                        implies rounded@[bi] == pre_r[bi] by {};
                    };
                }
            }
            idx_e += 1;
        }
    }
    let ll_cfg = clone_config_lossless(config);
    proof {
        if crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config) {
            assert(crate::nd::valid_lossless_encode_input(rounded@, dtype, shape@, ll_cfg));
        }
    }
    let (encoded, stats) = encode_array_lossless(rounded.as_slice(), dtype, shape, &ll_cfg)?;
    proof {
        assert(data@.len() / (bw as nat) == num_elems as nat);
        assert(rounded@.len() == data@.len());
    }
    Ok((encoded, stats))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(110))]
#[allow(clippy::too_many_arguments)]
fn encode_array_relative_dither_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &crate::nd::EncodeConfig,
    nodata: NodataValue,
    num_elems: usize,
    keepbits: u32,
    dither_key_opt: Option<[u32; 4]>,
    sc_plan: Option<&[crate::dither::SubchunkDither]>,
) -> (res: Result<(Vec<u8>, crate::nd::EncodeStats), crate::error::LpcodecError>)
    requires
        dtype.is_float_spec(),
        nodata == config.nodata.normalize_for_dtype_spec(dtype),
        nodata.wf_for_dtype_spec(dtype),
        shape@.len() <= 15,
        num_elems > 0,
        num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
        data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        data@.len() <= (usize::MAX / 16) as nat,
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] <= u32::MAX as usize,
    ensures
        (sc_plan.is_none() && crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config))
            ==> res.is_ok(),
        match res {
            Ok((encoded, stats)) => {
                dtype.is_float_spec()
                && shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                && ({
                    let bw = dtype.byte_width_spec() as int;
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    crate::decoder::spec_decode_array(encoded@, max_elems)
                                        == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> crate::quant::float_rel_elem_ok(
                                    dtype,
                                    nodata,
                                    crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                                    crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw),
                                    keepbits,
                                ))
                            && ((sc_plan.is_none() && dither_key_opt.is_some()) ==> ({
                                stats.dither_chunk_key == dither_key_opt
                                && ({
                                    let ck = dither_key_opt.unwrap();
                                    let grid_seq = crate::tile_proof::grid_dims_spec(shape@, stats.subchunk_shape@);
                                    let csc_seq = crate::tile_proof::clamped_sc_spec(shape@, stats.subchunk_shape@);
                                    forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                        0 <= i < num_elems as int ==> ({
                                            let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                            let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                            let tid = crate::tile_proof::elem_tile_id_spec(shape@, grid_seq, csc_seq, i as nat);
                                            let orig = crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tid);
                                            let clip = crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, tid);
                                            let loc = crate::tile_proof::tile_local_idx_spec(shape@, orig, clip, i as nat);
                                            let sc_key = crate::dither::derive_subchunk_key_spec(ck, tid as u64);
                                            crate::dither::float_rel_elem_dither_or_exact_spec(
                                                dtype, nodata, r0, r1, keepbits, true, sc_key, loc,
                                            )
                                            && ((keepbits <= 50u32
                                                && add(keepbits, 2u32) <= crate::quant::float_mant_bits_spec(dtype)
                                                && matches!(nodata, NodataValue::None | NodataValue::FloatNaN)
                                                && config.exact_special_bits.is_none())
                                                ==> (
                                                    r1 == crate::dither::float_rel_dither_pure_elem_spec(
                                                        dtype, nodata, r0, keepbits, true, crate::dither::dither_u64_at_spec(sc_key, loc),
                                                    )
                                                    && ((!nodata.is_nodata_raw_spec(dtype, r0)
                                                        && crate::dither::float_rel_in_active_octave_spec(dtype, r0, keepbits))
                                                        ==> crate::dither::float_rel_elem_dither_active_spec(
                                                            dtype, nodata, r1, keepbits, sc_key, loc,
                                                        ))
                                                ))
                                        })
                                })
                            }))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    let ndim = shape.len();
    let sc_shape_v = choose_sc_shape_verified(data, dtype, shape, nodata, num_elems, config)?;
    let sc_shape = sc_shape_v.as_slice();
    let chosen_plan: DimPlan = match &config.order_strategy {
        crate::order::OrderStrategy::Fixed(p) => {
            p.validate(ndim)?;
            p.clone_verified()
        }
        _ => choose_single_order_plan_verified(data, dtype, shape, sc_shape, nodata, config),
    };
    proof {
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape@, ndim as int);
        crate::tile_proof::lemma_grid_tile_count_le_shape_prod(shape@, sc_shape@, ndim as int);
    }
    let mut grid = crate::decoder::SubchunkGrid::new(shape, sc_shape)?;
    let num_subchunks = grid.total_tiles;
    if let Some(dp) = sc_plan {
        if dp.len() != num_subchunks {
            return Err(LpcodecError::InvalidConfig(
                "subchunk_dither slice length does not match subchunk count",
            ));
        }
    }
    proof {
        lemma_shape_prod_eq_suffix_prod(shape@);
        crate::decoder::lemma_grid_tile_count_pos_pub(shape@, sc_shape@, ndim as int);
    }
    let full_strides = crate::order::compute_strides_checked(shape).unwrap();
    let ghost grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
    let ghost csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
    let ghost def_nd = default_nodata_bits_spec(dtype, nodata);

    let mut origin: Vec<usize> = Vec::with_capacity(ndim);
    let mut clipped: Vec<usize> = Vec::with_capacity(ndim);
    let mut oi: usize = 0;
    while oi < ndim
        invariant
            0 <= oi <= ndim,
            origin@.len() == oi,
            clipped@.len() == oi,
        decreases ndim - oi,
    {
        origin.push(0);
        clipped.push(0);
        oi += 1;
    }

    let mut sc_bufs: Vec<Vec<u8>> = Vec::with_capacity(num_subchunks);
    let ghost mut sc_seqs_acc: Seq<Seq<u8>> = Seq::empty();
    let ghost mut orig_tiles_acc: Seq<Seq<u64>> = Seq::empty();
    let ghost mut dec_tiles_acc: Seq<Seq<u64>> = Seq::empty();
    let mut cnt_all_nodata: usize = 0;
    let mut cnt_constant: usize = 0;
    let mut cnt_raw: usize = 0;
    let mut cnt_lp: usize = 0;
    let sm_mode: u8 = if !config.enable_sign_mag_float {
        0
    } else if matches!(config.order_strategy, crate::order::OrderStrategy::Exhaustive) {
        2
    } else {
        1
    };

    let eff_threads = crate::par::effective_threads(config.num_threads, num_elems);
    if eff_threads > 1 && num_subchunks > 1 {
        let tile_coords = collect_tile_coords_verified(shape, sc_shape)?;
        let tc_ref = tile_coords.as_slice();
        let fs_ref = full_strides.as_slice();
        let plan_ref = &chosen_plan;
        let par_slots = crate::par::run(
            num_subchunks,
            eff_threads,
            &|k: usize| -> (r: Result<(u64, Vec<u8>, Ghost<Seq<u64>>, Ghost<Seq<u64>>), LpcodecError>)
                requires
                    k < num_subchunks,
                ensures
                    (data@.len() < u32::MAX as nat) ==> r.is_ok(),
                    match r {
                        Ok((_mode, sc_bytes, orig_g, dec_g)) => {
                            1 <= sc_bytes@.len() <= u32::MAX as usize
                            && orig_g@.len() == shape_suffix_prod(tc_ref@[k as int].clip_seq(ndim), 0)
                            && dec_g@.len() == orig_g@.len()
                            && sc_bytes@.len() <= 1 + orig_g@.len() * (dtype.byte_width_spec() as nat)
                            && spec_decode_one_subchunk_seq(
                                sc_bytes@,
                                tc_ref@[k as int].clip_seq(ndim),
                                plan_ref.perm_spec(),
                                plan_ref.groups_spec(),
                                dtype,
                                nodata,
                                def_nd,
                            ) == Some(dec_g@)
                            && extracted_tile_ok_spec(orig_g@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                            && crate::dither::tile_float_rel_dither_integrity_spec(
                                dtype, nodata, orig_g@, dec_g@, keepbits, config.exact_special_bits,
                                dither_key_opt, sc_plan.is_none(), k as nat,
                            )
                            && forall|j: int| #![trigger dec_g@[j]] 0 <= j < dec_g@.len() ==>
                                crate::quant::float_rel_elem_ok(dtype, nodata, orig_g@[j], dec_g@[j], keepbits)
                        }
                        Err(_) => true,
                    },
            {
                let tc = &tc_ref[k];
                let os = crate::decoder::orig_slice(tc, ndim);
                let cs = crate::decoder::clip_slice(tc, ndim);
                encode_tile_rel_dither_at(
                    data, dtype, shape, fs_ref, os, cs,
                    num_elems, plan_ref, nodata, keepbits, dither_key_opt, sc_plan, k, config, sm_mode,
                    Ghost(grid_seq), Ghost(csc_seq),
                )
            },
        );
        let mut rev_slots = crate::decoder::reverse_vec(par_slots);
        let mut si: usize = 0;
        while si < num_subchunks
            invariant
                0 <= si <= num_subchunks,
                num_subchunks >= 1,
                (num_subchunks as nat) <= (num_elems as nat),
                num_subchunks as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, ndim as int),
                num_subchunks as nat == shape_suffix_prod(grid_seq, 0),
                tile_coords@.len() == num_subchunks,
                rev_slots@.len() == num_subchunks - si,
                ndim == shape@.len(),
                ndim <= 15,
                sc_shape@.len() == ndim,
                chosen_plan.wf(ndim as nat),
                nodata.wf_for_dtype_spec(dtype),
                dtype.is_float_spec(),
                num_elems > 0,
                num_elems as nat == shape_prod_spec(shape@, ndim as int),
                num_elems as nat == shape_suffix_prod(shape@, 0),
                data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
                data@.len() <= (usize::MAX / 16) as nat,
                full_strides@.len() == ndim,
                forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
                grid_seq == crate::tile_proof::grid_dims_spec(shape@, sc_shape@),
                csc_seq == crate::tile_proof::clamped_sc_spec(shape@, sc_shape@),
                def_nd == default_nodata_bits_spec(dtype, nodata),
                sc_bufs@.len() == si,
                sc_seqs_acc.len() == si,
                orig_tiles_acc.len() == si,
                dec_tiles_acc.len() == si,
                forall|k: int| #![trigger tile_coords@[k]] 0 <= k < num_subchunks ==> (
                    tile_coords@[k].orig_seq(ndim) == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, k as nat)
                    && tile_coords@[k].clip_seq(ndim) == crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat)
                    && forall|d: int| 0 <= d < ndim ==> #[trigger] tile_coords@[k].clip_seq(ndim)[d] >= 1
                        && (tile_coords@[k].orig_seq(ndim)[d] as nat) + (tile_coords@[k].clip_seq(ndim)[d] as nat) <= (shape@[d] as nat)
                ),
                forall|j: int| #![trigger rev_slots@[j]] 0 <= j < rev_slots@.len() ==> ({
                    let k: int = num_subchunks as int - 1 - j;
                    match rev_slots@[j] {
                        Some(r) => ((data@.len() < u32::MAX as nat) ==> r.is_ok()) && match r {
                            Ok((_mode, sc_bytes, orig_g, dec_g)) => {
                                1 <= sc_bytes@.len() <= u32::MAX as usize
                                && orig_g@.len() == shape_suffix_prod(tile_coords@[k].clip_seq(ndim), 0)
                                && dec_g@.len() == orig_g@.len()
                                && sc_bytes@.len() <= 1 + orig_g@.len() * (dtype.byte_width_spec() as nat)
                                && spec_decode_one_subchunk_seq(
                                    sc_bytes@,
                                    tile_coords@[k].clip_seq(ndim),
                                    chosen_plan.perm_spec(),
                                    chosen_plan.groups_spec(),
                                    dtype,
                                    nodata,
                                    def_nd,
                                ) == Some(dec_g@)
                                && extracted_tile_ok_spec(orig_g@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                                && crate::dither::tile_float_rel_dither_integrity_spec(
                                    dtype, nodata, orig_g@, dec_g@, keepbits, config.exact_special_bits,
                                    dither_key_opt, sc_plan.is_none(), k as nat,
                                )
                                && forall|jj: int| #![trigger dec_g@[jj]] 0 <= jj < dec_g@.len() ==>
                                    crate::quant::float_rel_elem_ok(dtype, nodata, orig_g@[jj], dec_g@[jj], keepbits)
                            }
                            Err(_) => true,
                        },
                        None => true,
                    }
                }),
                crate::decoder::seq_usize_prefix_sum(
                    Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize),
                    sc_bufs@.len() as int,
                ) <= (si as nat)
                    + crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, si as nat)
                        * (dtype.byte_width_spec() as nat),
                forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==> (
                    1 <= sc_bufs@[k]@.len() <= u32::MAX as usize
                    && sc_seqs_acc[k] == sc_bufs@[k]@
                    && dec_tiles_acc[k].len() == orig_tiles_acc[k].len()
                    && spec_decode_one_subchunk_seq(
                        sc_seqs_acc[k],
                        crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                        chosen_plan.perm_spec(),
                        chosen_plan.groups_spec(),
                        dtype,
                        nodata,
                        def_nd,
                    ) == Some(dec_tiles_acc[k])
                    && crate::dither::tile_float_rel_dither_integrity_spec(
                        dtype, nodata, orig_tiles_acc[k], dec_tiles_acc[k], keepbits, config.exact_special_bits,
                        dither_key_opt, sc_plan.is_none(), k as nat,
                    )
                    && forall|j: int| #![trigger dec_tiles_acc[k][j]] 0 <= j < dec_tiles_acc[k].len() ==>
                        crate::quant::float_rel_elem_ok(dtype, nodata, orig_tiles_acc[k][j], dec_tiles_acc[k][j], keepbits)
                ),
                forall|k: int| #![trigger orig_tiles_acc[k]] 0 <= k < orig_tiles_acc.len() ==>
                    extracted_tile_ok_spec(orig_tiles_acc[k], data@, shape@, grid_seq, csc_seq, dtype, k as nat),
            decreases num_subchunks - si,
        {
            proof {
                assert(num_subchunks as int - 1 - (rev_slots@.len() - 1) == si as int);
            }
            let tc = &tile_coords[si];
            let os = crate::decoder::orig_slice(tc, ndim);
            let cs = crate::decoder::clip_slice(tc, ndim);
            let slot = rev_slots.pop().unwrap();
            let (mode, sc_bytes, Ghost(orig_seq), Ghost(dec_tile)) = match slot {
                Some(r) => r?,
                None => encode_tile_rel_dither_at(
                    data, dtype, shape, full_strides.as_slice(), os, cs,
                    num_elems, &chosen_plan, nodata, keepbits, dither_key_opt, sc_plan, si, config, sm_mode,
                    Ghost(grid_seq), Ghost(csc_seq),
                )?,
            };
            let ghost sc_seq = sc_bytes@;
            let ghost pre_bufs = sc_bufs@;
            let ghost pre_lens = Seq::new(pre_bufs.len(), |i: int| pre_bufs[i]@.len() as usize);
            sc_bufs.push(sc_bytes);
            proof {
                assert(sc_bufs@ =~= pre_bufs.push(sc_bufs@[pre_bufs.len() as int]));
                let new_lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
                assert(new_lens =~= pre_lens.push(sc_seq.len() as usize));
                lemma_prefix_sum_push_local(pre_lens, sc_seq.len() as usize);
                let bw_n = dtype.byte_width_spec() as nat;
                let t_prev = crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, si as nat);
                let t_cur = shape_suffix_prod(cs@, 0);
                assert(t_cur == orig_seq.len());
                assert((t_prev + t_cur) * bw_n == t_prev * bw_n + t_cur * bw_n) by (nonlinear_arith);
                assert(crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, (si + 1) as nat)
                    == t_prev + t_cur);
                sc_seqs_acc = sc_seqs_acc.push(sc_seq);
                orig_tiles_acc = orig_tiles_acc.push(orig_seq);
                dec_tiles_acc = dec_tiles_acc.push(dec_tile);
            }
            if mode == SC_MODE_ALL_NODATA {
                cnt_all_nodata = cnt_all_nodata.saturating_add(1);
            } else if mode == SC_MODE_CONSTANT {
                cnt_constant = cnt_constant.saturating_add(1);
            } else if mode == SC_MODE_RAW {
                cnt_raw = cnt_raw.saturating_add(1);
            } else if mode == SC_MODE_LP {
                cnt_lp = cnt_lp.saturating_add(1);
            }
            si += 1;
        }
    } else {
        while grid.next_tile(&mut origin, &mut clipped)
            invariant
                grid.wf(),
                grid.full_shape@ == shape@,
                grid.grid@ == grid_seq,
                grid.sc_shape@ == csc_seq,
                grid_seq == crate::tile_proof::grid_dims_spec(shape@, sc_shape@),
                csc_seq == crate::tile_proof::clamped_sc_spec(shape@, sc_shape@),
                grid.total_tiles == num_subchunks,
                num_subchunks >= 1,
                (num_subchunks as nat) <= (num_elems as nat),
                num_subchunks as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, ndim as int),
                ndim == shape@.len(),
                ndim <= 15,
                sc_shape@.len() == ndim,
                chosen_plan.wf(ndim as nat),
                nodata.wf_for_dtype_spec(dtype),
                dtype.is_float_spec(),
                num_elems > 0,
                num_elems as nat == shape_prod_spec(shape@, ndim as int),
                num_elems as nat == shape_suffix_prod(shape@, 0),
                data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
                data@.len() <= (usize::MAX / 16) as nat,
                full_strides@.len() == ndim,
                forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
                forall|d: int| 0 <= d < ndim ==> #[trigger] shape@[d] >= 1 && shape@[d] <= u32::MAX as usize,
                forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1 && sc_shape@[d] <= u32::MAX as usize,
                origin@.len() == ndim,
                clipped@.len() == ndim,
                def_nd == default_nodata_bits_spec(dtype, nodata),
                sc_bufs@.len() == grid.emitted,
                sc_seqs_acc.len() == grid.emitted,
                orig_tiles_acc.len() == grid.emitted,
                dec_tiles_acc.len() == grid.emitted,
                crate::decoder::seq_usize_prefix_sum(
                    Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize),
                    sc_bufs@.len() as int,
                ) <= (grid.emitted as nat)
                    + crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, grid.emitted as nat)
                        * (dtype.byte_width_spec() as nat),
                forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==> (
                    1 <= sc_bufs@[k]@.len() <= u32::MAX as usize
                    && sc_seqs_acc[k] == sc_bufs@[k]@
                    && dec_tiles_acc[k].len() == orig_tiles_acc[k].len()
                    && spec_decode_one_subchunk_seq(
                        sc_seqs_acc[k],
                        crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                        chosen_plan.perm_spec(),
                        chosen_plan.groups_spec(),
                        dtype,
                        nodata,
                        def_nd,
                    ) == Some(dec_tiles_acc[k])
                    && crate::dither::tile_float_rel_dither_integrity_spec(
                        dtype, nodata, orig_tiles_acc[k], dec_tiles_acc[k], keepbits, config.exact_special_bits,
                        dither_key_opt, sc_plan.is_none(), k as nat,
                    )
                    && forall|j: int| #![trigger dec_tiles_acc[k][j]] 0 <= j < dec_tiles_acc[k].len() ==>
                        crate::quant::float_rel_elem_ok(dtype, nodata, orig_tiles_acc[k][j], dec_tiles_acc[k][j], keepbits)
                ),
                forall|k: int| #![trigger orig_tiles_acc[k]] 0 <= k < orig_tiles_acc.len() ==>
                    extracted_tile_ok_spec(orig_tiles_acc[k], data@, shape@, grid_seq, csc_seq, dtype, k as nat),
            decreases grid.total_tiles - grid.emitted,
        {
            let ghost si_nat: nat = (grid.emitted - 1) as nat;
            let (mode, sc_bytes, Ghost(orig_seq), Ghost(dec_tile)) = encode_tile_rel_dither_at(
                data, dtype, shape, full_strides.as_slice(), origin.as_slice(), clipped.as_slice(),
                num_elems, &chosen_plan, nodata, keepbits, dither_key_opt, sc_plan, grid.emitted - 1, config, sm_mode,
                Ghost(grid_seq), Ghost(csc_seq),
            )?;
            let ghost sc_seq = sc_bytes@;
            let ghost pre_bufs = sc_bufs@;
            let ghost pre_lens = Seq::new(pre_bufs.len(), |i: int| pre_bufs[i]@.len() as usize);
            sc_bufs.push(sc_bytes);
            proof {
                assert(sc_bufs@ =~= pre_bufs.push(sc_bufs@[pre_bufs.len() as int]));
                let new_lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
                assert(new_lens =~= pre_lens.push(sc_seq.len() as usize));
                lemma_prefix_sum_push_local(pre_lens, sc_seq.len() as usize);
                let bw_n = dtype.byte_width_spec() as nat;
                let t_prev = crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, si_nat);
                let t_cur = shape_suffix_prod(clipped@, 0);
                assert(t_cur == orig_seq.len());
                assert((t_prev + t_cur) * bw_n == t_prev * bw_n + t_cur * bw_n) by (nonlinear_arith);
                assert(crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, (si_nat + 1) as nat)
                    == t_prev + t_cur);
                sc_seqs_acc = sc_seqs_acc.push(sc_seq);
                orig_tiles_acc = orig_tiles_acc.push(orig_seq);
                dec_tiles_acc = dec_tiles_acc.push(dec_tile);
            }
            if mode == SC_MODE_ALL_NODATA {
                cnt_all_nodata = cnt_all_nodata.saturating_add(1);
            } else if mode == SC_MODE_CONSTANT {
                cnt_constant = cnt_constant.saturating_add(1);
            } else if mode == SC_MODE_RAW {
                cnt_raw = cnt_raw.saturating_add(1);
            } else if mode == SC_MODE_LP {
                cnt_lp = cnt_lp.saturating_add(1);
            }
        }
    }
    proof {
        crate::tile_proof::lemma_tile_elems_sum_eq_total(shape@, grid_seq, csc_seq);
    }
    let sc_stats = clone_usize_slice_exec(sc_shape);
    let plan_stats = chosen_plan.clone_verified();
    let out = crate::framing_proof::assemble_chunk_frame(
        dtype, shape, sc_shape, nodata, &chosen_plan, sc_bufs.as_slice(),
    )?;
    proof {
        let hdr = crate::decoder::parse_chunk_header_spec(out@, num_elems).unwrap();
        assert forall|k: int| #![trigger sc_seqs_acc[k]] #![trigger hdr.sc_lens[k]]
            0 <= k < hdr.sc_lens.len() implies (
                sc_seqs_acc[k].len() == hdr.sc_lens[k]
                && out@.subrange(
                    (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int),
                    (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int) + (hdr.sc_lens[k] as int),
                ) =~= sc_seqs_acc[k]
            )
        by {
            let b_k = sc_bufs@[k];
            assert(sc_seqs_acc[k] == b_k@);
        };
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape@, ndim as int);
        lemma_shape_prod_eq_suffix_prod(shape@);
        let dec_bytes = lemma_assembled_bounded_chunk_decodes(
            out@, data@, dtype, shape@, sc_shape@, nodata,
            chosen_plan.perm_spec(), chosen_plan.groups_spec(),
            sc_seqs_acc, orig_tiles_acc, dec_tiles_acc, num_elems,
        );
        let bwi = dtype.byte_width_spec() as int;
        assert forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi)]
            0 <= i < num_elems as int
        implies crate::quant::float_rel_elem_ok(
            dtype, nodata,
            crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bwi),
            crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi),
            keepbits,
        ) by {
            let grid_seq_p = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
            let csc_seq_p = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
            let tid = crate::tile_proof::elem_tile_id_spec(shape@, grid_seq_p, csc_seq_p, i as nat) as int;
            let _ = sc_bufs@[tid];
        };
        if sc_plan.is_none() && dither_key_opt.is_some() {
            let ck = dither_key_opt.unwrap();
            let grid_seq_p = crate::tile_proof::grid_dims_spec(shape@, sc_stats@);
            let csc_seq_p = crate::tile_proof::clamped_sc_spec(shape@, sc_stats@);
            assert(sc_stats@ == sc_shape@);
            assert forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi)]
                0 <= i < num_elems as int
            implies ({
                let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bwi);
                let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi);
                let tid = crate::tile_proof::elem_tile_id_spec(shape@, grid_seq_p, csc_seq_p, i as nat);
                let orig = crate::tile_proof::grid_tile_origin_spec(grid_seq_p, csc_seq_p, tid);
                let clip = crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq_p, csc_seq_p, tid);
                let loc = crate::tile_proof::tile_local_idx_spec(shape@, orig, clip, i as nat);
                let sc_key = crate::dither::derive_subchunk_key_spec(ck, tid as u64);
                crate::dither::float_rel_elem_dither_or_exact_spec(
                    dtype, nodata, r0, r1, keepbits, true, sc_key, loc,
                )
                && ((keepbits <= 50u32
                    && add(keepbits, 2u32) <= crate::quant::float_mant_bits_spec(dtype)
                    && matches!(nodata, NodataValue::None | NodataValue::FloatNaN)
                    && config.exact_special_bits.is_none())
                    ==> (
                        r1 == crate::dither::float_rel_dither_pure_elem_spec(
                            dtype, nodata, r0, keepbits, true, crate::dither::dither_u64_at_spec(sc_key, loc),
                        )
                        && ((!nodata.is_nodata_raw_spec(dtype, r0)
                            && crate::dither::float_rel_in_active_octave_spec(dtype, r0, keepbits))
                            ==> crate::dither::float_rel_elem_dither_active_spec(
                                dtype, nodata, r1, keepbits, sc_key, loc,
                            ))
                    ))
            }) by {
                let tid = crate::tile_proof::elem_tile_id_spec(shape@, grid_seq_p, csc_seq_p, i as nat) as int;
                let orig = crate::tile_proof::grid_tile_origin_spec(grid_seq_p, csc_seq_p, tid as nat);
                let clip = crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq_p, csc_seq_p, tid as nat);
                let loc = crate::tile_proof::tile_local_idx_spec(shape@, orig, clip, i as nat) as int;
                let _ = sc_bufs@[tid];
                let _ = dec_tiles_acc[tid][loc];
            };
        }
    }
    let cnt_dithered = count_dithered_subchunks_exec(sc_bufs.as_slice());
    Ok((
        out,
        crate::nd::EncodeStats {
            chosen_plan: plan_stats,
            subchunk_shape: sc_stats,
            num_subchunks,
            mode_all_nodata: cnt_all_nodata,
            mode_constant: cnt_constant,
            mode_raw: cnt_raw,
            mode_lp: cnt_lp,
            mode_dithered: cnt_dithered,
            dither_chunk_key: dither_key_opt,
        },
    ))
}
/// Verified `Tolerance::LosslessUnsignedZero` array encoder: canonicalizes non-nodata `-0.0 -> +0.0`
/// and encodes bit-exactly via `encode_array_lossless`!
pub(crate) fn encode_array_lossless_unsigned_zero_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &crate::nd::EncodeConfig,
) -> (res: Result<(Vec<u8>, crate::nd::EncodeStats), crate::error::LpcodecError>)
    ensures
        (dtype.is_float_spec() && crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config))
            ==> res.is_ok(),
        match res {
            Ok((encoded, stats)) => {
                dtype.is_float_spec()
                && shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                && ({
                    let num_elems = shape_prod_spec(shape@, shape@.len() as int) as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    crate::decoder::spec_decode_array(encoded@, max_elems)
                                        == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> ({
                                    let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                    let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                    r1 == (if nd.is_nodata_raw_spec(dtype, r0) {
                                        r0
                                    } else {
                                        crate::quant::canonicalize_float_zero_raw_spec(dtype, r0)
                                    })
                                }))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    if !dtype.is_float() {
        return Err(LpcodecError::InvalidConfig(
            "Tolerance::LosslessUnsignedZero requires a floating-point dtype",
        ));
    }
    let num_elems = validate_encode_shape_and_len(data, dtype, shape, config)?;
    let nodata = config.nodata.normalize_for_dtype(dtype);
    let bw = dtype.byte_width();
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            ((num_elems * bw) as nat) as int, bw as int, num_elems as int, 0int,
        );
    }
    let canon = crate::quant::canonicalize_float_zeros_buffer(data, dtype, nodata)?;
    let ll_cfg = clone_config_lossless(config);
    proof {
        if crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config) {
            assert(crate::nd::valid_lossless_encode_input(canon@, dtype, shape@, ll_cfg));
        }
    }
    let (encoded, stats) = encode_array_lossless(canon.as_slice(), dtype, shape, &ll_cfg)?;
    proof {
        assert(data@.len() / (bw as nat) == num_elems as nat);
        assert(canon@.len() == data@.len());
    }
    Ok((encoded, stats))
}

/// Verified `Tolerance::RelativeUnsignedZero { keepbits }` array encoder: canonicalizes non-nodata
/// `-0.0 -> +0.0` and delegates to `encode_array_relative_verified`!
pub(crate) fn encode_array_relative_unsigned_zero_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &crate::nd::EncodeConfig,
    keepbits: u32,
) -> (res: Result<(Vec<u8>, crate::nd::EncodeStats), crate::error::LpcodecError>)
    ensures
        (dtype.is_float_spec() && crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config))
            ==> res.is_ok(),
        match res {
            Ok((encoded, stats)) => {
                dtype.is_float_spec()
                && shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                && ({
                    let num_elems = shape_prod_spec(shape@, shape@.len() as int) as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    crate::decoder::spec_decode_array(encoded@, max_elems)
                                        == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> ({
                                    let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                    let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                    crate::quant::float_rel_elem_ok(
                                        dtype,
                                        nd,
                                        if nd.is_nodata_raw_spec(dtype, r0) {
                                            r0
                                        } else {
                                            crate::quant::canonicalize_float_zero_raw_spec(dtype, r0)
                                        },
                                        r1,
                                        keepbits,
                                    )
                                }))
                            && crate::dither::chunk_rel_dither_integrity_spec(
                                data@, dec_bytes, dtype, nd, shape@, stats.subchunk_shape@,
                                keepbits, false, config.exact_special_bits, config.dither, stats.dither_chunk_key,
                            )
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    encode_array_relative_unsigned_zero_with_plan_verified(data, dtype, shape, config, keepbits, None)
}

pub(crate) fn encode_array_relative_unsigned_zero_with_plan_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &crate::nd::EncodeConfig,
    keepbits: u32,
    sc_plan: Option<&[crate::dither::SubchunkDither]>,
) -> (res: Result<(Vec<u8>, crate::nd::EncodeStats), crate::error::LpcodecError>)
    ensures
        (sc_plan.is_none()
            && dtype.is_float_spec()
            && crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config))
            ==> res.is_ok(),
        match res {
            Ok((encoded, stats)) => {
                dtype.is_float_spec()
                && shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                && ({
                    let num_elems = shape_prod_spec(shape@, shape@.len() as int) as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    crate::decoder::spec_decode_array(encoded@, max_elems)
                                        == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> ({
                                    let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                    let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                    crate::quant::float_rel_elem_ok(
                                        dtype,
                                        nd,
                                        if nd.is_nodata_raw_spec(dtype, r0) {
                                            r0
                                        } else {
                                            crate::quant::canonicalize_float_zero_raw_spec(dtype, r0)
                                        },
                                        r1,
                                        keepbits,
                                    )
                                }))
                            && (sc_plan.is_none() ==> crate::dither::chunk_rel_dither_integrity_spec(
                                data@, dec_bytes, dtype, nd, shape@, stats.subchunk_shape@,
                                keepbits, false, config.exact_special_bits, config.dither, stats.dither_chunk_key,
                            ))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    if !dtype.is_float() {
        return Err(LpcodecError::InvalidConfig(
            "Tolerance::RelativeUnsignedZero requires a floating-point dtype",
        ));
    }
    let num_elems = validate_encode_shape_and_len(data, dtype, shape, config)?;
    let nodata = config.nodata.normalize_for_dtype(dtype);
    let bw = dtype.byte_width();
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            ((num_elems * bw) as nat) as int, bw as int, num_elems as int, 0int,
        );
    }
    let canon = crate::quant::canonicalize_float_zeros_buffer(data, dtype, nodata)?;
    proof {
        if crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config) {
            assert(crate::nd::valid_encode_input_shape_spec(canon@, dtype, shape@, *config));
        }
    }
    let (encoded, stats) = encode_array_relative_with_plan_verified(
        canon.as_slice(), dtype, shape, config, keepbits, sc_plan,
    )?;
    proof {
        assert(data@.len() / (bw as nat) == num_elems as nat);
        assert(canon@.len() == data@.len());
        if sc_plan.is_none()
            && num_elems > 0
            && matches!(
                config.dither,
                crate::dither::DitherMode::AutoWithRelative
                    | crate::dither::DitherMode::SeededWithRelative(_)
            )
        {
            let (_, _, dec_bytes) = crate::decoder::spec_decode_array(encoded@, num_elems).unwrap();
            let bwi = bw as int;
            let ck = stats.dither_chunk_key.unwrap();
            let grid_seq = crate::tile_proof::grid_dims_spec(shape@, stats.subchunk_shape@);
            let csc_seq = crate::tile_proof::clamped_sc_spec(shape@, stats.subchunk_shape@);
            assert forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi)]
                0 <= i < num_elems as int
            implies ({
                let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bwi);
                let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi);
                let tid = crate::tile_proof::elem_tile_id_spec(shape@, grid_seq, csc_seq, i as nat);
                let orig = crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tid);
                let clip = crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, tid);
                let loc = crate::tile_proof::tile_local_idx_spec(shape@, orig, clip, i as nat);
                let sc_key = crate::dither::derive_subchunk_key_spec(ck, tid as u64);
                crate::dither::float_rel_elem_dither_or_exact_spec(
                    dtype, nodata, r0, r1, keepbits, false, sc_key, loc,
                )
                && ((keepbits <= 50u32
                    && add(keepbits, 2u32) <= crate::quant::float_mant_bits_spec(dtype)
                    && matches!(nodata, NodataValue::None | NodataValue::FloatNaN)
                    && config.exact_special_bits.is_none())
                    ==> (
                        r1 == crate::dither::float_rel_dither_pure_elem_spec(
                            dtype, nodata, r0, keepbits, false, crate::dither::dither_u64_at_spec(sc_key, loc),
                        )
                        && ((!nodata.is_nodata_raw_spec(dtype, r0)
                            && crate::dither::float_rel_in_active_octave_spec(dtype, r0, keepbits))
                            ==> crate::dither::float_rel_elem_dither_active_spec(
                                dtype, nodata, r1, keepbits, sc_key, loc,
                            ))
                    ))
            }) by {
                let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bwi);
                let rc = crate::dtype::le_bytes_to_u64_spec(canon@, dtype, i * bwi);
                let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi);
                let _ = crate::dtype::le_bytes_to_u64_spec(canon@, dtype, i * bwi);
                let _ = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi);
                assert(((i + 1) * bwi) <= (num_elems as int) * bwi) by (nonlinear_arith)
                    requires 0 <= i < num_elems as int, bwi >= 1;
                match dtype {
                    Dtype::F16 | Dtype::BF16 => {
                        let b0 = data@[i * bwi];
                        let b1 = data@[i * bwi + 1];
                        assert((((b0 as u64) | ((b1 as u64) << 8u64)) & 0xFFFFu64)
                            == ((b0 as u64) | ((b1 as u64) << 8u64)))
                            by (bit_vector);
                    }
                    Dtype::F32 => {
                        let b0 = data@[i * bwi];
                        let b1 = data@[i * bwi + 1];
                        let b2 = data@[i * bwi + 2];
                        let b3 = data@[i * bwi + 3];
                        assert((((b0 as u64) | ((b1 as u64) << 8u64) | ((b2 as u64) << 16u64) | ((b3 as u64) << 24u64)) & 0xFFFF_FFFFu64)
                            == ((b0 as u64) | ((b1 as u64) << 8u64) | ((b2 as u64) << 16u64) | ((b3 as u64) << 24u64)))
                            by (bit_vector);
                    }
                    _ => {
                        assert((r0 & 0xFFFF_FFFF_FFFF_FFFFu64) == r0) by (bit_vector);
                    }
                }
                assert((r0 & dtype.width_mask_spec()) == r0);
                let tid = crate::tile_proof::elem_tile_id_spec(shape@, grid_seq, csc_seq, i as nat);
                let orig = crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tid);
                let clip = crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, tid);
                let loc = crate::tile_proof::tile_local_idx_spec(shape@, orig, clip, i as nat);
                let sc_key = crate::dither::derive_subchunk_key_spec(ck, tid as u64);
                if matches!(nodata, NodataValue::None | NodataValue::FloatNaN) {
                    crate::dither::lemma_float_rel_pure_elem_unsigned_zero_eq(
                        dtype, nodata, r0, rc, keepbits, crate::dither::dither_u64_at_spec(sc_key, loc),
                    );
                }
                if 2u64 <= crate::quant::float_exp_spec(dtype, r0) {
                    assert(!crate::quant::float_is_zero_spec(dtype, r0));
                    assert(rc == r0);
                } else if rc != r0 {
                    assert(!nodata.is_nodata_raw_spec(dtype, r0));
                    assert(crate::quant::float_is_zero_spec(dtype, r0));
                    assert(rc == 0u64);
                }
            };
        }
    }
    Ok((encoded, stats))
}

fn clone_config_lossless(config: &crate::nd::EncodeConfig) -> (res: crate::nd::EncodeConfig)
    ensures
        res.nodata == config.nodata,
        matches!(res.tolerance, crate::quant::Tolerance::Lossless),
        match (config.subchunk_shape, res.subchunk_shape) {
            (None, None) => true,
            (Some(s1), Some(s2)) => s2@ == s1@,
            _ => false,
        },
        match (config.order_strategy, res.order_strategy) {
            (crate::order::OrderStrategy::Fixed(p1), crate::order::OrderStrategy::Fixed(p2)) => {
                p2.perm_spec() == p1.perm_spec()
                && p2.groups_spec() == p1.groups_spec()
                && forall|n: nat| #[trigger] p1.wf(n) ==> p2.wf(n)
            }
            (crate::order::OrderStrategy::GreedyCorr, crate::order::OrderStrategy::GreedyCorr) => true,
            (crate::order::OrderStrategy::GreedyForward, crate::order::OrderStrategy::GreedyForward) => true,
            (crate::order::OrderStrategy::Exhaustive, crate::order::OrderStrategy::Exhaustive) => true,
            _ => false,
        },
{
    let order_strategy = match &config.order_strategy {
        crate::order::OrderStrategy::Fixed(p) => {
            crate::order::OrderStrategy::Fixed(p.clone_verified())
        }
        crate::order::OrderStrategy::GreedyCorr => crate::order::OrderStrategy::GreedyCorr,
        crate::order::OrderStrategy::GreedyForward => crate::order::OrderStrategy::GreedyForward,
        crate::order::OrderStrategy::Exhaustive => crate::order::OrderStrategy::Exhaustive,
    };
    let subchunk_shape = match &config.subchunk_shape {
        Some(s) => Some(clone_usize_slice_exec(s.as_slice())),
        None => None,
    };
    let max_subchunk_shape = match &config.max_subchunk_shape {
        Some(s) => Some(clone_usize_slice_exec(s.as_slice())),
        None => None,
    };
    crate::nd::EncodeConfig {
        nodata: config.nodata,
        order_strategy,
        subchunk_shape,
        max_subchunk_shape,
        subchunk_target_elems: config.subchunk_target_elems,
        order_sample_subchunks: config.order_sample_subchunks,
        tolerance: crate::quant::Tolerance::Lossless,
        enable_decimal_float: config.enable_decimal_float,
        enable_sign_mag_float: config.enable_sign_mag_float,
        enable_corr_aware_subchunk: config.enable_corr_aware_subchunk,
        enable_rice: config.enable_rice,
        enable_slice_k: config.enable_slice_k,
        enable_sparse_bg: config.enable_sparse_bg,
        dither: crate::dither::DitherMode::None,
        preserve_signed_zero: None,
        preserve_zero_in_lossy: true,
        exact_special_bits: None,
        num_threads: config.num_threads,
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_tile_int_abs_at(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    clipped: &[usize],
    num_elems: usize,
    chosen_plan: &DimPlan,
    nodata: NodataValue,
    int_step: u64,
    dither_key_opt: Option<[u32; 4]>,
    sc_plan: Option<&[crate::dither::SubchunkDither]>,
    tile_idx: usize,
    config: &crate::nd::EncodeConfig,
    Ghost(grid_seq): Ghost<Seq<usize>>,
    Ghost(csc_seq): Ghost<Seq<usize>>,
) -> (res: Result<(u64, Vec<u8>, Ghost<Seq<u64>>, Ghost<Seq<u64>>), crate::error::LpcodecError>)
    requires
        shape@.len() <= 15,
        !dtype.is_float_spec(),
        crate::quant::int_step_valid_for_dtype_spec(dtype, int_step),
        1u64 <= int_step && int_step <= dtype.width_mask_spec(),
        chosen_plan.wf(shape@.len()),
        nodata.wf_for_dtype_spec(dtype),
        num_elems > 0,
        num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
        num_elems as nat == shape_suffix_prod(shape@, 0),
        data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        data@.len() <= (usize::MAX / 16) as nat,
        full_strides@.len() == shape@.len(),
        origin@.len() == shape@.len(),
        clipped@.len() == shape@.len(),
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] clipped@[d] >= 1
            && (origin@[d] as nat) + (clipped@[d] as nat) <= (shape@[d] as nat),
        origin@ == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tile_idx as nat),
        clipped@ == crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, tile_idx as nat),
    ensures
        (data@.len() < u32::MAX as nat) ==> res.is_ok(),
        match res {
            Ok((_mode, sc_bytes, orig_g, dec_g)) => {
                1 <= sc_bytes@.len() <= u32::MAX as usize
                && orig_g@.len() == shape_suffix_prod(clipped@, 0)
                && dec_g@.len() == orig_g@.len()
                && sc_bytes@.len() <= 1 + orig_g@.len() * (dtype.byte_width_spec() as nat)
                && spec_decode_one_subchunk_seq(
                    sc_bytes@,
                    clipped@,
                    chosen_plan.perm_spec(),
                    chosen_plan.groups_spec(),
                    dtype,
                    nodata,
                    default_nodata_bits_spec(dtype, nodata),
                ) == Some(dec_g@)
                && extracted_tile_ok_spec(orig_g@, data@, shape@, grid_seq, csc_seq, dtype, tile_idx as nat)
                && crate::dither::tile_int_abs_dither_integrity_spec(
                    dtype, orig_g@, dec_g@, dither_key_opt, sc_plan.is_none(), tile_idx as nat,
                )
                && forall|j: int| #![trigger dec_g@[j]] 0 <= j < dec_g@.len() ==>
                    crate::quant::int_abs_elem_ok(dtype, nodata, orig_g@[j], dec_g@[j], int_step)
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    proof {
        crate::tile_proof::lemma_establish_tile_valid(shape@, full_strides@, origin@, clipped@, num_elems);
        lemma_shape_prod_eq_suffix_prod(clipped@);
        crate::order::lemma_suffix_prod_pos(clipped@, 0);
        crate::order::lemma_suffix_prod_mono_pointwise(clipped@, shape@, 0);
    }
    let raw = crate::tile_proof::extract_subchunk_raw_verified(
        data, dtype, shape, full_strides, origin, clipped, num_elems,
    )?;
    proof {
        let bw_n = dtype.byte_width_spec() as nat;
        let rlen = raw@.len();
        assert(rlen >= 1 && rlen <= num_elems as nat);
        assert(rlen * bw_n <= (num_elems as nat) * bw_n) by (nonlinear_arith)
            requires rlen <= num_elems as nat, bw_n >= 1;
        assert(rlen <= data@.len()) by (nonlinear_arith)
            requires rlen * bw_n <= data@.len(), bw_n >= 1;
        assert(rlen <= ((isize::MAX as usize) / 8) as nat);
        assert(1 + rlen * bw_n <= (usize::MAX / 8) as nat);
        assert(extracted_tile_ok_spec(raw@, data@, shape@, grid_seq, csc_seq, dtype, tile_idx as nat)) by {
            reveal(extracted_tile_ok_spec);
        };
    }
    let tile_dither = crate::dither::resolve_tile_dither(dither_key_opt, sc_plan, tile_idx);
    let (mode, sc_bytes, Ghost(dec_tile)) = match tile_dither {
        crate::dither::SubchunkDither::LosslessPassthrough => {
            let (lm, lb) = encode_one_subchunk_lossless(
                raw.as_slice(),
                clipped,
                chosen_plan,
                dtype,
                nodata,
                false,
                0,
                config.enable_rice,
                config.enable_slice_k,
                config.enable_sparse_bg,
            );
            proof {
                assert forall|k: int| #![trigger raw@[k]] 0 <= k < raw@.len() implies
                    crate::quant::int_abs_elem_ok(dtype, nodata, raw@[k], raw@[k], int_step)
                by {};
            }
            (lm, lb, Ghost(raw@))
        }
        crate::dither::SubchunkDither::Key(sc_key) => {
            if int_step >= 3 && (int_step & 1) == 1 {
                crate::dither::encode_one_subchunk_int_dither_verified(
                    raw.as_slice(),
                    clipped,
                    chosen_plan,
                    dtype,
                    nodata,
                    int_step,
                    sc_key,
                    config.exact_special_bits,
                    config.enable_rice,
                    config.enable_slice_k,
                    config.enable_sparse_bg,
                )
            } else {
                // Lossless (`int_step == 1`) or non-odd step: encode losslessly (`dec_tile == raw@`),
                // never falling through to undithered quantization!
                let (lm, lb) = encode_one_subchunk_lossless(
                    raw.as_slice(),
                    clipped,
                    chosen_plan,
                    dtype,
                    nodata,
                    false,
                    0,
                    config.enable_rice,
                    config.enable_slice_k,
                    config.enable_sparse_bg,
                );
                proof {
                    assert forall|k: int| #![trigger raw@[k]] 0 <= k < raw@.len() implies
                        crate::quant::int_abs_elem_ok(dtype, nodata, raw@[k], raw@[k], int_step)
                    by {};
                }
                (lm, lb, Ghost(raw@))
            }
        }
        crate::dither::SubchunkDither::Undithered => {
            let mut has_exact_spec = false;
            if int_step >= 2 {
                if let Some(sb) = config.exact_special_bits {
                    let sb_m = sb & dtype.width_mask();
                    let mut si = 0usize;
                    while si < raw.len()
                        invariant
                            0 <= si <= raw@.len(),
                        decreases raw@.len() - si,
                    {
                        if raw[si] == sb_m && !nodata.is_nodata_raw(dtype, raw[si]) {
                            has_exact_spec = true;
                        }
                        si += 1;
                    }
                }
            }
            if has_exact_spec {
                let sb_m = config.exact_special_bits.unwrap_or(0) & dtype.width_mask();
                let mut mixed: Vec<u64> = Vec::with_capacity(raw.len());
                let mut mi: usize = 0;
                while mi < raw.len()
                    invariant
                        0 <= mi <= raw@.len(),
                        !dtype.is_float_spec(),
                        crate::quant::int_step_valid_for_dtype_spec(dtype, int_step),
                        2u64 <= int_step && int_step <= dtype.width_mask_spec(),
                        mixed@.len() == mi,
                        forall|k: int| #![trigger raw@[k]] 0 <= k < raw@.len() ==>
                            (raw@[k] & dtype.width_mask_spec()) == raw@[k],
                        forall|k: int| #![trigger raw@[k]] #![trigger mixed@[k]] 0 <= k < mi ==> (
                            (mixed@[k] & dtype.width_mask_spec()) == mixed@[k]
                            && crate::quant::int_abs_elem_ok(dtype, nodata, raw@[k], mixed@[k], int_step)
                        ),
                    decreases raw@.len() - mi,
                {
                    let r = raw[mi];
                    if nodata.is_nodata_raw(dtype, r) || r == sb_m {
                        mixed.push(r);
                    } else {
                        let q = crate::quant::int_quant_forward(dtype, r, int_step);
                        let rh = crate::quant::int_quant_inverse(dtype, q, int_step);
                        proof {
                            crate::quant::lemma_int_quant_props(dtype, r, int_step);
                        }
                        mixed.push(rh);
                    }
                    mi += 1;
                }
                let (lm, lb) = encode_one_subchunk_lossless(
                    mixed.as_slice(),
                    clipped,
                    chosen_plan,
                    dtype,
                    nodata,
                    false,
                    0,
                    config.enable_rice,
                    config.enable_slice_k,
                    config.enable_sparse_bg,
                );
                (lm, lb, Ghost(mixed@))
            } else {
                encode_one_subchunk_int_step_verified(
                    raw.as_slice(),
                    clipped,
                    chosen_plan,
                    dtype,
                    nodata,
                    int_step,
                    config.enable_rice,
                    config.enable_slice_k,
                    config.enable_sparse_bg,
                )
            }
        }
    };
    if sc_bytes.len() > u32::MAX as usize {
        proof {
            assert(sc_bytes@.len() <= 1 + raw@.len() * (dtype.byte_width_spec() as nat));
            assert(raw@.len() * (dtype.byte_width_spec() as nat) <= data@.len());
            assert(data@.len() >= u32::MAX as nat);
        }
        return Err(LpcodecError::InvalidConfig("single subchunk exceeds 4 GiB limit"));
    }
    Ok((mode, sc_bytes, Ghost(raw@), Ghost(dec_tile)))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments)]
fn encode_nonempty_subchunks_int_abs(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    sc_shape: &[usize],
    nodata: NodataValue,
    chosen_plan: &DimPlan,
    config: &crate::nd::EncodeConfig,
    num_elems: usize,
    int_step: u64,
    sc_plan: Option<&[crate::dither::SubchunkDither]>,
) -> (res: Result<
    (
        Vec<Vec<u8>>,
        Ghost<Seq<Seq<u8>>>,
        Ghost<Seq<Seq<u64>>>,
        Ghost<Seq<Seq<u64>>>,
        usize,
        usize,
        usize,
        usize,
        usize,
        Option<[u32; 4]>,
    ),
    crate::error::LpcodecError,
>)
    requires
        !dtype.is_float_spec(),
        crate::quant::int_step_valid_for_dtype_spec(dtype, int_step),
        1u64 <= int_step && int_step <= dtype.width_mask_spec(),
        shape@.len() <= 15,
        sc_shape@.len() == shape@.len(),
        chosen_plan.wf(shape@.len()),
        nodata.wf_for_dtype_spec(dtype),
        num_elems > 0,
        num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
        data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        data@.len() <= (usize::MAX / 16) as nat,
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] <= u32::MAX as usize,
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] sc_shape@[d] >= 1 && sc_shape@[d] <= u32::MAX as usize,
    ensures
        (sc_plan.is_none() && data@.len() < u32::MAX as nat) ==> res.is_ok(),
        match res {
            Ok((sc_bufs, sc_seqs_g, orig_tiles_g, dec_tiles_g, num_subchunks, _, _, _, _, dck)) => {
                let grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
                let csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
                let def_nd = default_nodata_bits_spec(dtype, nodata);
                let lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
                num_subchunks >= 1
                && (num_subchunks as nat) <= (num_elems as nat)
                && num_subchunks as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, shape@.len() as int)
                && num_subchunks as nat == shape_suffix_prod(grid_seq, 0)
                && sc_bufs@.len() == num_subchunks
                && sc_seqs_g@.len() == num_subchunks
                && orig_tiles_g@.len() == num_subchunks
                && dec_tiles_g@.len() == num_subchunks
                && crate::decoder::seq_usize_prefix_sum(lens, num_subchunks as int)
                    <= (num_subchunks as nat) + data@.len()
                && (sc_plan.is_none() ==> (
                    (matches!(config.dither, crate::dither::DitherMode::None) ==> dck.is_none())
                    && (!matches!(config.dither, crate::dither::DitherMode::None) ==> dck.is_some())
                    && (match config.dither {
                        crate::dither::DitherMode::Seeded(k) | crate::dither::DitherMode::SeededWithRelative(k) => dck == Some(k),
                        _ => true,
                    })
                ))
                && forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==> (
                    1 <= sc_bufs@[k]@.len() <= u32::MAX as usize
                    && sc_seqs_g@[k] == sc_bufs@[k]@
                    && dec_tiles_g@[k].len() == orig_tiles_g@[k].len()
                    && spec_decode_one_subchunk_seq(
                        sc_seqs_g@[k],
                        crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                        chosen_plan.perm_spec(),
                        chosen_plan.groups_spec(),
                        dtype,
                        nodata,
                        def_nd,
                    ) == Some(dec_tiles_g@[k])
                    && crate::dither::tile_int_abs_dither_integrity_spec(
                        dtype, orig_tiles_g@[k], dec_tiles_g@[k], dck, sc_plan.is_none(), k as nat,
                    )
                    && forall|j: int| #![trigger dec_tiles_g@[k][j]] 0 <= j < dec_tiles_g@[k].len() ==>
                        crate::quant::int_abs_elem_ok(dtype, nodata, orig_tiles_g@[k][j], dec_tiles_g@[k][j], int_step)
                )
                && forall|k: int| #![trigger orig_tiles_g@[k]] 0 <= k < orig_tiles_g@.len() ==>
                    extracted_tile_ok_spec(orig_tiles_g@[k], data@, shape@, grid_seq, csc_seq, dtype, k as nat)
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    let ndim = shape.len();
    proof {
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape@, ndim as int);
        crate::tile_proof::lemma_grid_tile_count_le_shape_prod(shape@, sc_shape@, ndim as int);
    }
    let mut grid = crate::decoder::SubchunkGrid::new(shape, sc_shape)?;
    let num_subchunks = grid.total_tiles;
    proof {
        lemma_shape_prod_eq_suffix_prod(shape@);
        crate::decoder::lemma_grid_tile_count_pos_pub(shape@, sc_shape@, ndim as int);
    }
    let full_strides = crate::order::compute_strides_checked(shape).unwrap();
    let ghost grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
    let ghost csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
    let ghost def_nd = default_nodata_bits_spec(dtype, nodata);

    let mut origin: Vec<usize> = Vec::with_capacity(ndim);
    let mut clipped: Vec<usize> = Vec::with_capacity(ndim);
    let mut oi: usize = 0;
    while oi < ndim
        invariant
            0 <= oi <= ndim,
            origin@.len() == oi,
            clipped@.len() == oi,
        decreases ndim - oi,
    {
        origin.push(0);
        clipped.push(0);
        oi += 1;
    }

    let mut sc_bufs: Vec<Vec<u8>> = Vec::with_capacity(num_subchunks);
    let ghost mut sc_seqs_acc: Seq<Seq<u8>> = Seq::empty();
    let ghost mut orig_tiles_acc: Seq<Seq<u64>> = Seq::empty();
    let ghost mut dec_tiles_acc: Seq<Seq<u64>> = Seq::empty();
    let mut cnt_all_nodata: usize = 0;
    let mut cnt_constant: usize = 0;
    let mut cnt_raw: usize = 0;
    let mut cnt_lp: usize = 0;
    if let Some(dp) = sc_plan {
        if dp.len() != num_subchunks {
            return Err(LpcodecError::InvalidConfig(
                "subchunk_dither slice length does not match subchunk count",
            ));
        }
    }
    let dither_key_opt: Option<[u32; 4]> = if sc_plan.is_some() {
        None
    } else {
        match config.dither {
            crate::dither::DitherMode::None => None,
            crate::dither::DitherMode::Auto | crate::dither::DitherMode::AutoWithRelative => {
                Some(crate::dither::auto_dither_key_hint(data))
            }
            crate::dither::DitherMode::Seeded(k) | crate::dither::DitherMode::SeededWithRelative(k) => {
                Some(k)
            }
        }
    };

    let eff_threads = crate::par::effective_threads(config.num_threads, num_elems);
    if eff_threads > 1 && num_subchunks > 1 {
        let tile_coords = collect_tile_coords_verified(shape, sc_shape)?;
        let tc_ref = tile_coords.as_slice();
        let fs_ref = full_strides.as_slice();
        let par_slots = crate::par::run(
            num_subchunks,
            eff_threads,
            &|k: usize| -> (r: Result<(u64, Vec<u8>, Ghost<Seq<u64>>, Ghost<Seq<u64>>), LpcodecError>)
                requires
                    k < num_subchunks,
                ensures
                    (data@.len() < u32::MAX as nat) ==> r.is_ok(),
                    match r {
                        Ok((_mode, sc_bytes, orig_g, dec_g)) => {
                            1 <= sc_bytes@.len() <= u32::MAX as usize
                            && orig_g@.len() == shape_suffix_prod(tc_ref@[k as int].clip_seq(ndim), 0)
                            && dec_g@.len() == orig_g@.len()
                            && sc_bytes@.len() <= 1 + orig_g@.len() * (dtype.byte_width_spec() as nat)
                            && spec_decode_one_subchunk_seq(
                                sc_bytes@,
                                tc_ref@[k as int].clip_seq(ndim),
                                chosen_plan.perm_spec(),
                                chosen_plan.groups_spec(),
                                dtype,
                                nodata,
                                def_nd,
                            ) == Some(dec_g@)
                            && extracted_tile_ok_spec(orig_g@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                            && crate::dither::tile_int_abs_dither_integrity_spec(
                                dtype, orig_g@, dec_g@, dither_key_opt, sc_plan.is_none(), k as nat,
                            )
                            && forall|j: int| #![trigger dec_g@[j]] 0 <= j < dec_g@.len() ==>
                                crate::quant::int_abs_elem_ok(dtype, nodata, orig_g@[j], dec_g@[j], int_step)
                        }
                        Err(_) => true,
                    },
            {
                let tc = &tc_ref[k];
                let os = crate::decoder::orig_slice(tc, ndim);
                let cs = crate::decoder::clip_slice(tc, ndim);
                encode_tile_int_abs_at(
                    data, dtype, shape, fs_ref, os, cs,
                    num_elems, chosen_plan, nodata, int_step, dither_key_opt, sc_plan, k, config,
                    Ghost(grid_seq), Ghost(csc_seq),
                )
            },
        );
        let mut rev_slots = crate::decoder::reverse_vec(par_slots);
        let mut si: usize = 0;
        while si < num_subchunks
            invariant
                0 <= si <= num_subchunks,
                num_subchunks >= 1,
                (num_subchunks as nat) <= (num_elems as nat),
                num_subchunks as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, ndim as int),
                num_subchunks as nat == shape_suffix_prod(grid_seq, 0),
                tile_coords@.len() == num_subchunks,
                rev_slots@.len() == num_subchunks - si,
                ndim == shape@.len(),
                ndim <= 15,
                sc_shape@.len() == ndim,
                chosen_plan.wf(ndim as nat),
                nodata.wf_for_dtype_spec(dtype),
                !dtype.is_float_spec(),
                crate::quant::int_step_valid_for_dtype_spec(dtype, int_step),
                1u64 <= int_step && int_step <= dtype.width_mask_spec(),
                num_elems > 0,
                num_elems as nat == shape_prod_spec(shape@, ndim as int),
                num_elems as nat == shape_suffix_prod(shape@, 0),
                data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
                data@.len() <= (usize::MAX / 16) as nat,
                full_strides@.len() == ndim,
                forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
                grid_seq == crate::tile_proof::grid_dims_spec(shape@, sc_shape@),
                csc_seq == crate::tile_proof::clamped_sc_spec(shape@, sc_shape@),
                def_nd == default_nodata_bits_spec(dtype, nodata),
                sc_bufs@.len() == si,
                sc_seqs_acc.len() == si,
                orig_tiles_acc.len() == si,
                dec_tiles_acc.len() == si,
                forall|k: int| #![trigger tile_coords@[k]] 0 <= k < num_subchunks ==> (
                    tile_coords@[k].orig_seq(ndim) == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, k as nat)
                    && tile_coords@[k].clip_seq(ndim) == crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat)
                    && forall|d: int| 0 <= d < ndim ==> #[trigger] tile_coords@[k].clip_seq(ndim)[d] >= 1
                        && (tile_coords@[k].orig_seq(ndim)[d] as nat) + (tile_coords@[k].clip_seq(ndim)[d] as nat) <= (shape@[d] as nat)
                ),
                forall|j: int| #![trigger rev_slots@[j]] 0 <= j < rev_slots@.len() ==> ({
                    let k: int = num_subchunks as int - 1 - j;
                    match rev_slots@[j] {
                        Some(r) => ((data@.len() < u32::MAX as nat) ==> r.is_ok()) && match r {
                            Ok((_mode, sc_bytes, orig_g, dec_g)) => {
                                1 <= sc_bytes@.len() <= u32::MAX as usize
                                && orig_g@.len() == shape_suffix_prod(tile_coords@[k].clip_seq(ndim), 0)
                                && dec_g@.len() == orig_g@.len()
                                && sc_bytes@.len() <= 1 + orig_g@.len() * (dtype.byte_width_spec() as nat)
                                && spec_decode_one_subchunk_seq(
                                    sc_bytes@,
                                    tile_coords@[k].clip_seq(ndim),
                                    chosen_plan.perm_spec(),
                                    chosen_plan.groups_spec(),
                                    dtype,
                                    nodata,
                                    def_nd,
                                ) == Some(dec_g@)
                                && extracted_tile_ok_spec(orig_g@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                                && crate::dither::tile_int_abs_dither_integrity_spec(
                                    dtype, orig_g@, dec_g@, dither_key_opt, sc_plan.is_none(), k as nat,
                                )
                                && forall|jj: int| #![trigger dec_g@[jj]] 0 <= jj < dec_g@.len() ==>
                                    crate::quant::int_abs_elem_ok(dtype, nodata, orig_g@[jj], dec_g@[jj], int_step)
                            }
                            Err(_) => true,
                        },
                        None => true,
                    }
                }),
                crate::decoder::seq_usize_prefix_sum(
                    Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize),
                    sc_bufs@.len() as int,
                ) <= (si as nat)
                    + crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, si as nat)
                        * (dtype.byte_width_spec() as nat),
                forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==> (
                    1 <= sc_bufs@[k]@.len() <= u32::MAX as usize
                    && sc_seqs_acc[k] == sc_bufs@[k]@
                    && dec_tiles_acc[k].len() == orig_tiles_acc[k].len()
                    && spec_decode_one_subchunk_seq(
                        sc_seqs_acc[k],
                        crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                        chosen_plan.perm_spec(),
                        chosen_plan.groups_spec(),
                        dtype,
                        nodata,
                        def_nd,
                    ) == Some(dec_tiles_acc[k])
                    && crate::dither::tile_int_abs_dither_integrity_spec(
                        dtype, orig_tiles_acc[k], dec_tiles_acc[k], dither_key_opt, sc_plan.is_none(), k as nat,
                    )
                    && forall|j: int| #![trigger dec_tiles_acc[k][j]] 0 <= j < dec_tiles_acc[k].len() ==>
                        crate::quant::int_abs_elem_ok(dtype, nodata, orig_tiles_acc[k][j], dec_tiles_acc[k][j], int_step)
                ),
                forall|k: int| #![trigger orig_tiles_acc[k]] 0 <= k < orig_tiles_acc.len() ==>
                    extracted_tile_ok_spec(orig_tiles_acc[k], data@, shape@, grid_seq, csc_seq, dtype, k as nat),
            decreases num_subchunks - si,
        {
            proof {
                assert(num_subchunks as int - 1 - (rev_slots@.len() - 1) == si as int);
            }
            let tc = &tile_coords[si];
            let os = crate::decoder::orig_slice(tc, ndim);
            let cs = crate::decoder::clip_slice(tc, ndim);
            let slot = rev_slots.pop().unwrap();
            let (mode, sc_bytes, Ghost(orig_seq), Ghost(dec_tile)) = match slot {
                Some(r) => r?,
                None => encode_tile_int_abs_at(
                    data, dtype, shape, full_strides.as_slice(), os, cs,
                    num_elems, chosen_plan, nodata, int_step, dither_key_opt, sc_plan, si, config,
                    Ghost(grid_seq), Ghost(csc_seq),
                )?,
            };
            let ghost sc_seq = sc_bytes@;
            let ghost pre_bufs = sc_bufs@;
            let ghost pre_lens = Seq::new(pre_bufs.len(), |i: int| pre_bufs[i]@.len() as usize);
            sc_bufs.push(sc_bytes);
            proof {
                assert(sc_bufs@ =~= pre_bufs.push(sc_bufs@[pre_bufs.len() as int]));
                let new_lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
                assert(new_lens =~= pre_lens.push(sc_seq.len() as usize));
                lemma_prefix_sum_push_local(pre_lens, sc_seq.len() as usize);
                let bw_n = dtype.byte_width_spec() as nat;
                let t_prev = crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, si as nat);
                let t_cur = shape_suffix_prod(cs@, 0);
                assert(t_cur == orig_seq.len());
                assert((t_prev + t_cur) * bw_n == t_prev * bw_n + t_cur * bw_n) by (nonlinear_arith);
                assert(crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, (si + 1) as nat)
                    == t_prev + t_cur);
                sc_seqs_acc = sc_seqs_acc.push(sc_seq);
                orig_tiles_acc = orig_tiles_acc.push(orig_seq);
                dec_tiles_acc = dec_tiles_acc.push(dec_tile);
            }
            if mode == SC_MODE_ALL_NODATA {
                cnt_all_nodata = cnt_all_nodata.saturating_add(1);
            } else if mode == SC_MODE_CONSTANT {
                cnt_constant = cnt_constant.saturating_add(1);
            } else if mode == SC_MODE_RAW {
                cnt_raw = cnt_raw.saturating_add(1);
            } else if mode == SC_MODE_LP {
                cnt_lp = cnt_lp.saturating_add(1);
            }
            si += 1;
        }
        proof {
            crate::tile_proof::lemma_tile_elems_sum_eq_total(shape@, grid_seq, csc_seq);
        }
        return Ok((
            sc_bufs,
            Ghost(sc_seqs_acc),
            Ghost(orig_tiles_acc),
            Ghost(dec_tiles_acc),
            num_subchunks,
            cnt_all_nodata,
            cnt_constant,
            cnt_raw,
            cnt_lp,
            dither_key_opt,
        ));
    }

    while grid.next_tile(&mut origin, &mut clipped)
        invariant
            grid.wf(),
            grid.full_shape@ == shape@,
            grid.grid@ == grid_seq,
            grid.sc_shape@ == csc_seq,
            grid_seq == crate::tile_proof::grid_dims_spec(shape@, sc_shape@),
            csc_seq == crate::tile_proof::clamped_sc_spec(shape@, sc_shape@),
            grid.total_tiles == num_subchunks,
            num_subchunks >= 1,
            (num_subchunks as nat) <= (num_elems as nat),
            num_subchunks as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, ndim as int),
            ndim == shape@.len(),
            ndim <= 15,
            sc_shape@.len() == ndim,
            chosen_plan.wf(ndim as nat),
            nodata.wf_for_dtype_spec(dtype),
            !dtype.is_float_spec(),
            crate::quant::int_step_valid_for_dtype_spec(dtype, int_step),
            1u64 <= int_step && int_step <= dtype.width_mask_spec(),
            num_elems > 0,
            num_elems as nat == shape_prod_spec(shape@, ndim as int),
            num_elems as nat == shape_suffix_prod(shape@, 0),
            data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
            data@.len() <= (usize::MAX / 16) as nat,
            full_strides@.len() == ndim,
            forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
            forall|d: int| 0 <= d < ndim ==> #[trigger] shape@[d] >= 1 && shape@[d] <= u32::MAX as usize,
            forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1 && sc_shape@[d] <= u32::MAX as usize,
            origin@.len() == ndim,
            clipped@.len() == ndim,
            def_nd == default_nodata_bits_spec(dtype, nodata),
            sc_bufs@.len() == grid.emitted,
            sc_seqs_acc.len() == grid.emitted,
            orig_tiles_acc.len() == grid.emitted,
            dec_tiles_acc.len() == grid.emitted,
            crate::decoder::seq_usize_prefix_sum(
                Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize),
                sc_bufs@.len() as int,
            ) <= (grid.emitted as nat)
                + crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, grid.emitted as nat)
                    * (dtype.byte_width_spec() as nat),
            forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==> (
                1 <= sc_bufs@[k]@.len() <= u32::MAX as usize
                && sc_seqs_acc[k] == sc_bufs@[k]@
                && dec_tiles_acc[k].len() == orig_tiles_acc[k].len()
                && spec_decode_one_subchunk_seq(
                    sc_seqs_acc[k],
                    crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                    chosen_plan.perm_spec(),
                    chosen_plan.groups_spec(),
                    dtype,
                    nodata,
                    def_nd,
                ) == Some(dec_tiles_acc[k])
                && crate::dither::tile_int_abs_dither_integrity_spec(
                    dtype, orig_tiles_acc[k], dec_tiles_acc[k], dither_key_opt, sc_plan.is_none(), k as nat,
                )
                && forall|j: int| #![trigger dec_tiles_acc[k][j]] 0 <= j < dec_tiles_acc[k].len() ==>
                    crate::quant::int_abs_elem_ok(dtype, nodata, orig_tiles_acc[k][j], dec_tiles_acc[k][j], int_step)
            ),
            forall|k: int| #![trigger orig_tiles_acc[k]] 0 <= k < orig_tiles_acc.len() ==>
                extracted_tile_ok_spec(orig_tiles_acc[k], data@, shape@, grid_seq, csc_seq, dtype, k as nat),
        decreases grid.total_tiles - grid.emitted,
    {
        let ghost si_nat: nat = (grid.emitted - 1) as nat;
        let (mode, sc_bytes, Ghost(orig_seq), Ghost(dec_tile)) = encode_tile_int_abs_at(
            data, dtype, shape, full_strides.as_slice(), origin.as_slice(), clipped.as_slice(),
            num_elems, chosen_plan, nodata, int_step, dither_key_opt, sc_plan, grid.emitted - 1, config,
            Ghost(grid_seq), Ghost(csc_seq),
        )?;
        let ghost sc_seq = sc_bytes@;
        let ghost pre_bufs = sc_bufs@;
        let ghost pre_lens = Seq::new(pre_bufs.len(), |i: int| pre_bufs[i]@.len() as usize);
        sc_bufs.push(sc_bytes);
        proof {
            assert(sc_bufs@ =~= pre_bufs.push(sc_bufs@[pre_bufs.len() as int]));
            let new_lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
            assert(new_lens =~= pre_lens.push(sc_seq.len() as usize));
            lemma_prefix_sum_push_local(pre_lens, sc_seq.len() as usize);
            let bw_n = dtype.byte_width_spec() as nat;
            let t_prev = crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, si_nat);
            let t_cur = shape_suffix_prod(clipped@, 0);
            assert(t_cur == orig_seq.len());
            assert((t_prev + t_cur) * bw_n == t_prev * bw_n + t_cur * bw_n) by (nonlinear_arith);
            assert(crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, (si_nat + 1) as nat)
                == t_prev + t_cur);
            sc_seqs_acc = sc_seqs_acc.push(sc_seq);
            orig_tiles_acc = orig_tiles_acc.push(orig_seq);
            dec_tiles_acc = dec_tiles_acc.push(dec_tile);
        }
        if mode == SC_MODE_ALL_NODATA {
            cnt_all_nodata = cnt_all_nodata.saturating_add(1);
        } else if mode == SC_MODE_CONSTANT {
            cnt_constant = cnt_constant.saturating_add(1);
        } else if mode == SC_MODE_RAW {
            cnt_raw = cnt_raw.saturating_add(1);
        } else if mode == SC_MODE_LP {
            cnt_lp = cnt_lp.saturating_add(1);
        }
    }
    proof {
        crate::tile_proof::lemma_tile_elems_sum_eq_total(shape@, grid_seq, csc_seq);
    }
    Ok((
        sc_bufs,
        Ghost(sc_seqs_acc),
        Ghost(orig_tiles_acc),
        Ghost(dec_tiles_acc),
        num_subchunks,
        cnt_all_nodata,
        cnt_constant,
        cnt_raw,
        cnt_lp,
        dither_key_opt,
    ))
}

#[allow(clippy::too_many_arguments)]
fn encode_tile_float_abs_at(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    clipped: &[usize],
    num_elems: usize,
    chosen_plan: &DimPlan,
    nodata: NodataValue,
    max_err_f64_bits: u64,
    keep_signed_zero: bool,
    dither_key_opt: Option<[u32; 4]>,
    sc_plan: Option<&[crate::dither::SubchunkDither]>,
    tile_idx: usize,
    config: &crate::nd::EncodeConfig,
    sm_mode: u8,
    Ghost(grid_seq): Ghost<Seq<usize>>,
    Ghost(csc_seq): Ghost<Seq<usize>>,
) -> (res: Result<(u64, Vec<u8>, Ghost<Seq<u64>>, Ghost<Seq<u64>>), crate::error::LpcodecError>)
    requires
        shape@.len() <= 15,
        dtype.is_float_spec(),
        crate::quant::float_is_finite_spec(Dtype::F64, max_err_f64_bits),
        !crate::quant::float_sign_bit_spec(Dtype::F64, max_err_f64_bits),
        chosen_plan.wf(shape@.len()),
        nodata.wf_for_dtype_spec(dtype),
        num_elems > 0,
        num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
        num_elems as nat == shape_suffix_prod(shape@, 0),
        data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        data@.len() <= (usize::MAX / 16) as nat,
        full_strides@.len() == shape@.len(),
        origin@.len() == shape@.len(),
        clipped@.len() == shape@.len(),
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] clipped@[d] >= 1
            && (origin@[d] as nat) + (clipped@[d] as nat) <= (shape@[d] as nat),
        origin@ == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tile_idx as nat),
        clipped@ == crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, tile_idx as nat),
    ensures
        (data@.len() < u32::MAX as nat) ==> res.is_ok(),
        match res {
            Ok((_mode, sc_bytes, orig_g, dec_g)) => {
                1 <= sc_bytes@.len() <= u32::MAX as usize
                && orig_g@.len() == shape_suffix_prod(clipped@, 0)
                && dec_g@.len() == orig_g@.len()
                && sc_bytes@.len() <= 1 + orig_g@.len() * (dtype.byte_width_spec() as nat)
                && spec_decode_one_subchunk_seq(
                    sc_bytes@,
                    clipped@,
                    chosen_plan.perm_spec(),
                    chosen_plan.groups_spec(),
                    dtype,
                    nodata,
                    default_nodata_bits_spec(dtype, nodata),
                ) == Some(dec_g@)
                && extracted_tile_ok_spec(orig_g@, data@, shape@, grid_seq, csc_seq, dtype, tile_idx as nat)
                && crate::dither::tile_float_abs_dither_integrity_spec(
                    dtype, orig_g@, dec_g@, keep_signed_zero, dither_key_opt, sc_plan.is_none(), tile_idx as nat,
                )
                && forall|j: int| #![trigger dec_g@[j]] 0 <= j < dec_g@.len() ==>
                    crate::quant::float_abs_elem_ok(dtype, nodata, orig_g@[j], dec_g@[j], max_err_f64_bits)
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    proof {
        crate::tile_proof::lemma_establish_tile_valid(shape@, full_strides@, origin@, clipped@, num_elems);
        lemma_shape_prod_eq_suffix_prod(clipped@);
        crate::order::lemma_suffix_prod_pos(clipped@, 0);
        crate::order::lemma_suffix_prod_mono_pointwise(clipped@, shape@, 0);
    }
    let raw = crate::tile_proof::extract_subchunk_raw_verified(
        data, dtype, shape, full_strides, origin, clipped, num_elems,
    )?;
    proof {
        let bw_n = dtype.byte_width_spec() as nat;
        let rlen = raw@.len();
        assert(rlen >= 1 && rlen <= num_elems as nat);
        assert(rlen * bw_n <= (num_elems as nat) * bw_n) by (nonlinear_arith)
            requires rlen <= num_elems as nat, bw_n >= 1;
        assert(rlen <= data@.len()) by (nonlinear_arith)
            requires rlen * bw_n <= data@.len(), bw_n >= 1;
        assert(rlen <= ((isize::MAX as usize) / 8) as nat);
        assert(1 + rlen * bw_n <= (usize::MAX / 8) as nat);
        assert(extracted_tile_ok_spec(raw@, data@, shape@, grid_seq, csc_seq, dtype, tile_idx as nat)) by {
            reveal(extracted_tile_ok_spec);
        };
    }
    let tile_dither = crate::dither::resolve_tile_dither(dither_key_opt, sc_plan, tile_idx);
    let (mode, sc_bytes, Ghost(dec_tile)) = match tile_dither {
        crate::dither::SubchunkDither::LosslessPassthrough => {
            let (lm, lb) = encode_one_subchunk_lossless(
                raw.as_slice(),
                clipped,
                chosen_plan,
                dtype,
                nodata,
                config.enable_decimal_float,
                sm_mode,
                config.enable_rice,
                config.enable_slice_k,
                config.enable_sparse_bg,
            );
            proof {
                assert(crate::quant::float_scaled_int_spec(Dtype::F64, max_err_f64_bits) >= 0);
                assert forall|k: int| #![trigger raw@[k]] 0 <= k < raw@.len() implies
                    crate::quant::float_abs_elem_ok(dtype, nodata, raw@[k], raw@[k], max_err_f64_bits)
                by {};
            }
            (lm, lb, Ghost(raw@))
        }
        crate::dither::SubchunkDither::Key(sc_key) => {
            let empty_perm: [u64; 0] = [];
            let empty_nv: [bool; 0] = [];
            let mut dither_sc_opt: Option<(u64, Vec<u8>, Ghost<Seq<u64>>)> = None;
            if let (_, Some((ssb, bb, qid, qcands))) = float_abs_decimal_hint(
                raw.as_slice(),
                &empty_perm,
                &empty_nv,
                dtype,
                nodata,
                max_err_f64_bits,
                Some(sc_key),
            ) {
                dither_sc_opt = crate::dither::encode_one_subchunk_float_abs_dither_verified(
                    raw.as_slice(),
                    clipped,
                    chosen_plan,
                    dtype,
                    nodata,
                    max_err_f64_bits,
                    sc_key,
                    ssb,
                    bb,
                    qid,
                    qcands.as_slice(),
                    keep_signed_zero,
                    config.preserve_zero_in_lossy,
                    config.exact_special_bits,
                    config.enable_rice,
                    config.enable_slice_k,
                    config.enable_sparse_bg,
                );
            }
            match dither_sc_opt {
                Some(dres) => dres,
                None => {
                    // Strictly lossless (`0`-error) fallback when `max_error == 0`, pre-quantized
                    // exact decimal sensor grid (`exact_sc >= 2 * max_error`), or subnormal-floor
                    // `scale_sub_bits` — NEVER undithered lossy `encode_one_subchunk_float_abs_verified`!
                    if keep_signed_zero {
                        let (lm, lb) = encode_one_subchunk_lossless(
                            raw.as_slice(),
                            clipped,
                            chosen_plan,
                            dtype,
                            nodata,
                            config.enable_decimal_float,
                            sm_mode,
                            config.enable_rice,
                            config.enable_slice_k,
                            config.enable_sparse_bg,
                        );
                        proof {
                            assert(crate::quant::float_scaled_int_spec(Dtype::F64, max_err_f64_bits) >= 0);
                            assert forall|k: int| #![trigger raw@[k]] 0 <= k < raw@.len() implies
                                crate::quant::float_abs_elem_ok(dtype, nodata, raw@[k], raw@[k], max_err_f64_bits)
                            by {};
                        }
                        (lm, lb, Ghost(raw@))
                    } else {
                        let wm = dtype.width_mask();
                        let mut c_tile: Vec<u64> = Vec::with_capacity(raw.len());
                        let mut ci: usize = 0;
                        while ci < raw.len()
                            invariant
                                0 <= ci <= raw@.len(),
                                dtype.is_float_spec(),
                                wm == dtype.width_mask_spec(),
                                crate::quant::float_is_finite_spec(Dtype::F64, max_err_f64_bits),
                                !crate::quant::float_sign_bit_spec(Dtype::F64, max_err_f64_bits),
                                c_tile@.len() == ci,
                                forall|k: int| #![trigger raw@[k]] 0 <= k < raw@.len() ==> (raw@[k] & wm) == raw@[k],
                                forall|k: int| #![trigger raw@[k]] #![trigger c_tile@[k]] 0 <= k < ci ==> (
                                    (c_tile@[k] & wm) == c_tile@[k]
                                    && crate::quant::float_abs_elem_ok(dtype, nodata, raw@[k], c_tile@[k], max_err_f64_bits)
                                    && (c_tile@[k] == raw@[k]
                                        || (crate::quant::float_is_zero_spec(dtype, raw@[k]) && c_tile@[k] == 0u64))
                                ),
                            decreases raw@.len() - ci,
                        {
                            let r0 = raw[ci];
                            let is_sp = match config.exact_special_bits {
                                Some(sb) => r0 == (sb & wm),
                                None => false,
                            };
                            let cv = if nodata.is_nodata_raw(dtype, r0) || is_sp {
                                r0
                            } else {
                                crate::quant::canonicalize_float_zero_raw(dtype, r0)
                            };
                            proof {
                                assert(crate::quant::float_scaled_int_spec(Dtype::F64, max_err_f64_bits) >= 0);
                            }
                            c_tile.push(cv);
                            ci += 1;
                        }
                        let (lm, lb) = encode_one_subchunk_lossless(
                            c_tile.as_slice(),
                            clipped,
                            chosen_plan,
                            dtype,
                            nodata,
                            config.enable_decimal_float,
                            sm_mode,
                            config.enable_rice,
                            config.enable_slice_k,
                            config.enable_sparse_bg,
                        );
                        (lm, lb, Ghost(c_tile@))
                    }
                }
            }
        }
        crate::dither::SubchunkDither::Undithered => encode_one_subchunk_float_abs_verified(
            raw.as_slice(),
            clipped,
            chosen_plan,
            dtype,
            nodata,
            max_err_f64_bits,
            keep_signed_zero,
            config.exact_special_bits,
            config.enable_decimal_float,
            sm_mode,
            config.enable_rice,
            config.enable_slice_k,
            config.enable_sparse_bg,
        ),
    };
    if sc_bytes.len() > u32::MAX as usize {
        proof {
            assert(sc_bytes@.len() <= 1 + raw@.len() * (dtype.byte_width_spec() as nat));
            assert(raw@.len() * (dtype.byte_width_spec() as nat) <= data@.len());
            assert(data@.len() >= u32::MAX as nat);
        }
        return Err(LpcodecError::InvalidConfig("single subchunk exceeds 4 GiB limit"));
    }
    Ok((mode, sc_bytes, Ghost(raw@), Ghost(dec_tile)))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments)]
fn encode_nonempty_subchunks_float_abs(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    sc_shape: &[usize],
    nodata: NodataValue,
    chosen_plan: &DimPlan,
    config: &crate::nd::EncodeConfig,
    num_elems: usize,
    max_err_f64_bits: u64,
    sc_plan: Option<&[crate::dither::SubchunkDither]>,
) -> (res: Result<
    (
        Vec<Vec<u8>>,
        Ghost<Seq<Seq<u8>>>,
        Ghost<Seq<Seq<u64>>>,
        Ghost<Seq<Seq<u64>>>,
        usize,
        usize,
        usize,
        usize,
        usize,
        Option<[u32; 4]>,
    ),
    crate::error::LpcodecError,
>)
    requires
        dtype.is_float_spec(),
        crate::quant::float_is_finite_spec(Dtype::F64, max_err_f64_bits),
        !crate::quant::float_sign_bit_spec(Dtype::F64, max_err_f64_bits),
        shape@.len() <= 15,
        sc_shape@.len() == shape@.len(),
        chosen_plan.wf(shape@.len()),
        nodata.wf_for_dtype_spec(dtype),
        num_elems > 0,
        num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
        data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        data@.len() <= (usize::MAX / 16) as nat,
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] <= u32::MAX as usize,
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] sc_shape@[d] >= 1 && sc_shape@[d] <= u32::MAX as usize,
    ensures
        (sc_plan.is_none() && data@.len() < u32::MAX as nat) ==> res.is_ok(),
        match res {
            Ok((sc_bufs, sc_seqs_g, orig_tiles_g, dec_tiles_g, num_subchunks, _, _, _, _, dck)) => {
                let grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
                let csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
                let def_nd = default_nodata_bits_spec(dtype, nodata);
                let lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
                let keep_sz: bool = match config.preserve_signed_zero {
                    Some(b) => b,
                    None => true,
                };
                num_subchunks >= 1
                && (num_subchunks as nat) <= (num_elems as nat)
                && num_subchunks as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, shape@.len() as int)
                && num_subchunks as nat == shape_suffix_prod(grid_seq, 0)
                && sc_bufs@.len() == num_subchunks
                && sc_seqs_g@.len() == num_subchunks
                && orig_tiles_g@.len() == num_subchunks
                && dec_tiles_g@.len() == num_subchunks
                && crate::decoder::seq_usize_prefix_sum(lens, num_subchunks as int)
                    <= (num_subchunks as nat) + data@.len()
                && (sc_plan.is_none() ==> (
                    (matches!(config.dither, crate::dither::DitherMode::None) ==> dck.is_none())
                    && (!matches!(config.dither, crate::dither::DitherMode::None) ==> dck.is_some())
                    && (match config.dither {
                        crate::dither::DitherMode::Seeded(k) | crate::dither::DitherMode::SeededWithRelative(k) => dck == Some(k),
                        _ => true,
                    })
                ))
                && forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==> (
                    1 <= sc_bufs@[k]@.len() <= u32::MAX as usize
                    && sc_seqs_g@[k] == sc_bufs@[k]@
                    && dec_tiles_g@[k].len() == orig_tiles_g@[k].len()
                    && spec_decode_one_subchunk_seq(
                        sc_seqs_g@[k],
                        crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                        chosen_plan.perm_spec(),
                        chosen_plan.groups_spec(),
                        dtype,
                        nodata,
                        def_nd,
                    ) == Some(dec_tiles_g@[k])
                    && crate::dither::tile_float_abs_dither_integrity_spec(
                        dtype, orig_tiles_g@[k], dec_tiles_g@[k], keep_sz, dck, sc_plan.is_none(), k as nat,
                    )
                    && forall|j: int| #![trigger dec_tiles_g@[k][j]] 0 <= j < dec_tiles_g@[k].len() ==>
                        crate::quant::float_abs_elem_ok(dtype, nodata, orig_tiles_g@[k][j], dec_tiles_g@[k][j], max_err_f64_bits)
                )
                && forall|k: int| #![trigger orig_tiles_g@[k]] 0 <= k < orig_tiles_g@.len() ==>
                    extracted_tile_ok_spec(orig_tiles_g@[k], data@, shape@, grid_seq, csc_seq, dtype, k as nat)
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    let ndim = shape.len();
    proof {
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape@, ndim as int);
        crate::tile_proof::lemma_grid_tile_count_le_shape_prod(shape@, sc_shape@, ndim as int);
    }
    let mut grid = crate::decoder::SubchunkGrid::new(shape, sc_shape)?;
    let num_subchunks = grid.total_tiles;
    proof {
        lemma_shape_prod_eq_suffix_prod(shape@);
        crate::decoder::lemma_grid_tile_count_pos_pub(shape@, sc_shape@, ndim as int);
    }
    let full_strides = crate::order::compute_strides_checked(shape).unwrap();
    let ghost grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
    let ghost csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
    let ghost def_nd = default_nodata_bits_spec(dtype, nodata);

    let mut origin: Vec<usize> = Vec::with_capacity(ndim);
    let mut clipped: Vec<usize> = Vec::with_capacity(ndim);
    let mut oi: usize = 0;
    while oi < ndim
        invariant
            0 <= oi <= ndim,
            origin@.len() == oi,
            clipped@.len() == oi,
        decreases ndim - oi,
    {
        origin.push(0);
        clipped.push(0);
        oi += 1;
    }

    let mut sc_bufs: Vec<Vec<u8>> = Vec::with_capacity(num_subchunks);
    let ghost mut sc_seqs_acc: Seq<Seq<u8>> = Seq::empty();
    let ghost mut orig_tiles_acc: Seq<Seq<u64>> = Seq::empty();
    let ghost mut dec_tiles_acc: Seq<Seq<u64>> = Seq::empty();
    let mut cnt_all_nodata: usize = 0;
    let mut cnt_constant: usize = 0;
    let mut cnt_raw: usize = 0;
    let mut cnt_lp: usize = 0;
    let sm_mode: u8 = if !config.enable_sign_mag_float {
        0
    } else if matches!(config.order_strategy, crate::order::OrderStrategy::Exhaustive) {
        2
    } else {
        1
    };
    let keep_signed_zero: bool = match config.preserve_signed_zero {
        Some(b) => b,
        None => true,
    };
    if let Some(dp) = sc_plan {
        if dp.len() != num_subchunks {
            return Err(LpcodecError::InvalidConfig(
                "subchunk_dither slice length does not match subchunk count",
            ));
        }
    }
    let dither_key_opt: Option<[u32; 4]> = if sc_plan.is_some() {
        None
    } else {
        match config.dither {
            crate::dither::DitherMode::None => None,
            crate::dither::DitherMode::Auto | crate::dither::DitherMode::AutoWithRelative => {
                Some(crate::dither::auto_dither_key_hint(data))
            }
            crate::dither::DitherMode::Seeded(k) | crate::dither::DitherMode::SeededWithRelative(k) => {
                Some(k)
            }
        }
    };

    let eff_threads = crate::par::effective_threads(config.num_threads, num_elems);
    if eff_threads > 1 && num_subchunks > 1 {
        let tile_coords = collect_tile_coords_verified(shape, sc_shape)?;
        let tc_ref = tile_coords.as_slice();
        let fs_ref = full_strides.as_slice();
        let par_slots = crate::par::run(
            num_subchunks,
            eff_threads,
            &|k: usize| -> (r: Result<(u64, Vec<u8>, Ghost<Seq<u64>>, Ghost<Seq<u64>>), LpcodecError>)
                requires
                    k < num_subchunks,
                ensures
                    (data@.len() < u32::MAX as nat) ==> r.is_ok(),
                    match r {
                        Ok((_mode, sc_bytes, orig_g, dec_g)) => {
                            1 <= sc_bytes@.len() <= u32::MAX as usize
                            && orig_g@.len() == shape_suffix_prod(tc_ref@[k as int].clip_seq(ndim), 0)
                            && dec_g@.len() == orig_g@.len()
                            && sc_bytes@.len() <= 1 + orig_g@.len() * (dtype.byte_width_spec() as nat)
                            && spec_decode_one_subchunk_seq(
                                sc_bytes@,
                                tc_ref@[k as int].clip_seq(ndim),
                                chosen_plan.perm_spec(),
                                chosen_plan.groups_spec(),
                                dtype,
                                nodata,
                                def_nd,
                            ) == Some(dec_g@)
                            && extracted_tile_ok_spec(orig_g@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                            && crate::dither::tile_float_abs_dither_integrity_spec(
                                dtype, orig_g@, dec_g@, keep_signed_zero, dither_key_opt, sc_plan.is_none(), k as nat,
                            )
                            && forall|j: int| #![trigger dec_g@[j]] 0 <= j < dec_g@.len() ==>
                                crate::quant::float_abs_elem_ok(dtype, nodata, orig_g@[j], dec_g@[j], max_err_f64_bits)
                        }
                        Err(_) => true,
                    },
            {
                let tc = &tc_ref[k];
                let os = crate::decoder::orig_slice(tc, ndim);
                let cs = crate::decoder::clip_slice(tc, ndim);
                encode_tile_float_abs_at(
                    data, dtype, shape, fs_ref, os, cs,
                    num_elems, chosen_plan, nodata, max_err_f64_bits, keep_signed_zero,
                    dither_key_opt, sc_plan, k, config, sm_mode, Ghost(grid_seq), Ghost(csc_seq),
                )
            },
        );
        let mut rev_slots = crate::decoder::reverse_vec(par_slots);
        let mut si: usize = 0;
        while si < num_subchunks
            invariant
                0 <= si <= num_subchunks,
                num_subchunks >= 1,
                (num_subchunks as nat) <= (num_elems as nat),
                num_subchunks as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, ndim as int),
                num_subchunks as nat == shape_suffix_prod(grid_seq, 0),
                tile_coords@.len() == num_subchunks,
                rev_slots@.len() == num_subchunks - si,
                ndim == shape@.len(),
                ndim <= 15,
                sc_shape@.len() == ndim,
                chosen_plan.wf(ndim as nat),
                nodata.wf_for_dtype_spec(dtype),
                dtype.is_float_spec(),
                crate::quant::float_is_finite_spec(Dtype::F64, max_err_f64_bits),
                !crate::quant::float_sign_bit_spec(Dtype::F64, max_err_f64_bits),
                num_elems > 0,
                num_elems as nat == shape_prod_spec(shape@, ndim as int),
                num_elems as nat == shape_suffix_prod(shape@, 0),
                data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
                data@.len() <= (usize::MAX / 16) as nat,
                full_strides@.len() == ndim,
                forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
                grid_seq == crate::tile_proof::grid_dims_spec(shape@, sc_shape@),
                csc_seq == crate::tile_proof::clamped_sc_spec(shape@, sc_shape@),
                def_nd == default_nodata_bits_spec(dtype, nodata),
                sc_bufs@.len() == si,
                sc_seqs_acc.len() == si,
                orig_tiles_acc.len() == si,
                dec_tiles_acc.len() == si,
                forall|k: int| #![trigger tile_coords@[k]] 0 <= k < num_subchunks ==> (
                    tile_coords@[k].orig_seq(ndim) == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, k as nat)
                    && tile_coords@[k].clip_seq(ndim) == crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat)
                    && forall|d: int| 0 <= d < ndim ==> #[trigger] tile_coords@[k].clip_seq(ndim)[d] >= 1
                        && (tile_coords@[k].orig_seq(ndim)[d] as nat) + (tile_coords@[k].clip_seq(ndim)[d] as nat) <= (shape@[d] as nat)
                ),
                forall|j: int| #![trigger rev_slots@[j]] 0 <= j < rev_slots@.len() ==> ({
                    let k: int = num_subchunks as int - 1 - j;
                    match rev_slots@[j] {
                        Some(r) => ((data@.len() < u32::MAX as nat) ==> r.is_ok()) && match r {
                            Ok((_mode, sc_bytes, orig_g, dec_g)) => {
                                1 <= sc_bytes@.len() <= u32::MAX as usize
                                && orig_g@.len() == shape_suffix_prod(tile_coords@[k].clip_seq(ndim), 0)
                                && dec_g@.len() == orig_g@.len()
                                && sc_bytes@.len() <= 1 + orig_g@.len() * (dtype.byte_width_spec() as nat)
                                && spec_decode_one_subchunk_seq(
                                    sc_bytes@,
                                    tile_coords@[k].clip_seq(ndim),
                                    chosen_plan.perm_spec(),
                                    chosen_plan.groups_spec(),
                                    dtype,
                                    nodata,
                                    def_nd,
                                ) == Some(dec_g@)
                                && extracted_tile_ok_spec(orig_g@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                                && crate::dither::tile_float_abs_dither_integrity_spec(
                                    dtype, orig_g@, dec_g@, keep_signed_zero, dither_key_opt, sc_plan.is_none(), k as nat,
                                )
                                && forall|jj: int| #![trigger dec_g@[jj]] 0 <= jj < dec_g@.len() ==>
                                    crate::quant::float_abs_elem_ok(dtype, nodata, orig_g@[jj], dec_g@[jj], max_err_f64_bits)
                            }
                            Err(_) => true,
                        },
                        None => true,
                    }
                }),
                crate::decoder::seq_usize_prefix_sum(
                    Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize),
                    sc_bufs@.len() as int,
                ) <= (si as nat)
                    + crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, si as nat)
                        * (dtype.byte_width_spec() as nat),
                forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==> (
                    1 <= sc_bufs@[k]@.len() <= u32::MAX as usize
                    && sc_seqs_acc[k] == sc_bufs@[k]@
                    && dec_tiles_acc[k].len() == orig_tiles_acc[k].len()
                    && spec_decode_one_subchunk_seq(
                        sc_seqs_acc[k],
                        crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                        chosen_plan.perm_spec(),
                        chosen_plan.groups_spec(),
                        dtype,
                        nodata,
                        def_nd,
                    ) == Some(dec_tiles_acc[k])
                    && crate::dither::tile_float_abs_dither_integrity_spec(
                        dtype, orig_tiles_acc[k], dec_tiles_acc[k], keep_signed_zero, dither_key_opt, sc_plan.is_none(), k as nat,
                    )
                    && forall|j: int| #![trigger dec_tiles_acc[k][j]] 0 <= j < dec_tiles_acc[k].len() ==>
                        crate::quant::float_abs_elem_ok(dtype, nodata, orig_tiles_acc[k][j], dec_tiles_acc[k][j], max_err_f64_bits)
                ),
                forall|k: int| #![trigger orig_tiles_acc[k]] 0 <= k < orig_tiles_acc.len() ==>
                    extracted_tile_ok_spec(orig_tiles_acc[k], data@, shape@, grid_seq, csc_seq, dtype, k as nat),
            decreases num_subchunks - si,
        {
            proof {
                assert(num_subchunks as int - 1 - (rev_slots@.len() - 1) == si as int);
            }
            let tc = &tile_coords[si];
            let os = crate::decoder::orig_slice(tc, ndim);
            let cs = crate::decoder::clip_slice(tc, ndim);
            let slot = rev_slots.pop().unwrap();
            let (mode, sc_bytes, Ghost(orig_seq), Ghost(dec_tile)) = match slot {
                Some(r) => r?,
                None => encode_tile_float_abs_at(
                    data, dtype, shape, full_strides.as_slice(), os, cs,
                    num_elems, chosen_plan, nodata, max_err_f64_bits, keep_signed_zero,
                    dither_key_opt, sc_plan, si, config, sm_mode, Ghost(grid_seq), Ghost(csc_seq),
                )?,
            };
            let ghost sc_seq = sc_bytes@;
            let ghost pre_bufs = sc_bufs@;
            let ghost pre_lens = Seq::new(pre_bufs.len(), |i: int| pre_bufs[i]@.len() as usize);
            sc_bufs.push(sc_bytes);
            proof {
                assert(sc_bufs@ =~= pre_bufs.push(sc_bufs@[pre_bufs.len() as int]));
                let new_lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
                assert(new_lens =~= pre_lens.push(sc_seq.len() as usize));
                lemma_prefix_sum_push_local(pre_lens, sc_seq.len() as usize);
                let bw_n = dtype.byte_width_spec() as nat;
                let t_prev = crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, si as nat);
                let t_cur = shape_suffix_prod(cs@, 0);
                assert(t_cur == orig_seq.len());
                assert((t_prev + t_cur) * bw_n == t_prev * bw_n + t_cur * bw_n) by (nonlinear_arith);
                assert(crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, (si + 1) as nat)
                    == t_prev + t_cur);
                sc_seqs_acc = sc_seqs_acc.push(sc_seq);
                orig_tiles_acc = orig_tiles_acc.push(orig_seq);
                dec_tiles_acc = dec_tiles_acc.push(dec_tile);
            }
            if mode == SC_MODE_ALL_NODATA {
                cnt_all_nodata = cnt_all_nodata.saturating_add(1);
            } else if mode == SC_MODE_CONSTANT {
                cnt_constant = cnt_constant.saturating_add(1);
            } else if mode == SC_MODE_RAW {
                cnt_raw = cnt_raw.saturating_add(1);
            } else if mode == SC_MODE_LP {
                cnt_lp = cnt_lp.saturating_add(1);
            }
            si += 1;
        }
        proof {
            crate::tile_proof::lemma_tile_elems_sum_eq_total(shape@, grid_seq, csc_seq);
        }
        return Ok((
            sc_bufs,
            Ghost(sc_seqs_acc),
            Ghost(orig_tiles_acc),
            Ghost(dec_tiles_acc),
            num_subchunks,
            cnt_all_nodata,
            cnt_constant,
            cnt_raw,
            cnt_lp,
            dither_key_opt,
        ));
    }

    while grid.next_tile(&mut origin, &mut clipped)
        invariant
            grid.wf(),
            grid.full_shape@ == shape@,
            grid.grid@ == grid_seq,
            grid.sc_shape@ == csc_seq,
            grid_seq == crate::tile_proof::grid_dims_spec(shape@, sc_shape@),
            csc_seq == crate::tile_proof::clamped_sc_spec(shape@, sc_shape@),
            grid.total_tiles == num_subchunks,
            num_subchunks >= 1,
            (num_subchunks as nat) <= (num_elems as nat),
            num_subchunks as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, ndim as int),
            ndim == shape@.len(),
            ndim <= 15,
            sc_shape@.len() == ndim,
            chosen_plan.wf(ndim as nat),
            nodata.wf_for_dtype_spec(dtype),
            dtype.is_float_spec(),
            crate::quant::float_is_finite_spec(Dtype::F64, max_err_f64_bits),
            !crate::quant::float_sign_bit_spec(Dtype::F64, max_err_f64_bits),
            num_elems > 0,
            num_elems as nat == shape_prod_spec(shape@, ndim as int),
            num_elems as nat == shape_suffix_prod(shape@, 0),
            data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
            data@.len() <= (usize::MAX / 16) as nat,
            full_strides@.len() == ndim,
            forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
            forall|d: int| 0 <= d < ndim ==> #[trigger] shape@[d] >= 1 && shape@[d] <= u32::MAX as usize,
            forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1 && sc_shape@[d] <= u32::MAX as usize,
            origin@.len() == ndim,
            clipped@.len() == ndim,
            def_nd == default_nodata_bits_spec(dtype, nodata),
            sc_bufs@.len() == grid.emitted,
            sc_seqs_acc.len() == grid.emitted,
            orig_tiles_acc.len() == grid.emitted,
            dec_tiles_acc.len() == grid.emitted,
            crate::decoder::seq_usize_prefix_sum(
                Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize),
                sc_bufs@.len() as int,
            ) <= (grid.emitted as nat)
                + crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, grid.emitted as nat)
                    * (dtype.byte_width_spec() as nat),
            forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==> (
                1 <= sc_bufs@[k]@.len() <= u32::MAX as usize
                && sc_seqs_acc[k] == sc_bufs@[k]@
                && dec_tiles_acc[k].len() == orig_tiles_acc[k].len()
                && spec_decode_one_subchunk_seq(
                    sc_seqs_acc[k],
                    crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                    chosen_plan.perm_spec(),
                    chosen_plan.groups_spec(),
                    dtype,
                    nodata,
                    def_nd,
                ) == Some(dec_tiles_acc[k])
                && crate::dither::tile_float_abs_dither_integrity_spec(
                    dtype, orig_tiles_acc[k], dec_tiles_acc[k], keep_signed_zero, dither_key_opt, sc_plan.is_none(), k as nat,
                )
                && forall|j: int| #![trigger dec_tiles_acc[k][j]] 0 <= j < dec_tiles_acc[k].len() ==>
                    crate::quant::float_abs_elem_ok(dtype, nodata, orig_tiles_acc[k][j], dec_tiles_acc[k][j], max_err_f64_bits)
            ),
            forall|k: int| #![trigger orig_tiles_acc[k]] 0 <= k < orig_tiles_acc.len() ==>
                extracted_tile_ok_spec(orig_tiles_acc[k], data@, shape@, grid_seq, csc_seq, dtype, k as nat),
        decreases grid.total_tiles - grid.emitted,
    {
        let ghost si_nat: nat = (grid.emitted - 1) as nat;
        let (mode, sc_bytes, Ghost(orig_seq), Ghost(dec_tile)) = encode_tile_float_abs_at(
            data, dtype, shape, full_strides.as_slice(), origin.as_slice(), clipped.as_slice(),
            num_elems, chosen_plan, nodata, max_err_f64_bits, keep_signed_zero,
            dither_key_opt, sc_plan, grid.emitted - 1, config, sm_mode,
            Ghost(grid_seq), Ghost(csc_seq),
        )?;
        let ghost sc_seq = sc_bytes@;
        let ghost pre_bufs = sc_bufs@;
        let ghost pre_lens = Seq::new(pre_bufs.len(), |i: int| pre_bufs[i]@.len() as usize);
        sc_bufs.push(sc_bytes);
        proof {
            assert(sc_bufs@ =~= pre_bufs.push(sc_bufs@[pre_bufs.len() as int]));
            let new_lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
            assert(new_lens =~= pre_lens.push(sc_seq.len() as usize));
            lemma_prefix_sum_push_local(pre_lens, sc_seq.len() as usize);
            let bw_n = dtype.byte_width_spec() as nat;
            let t_prev = crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, si_nat);
            let t_cur = shape_suffix_prod(clipped@, 0);
            assert(t_cur == orig_seq.len());
            assert((t_prev + t_cur) * bw_n == t_prev * bw_n + t_cur * bw_n) by (nonlinear_arith);
            assert(crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, (si_nat + 1) as nat)
                == t_prev + t_cur);
            sc_seqs_acc = sc_seqs_acc.push(sc_seq);
            orig_tiles_acc = orig_tiles_acc.push(orig_seq);
            dec_tiles_acc = dec_tiles_acc.push(dec_tile);
        }
        if mode == SC_MODE_ALL_NODATA {
            cnt_all_nodata = cnt_all_nodata.saturating_add(1);
        } else if mode == SC_MODE_CONSTANT {
            cnt_constant = cnt_constant.saturating_add(1);
        } else if mode == SC_MODE_RAW {
            cnt_raw = cnt_raw.saturating_add(1);
        } else if mode == SC_MODE_LP {
            cnt_lp = cnt_lp.saturating_add(1);
        }
    }
    proof {
        crate::tile_proof::lemma_tile_elems_sum_eq_total(shape@, grid_seq, csc_seq);
    }
    Ok((
        sc_bufs,
        Ghost(sc_seqs_acc),
        Ghost(orig_tiles_acc),
        Ghost(dec_tiles_acc),
        num_subchunks,
        cnt_all_nodata,
        cnt_constant,
        cnt_raw,
        cnt_lp,
        dither_key_opt,
    ))
}

/// Verified integer `Tolerance::Absolute` encoder (`int_step_valid_for_dtype_spec`).
pub(crate) fn encode_array_int_abs_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &crate::nd::EncodeConfig,
    int_step: u64,
) -> (res: Result<(Vec<u8>, crate::nd::EncodeStats), crate::error::LpcodecError>)
    requires
        !dtype.is_float_spec(),
        crate::quant::int_step_valid_for_dtype_spec(dtype, int_step),
        1u64 <= int_step && int_step <= dtype.width_mask_spec(),
    ensures
        crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config) ==> res.is_ok(),
        match res {
            Ok((encoded, stats)) => {
                shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                && ({
                    let num_elems = shape_prod_spec(shape@, shape@.len() as int) as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    crate::decoder::spec_decode_array(encoded@, max_elems)
                                        == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> crate::quant::int_abs_elem_ok(
                                    dtype,
                                    nd,
                                    crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                                    crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw),
                                    int_step,
                                ))
                            && crate::dither::chunk_abs_dither_integrity_spec(
                                data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                config.dither, config.preserve_signed_zero, stats.dither_chunk_key,
                            )
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    encode_array_int_abs_with_plan_verified(data, dtype, shape, config, int_step, None)
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(140))]
pub(crate) fn encode_array_int_abs_with_plan_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &crate::nd::EncodeConfig,
    int_step: u64,
    sc_plan: Option<&[crate::dither::SubchunkDither]>,
) -> (res: Result<(Vec<u8>, crate::nd::EncodeStats), crate::error::LpcodecError>)
    requires
        !dtype.is_float_spec(),
        crate::quant::int_step_valid_for_dtype_spec(dtype, int_step),
        1u64 <= int_step && int_step <= dtype.width_mask_spec(),
    ensures
        (sc_plan.is_none() && crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config))
            ==> res.is_ok(),
        match res {
            Ok((encoded, stats)) => {
                shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                && ({
                    let num_elems = shape_prod_spec(shape@, shape@.len() as int) as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    crate::decoder::spec_decode_array(encoded@, max_elems)
                                        == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> crate::quant::int_abs_elem_ok(
                                    dtype,
                                    nd,
                                    crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                                    crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw),
                                    int_step,
                                ))
                            && (sc_plan.is_none() ==> crate::dither::chunk_abs_dither_integrity_spec(
                                data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                config.dither, config.preserve_signed_zero, stats.dither_chunk_key,
                            ))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    let ndim = shape.len();
    let num_elems = validate_encode_shape_and_len(data, dtype, shape, config)?;
    let nodata = config.nodata.normalize_for_dtype(dtype);
    let sc_shape = choose_sc_shape_verified(data, dtype, shape, nodata, num_elems, config)?;
    let chosen_plan: DimPlan = match &config.order_strategy {
        crate::order::OrderStrategy::Fixed(p) => {
            p.validate(ndim)?;
            p.clone_verified()
        }
        _ => {
            if num_elems == 0 {
                DimPlan::identity_verified(ndim)
            } else {
                choose_single_order_plan_verified(
                    data,
                    dtype,
                    shape,
                    sc_shape.as_slice(),
                    nodata,
                    config,
                )
            }
        }
    };
    if num_elems == 0 {
        if let Some(dp) = sc_plan {
            if dp.len() != 0 {
                return Err(LpcodecError::InvalidConfig(
                    "subchunk_dither slice length does not match subchunk count",
                ));
            }
        }
        let empty_bufs: Vec<Vec<u8>> = Vec::new();
        proof { assert(empty_bufs@.len() == 0); }
        let sc_stats = clone_usize_slice_exec(sc_shape.as_slice());
        let plan_stats = chosen_plan.clone_verified();
        let out = crate::framing_proof::assemble_chunk_frame(
            dtype, shape, sc_shape.as_slice(), nodata, &chosen_plan, empty_bufs.as_slice(),
        )?;
        proof {
            lemma_empty_chunk_decodes(out@, data@, dtype, shape@);
        }
        return Ok((
            out,
            crate::nd::EncodeStats {
                chosen_plan: plan_stats,
                subchunk_shape: sc_stats,
                num_subchunks: 0,
                mode_all_nodata: 0,
                mode_constant: 0,
                mode_raw: 0,
                mode_lp: 0,
                mode_dithered: 0,
                dither_chunk_key: None,
            },
        ));
    }
    let (
        sc_bufs,
        Ghost(sc_seqs_acc),
        Ghost(orig_tiles_acc),
        Ghost(dec_tiles_acc),
        num_subchunks,
        cnt_all_nodata,
        cnt_constant,
        cnt_raw,
        cnt_lp,
        dither_chunk_key,
    ) = encode_nonempty_subchunks_int_abs(
        data, dtype, shape, sc_shape.as_slice(), nodata, &chosen_plan, config, num_elems, int_step, sc_plan,
    )?;
    let sc_stats = clone_usize_slice_exec(sc_shape.as_slice());
    let plan_stats = chosen_plan.clone_verified();
    let out = crate::framing_proof::assemble_chunk_frame(
        dtype, shape, sc_shape.as_slice(), nodata, &chosen_plan, sc_bufs.as_slice(),
    )?;
    proof {
        let hdr = crate::decoder::parse_chunk_header_spec(out@, num_elems).unwrap();
        assert forall|k: int| #![trigger sc_seqs_acc[k]] #![trigger hdr.sc_lens[k]]
            0 <= k < hdr.sc_lens.len() implies (
                sc_seqs_acc[k].len() == hdr.sc_lens[k]
                && out@.subrange(
                    (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int),
                    (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int) + (hdr.sc_lens[k] as int),
                ) =~= sc_seqs_acc[k]
            )
        by {
            let b_k = sc_bufs@[k];
            assert(sc_seqs_acc[k] == b_k@);
        };
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape@, ndim as int);
        lemma_shape_prod_eq_suffix_prod(shape@);
        let dec_bytes = lemma_assembled_bounded_chunk_decodes(
            out@, data@, dtype, shape@, sc_shape@, nodata,
            chosen_plan.perm_spec(), chosen_plan.groups_spec(),
            sc_seqs_acc, orig_tiles_acc, dec_tiles_acc, num_elems,
        );
        let bwi = dtype.byte_width_spec() as int;
        assert forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi)]
            0 <= i < num_elems as int
        implies crate::quant::int_abs_elem_ok(
            dtype, nodata,
            crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bwi),
            crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi),
            int_step,
        ) by {
            let grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
            let csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
            let tid = crate::tile_proof::elem_tile_id_spec(shape@, grid_seq, csc_seq, i as nat) as int;
            let _ = sc_bufs@[tid];
        };
        if sc_plan.is_none() && dither_chunk_key.is_some() {
            let ck = dither_chunk_key.unwrap();
            assert(sc_stats@ == sc_shape@);
            let grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_stats@);
            let csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_stats@);
            assert forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi)]
                0 <= i < num_elems as int
            implies ({
                let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bwi);
                let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi);
                let tid = crate::tile_proof::elem_tile_id_spec(shape@, grid_seq, csc_seq, i as nat);
                let orig = crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tid);
                let clip = crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, tid);
                let loc = crate::tile_proof::tile_local_idx_spec(shape@, orig, clip, i as nat);
                let sc_key = crate::dither::derive_subchunk_key_spec(ck, tid as u64);
                crate::dither::int_elem_dither_or_exact_spec(dtype, r0, r1, sc_key, loc)
            }) by {
                let tid = crate::tile_proof::elem_tile_id_spec(shape@, grid_seq, csc_seq, i as nat) as int;
                let orig = crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tid as nat);
                let clip = crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, tid as nat);
                let loc = crate::tile_proof::tile_local_idx_spec(shape@, orig, clip, i as nat) as int;
                let _ = sc_bufs@[tid];
                let _ = dec_tiles_acc[tid][loc];
            };
        }
    }
    let cnt_dithered = count_dithered_subchunks_exec(sc_bufs.as_slice());
    Ok((
        out,
        crate::nd::EncodeStats {
            chosen_plan: plan_stats,
            subchunk_shape: sc_stats,
            num_subchunks,
            mode_all_nodata: cnt_all_nodata,
            mode_constant: cnt_constant,
            mode_raw: cnt_raw,
            mode_lp: cnt_lp,
            mode_dithered: cnt_dithered,
            dither_chunk_key,
        },
    ))
}

/// Verified float `Tolerance::Absolute` encoder (pure-integer dyadic error bound `float_abs_elem_ok`
/// machine-checked on EVERY element with zero FPU in `verus!`).
pub(crate) fn encode_array_float_abs_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &crate::nd::EncodeConfig,
    max_err_f64_bits: u64,
) -> (res: Result<(Vec<u8>, crate::nd::EncodeStats), crate::error::LpcodecError>)
    requires
        dtype.is_float_spec(),
        crate::quant::float_is_finite_spec(Dtype::F64, max_err_f64_bits),
        !crate::quant::float_sign_bit_spec(Dtype::F64, max_err_f64_bits),
    ensures
        crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config) ==> res.is_ok(),
        match res {
            Ok((encoded, stats)) => {
                shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                && ({
                    let num_elems = shape_prod_spec(shape@, shape@.len() as int) as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    crate::decoder::spec_decode_array(encoded@, max_elems)
                                        == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> crate::quant::float_abs_elem_ok(
                                    dtype,
                                    nd,
                                    crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                                    crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw),
                                    max_err_f64_bits,
                                ))
                            && crate::dither::chunk_abs_dither_integrity_spec(
                                data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                config.dither, config.preserve_signed_zero, stats.dither_chunk_key,
                            )
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    encode_array_float_abs_with_plan_verified(data, dtype, shape, config, max_err_f64_bits, None)
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(140))]
pub(crate) fn encode_array_float_abs_with_plan_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &crate::nd::EncodeConfig,
    max_err_f64_bits: u64,
    sc_plan: Option<&[crate::dither::SubchunkDither]>,
) -> (res: Result<(Vec<u8>, crate::nd::EncodeStats), crate::error::LpcodecError>)
    requires
        dtype.is_float_spec(),
        crate::quant::float_is_finite_spec(Dtype::F64, max_err_f64_bits),
        !crate::quant::float_sign_bit_spec(Dtype::F64, max_err_f64_bits),
    ensures
        (sc_plan.is_none() && crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config))
            ==> res.is_ok(),
        match res {
            Ok((encoded, stats)) => {
                shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                && ({
                    let num_elems = shape_prod_spec(shape@, shape@.len() as int) as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    crate::decoder::spec_decode_array(encoded@, max_elems)
                                        == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> crate::quant::float_abs_elem_ok(
                                    dtype,
                                    nd,
                                    crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                                    crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw),
                                    max_err_f64_bits,
                                ))
                            && (sc_plan.is_none() ==> crate::dither::chunk_abs_dither_integrity_spec(
                                data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                config.dither, config.preserve_signed_zero, stats.dither_chunk_key,
                            ))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    let ndim = shape.len();
    let num_elems = validate_encode_shape_and_len(data, dtype, shape, config)?;
    let nodata = config.nodata.normalize_for_dtype(dtype);
    let sc_shape = choose_sc_shape_verified(data, dtype, shape, nodata, num_elems, config)?;
    let chosen_plan: DimPlan = match &config.order_strategy {
        crate::order::OrderStrategy::Fixed(p) => {
            p.validate(ndim)?;
            p.clone_verified()
        }
        _ => {
            if num_elems == 0 {
                DimPlan::identity_verified(ndim)
            } else {
                choose_single_order_plan_verified(
                    data,
                    dtype,
                    shape,
                    sc_shape.as_slice(),
                    nodata,
                    config,
                )
            }
        }
    };
    if num_elems == 0 {
        if let Some(dp) = sc_plan {
            if dp.len() != 0 {
                return Err(LpcodecError::InvalidConfig(
                    "subchunk_dither slice length does not match subchunk count",
                ));
            }
        }
        let empty_bufs: Vec<Vec<u8>> = Vec::new();
        proof { assert(empty_bufs@.len() == 0); }
        let sc_stats = clone_usize_slice_exec(sc_shape.as_slice());
        let plan_stats = chosen_plan.clone_verified();
        let out = crate::framing_proof::assemble_chunk_frame(
            dtype, shape, sc_shape.as_slice(), nodata, &chosen_plan, empty_bufs.as_slice(),
        )?;
        proof {
            lemma_empty_chunk_decodes(out@, data@, dtype, shape@);
        }
        return Ok((
            out,
            crate::nd::EncodeStats {
                chosen_plan: plan_stats,
                subchunk_shape: sc_stats,
                num_subchunks: 0,
                mode_all_nodata: 0,
                mode_constant: 0,
                mode_raw: 0,
                mode_lp: 0,
                mode_dithered: 0,
                dither_chunk_key: None,
            },
        ));
    }
    let (
        sc_bufs,
        Ghost(sc_seqs_acc),
        Ghost(orig_tiles_acc),
        Ghost(dec_tiles_acc),
        num_subchunks,
        cnt_all_nodata,
        cnt_constant,
        cnt_raw,
        cnt_lp,
        dither_chunk_key,
    ) = encode_nonempty_subchunks_float_abs(
        data, dtype, shape, sc_shape.as_slice(), nodata, &chosen_plan, config, num_elems, max_err_f64_bits, sc_plan,
    )?;
    let sc_stats = clone_usize_slice_exec(sc_shape.as_slice());
    let plan_stats = chosen_plan.clone_verified();
    let out = crate::framing_proof::assemble_chunk_frame(
        dtype, shape, sc_shape.as_slice(), nodata, &chosen_plan, sc_bufs.as_slice(),
    )?;
    proof {
        let hdr = crate::decoder::parse_chunk_header_spec(out@, num_elems).unwrap();
        assert forall|k: int| #![trigger sc_seqs_acc[k]] #![trigger hdr.sc_lens[k]]
            0 <= k < hdr.sc_lens.len() implies (
                sc_seqs_acc[k].len() == hdr.sc_lens[k]
                && out@.subrange(
                    (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int),
                    (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int) + (hdr.sc_lens[k] as int),
                ) =~= sc_seqs_acc[k]
            )
        by {
            let b_k = sc_bufs@[k];
            assert(sc_seqs_acc[k] == b_k@);
        };
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape@, ndim as int);
        lemma_shape_prod_eq_suffix_prod(shape@);
        let dec_bytes = lemma_assembled_bounded_chunk_decodes(
            out@, data@, dtype, shape@, sc_shape@, nodata,
            chosen_plan.perm_spec(), chosen_plan.groups_spec(),
            sc_seqs_acc, orig_tiles_acc, dec_tiles_acc, num_elems,
        );
        let bwi = dtype.byte_width_spec() as int;
        assert forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi)]
            0 <= i < num_elems as int
        implies crate::quant::float_abs_elem_ok(
            dtype, nodata,
            crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bwi),
            crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi),
            max_err_f64_bits,
        ) by {
            let grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
            let csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
            let tid = crate::tile_proof::elem_tile_id_spec(shape@, grid_seq, csc_seq, i as nat) as int;
            let _ = sc_bufs@[tid];
        };
        if sc_plan.is_none() && dither_chunk_key.is_some() {
            let ck = dither_chunk_key.unwrap();
            let keep_sz: bool = match config.preserve_signed_zero {
                Some(b) => b,
                None => true,
            };
            assert(sc_stats@ == sc_shape@);
            let grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_stats@);
            let csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_stats@);
            assert forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi)]
                0 <= i < num_elems as int
            implies ({
                let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bwi);
                let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi);
                let tid = crate::tile_proof::elem_tile_id_spec(shape@, grid_seq, csc_seq, i as nat);
                let orig = crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tid);
                let clip = crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, tid);
                let loc = crate::tile_proof::tile_local_idx_spec(shape@, orig, clip, i as nat);
                let sc_key = crate::dither::derive_subchunk_key_spec(ck, tid as u64);
                crate::dither::float_abs_elem_dither_or_exact_spec(dtype, r0, r1, keep_sz, sc_key, loc)
            }) by {
                let tid = crate::tile_proof::elem_tile_id_spec(shape@, grid_seq, csc_seq, i as nat) as int;
                let orig = crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tid as nat);
                let clip = crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, tid as nat);
                let loc = crate::tile_proof::tile_local_idx_spec(shape@, orig, clip, i as nat) as int;
                let _ = sc_bufs@[tid];
                let _ = dec_tiles_acc[tid][loc];
            };
        }
    }
    let cnt_dithered = count_dithered_subchunks_exec(sc_bufs.as_slice());
    Ok((
        out,
        crate::nd::EncodeStats {
            chosen_plan: plan_stats,
            subchunk_shape: sc_stats,
            num_subchunks,
            mode_all_nodata: cnt_all_nodata,
            mode_constant: cnt_constant,
            mode_raw: cnt_raw,
            mode_lp: cnt_lp,
            mode_dithered: cnt_dithered,
            dither_chunk_key,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn transcode_dithered_tile_at(
    encoded: &[u8],
    dir: &crate::decoder::ChunkDirectory,
    orig_data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    clipped: &[usize],
    num_elems: usize,
    chosen_plan: &DimPlan,
    nodata: NodataValue,
    tile_idx: usize,
    config: &crate::nd::EncodeConfig,
    sm_mode: u8,
    Ghost(grid_seq): Ghost<Seq<usize>>,
    Ghost(csc_seq): Ghost<Seq<usize>>,
) -> (res: Result<(u64, Vec<u8>, Ghost<Seq<u64>>), crate::error::LpcodecError>)
    requires
        shape@.len() <= 15,
        dir.plan_spec().wf(shape@.len()),
        chosen_plan.wf(shape@.len()),
        nodata.wf_for_dtype_spec(dtype),
        num_elems > 0,
        num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
        num_elems as nat == shape_suffix_prod(shape@, 0),
        orig_data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        orig_data@.len() <= (usize::MAX / 16) as nat,
        full_strides@.len() == shape@.len(),
        origin@.len() == shape@.len(),
        clipped@.len() == shape@.len(),
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] clipped@[d] >= 1
            && (origin@[d] as nat) + (clipped@[d] as nat) <= (shape@[d] as nat),
        origin@ == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tile_idx as nat),
        clipped@ == crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, tile_idx as nat),
    ensures
        (orig_data@.len() < u32::MAX as nat) ==> res.is_ok(),
        match res {
            Ok((_mode, sc_bytes, raw_g)) => {
                1 <= sc_bytes@.len() <= u32::MAX as usize
                && raw_g@.len() == shape_suffix_prod(clipped@, 0)
                && sc_bytes@.len() <= 1 + raw_g@.len() * (dtype.byte_width_spec() as nat)
                && spec_decode_one_subchunk_seq(
                    sc_bytes@,
                    clipped@,
                    chosen_plan.perm_spec(),
                    chosen_plan.groups_spec(),
                    dtype,
                    nodata,
                    default_nodata_bits_spec(dtype, nodata),
                ) == Some(raw_g@)
                && extracted_tile_ok_spec(raw_g@, orig_data@, shape@, grid_seq, csc_seq, dtype, tile_idx as nat)
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    proof {
        crate::tile_proof::lemma_establish_tile_valid(shape@, full_strides@, origin@, clipped@, num_elems);
        lemma_shape_prod_eq_suffix_prod(clipped@);
        crate::order::lemma_suffix_prod_pos(clipped@, 0);
        crate::order::lemma_suffix_prod_mono_pointwise(clipped@, shape@, 0);
    }
    let raw = crate::tile_proof::extract_subchunk_raw_verified(
        orig_data, dtype, shape, full_strides, origin, clipped, num_elems,
    )?;
    proof {
        let bw_n = dtype.byte_width_spec() as nat;
        let rlen = raw@.len();
        assert(rlen >= 1 && rlen <= num_elems as nat);
        assert(rlen * bw_n <= (num_elems as nat) * bw_n) by (nonlinear_arith)
            requires rlen <= num_elems as nat, bw_n >= 1;
        assert(rlen <= orig_data@.len()) by (nonlinear_arith)
            requires rlen * bw_n <= orig_data@.len(), bw_n >= 1;
        assert(rlen <= ((isize::MAX as usize) / 8) as nat);
        assert(1 + rlen * bw_n <= (usize::MAX / 8) as nat);
        assert(extracted_tile_ok_spec(raw@, orig_data@, shape@, grid_seq, csc_seq, dtype, tile_idx as nat)) by {
            reveal(extracted_tile_ok_spec);
        };
    }
    let tried = match dir.subchunk_slice_opt(encoded, tile_idx) {
        Some(old_sc) => crate::dither::try_transcode_dithered_subchunk_verified(
            old_sc,
            raw.as_slice(),
            clipped,
            dir.plan(),
            chosen_plan,
            dtype,
            nodata,
            config.enable_decimal_float,
            sm_mode,
            config.enable_rice,
            config.enable_slice_k,
            config.enable_sparse_bg,
        ),
        None => None,
    };
    let (mode, sc_bytes) = match tried {
        Some(pair) => pair,
        None => encode_one_subchunk_lossless(
            raw.as_slice(),
            clipped,
            chosen_plan,
            dtype,
            nodata,
            config.enable_decimal_float,
            sm_mode,
            config.enable_rice,
            config.enable_slice_k,
            config.enable_sparse_bg,
        ),
    };
    if sc_bytes.len() > u32::MAX as usize {
        proof {
            assert(sc_bytes@.len() <= 1 + raw@.len() * (dtype.byte_width_spec() as nat));
            assert(raw@.len() * (dtype.byte_width_spec() as nat) <= orig_data@.len());
            assert(orig_data@.len() >= u32::MAX as nat);
        }
        return Err(LpcodecError::InvalidConfig("single subchunk exceeds 4 GiB limit"));
    }
    Ok((mode, sc_bytes, Ghost(raw@)))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(45))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn transcode_dithered_subchunks_inner(
    encoded: &[u8],
    dir: &crate::decoder::ChunkDirectory,
    orig_data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    sc_shape: &[usize],
    nodata: NodataValue,
    chosen_plan: &DimPlan,
    config: &crate::nd::EncodeConfig,
    num_elems: usize,
) -> (res: Result<
    (
        Vec<Vec<u8>>,
        Ghost<Seq<Seq<u8>>>,
        Ghost<Seq<Seq<u64>>>,
        usize,
        usize,
        usize,
        usize,
        usize,
    ),
    crate::error::LpcodecError,
>)
    requires
        shape@.len() <= 15,
        sc_shape@.len() == shape@.len(),
        dir.plan_spec().wf(shape@.len()),
        chosen_plan.wf(shape@.len()),
        nodata.wf_for_dtype_spec(dtype),
        num_elems > 0,
        num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
        orig_data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        orig_data@.len() <= (usize::MAX / 16) as nat,
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] <= u32::MAX as usize,
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] sc_shape@[d] >= 1 && sc_shape@[d] <= u32::MAX as usize,
    ensures
        (orig_data@.len() < u32::MAX as nat) ==> res.is_ok(),
        match res {
            Ok((sc_bufs, sc_seqs_g, raw_tiles_g, num_subchunks, _, _, _, _)) => {
                let grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
                let csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
                let def_nd = default_nodata_bits_spec(dtype, nodata);
                let lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
                num_subchunks >= 1
                && (num_subchunks as nat) <= (num_elems as nat)
                && num_subchunks as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, shape@.len() as int)
                && num_subchunks as nat == shape_suffix_prod(grid_seq, 0)
                && sc_bufs@.len() == num_subchunks
                && sc_seqs_g@.len() == num_subchunks
                && raw_tiles_g@.len() == num_subchunks
                && crate::decoder::seq_usize_prefix_sum(lens, num_subchunks as int)
                    <= (num_subchunks as nat) + orig_data@.len()
                && forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==> (
                    1 <= sc_bufs@[k]@.len() <= u32::MAX as usize
                    && sc_seqs_g@[k] == sc_bufs@[k]@
                    && spec_decode_one_subchunk_seq(
                        sc_seqs_g@[k],
                        crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                        chosen_plan.perm_spec(),
                        chosen_plan.groups_spec(),
                        dtype,
                        nodata,
                        def_nd,
                    ) == Some(raw_tiles_g@[k])
                )
                && forall|k: int| #![trigger raw_tiles_g@[k]] 0 <= k < raw_tiles_g@.len() ==>
                    extracted_tile_ok_spec(raw_tiles_g@[k], orig_data@, shape@, grid_seq, csc_seq, dtype, k as nat)
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    let ndim = shape.len();
    proof {
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape@, ndim as int);
        crate::tile_proof::lemma_grid_tile_count_le_shape_prod(shape@, sc_shape@, ndim as int);
        lemma_shape_prod_eq_suffix_prod(shape@);
        crate::decoder::lemma_grid_tile_count_pos_pub(shape@, sc_shape@, ndim as int);
    }
    let mut grid = crate::decoder::SubchunkGrid::new(shape, sc_shape)?;
    let num_subchunks = grid.total_tiles;
    let full_strides = crate::order::compute_strides_checked(shape).unwrap();
    let ghost grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
    let ghost csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
    let ghost def_nd = default_nodata_bits_spec(dtype, nodata);

    let mut origin: Vec<usize> = Vec::with_capacity(ndim);
    let mut clipped: Vec<usize> = Vec::with_capacity(ndim);
    let mut oi: usize = 0;
    while oi < ndim
        invariant
            0 <= oi <= ndim,
            origin@.len() == oi,
            clipped@.len() == oi,
        decreases ndim - oi,
    {
        origin.push(0);
        clipped.push(0);
        oi += 1;
    }

    let mut sc_bufs: Vec<Vec<u8>> = Vec::with_capacity(num_subchunks);
    let ghost mut sc_seqs_acc: Seq<Seq<u8>> = Seq::empty();
    let ghost mut raw_tiles_acc: Seq<Seq<u64>> = Seq::empty();
    let mut cnt_all_nodata: usize = 0;
    let mut cnt_constant: usize = 0;
    let mut cnt_raw: usize = 0;
    let mut cnt_lp: usize = 0;
    let sm_mode: u8 = if !config.enable_sign_mag_float {
        0
    } else if matches!(config.order_strategy, crate::order::OrderStrategy::Exhaustive) {
        2
    } else {
        1
    };

    let eff_threads = crate::par::effective_threads(config.num_threads, num_elems);
    if eff_threads > 1 && num_subchunks > 1 {
        let tile_coords = collect_tile_coords_verified(shape, sc_shape)?;
        let tc_ref = tile_coords.as_slice();
        let fs_ref = full_strides.as_slice();
        let par_slots = crate::par::run(
            num_subchunks,
            eff_threads,
            &|k: usize| -> (r: Result<(u64, Vec<u8>, Ghost<Seq<u64>>), LpcodecError>)
                requires
                    k < num_subchunks,
                ensures
                    (orig_data@.len() < u32::MAX as nat) ==> r.is_ok(),
                    match r {
                        Ok((_mode, sc_bytes, raw_g)) => {
                            1 <= sc_bytes@.len() <= u32::MAX as usize
                            && raw_g@.len() == shape_suffix_prod(tc_ref@[k as int].clip_seq(ndim), 0)
                            && sc_bytes@.len() <= 1 + raw_g@.len() * (dtype.byte_width_spec() as nat)
                            && spec_decode_one_subchunk_seq(
                                sc_bytes@,
                                tc_ref@[k as int].clip_seq(ndim),
                                chosen_plan.perm_spec(),
                                chosen_plan.groups_spec(),
                                dtype,
                                nodata,
                                def_nd,
                            ) == Some(raw_g@)
                            && extracted_tile_ok_spec(raw_g@, orig_data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                        }
                        Err(_) => true,
                    },
            {
                let tc = &tc_ref[k];
                let os = crate::decoder::orig_slice(tc, ndim);
                let cs = crate::decoder::clip_slice(tc, ndim);
                transcode_dithered_tile_at(
                    encoded, dir, orig_data, dtype, shape, fs_ref, os, cs,
                    num_elems, chosen_plan, nodata, k, config, sm_mode,
                    Ghost(grid_seq), Ghost(csc_seq),
                )
            },
        );
        let mut rev_slots = crate::decoder::reverse_vec(par_slots);
        let mut si: usize = 0;
        while si < num_subchunks
            invariant
                0 <= si <= num_subchunks,
                num_subchunks >= 1,
                (num_subchunks as nat) <= (num_elems as nat),
                num_subchunks as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, ndim as int),
                num_subchunks as nat == shape_suffix_prod(grid_seq, 0),
                tile_coords@.len() == num_subchunks,
                rev_slots@.len() == num_subchunks - si,
                ndim == shape@.len(),
                ndim <= 15,
                sc_shape@.len() == ndim,
                dir.plan_spec().wf(ndim as nat),
                chosen_plan.wf(ndim as nat),
                nodata.wf_for_dtype_spec(dtype),
                num_elems > 0,
                num_elems as nat == shape_prod_spec(shape@, ndim as int),
                num_elems as nat == shape_suffix_prod(shape@, 0),
                orig_data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
                orig_data@.len() <= (usize::MAX / 16) as nat,
                full_strides@.len() == ndim,
                forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
                grid_seq == crate::tile_proof::grid_dims_spec(shape@, sc_shape@),
                csc_seq == crate::tile_proof::clamped_sc_spec(shape@, sc_shape@),
                def_nd == default_nodata_bits_spec(dtype, nodata),
                sc_bufs@.len() == si,
                sc_seqs_acc.len() == si,
                raw_tiles_acc.len() == si,
                forall|k: int| #![trigger tile_coords@[k]] 0 <= k < num_subchunks ==> (
                    tile_coords@[k].orig_seq(ndim) == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, k as nat)
                    && tile_coords@[k].clip_seq(ndim) == crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat)
                    && forall|d: int| 0 <= d < ndim ==> #[trigger] tile_coords@[k].clip_seq(ndim)[d] >= 1
                        && (tile_coords@[k].orig_seq(ndim)[d] as nat) + (tile_coords@[k].clip_seq(ndim)[d] as nat) <= (shape@[d] as nat)
                ),
                forall|j: int| #![trigger rev_slots@[j]] 0 <= j < rev_slots@.len() ==> ({
                    let k: int = num_subchunks as int - 1 - j;
                    match rev_slots@[j] {
                        Some(r) => ((orig_data@.len() < u32::MAX as nat) ==> r.is_ok()) && match r {
                            Ok((_mode, sc_bytes, raw_g)) => {
                                1 <= sc_bytes@.len() <= u32::MAX as usize
                                && raw_g@.len() == shape_suffix_prod(tile_coords@[k].clip_seq(ndim), 0)
                                && sc_bytes@.len() <= 1 + raw_g@.len() * (dtype.byte_width_spec() as nat)
                                && spec_decode_one_subchunk_seq(
                                    sc_bytes@,
                                    tile_coords@[k].clip_seq(ndim),
                                    chosen_plan.perm_spec(),
                                    chosen_plan.groups_spec(),
                                    dtype,
                                    nodata,
                                    def_nd,
                                ) == Some(raw_g@)
                                && extracted_tile_ok_spec(raw_g@, orig_data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                            }
                            Err(_) => true,
                        },
                        None => true,
                    }
                }),
                crate::decoder::seq_usize_prefix_sum(
                    Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize),
                    sc_bufs@.len() as int,
                ) <= (si as nat)
                    + crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, si as nat)
                        * (dtype.byte_width_spec() as nat),
                forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==> (
                    1 <= sc_bufs@[k]@.len() <= u32::MAX as usize
                    && sc_seqs_acc[k] == sc_bufs@[k]@
                    && spec_decode_one_subchunk_seq(
                        sc_seqs_acc[k],
                        crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                        chosen_plan.perm_spec(),
                        chosen_plan.groups_spec(),
                        dtype,
                        nodata,
                        def_nd,
                    ) == Some(raw_tiles_acc[k])
                ),
                forall|k: int| #![trigger raw_tiles_acc[k]] 0 <= k < raw_tiles_acc.len() ==>
                    extracted_tile_ok_spec(raw_tiles_acc[k], orig_data@, shape@, grid_seq, csc_seq, dtype, k as nat),
            decreases num_subchunks - si,
        {
            proof {
                assert(num_subchunks as int - 1 - (rev_slots@.len() - 1) == si as int);
            }
            let tc = &tile_coords[si];
            let os = crate::decoder::orig_slice(tc, ndim);
            let cs = crate::decoder::clip_slice(tc, ndim);
            let slot = rev_slots.pop().unwrap();
            let (mode, sc_bytes, Ghost(raw_seq)) = match slot {
                Some(r) => r?,
                None => transcode_dithered_tile_at(
                    encoded, dir, orig_data, dtype, shape, full_strides.as_slice(), os, cs,
                    num_elems, chosen_plan, nodata, si, config, sm_mode,
                    Ghost(grid_seq), Ghost(csc_seq),
                )?,
            };
            let ghost sc_seq = sc_bytes@;
            let ghost pre_bufs = sc_bufs@;
            let ghost pre_lens = Seq::new(pre_bufs.len(), |i: int| pre_bufs[i]@.len() as usize);
            sc_bufs.push(sc_bytes);
            proof {
                assert(sc_bufs@ =~= pre_bufs.push(sc_bufs@[pre_bufs.len() as int]));
                let new_lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
                assert(new_lens =~= pre_lens.push(sc_seq.len() as usize));
                lemma_prefix_sum_push_local(pre_lens, sc_seq.len() as usize);
                let bw_n = dtype.byte_width_spec() as nat;
                let t_prev = crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, si as nat);
                let t_cur = shape_suffix_prod(cs@, 0);
                assert(t_cur == raw_seq.len());
                assert((t_prev + t_cur) * bw_n == t_prev * bw_n + t_cur * bw_n) by (nonlinear_arith);
                assert(crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, (si + 1) as nat)
                    == t_prev + t_cur);
                sc_seqs_acc = sc_seqs_acc.push(sc_seq);
                raw_tiles_acc = raw_tiles_acc.push(raw_seq);
            }
            if mode == SC_MODE_ALL_NODATA {
                cnt_all_nodata = cnt_all_nodata.saturating_add(1);
            } else if mode == SC_MODE_CONSTANT {
                cnt_constant = cnt_constant.saturating_add(1);
            } else if mode == SC_MODE_RAW {
                cnt_raw = cnt_raw.saturating_add(1);
            } else if mode == SC_MODE_LP {
                cnt_lp = cnt_lp.saturating_add(1);
            }
            si += 1;
        }
        proof {
            crate::tile_proof::lemma_tile_elems_sum_eq_total(shape@, grid_seq, csc_seq);
        }
        return Ok((
            sc_bufs,
            Ghost(sc_seqs_acc),
            Ghost(raw_tiles_acc),
            num_subchunks,
            cnt_all_nodata,
            cnt_constant,
            cnt_raw,
            cnt_lp,
        ));
    }

    while grid.next_tile(&mut origin, &mut clipped)
        invariant
            grid.wf(),
            grid.full_shape@ == shape@,
            grid.grid@ == grid_seq,
            grid.sc_shape@ == csc_seq,
            grid_seq == crate::tile_proof::grid_dims_spec(shape@, sc_shape@),
            csc_seq == crate::tile_proof::clamped_sc_spec(shape@, sc_shape@),
            grid.total_tiles == num_subchunks,
            num_subchunks >= 1,
            (num_subchunks as nat) <= (num_elems as nat),
            num_subchunks as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, ndim as int),
            ndim == shape@.len(),
            ndim <= 15,
            sc_shape@.len() == ndim,
            dir.plan_spec().wf(ndim as nat),
            chosen_plan.wf(ndim as nat),
            nodata.wf_for_dtype_spec(dtype),
            num_elems > 0,
            num_elems as nat == shape_prod_spec(shape@, ndim as int),
            num_elems as nat == shape_suffix_prod(shape@, 0),
            orig_data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
            orig_data@.len() <= (usize::MAX / 16) as nat,
            full_strides@.len() == ndim,
            forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
            forall|d: int| 0 <= d < ndim ==> #[trigger] shape@[d] >= 1 && shape@[d] <= u32::MAX as usize,
            forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1 && sc_shape@[d] <= u32::MAX as usize,
            origin@.len() == ndim,
            clipped@.len() == ndim,
            def_nd == default_nodata_bits_spec(dtype, nodata),
            sc_bufs@.len() == grid.emitted,
            sc_seqs_acc.len() == grid.emitted,
            raw_tiles_acc.len() == grid.emitted,
            crate::decoder::seq_usize_prefix_sum(
                Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize),
                sc_bufs@.len() as int,
            ) <= (grid.emitted as nat)
                + crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, grid.emitted as nat)
                    * (dtype.byte_width_spec() as nat),
            forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==> (
                1 <= sc_bufs@[k]@.len() <= u32::MAX as usize
                && sc_seqs_acc[k] == sc_bufs@[k]@
                && spec_decode_one_subchunk_seq(
                    sc_seqs_acc[k],
                    crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                    chosen_plan.perm_spec(),
                    chosen_plan.groups_spec(),
                    dtype,
                    nodata,
                    def_nd,
                ) == Some(raw_tiles_acc[k])
            ),
            forall|k: int| #![trigger raw_tiles_acc[k]] 0 <= k < raw_tiles_acc.len() ==>
                extracted_tile_ok_spec(raw_tiles_acc[k], orig_data@, shape@, grid_seq, csc_seq, dtype, k as nat),
        decreases grid.total_tiles - grid.emitted,
    {
        let ghost si_nat: nat = (grid.emitted - 1) as nat;
        let (mode, sc_bytes, Ghost(raw_seq)) = transcode_dithered_tile_at(
            encoded, dir, orig_data, dtype, shape, full_strides.as_slice(),
            origin.as_slice(), clipped.as_slice(),
            num_elems, chosen_plan, nodata, grid.emitted - 1, config, sm_mode,
            Ghost(grid_seq), Ghost(csc_seq),
        )?;
        let ghost sc_seq = sc_bytes@;
        let ghost pre_bufs = sc_bufs@;
        let ghost pre_lens = Seq::new(pre_bufs.len(), |i: int| pre_bufs[i]@.len() as usize);
        sc_bufs.push(sc_bytes);
        proof {
            assert(sc_bufs@ =~= pre_bufs.push(sc_bufs@[pre_bufs.len() as int]));
            let new_lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
            assert(new_lens =~= pre_lens.push(sc_seq.len() as usize));
            lemma_prefix_sum_push_local(pre_lens, sc_seq.len() as usize);
            let bw_n = dtype.byte_width_spec() as nat;
            let t_prev = crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, si_nat);
            let t_cur = shape_suffix_prod(clipped@, 0);
            assert(t_cur == raw_seq.len());
            assert((t_prev + t_cur) * bw_n == t_prev * bw_n + t_cur * bw_n) by (nonlinear_arith);
            assert(crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, (si_nat + 1) as nat)
                == t_prev + t_cur);
            sc_seqs_acc = sc_seqs_acc.push(sc_seq);
            raw_tiles_acc = raw_tiles_acc.push(raw_seq);
        }
        if mode == SC_MODE_ALL_NODATA {
            cnt_all_nodata = cnt_all_nodata.saturating_add(1);
        } else if mode == SC_MODE_CONSTANT {
            cnt_constant = cnt_constant.saturating_add(1);
        } else if mode == SC_MODE_RAW {
            cnt_raw = cnt_raw.saturating_add(1);
        } else if mode == SC_MODE_LP {
            cnt_lp = cnt_lp.saturating_add(1);
        }
    }
    proof {
        crate::tile_proof::lemma_tile_elems_sum_eq_total(shape@, grid_seq, csc_seq);
    }
    Ok((
        sc_bufs,
        Ghost(sc_seqs_acc),
        Ghost(raw_tiles_acc),
        num_subchunks,
        cnt_all_nodata,
        cnt_constant,
        cnt_raw,
        cnt_lp,
    ))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(60))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn transcode_dithered_chunk_verified(
    encoded: &[u8],
    dir: &crate::decoder::ChunkDirectory,
    orig_data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    sc_shape: &[usize],
    nodata: NodataValue,
    config: &crate::nd::EncodeConfig,
    num_elems: usize,
) -> (res: Result<(Vec<u8>, crate::nd::EncodeStats), crate::error::LpcodecError>)
    requires
        shape@.len() <= 15,
        sc_shape@.len() == shape@.len(),
        dir.plan_spec().wf(shape@.len()),
        nodata.wf_for_dtype_spec(dtype),
        num_elems > 0,
        num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
        orig_data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        orig_data@.len() <= (usize::MAX / 16) as nat,
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] <= u32::MAX as usize,
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] sc_shape@[d] >= 1 && sc_shape@[d] <= u32::MAX as usize,
        match config.order_strategy {
            crate::order::OrderStrategy::Fixed(p) => p.wf(shape@.len()),
            _ => true,
        },
    ensures
        (orig_data@.len() < u32::MAX as nat
            && 153 + 5 * (num_elems as nat) + orig_data@.len() <= (usize::MAX / 8) as nat)
            ==> res.is_ok(),
        match res {
            Ok((out, stats)) => {
                1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat
                && out@.len() <= 153 + 5 * (stats.num_subchunks as nat) + orig_data@.len()
                && (stats.num_subchunks == 1 ==> out@.len() <= 154 + orig_data@.len())
                && crate::decoder::spec_decode_array(out@, num_elems)
                    == Some((dtype, shape@, orig_data@))
                && (forall|lim: usize|
                    #![trigger crate::decoder::spec_decode_array(out@, lim)]
                    lim >= num_elems ==>
                        crate::decoder::spec_decode_array(out@, lim)
                            == Some((dtype, shape@, orig_data@)))
            }
            Err(_) => true,
        },
{
    let ndim = shape.len();
    let chosen_plan: DimPlan = match &config.order_strategy {
        crate::order::OrderStrategy::Fixed(p) => {
            p.validate(ndim)?;
            p.clone_verified()
        }
        _ => choose_single_order_plan_verified(orig_data, dtype, shape, sc_shape, nodata, config),
    };
    let (
        sc_bufs,
        Ghost(sc_seqs_acc),
        Ghost(raw_tiles_acc),
        num_subchunks,
        cnt_all_nodata,
        cnt_constant,
        cnt_raw,
        cnt_lp,
    ) = transcode_dithered_subchunks_inner(
        encoded, dir, orig_data, dtype, shape, sc_shape, nodata, &chosen_plan, config, num_elems,
    )?;
    let sc_stats = clone_usize_slice_exec(sc_shape);
    let plan_stats = chosen_plan.clone_verified();
    let out = crate::framing_proof::assemble_chunk_frame(
        dtype, shape, sc_shape, nodata, &chosen_plan, sc_bufs.as_slice(),
    )?;
    proof {
        let hdr = crate::decoder::parse_chunk_header_spec(out@, num_elems).unwrap();
        assert forall|k: int| #![trigger sc_seqs_acc[k]] #![trigger hdr.sc_lens[k]]
            0 <= k < hdr.sc_lens.len() implies (
                sc_seqs_acc[k].len() == hdr.sc_lens[k]
                && out@.subrange(
                    (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int),
                    (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int) + (hdr.sc_lens[k] as int),
                ) =~= sc_seqs_acc[k]
            )
        by {
            let b_k = sc_bufs@[k];
            assert(sc_seqs_acc[k] == b_k@);
        };
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape@, ndim as int);
        lemma_shape_prod_eq_suffix_prod(shape@);
        lemma_assembled_chunk_decodes(
            out@, orig_data@, dtype, shape@, sc_shape@, nodata,
            chosen_plan.perm_spec(), chosen_plan.groups_spec(),
            sc_seqs_acc, raw_tiles_acc, num_elems,
        );
    }
    let cnt_dithered = count_dithered_subchunks_exec(sc_bufs.as_slice());
    Ok((
        out,
        crate::nd::EncodeStats {
            chosen_plan: plan_stats,
            subchunk_shape: sc_stats,
            num_subchunks,
            mode_all_nodata: cnt_all_nodata,
            mode_constant: cnt_constant,
            mode_raw: cnt_raw,
            mode_lp: cnt_lp,
            mode_dithered: cnt_dithered,
            dither_chunk_key: None,
        },
    ))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(65))]
#[allow(clippy::too_many_arguments)]
fn encode_tile_hetero_broadcast_at(
    data: &[u8],
    map_f64_le: &[u8],
    map_shape: &[usize],
    ps_slice: &[usize],
    pstrides_slice: &[usize],
    dtype: Dtype,
    shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    clipped: &[usize],
    num_elems: usize,
    map_elems: usize,
    chosen_plan: &DimPlan,
    nodata: NodataValue,
    keep_signed_zero: bool,
    dither_key_opt: Option<[u32; 4]>,
    tile_idx: usize,
    config: &crate::nd::EncodeConfig,
    sm_mode: u8,
    policy: crate::quant::InvalidMapEntryPolicy,
    Ghost(grid_seq): Ghost<Seq<usize>>,
    Ghost(csc_seq): Ghost<Seq<usize>>,
) -> (res: Result<(u64, Vec<u8>, Ghost<Seq<u64>>, Ghost<Seq<u64>>), crate::error::LpcodecError>)
    requires
        shape@.len() <= 15,
        chosen_plan.wf(shape@.len()),
        nodata.wf_for_dtype_spec(dtype),
        num_elems > 0,
        num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
        num_elems as nat == shape_suffix_prod(shape@, 0),
        data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        data@.len() <= (usize::MAX / 16) as nat,
        crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@),
        ps_slice@ == crate::tile_proof::padded_map_shape_spec(map_shape@, shape@.len()),
        ps_slice@.len() == shape@.len(),
        pstrides_slice@.len() == shape@.len(),
        map_elems > 0,
        map_elems <= (usize::MAX / 8),
        (map_elems as nat) == shape_suffix_prod(ps_slice@, 0),
        map_f64_le@.len() == (map_elems as nat) * 8,
        forall|d: int| 0 <= d < ps_slice@.len() ==>
            #[trigger] pstrides_slice@[d] as nat == shape_suffix_prod(ps_slice@, d + 1),
        full_strides@.len() == shape@.len(),
        origin@.len() == shape@.len(),
        clipped@.len() == shape@.len(),
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] clipped@[d] >= 1
            && (origin@[d] as nat) + (clipped@[d] as nat) <= (shape@[d] as nat),
        origin@ == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tile_idx as nat),
        clipped@ == crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, tile_idx as nat),
    ensures
        (data@.len() < u32::MAX as nat
            && (matches!(policy, crate::quant::InvalidMapEntryPolicy::Lossless)
                || forall|g: int|
                    #![trigger crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * (dtype.byte_width_spec() as int))]
                    0 <= g < num_elems as int ==> (
                        crate::quant::raw_elem_needs_abs_tol_spec(
                            dtype,
                            nodata,
                            crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * (dtype.byte_width_spec() as int)),
                        ) ==> crate::quant::f64_bits_nonneg_finite_spec(
                            crate::dtype::le_bytes_to_u64_spec(
                                map_f64_le@,
                                Dtype::F64,
                                (crate::tile_proof::broadcast_flat_idx_spec(map_shape@, shape@, g as nat) as int) * 8,
                            ),
                        )
                    ))) ==> res.is_ok(),
        match res {
            Ok((_mode, sc_bytes, orig_g, dec_g)) => {
                1 <= sc_bytes@.len() <= u32::MAX as usize
                && orig_g@.len() == shape_suffix_prod(clipped@, 0)
                && dec_g@.len() == orig_g@.len()
                && sc_bytes@.len() <= 1 + orig_g@.len() * (dtype.byte_width_spec() as nat)
                && spec_decode_one_subchunk_seq(
                    sc_bytes@,
                    clipped@,
                    chosen_plan.perm_spec(),
                    chosen_plan.groups_spec(),
                    dtype,
                    nodata,
                    default_nodata_bits_spec(dtype, nodata),
                ) == Some(dec_g@)
                && extracted_tile_ok_spec(orig_g@, data@, shape@, grid_seq, csc_seq, dtype, tile_idx as nat)
                && (if dtype.is_float_spec() {
                    crate::dither::tile_float_abs_dither_integrity_spec(
                        dtype, orig_g@, dec_g@, keep_signed_zero, dither_key_opt, true, tile_idx as nat,
                    )
                } else {
                    crate::dither::tile_int_abs_dither_integrity_spec(
                        dtype, orig_g@, dec_g@, dither_key_opt, true, tile_idx as nat,
                    )
                })
                && forall|j: int| #![trigger dec_g@[j]] 0 <= j < dec_g@.len() ==> (
                    (dec_g@[j] & dtype.width_mask_spec()) == dec_g@[j]
                    && crate::quant::hetero_abs_elem_with_policy_ok(
                        dtype,
                        nodata,
                        orig_g@[j],
                        dec_g@[j],
                        crate::dtype::le_bytes_to_u64_spec(
                            map_f64_le@,
                            Dtype::F64,
                            (crate::tile_proof::broadcast_flat_idx_spec(
                                map_shape@,
                                shape@,
                                crate::tile_proof::tile_global_idx(shape@, origin@, clipped@, j as nat),
                            ) as int) * 8,
                        ),
                        policy,
                    )
                )
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    proof {
        crate::tile_proof::lemma_establish_tile_valid(shape@, full_strides@, origin@, clipped@, num_elems);
        lemma_shape_prod_eq_suffix_prod(clipped@);
        crate::order::lemma_suffix_prod_pos(clipped@, 0);
        crate::order::lemma_suffix_prod_mono_pointwise(clipped@, shape@, 0);
        assert(crate::quant::f64_bits_nonneg_finite_spec(0u64)) by (bit_vector);
    }
    let raw_probe = crate::tile_proof::extract_subchunk_raw_verified(
        data, dtype, shape, full_strides, origin, clipped, num_elems,
    )?;
    let err_raw = crate::tile_proof::extract_subchunk_broadcast_f64_verified(
        map_f64_le, map_shape, ps_slice, pstrides_slice,
        shape, full_strides, origin, clipped, num_elems, map_elems,
    )?;
    let ghost all_map_ok = forall|g: int|
        #![trigger crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * (dtype.byte_width_spec() as int))]
        0 <= g < num_elems as int ==> (
            crate::quant::raw_elem_needs_abs_tol_spec(
                dtype,
                nodata,
                crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * (dtype.byte_width_spec() as int)),
            ) ==> crate::quant::f64_bits_nonneg_finite_spec(
                crate::dtype::le_bytes_to_u64_spec(
                    map_f64_le@,
                    Dtype::F64,
                    (crate::tile_proof::broadcast_flat_idx_spec(map_shape@, shape@, g as nat) as int) * 8,
                ),
            )
        );
    let ghost all_tile_err_ok = forall|m: int| #![trigger err_raw@[m]]
        0 <= m < raw_probe@.len() && crate::quant::raw_elem_needs_abs_tol_spec(dtype, nodata, raw_probe@[m])
            ==> crate::quant::f64_bits_nonneg_finite_spec(err_raw@[m]);
    proof {
        let n_tile = raw_probe@.len();
        assert(err_raw@.len() == n_tile);
        if all_map_ok {
            let bwi = dtype.byte_width_spec() as int;
            assert forall|m: int| #![trigger err_raw@[m]]
                0 <= m < n_tile && crate::quant::raw_elem_needs_abs_tol_spec(dtype, nodata, raw_probe@[m])
            implies crate::quant::f64_bits_nonneg_finite_spec(err_raw@[m]) by {
                crate::tile_proof::lemma_tile_global_idx_props(shape@, origin@, clipped@, m as nat);
                let gi = crate::tile_proof::tile_global_idx(shape@, origin@, clipped@, m as nat) as int;
                assert(0 <= gi && gi < num_elems as int);
                assert(raw_probe@[m] == crate::dtype::le_bytes_to_u64_spec(data@, dtype, gi * bwi));
                assert(err_raw@[m] == crate::dtype::le_bytes_to_u64_spec(
                    map_f64_le@,
                    Dtype::F64,
                    (crate::tile_proof::broadcast_flat_idx_spec(map_shape@, shape@, gi as nat) as int) * 8,
                ));
            };
        }
    }

    if dtype.is_float() {
        let n = raw_probe.len();
        let mut has_any = false;
        let mut min_abs_b: u64 = 0;
        let mut j: usize = 0;
        while j < n
            invariant
                0 <= j <= n,
                n == raw_probe@.len(),
                err_raw@.len() == n,
                n as nat == shape_suffix_prod(clipped@, 0),
                dtype.is_float_spec(),
                min_abs_b < 0x7FF0_0000_0000_0000u64,
                all_map_ok == (forall|g: int|
                    #![trigger crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * (dtype.byte_width_spec() as int))]
                    0 <= g < num_elems as int ==> (
                        crate::quant::raw_elem_needs_abs_tol_spec(
                            dtype,
                            nodata,
                            crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * (dtype.byte_width_spec() as int)),
                        ) ==> crate::quant::f64_bits_nonneg_finite_spec(
                            crate::dtype::le_bytes_to_u64_spec(
                                map_f64_le@,
                                Dtype::F64,
                                (crate::tile_proof::broadcast_flat_idx_spec(map_shape@, shape@, g as nat) as int) * 8,
                            ),
                        )
                    )),
                all_tile_err_ok == (forall|m: int| #![trigger err_raw@[m]]
                    0 <= m < n && crate::quant::raw_elem_needs_abs_tol_spec(dtype, nodata, raw_probe@[m])
                        ==> crate::quant::f64_bits_nonneg_finite_spec(err_raw@[m])),
                all_map_ok ==> all_tile_err_ok,
                forall|m: int| #![trigger raw_probe@[m]] 0 <= m < n ==>
                    (raw_probe@[m] & dtype.width_mask_spec()) == raw_probe@[m],
                forall|m: int| #![trigger raw_probe@[m]] 0 <= m < j as int ==> (
                    crate::quant::raw_elem_needs_abs_tol_spec(dtype, nodata, raw_probe@[m])
                        ==> ({
                            let e_eff = crate::quant::effective_hetero_err_bits_spec(err_raw@[m], policy);
                            crate::quant::f64_bits_nonneg_finite_spec(e_eff)
                            && has_any
                            && min_abs_b <= (e_eff & 0x7FFF_FFFF_FFFF_FFFFu64)
                        })
                ),
            decreases n - j,
        {
            let ghost prev_min = min_abs_b;
            let ghost prev_has = has_any;
            let r = raw_probe[j];
            let needs_tol = crate::quant::raw_elem_needs_abs_tol_exec(dtype, nodata, r);
            if needs_tol {
                let eb = err_raw[j];
                let clean = eb & 0x7FFF_FFFF_FFFF_FFFFu64;
                let is_neg = (eb >> 63u32) != 0u64;
                proof {
                    assert(
                        crate::quant::f64_bits_nonneg_finite_spec(eb)
                            == (clean < 0x7FF0_0000_0000_0000u64 && (!is_neg || clean == 0u64))
                    ) by (bit_vector)
                        requires clean == (eb & 0x7FFF_FFFF_FFFF_FFFFu64),
                                 is_neg == ((eb >> 63u32) != 0u64);
                }
                let eff_clean: u64 = if clean >= 0x7FF0_0000_0000_0000u64 || (is_neg && clean != 0u64) {
                    match policy {
                        crate::quant::InvalidMapEntryPolicy::Error => {
                            proof {
                                if all_map_ok {
                                    let _ = err_raw@[j as int];
                                    assert(false);
                                }
                            }
                            return Err(LpcodecError::InvalidConfig(
                                "max_error_map entry at valid element must be finite and >= 0",
                            ));
                        }
                        crate::quant::InvalidMapEntryPolicy::Lossless => {
                            proof {
                                assert((0u64 & 0x7FFF_FFFF_FFFF_FFFFu64) == 0u64
                                    && crate::quant::f64_bits_nonneg_finite_spec(0u64))
                                    by (bit_vector);
                            }
                            0u64
                        }
                    }
                } else {
                    clean
                };
                if !has_any || eff_clean < min_abs_b {
                    min_abs_b = eff_clean;
                    has_any = true;
                }
                proof {
                    assert(eb == err_raw@[j as int]);
                    let e_eff = crate::quant::effective_hetero_err_bits_spec(err_raw@[j as int], policy);
                    assert(eff_clean == (e_eff & 0x7FFF_FFFF_FFFF_FFFFu64));
                    assert(crate::quant::f64_bits_nonneg_finite_spec(e_eff));
                    assert(has_any && min_abs_b <= (e_eff & 0x7FFF_FFFF_FFFF_FFFFu64));
                }
            }
            proof {
                assert forall|m: int| #![trigger raw_probe@[m]]
                    0 <= m < (j + 1) as int && crate::quant::raw_elem_needs_abs_tol_spec(dtype, nodata, raw_probe@[m])
                implies ({
                    let e_eff = crate::quant::effective_hetero_err_bits_spec(err_raw@[m], policy);
                    crate::quant::f64_bits_nonneg_finite_spec(e_eff)
                    && has_any
                    && min_abs_b <= (e_eff & 0x7FFF_FFFF_FFFF_FFFFu64)
                }) by {
                    if m < j as int {
                        let _ = raw_probe@[m];
                        assert(prev_has);
                        assert(min_abs_b <= prev_min);
                    } else {
                        assert(m == j as int);
                        assert(r == raw_probe@[j as int]);
                        assert(needs_tol);
                    }
                };
            }
            j += 1;
        }
        proof {
            assert(min_abs_b < 0x7FF0_0000_0000_0000u64
                ==> ((min_abs_b >> 52u32) & 0x7FFu64) < 0x7FFu64
                    && (min_abs_b & (1u64 << 63u32)) == 0u64)
                by (bit_vector);
        }
        let (mode, sc_bytes, Ghost(orig_g), Ghost(dec_g)) = encode_tile_float_abs_at(
            data, dtype, shape, full_strides, origin, clipped,
            num_elems, chosen_plan, nodata, min_abs_b, keep_signed_zero,
            dither_key_opt, None, tile_idx, config, sm_mode, Ghost(grid_seq), Ghost(csc_seq),
        )?;
        proof {
            reveal(extracted_tile_ok_spec);
            assert forall|m: int| #![trigger dec_g[m]] 0 <= m < dec_g.len() implies (
                (dec_g[m] & dtype.width_mask_spec()) == dec_g[m]
                && crate::quant::hetero_abs_elem_with_policy_ok(
                    dtype,
                    nodata,
                    orig_g[m],
                    dec_g[m],
                    crate::dtype::le_bytes_to_u64_spec(
                        map_f64_le@,
                        Dtype::F64,
                        (crate::tile_proof::broadcast_flat_idx_spec(
                            map_shape@,
                            shape@,
                            crate::tile_proof::tile_global_idx(shape@, origin@, clipped@, m as nat),
                        ) as int) * 8,
                    ),
                    policy,
                )
            ) by {
                assert(orig_g[m] == raw_probe@[m]);
                let eb = err_raw@[m];
                assert(eb == crate::dtype::le_bytes_to_u64_spec(
                    map_f64_le@,
                    Dtype::F64,
                    (crate::tile_proof::broadcast_flat_idx_spec(
                        map_shape@,
                        shape@,
                        crate::tile_proof::tile_global_idx(shape@, origin@, clipped@, m as nat),
                    ) as int) * 8,
                ));
                let e_eff = crate::quant::effective_hetero_err_bits_spec(eb, policy);
                assert(crate::quant::float_abs_elem_ok(dtype, nodata, orig_g[m], dec_g[m], min_abs_b));
                if !nodata.is_nodata_raw_spec(dtype, orig_g[m])
                    && crate::quant::float_is_finite_spec(dtype, orig_g[m])
                {
                    assert(crate::quant::raw_elem_needs_abs_tol_spec(dtype, nodata, raw_probe@[m]));
                    let _ = raw_probe@[m];
                    assert(crate::quant::f64_bits_nonneg_finite_spec(e_eff));
                    let clean = e_eff & 0x7FFF_FFFF_FFFF_FFFFu64;
                    assert(clean < 0x7FF0_0000_0000_0000u64) by (bit_vector)
                        requires crate::quant::f64_bits_nonneg_finite_spec(e_eff),
                                 clean == (e_eff & 0x7FFF_FFFF_FFFF_FFFFu64);
                    assert(min_abs_b <= clean && clean < 0x7FF0_0000_0000_0000u64);
                    crate::quant::lemma_float_abs_elem_ok_monotone(
                        dtype, nodata, orig_g[m], dec_g[m], min_abs_b, clean,
                    );
                }
            };
        }
        Ok((mode, sc_bytes, Ghost(orig_g), Ghost(dec_g)))
    } else {
        let n = raw_probe.len();
        let mut has_any = false;
        let mut min_step: u64 = crate::quant::int_step_from_f64_bits(0u64, dtype);
        let mut j: usize = 0;
        while j < n
            invariant
                0 <= j <= n,
                n == raw_probe@.len(),
                err_raw@.len() == n,
                n as nat == shape_suffix_prod(clipped@, 0),
                !dtype.is_float_spec(),
                crate::quant::int_step_valid_for_dtype_spec(dtype, min_step),
                1u64 <= min_step && min_step <= dtype.width_mask_spec(),
                all_map_ok == (forall|g: int|
                    #![trigger crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * (dtype.byte_width_spec() as int))]
                    0 <= g < num_elems as int ==> (
                        crate::quant::raw_elem_needs_abs_tol_spec(
                            dtype,
                            nodata,
                            crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * (dtype.byte_width_spec() as int)),
                        ) ==> crate::quant::f64_bits_nonneg_finite_spec(
                            crate::dtype::le_bytes_to_u64_spec(
                                map_f64_le@,
                                Dtype::F64,
                                (crate::tile_proof::broadcast_flat_idx_spec(map_shape@, shape@, g as nat) as int) * 8,
                            ),
                        )
                    )),
                all_tile_err_ok == (forall|m: int| #![trigger err_raw@[m]]
                    0 <= m < n && crate::quant::raw_elem_needs_abs_tol_spec(dtype, nodata, raw_probe@[m])
                        ==> crate::quant::f64_bits_nonneg_finite_spec(err_raw@[m])),
                all_map_ok ==> all_tile_err_ok,
                forall|m: int| #![trigger raw_probe@[m]] 0 <= m < n ==>
                    (raw_probe@[m] & dtype.width_mask_spec()) == raw_probe@[m],
                forall|m: int| #![trigger raw_probe@[m]] 0 <= m < j as int ==> (
                    !nodata.is_nodata_raw_spec(dtype, raw_probe@[m])
                        ==> ({
                            let e_eff = crate::quant::effective_hetero_err_bits_spec(err_raw@[m], policy);
                            crate::quant::f64_bits_nonneg_finite_spec(e_eff)
                            && has_any
                            && min_step <= crate::quant::int_step_from_f64_bits_spec(
                                e_eff & 0x7FFF_FFFF_FFFF_FFFFu64,
                                dtype,
                            )
                        })
                ),
            decreases n - j,
        {
            let ghost prev_min = min_step;
            let ghost prev_has = has_any;
            let r = raw_probe[j];
            let is_nd = nodata.is_nodata_raw(dtype, r);
            if !is_nd {
                let eb = err_raw[j];
                let clean = eb & 0x7FFF_FFFF_FFFF_FFFFu64;
                let is_neg = (eb >> 63u32) != 0u64;
                proof {
                    assert(
                        crate::quant::f64_bits_nonneg_finite_spec(eb)
                            == (clean < 0x7FF0_0000_0000_0000u64 && (!is_neg || clean == 0u64))
                    ) by (bit_vector)
                        requires clean == (eb & 0x7FFF_FFFF_FFFF_FFFFu64),
                                 is_neg == ((eb >> 63u32) != 0u64);
                }
                let eff_clean: u64 = if clean >= 0x7FF0_0000_0000_0000u64 || (is_neg && clean != 0u64) {
                    match policy {
                        crate::quant::InvalidMapEntryPolicy::Error => {
                            proof {
                                if all_map_ok {
                                    let _ = err_raw@[j as int];
                                    let _ = raw_probe@[j as int];
                                    assert(crate::quant::raw_elem_needs_abs_tol_spec(dtype, nodata, raw_probe@[j as int]));
                                    assert(false);
                                }
                            }
                            return Err(LpcodecError::InvalidConfig(
                                "max_error_map entry at valid element must be finite and >= 0",
                            ));
                        }
                        crate::quant::InvalidMapEntryPolicy::Lossless => {
                            proof {
                                assert((0u64 & 0x7FFF_FFFF_FFFF_FFFFu64) == 0u64
                                    && crate::quant::f64_bits_nonneg_finite_spec(0u64))
                                    by (bit_vector);
                            }
                            0u64
                        }
                    }
                } else {
                    clean
                };
                let step_j = crate::quant::int_step_from_f64_bits(eff_clean, dtype);
                if !has_any || step_j < min_step {
                    min_step = step_j;
                    has_any = true;
                }
                proof {
                    let e_eff = crate::quant::effective_hetero_err_bits_spec(err_raw@[j as int], policy);
                    assert(eff_clean == (e_eff & 0x7FFF_FFFF_FFFF_FFFFu64));
                    assert(step_j == crate::quant::int_step_from_f64_bits_spec(
                        e_eff & 0x7FFF_FFFF_FFFF_FFFFu64,
                        dtype,
                    ));
                    assert(has_any && min_step <= step_j);
                }
            }
            proof {
                assert forall|m: int| #![trigger raw_probe@[m]]
                    0 <= m < (j + 1) as int && !nodata.is_nodata_raw_spec(dtype, raw_probe@[m])
                implies ({
                    let e_eff = crate::quant::effective_hetero_err_bits_spec(err_raw@[m], policy);
                    crate::quant::f64_bits_nonneg_finite_spec(e_eff)
                    && has_any
                    && min_step <= crate::quant::int_step_from_f64_bits_spec(
                        e_eff & 0x7FFF_FFFF_FFFF_FFFFu64,
                        dtype,
                    )
                }) by {
                    if m < j as int {
                        let _ = raw_probe@[m];
                        assert(prev_has);
                        assert(min_step <= prev_min);
                    } else {
                        assert(m == j as int);
                        assert(!is_nd);
                    }
                };
            }
            j += 1;
        }
        let (mode, sc_bytes, Ghost(orig_g), Ghost(dec_g)) = encode_tile_int_abs_at(
            data, dtype, shape, full_strides, origin, clipped,
            num_elems, chosen_plan, nodata, min_step,
            dither_key_opt, None, tile_idx, config, Ghost(grid_seq), Ghost(csc_seq),
        )?;
        proof {
            reveal(extracted_tile_ok_spec);
            assert forall|m: int| #![trigger dec_g[m]] 0 <= m < dec_g.len() implies (
                (dec_g[m] & dtype.width_mask_spec()) == dec_g[m]
                && crate::quant::hetero_abs_elem_with_policy_ok(
                    dtype,
                    nodata,
                    orig_g[m],
                    dec_g[m],
                    crate::dtype::le_bytes_to_u64_spec(
                        map_f64_le@,
                        Dtype::F64,
                        (crate::tile_proof::broadcast_flat_idx_spec(
                            map_shape@,
                            shape@,
                            crate::tile_proof::tile_global_idx(shape@, origin@, clipped@, m as nat),
                        ) as int) * 8,
                    ),
                    policy,
                )
            ) by {
                assert(orig_g[m] == raw_probe@[m]);
                let eb = err_raw@[m];
                assert(eb == crate::dtype::le_bytes_to_u64_spec(
                    map_f64_le@,
                    Dtype::F64,
                    (crate::tile_proof::broadcast_flat_idx_spec(
                        map_shape@,
                        shape@,
                        crate::tile_proof::tile_global_idx(shape@, origin@, clipped@, m as nat),
                    ) as int) * 8,
                ));
                let e_eff = crate::quant::effective_hetero_err_bits_spec(eb, policy);
                assert(crate::quant::int_abs_elem_ok(dtype, nodata, orig_g[m], dec_g[m], min_step));
                if !nodata.is_nodata_raw_spec(dtype, orig_g[m]) {
                    let _ = raw_probe@[m];
                    assert(crate::quant::f64_bits_nonneg_finite_spec(e_eff));
                    let clean = e_eff & 0x7FFF_FFFF_FFFF_FFFFu64;
                    assert(clean < 0x7FF0_0000_0000_0000u64) by (bit_vector)
                        requires crate::quant::f64_bits_nonneg_finite_spec(e_eff),
                                 clean == (e_eff & 0x7FFF_FFFF_FFFF_FFFFu64);
                    crate::quant::lemma_int_step_from_f64_bits_sound(clean, dtype);
                    let step_m = crate::quant::int_step_from_f64_bits_spec(clean, dtype);
                    assert(min_step <= step_m);
                    crate::quant::lemma_int_abs_elem_ok_monotone(
                        dtype, nodata, orig_g[m], dec_g[m], min_step, step_m,
                    );
                }
            };
        }
        Ok((mode, sc_bytes, Ghost(orig_g), Ghost(dec_g)))
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(50))]
#[allow(clippy::too_many_arguments)]
fn encode_nonempty_subchunks_hetero_broadcast(
    data: &[u8],
    map_f64_le: &[u8],
    map_shape: &[usize],
    ps_slice: &[usize],
    pstrides_slice: &[usize],
    dtype: Dtype,
    shape: &[usize],
    sc_shape: &[usize],
    nodata: NodataValue,
    chosen_plan: &DimPlan,
    config: &crate::nd::EncodeConfig,
    num_elems: usize,
    map_elems: usize,
    policy: crate::quant::InvalidMapEntryPolicy,
) -> (res: Result<
    (
        Vec<Vec<u8>>,
        Ghost<Seq<Seq<u8>>>,
        Ghost<Seq<Seq<u64>>>,
        Ghost<Seq<Seq<u64>>>,
        usize,
        usize,
        usize,
        usize,
        usize,
        Option<[u32; 4]>,
    ),
    crate::error::LpcodecError,
>)
    requires
        shape@.len() <= 15,
        sc_shape@.len() == shape@.len(),
        chosen_plan.wf(shape@.len()),
        nodata.wf_for_dtype_spec(dtype),
        num_elems > 0,
        num_elems <= (usize::MAX / 16),
        num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
        data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        data@.len() <= (usize::MAX / 16) as nat,
        crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@),
        ps_slice@ == crate::tile_proof::padded_map_shape_spec(map_shape@, shape@.len()),
        ps_slice@.len() == shape@.len(),
        pstrides_slice@.len() == shape@.len(),
        map_elems > 0,
        map_elems <= (usize::MAX / 8),
        (map_elems as nat) == shape_suffix_prod(ps_slice@, 0),
        map_f64_le@.len() == (map_elems as nat) * 8,
        forall|d: int| 0 <= d < ps_slice@.len() ==>
            #[trigger] pstrides_slice@[d] as nat == shape_suffix_prod(ps_slice@, d + 1),
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] <= u32::MAX as usize,
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] sc_shape@[d] >= 1 && sc_shape@[d] <= u32::MAX as usize,
    ensures
        (data@.len() < u32::MAX as nat
            && (matches!(policy, crate::quant::InvalidMapEntryPolicy::Lossless)
                || forall|g: int|
                    #![trigger crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * (dtype.byte_width_spec() as int))]
                    0 <= g < num_elems as int ==> (
                        crate::quant::raw_elem_needs_abs_tol_spec(
                            dtype,
                            nodata,
                            crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * (dtype.byte_width_spec() as int)),
                        ) ==> crate::quant::f64_bits_nonneg_finite_spec(
                            crate::dtype::le_bytes_to_u64_spec(
                                map_f64_le@,
                                Dtype::F64,
                                (crate::tile_proof::broadcast_flat_idx_spec(map_shape@, shape@, g as nat) as int) * 8,
                            ),
                        )
                    ))) ==> res.is_ok(),
        match res {
            Ok((sc_bufs, sc_seqs_g, orig_tiles_g, dec_tiles_g, num_subchunks, _, _, _, _, dck)) => {
                let grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
                let csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
                let def_nd = default_nodata_bits_spec(dtype, nodata);
                let lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
                let keep_sz: bool = match config.preserve_signed_zero {
                    Some(b) => b,
                    None => true,
                };
                num_subchunks >= 1
                && (num_subchunks as nat) <= (num_elems as nat)
                && num_subchunks as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, shape@.len() as int)
                && num_subchunks as nat == shape_suffix_prod(grid_seq, 0)
                && sc_bufs@.len() == num_subchunks
                && sc_seqs_g@.len() == num_subchunks
                && orig_tiles_g@.len() == num_subchunks
                && dec_tiles_g@.len() == num_subchunks
                && crate::decoder::seq_usize_prefix_sum(lens, num_subchunks as int)
                    <= (num_subchunks as nat) + data@.len()
                && (matches!(config.dither, crate::dither::DitherMode::None) ==> dck.is_none())
                && (!matches!(config.dither, crate::dither::DitherMode::None) ==> dck.is_some())
                && (match config.dither {
                    crate::dither::DitherMode::Seeded(k) | crate::dither::DitherMode::SeededWithRelative(k) => dck == Some(k),
                    _ => true,
                })
                && forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==> (
                    1 <= sc_bufs@[k]@.len() <= u32::MAX as usize
                    && sc_seqs_g@[k] == sc_bufs@[k]@
                    && dec_tiles_g@[k].len() == orig_tiles_g@[k].len()
                    && spec_decode_one_subchunk_seq(
                        sc_seqs_g@[k],
                        crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                        chosen_plan.perm_spec(),
                        chosen_plan.groups_spec(),
                        dtype,
                        nodata,
                        def_nd,
                    ) == Some(dec_tiles_g@[k])
                    && (if dtype.is_float_spec() {
                        crate::dither::tile_float_abs_dither_integrity_spec(
                            dtype, orig_tiles_g@[k], dec_tiles_g@[k], keep_sz, dck, true, k as nat,
                        )
                    } else {
                        crate::dither::tile_int_abs_dither_integrity_spec(
                            dtype, orig_tiles_g@[k], dec_tiles_g@[k], dck, true, k as nat,
                        )
                    })
                    && forall|j: int| #![trigger dec_tiles_g@[k][j]] 0 <= j < dec_tiles_g@[k].len() ==> (
                        (dec_tiles_g@[k][j] & dtype.width_mask_spec()) == dec_tiles_g@[k][j]
                        && crate::quant::hetero_abs_elem_with_policy_ok(
                            dtype,
                            nodata,
                            orig_tiles_g@[k][j],
                            dec_tiles_g@[k][j],
                            crate::dtype::le_bytes_to_u64_spec(
                                map_f64_le@,
                                Dtype::F64,
                                (crate::tile_proof::broadcast_flat_idx_spec(
                                    map_shape@,
                                    shape@,
                                    crate::tile_proof::tile_global_idx(
                                        shape@,
                                        crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, k as nat),
                                        crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                                        j as nat,
                                    ),
                                ) as int) * 8,
                            ),
                            policy,
                        )
                    )
                )
                && forall|k: int| #![trigger orig_tiles_g@[k]] 0 <= k < orig_tiles_g@.len() ==>
                    extracted_tile_ok_spec(orig_tiles_g@[k], data@, shape@, grid_seq, csc_seq, dtype, k as nat)
            }
            Err(_) => true,
        },
{
    use crate::error::LpcodecError;
    let ndim = shape.len();
    proof {
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape@, ndim as int);
        crate::tile_proof::lemma_grid_tile_count_le_shape_prod(shape@, sc_shape@, ndim as int);
    }
    let mut grid = crate::decoder::SubchunkGrid::new(shape, sc_shape)?;
    let num_subchunks = grid.total_tiles;
    proof {
        lemma_shape_prod_eq_suffix_prod(shape@);
        crate::decoder::lemma_grid_tile_count_pos_pub(shape@, sc_shape@, ndim as int);
    }
    let full_strides = crate::order::compute_strides_checked(shape).unwrap();
    let ghost grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_shape@);
    let ghost csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_shape@);
    let ghost def_nd = default_nodata_bits_spec(dtype, nodata);
    let ghost all_map_ok = forall|g: int|
        #![trigger crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * (dtype.byte_width_spec() as int))]
        0 <= g < num_elems as int ==> (
            crate::quant::raw_elem_needs_abs_tol_spec(
                dtype,
                nodata,
                crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * (dtype.byte_width_spec() as int)),
            ) ==> crate::quant::f64_bits_nonneg_finite_spec(
                crate::dtype::le_bytes_to_u64_spec(
                    map_f64_le@,
                    Dtype::F64,
                    (crate::tile_proof::broadcast_flat_idx_spec(map_shape@, shape@, g as nat) as int) * 8,
                ),
            )
        );

    let mut origin: Vec<usize> = Vec::with_capacity(ndim);
    let mut clipped: Vec<usize> = Vec::with_capacity(ndim);
    let mut oi: usize = 0;
    while oi < ndim
        invariant
            0 <= oi <= ndim,
            origin@.len() == oi,
            clipped@.len() == oi,
        decreases ndim - oi,
    {
        origin.push(0);
        clipped.push(0);
        oi += 1;
    }

    let mut sc_bufs: Vec<Vec<u8>> = Vec::with_capacity(num_subchunks);
    let ghost mut sc_seqs_acc: Seq<Seq<u8>> = Seq::empty();
    let ghost mut orig_tiles_acc: Seq<Seq<u64>> = Seq::empty();
    let ghost mut dec_tiles_acc: Seq<Seq<u64>> = Seq::empty();
    let mut cnt_all_nodata: usize = 0;
    let mut cnt_constant: usize = 0;
    let mut cnt_raw: usize = 0;
    let mut cnt_lp: usize = 0;
    let sm_mode: u8 = if !config.enable_sign_mag_float {
        0
    } else if matches!(config.order_strategy, crate::order::OrderStrategy::Exhaustive) {
        2
    } else {
        1
    };
    let keep_signed_zero: bool = match config.preserve_signed_zero {
        Some(b) => b,
        None => true,
    };
    let dither_key_opt: Option<[u32; 4]> = match config.dither {
        crate::dither::DitherMode::None => None,
        crate::dither::DitherMode::Auto | crate::dither::DitherMode::AutoWithRelative => {
            Some(crate::dither::auto_dither_key_hint(data))
        }
        crate::dither::DitherMode::Seeded(k) | crate::dither::DitherMode::SeededWithRelative(k) => {
            Some(k)
        }
    };

    let eff_threads = crate::par::effective_threads(config.num_threads, num_elems);
    if eff_threads > 1 && num_subchunks > 1 {
        let tile_coords = collect_tile_coords_verified(shape, sc_shape)?;
        let tc_ref = tile_coords.as_slice();
        let fs_ref = full_strides.as_slice();
        let par_slots = crate::par::run(
            num_subchunks,
            eff_threads,
            &|k: usize| -> (r: Result<(u64, Vec<u8>, Ghost<Seq<u64>>, Ghost<Seq<u64>>), LpcodecError>)
                requires
                    k < num_subchunks,
                ensures
                    (data@.len() < u32::MAX as nat
                        && (matches!(policy, crate::quant::InvalidMapEntryPolicy::Lossless) || all_map_ok)) ==> r.is_ok(),
                    match r {
                        Ok((_mode, sc_bytes, orig_g, dec_g)) => {
                            1 <= sc_bytes@.len() <= u32::MAX as usize
                            && orig_g@.len() == shape_suffix_prod(tc_ref@[k as int].clip_seq(ndim), 0)
                            && dec_g@.len() == orig_g@.len()
                            && sc_bytes@.len() <= 1 + orig_g@.len() * (dtype.byte_width_spec() as nat)
                            && spec_decode_one_subchunk_seq(
                                sc_bytes@,
                                tc_ref@[k as int].clip_seq(ndim),
                                chosen_plan.perm_spec(),
                                chosen_plan.groups_spec(),
                                dtype,
                                nodata,
                                def_nd,
                            ) == Some(dec_g@)
                            && extracted_tile_ok_spec(orig_g@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                            && (if dtype.is_float_spec() {
                                crate::dither::tile_float_abs_dither_integrity_spec(
                                    dtype, orig_g@, dec_g@, keep_signed_zero, dither_key_opt, true, k as nat,
                                )
                            } else {
                                crate::dither::tile_int_abs_dither_integrity_spec(
                                    dtype, orig_g@, dec_g@, dither_key_opt, true, k as nat,
                                )
                            })
                            && forall|j: int| #![trigger dec_g@[j]] 0 <= j < dec_g@.len() ==> (
                                (dec_g@[j] & dtype.width_mask_spec()) == dec_g@[j]
                                && crate::quant::hetero_abs_elem_with_policy_ok(
                                    dtype,
                                    nodata,
                                    orig_g@[j],
                                    dec_g@[j],
                                    crate::dtype::le_bytes_to_u64_spec(
                                        map_f64_le@,
                                        Dtype::F64,
                                        (crate::tile_proof::broadcast_flat_idx_spec(
                                            map_shape@,
                                            shape@,
                                            crate::tile_proof::tile_global_idx(
                                                shape@,
                                                tc_ref@[k as int].orig_seq(ndim),
                                                tc_ref@[k as int].clip_seq(ndim),
                                                j as nat,
                                            ),
                                        ) as int) * 8,
                                    ),
                                    policy,
                                )
                            )
                        }
                        Err(_) => true,
                    },
            {
                let tc = &tc_ref[k];
                let os = crate::decoder::orig_slice(tc, ndim);
                let cs = crate::decoder::clip_slice(tc, ndim);
                encode_tile_hetero_broadcast_at(
                    data, map_f64_le, map_shape, ps_slice, pstrides_slice,
                    dtype, shape, fs_ref, os, cs, num_elems, map_elems,
                    chosen_plan, nodata, keep_signed_zero,
                    dither_key_opt, k, config, sm_mode, policy, Ghost(grid_seq), Ghost(csc_seq),
                )
            },
        );
        let mut rev_slots = crate::decoder::reverse_vec(par_slots);
        let mut si: usize = 0;
        while si < num_subchunks
            invariant
                0 <= si <= num_subchunks,
                num_subchunks >= 1,
                (num_subchunks as nat) <= (num_elems as nat),
                num_subchunks as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, ndim as int),
                num_subchunks as nat == shape_suffix_prod(grid_seq, 0),
                tile_coords@.len() == num_subchunks,
                rev_slots@.len() == num_subchunks - si,
                ndim == shape@.len(),
                ndim <= 15,
                sc_shape@.len() == ndim,
                chosen_plan.wf(ndim as nat),
                nodata.wf_for_dtype_spec(dtype),
                num_elems > 0,
                num_elems <= (usize::MAX / 16),
                num_elems as nat == shape_prod_spec(shape@, ndim as int),
                num_elems as nat == shape_suffix_prod(shape@, 0),
                data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
                data@.len() <= (usize::MAX / 16) as nat,
                crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@),
                ps_slice@ == crate::tile_proof::padded_map_shape_spec(map_shape@, shape@.len()),
                ps_slice@.len() == ndim,
                pstrides_slice@.len() == ndim,
                map_elems > 0,
                map_elems <= (usize::MAX / 8),
                (map_elems as nat) == shape_suffix_prod(ps_slice@, 0),
                map_f64_le@.len() == (map_elems as nat) * 8,
                forall|d: int| 0 <= d < ps_slice@.len() ==>
                    #[trigger] pstrides_slice@[d] as nat == shape_suffix_prod(ps_slice@, d + 1),
                all_map_ok == forall|g: int|
                    #![trigger crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * (dtype.byte_width_spec() as int))]
                    0 <= g < num_elems as int ==> (
                        crate::quant::raw_elem_needs_abs_tol_spec(
                            dtype,
                            nodata,
                            crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * (dtype.byte_width_spec() as int)),
                        ) ==> crate::quant::f64_bits_nonneg_finite_spec(
                            crate::dtype::le_bytes_to_u64_spec(
                                map_f64_le@,
                                Dtype::F64,
                                (crate::tile_proof::broadcast_flat_idx_spec(map_shape@, shape@, g as nat) as int) * 8,
                            ),
                        )
                    ),
                full_strides@.len() == ndim,
                forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
                grid_seq == crate::tile_proof::grid_dims_spec(shape@, sc_shape@),
                csc_seq == crate::tile_proof::clamped_sc_spec(shape@, sc_shape@),
                def_nd == default_nodata_bits_spec(dtype, nodata),
                sc_bufs@.len() == si,
                sc_seqs_acc.len() == si,
                orig_tiles_acc.len() == si,
                dec_tiles_acc.len() == si,
                forall|k: int| #![trigger tile_coords@[k]] 0 <= k < num_subchunks ==> (
                    tile_coords@[k].orig_seq(ndim) == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, k as nat)
                    && tile_coords@[k].clip_seq(ndim) == crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat)
                    && forall|d: int| 0 <= d < ndim ==> #[trigger] tile_coords@[k].clip_seq(ndim)[d] >= 1
                        && (tile_coords@[k].orig_seq(ndim)[d] as nat) + (tile_coords@[k].clip_seq(ndim)[d] as nat) <= (shape@[d] as nat)
                ),
                forall|j: int| #![trigger rev_slots@[j]] 0 <= j < rev_slots@.len() ==> ({
                    let k: int = num_subchunks as int - 1 - j;
                    match rev_slots@[j] {
                        Some(r) => ((data@.len() < u32::MAX as nat
                            && (matches!(policy, crate::quant::InvalidMapEntryPolicy::Lossless) || all_map_ok)) ==> r.is_ok()) && match r {
                            Ok((_mode, sc_bytes, orig_g, dec_g)) => {
                                1 <= sc_bytes@.len() <= u32::MAX as usize
                                && orig_g@.len() == shape_suffix_prod(tile_coords@[k].clip_seq(ndim), 0)
                                && dec_g@.len() == orig_g@.len()
                                && sc_bytes@.len() <= 1 + orig_g@.len() * (dtype.byte_width_spec() as nat)
                                && spec_decode_one_subchunk_seq(
                                    sc_bytes@,
                                    tile_coords@[k].clip_seq(ndim),
                                    chosen_plan.perm_spec(),
                                    chosen_plan.groups_spec(),
                                    dtype,
                                    nodata,
                                    def_nd,
                                ) == Some(dec_g@)
                                && extracted_tile_ok_spec(orig_g@, data@, shape@, grid_seq, csc_seq, dtype, k as nat)
                                && (if dtype.is_float_spec() {
                                    crate::dither::tile_float_abs_dither_integrity_spec(
                                        dtype, orig_g@, dec_g@, keep_signed_zero, dither_key_opt, true, k as nat,
                                    )
                                } else {
                                    crate::dither::tile_int_abs_dither_integrity_spec(
                                        dtype, orig_g@, dec_g@, dither_key_opt, true, k as nat,
                                    )
                                })
                                && forall|jj: int| #![trigger dec_g@[jj]] 0 <= jj < dec_g@.len() ==> (
                                    (dec_g@[jj] & dtype.width_mask_spec()) == dec_g@[jj]
                                    && crate::quant::hetero_abs_elem_with_policy_ok(
                                        dtype,
                                        nodata,
                                        orig_g@[jj],
                                        dec_g@[jj],
                                        crate::dtype::le_bytes_to_u64_spec(
                                            map_f64_le@,
                                            Dtype::F64,
                                            (crate::tile_proof::broadcast_flat_idx_spec(
                                                map_shape@,
                                                shape@,
                                                crate::tile_proof::tile_global_idx(
                                                    shape@,
                                                    tile_coords@[k].orig_seq(ndim),
                                                    tile_coords@[k].clip_seq(ndim),
                                                    jj as nat,
                                                ),
                                            ) as int) * 8,
                                        ),
                                        policy,
                                    )
                                )
                            }
                            Err(_) => true,
                        },
                        None => true,
                    }
                }),
                crate::decoder::seq_usize_prefix_sum(
                    Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize),
                    sc_bufs@.len() as int,
                ) <= (si as nat)
                    + crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, si as nat)
                        * (dtype.byte_width_spec() as nat),
                forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==> (
                    1 <= sc_bufs@[k]@.len() <= u32::MAX as usize
                    && sc_seqs_acc[k] == sc_bufs@[k]@
                    && dec_tiles_acc[k].len() == orig_tiles_acc[k].len()
                    && spec_decode_one_subchunk_seq(
                        sc_seqs_acc[k],
                        crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                        chosen_plan.perm_spec(),
                        chosen_plan.groups_spec(),
                        dtype,
                        nodata,
                        def_nd,
                    ) == Some(dec_tiles_acc[k])
                    && (if dtype.is_float_spec() {
                        crate::dither::tile_float_abs_dither_integrity_spec(
                            dtype, orig_tiles_acc[k], dec_tiles_acc[k], keep_signed_zero, dither_key_opt, true, k as nat,
                        )
                    } else {
                        crate::dither::tile_int_abs_dither_integrity_spec(
                            dtype, orig_tiles_acc[k], dec_tiles_acc[k], dither_key_opt, true, k as nat,
                        )
                    })
                    && forall|j: int| #![trigger dec_tiles_acc[k][j]] 0 <= j < dec_tiles_acc[k].len() ==> (
                        (dec_tiles_acc[k][j] & dtype.width_mask_spec()) == dec_tiles_acc[k][j]
                        && crate::quant::hetero_abs_elem_with_policy_ok(
                            dtype,
                            nodata,
                            orig_tiles_acc[k][j],
                            dec_tiles_acc[k][j],
                            crate::dtype::le_bytes_to_u64_spec(
                                map_f64_le@,
                                Dtype::F64,
                                (crate::tile_proof::broadcast_flat_idx_spec(
                                    map_shape@,
                                    shape@,
                                    crate::tile_proof::tile_global_idx(
                                        shape@,
                                        crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, k as nat),
                                        crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                                        j as nat,
                                    ),
                                ) as int) * 8,
                            ),
                            policy,
                        )
                    )
                ),
                forall|k: int| #![trigger orig_tiles_acc[k]] 0 <= k < orig_tiles_acc.len() ==>
                    extracted_tile_ok_spec(orig_tiles_acc[k], data@, shape@, grid_seq, csc_seq, dtype, k as nat),
            decreases num_subchunks - si,
        {
            proof {
                assert(num_subchunks as int - 1 - (rev_slots@.len() - 1) == si as int);
            }
            let tc = &tile_coords[si];
            let os = crate::decoder::orig_slice(tc, ndim);
            let cs = crate::decoder::clip_slice(tc, ndim);
            let slot = rev_slots.pop().unwrap();
            let (mode, sc_bytes, Ghost(orig_seq), Ghost(dec_tile)) = match slot {
                Some(r) => r?,
                None => encode_tile_hetero_broadcast_at(
                    data, map_f64_le, map_shape, ps_slice, pstrides_slice,
                    dtype, shape, full_strides.as_slice(), os, cs,
                    num_elems, map_elems, chosen_plan, nodata, keep_signed_zero,
                    dither_key_opt, si, config, sm_mode, policy, Ghost(grid_seq), Ghost(csc_seq),
                )?,
            };
            let ghost sc_seq = sc_bytes@;
            let ghost pre_bufs = sc_bufs@;
            let ghost pre_lens = Seq::new(pre_bufs.len(), |i: int| pre_bufs[i]@.len() as usize);
            sc_bufs.push(sc_bytes);
            proof {
                assert(sc_bufs@ =~= pre_bufs.push(sc_bufs@[pre_bufs.len() as int]));
                let new_lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
                assert(new_lens =~= pre_lens.push(sc_seq.len() as usize));
                lemma_prefix_sum_push_local(pre_lens, sc_seq.len() as usize);
                let bw_n = dtype.byte_width_spec() as nat;
                let t_prev = crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, si as nat);
                let t_cur = shape_suffix_prod(cs@, 0);
                assert(t_cur == orig_seq.len());
                assert((t_prev + t_cur) * bw_n == t_prev * bw_n + t_cur * bw_n) by (nonlinear_arith);
                assert(crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, (si + 1) as nat)
                    == t_prev + t_cur);
                sc_seqs_acc = sc_seqs_acc.push(sc_seq);
                orig_tiles_acc = orig_tiles_acc.push(orig_seq);
                dec_tiles_acc = dec_tiles_acc.push(dec_tile);
            }
            if mode == SC_MODE_ALL_NODATA {
                cnt_all_nodata = cnt_all_nodata.saturating_add(1);
            } else if mode == SC_MODE_CONSTANT {
                cnt_constant = cnt_constant.saturating_add(1);
            } else if mode == SC_MODE_RAW {
                cnt_raw = cnt_raw.saturating_add(1);
            } else if mode == SC_MODE_LP {
                cnt_lp = cnt_lp.saturating_add(1);
            }
            si += 1;
        }
        proof {
            crate::tile_proof::lemma_tile_elems_sum_eq_total(shape@, grid_seq, csc_seq);
        }
        return Ok((
            sc_bufs,
            Ghost(sc_seqs_acc),
            Ghost(orig_tiles_acc),
            Ghost(dec_tiles_acc),
            num_subchunks,
            cnt_all_nodata,
            cnt_constant,
            cnt_raw,
            cnt_lp,
            dither_key_opt,
        ));
    }

    while grid.next_tile(&mut origin, &mut clipped)
        invariant
            grid.wf(),
            grid.full_shape@ == shape@,
            grid.grid@ == grid_seq,
            grid.sc_shape@ == csc_seq,
            grid_seq == crate::tile_proof::grid_dims_spec(shape@, sc_shape@),
            csc_seq == crate::tile_proof::clamped_sc_spec(shape@, sc_shape@),
            grid.total_tiles == num_subchunks,
            num_subchunks >= 1,
            (num_subchunks as nat) <= (num_elems as nat),
            num_subchunks as nat == crate::decoder::grid_tile_count_spec(shape@, sc_shape@, ndim as int),
            ndim == shape@.len(),
            ndim <= 15,
            sc_shape@.len() == ndim,
            chosen_plan.wf(ndim as nat),
            nodata.wf_for_dtype_spec(dtype),
            num_elems > 0,
            num_elems <= (usize::MAX / 16),
            num_elems as nat == shape_prod_spec(shape@, ndim as int),
            num_elems as nat == shape_suffix_prod(shape@, 0),
            data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
            data@.len() <= (usize::MAX / 16) as nat,
            crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@),
            ps_slice@ == crate::tile_proof::padded_map_shape_spec(map_shape@, shape@.len()),
            ps_slice@.len() == ndim,
            pstrides_slice@.len() == ndim,
            map_elems > 0,
            map_elems <= (usize::MAX / 8),
            (map_elems as nat) == shape_suffix_prod(ps_slice@, 0),
            map_f64_le@.len() == (map_elems as nat) * 8,
            forall|d: int| 0 <= d < ps_slice@.len() ==>
                #[trigger] pstrides_slice@[d] as nat == shape_suffix_prod(ps_slice@, d + 1),
            all_map_ok == forall|g: int|
                #![trigger crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * (dtype.byte_width_spec() as int))]
                0 <= g < num_elems as int ==> (
                    crate::quant::raw_elem_needs_abs_tol_spec(
                        dtype,
                        nodata,
                        crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * (dtype.byte_width_spec() as int)),
                    ) ==> crate::quant::f64_bits_nonneg_finite_spec(
                        crate::dtype::le_bytes_to_u64_spec(
                            map_f64_le@,
                            Dtype::F64,
                            (crate::tile_proof::broadcast_flat_idx_spec(map_shape@, shape@, g as nat) as int) * 8,
                        ),
                    )
                ),
            full_strides@.len() == ndim,
            forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(shape@, d + 1),
            forall|d: int| 0 <= d < ndim ==> #[trigger] shape@[d] >= 1 && shape@[d] <= u32::MAX as usize,
            forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1 && sc_shape@[d] <= u32::MAX as usize,
            origin@.len() == ndim,
            clipped@.len() == ndim,
            def_nd == default_nodata_bits_spec(dtype, nodata),
            sc_bufs@.len() == grid.emitted,
            sc_seqs_acc.len() == grid.emitted,
            orig_tiles_acc.len() == grid.emitted,
            dec_tiles_acc.len() == grid.emitted,
            crate::decoder::seq_usize_prefix_sum(
                Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize),
                sc_bufs@.len() as int,
            ) <= (grid.emitted as nat)
                + crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, grid.emitted as nat)
                    * (dtype.byte_width_spec() as nat),
            forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==> (
                1 <= sc_bufs@[k]@.len() <= u32::MAX as usize
                && sc_seqs_acc[k] == sc_bufs@[k]@
                && dec_tiles_acc[k].len() == orig_tiles_acc[k].len()
                && spec_decode_one_subchunk_seq(
                    sc_seqs_acc[k],
                    crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                    chosen_plan.perm_spec(),
                    chosen_plan.groups_spec(),
                    dtype,
                    nodata,
                    def_nd,
                ) == Some(dec_tiles_acc[k])
                && (if dtype.is_float_spec() {
                    crate::dither::tile_float_abs_dither_integrity_spec(
                        dtype, orig_tiles_acc[k], dec_tiles_acc[k], keep_signed_zero, dither_key_opt, true, k as nat,
                    )
                } else {
                    crate::dither::tile_int_abs_dither_integrity_spec(
                        dtype, orig_tiles_acc[k], dec_tiles_acc[k], dither_key_opt, true, k as nat,
                    )
                })
                && forall|j: int| #![trigger dec_tiles_acc[k][j]] 0 <= j < dec_tiles_acc[k].len() ==> (
                    (dec_tiles_acc[k][j] & dtype.width_mask_spec()) == dec_tiles_acc[k][j]
                    && crate::quant::hetero_abs_elem_with_policy_ok(
                        dtype,
                        nodata,
                        orig_tiles_acc[k][j],
                        dec_tiles_acc[k][j],
                        crate::dtype::le_bytes_to_u64_spec(
                            map_f64_le@,
                            Dtype::F64,
                            (crate::tile_proof::broadcast_flat_idx_spec(
                                map_shape@,
                                shape@,
                                crate::tile_proof::tile_global_idx(
                                    shape@,
                                    crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, k as nat),
                                    crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, k as nat),
                                    j as nat,
                                ),
                            ) as int) * 8,
                        ),
                        policy,
                    )
                )
            ),
            forall|k: int| #![trigger orig_tiles_acc[k]] 0 <= k < orig_tiles_acc.len() ==>
                extracted_tile_ok_spec(orig_tiles_acc[k], data@, shape@, grid_seq, csc_seq, dtype, k as nat),
        decreases grid.total_tiles - grid.emitted,
    {
        let tile_idx: usize = grid.emitted - 1;
        let (mode, sc_bytes, Ghost(orig_seq), Ghost(dec_tile)) = encode_tile_hetero_broadcast_at(
            data, map_f64_le, map_shape, ps_slice, pstrides_slice,
            dtype, shape, full_strides.as_slice(), origin.as_slice(), clipped.as_slice(),
            num_elems, map_elems, chosen_plan, nodata, keep_signed_zero,
            dither_key_opt, tile_idx, config, sm_mode, policy, Ghost(grid_seq), Ghost(csc_seq),
        )?;
        let ghost sc_seq = sc_bytes@;
        let ghost pre_bufs = sc_bufs@;
        let ghost pre_lens = Seq::new(pre_bufs.len(), |i: int| pre_bufs[i]@.len() as usize);
        sc_bufs.push(sc_bytes);
        proof {
            assert(sc_bufs@ =~= pre_bufs.push(sc_bufs@[pre_bufs.len() as int]));
            let new_lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
            assert(new_lens =~= pre_lens.push(sc_seq.len() as usize));
            lemma_prefix_sum_push_local(pre_lens, sc_seq.len() as usize);
            let bw_n = dtype.byte_width_spec() as nat;
            let t_prev = crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, tile_idx as nat);
            let t_cur = shape_suffix_prod(clipped@, 0);
            assert(t_cur == orig_seq.len());
            assert((t_prev + t_cur) * bw_n == t_prev * bw_n + t_cur * bw_n) by (nonlinear_arith);
            assert(crate::tile_proof::tile_elems_prefix_sum_spec(shape@, grid_seq, csc_seq, (tile_idx + 1) as nat)
                == t_prev + t_cur);
            sc_seqs_acc = sc_seqs_acc.push(sc_seq);
            orig_tiles_acc = orig_tiles_acc.push(orig_seq);
            dec_tiles_acc = dec_tiles_acc.push(dec_tile);
        }
        if mode == SC_MODE_ALL_NODATA {
            cnt_all_nodata = cnt_all_nodata.saturating_add(1);
        } else if mode == SC_MODE_CONSTANT {
            cnt_constant = cnt_constant.saturating_add(1);
        } else if mode == SC_MODE_RAW {
            cnt_raw = cnt_raw.saturating_add(1);
        } else if mode == SC_MODE_LP {
            cnt_lp = cnt_lp.saturating_add(1);
        }
    }
    proof {
        crate::tile_proof::lemma_tile_elems_sum_eq_total(shape@, grid_seq, csc_seq);
    }
    Ok((
        sc_bufs,
        Ghost(sc_seqs_acc),
        Ghost(orig_tiles_acc),
        Ghost(dec_tiles_acc),
        num_subchunks,
        cnt_all_nodata,
        cnt_constant,
        cnt_raw,
        cnt_lp,
        dither_key_opt,
    ))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(100))]
#[allow(clippy::too_many_arguments)]
proof fn lemma_assembled_hetero_broadcast_chunk_ok(
    out: Seq<u8>,
    data: Seq<u8>,
    map_f64_le: Seq<u8>,
    map_shape: Seq<usize>,
    dtype: Dtype,
    shape: Seq<usize>,
    sc_shape: Seq<usize>,
    nodata: NodataValue,
    perm: Seq<usize>,
    groups: Seq<usize>,
    sc_seqs_acc: Seq<Seq<u8>>,
    orig_tiles_acc: Seq<Seq<u64>>,
    dec_tiles_acc: Seq<Seq<u64>>,
    num_elems: usize,
    policy: crate::quant::InvalidMapEntryPolicy,
) -> (dec_bytes: Seq<u8>)
    requires
        num_elems > 0,
        num_elems as nat == shape_prod_spec(shape, shape.len() as int),
        data.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        data.len() <= isize::MAX as nat,
        sc_shape.len() == shape.len(),
        forall|d: int| 0 <= d < sc_shape.len() ==> #[trigger] sc_shape[d] >= 1,
        sc_seqs_acc.len() >= 1,
        sc_seqs_acc.len() == shape_suffix_prod(crate::tile_proof::grid_dims_spec(shape, sc_shape), 0),
        orig_tiles_acc.len() == sc_seqs_acc.len(),
        dec_tiles_acc.len() == sc_seqs_acc.len(),
        match crate::decoder::parse_chunk_header_spec(out, num_elems) {
            Some(hdr) => {
                hdr.dtype == dtype
                && hdr.shape == shape
                && hdr.sc_shape == sc_shape
                && hdr.nodata == nodata
                && hdr.perm == perm
                && hdr.groups == groups
                && hdr.num_elems == num_elems
                && hdr.sc_lens.len() == sc_seqs_acc.len()
                && (hdr.data_offset as nat)
                    + crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, hdr.sc_lens.len() as int)
                    <= out.len()
                && forall|k: int| #![trigger sc_seqs_acc[k]] #![trigger hdr.sc_lens[k]]
                    0 <= k < hdr.sc_lens.len() ==> (
                        sc_seqs_acc[k].len() == hdr.sc_lens[k]
                        && out.subrange(
                            (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int),
                            (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int) + (hdr.sc_lens[k] as int),
                        ) =~= sc_seqs_acc[k]
                    )
            }
            None => false,
        },
        ({
            let grid_seq = crate::tile_proof::grid_dims_spec(shape, sc_shape);
            let csc_seq = crate::tile_proof::clamped_sc_spec(shape, sc_shape);
            let def_nd = default_nodata_bits_spec(dtype, nodata);
            (forall|k: int| #![trigger sc_seqs_acc[k]] 0 <= k < sc_seqs_acc.len() ==> (
                dec_tiles_acc[k].len() == orig_tiles_acc[k].len()
                && spec_decode_one_subchunk_seq(
                    sc_seqs_acc[k],
                    crate::tile_proof::grid_tile_clipped_spec(shape, grid_seq, csc_seq, k as nat),
                    perm,
                    groups,
                    dtype,
                    nodata,
                    def_nd,
                ) == Some(dec_tiles_acc[k])
                && forall|j: int| #![trigger dec_tiles_acc[k][j]] 0 <= j < dec_tiles_acc[k].len() ==> (
                    (dec_tiles_acc[k][j] & dtype.width_mask_spec()) == dec_tiles_acc[k][j]
                    && crate::quant::hetero_abs_elem_with_policy_ok(
                        dtype,
                        nodata,
                        orig_tiles_acc[k][j],
                        dec_tiles_acc[k][j],
                        crate::dtype::le_bytes_to_u64_spec(
                            map_f64_le,
                            Dtype::F64,
                            (crate::tile_proof::broadcast_flat_idx_spec(
                                map_shape,
                                shape,
                                crate::tile_proof::tile_global_idx(
                                    shape,
                                    crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, k as nat),
                                    crate::tile_proof::grid_tile_clipped_spec(shape, grid_seq, csc_seq, k as nat),
                                    j as nat,
                                ),
                            ) as int) * 8,
                        ),
                        policy,
                    )
                )
            ))
            && (forall|k: int| #![trigger orig_tiles_acc[k]] 0 <= k < orig_tiles_acc.len() ==>
                extracted_tile_ok_spec(orig_tiles_acc[k], data, shape, grid_seq, csc_seq, dtype, k as nat))
        }),
    ensures
        dec_bytes.len() == data.len(),
        crate::decoder::spec_decode_array(out, num_elems) == Some((dtype, shape, dec_bytes)),
        forall|max_elems: usize|
            #![trigger crate::decoder::spec_decode_array(out, max_elems)]
            max_elems >= num_elems ==>
                crate::decoder::spec_decode_array(out, max_elems) == Some((dtype, shape, dec_bytes)),
        forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * (dtype.byte_width_spec() as int))]
            0 <= i < num_elems as int ==> crate::quant::hetero_abs_elem_with_policy_ok(
                dtype,
                nodata,
                crate::dtype::le_bytes_to_u64_spec(data, dtype, i * (dtype.byte_width_spec() as int)),
                crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * (dtype.byte_width_spec() as int)),
                crate::dtype::le_bytes_to_u64_spec(
                    map_f64_le,
                    Dtype::F64,
                    (crate::tile_proof::broadcast_flat_idx_spec(map_shape, shape, i as nat) as int) * 8,
                ),
                policy,
            ),
{
    crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape, shape.len() as int);
    lemma_shape_prod_eq_suffix_prod(shape);
    let dec_bytes = lemma_assembled_bounded_chunk_decodes(
        out, data, dtype, shape, sc_shape, nodata,
        perm, groups, sc_seqs_acc, orig_tiles_acc, dec_tiles_acc, num_elems,
    );
    assert(crate::decoder::spec_decode_array(out, num_elems) == Some((dtype, shape, dec_bytes)));
    let bwi = dtype.byte_width_spec() as int;
    let grid_seq = crate::tile_proof::grid_dims_spec(shape, sc_shape);
    let csc_seq = crate::tile_proof::clamped_sc_spec(shape, sc_shape);
    assert forall|d: int| #![trigger shape[d]] 0 <= d < shape.len() implies (
        shape[d] >= 1
        && 1 <= csc_seq[d] <= shape[d]
        && grid_seq[d] >= 1
        && grid_seq[d] as nat == ((shape[d] - 1) as nat) / (csc_seq[d] as nat) + 1
        && ((grid_seq[d] - 1) as nat) * (csc_seq[d] as nat) < (shape[d] as nat)
    ) by {
        assert(shape[d] >= 1 && sc_shape[d] >= 1);
        let s = csc_seq[d];
        let f = shape[d];
        let g = grid_seq[d];
        assert(((f - 1) / (s as int)) * (s as int) <= f - 1) by (nonlinear_arith)
            requires f >= 1, s >= 1;
        assert((g - 1) * s < f);
    };
    assert forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi)]
        0 <= i < num_elems as int
    implies crate::quant::hetero_abs_elem_with_policy_ok(
        dtype,
        nodata,
        crate::dtype::le_bytes_to_u64_spec(data, dtype, i * bwi),
        crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi),
        crate::dtype::le_bytes_to_u64_spec(
            map_f64_le,
            Dtype::F64,
            (crate::tile_proof::broadcast_flat_idx_spec(map_shape, shape, i as nat) as int) * 8,
        ),
        policy,
    ) by {
        let _ = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi);
        crate::tile_proof::lemma_elem_in_tile_iff_id_eq(shape, grid_seq, csc_seq, i as nat, 0nat);
        let tid_nat = crate::tile_proof::elem_tile_id_spec(shape, grid_seq, csc_seq, i as nat);
        let tid = tid_nat as int;
        let _ = sc_seqs_acc[tid];
        let _ = dec_tiles_acc[tid];
        crate::tile_proof::lemma_elem_in_tile_iff_id_eq(shape, grid_seq, csc_seq, i as nat, tid_nat);
        let orig = crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tid_nat);
        let clip = crate::tile_proof::grid_tile_clipped_spec(shape, grid_seq, csc_seq, tid_nat);
        assert forall|d: int| #![trigger clip[d]] 0 <= d < shape.len() implies (
            clip[d] >= 1 && (orig[d] as nat) + (clip[d] as nat) <= (shape[d] as nat)
        ) by {
            crate::order::lemma_suffix_prod_pos(grid_seq, d + 1);
            let tc_d = crate::order::coord_at(tid_nat, grid_seq, d);
            let s = csc_seq[d] as nat;
            assert(tc_d * s <= ((grid_seq[d] - 1) as nat) * s) by (nonlinear_arith)
                requires tc_d <= (grid_seq[d] - 1) as nat, s >= 1;
        };
        crate::tile_proof::lemma_tile_local_global_bijection(shape, orig, clip, i as nat);
        let loc = crate::tile_proof::tile_local_idx_spec(shape, orig, clip, i as nat) as int;
        let _ = dec_tiles_acc[tid][loc];
    };
    dec_bytes
}

/// Verified zero-expansion broadcast heteroscedastic `Tolerance::Absolute` encoder.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(140))]
pub(crate) fn encode_array_hetero_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &crate::nd::EncodeConfig,
    map_f64_le: &[u8],
    map_shape: &[usize],
    policy: crate::quant::InvalidMapEntryPolicy,
) -> (res: Result<(Vec<u8>, crate::nd::EncodeStats), crate::error::LpcodecError>)
    ensures
        crate::nd::valid_heteroscedastic_encode_input(
            data@, dtype, shape@, *config, map_f64_le@, map_shape@,
        ) ==> res.is_ok(),
        (matches!(policy, crate::quant::InvalidMapEntryPolicy::Lossless)
            && crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config)
            && crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@)
            && shape_prod_spec(map_shape@, map_shape@.len() as int) <= (usize::MAX / 8) as nat
            && map_f64_le@.len() == shape_prod_spec(map_shape@, map_shape@.len() as int) * 8) ==> res.is_ok(),
        !crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@) ==> res.is_err(),
        match res {
            Ok((encoded, stats)) => {
                let num_elems_nat = shape_prod_spec(shape@, shape@.len() as int);
                let map_elems_nat = shape_prod_spec(map_shape@, map_shape@.len() as int);
                crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@)
                && num_elems_nat <= usize::MAX as nat
                && map_elems_nat <= (usize::MAX / 8) as nat
                && map_f64_le@.len() == map_elems_nat * 8
                && ({
                    let num_elems = num_elems_nat as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    crate::decoder::spec_decode_array(encoded@, max_elems)
                                        == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> crate::quant::hetero_abs_elem_with_policy_ok(
                                    dtype,
                                    nd,
                                    crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                                    crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw),
                                    crate::dtype::le_bytes_to_u64_spec(
                                        map_f64_le@,
                                        Dtype::F64,
                                        (crate::tile_proof::broadcast_flat_idx_spec(map_shape@, shape@, i as nat) as int) * 8,
                                    ),
                                    policy,
                                ))
                            && crate::dither::chunk_abs_dither_integrity_spec(
                                data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                config.dither, config.preserve_signed_zero, stats.dither_chunk_key,
                            )
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    let ndim = shape.len();
    let num_elems = validate_encode_shape_and_len(data, dtype, shape, config)?;
    proof {
        let bw_n = dtype.byte_width_spec() as nat;
        assert(num_elems as nat <= data@.len()) by (nonlinear_arith)
            requires data@.len() == (num_elems as nat) * bw_n, bw_n >= 1;
        assert(num_elems <= (usize::MAX / 16));
        if crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config)
            && crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@)
        {
            let ps = crate::tile_proof::padded_map_shape_spec(map_shape@, shape@.len());
            let pad: int = (shape@.len() as int) - (map_shape@.len() as int);
            assert forall|k: int| 0 <= k < map_shape@.len() implies #[trigger] map_shape@[k] <= u32::MAX as usize by {
                let d = k + pad;
                assert(ps[d] == map_shape@[k]);
                assert(ps[d] == shape@[d] || ps[d] == 1usize);
            };
        }
    }
    let (ps_vec, pstrides_vec, map_elems) =
        crate::tile_proof::validate_broadcast_map_shape_verified(map_shape, shape, map_f64_le)?;
    let nodata = config.nodata.normalize_for_dtype(dtype);
    let sc_shape = choose_sc_shape_verified(data, dtype, shape, nodata, num_elems, config)?;
    let chosen_plan: DimPlan = match &config.order_strategy {
        crate::order::OrderStrategy::Fixed(p) => {
            p.validate(ndim)?;
            p.clone_verified()
        }
        _ => {
            if num_elems == 0 {
                DimPlan::identity_verified(ndim)
            } else {
                choose_single_order_plan_verified(
                    data, dtype, shape, sc_shape.as_slice(), nodata, config,
                )
            }
        }
    };
    if num_elems == 0 {
        let empty_bufs: Vec<Vec<u8>> = Vec::new();
        proof { assert(empty_bufs@.len() == 0); }
        let sc_stats = clone_usize_slice_exec(sc_shape.as_slice());
        let plan_stats = chosen_plan.clone_verified();
        let out = crate::framing_proof::assemble_chunk_frame(
            dtype, shape, sc_shape.as_slice(), nodata, &chosen_plan, empty_bufs.as_slice(),
        )?;
        proof {
            lemma_empty_chunk_decodes(out@, data@, dtype, shape@);
        }
        return Ok((
            out,
            crate::nd::EncodeStats {
                chosen_plan: plan_stats,
                subchunk_shape: sc_stats,
                num_subchunks: 0,
                mode_all_nodata: 0,
                mode_constant: 0,
                mode_raw: 0,
                mode_lp: 0,
                mode_dithered: 0,
                dither_chunk_key: None,
            },
        ));
    }
    proof {
        crate::tile_proof::lemma_broadcast_flat_idx_lt_prod(map_shape@, shape@, 0nat);
        assert(map_elems > 0);
    }
    let (
        sc_bufs,
        Ghost(sc_seqs_acc),
        Ghost(orig_tiles_acc),
        Ghost(dec_tiles_acc),
        num_subchunks,
        cnt_all_nodata,
        cnt_constant,
        cnt_raw,
        cnt_lp,
        dither_chunk_key,
    ) = encode_nonempty_subchunks_hetero_broadcast(
        data, map_f64_le, map_shape, ps_vec.as_slice(), pstrides_vec.as_slice(),
        dtype, shape, sc_shape.as_slice(), nodata, &chosen_plan, config, num_elems, map_elems, policy,
    )?;
    let sc_stats = clone_usize_slice_exec(sc_shape.as_slice());
    let plan_stats = chosen_plan.clone_verified();
    let out = crate::framing_proof::assemble_chunk_frame(
        dtype, shape, sc_shape.as_slice(), nodata, &chosen_plan, sc_bufs.as_slice(),
    )?;
    proof {
        let hdr = crate::decoder::parse_chunk_header_spec(out@, num_elems).unwrap();
        assert forall|k: int| #![trigger sc_seqs_acc[k]] #![trigger hdr.sc_lens[k]]
            0 <= k < hdr.sc_lens.len() implies (
                sc_seqs_acc[k].len() == hdr.sc_lens[k]
                && out@.subrange(
                    (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int),
                    (hdr.data_offset as int) + (crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, k) as int) + (hdr.sc_lens[k] as int),
                ) =~= sc_seqs_acc[k]
            )
        by {
            let b_k = sc_bufs@[k];
            assert(sc_seqs_acc[k] == b_k@);
        };
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape@, ndim as int);
        lemma_shape_prod_eq_suffix_prod(shape@);
        let _ = lemma_assembled_hetero_broadcast_chunk_ok(
            out@, data@, map_f64_le@, map_shape@, dtype, shape@, sc_shape@, nodata,
            chosen_plan.perm_spec(), chosen_plan.groups_spec(),
            sc_seqs_acc, orig_tiles_acc, dec_tiles_acc, num_elems, policy,
        );
        let dec_bytes = lemma_assembled_bounded_chunk_decodes(
            out@, data@, dtype, shape@, sc_shape@, nodata,
            chosen_plan.perm_spec(), chosen_plan.groups_spec(),
            sc_seqs_acc, orig_tiles_acc, dec_tiles_acc, num_elems,
        );
        if dither_chunk_key.is_some() {
            let ck = dither_chunk_key.unwrap();
            let bwi = dtype.byte_width_spec() as int;
            let keep_sz: bool = match config.preserve_signed_zero {
                Some(b) => b,
                None => true,
            };
            assert(sc_stats@ == sc_shape@);
            let grid_seq = crate::tile_proof::grid_dims_spec(shape@, sc_stats@);
            let csc_seq = crate::tile_proof::clamped_sc_spec(shape@, sc_stats@);
            assert forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi)]
                0 <= i < num_elems as int
            implies ({
                let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bwi);
                let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bwi);
                let tid = crate::tile_proof::elem_tile_id_spec(shape@, grid_seq, csc_seq, i as nat);
                let orig = crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tid);
                let clip = crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, tid);
                let loc = crate::tile_proof::tile_local_idx_spec(shape@, orig, clip, i as nat);
                let sc_key = crate::dither::derive_subchunk_key_spec(ck, tid as u64);
                if dtype.is_float_spec() {
                    crate::dither::float_abs_elem_dither_or_exact_spec(dtype, r0, r1, keep_sz, sc_key, loc)
                } else {
                    crate::dither::int_elem_dither_or_exact_spec(dtype, r0, r1, sc_key, loc)
                }
            }) by {
                let tid = crate::tile_proof::elem_tile_id_spec(shape@, grid_seq, csc_seq, i as nat) as int;
                let orig = crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tid as nat);
                let clip = crate::tile_proof::grid_tile_clipped_spec(shape@, grid_seq, csc_seq, tid as nat);
                let loc = crate::tile_proof::tile_local_idx_spec(shape@, orig, clip, i as nat) as int;
                let _ = sc_bufs@[tid];
                let _ = dec_tiles_acc[tid][loc];
            };
        }
    }
    let cnt_dithered = count_dithered_subchunks_exec(sc_bufs.as_slice());
    Ok((
        out,
        crate::nd::EncodeStats {
            chosen_plan: plan_stats,
            subchunk_shape: sc_stats,
            num_subchunks,
            mode_all_nodata: cnt_all_nodata,
            mode_constant: cnt_constant,
            mode_raw: cnt_raw,
            mode_lp: cnt_lp,
            mode_dithered: cnt_dithered,
            dither_chunk_key,
        },
    ))
}

} // verus!

/// Thin trial-encoding wrapper for `nd.rs` axis-order search (`GreedyForward` / `Exhaustive`),
/// delegating directly to the verified sub-chunk encoders (eliminating the duplicate unverified encoder in `nd.rs`).
pub(crate) fn encode_one_subchunk_for_order_trial(
    raw_orig: &[u64],
    sc_shape: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    config: &crate::nd::EncodeConfig,
) -> usize {
    let nodata = config.nodata.normalize_for_dtype(dtype);
    let sm_mode: u8 = if !config.enable_sign_mag_float {
        0
    } else if matches!(config.order_strategy, crate::order::OrderStrategy::Exhaustive) {
        2
    } else {
        1
    };
    match config.tolerance {
        crate::quant::Tolerance::Lossless => encode_one_subchunk_lossless(
            raw_orig,
            sc_shape,
            plan,
            dtype,
            nodata,
            config.enable_decimal_float,
            sm_mode,
            config.enable_rice,
            config.enable_slice_k,
            config.enable_sparse_bg,
        )
        .1
        .len(),
        crate::quant::Tolerance::Relative { keepbits } if dtype.is_float() => {
            let rounded: Vec<u64> = raw_orig
                .iter()
                .map(|&r| {
                    if nodata.is_nodata_raw(dtype, r) {
                        r
                    } else {
                        crate::quant::bitround_raw(dtype, r, keepbits)
                    }
                })
                .collect();
            encode_one_subchunk_lossless(
                &rounded,
                sc_shape,
                plan,
                dtype,
                nodata,
                config.enable_decimal_float,
                sm_mode,
                config.enable_rice,
                config.enable_slice_k,
                config.enable_sparse_bg,
            )
            .1
            .len()
        }
        crate::quant::Tolerance::Absolute { max_error } if !dtype.is_float() => {
            let step = crate::quant::Tolerance::int_step_for_max_error(max_error, dtype);
            encode_one_subchunk_int_step_verified(
                raw_orig,
                sc_shape,
                plan,
                dtype,
                nodata,
                step,
                config.enable_rice,
                config.enable_slice_k,
                config.enable_sparse_bg,
            )
            .1
            .len()
        }
        crate::quant::Tolerance::Absolute { max_error } if dtype.is_float() && max_error.is_finite() && max_error >= 0.0 => {
            encode_one_subchunk_float_abs_verified(
                raw_orig,
                sc_shape,
                plan,
                dtype,
                nodata,
                max_err_f64_bits_safe(max_error),
                config.preserve_signed_zero.unwrap_or(true),
                config.exact_special_bits,
                config.enable_decimal_float,
                sm_mode,
                config.enable_rice,
                config.enable_slice_k,
                config.enable_sparse_bg,
            )
            .1
            .len()
        }
        _ => encode_one_subchunk_lossless(
            raw_orig,
            sc_shape,
            plan,
            dtype,
            nodata,
            config.enable_decimal_float,
            sm_mode,
            config.enable_rice,
            config.enable_slice_k,
            config.enable_sparse_bg,
        )
        .1
        .len(),
    }
}

#[inline]
fn max_err_f64_bits_safe(max_error: f64) -> u64 {
    max_error.abs().to_bits()
}
