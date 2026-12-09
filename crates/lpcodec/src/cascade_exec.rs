//! Formally verified `exec` implementations of all 6 ND cascade pass functions + validity-mask
//! peeling (`derive_peel_masks`), wired 1-to-1 to the pure specifications and round-trip theorems
//! in `cascade_proofs.rs`.

#[cfg(verus_only)]
use crate::cascade_proofs::{
    ar2_exec_active_spec, ar2_fiber_decode_spec, ar2_fiber_encode_spec, ar2_layer_exec_forward_spec,
    ar2_layer_exec_inverse_spec, ar2_layer_forward_spec, ar2_layer_inverse_spec,
    ar2_state_step_decode, ar2_state_step_encode, ar2_tail_inner_spec, channel_fiber_forward_spec,
    channel_fiber_inverse_spec, channel_forward_elem, channel_inverse_elem,
    channel_layer_forward_spec, channel_layer_inverse_spec, delta_ar2_fiber_decode_spec,
    delta_ar2_fiber_encode_spec, delta_ar2_step_decode, delta_ar2_step_encode, extract_fiber_bool,
    extract_fiber_i64, first_valid_from, lemma_ar2_exec_roundtrip, lemma_ar2_fiber_decode_len,
    lemma_ar2_fiber_encode_len, lemma_channel_layer_roundtrip, lemma_delta_ar2_decode_len,
    lemma_delta_ar2_encode_len, lemma_first_valid_bounds, lemma_peel_layer_roundtrip,
    peel_layer_forward_spec, peel_layer_inverse_spec, peel_validity_masks_spec,
};
use crate::decoder::{Layer, make_bool_vec, make_i64_zeros, shape_product_checked};
use crate::predictor::{
    Ar2Coefs, Ar2State, DeltaAr2State, ar2_fwd_4_i32, ar2_fwd_4_i64, ar2_fwd_lane_i32,
    ar2_fwd_lane_i64, ar2_inv_4_i32, ar2_inv_4_i64, ar2_inv_lane_i32, ar2_inv_lane_i64,
    delta_ar2_fwd_4_i32, delta_ar2_fwd_4_i64, delta_ar2_inv_4_i32, delta_ar2_inv_4_i64,
    predict_ar2, predict_gain,
};
#[cfg(verus_only)]
use crate::predictor::{
    lemma_ar2_i32_step_equiv, lemma_ar2_i64_step_equiv, lemma_delta_ar2_d1_eq_wrap_sub,
    lemma_delta_ar2_i32_step_equiv, lemma_delta_ar2_i64_step_equiv, predict_ar2_spec,
};
#[cfg(verus_only)]
use crate::subexp::{
    in_signed_width, lemma_wrap_add_sub_inverse, sign_extend_spec, wrap_add_spec, wrap_sub_spec,
};
use crate::subexp::{sign_extend, wrap_add, wrap_sub};
use vstd::prelude::*;

verus! {

#[verifier::opaque]
pub open spec fn idx_div(a: int, b: int) -> int {
    a / b
}

#[verifier::opaque]
pub open spec fn idx_mod(a: int, b: int) -> int {
    a % b
}

proof fn lemma_idx_div_mod_props(a: int, outer: int, b: int)
    requires
        b >= 1,
        outer >= 0,
        0 <= a < outer * b,
    ensures
        0 <= idx_div(a, b) < outer,
        0 <= idx_mod(a, b) < b,
        a == idx_div(a, b) * b + idx_mod(a, b),
{
    reveal(idx_div);
    reveal(idx_mod);
    let q = a / b;
    let r = a % b;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(a, b);
    assert(0 <= q < outer && 0 <= r < b && a == q * b + r) by (nonlinear_arith)
        requires b >= 1, outer >= 0, 0 <= a < outer * b, q == a / b, r == a % b, a == b * q + r;
}

proof fn lemma_idx_div_mod_nonneg(a: int, b: int)
    requires
        b >= 1,
        a >= 0,
    ensures
        0 <= idx_div(a, b),
        0 <= idx_mod(a, b) < b,
        a == idx_div(a, b) * b + idx_mod(a, b),
{
    reveal(idx_div);
    reveal(idx_mod);
    let q = a / b;
    let r = a % b;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(a, b);
    assert(0 <= q && 0 <= r < b && a == q * b + r) by (nonlinear_arith)
        requires b >= 1, a >= 0, q == a / b, r == a % b, a == b * q + r;
}

proof fn lemma_idx_div_mod_converse(q: int, r: int, b: int)
    requires
        b >= 1,
        q >= 0,
        0 <= r < b,
    ensures
        idx_div(q * b + r, b) == q,
        idx_mod(q * b + r, b) == r,
{
    reveal(idx_div);
    reveal(idx_mod);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(q * b + r, b, q, r);
}

proof fn lemma_seq_cons_tail_subrange<T>(head: T, tail: Seq<T>, full: Seq<T>, a: int, b: int)
    requires
        0 <= a < b <= full.len(),
        (seq![head] + tail) =~= full.subrange(a, b),
    ensures
        head == full[a],
        tail =~= full.subrange(a + 1, b),
{
    assert(head == (seq![head] + tail)[0]);
    assert(full.subrange(a, b)[0] == full[a]);
    assert(tail =~= (seq![head] + tail).subrange(1, b - a));
    assert(full.subrange(a, b).subrange(1, b - a) =~= full.subrange(a + 1, b));
}

fn check_all_valid_range(valid: &[bool], start: usize, len: usize) -> (b: bool)
    requires
        start + len <= valid@.len(),
    ensures
        b <==> forall|k: int| start <= k < start + len ==> #[trigger] valid@[k],
{
    let vlen = valid.len();
    let s = vstd::slice::slice_subrange(valid, start, start + len);
    let mut i: usize = 0;
    while len - i >= 16
        invariant
            0 <= i <= len,
            vlen == valid@.len(),
            start + len <= vlen,
            len == s@.len(),
            s@ =~= valid@.subrange(start as int, (start + len) as int),
            forall|k: int| 0 <= k < i ==> #[trigger] s@[k],
        decreases len - i,
    {
        let c = vstd::slice::slice_subrange(s, i, i + 16);
        let ok = c[0] & c[1] & c[2] & c[3] & c[4] & c[5] & c[6] & c[7]
            & c[8] & c[9] & c[10] & c[11] & c[12] & c[13] & c[14] & c[15];
        if !ok {
            proof {
                if !c@[0] { assert(!valid@[start + i]); }
                else if !c@[1] { assert(!valid@[start + i + 1]); }
                else if !c@[2] { assert(!valid@[start + i + 2]); }
                else if !c@[3] { assert(!valid@[start + i + 3]); }
                else if !c@[4] { assert(!valid@[start + i + 4]); }
                else if !c@[5] { assert(!valid@[start + i + 5]); }
                else if !c@[6] { assert(!valid@[start + i + 6]); }
                else if !c@[7] { assert(!valid@[start + i + 7]); }
                else if !c@[8] { assert(!valid@[start + i + 8]); }
                else if !c@[9] { assert(!valid@[start + i + 9]); }
                else if !c@[10] { assert(!valid@[start + i + 10]); }
                else if !c@[11] { assert(!valid@[start + i + 11]); }
                else if !c@[12] { assert(!valid@[start + i + 12]); }
                else if !c@[13] { assert(!valid@[start + i + 13]); }
                else if !c@[14] { assert(!valid@[start + i + 14]); }
                else { assert(!valid@[start + i + 15]); }
            }
            return false;
        }
        i += 16;
    }
    while i < len
        invariant
            0 <= i <= len,
            vlen == valid@.len(),
            start + len <= vlen,
            len == s@.len(),
            s@ =~= valid@.subrange(start as int, (start + len) as int),
            forall|k: int| 0 <= k < i ==> #[trigger] s@[k],
        decreases len - i,
    {
        if !s[i] {
            proof {
                assert(!valid@[start + i]);
            }
            return false;
        }
        i += 1;
    }
    proof {
        assert forall|k: int| start <= k < start + len implies #[trigger] valid@[k] by {
            assert(s@[k - (start as int)] == valid@[k]);
        };
    }
    true
}

/// Find the smallest `k0 <= valid.len()` such that `valid[k0..]` is all `true`.
/// Covers both all-valid layers (`k0 == 0`) and anchor-peeled `diff_layers` (`k0 == tail_len`)
/// in a single backwards 16-byte chunked scan with zero per-byte bounds checks.
fn find_all_true_from(valid: &[bool]) -> (k0: usize)
    ensures
        k0 <= valid@.len(),
        forall|j: int| k0 <= j < valid@.len() ==> #[trigger] valid@[j],
{
    let mut k = valid.len();
    while k >= 16
        invariant
            k <= valid@.len(),
            forall|j: int| k <= j < valid@.len() ==> #[trigger] valid@[j],
        decreases k,
    {
        let p = k - 16;
        let c = vstd::slice::slice_subrange(valid, p, k);
        let ok = c[0] & c[1] & c[2] & c[3] & c[4] & c[5] & c[6] & c[7]
            & c[8] & c[9] & c[10] & c[11] & c[12] & c[13] & c[14] & c[15];
        if !ok {
            break;
        }
        proof {
            assert forall|j: int| p <= j < k implies #[trigger] valid@[j] by {
                assert(c@[j - (p as int)] == valid@[j]);
            };
        }
        k = p;
    }
    while k > 0 && valid[k - 1]
        invariant
            k <= valid@.len(),
            forall|j: int| k <= j < valid@.len() ==> #[trigger] valid@[j],
        decreases k,
    {
        k -= 1;
    }
    k
}

proof fn lemma_wrap_add_spec_in_signed_width(a: i64, b: i64, width: u32)
    requires
        1 <= width <= 64,
    ensures
        in_signed_width(wrap_add_spec(a, b, width), width),
{
    if width == 64 {
        let r = wrap_add_spec(a, b, width);
        assert(((r as u64) as i64) == r) by (bit_vector);
    } else {
        let sh: u32 = (64 - width) as u32;
        let sum: u64 = add(a as u64, b as u64);
        let r: i64 = ((sum << sh) as i64) >> sh;
        assert(((((r as u64) << sh) as i64) >> sh) == r) by (bit_vector)
            requires 1 <= sh <= 63, r == (((sum << sh) as i64) >> sh);
    }
}

proof fn lemma_ar2_decode_all_valid_ind(
    f_orig: Seq<i64>,
    f_val: Seq<bool>,
    coefs: Ar2Coefs,
    eff_width: u32,
    t: int,
) -> (st_t: Ar2State)
    requires
        f_orig.len() == f_val.len(),
        0 <= t <= f_orig.len(),
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
        forall|k: int| 0 <= k < f_val.len() ==> f_val[k],
    ensures
        ({
            let st0 = Ar2State { x1: 0, x2: 0, coefs, width: eff_width };
            let f_dec = ar2_fiber_decode_spec(f_orig, f_val, st0, 0);
            st_t == (Ar2State {
                x1: if t == 0 { 0i64 } else { f_dec[t - 1] },
                x2: if t <= 1 { 0i64 } else { f_dec[t - 2] },
                coefs,
                width: eff_width,
            })
            && ar2_fiber_decode_spec(f_orig, f_val, st_t, t) =~= f_dec.subrange(t, f_orig.len() as int)
            && (t < f_orig.len() ==> (
                f_dec[t] == wrap_add_spec(
                    predict_ar2_spec(
                        if t == 0 { 0i64 } else { f_dec[t - 1] },
                        if t <= 1 { 0i64 } else { f_dec[t - 2] },
                        coefs,
                        eff_width,
                    ),
                    f_orig[t],
                    eff_width,
                )
                && in_signed_width(f_dec[t], eff_width)
            ))
        }),
    decreases t,
{
    let st0 = Ar2State { x1: 0, x2: 0, coefs, width: eff_width };
    let f_dec = ar2_fiber_decode_spec(f_orig, f_val, st0, 0);
    lemma_ar2_fiber_decode_len(f_orig, f_val, st0, 0);
    let st_t = if t == 0 {
        assert(f_dec.subrange(0, f_orig.len() as int) =~= f_dec);
        st0
    } else {
        let st_prev = lemma_ar2_decode_all_valid_ind(f_orig, f_val, coefs, eff_width, t - 1);
        assert(f_val[t - 1]);
        let (st_next, s) = ar2_state_step_decode(st_prev, f_orig[t - 1], true);
        lemma_ar2_fiber_decode_len(f_orig, f_val, st_next, t);
        assert(ar2_fiber_decode_spec(f_orig, f_val, st_prev, t - 1)
            =~= seq![s] + ar2_fiber_decode_spec(f_orig, f_val, st_next, t));
        lemma_seq_cons_tail_subrange(
            s,
            ar2_fiber_decode_spec(f_orig, f_val, st_next, t),
            f_dec,
            t - 1,
            f_orig.len() as int,
        );
        st_next
    };
    if t < f_orig.len() {
        assert(f_val[t]);
        let (st_n, s_t) = ar2_state_step_decode(st_t, f_orig[t], true);
        lemma_ar2_fiber_decode_len(f_orig, f_val, st_n, t + 1);
        assert(ar2_fiber_decode_spec(f_orig, f_val, st_t, t)
            =~= seq![s_t] + ar2_fiber_decode_spec(f_orig, f_val, st_n, t + 1));
        lemma_seq_cons_tail_subrange(
            s_t,
            ar2_fiber_decode_spec(f_orig, f_val, st_n, t + 1),
            f_dec,
            t,
            f_orig.len() as int,
        );
        lemma_wrap_add_spec_in_signed_width(
            predict_ar2_spec(
                if t == 0 { 0i64 } else { f_dec[t - 1] },
                if t <= 1 { 0i64 } else { f_dec[t - 2] },
                coefs,
                eff_width,
            ),
            f_orig[t],
            eff_width,
        );
    }
    st_t
}

proof fn lemma_ar2_encode_all_valid_ind(
    f_orig: Seq<i64>,
    f_val: Seq<bool>,
    coefs: Ar2Coefs,
    eff_width: u32,
    t: int,
) -> (st_t: Ar2State)
    requires
        f_orig.len() == f_val.len(),
        0 <= t <= f_orig.len(),
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
        forall|k: int| 0 <= k < f_val.len() ==> f_val[k],
    ensures
        ({
            let st0 = Ar2State { x1: 0, x2: 0, coefs, width: eff_width };
            let f_enc = ar2_fiber_encode_spec(f_orig, f_val, st0, 0);
            st_t == (Ar2State {
                x1: if t == 0 { 0i64 } else { f_orig[t - 1] },
                x2: if t <= 1 { 0i64 } else { f_orig[t - 2] },
                coefs,
                width: eff_width,
            })
            && ar2_fiber_encode_spec(f_orig, f_val, st_t, t) =~= f_enc.subrange(t, f_orig.len() as int)
            && (t < f_orig.len() ==> f_enc[t] == wrap_sub_spec(
                f_orig[t],
                predict_ar2_spec(
                    if t == 0 { 0i64 } else { f_orig[t - 1] },
                    if t <= 1 { 0i64 } else { f_orig[t - 2] },
                    coefs,
                    eff_width,
                ),
                eff_width,
            ))
        }),
    decreases t,
{
    let st0 = Ar2State { x1: 0, x2: 0, coefs, width: eff_width };
    let f_enc = ar2_fiber_encode_spec(f_orig, f_val, st0, 0);
    lemma_ar2_fiber_encode_len(f_orig, f_val, st0, 0);
    let st_t = if t == 0 {
        assert(f_enc.subrange(0, f_orig.len() as int) =~= f_enc);
        st0
    } else {
        let st_prev = lemma_ar2_encode_all_valid_ind(f_orig, f_val, coefs, eff_width, t - 1);
        assert(f_val[t - 1]);
        let (st_next, r) = ar2_state_step_encode(st_prev, f_orig[t - 1], true);
        lemma_ar2_fiber_encode_len(f_orig, f_val, st_next, t);
        assert(ar2_fiber_encode_spec(f_orig, f_val, st_prev, t - 1)
            =~= seq![r] + ar2_fiber_encode_spec(f_orig, f_val, st_next, t));
        lemma_seq_cons_tail_subrange(
            r,
            ar2_fiber_encode_spec(f_orig, f_val, st_next, t),
            f_enc,
            t - 1,
            f_orig.len() as int,
        );
        st_next
    };
    if t < f_orig.len() {
        assert(f_val[t]);
        let (st_n, r_t) = ar2_state_step_encode(st_t, f_orig[t], true);
        lemma_ar2_fiber_encode_len(f_orig, f_val, st_n, t + 1);
        assert(ar2_fiber_encode_spec(f_orig, f_val, st_t, t)
            =~= seq![r_t] + ar2_fiber_encode_spec(f_orig, f_val, st_n, t + 1));
        lemma_seq_cons_tail_subrange(
            r_t,
            ar2_fiber_encode_spec(f_orig, f_val, st_n, t + 1),
            f_enc,
            t,
            f_orig.len() as int,
        );
    }
    st_t
}

proof fn lemma_delta_ar2_decode_all_valid_ind(
    fr: Seq<i64>,
    fv: Seq<bool>,
    anchor: i64,
    coefs: Ar2Coefs,
    eff_width: u32,
    t: int,
) -> (st_t: DeltaAr2State)
    requires
        fr.len() == fv.len(),
        fr.len() >= 1,
        1 <= t <= fr.len(),
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
        forall|k: int| 0 <= k < fv.len() ==> fv[k],
    ensures
        ({
            let st0 = DeltaAr2State { level: anchor, d1: 0, d2: 0, gap: false, coefs, width: eff_width };
            let dec = delta_ar2_fiber_decode_spec(fr, fv, st0, 1);
            let y_m1 = if t == 1 { anchor } else { dec[t - 2] };
            let y_m2 = if t <= 2 { anchor } else { dec[t - 3] };
            let y_m3 = if t <= 3 { anchor } else { dec[t - 4] };
            let d1 = if t == 1 { 0i64 } else { wrap_sub_spec(y_m1, y_m2, eff_width) };
            let d2 = if t <= 2 { 0i64 } else { wrap_sub_spec(y_m2, y_m3, eff_width) };
            st_t == (DeltaAr2State { level: y_m1, d1, d2, gap: false, coefs, width: eff_width })
            && delta_ar2_fiber_decode_spec(fr, fv, st_t, t) =~= dec.subrange(t - 1, (fr.len() - 1) as int)
            && (t < fr.len() ==> dec[t - 1] == wrap_add_spec(
                wrap_add_spec(y_m1, predict_ar2_spec(d1, d2, coefs, eff_width), eff_width),
                fr[t],
                eff_width,
            ))
        }),
    decreases t,
{
    let st0 = DeltaAr2State { level: anchor, d1: 0, d2: 0, gap: false, coefs, width: eff_width };
    let dec = delta_ar2_fiber_decode_spec(fr, fv, st0, 1);
    lemma_delta_ar2_decode_len(fr, fv, st0, 1);
    let st_t = if t == 1 {
        assert(dec.subrange(0, (fr.len() - 1) as int) =~= dec);
        st0
    } else {
        let st_prev = lemma_delta_ar2_decode_all_valid_ind(fr, fv, anchor, coefs, eff_width, t - 1);
        assert(fv[t - 1]);
        let (st_next, s) = delta_ar2_step_decode(st_prev, fr[t - 1], true);
        lemma_delta_ar2_decode_len(fr, fv, st_next, t);
        assert(delta_ar2_fiber_decode_spec(fr, fv, st_prev, t - 1)
            =~= seq![s] + delta_ar2_fiber_decode_spec(fr, fv, st_next, t));
        lemma_seq_cons_tail_subrange(
            s,
            delta_ar2_fiber_decode_spec(fr, fv, st_next, t),
            dec,
            t - 2,
            (fr.len() - 1) as int,
        );
        let pd = predict_ar2_spec(st_prev.d1, st_prev.d2, coefs, eff_width);
        lemma_delta_ar2_d1_eq_wrap_sub(st_prev.level, pd, fr[t - 1], eff_width);
        st_next
    };
    if t < fr.len() {
        assert(fv[t]);
        let (st_n, s_t) = delta_ar2_step_decode(st_t, fr[t], true);
        lemma_delta_ar2_decode_len(fr, fv, st_n, t + 1);
        assert(delta_ar2_fiber_decode_spec(fr, fv, st_t, t)
            =~= seq![s_t] + delta_ar2_fiber_decode_spec(fr, fv, st_n, t + 1));
        lemma_seq_cons_tail_subrange(
            s_t,
            delta_ar2_fiber_decode_spec(fr, fv, st_n, t + 1),
            dec,
            t - 1,
            (fr.len() - 1) as int,
        );
    }
    st_t
}

proof fn lemma_delta_ar2_encode_all_valid_ind(
    fx: Seq<i64>,
    fv: Seq<bool>,
    coefs: Ar2Coefs,
    eff_width: u32,
    t: int,
) -> (st_t: DeltaAr2State)
    requires
        fx.len() == fv.len(),
        fx.len() >= 1,
        1 <= t <= fx.len(),
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
        forall|k: int| 0 <= k < fv.len() ==> fv[k] && in_signed_width(fx[k], eff_width),
    ensures
        ({
            let st0 = DeltaAr2State { level: fx[0], d1: 0, d2: 0, gap: false, coefs, width: eff_width };
            let enc = delta_ar2_fiber_encode_spec(fx, fv, st0, 1);
            let d1 = if t == 1 { 0i64 } else { wrap_sub_spec(fx[t - 1], fx[t - 2], eff_width) };
            let d2 = if t <= 2 { 0i64 } else { wrap_sub_spec(fx[t - 2], fx[t - 3], eff_width) };
            st_t == (DeltaAr2State { level: fx[t - 1], d1, d2, gap: false, coefs, width: eff_width })
            && delta_ar2_fiber_encode_spec(fx, fv, st_t, t) =~= enc.subrange(t - 1, (fx.len() - 1) as int)
            && (t < fx.len() ==> enc[t - 1] == wrap_sub_spec(
                fx[t],
                wrap_add_spec(fx[t - 1], predict_ar2_spec(d1, d2, coefs, eff_width), eff_width),
                eff_width,
            ))
        }),
    decreases t,
{
    let st0 = DeltaAr2State { level: fx[0], d1: 0, d2: 0, gap: false, coefs, width: eff_width };
    let enc = delta_ar2_fiber_encode_spec(fx, fv, st0, 1);
    lemma_delta_ar2_encode_len(fx, fv, st0, 1);
    let st_t = if t == 1 {
        assert(enc.subrange(0, (fx.len() - 1) as int) =~= enc);
        st0
    } else {
        let st_prev = lemma_delta_ar2_encode_all_valid_ind(fx, fv, coefs, eff_width, t - 1);
        assert(fv[t - 1]);
        let (st_next, r) = delta_ar2_step_encode(st_prev, fx[t - 1], true);
        lemma_delta_ar2_encode_len(fx, fv, st_next, t);
        assert(delta_ar2_fiber_encode_spec(fx, fv, st_prev, t - 1)
            =~= seq![r] + delta_ar2_fiber_encode_spec(fx, fv, st_next, t));
        lemma_seq_cons_tail_subrange(
            r,
            delta_ar2_fiber_encode_spec(fx, fv, st_next, t),
            enc,
            t - 2,
            (fx.len() - 1) as int,
        );
        let pd = predict_ar2_spec(st_prev.d1, st_prev.d2, coefs, eff_width);
        let pl = wrap_add_spec(st_prev.level, pd, eff_width);
        lemma_wrap_add_sub_inverse(fx[t - 1], pl, eff_width);
        lemma_delta_ar2_d1_eq_wrap_sub(st_prev.level, pd, r, eff_width);
        st_next
    };
    if t < fx.len() {
        assert(fv[t]);
        let (st_n, r_t) = delta_ar2_step_encode(st_t, fx[t], true);
        lemma_delta_ar2_encode_len(fx, fv, st_n, t + 1);
        assert(delta_ar2_fiber_encode_spec(fx, fv, st_t, t)
            =~= seq![r_t] + delta_ar2_fiber_encode_spec(fx, fv, st_n, t + 1));
        lemma_seq_cons_tail_subrange(
            r_t,
            delta_ar2_fiber_encode_spec(fx, fv, st_n, t + 1),
            enc,
            t - 1,
            (fx.len() - 1) as int,
        );
    }
    st_t
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(verus_only, verifier::rlimit(25))]
#[inline(always)]
fn ar2_inv_row_fast(
    vals: &mut Vec<i64>,
    row_m2: usize,
    row_m1: usize,
    row_t: usize,
    inner: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
)
    requires
        row_m2 + inner <= row_m1,
        row_m1 + inner <= row_t,
        row_t + inner <= old(vals)@.len(),
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
        forall|c: int| 0 <= c < inner ==>
            in_signed_width(#[trigger] old(vals)@[row_m1 + c], eff_width)
            && in_signed_width(old(vals)@[row_m2 + c], eff_width),
    ensures
        final(vals)@.len() == old(vals)@.len(),
        forall|idx: int| #![trigger final(vals)@[idx]]
            0 <= idx < old(vals)@.len() && (idx < row_t || idx >= row_t + inner) ==>
                final(vals)@[idx] == old(vals)@[idx],
        forall|c: int| #![trigger final(vals)@[row_t + c]]
            0 <= c < inner ==>
                final(vals)@[row_t + c] == wrap_add_spec(
                    predict_ar2_spec(old(vals)@[row_m1 + c], old(vals)@[row_m2 + c], coefs, eff_width),
                    old(vals)@[row_t + c],
                    eff_width,
                ),
{
    let total = vals.len();
    if row_t > total || inner > total - row_t || row_m1 > row_t || inner > row_t - row_m1 || row_m2 > row_m1 || inner > row_m1 - row_m2 {
        return;
    }
    let ghost orig = old(vals)@;
    let mut i: usize = 0;
    if eff_width <= 25 {
        let sh32: u32 = 32 - eff_width;
        let half32: i32 = 1i32 << (eff_width - 1);
        proof {
            assert(1i32 <= (1i32 << ((eff_width - 1) as u32))
                && (1i32 << ((eff_width - 1) as u32)) <= 16_777_216i32) by (bit_vector)
                requires 1 <= eff_width <= 25;
        }
        let lo32: i32 = 0i32 - half32;
        let hi32: i32 = half32 - 1i32;
        while inner - i >= 4
            invariant
                0 <= i <= inner,
                row_m2 + inner <= row_m1,
                row_m1 + inner <= row_t,
                row_t + inner <= total,
                total == orig.len(),
                vals@.len() == total,
                1 <= eff_width <= 25,
                sh32 == 32 - eff_width,
                half32 == 1i32 << ((eff_width - 1) as u32),
                lo32 == (0i32 - half32) as i32,
                hi32 == (half32 - 1i32) as i32,
                coefs.is_valid_q4(),
                forall|c: int| 0 <= c < inner ==>
                    in_signed_width(#[trigger] orig[row_m1 + c], eff_width)
                    && in_signed_width(orig[row_m2 + c], eff_width),
                forall|idx: int| #![trigger vals@[idx]]
                    0 <= idx < total && (idx < row_t || idx >= row_t + (i as int)) ==> vals@[idx] == orig[idx],
                forall|c: int| #![trigger vals@[row_t + c]]
                    0 <= c < i ==> vals@[row_t + c] == wrap_add_spec(
                        predict_ar2_spec(orig[row_m1 + c], orig[row_m2 + c], coefs, eff_width),
                        orig[row_t + c],
                        eff_width,
                    ),
            decreases inner - i,
        {
            let x2_0 = vals[row_m2 + i];
            let x2_1 = vals[row_m2 + i + 1];
            let x2_2 = vals[row_m2 + i + 2];
            let x2_3 = vals[row_m2 + i + 3];
            let x1_0 = vals[row_m1 + i];
            let x1_1 = vals[row_m1 + i + 1];
            let x1_2 = vals[row_m1 + i + 2];
            let x1_3 = vals[row_m1 + i + 3];
            let r_0 = vals[row_t + i];
            let r_1 = vals[row_t + i + 1];
            let r_2 = vals[row_t + i + 2];
            let r_3 = vals[row_t + i + 3];
            #[cfg_attr(verus_only, verifier::truncate)]
            let m2 = [x2_0 as i32, x2_1 as i32, x2_2 as i32, x2_3 as i32];
            #[cfg_attr(verus_only, verifier::truncate)]
            let m1 = [x1_0 as i32, x1_1 as i32, x1_2 as i32, x1_3 as i32];
            #[cfg_attr(verus_only, verifier::truncate)]
            let rt = [r_0 as i32, r_1 as i32, r_2 as i32, r_3 as i32];
            let out = ar2_inv_4_i32(m2, m1, rt, coefs.c1, coefs.c2, lo32, hi32, sh32);
            vals.set(row_t + i, out[0]);
            vals.set(row_t + i + 1, out[1]);
            vals.set(row_t + i + 2, out[2]);
            vals.set(row_t + i + 3, out[3]);
            proof {
                assert(x1_0 == orig[(row_m1 as int) + (i as int)] && x2_0 == orig[(row_m2 as int) + (i as int)]);
                assert(x1_1 == orig[(row_m1 as int) + ((i + 1) as int)] && x2_1 == orig[(row_m2 as int) + ((i + 1) as int)]);
                assert(x1_2 == orig[(row_m1 as int) + ((i + 2) as int)] && x2_2 == orig[(row_m2 as int) + ((i + 2) as int)]);
                assert(x1_3 == orig[(row_m1 as int) + ((i + 3) as int)] && x2_3 == orig[(row_m2 as int) + ((i + 3) as int)]);
                lemma_ar2_i32_step_equiv(x1_0, x2_0, r_0, coefs, eff_width);
                lemma_ar2_i32_step_equiv(x1_1, x2_1, r_1, coefs, eff_width);
                lemma_ar2_i32_step_equiv(x1_2, x2_2, r_2, coefs, eff_width);
                lemma_ar2_i32_step_equiv(x1_3, x2_3, r_3, coefs, eff_width);
                assert(out[0] == vals@[(row_t as int) + (i as int)]);
                assert(out[1] == vals@[(row_t as int) + (i as int) + 1]);
                assert(out[2] == vals@[(row_t as int) + (i as int) + 2]);
                assert(out[3] == vals@[(row_t as int) + (i as int) + 3]);
            }
            i += 4;
        }
    } else if eff_width <= 57 {
        let sh64: u32 = 64 - eff_width;
        let half64: i64 = 1i64 << (eff_width - 1);
        proof {
            assert(1i64 <= (1i64 << ((eff_width - 1) as u32))
                && (1i64 << ((eff_width - 1) as u32)) <= 0x0100_0000_0000_0000i64) by (bit_vector)
                requires 1 <= eff_width <= 57;
        }
        let lo64: i64 = 0i64 - half64;
        let hi64: i64 = half64 - 1i64;
        let c1_64: i64 = coefs.c1 as i64;
        let c2_64: i64 = coefs.c2 as i64;
        while inner - i >= 4
            invariant
                0 <= i <= inner,
                row_m2 + inner <= row_m1,
                row_m1 + inner <= row_t,
                row_t + inner <= total,
                total == orig.len(),
                vals@.len() == total,
                1 <= eff_width <= 57,
                sh64 == 64 - eff_width,
                half64 == 1i64 << ((eff_width - 1) as u32),
                lo64 == (0i64 - half64) as i64,
                hi64 == (half64 - 1i64) as i64,
                c1_64 == coefs.c1 as i64,
                c2_64 == coefs.c2 as i64,
                coefs.is_valid_q4(),
                forall|c: int| 0 <= c < inner ==>
                    in_signed_width(#[trigger] orig[row_m1 + c], eff_width)
                    && in_signed_width(orig[row_m2 + c], eff_width),
                forall|idx: int| #![trigger vals@[idx]]
                    0 <= idx < total && (idx < row_t || idx >= row_t + (i as int)) ==> vals@[idx] == orig[idx],
                forall|c: int| #![trigger vals@[row_t + c]]
                    0 <= c < i ==> vals@[row_t + c] == wrap_add_spec(
                        predict_ar2_spec(orig[row_m1 + c], orig[row_m2 + c], coefs, eff_width),
                        orig[row_t + c],
                        eff_width,
                    ),
            decreases inner - i,
        {
            let m2 = [vals[row_m2 + i], vals[row_m2 + i + 1], vals[row_m2 + i + 2], vals[row_m2 + i + 3]];
            let m1 = [vals[row_m1 + i], vals[row_m1 + i + 1], vals[row_m1 + i + 2], vals[row_m1 + i + 3]];
            let rt = [vals[row_t + i], vals[row_t + i + 1], vals[row_t + i + 2], vals[row_t + i + 3]];
            let out = ar2_inv_4_i64(m2, m1, rt, c1_64, c2_64, lo64, hi64, sh64);
            vals.set(row_t + i, out[0]);
            vals.set(row_t + i + 1, out[1]);
            vals.set(row_t + i + 2, out[2]);
            vals.set(row_t + i + 3, out[3]);
            proof {
                assert(m1[0] == orig[(row_m1 as int) + (i as int)] && m2[0] == orig[(row_m2 as int) + (i as int)]);
                assert(m1[1] == orig[(row_m1 as int) + ((i + 1) as int)] && m2[1] == orig[(row_m2 as int) + ((i + 1) as int)]);
                assert(m1[2] == orig[(row_m1 as int) + ((i + 2) as int)] && m2[2] == orig[(row_m2 as int) + ((i + 2) as int)]);
                assert(m1[3] == orig[(row_m1 as int) + ((i + 3) as int)] && m2[3] == orig[(row_m2 as int) + ((i + 3) as int)]);
                lemma_ar2_i64_step_equiv(m1[0], m2[0], rt[0], coefs, eff_width);
                lemma_ar2_i64_step_equiv(m1[1], m2[1], rt[1], coefs, eff_width);
                lemma_ar2_i64_step_equiv(m1[2], m2[2], rt[2], coefs, eff_width);
                lemma_ar2_i64_step_equiv(m1[3], m2[3], rt[3], coefs, eff_width);
                assert(out[0] == vals@[(row_t as int) + (i as int)]);
                assert(out[1] == vals@[(row_t as int) + (i as int) + 1]);
                assert(out[2] == vals@[(row_t as int) + (i as int) + 2]);
                assert(out[3] == vals@[(row_t as int) + (i as int) + 3]);
            }
            i += 4;
        }
    }
    while i < inner
        invariant
            0 <= i <= inner,
            row_m2 + inner <= row_m1,
            row_m1 + inner <= row_t,
            row_t + inner <= total,
            total == orig.len(),
            vals@.len() == total,
            1 <= eff_width <= 64,
            coefs.is_valid_q4(),
            forall|idx: int| #![trigger vals@[idx]]
                0 <= idx < total && (idx < row_t || idx >= row_t + (i as int)) ==> vals@[idx] == orig[idx],
            forall|c: int| #![trigger vals@[row_t + c]]
                0 <= c < i ==> vals@[row_t + c] == wrap_add_spec(
                    predict_ar2_spec(orig[row_m1 + c], orig[row_m2 + c], coefs, eff_width),
                    orig[row_t + c],
                    eff_width,
                ),
        decreases inner - i,
    {
        let idx = row_t + i;
        let p = predict_ar2(vals[row_m1 + i], vals[row_m2 + i], coefs, eff_width);
        let v = wrap_add(p, vals[idx], eff_width);
        vals.set(idx, v);
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(verus_only, verifier::rlimit(25))]
#[inline(always)]
fn ar2_fwd_row_fast(
    vals: &mut Vec<i64>,
    row_m2: usize,
    row_m1: usize,
    row_t: usize,
    inner: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
    all_in_w: Ghost<bool>,
)
    requires
        row_m2 + inner <= row_m1,
        row_m1 + inner <= row_t,
        row_t + inner <= old(vals)@.len(),
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
        all_in_w@ ==> forall|c: int| 0 <= c < inner ==>
            in_signed_width(#[trigger] old(vals)@[row_m1 + c], eff_width)
            && in_signed_width(old(vals)@[row_m2 + c], eff_width)
            && in_signed_width(old(vals)@[row_t + c], eff_width),
    ensures
        final(vals)@.len() == old(vals)@.len(),
        forall|idx: int| #![trigger final(vals)@[idx]]
            0 <= idx < old(vals)@.len() && (idx < row_t || idx >= row_t + inner) ==>
                final(vals)@[idx] == old(vals)@[idx],
        all_in_w@ ==> forall|c: int| #![trigger final(vals)@[row_t + c]]
            0 <= c < inner ==>
                final(vals)@[row_t + c] == wrap_sub_spec(
                    old(vals)@[row_t + c],
                    predict_ar2_spec(old(vals)@[row_m1 + c], old(vals)@[row_m2 + c], coefs, eff_width),
                    eff_width,
                ),
{
    let total = vals.len();
    if row_t > total || inner > total - row_t || row_m1 > row_t || inner > row_t - row_m1 || row_m2 > row_m1 || inner > row_m1 - row_m2 {
        return;
    }
    let ghost orig = old(vals)@;
    proof {
        if all_in_w@ {
            assert forall|c: int| 0 <= c < inner implies
                in_signed_width(#[trigger] orig[row_m1 + c], eff_width)
                && in_signed_width(orig[row_m2 + c], eff_width)
                && in_signed_width(orig[row_t + c], eff_width)
            by {
                assert(orig[row_m1 + c] == old(vals)@[row_m1 + c]);
            };
        }
    }
    let mut i: usize = 0;
    if eff_width <= 25 {
        let sh32: u32 = 32 - eff_width;
        let half32: i32 = 1i32 << (eff_width - 1);
        proof {
            assert(1i32 <= (1i32 << ((eff_width - 1) as u32))
                && (1i32 << ((eff_width - 1) as u32)) <= 16_777_216i32) by (bit_vector)
                requires 1 <= eff_width <= 25;
        }
        let lo32: i32 = 0i32 - half32;
        let hi32: i32 = half32 - 1i32;
        while inner - i >= 4
            invariant
                0 <= i <= inner,
                row_m2 + inner <= row_m1,
                row_m1 + inner <= row_t,
                row_t + inner <= total,
                total == orig.len(),
                vals@.len() == total,
                1 <= eff_width <= 25,
                sh32 == 32 - eff_width,
                half32 == 1i32 << ((eff_width - 1) as u32),
                lo32 == (0i32 - half32) as i32,
                hi32 == (half32 - 1i32) as i32,
                coefs.is_valid_q4(),
                all_in_w@ ==> forall|c: int| 0 <= c < inner ==>
                    in_signed_width(#[trigger] orig[row_m1 + c], eff_width)
                    && in_signed_width(orig[row_m2 + c], eff_width)
                    && in_signed_width(orig[row_t + c], eff_width),
                forall|idx: int| #![trigger vals@[idx]]
                    0 <= idx < total && (idx < row_t || idx >= row_t + (i as int)) ==> vals@[idx] == orig[idx],
                all_in_w@ ==> forall|c: int| #![trigger vals@[row_t + c]]
                    0 <= c < i ==> vals@[row_t + c] == wrap_sub_spec(
                        orig[row_t + c],
                        predict_ar2_spec(orig[row_m1 + c], orig[row_m2 + c], coefs, eff_width),
                        eff_width,
                    ),
            decreases inner - i,
        {
            let x2_0 = vals[row_m2 + i];
            let x2_1 = vals[row_m2 + i + 1];
            let x2_2 = vals[row_m2 + i + 2];
            let x2_3 = vals[row_m2 + i + 3];
            let x1_0 = vals[row_m1 + i];
            let x1_1 = vals[row_m1 + i + 1];
            let x1_2 = vals[row_m1 + i + 2];
            let x1_3 = vals[row_m1 + i + 3];
            let r_0 = vals[row_t + i];
            let r_1 = vals[row_t + i + 1];
            let r_2 = vals[row_t + i + 2];
            let r_3 = vals[row_t + i + 3];
            #[cfg_attr(verus_only, verifier::truncate)]
            let m2 = [x2_0 as i32, x2_1 as i32, x2_2 as i32, x2_3 as i32];
            #[cfg_attr(verus_only, verifier::truncate)]
            let m1 = [x1_0 as i32, x1_1 as i32, x1_2 as i32, x1_3 as i32];
            #[cfg_attr(verus_only, verifier::truncate)]
            let rt = [r_0 as i32, r_1 as i32, r_2 as i32, r_3 as i32];
            let out = ar2_fwd_4_i32(m2, m1, rt, coefs.c1, coefs.c2, lo32, hi32, sh32);
            vals.set(row_t + i, out[0]);
            vals.set(row_t + i + 1, out[1]);
            vals.set(row_t + i + 2, out[2]);
            vals.set(row_t + i + 3, out[3]);
            proof {
                if all_in_w@ {
                    assert(x1_0 == orig[(row_m1 as int) + (i as int)] && x2_0 == orig[(row_m2 as int) + (i as int)] && r_0 == orig[(row_t as int) + (i as int)]);
                    assert(x1_1 == orig[(row_m1 as int) + ((i + 1) as int)] && x2_1 == orig[(row_m2 as int) + ((i + 1) as int)] && r_1 == orig[(row_t as int) + ((i + 1) as int)]);
                    assert(x1_2 == orig[(row_m1 as int) + ((i + 2) as int)] && x2_2 == orig[(row_m2 as int) + ((i + 2) as int)] && r_2 == orig[(row_t as int) + ((i + 2) as int)]);
                    assert(x1_3 == orig[(row_m1 as int) + ((i + 3) as int)] && x2_3 == orig[(row_m2 as int) + ((i + 3) as int)] && r_3 == orig[(row_t as int) + ((i + 3) as int)]);
                    lemma_ar2_i32_step_equiv(x1_0, x2_0, r_0, coefs, eff_width);
                    lemma_ar2_i32_step_equiv(x1_1, x2_1, r_1, coefs, eff_width);
                    lemma_ar2_i32_step_equiv(x1_2, x2_2, r_2, coefs, eff_width);
                    lemma_ar2_i32_step_equiv(x1_3, x2_3, r_3, coefs, eff_width);
                    assert(out[0] == vals@[(row_t as int) + (i as int)]);
                    assert(out[1] == vals@[(row_t as int) + (i as int) + 1]);
                    assert(out[2] == vals@[(row_t as int) + (i as int) + 2]);
                    assert(out[3] == vals@[(row_t as int) + (i as int) + 3]);
                }
            }
            i += 4;
        }
    } else if eff_width <= 57 {
        let sh64: u32 = 64 - eff_width;
        let half64: i64 = 1i64 << (eff_width - 1);
        proof {
            assert(1i64 <= (1i64 << ((eff_width - 1) as u32))
                && (1i64 << ((eff_width - 1) as u32)) <= 0x0100_0000_0000_0000i64) by (bit_vector)
                requires 1 <= eff_width <= 57;
        }
        let lo64: i64 = 0i64 - half64;
        let hi64: i64 = half64 - 1i64;
        let c1_64: i64 = coefs.c1 as i64;
        let c2_64: i64 = coefs.c2 as i64;
        while inner - i >= 4
            invariant
                0 <= i <= inner,
                row_m2 + inner <= row_m1,
                row_m1 + inner <= row_t,
                row_t + inner <= total,
                total == orig.len(),
                vals@.len() == total,
                1 <= eff_width <= 57,
                sh64 == 64 - eff_width,
                half64 == 1i64 << ((eff_width - 1) as u32),
                lo64 == (0i64 - half64) as i64,
                hi64 == (half64 - 1i64) as i64,
                c1_64 == coefs.c1 as i64,
                c2_64 == coefs.c2 as i64,
                coefs.is_valid_q4(),
                all_in_w@ ==> forall|c: int| 0 <= c < inner ==>
                    in_signed_width(#[trigger] orig[row_m1 + c], eff_width)
                    && in_signed_width(orig[row_m2 + c], eff_width)
                    && in_signed_width(orig[row_t + c], eff_width),
                forall|idx: int| #![trigger vals@[idx]]
                    0 <= idx < total && (idx < row_t || idx >= row_t + (i as int)) ==> vals@[idx] == orig[idx],
                all_in_w@ ==> forall|c: int| #![trigger vals@[row_t + c]]
                    0 <= c < i ==> vals@[row_t + c] == wrap_sub_spec(
                        orig[row_t + c],
                        predict_ar2_spec(orig[row_m1 + c], orig[row_m2 + c], coefs, eff_width),
                        eff_width,
                    ),
            decreases inner - i,
        {
            let m2 = [vals[row_m2 + i], vals[row_m2 + i + 1], vals[row_m2 + i + 2], vals[row_m2 + i + 3]];
            let m1 = [vals[row_m1 + i], vals[row_m1 + i + 1], vals[row_m1 + i + 2], vals[row_m1 + i + 3]];
            let rt = [vals[row_t + i], vals[row_t + i + 1], vals[row_t + i + 2], vals[row_t + i + 3]];
            let out = ar2_fwd_4_i64(m2, m1, rt, c1_64, c2_64, lo64, hi64, sh64);
            vals.set(row_t + i, out[0]);
            vals.set(row_t + i + 1, out[1]);
            vals.set(row_t + i + 2, out[2]);
            vals.set(row_t + i + 3, out[3]);
            proof {
                if all_in_w@ {
                    assert(m1[0] == orig[(row_m1 as int) + (i as int)] && m2[0] == orig[(row_m2 as int) + (i as int)] && rt[0] == orig[(row_t as int) + (i as int)]);
                    assert(m1[1] == orig[(row_m1 as int) + ((i + 1) as int)] && m2[1] == orig[(row_m2 as int) + ((i + 1) as int)] && rt[1] == orig[(row_t as int) + ((i + 1) as int)]);
                    assert(m1[2] == orig[(row_m1 as int) + ((i + 2) as int)] && m2[2] == orig[(row_m2 as int) + ((i + 2) as int)] && rt[2] == orig[(row_t as int) + ((i + 2) as int)]);
                    assert(m1[3] == orig[(row_m1 as int) + ((i + 3) as int)] && m2[3] == orig[(row_m2 as int) + ((i + 3) as int)] && rt[3] == orig[(row_t as int) + ((i + 3) as int)]);
                    lemma_ar2_i64_step_equiv(m1[0], m2[0], rt[0], coefs, eff_width);
                    lemma_ar2_i64_step_equiv(m1[1], m2[1], rt[1], coefs, eff_width);
                    lemma_ar2_i64_step_equiv(m1[2], m2[2], rt[2], coefs, eff_width);
                    lemma_ar2_i64_step_equiv(m1[3], m2[3], rt[3], coefs, eff_width);
                    assert(out[0] == vals@[(row_t as int) + (i as int)]);
                    assert(out[1] == vals@[(row_t as int) + (i as int) + 1]);
                    assert(out[2] == vals@[(row_t as int) + (i as int) + 2]);
                    assert(out[3] == vals@[(row_t as int) + (i as int) + 3]);
                }
            }
            i += 4;
        }
    }
    while i < inner
        invariant
            0 <= i <= inner,
            row_m2 + inner <= row_m1,
            row_m1 + inner <= row_t,
            row_t + inner <= total,
            total == orig.len(),
            vals@.len() == total,
            1 <= eff_width <= 64,
            coefs.is_valid_q4(),
            all_in_w@ ==> forall|c: int| 0 <= c < inner ==>
                in_signed_width(#[trigger] orig[row_m1 + c], eff_width)
                && in_signed_width(orig[row_m2 + c], eff_width)
                && in_signed_width(orig[row_t + c], eff_width),
            forall|idx: int| #![trigger vals@[idx]]
                0 <= idx < total && (idx < row_t || idx >= row_t + (i as int)) ==> vals@[idx] == orig[idx],
            all_in_w@ ==> forall|c: int| #![trigger vals@[row_t + c]]
                0 <= c < i ==> vals@[row_t + c] == wrap_sub_spec(
                    orig[row_t + c],
                    predict_ar2_spec(orig[row_m1 + c], orig[row_m2 + c], coefs, eff_width),
                    eff_width,
                ),
        decreases inner - i,
    {
        let idx = row_t + i;
        let x1 = vals[row_m1 + i];
        let x2 = vals[row_m2 + i];
        #[cfg_attr(verus_only, verifier::truncate)]
        let sv = sign_extend(vals[idx] as u64, eff_width);
        let p = predict_ar2(x1, x2, coefs, eff_width);
        let v = wrap_sub(sv, p, eff_width);
        vals.set(idx, v);
        i += 1;
    }
}

spec fn delta_ar2_fwd_elem_spec(
    lv3: i64,
    lv2: i64,
    lv1: i64,
    rt: i64,
    coefs: Ar2Coefs,
    eff_width: u32,
) -> i64 {
    let d1 = wrap_sub_spec(lv1, lv2, eff_width);
    let d2 = wrap_sub_spec(lv2, lv3, eff_width);
    let pd = predict_ar2_spec(d1, d2, coefs, eff_width);
    let pl = wrap_add_spec(lv1, pd, eff_width);
    wrap_sub_spec(sign_extend_spec(rt as u64, eff_width), pl, eff_width)
}

spec fn delta_ar2_inv_elem_spec(
    lv3: i64,
    lv2: i64,
    lv1: i64,
    rt: i64,
    coefs: Ar2Coefs,
    eff_width: u32,
) -> i64 {
    let d1 = wrap_sub_spec(lv1, lv2, eff_width);
    let d2 = wrap_sub_spec(lv2, lv3, eff_width);
    let pd = predict_ar2_spec(d1, d2, coefs, eff_width);
    let pl = wrap_add_spec(lv1, pd, eff_width);
    wrap_add_spec(pl, rt, eff_width)
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(verus_only, verifier::rlimit(25))]
#[inline(always)]
fn delta_ar2_fwd_row_fast(
    undiff_vals: &[i64],
    body_vals: &mut Vec<i64>,
    row_m3: usize,
    row_m2: usize,
    row_m1: usize,
    row_t: usize,
    tail_len: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
)
    requires
        row_m3 + tail_len <= undiff_vals@.len(),
        row_m2 + tail_len <= undiff_vals@.len(),
        row_m1 + tail_len <= undiff_vals@.len(),
        row_t + tail_len <= undiff_vals@.len(),
        row_t + tail_len <= old(body_vals)@.len(),
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
    ensures
        final(body_vals)@.len() == old(body_vals)@.len(),
        forall|idx: int| #![trigger final(body_vals)@[idx]]
            0 <= idx < old(body_vals)@.len() && (idx < row_t || idx >= row_t + tail_len) ==>
                final(body_vals)@[idx] == old(body_vals)@[idx],
        forall|c: int| #![trigger final(body_vals)@[row_t + c]]
            0 <= c < tail_len ==>
                final(body_vals)@[row_t + c] == delta_ar2_fwd_elem_spec(
                    undiff_vals@[row_m3 + c],
                    undiff_vals@[row_m2 + c],
                    undiff_vals@[row_m1 + c],
                    undiff_vals@[row_t + c],
                    coefs,
                    eff_width,
                ),
{
    let total = body_vals.len();
    let ulen = undiff_vals.len();
    if row_t > total || tail_len > total - row_t
        || row_t > ulen || tail_len > ulen - row_t
        || row_m1 > ulen || tail_len > ulen - row_m1
        || row_m2 > ulen || tail_len > ulen - row_m2
        || row_m3 > ulen || tail_len > ulen - row_m3
    {
        return;
    }
    let ghost orig = old(body_vals)@;
    let mut i: usize = 0;
    if eff_width <= 25 {
        let sh32: u32 = 32 - eff_width;
        let half32: i32 = 1i32 << (eff_width - 1);
        proof {
            assert(1i32 <= (1i32 << ((eff_width - 1) as u32))
                && (1i32 << ((eff_width - 1) as u32)) <= 16_777_216i32) by (bit_vector)
                requires 1 <= eff_width <= 25;
        }
        let lo32: i32 = 0i32 - half32;
        let hi32: i32 = half32 - 1i32;
        while tail_len - i >= 4
            invariant
                0 <= i <= tail_len,
                ulen == undiff_vals@.len(),
                row_m3 + tail_len <= ulen,
                row_m2 + tail_len <= ulen,
                row_m1 + tail_len <= ulen,
                row_t + tail_len <= ulen,
                row_t + tail_len <= total,
                total == orig.len(),
                body_vals@.len() == total,
                1 <= eff_width <= 25,
                sh32 == 32 - eff_width,
                half32 == 1i32 << ((eff_width - 1) as u32),
                lo32 == (0i32 - half32) as i32,
                hi32 == (half32 - 1i32) as i32,
                coefs.is_valid_q4(),
                forall|idx: int| #![trigger body_vals@[idx]]
                    0 <= idx < total && (idx < row_t || idx >= row_t + (i as int)) ==> body_vals@[idx] == orig[idx],
                forall|c: int| #![trigger body_vals@[row_t + c]]
                    0 <= c < i ==> body_vals@[row_t + c] == delta_ar2_fwd_elem_spec(
                        undiff_vals@[row_m3 + c],
                        undiff_vals@[row_m2 + c],
                        undiff_vals@[row_m1 + c],
                        undiff_vals@[row_t + c],
                        coefs,
                        eff_width,
                    ),
            decreases tail_len - i,
        {
            let v3_0 = undiff_vals[row_m3 + i];
            let v3_1 = undiff_vals[row_m3 + i + 1];
            let v3_2 = undiff_vals[row_m3 + i + 2];
            let v3_3 = undiff_vals[row_m3 + i + 3];
            let v2_0 = undiff_vals[row_m2 + i];
            let v2_1 = undiff_vals[row_m2 + i + 1];
            let v2_2 = undiff_vals[row_m2 + i + 2];
            let v2_3 = undiff_vals[row_m2 + i + 3];
            let v1_0 = undiff_vals[row_m1 + i];
            let v1_1 = undiff_vals[row_m1 + i + 1];
            let v1_2 = undiff_vals[row_m1 + i + 2];
            let v1_3 = undiff_vals[row_m1 + i + 3];
            let v0_0 = undiff_vals[row_t + i];
            let v0_1 = undiff_vals[row_t + i + 1];
            let v0_2 = undiff_vals[row_t + i + 2];
            let v0_3 = undiff_vals[row_t + i + 3];
            #[cfg_attr(verus_only, verifier::truncate)]
            let m3 = [v3_0 as i32, v3_1 as i32, v3_2 as i32, v3_3 as i32];
            #[cfg_attr(verus_only, verifier::truncate)]
            let m2 = [v2_0 as i32, v2_1 as i32, v2_2 as i32, v2_3 as i32];
            #[cfg_attr(verus_only, verifier::truncate)]
            let m1 = [v1_0 as i32, v1_1 as i32, v1_2 as i32, v1_3 as i32];
            #[cfg_attr(verus_only, verifier::truncate)]
            let rt = [v0_0 as i32, v0_1 as i32, v0_2 as i32, v0_3 as i32];
            let out = delta_ar2_fwd_4_i32(m3, m2, m1, rt, coefs.c1, coefs.c2, lo32, hi32, sh32);
            body_vals.set(row_t + i, out[0]);
            body_vals.set(row_t + i + 1, out[1]);
            body_vals.set(row_t + i + 2, out[2]);
            body_vals.set(row_t + i + 3, out[3]);
            proof {
                lemma_delta_ar2_i32_step_equiv(v3_0, v2_0, v1_0, v0_0, coefs, eff_width);
                lemma_delta_ar2_i32_step_equiv(v3_1, v2_1, v1_1, v0_1, coefs, eff_width);
                lemma_delta_ar2_i32_step_equiv(v3_2, v2_2, v1_2, v0_2, coefs, eff_width);
                lemma_delta_ar2_i32_step_equiv(v3_3, v2_3, v1_3, v0_3, coefs, eff_width);
                assert(out[0] == body_vals@[(row_t as int) + (i as int)]);
                assert(out[1] == body_vals@[(row_t as int) + (i as int) + 1]);
                assert(out[2] == body_vals@[(row_t as int) + (i as int) + 2]);
                assert(out[3] == body_vals@[(row_t as int) + (i as int) + 3]);
            }
            i += 4;
        }
    } else if eff_width <= 57 {
        let sh64: u32 = 64 - eff_width;
        let half64: i64 = 1i64 << (eff_width - 1);
        proof {
            assert(1i64 <= (1i64 << ((eff_width - 1) as u32))
                && (1i64 << ((eff_width - 1) as u32)) <= 0x0100_0000_0000_0000i64) by (bit_vector)
                requires 1 <= eff_width <= 57;
        }
        let lo64: i64 = 0i64 - half64;
        let hi64: i64 = half64 - 1i64;
        let c1_64: i64 = coefs.c1 as i64;
        let c2_64: i64 = coefs.c2 as i64;
        while tail_len - i >= 4
            invariant
                0 <= i <= tail_len,
                ulen == undiff_vals@.len(),
                row_m3 + tail_len <= ulen,
                row_m2 + tail_len <= ulen,
                row_m1 + tail_len <= ulen,
                row_t + tail_len <= ulen,
                row_t + tail_len <= total,
                total == orig.len(),
                body_vals@.len() == total,
                1 <= eff_width <= 57,
                sh64 == 64 - eff_width,
                half64 == 1i64 << ((eff_width - 1) as u32),
                lo64 == (0i64 - half64) as i64,
                hi64 == (half64 - 1i64) as i64,
                c1_64 == coefs.c1 as i64,
                c2_64 == coefs.c2 as i64,
                coefs.is_valid_q4(),
                forall|idx: int| #![trigger body_vals@[idx]]
                    0 <= idx < total && (idx < row_t || idx >= row_t + (i as int)) ==> body_vals@[idx] == orig[idx],
                forall|c: int| #![trigger body_vals@[row_t + c]]
                    0 <= c < i ==> body_vals@[row_t + c] == delta_ar2_fwd_elem_spec(
                        undiff_vals@[row_m3 + c],
                        undiff_vals@[row_m2 + c],
                        undiff_vals@[row_m1 + c],
                        undiff_vals@[row_t + c],
                        coefs,
                        eff_width,
                    ),
            decreases tail_len - i,
        {
            let m3 = [undiff_vals[row_m3 + i], undiff_vals[row_m3 + i + 1], undiff_vals[row_m3 + i + 2], undiff_vals[row_m3 + i + 3]];
            let m2 = [undiff_vals[row_m2 + i], undiff_vals[row_m2 + i + 1], undiff_vals[row_m2 + i + 2], undiff_vals[row_m2 + i + 3]];
            let m1 = [undiff_vals[row_m1 + i], undiff_vals[row_m1 + i + 1], undiff_vals[row_m1 + i + 2], undiff_vals[row_m1 + i + 3]];
            let rt = [undiff_vals[row_t + i], undiff_vals[row_t + i + 1], undiff_vals[row_t + i + 2], undiff_vals[row_t + i + 3]];
            let out = delta_ar2_fwd_4_i64(m3, m2, m1, rt, c1_64, c2_64, lo64, hi64, sh64);
            body_vals.set(row_t + i, out[0]);
            body_vals.set(row_t + i + 1, out[1]);
            body_vals.set(row_t + i + 2, out[2]);
            body_vals.set(row_t + i + 3, out[3]);
            proof {
                lemma_delta_ar2_i64_step_equiv(m3[0], m2[0], m1[0], rt[0], coefs, eff_width);
                lemma_delta_ar2_i64_step_equiv(m3[1], m2[1], m1[1], rt[1], coefs, eff_width);
                lemma_delta_ar2_i64_step_equiv(m3[2], m2[2], m1[2], rt[2], coefs, eff_width);
                lemma_delta_ar2_i64_step_equiv(m3[3], m2[3], m1[3], rt[3], coefs, eff_width);
                assert(out[0] == body_vals@[(row_t as int) + (i as int)]);
                assert(out[1] == body_vals@[(row_t as int) + (i as int) + 1]);
                assert(out[2] == body_vals@[(row_t as int) + (i as int) + 2]);
                assert(out[3] == body_vals@[(row_t as int) + (i as int) + 3]);
            }
            i += 4;
        }
    }
    while i < tail_len
        invariant
            0 <= i <= tail_len,
            ulen == undiff_vals@.len(),
            row_m3 + tail_len <= ulen,
            row_m2 + tail_len <= ulen,
            row_m1 + tail_len <= ulen,
            row_t + tail_len <= ulen,
            row_t + tail_len <= total,
            total == orig.len(),
            body_vals@.len() == total,
            1 <= eff_width <= 64,
            coefs.is_valid_q4(),
            forall|idx: int| #![trigger body_vals@[idx]]
                0 <= idx < total && (idx < row_t || idx >= row_t + (i as int)) ==> body_vals@[idx] == orig[idx],
            forall|c: int| #![trigger body_vals@[row_t + c]]
                0 <= c < i ==> body_vals@[row_t + c] == delta_ar2_fwd_elem_spec(
                    undiff_vals@[row_m3 + c],
                    undiff_vals@[row_m2 + c],
                    undiff_vals@[row_m1 + c],
                    undiff_vals@[row_t + c],
                    coefs,
                    eff_width,
                ),
        decreases tail_len - i,
    {
        let idx = row_t + i;
        let lv1 = undiff_vals[row_m1 + i];
        let lv2 = undiff_vals[row_m2 + i];
        let lv3 = undiff_vals[row_m3 + i];
        let d1 = wrap_sub(lv1, lv2, eff_width);
        let d2 = wrap_sub(lv2, lv3, eff_width);
        #[cfg_attr(verus_only, verifier::truncate)]
        let sv = sign_extend(undiff_vals[idx] as u64, eff_width);
        let pd = predict_ar2(d1, d2, coefs, eff_width);
        let pl = wrap_add(lv1, pd, eff_width);
        let r = wrap_sub(sv, pl, eff_width);
        body_vals.set(idx, r);
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(verus_only, verifier::rlimit(25))]
#[inline(always)]
fn delta_ar2_inv_row_fast_inplace(
    vals: &mut Vec<i64>,
    row_m3: usize,
    row_m2: usize,
    row_m1: usize,
    row_t: usize,
    tail_len: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
)
    requires
        row_m3 + tail_len <= row_m2,
        row_m2 + tail_len <= row_m1,
        row_m1 + tail_len <= row_t,
        row_t + tail_len <= old(vals)@.len(),
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
    ensures
        final(vals)@.len() == old(vals)@.len(),
        forall|idx: int| #![trigger final(vals)@[idx]]
            0 <= idx < old(vals)@.len() && (idx < row_t || idx >= row_t + tail_len) ==>
                final(vals)@[idx] == old(vals)@[idx],
        forall|c: int| #![trigger final(vals)@[row_t + c]]
            0 <= c < tail_len ==>
                final(vals)@[row_t + c] == delta_ar2_inv_elem_spec(
                    old(vals)@[row_m3 + c],
                    old(vals)@[row_m2 + c],
                    old(vals)@[row_m1 + c],
                    old(vals)@[row_t + c],
                    coefs,
                    eff_width,
                ),
{
    let total = vals.len();
    if row_t > total || tail_len > total - row_t
        || row_m1 > row_t || tail_len > row_t - row_m1
        || row_m2 > row_m1 || tail_len > row_m1 - row_m2
        || row_m3 > row_m2 || tail_len > row_m2 - row_m3
    {
        return;
    }
    let ghost orig = old(vals)@;
    let mut i: usize = 0;
    if eff_width <= 25 {
        let sh32: u32 = 32 - eff_width;
        let half32: i32 = 1i32 << (eff_width - 1);
        proof {
            assert(1i32 <= (1i32 << ((eff_width - 1) as u32))
                && (1i32 << ((eff_width - 1) as u32)) <= 16_777_216i32) by (bit_vector)
                requires 1 <= eff_width <= 25;
        }
        let lo32: i32 = 0i32 - half32;
        let hi32: i32 = half32 - 1i32;
        while tail_len - i >= 4
            invariant
                0 <= i <= tail_len,
                row_m3 + tail_len <= row_m2,
                row_m2 + tail_len <= row_m1,
                row_m1 + tail_len <= row_t,
                row_t + tail_len <= total,
                total == orig.len(),
                vals@.len() == total,
                1 <= eff_width <= 25,
                sh32 == 32 - eff_width,
                half32 == 1i32 << ((eff_width - 1) as u32),
                lo32 == (0i32 - half32) as i32,
                hi32 == (half32 - 1i32) as i32,
                coefs.is_valid_q4(),
                forall|idx: int| #![trigger vals@[idx]]
                    0 <= idx < total && (idx < row_t || idx >= row_t + (i as int)) ==> vals@[idx] == orig[idx],
                forall|c: int| #![trigger vals@[row_t + c]]
                    0 <= c < i ==> vals@[row_t + c] == delta_ar2_inv_elem_spec(
                        orig[row_m3 + c],
                        orig[row_m2 + c],
                        orig[row_m1 + c],
                        orig[row_t + c],
                        coefs,
                        eff_width,
                    ),
            decreases tail_len - i,
        {
            let v3_0 = vals[row_m3 + i];
            let v3_1 = vals[row_m3 + i + 1];
            let v3_2 = vals[row_m3 + i + 2];
            let v3_3 = vals[row_m3 + i + 3];
            let v2_0 = vals[row_m2 + i];
            let v2_1 = vals[row_m2 + i + 1];
            let v2_2 = vals[row_m2 + i + 2];
            let v2_3 = vals[row_m2 + i + 3];
            let v1_0 = vals[row_m1 + i];
            let v1_1 = vals[row_m1 + i + 1];
            let v1_2 = vals[row_m1 + i + 2];
            let v1_3 = vals[row_m1 + i + 3];
            let r_0 = vals[row_t + i];
            let r_1 = vals[row_t + i + 1];
            let r_2 = vals[row_t + i + 2];
            let r_3 = vals[row_t + i + 3];
            #[cfg_attr(verus_only, verifier::truncate)]
            let m3 = [v3_0 as i32, v3_1 as i32, v3_2 as i32, v3_3 as i32];
            #[cfg_attr(verus_only, verifier::truncate)]
            let m2 = [v2_0 as i32, v2_1 as i32, v2_2 as i32, v2_3 as i32];
            #[cfg_attr(verus_only, verifier::truncate)]
            let m1 = [v1_0 as i32, v1_1 as i32, v1_2 as i32, v1_3 as i32];
            #[cfg_attr(verus_only, verifier::truncate)]
            let rt = [r_0 as i32, r_1 as i32, r_2 as i32, r_3 as i32];
            let out = delta_ar2_inv_4_i32(m3, m2, m1, rt, coefs.c1, coefs.c2, lo32, hi32, sh32);
            vals.set(row_t + i, out[0]);
            vals.set(row_t + i + 1, out[1]);
            vals.set(row_t + i + 2, out[2]);
            vals.set(row_t + i + 3, out[3]);
            proof {
                lemma_delta_ar2_i32_step_equiv(v3_0, v2_0, v1_0, r_0, coefs, eff_width);
                lemma_delta_ar2_i32_step_equiv(v3_1, v2_1, v1_1, r_1, coefs, eff_width);
                lemma_delta_ar2_i32_step_equiv(v3_2, v2_2, v1_2, r_2, coefs, eff_width);
                lemma_delta_ar2_i32_step_equiv(v3_3, v2_3, v1_3, r_3, coefs, eff_width);
                assert(out[0] == vals@[(row_t as int) + (i as int)]);
                assert(out[1] == vals@[(row_t as int) + (i as int) + 1]);
                assert(out[2] == vals@[(row_t as int) + (i as int) + 2]);
                assert(out[3] == vals@[(row_t as int) + (i as int) + 3]);
            }
            i += 4;
        }
    } else if eff_width <= 57 {
        let sh64: u32 = 64 - eff_width;
        let half64: i64 = 1i64 << (eff_width - 1);
        proof {
            assert(1i64 <= (1i64 << ((eff_width - 1) as u32))
                && (1i64 << ((eff_width - 1) as u32)) <= 0x0100_0000_0000_0000i64) by (bit_vector)
                requires 1 <= eff_width <= 57;
        }
        let lo64: i64 = 0i64 - half64;
        let hi64: i64 = half64 - 1i64;
        let c1_64: i64 = coefs.c1 as i64;
        let c2_64: i64 = coefs.c2 as i64;
        while tail_len - i >= 4
            invariant
                0 <= i <= tail_len,
                row_m3 + tail_len <= row_m2,
                row_m2 + tail_len <= row_m1,
                row_m1 + tail_len <= row_t,
                row_t + tail_len <= total,
                total == orig.len(),
                vals@.len() == total,
                1 <= eff_width <= 57,
                sh64 == 64 - eff_width,
                half64 == 1i64 << ((eff_width - 1) as u32),
                lo64 == (0i64 - half64) as i64,
                hi64 == (half64 - 1i64) as i64,
                c1_64 == coefs.c1 as i64,
                c2_64 == coefs.c2 as i64,
                coefs.is_valid_q4(),
                forall|idx: int| #![trigger vals@[idx]]
                    0 <= idx < total && (idx < row_t || idx >= row_t + (i as int)) ==> vals@[idx] == orig[idx],
                forall|c: int| #![trigger vals@[row_t + c]]
                    0 <= c < i ==> vals@[row_t + c] == delta_ar2_inv_elem_spec(
                        orig[row_m3 + c],
                        orig[row_m2 + c],
                        orig[row_m1 + c],
                        orig[row_t + c],
                        coefs,
                        eff_width,
                    ),
            decreases tail_len - i,
        {
            let m3 = [vals[row_m3 + i], vals[row_m3 + i + 1], vals[row_m3 + i + 2], vals[row_m3 + i + 3]];
            let m2 = [vals[row_m2 + i], vals[row_m2 + i + 1], vals[row_m2 + i + 2], vals[row_m2 + i + 3]];
            let m1 = [vals[row_m1 + i], vals[row_m1 + i + 1], vals[row_m1 + i + 2], vals[row_m1 + i + 3]];
            let rt = [vals[row_t + i], vals[row_t + i + 1], vals[row_t + i + 2], vals[row_t + i + 3]];
            let out = delta_ar2_inv_4_i64(m3, m2, m1, rt, c1_64, c2_64, lo64, hi64, sh64);
            vals.set(row_t + i, out[0]);
            vals.set(row_t + i + 1, out[1]);
            vals.set(row_t + i + 2, out[2]);
            vals.set(row_t + i + 3, out[3]);
            proof {
                lemma_delta_ar2_i64_step_equiv(m3[0], m2[0], m1[0], rt[0], coefs, eff_width);
                lemma_delta_ar2_i64_step_equiv(m3[1], m2[1], m1[1], rt[1], coefs, eff_width);
                lemma_delta_ar2_i64_step_equiv(m3[2], m2[2], m1[2], rt[2], coefs, eff_width);
                lemma_delta_ar2_i64_step_equiv(m3[3], m2[3], m1[3], rt[3], coefs, eff_width);
                assert(out[0] == vals@[(row_t as int) + (i as int)]);
                assert(out[1] == vals@[(row_t as int) + (i as int) + 1]);
                assert(out[2] == vals@[(row_t as int) + (i as int) + 2]);
                assert(out[3] == vals@[(row_t as int) + (i as int) + 3]);
            }
            i += 4;
        }
    }
    while i < tail_len
        invariant
            0 <= i <= tail_len,
            row_m3 + tail_len <= row_m2,
            row_m2 + tail_len <= row_m1,
            row_m1 + tail_len <= row_t,
            row_t + tail_len <= total,
            total == orig.len(),
            vals@.len() == total,
            1 <= eff_width <= 64,
            coefs.is_valid_q4(),
            forall|idx: int| #![trigger vals@[idx]]
                0 <= idx < total && (idx < row_t || idx >= row_t + (i as int)) ==> vals@[idx] == orig[idx],
            forall|c: int| #![trigger vals@[row_t + c]]
                0 <= c < i ==> vals@[row_t + c] == delta_ar2_inv_elem_spec(
                    orig[row_m3 + c],
                    orig[row_m2 + c],
                    orig[row_m1 + c],
                    orig[row_t + c],
                    coefs,
                    eff_width,
                ),
        decreases tail_len - i,
    {
        let idx = row_t + i;
        let lv1 = vals[row_m1 + i];
        let lv2 = vals[row_m2 + i];
        let lv3 = vals[row_m3 + i];
        let d1 = wrap_sub(lv1, lv2, eff_width);
        let d2 = wrap_sub(lv2, lv3, eff_width);
        let pd = predict_ar2(d1, d2, coefs, eff_width);
        let pl = wrap_add(lv1, pd, eff_width);
        let s = wrap_add(pl, vals[idx], eff_width);
        vals.set(idx, s);
        i += 1;
    }
}

// =========================================================================
// 1. Cross-Channel Pass (`apply_channel_forward_layer` / `apply_channel_inverse_layer`)
// =========================================================================

fn channel_forward_one_row(
    vals: &mut Vec<i64>,
    valid: &[bool],
    base: usize,
    c_len: usize,
    gains: &[i32],
    eff_width: u32,
)
    requires
        c_len >= 2,
        gains@.len() >= c_len - 1,
        forall|k: int| #![trigger gains@[k]] 0 <= k < gains@.len() ==> -1024 <= gains@[k] <= 1024,
        old(vals)@.len() == valid@.len(),
        base + c_len <= old(vals)@.len(),
        1 <= eff_width <= 64,
    ensures
        final(vals)@.len() == old(vals)@.len(),
        forall|idx: int| #![trigger final(vals)@[idx]]
            0 <= idx < old(vals)@.len() && (idx < base || idx >= base + c_len) ==>
                final(vals)@[idx] == old(vals)@[idx],
        forall|k: int| 0 <= k < c_len ==>
            #[trigger] final(vals)@[base + k]
                == channel_fiber_forward_spec(
                    old(vals)@.subrange(base as int, (base + c_len) as int),
                    valid@.subrange(base as int, (base + c_len) as int),
                    gains@,
                    eff_width,
                )[k],
{
    let total = vals.len();
    let ghost orig_row = old(vals)@.subrange(base as int, (base + c_len) as int);
    let ghost valid_row = valid@.subrange(base as int, (base + c_len) as int);
    let mut c: usize = c_len;
    while c > 1
        invariant
            1 <= c <= c_len,
            c_len >= 2,
            total == old(vals)@.len(),
            valid@.len() == total,
            vals@.len() == total,
            base + c_len <= total,
            gains@.len() >= c_len - 1,
            forall|k: int| #![trigger gains@[k]] 0 <= k < gains@.len() ==> -1024 <= gains@[k] <= 1024,
            1 <= eff_width <= 64,
            orig_row =~= old(vals)@.subrange(base as int, (base + c_len) as int),
            valid_row =~= valid@.subrange(base as int, (base + c_len) as int),
            forall|idx: int| #![trigger vals@[idx]]
                0 <= idx < total && (idx < base || idx >= base + c_len) ==> vals@[idx] == old(vals)@[idx],
            forall|k: int| #![trigger orig_row[k]] #![trigger vals@[base + k]]
                0 <= k < c ==> vals@[base + k] == orig_row[k],
            forall|k: int| #![trigger vals@[base + k]] c <= k < c_len ==>
                vals@[base + k] == channel_forward_elem(orig_row, valid_row, gains@, eff_width, k),
        decreases c,
    {
        c -= 1;
        let g = gains[c - 1];
        proof {
            assert(vals@[base + (c - 1)] == orig_row[(c - 1) as int]);
            assert(vals@[base + c] == orig_row[c as int]);
            assert(valid@[base + (c - 1)] == valid_row[(c - 1) as int]);
            assert(valid@[base + c] == valid_row[c as int]);
        }
        if g != 0 && valid[base + c] && valid[base + c - 1] {
            let pred = predict_gain(vals[base + c - 1], g, eff_width);
            let v = wrap_sub(vals[base + c], pred, eff_width);
            vals.set(base + c, v);
        }
    }
    proof {
        assert(vals@[base + 0] == orig_row[0]);
        assert(channel_forward_elem(orig_row, valid_row, gains@, eff_width, 0) == orig_row[0]);
    }
}

pub(crate) fn apply_channel_forward_layer(
    layer: &mut Layer,
    c_len: usize,
    gains: &[i32],
    eff_width: u32,
)
    requires
        c_len >= 2,
        gains@.len() >= c_len - 1,
        forall|k: int| #![trigger gains@[k]] 0 <= k < gains@.len() ==> -1024 <= gains@[k] <= 1024,
        old(layer).vals@.len() == old(layer).valid@.len(),
        1 <= eff_width <= 64,
    ensures
        final(layer).vals@.len() == old(layer).vals@.len(),
        final(layer).valid@ == old(layer).valid@,
        final(layer).start_axis == old(layer).start_axis,
        final(layer).vals@ =~= channel_layer_forward_spec(
            old(layer).vals@, old(layer).valid@, c_len as nat, gains@, eff_width,
        ),
        (forall|idx: int| #![trigger old(layer).vals@[idx]]
            0 <= idx < old(layer).vals@.len() && old(layer).valid@[idx] ==>
                in_signed_width(old(layer).vals@[idx], eff_width))
            ==> (forall|idx: int| #![trigger final(layer).vals@[idx]]
                0 <= idx < final(layer).vals@.len() && final(layer).valid@[idx] ==>
                    in_signed_width(final(layer).vals@[idx], eff_width)),
{
    let total = layer.vals.len();
    let outer = total / c_len;
    let ghost orig_vals = layer.vals@;
    let ghost target = channel_layer_forward_spec(orig_vals, layer.valid@, c_len as nat, gains@, eff_width);
    let mut o: usize = 0;
    while o < outer
        invariant
            0 <= o <= outer,
            outer == total / c_len,
            c_len >= 2,
            gains@.len() >= c_len - 1,
            forall|k: int| #![trigger gains@[k]] 0 <= k < gains@.len() ==> -1024 <= gains@[k] <= 1024,
            total == orig_vals.len(),
            layer.vals@.len() == total,
            layer.valid@.len() == total,
            layer.valid@ == old(layer).valid@,
            layer.start_axis == old(layer).start_axis,
            1 <= eff_width <= 64,
            target == channel_layer_forward_spec(orig_vals, layer.valid@, c_len as nat, gains@, eff_width),
            forall|idx: int| #![trigger layer.vals@[idx]]
                0 <= idx < (o as int) * (c_len as int) ==> layer.vals@[idx] == target[idx],
            forall|idx: int| #![trigger layer.vals@[idx]]
                (o as int) * (c_len as int) <= idx < total ==> layer.vals@[idx] == orig_vals[idx],
        decreases outer - o,
    {
        proof {
            assert((o as nat) * (c_len as nat) + (c_len as nat) <= (total as nat)) by (nonlinear_arith)
                requires o < outer, outer == total / c_len, c_len >= 2;
        }
        let base: usize = o * c_len;
        let ghost pre_vals = layer.vals@;
        proof {
            assert(pre_vals.subrange(base as int, (base + c_len) as int)
                =~= orig_vals.subrange(base as int, (base + c_len) as int));
        }
        channel_forward_one_row(&mut layer.vals, layer.valid.as_slice(), base, c_len, gains, eff_width);
        proof {
            reveal(channel_layer_forward_spec);
            assert forall|idx: int| #![trigger layer.vals@[idx]]
                0 <= idx < ((o + 1) as int) * (c_len as int) implies layer.vals@[idx] == target[idx]
            by {
                if idx >= (o as int) * (c_len as int) {
                    let k = idx - (o as int) * (c_len as int);
                    assert(0 <= k < c_len && base as int == (o as int) * (c_len as int)
                        && (base + c_len) as int == ((o + 1) as int) * (c_len as int)
                        && (o as int) < (total as int) / (c_len as int)) by (nonlinear_arith)
                        requires (o as int) * (c_len as int) <= idx < ((o + 1) as int) * (c_len as int),
                                 k == idx - (o as int) * (c_len as int),
                                 base == o * c_len, o < outer, outer == total / c_len, c_len >= 2;
                    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                        idx, c_len as int, o as int, k,
                    );
                    assert(layer.vals@[base + k] == channel_fiber_forward_spec(
                        orig_vals.subrange(base as int, (base + c_len) as int),
                        layer.valid@.subrange(base as int, (base + c_len) as int),
                        gains@,
                        eff_width,
                    )[k]);
                }
            };
            assert(((o + 1) as int) * (c_len as int) == (base + c_len) as int) by (nonlinear_arith)
                requires base == o * c_len, c_len >= 2;
        }
        o += 1;
    }
    proof {
        reveal(channel_layer_forward_spec);
        assert forall|idx: int| 0 <= idx < total implies layer.vals@[idx] == target[idx] by {
            if idx >= (outer as int) * (c_len as int) {
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(idx, c_len as int);
                let q = idx / (c_len as int);
                let r = idx % (c_len as int);
                assert(q >= outer as int) by (nonlinear_arith)
                    requires idx >= (outer as int) * (c_len as int),
                             idx == (c_len as int) * q + r, 0 <= r < c_len, c_len >= 2;
            }
        };
        assert(layer.vals@ =~= target);
        if forall|idx: int| #![trigger orig_vals[idx]]
            0 <= idx < orig_vals.len() && layer.valid@[idx] ==> in_signed_width(orig_vals[idx], eff_width)
        {
            lemma_channel_layer_roundtrip(orig_vals, layer.valid@, c_len as nat, gains@, eff_width);
        }
    }
}

fn channel_inverse_one_row(
    vals: &mut Vec<i64>,
    valid: &[bool],
    base: usize,
    c_len: usize,
    gains: &[i32],
    eff_width: u32,
)
    requires
        c_len >= 2,
        gains@.len() >= c_len - 1,
        forall|k: int| #![trigger gains@[k]] 0 <= k < gains@.len() ==> -1024 <= gains@[k] <= 1024,
        old(vals)@.len() == valid@.len(),
        base + c_len <= old(vals)@.len(),
        1 <= eff_width <= 64,
    ensures
        final(vals)@.len() == old(vals)@.len(),
        forall|idx: int| #![trigger final(vals)@[idx]]
            0 <= idx < old(vals)@.len() && (idx < base || idx >= base + c_len) ==>
                final(vals)@[idx] == old(vals)@[idx],
        forall|k: int| 0 <= k < c_len ==>
            #[trigger] final(vals)@[base + k]
                == channel_fiber_inverse_spec(
                    old(vals)@.subrange(base as int, (base + c_len) as int),
                    valid@.subrange(base as int, (base + c_len) as int),
                    gains@,
                    eff_width,
                )[k],
{
    let total = vals.len();
    let ghost orig_row = old(vals)@.subrange(base as int, (base + c_len) as int);
    let ghost valid_row = valid@.subrange(base as int, (base + c_len) as int);
    proof {
        assert(vals@[base + 0] == orig_row[0]);
        assert(channel_inverse_elem(orig_row, valid_row, gains@, eff_width, 0) == orig_row[0]);
    }
    let mut c: usize = 1;
    while c < c_len
        invariant
            1 <= c <= c_len,
            c_len >= 2,
            total == old(vals)@.len(),
            valid@.len() == total,
            vals@.len() == total,
            base + c_len <= total,
            gains@.len() >= c_len - 1,
            forall|k: int| #![trigger gains@[k]] 0 <= k < gains@.len() ==> -1024 <= gains@[k] <= 1024,
            1 <= eff_width <= 64,
            orig_row =~= old(vals)@.subrange(base as int, (base + c_len) as int),
            valid_row =~= valid@.subrange(base as int, (base + c_len) as int),
            forall|idx: int| #![trigger vals@[idx]]
                0 <= idx < total && (idx < base || idx >= base + c_len) ==> vals@[idx] == old(vals)@[idx],
            forall|k: int| #![trigger vals@[base + k]] #![trigger channel_inverse_elem(orig_row, valid_row, gains@, eff_width, k)]
                0 <= k < c ==>
                    vals@[base + k] == channel_inverse_elem(orig_row, valid_row, gains@, eff_width, k),
            forall|k: int| #![trigger orig_row[k]] #![trigger vals@[base + k]]
                c <= k < c_len ==> vals@[base + k] == orig_row[k],
        decreases c_len - c,
    {
        let g = gains[c - 1];
        proof {
            assert(vals@[base + (c - 1)]
                == channel_inverse_elem(orig_row, valid_row, gains@, eff_width, (c - 1) as int));
            assert(vals@[base + c] == orig_row[c as int]);
            assert(valid@[base + (c - 1)] == valid_row[(c - 1) as int]);
            assert(valid@[base + c] == valid_row[c as int]);
        }
        if g != 0 && valid[base + c] && valid[base + c - 1] {
            let pred = predict_gain(vals[base + c - 1], g, eff_width);
            let v = wrap_add(vals[base + c], pred, eff_width);
            vals.set(base + c, v);
        }
        c += 1;
    }
}

pub(crate) fn apply_channel_inverse_layer(
    layer: &mut Layer,
    c_len: usize,
    gains: &[i32],
    eff_width: u32,
)
    requires
        c_len >= 2,
        gains@.len() >= c_len - 1,
        forall|k: int| #![trigger gains@[k]] 0 <= k < gains@.len() ==> -1024 <= gains@[k] <= 1024,
        old(layer).vals@.len() == old(layer).valid@.len(),
        1 <= eff_width <= 64,
    ensures
        final(layer).vals@.len() == old(layer).vals@.len(),
        final(layer).valid@ == old(layer).valid@,
        final(layer).start_axis == old(layer).start_axis,
        final(layer).vals@ =~= channel_layer_inverse_spec(
            old(layer).vals@, old(layer).valid@, c_len as nat, gains@, eff_width,
        ),
{
    let total = layer.vals.len();
    let outer = total / c_len;
    let ghost orig_vals = layer.vals@;
    let ghost target = channel_layer_inverse_spec(orig_vals, layer.valid@, c_len as nat, gains@, eff_width);
    let mut o: usize = 0;
    while o < outer
        invariant
            0 <= o <= outer,
            outer == total / c_len,
            c_len >= 2,
            gains@.len() >= c_len - 1,
            forall|k: int| #![trigger gains@[k]] 0 <= k < gains@.len() ==> -1024 <= gains@[k] <= 1024,
            total == orig_vals.len(),
            layer.vals@.len() == total,
            layer.valid@.len() == total,
            layer.valid@ == old(layer).valid@,
            layer.start_axis == old(layer).start_axis,
            1 <= eff_width <= 64,
            target == channel_layer_inverse_spec(orig_vals, layer.valid@, c_len as nat, gains@, eff_width),
            forall|idx: int| #![trigger layer.vals@[idx]]
                0 <= idx < (o as int) * (c_len as int) ==> layer.vals@[idx] == target[idx],
            forall|idx: int| #![trigger layer.vals@[idx]]
                (o as int) * (c_len as int) <= idx < total ==> layer.vals@[idx] == orig_vals[idx],
        decreases outer - o,
    {
        proof {
            assert((o as nat) * (c_len as nat) + (c_len as nat) <= (total as nat)) by (nonlinear_arith)
                requires o < outer, outer == total / c_len, c_len >= 2;
        }
        let base: usize = o * c_len;
        let ghost pre_vals = layer.vals@;
        proof {
            assert(pre_vals.subrange(base as int, (base + c_len) as int)
                =~= orig_vals.subrange(base as int, (base + c_len) as int));
        }
        channel_inverse_one_row(&mut layer.vals, layer.valid.as_slice(), base, c_len, gains, eff_width);
        proof {
            reveal(channel_layer_inverse_spec);
            assert forall|idx: int| #![trigger layer.vals@[idx]]
                0 <= idx < ((o + 1) as int) * (c_len as int) implies layer.vals@[idx] == target[idx]
            by {
                if idx >= (o as int) * (c_len as int) {
                    let k = idx - (o as int) * (c_len as int);
                    assert(0 <= k < c_len && base as int == (o as int) * (c_len as int)
                        && (base + c_len) as int == ((o + 1) as int) * (c_len as int)
                        && (o as int) < (total as int) / (c_len as int)) by (nonlinear_arith)
                        requires (o as int) * (c_len as int) <= idx < ((o + 1) as int) * (c_len as int),
                                 k == idx - (o as int) * (c_len as int),
                                 base == o * c_len, o < outer, outer == total / c_len, c_len >= 2;
                    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                        idx, c_len as int, o as int, k,
                    );
                    assert(layer.vals@[base + k] == channel_fiber_inverse_spec(
                        orig_vals.subrange(base as int, (base + c_len) as int),
                        layer.valid@.subrange(base as int, (base + c_len) as int),
                        gains@,
                        eff_width,
                    )[k]);
                }
            };
            assert(((o + 1) as int) * (c_len as int) == (base + c_len) as int) by (nonlinear_arith)
                requires base == o * c_len, c_len >= 2;
        }
        o += 1;
    }
    proof {
        reveal(channel_layer_inverse_spec);
        assert forall|idx: int| 0 <= idx < total implies layer.vals@[idx] == target[idx] by {
            if idx >= (outer as int) * (c_len as int) {
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(idx, c_len as int);
                let q = idx / (c_len as int);
                let r = idx % (c_len as int);
                assert(q >= outer as int) by (nonlinear_arith)
                    requires idx >= (outer as int) * (c_len as int),
                             idx == (c_len as int) * q + r, 0 <= r < c_len, c_len >= 2;
            }
        };
        assert(layer.vals@ =~= target);
    }
}

// =========================================================================
// 2. Pure Q4 AR(2) Pass (`apply_ar2_forward_layer` / `apply_ar2_inverse_layer`)
// =========================================================================

#[allow(clippy::too_many_arguments)]
fn ar2_inverse_one_fiber(
    vals: &mut Vec<i64>,
    valid: &[bool],
    base: usize,
    axis_len: usize,
    inner: usize,
    block: usize,
    i: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
)
    requires
        axis_len >= 1,
        inner >= 1,
        block == axis_len * inner,
        i < inner,
        old(vals)@.len() == valid@.len(),
        base + block <= old(vals)@.len(),
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
    ensures
        final(vals)@.len() == old(vals)@.len(),
        forall|idx: int| #![trigger final(vals)@[idx]]
            0 <= idx < old(vals)@.len()
                && (idx < base || idx >= base + block || idx_mod(idx - base, inner as int) != i as int) ==>
                final(vals)@[idx] == old(vals)@[idx],
        forall|k: int| 0 <= k < axis_len ==>
            #[trigger] final(vals)@[base + k * (inner as int) + (i as int)]
                == ar2_fiber_decode_spec(
                    extract_fiber_i64(old(vals)@, base as int, axis_len as nat, inner as int, i as int),
                    extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, i as int),
                    Ar2State { x1: 0, x2: 0, coefs, width: eff_width },
                    0,
                )[k],
{
    let total = vals.len();
    let ghost f_orig = extract_fiber_i64(old(vals)@, base as int, axis_len as nat, inner as int, i as int);
    let ghost f_val = extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, i as int);
    let ghost st0 = Ar2State { x1: 0, x2: 0, coefs, width: eff_width };
    let ghost f_dec = ar2_fiber_decode_spec(f_orig, f_val, st0, 0);
    proof {
        lemma_ar2_fiber_decode_len(f_orig, f_val, st0, 0);
        assert(f_dec.subrange(0, axis_len as int) =~= f_dec);
    }

    let mut st = Ar2State::new(coefs, eff_width);
    let mut t: usize = 0;
    while t < axis_len
        invariant
            0 <= t <= axis_len,
            axis_len >= 1,
            inner >= 1,
            block == axis_len * inner,
            i < inner,
            total == old(vals)@.len(),
            valid@.len() == total,
            vals@.len() == total,
            base + block <= total,
            st.wf(),
            st.width == eff_width,
            f_orig.len() == axis_len,
            f_val.len() == axis_len,
            f_dec == ar2_fiber_decode_spec(f_orig, f_val, st0, 0),
            f_dec.len() == axis_len,
            ar2_fiber_decode_spec(f_orig, f_val, st, t as int) =~= f_dec.subrange(t as int, axis_len as int),
            forall|k: int| #![trigger f_orig[k]] #![trigger f_val[k]] 0 <= k < axis_len ==> (
                f_orig[k] == old(vals)@[base + k * (inner as int) + (i as int)]
                && f_val[k] == valid@[base + k * (inner as int) + (i as int)]
            ),
            forall|idx: int| #![trigger vals@[idx]]
                0 <= idx < total
                    && (idx < base || idx >= base + block || idx_mod(idx - base, inner as int) != i as int) ==>
                    vals@[idx] == old(vals)@[idx],
            forall|k: int| #![trigger f_dec[k]] #![trigger vals@[base + k * (inner as int) + (i as int)]]
                0 <= k < t ==> vals@[base + k * (inner as int) + (i as int)] == f_dec[k],
            forall|k: int| #![trigger f_orig[k]] #![trigger vals@[base + k * (inner as int) + (i as int)]]
                t <= k < axis_len ==> vals@[base + k * (inner as int) + (i as int)] == f_orig[k],
        decreases axis_len - t,
    {
        proof {
            assert((t as nat) * (inner as nat) + (i as nat) < (axis_len as nat) * (inner as nat)) by (nonlinear_arith)
                requires t < axis_len, i < inner;
        }
        let idx = base + t * inner + i;
        let ghost pre_vals = vals@;
        let ghost pre_st = st;
        proof {
            assert(idx as int == (base as int) + (t as int) * (inner as int) + (i as int));
            assert(vals@[idx as int] == f_orig[t as int]);
            assert(valid@[idx as int] == f_val[t as int]);
            lemma_idx_div_mod_converse(t as int, i as int, inner as int);
            assert(idx_mod((idx as int) - (base as int), inner as int) == i as int);
            lemma_ar2_fiber_decode_len(f_orig, f_val, pre_st, (t + 1) as int);
        }
        if valid[idx] {
            let v = st.decode_valid(vals[idx]);
            vals.set(idx, v);
            proof {
                let (st_next, s) = ar2_state_step_decode(pre_st, f_orig[t as int], true);
                assert(st == st_next && v == s);
                assert(ar2_fiber_decode_spec(f_orig, f_val, pre_st, t as int)
                    =~= seq![s] + ar2_fiber_decode_spec(f_orig, f_val, st, (t + 1) as int));
                lemma_seq_cons_tail_subrange(
                    s,
                    ar2_fiber_decode_spec(f_orig, f_val, st, (t + 1) as int),
                    f_dec,
                    t as int,
                    axis_len as int,
                );
                assert forall|k: int| #![trigger f_dec[k]] #![trigger vals@[base + k * (inner as int) + (i as int)]]
                    0 <= k < t + 1 implies
                    vals@[base + k * (inner as int) + (i as int)] == f_dec[k]
                by {
                    if k < t {
                        assert(base + k * (inner as int) + (i as int) != idx as int) by (nonlinear_arith)
                            requires k < t, inner >= 1, idx as int == (base as int) + (t as int) * (inner as int) + (i as int);
                        assert(vals@[base + k * (inner as int) + (i as int)] == pre_vals[base + k * (inner as int) + (i as int)]);
                    }
                };
                assert forall|k: int| #![trigger f_orig[k]] #![trigger vals@[base + k * (inner as int) + (i as int)]]
                    t + 1 <= k < axis_len implies
                    vals@[base + k * (inner as int) + (i as int)] == f_orig[k]
                by {
                    assert(base + k * (inner as int) + (i as int) != idx as int) by (nonlinear_arith)
                        requires k > t, inner >= 1, idx as int == (base as int) + (t as int) * (inner as int) + (i as int);
                    assert(vals@[base + k * (inner as int) + (i as int)] == pre_vals[base + k * (inner as int) + (i as int)]);
                };
            }
        } else {
            st.on_nodata();
            proof {
                let (st_next, s) = ar2_state_step_decode(pre_st, f_orig[t as int], false);
                assert(st == st_next && f_orig[t as int] == s);
                assert(ar2_fiber_decode_spec(f_orig, f_val, pre_st, t as int)
                    =~= seq![s] + ar2_fiber_decode_spec(f_orig, f_val, st, (t + 1) as int));
                lemma_seq_cons_tail_subrange(
                    s,
                    ar2_fiber_decode_spec(f_orig, f_val, st, (t + 1) as int),
                    f_dec,
                    t as int,
                    axis_len as int,
                );
            }
        }
        t += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn ar2_inverse_one_block(
    vals: &mut Vec<i64>,
    valid: &[bool],
    base: usize,
    axis_len: usize,
    inner: usize,
    block: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
    known_all_valid: bool,
)
    requires
        axis_len >= 1,
        inner >= 1,
        block == axis_len * inner,
        old(vals)@.len() == valid@.len(),
        base + block <= old(vals)@.len(),
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
        known_all_valid ==> forall|k: int| base <= k < base + block ==> #[trigger] valid@[k],
    ensures
        final(vals)@.len() == old(vals)@.len(),
        forall|idx: int| #![trigger final(vals)@[idx]]
            0 <= idx < old(vals)@.len() && (idx < base || idx >= base + block) ==>
                final(vals)@[idx] == old(vals)@[idx],
        forall|idx: int| #![trigger final(vals)@[idx]]
            base <= idx < base + block ==>
                final(vals)@[idx] == ar2_fiber_decode_spec(
                    extract_fiber_i64(old(vals)@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                    extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                    Ar2State { x1: 0, x2: 0, coefs, width: eff_width },
                    0,
                )[idx_div(idx - base, inner as int)],
{
    let total = vals.len();
    let ghost init_vals = old(vals)@;
    let ghost st0 = Ar2State { x1: 0, x2: 0, coefs, width: eff_width };
    let block_all_valid = known_all_valid || check_all_valid_range(valid, base, block);
    if inner == 1 && block_all_valid {
        let ghost f_orig = extract_fiber_i64(init_vals, base as int, axis_len as nat, 1int, 0int);
        let ghost f_val = extract_fiber_bool(valid@, base as int, axis_len as nat, 1int, 0int);
        proof {
            assert forall|k: int| 0 <= k < f_val.len() implies f_val[k] by {
                assert(valid@[base + k * 1int + 0int]);
            };
        }
        let mut x1: i64 = 0;
        let mut x2: i64 = 0;
        let mut t: usize = 0;
        if eff_width <= 25 {
            let sh32: u32 = 32 - eff_width;
            let half32: i32 = 1i32 << (eff_width - 1);
            proof {
                assert(1i32 <= (1i32 << ((eff_width - 1) as u32))
                    && (1i32 << ((eff_width - 1) as u32)) <= 16_777_216i32) by (bit_vector)
                    requires 1 <= eff_width <= 25;
                assert(in_signed_width(0i64, eff_width)) by (bit_vector)
                    requires 1 <= eff_width <= 25;
            }
            let lo32: i32 = 0i32 - half32;
            let hi32: i32 = half32 - 1i32;
            while t < axis_len
                invariant
                    0 <= t <= axis_len,
                    axis_len >= 1,
                    inner == 1,
                    block == axis_len,
                    total == init_vals.len(),
                    valid@.len() == total,
                    vals@.len() == total,
                    base + block <= total,
                    1 <= eff_width <= 25,
                    sh32 == 32 - eff_width,
                    half32 == 1i32 << ((eff_width - 1) as u32),
                    lo32 == (0i32 - half32) as i32,
                    hi32 == (half32 - 1i32) as i32,
                    coefs.is_valid_q4(),
                    st0 == (Ar2State { x1: 0, x2: 0, coefs, width: eff_width }),
                    f_orig == extract_fiber_i64(init_vals, base as int, axis_len as nat, 1int, 0int),
                    f_val == extract_fiber_bool(valid@, base as int, axis_len as nat, 1int, 0int),
                    forall|k: int| 0 <= k < f_val.len() ==> f_val[k],
                    x1 == (if t == 0 { 0i64 } else { ar2_fiber_decode_spec(f_orig, f_val, st0, 0)[t - 1] }),
                    x2 == (if t <= 1 { 0i64 } else { ar2_fiber_decode_spec(f_orig, f_val, st0, 0)[t - 2] }),
                    in_signed_width(x1, eff_width),
                    in_signed_width(x2, eff_width),
                    forall|idx: int| #![trigger vals@[idx]]
                        0 <= idx < total && (idx < base || idx >= base + block) ==> vals@[idx] == init_vals[idx],
                    forall|idx: int| #![trigger vals@[idx]]
                        base <= idx < base + (t as int) ==>
                            vals@[idx] == ar2_fiber_decode_spec(f_orig, f_val, st0, 0)[idx - base],
                    forall|idx: int| #![trigger vals@[idx]]
                        base + (t as int) <= idx < base + block ==> vals@[idx] == init_vals[idx],
                decreases axis_len - t,
            {
                let idx = base + t;
                let cur = vals[idx];
                #[cfg_attr(verus_only, verifier::truncate)]
                let s = ar2_inv_lane_i32(x2 as i32, x1 as i32, cur as i32, coefs.c1, coefs.c2, lo32, hi32, sh32);
                vals.set(idx, s);
                proof {
                    lemma_ar2_i32_step_equiv(x1, x2, cur, coefs, eff_width);
                    lemma_ar2_decode_all_valid_ind(f_orig, f_val, coefs, eff_width, t as int);
                    assert(init_vals[idx as int] == f_orig[t as int]);
                }
                x2 = x1;
                x1 = s;
                t += 1;
            }
        } else if eff_width <= 57 {
            let sh64: u32 = 64 - eff_width;
            let half64: i64 = 1i64 << (eff_width - 1);
            proof {
                assert(1i64 <= (1i64 << ((eff_width - 1) as u32))
                    && (1i64 << ((eff_width - 1) as u32)) <= 0x0100_0000_0000_0000i64) by (bit_vector)
                    requires 1 <= eff_width <= 57;
                assert(in_signed_width(0i64, eff_width)) by (bit_vector)
                    requires 1 <= eff_width <= 57;
            }
            let lo64: i64 = 0i64 - half64;
            let hi64: i64 = half64 - 1i64;
            let c1_64: i64 = coefs.c1 as i64;
            let c2_64: i64 = coefs.c2 as i64;
            while t < axis_len
                invariant
                    0 <= t <= axis_len,
                    axis_len >= 1,
                    inner == 1,
                    block == axis_len,
                    total == init_vals.len(),
                    valid@.len() == total,
                    vals@.len() == total,
                    base + block <= total,
                    1 <= eff_width <= 57,
                    sh64 == 64 - eff_width,
                    half64 == 1i64 << ((eff_width - 1) as u32),
                    lo64 == (0i64 - half64) as i64,
                    hi64 == (half64 - 1i64) as i64,
                    c1_64 == coefs.c1 as i64,
                    c2_64 == coefs.c2 as i64,
                    coefs.is_valid_q4(),
                    st0 == (Ar2State { x1: 0, x2: 0, coefs, width: eff_width }),
                    f_orig == extract_fiber_i64(init_vals, base as int, axis_len as nat, 1int, 0int),
                    f_val == extract_fiber_bool(valid@, base as int, axis_len as nat, 1int, 0int),
                    forall|k: int| 0 <= k < f_val.len() ==> f_val[k],
                    x1 == (if t == 0 { 0i64 } else { ar2_fiber_decode_spec(f_orig, f_val, st0, 0)[t - 1] }),
                    x2 == (if t <= 1 { 0i64 } else { ar2_fiber_decode_spec(f_orig, f_val, st0, 0)[t - 2] }),
                    in_signed_width(x1, eff_width),
                    in_signed_width(x2, eff_width),
                    forall|idx: int| #![trigger vals@[idx]]
                        0 <= idx < total && (idx < base || idx >= base + block) ==> vals@[idx] == init_vals[idx],
                    forall|idx: int| #![trigger vals@[idx]]
                        base <= idx < base + (t as int) ==>
                            vals@[idx] == ar2_fiber_decode_spec(f_orig, f_val, st0, 0)[idx - base],
                    forall|idx: int| #![trigger vals@[idx]]
                        base + (t as int) <= idx < base + block ==> vals@[idx] == init_vals[idx],
                decreases axis_len - t,
            {
                let idx = base + t;
                let cur = vals[idx];
                let s = ar2_inv_lane_i64(x2, x1, cur, c1_64, c2_64, lo64, hi64, sh64);
                vals.set(idx, s);
                proof {
                    lemma_ar2_i64_step_equiv(x1, x2, cur, coefs, eff_width);
                    lemma_ar2_decode_all_valid_ind(f_orig, f_val, coefs, eff_width, t as int);
                    assert(init_vals[idx as int] == f_orig[t as int]);
                }
                x2 = x1;
                x1 = s;
                t += 1;
            }
        } else {
            while t < axis_len
                invariant
                    0 <= t <= axis_len,
                    axis_len >= 1,
                    inner == 1,
                    block == axis_len,
                    total == init_vals.len(),
                    valid@.len() == total,
                    vals@.len() == total,
                    base + block <= total,
                    1 <= eff_width <= 64,
                    coefs.is_valid_q4(),
                    st0 == (Ar2State { x1: 0, x2: 0, coefs, width: eff_width }),
                    f_orig == extract_fiber_i64(init_vals, base as int, axis_len as nat, 1int, 0int),
                    f_val == extract_fiber_bool(valid@, base as int, axis_len as nat, 1int, 0int),
                    forall|k: int| 0 <= k < f_val.len() ==> f_val[k],
                    x1 == (if t == 0 { 0i64 } else { ar2_fiber_decode_spec(f_orig, f_val, st0, 0)[t - 1] }),
                    x2 == (if t <= 1 { 0i64 } else { ar2_fiber_decode_spec(f_orig, f_val, st0, 0)[t - 2] }),
                    forall|idx: int| #![trigger vals@[idx]]
                        0 <= idx < total && (idx < base || idx >= base + block) ==> vals@[idx] == init_vals[idx],
                    forall|idx: int| #![trigger vals@[idx]]
                        base <= idx < base + (t as int) ==>
                            vals@[idx] == ar2_fiber_decode_spec(f_orig, f_val, st0, 0)[idx - base],
                    forall|idx: int| #![trigger vals@[idx]]
                        base + (t as int) <= idx < base + block ==> vals@[idx] == init_vals[idx],
                decreases axis_len - t,
            {
                let idx = base + t;
                let p = predict_ar2(x1, x2, coefs, eff_width);
                let s = wrap_add(p, vals[idx], eff_width);
                vals.set(idx, s);
                proof {
                    lemma_ar2_decode_all_valid_ind(f_orig, f_val, coefs, eff_width, t as int);
                    assert(init_vals[idx as int] == f_orig[t as int]);
                }
                x2 = x1;
                x1 = s;
                t += 1;
            }
        }
        proof {
            assert forall|idx: int| #![trigger vals@[idx]] base <= idx < base + block implies
                vals@[idx] == ar2_fiber_decode_spec(
                    extract_fiber_i64(init_vals, base as int, axis_len as nat, 1int, idx_mod(idx - base, 1int)),
                    extract_fiber_bool(valid@, base as int, axis_len as nat, 1int, idx_mod(idx - base, 1int)),
                    st0,
                    0,
                )[idx_div(idx - base, 1int)]
            by {
                lemma_idx_div_mod_converse(idx - (base as int), 0int, 1int);
            };
        }
        return;
    }
    if inner > 1 && block_all_valid {
        let mut t: usize = 0;
        while t < axis_len
            invariant
                0 <= t <= axis_len,
                axis_len >= 1,
                inner > 1,
                block == axis_len * inner,
                total == init_vals.len(),
                valid@.len() == total,
                vals@.len() == total,
                base + block <= total,
                1 <= eff_width <= 64,
                coefs.is_valid_q4(),
                st0 == (Ar2State { x1: 0, x2: 0, coefs, width: eff_width }),
                forall|k: int| base <= k < base + block ==> #[trigger] valid@[k],
                forall|idx: int| #![trigger vals@[idx]]
                    0 <= idx < total && (idx < base || idx >= base + block) ==> vals@[idx] == init_vals[idx],
                forall|idx: int| #![trigger vals@[idx]]
                    base <= idx < base + (t as int) * (inner as int) ==>
                        vals@[idx] == ar2_fiber_decode_spec(
                            extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                            extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                            st0,
                            0,
                        )[idx_div(idx - base, inner as int)],
                forall|idx: int| #![trigger vals@[idx]]
                    base + (t as int) * (inner as int) <= idx < base + block ==> vals@[idx] == init_vals[idx],
            decreases axis_len - t,
        {
            proof {
                assert((t as nat) * (inner as nat) + (inner as nat) <= (block as nat)) by (nonlinear_arith)
                    requires t < axis_len, inner > 1, block == axis_len * inner;
            }
            let row_t: usize = base + t * inner;
            if t == 0 {
                let mut i: usize = 0;
                while i < inner
                    invariant
                        0 <= i <= inner,
                        t == 0,
                        row_t == base,
                        axis_len >= 1,
                        inner > 1,
                        block == axis_len * inner,
                        total == init_vals.len(),
                        valid@.len() == total,
                        vals@.len() == total,
                        base + block <= total,
                        row_t + inner <= base + block,
                        1 <= eff_width <= 64,
                        coefs.is_valid_q4(),
                        st0 == (Ar2State { x1: 0, x2: 0, coefs, width: eff_width }),
                        forall|k: int| base <= k < base + block ==> #[trigger] valid@[k],
                        forall|idx: int| #![trigger vals@[idx]]
                            0 <= idx < total && (idx < base || idx >= base + block) ==> vals@[idx] == init_vals[idx],
                        forall|idx: int| #![trigger vals@[idx]]
                            base <= idx < base + (i as int) ==>
                                vals@[idx] == ar2_fiber_decode_spec(
                                    extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                                    extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                                    st0,
                                    0,
                                )[idx_div(idx - base, inner as int)],
                        forall|idx: int| #![trigger vals@[idx]]
                            base + (i as int) <= idx < base + block ==> vals@[idx] == init_vals[idx],
                    decreases inner - i,
                {
                    let idx = row_t + i;
                    let p = predict_ar2(0, 0, coefs, eff_width);
                    let v = wrap_add(p, vals[idx], eff_width);
                    vals.set(idx, v);
                    proof {
                        let f_orig = extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, i as int);
                        let f_val = extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, i as int);
                        assert forall|k: int| 0 <= k < f_val.len() implies f_val[k] by {
                            let jk = (base as int) + k * (inner as int) + (i as int);
                            assert(base <= jk < base + block) by (nonlinear_arith)
                                requires 0 <= k < axis_len, 0 <= i < inner, block == axis_len * inner,
                                         jk == (base as int) + k * (inner as int) + (i as int);
                        };
                        lemma_ar2_decode_all_valid_ind(f_orig, f_val, coefs, eff_width, 0);
                        lemma_idx_div_mod_converse(0, i as int, inner as int);
                    }
                    i += 1;
                }
            } else if t == 1 {
                let row_m1: usize = base;
                let mut i: usize = 0;
                while i < inner
                    invariant
                        0 <= i <= inner,
                        t == 1,
                        row_m1 == base,
                        row_t == base + inner,
                        axis_len >= 2,
                        inner > 1,
                        block == axis_len * inner,
                        total == init_vals.len(),
                        valid@.len() == total,
                        vals@.len() == total,
                        base + block <= total,
                        row_t + inner <= base + block,
                        1 <= eff_width <= 64,
                        coefs.is_valid_q4(),
                        st0 == (Ar2State { x1: 0, x2: 0, coefs, width: eff_width }),
                        forall|k: int| base <= k < base + block ==> #[trigger] valid@[k],
                        forall|idx: int| #![trigger vals@[idx]]
                            0 <= idx < total && (idx < base || idx >= base + block) ==> vals@[idx] == init_vals[idx],
                        forall|idx: int| #![trigger vals@[idx]]
                            base <= idx < row_t + (i as int) ==>
                                vals@[idx] == ar2_fiber_decode_spec(
                                    extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                                    extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                                    st0,
                                    0,
                                )[idx_div(idx - base, inner as int)],
                        forall|idx: int| #![trigger vals@[idx]]
                            row_t + (i as int) <= idx < base + block ==> vals@[idx] == init_vals[idx],
                    decreases inner - i,
                {
                    let idx = row_t + i;
                    let x1 = vals[row_m1 + i];
                    let p = predict_ar2(x1, 0, coefs, eff_width);
                    let v = wrap_add(p, vals[idx], eff_width);
                    vals.set(idx, v);
                    proof {
                        let f_orig = extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, i as int);
                        let f_val = extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, i as int);
                        assert forall|k: int| 0 <= k < f_val.len() implies f_val[k] by {
                            let jk = (base as int) + k * (inner as int) + (i as int);
                            assert(base <= jk < base + block) by (nonlinear_arith)
                                requires 0 <= k < axis_len, 0 <= i < inner, block == axis_len * inner,
                                         jk == (base as int) + k * (inner as int) + (i as int);
                        };
                        lemma_idx_div_mod_converse(0, i as int, inner as int);
                        lemma_idx_div_mod_converse(1, i as int, inner as int);
                        lemma_ar2_decode_all_valid_ind(f_orig, f_val, coefs, eff_width, 1);
                    }
                    i += 1;
                }
            } else {
                proof {
                    assert(
                        (t as nat) * (inner as nat) >= 2 * (inner as nat)
                        && (t as nat) * (inner as nat) - (inner as nat) == ((t - 1) as nat) * (inner as nat)
                        && (t as nat) * (inner as nat) - 2 * (inner as nat) == ((t - 2) as nat) * (inner as nat)
                    ) by (nonlinear_arith)
                        requires 2 <= t < axis_len, inner > 1;
                }
                let row_m1: usize = row_t - inner;
                let row_m2: usize = row_m1 - inner;
                let ghost pre_row_vals = vals@;
                proof {
                    assert forall|c: int| 0 <= c < inner implies
                        in_signed_width(#[trigger] pre_row_vals[row_m1 + c], eff_width)
                        && in_signed_width(pre_row_vals[row_m2 + c], eff_width)
                    by {
                        let f_orig = extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, c);
                        let f_val = extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, c);
                        assert forall|k: int| 0 <= k < f_val.len() implies f_val[k] by {
                            let jk = (base as int) + k * (inner as int) + c;
                            assert(base <= jk < base + block) by (nonlinear_arith)
                                requires 0 <= k < axis_len, 0 <= c < inner, block == axis_len * inner,
                                         jk == (base as int) + k * (inner as int) + c;
                        };
                        lemma_idx_div_mod_converse((t - 2) as int, c, inner as int);
                        lemma_idx_div_mod_converse((t - 1) as int, c, inner as int);
                        lemma_ar2_decode_all_valid_ind(f_orig, f_val, coefs, eff_width, (t - 2) as int);
                        lemma_ar2_decode_all_valid_ind(f_orig, f_val, coefs, eff_width, (t - 1) as int);
                    };
                }
                ar2_inv_row_fast(vals, row_m2, row_m1, row_t, inner, coefs, eff_width);
                proof {
                    assert forall|idx: int| #![trigger vals@[idx]]
                        row_t <= idx < row_t + (inner as int) implies
                            vals@[idx] == ar2_fiber_decode_spec(
                                extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                                extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                                st0,
                                0,
                            )[idx_div(idx - base, inner as int)]
                    by {
                        let c = idx - (row_t as int);
                        let f_orig = extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, c);
                        let f_val = extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, c);
                        assert forall|k: int| 0 <= k < f_val.len() implies f_val[k] by {
                            let jk = (base as int) + k * (inner as int) + c;
                            assert(base <= jk < base + block) by (nonlinear_arith)
                                requires 0 <= k < axis_len, 0 <= c < inner, block == axis_len * inner,
                                         jk == (base as int) + k * (inner as int) + c;
                        };
                        lemma_idx_div_mod_converse((t - 2) as int, c, inner as int);
                        lemma_idx_div_mod_converse((t - 1) as int, c, inner as int);
                        lemma_idx_div_mod_converse(t as int, c, inner as int);
                        lemma_ar2_decode_all_valid_ind(f_orig, f_val, coefs, eff_width, t as int);
                        assert(vals@[row_t + c] == wrap_add_spec(
                            predict_ar2_spec(pre_row_vals[row_m1 + c], pre_row_vals[row_m2 + c], coefs, eff_width),
                            pre_row_vals[row_t + c],
                            eff_width,
                        ));
                    };
                }
            }
            proof {
                assert(((t + 1) as int) * (inner as int) == (t as int) * (inner as int) + (inner as int))
                    by (nonlinear_arith);
            }
            t += 1;
        }
        return;
    }
    let mut i: usize = 0;
    while i < inner
        invariant
            0 <= i <= inner,
            axis_len >= 1,
            inner >= 1,
            block == axis_len * inner,
            total == init_vals.len(),
            valid@.len() == total,
            vals@.len() == total,
            base + block <= total,
            1 <= eff_width <= 64,
            coefs.is_valid_q4(),
            st0 == (Ar2State { x1: 0, x2: 0, coefs, width: eff_width }),
            forall|idx: int| #![trigger vals@[idx]]
                0 <= idx < total && (idx < base || idx >= base + block || idx_mod(idx - base, inner as int) >= i as int) ==>
                    vals@[idx] == init_vals[idx],
            forall|idx: int| #![trigger vals@[idx]]
                base <= idx < base + block && 0 <= idx_mod(idx - base, inner as int) < i as int ==>
                    vals@[idx] == ar2_fiber_decode_spec(
                        extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                        extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                        st0,
                        0,
                    )[idx_div(idx - base, inner as int)],
        decreases inner - i,
    {
        let ghost pre_vals = vals@;
        proof {
            assert forall|k: int| 0 <= k < axis_len implies
                extract_fiber_i64(pre_vals, base as int, axis_len as nat, inner as int, i as int)[k]
                    == extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, i as int)[k]
            by {
                let idx_k = (base as int) + k * (inner as int) + (i as int);
                assert(base <= idx_k < base + block) by (nonlinear_arith)
                    requires 0 <= k < axis_len, 0 <= i < inner, block == axis_len * inner, idx_k == (base as int) + k * (inner as int) + (i as int);
                lemma_idx_div_mod_converse(k, i as int, inner as int);
                assert(pre_vals[idx_k] == init_vals[idx_k]);
            };
            assert(extract_fiber_i64(pre_vals, base as int, axis_len as nat, inner as int, i as int)
                =~= extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, i as int));
        }
        ar2_inverse_one_fiber(vals, valid, base, axis_len, inner, block, i, coefs, eff_width);
        proof {
            assert forall|idx: int| #![trigger vals@[idx]]
                base <= idx < base + block && 0 <= idx_mod(idx - base, inner as int) < (i + 1) as int implies
                vals@[idx] == ar2_fiber_decode_spec(
                    extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                    extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                    st0,
                    0,
                )[idx_div(idx - base, inner as int)]
            by {
                lemma_idx_div_mod_props(idx - (base as int), axis_len as int, inner as int);
                if idx_mod(idx - base, inner as int) == i as int {
                    let k = idx_div(idx - base, inner as int);
                    assert(idx == (base as int) + k * (inner as int) + (i as int));
                    assert(vals@[idx] == vals@[base + k * (inner as int) + (i as int)]);
                }
            };
        }
        i += 1;
    }
    proof {
        assert forall|idx: int| #![trigger vals@[idx]] base <= idx < base + block implies
            vals@[idx] == ar2_fiber_decode_spec(
                extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                st0,
                0,
            )[idx_div(idx - base, inner as int)]
        by {
            lemma_idx_div_mod_props(idx - (base as int), axis_len as int, inner as int);
        };
    }
}

pub(crate) fn apply_ar2_inverse_layer(
    layer: &mut Layer,
    eff_shape: &[usize],
    p: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
)
    requires
        p < eff_shape@.len(),
        old(layer).vals@.len() == old(layer).valid@.len(),
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
    ensures
        final(layer).vals@.len() == old(layer).vals@.len(),
        final(layer).valid@ == old(layer).valid@,
        final(layer).start_axis == old(layer).start_axis,
        final(layer).vals@ =~= ar2_layer_exec_inverse_spec(
            old(layer).vals@, old(layer).valid@, eff_shape@, p as int, coefs, eff_width,
        ),
{
    if coefs.is_zero() {
        return;
    }
    let axis_len = eff_shape[p];
    let inner = match shape_product_checked(&eff_shape[p + 1..]) {
        Ok(v) => v,
        Err(_) => return,
    };
    if axis_len == 0 || inner == 0 || axis_len > usize::MAX / inner {
        proof {
            if inner > 0 && axis_len > usize::MAX / inner {
                assert((axis_len as nat) * (inner as nat) > usize::MAX as nat) by (nonlinear_arith)
                    requires inner >= 1, axis_len > usize::MAX / inner;
            }
        }
        return;
    }
    proof {
        assert(1 <= (axis_len as nat) * (inner as nat) <= usize::MAX as nat) by (nonlinear_arith)
            requires axis_len >= 1, inner >= 1, axis_len <= usize::MAX / inner;
        assert(ar2_exec_active_spec(eff_shape@, p as int, coefs));
    }
    let block: usize = axis_len * inner;
    let total = layer.vals.len();
    let outer = total / block;
    let all_true_from = find_all_true_from(layer.valid.as_slice());
    let ghost orig_vals = layer.vals@;
    let ghost target = ar2_layer_inverse_spec(orig_vals, layer.valid@, axis_len as nat, inner as nat, coefs, eff_width);
    let mut o: usize = 0;
    while o < outer
        invariant
            0 <= o <= outer,
            outer == total / block,
            outer as int == (total as int) / (block as int),
            axis_len >= 1,
            inner >= 1,
            block == axis_len * inner,
            block > 0,
            total == orig_vals.len(),
            all_true_from <= total,
            forall|j: int| all_true_from <= j < total ==> #[trigger] layer.valid@[j],
            layer.vals@.len() == total,
            layer.valid@.len() == total,
            layer.valid@ == old(layer).valid@,
            layer.start_axis == old(layer).start_axis,
            1 <= eff_width <= 64,
            coefs.is_valid_q4(),
            !(coefs.c1 == 0 && coefs.c2 == 0),
            target == ar2_layer_inverse_spec(orig_vals, layer.valid@, axis_len as nat, inner as nat, coefs, eff_width),
            forall|idx: int| #![trigger layer.vals@[idx]]
                0 <= idx < (o as int) * (block as int) ==> layer.vals@[idx] == target[idx],
            forall|idx: int| #![trigger layer.vals@[idx]]
                (o as int) * (block as int) <= idx < total ==> layer.vals@[idx] == orig_vals[idx],
        decreases outer - o,
    {
        proof {
            assert((o as nat) * (block as nat) + (block as nat) <= (total as nat)) by (nonlinear_arith)
                requires o < outer, outer == total / block, block > 0;
        }
        let base: usize = o * block;
        let ghost pre_vals = layer.vals@;
        ar2_inverse_one_block(
            &mut layer.vals, layer.valid.as_slice(), base, axis_len, inner, block, coefs, eff_width, base >= all_true_from,
        );
        proof {
            reveal(ar2_layer_inverse_spec);
            assert forall|idx: int| #![trigger layer.vals@[idx]]
                0 <= idx < ((o + 1) as int) * (block as int) implies layer.vals@[idx] == target[idx]
            by {
                if idx >= (o as int) * (block as int) {
                    let rem = idx - (o as int) * (block as int);
                    assert(0 <= rem < block && base as int == (o as int) * (block as int)
                        && (base + block) as int == ((o + 1) as int) * (block as int)
                        && (o as int) < (total as int) / (block as int)) by (nonlinear_arith)
                        requires (o as int) * (block as int) <= idx < ((o + 1) as int) * (block as int),
                                 rem == idx - (o as int) * (block as int),
                                 base == o * block, o < outer, outer as int == (total as int) / (block as int), block >= 1;
                    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                        idx, block as int, o as int, rem,
                    );
                    lemma_idx_div_mod_props(rem, axis_len as int, inner as int);
                    reveal(idx_div);
                    reveal(idx_mod);
                    let ii = rem % (inner as int);
                    assert(extract_fiber_i64(pre_vals, base as int, axis_len as nat, inner as int, ii)
                        =~= extract_fiber_i64(orig_vals, base as int, axis_len as nat, inner as int, ii)) by {
                        assert forall|k: int| 0 <= k < axis_len implies
                            #[trigger] pre_vals[(base as int) + k * (inner as int) + ii]
                                == orig_vals[(base as int) + k * (inner as int) + ii]
                        by {
                            assert((o as int) * (block as int) <= (base as int) + k * (inner as int) + ii < total) by (nonlinear_arith)
                                requires 0 <= k < axis_len, 0 <= ii < inner, block == axis_len * inner,
                                         base == o * block, (base + block) <= total;
                        };
                    };
                }
            };
            assert(((o + 1) as int) * (block as int) == (base + block) as int) by (nonlinear_arith)
                requires base == o * block, block >= 1;
        }
        o += 1;
    }
    proof {
        reveal(ar2_layer_inverse_spec);
        assert forall|idx: int| 0 <= idx < total implies layer.vals@[idx] == target[idx] by {
            if idx >= (outer as int) * (block as int) {
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(idx, block as int);
                let q = idx / (block as int);
                let r = idx % (block as int);
                assert(q >= outer as int) by (nonlinear_arith)
                    requires idx >= (outer as int) * (block as int),
                             idx == (block as int) * q + r, 0 <= r < block, block >= 1;
            }
        };
        assert(layer.vals@ =~= target);
    }
}

#[allow(clippy::too_many_arguments)]
fn ar2_forward_one_fiber(
    vals: &mut Vec<i64>,
    valid: &[bool],
    base: usize,
    axis_len: usize,
    inner: usize,
    block: usize,
    i: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
    Ghost(all_in_w): Ghost<bool>,
)
    requires
        axis_len >= 1,
        inner >= 1,
        block == axis_len * inner,
        i < inner,
        old(vals)@.len() == valid@.len(),
        base + block <= old(vals)@.len(),
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
        all_in_w ==> forall|k: int| #![trigger valid@[base + k * (inner as int) + (i as int)]]
            #![trigger old(vals)@[base + k * (inner as int) + (i as int)]]
            0 <= k < axis_len && valid@[base + k * (inner as int) + (i as int)] ==>
                in_signed_width(old(vals)@[base + k * (inner as int) + (i as int)], eff_width),
    ensures
        final(vals)@.len() == old(vals)@.len(),
        forall|idx: int| #![trigger final(vals)@[idx]]
            0 <= idx < old(vals)@.len()
                && (idx < base || idx >= base + block || idx_mod(idx - base, inner as int) != i as int) ==>
                final(vals)@[idx] == old(vals)@[idx],
        all_in_w ==> forall|k: int| 0 <= k < axis_len ==>
            #[trigger] final(vals)@[base + k * (inner as int) + (i as int)]
                == ar2_fiber_encode_spec(
                    extract_fiber_i64(old(vals)@, base as int, axis_len as nat, inner as int, i as int),
                    extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, i as int),
                    Ar2State { x1: 0, x2: 0, coefs, width: eff_width },
                    0,
                )[k],
{
    let total = vals.len();
    let ghost f_orig = extract_fiber_i64(old(vals)@, base as int, axis_len as nat, inner as int, i as int);
    let ghost f_val = extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, i as int);
    let ghost st0 = Ar2State { x1: 0, x2: 0, coefs, width: eff_width };
    let ghost f_enc = ar2_fiber_encode_spec(f_orig, f_val, st0, 0);
    proof {
        lemma_ar2_fiber_encode_len(f_orig, f_val, st0, 0);
        assert(f_enc.subrange(0, axis_len as int) =~= f_enc);
    }

    let mut st = Ar2State::new(coefs, eff_width);
    let mut t: usize = 0;
    while t < axis_len
        invariant
            0 <= t <= axis_len,
            axis_len >= 1,
            inner >= 1,
            block == axis_len * inner,
            i < inner,
            total == old(vals)@.len(),
            valid@.len() == total,
            vals@.len() == total,
            base + block <= total,
            st.wf(),
            st.width == eff_width,
            f_orig.len() == axis_len,
            f_val.len() == axis_len,
            f_enc == ar2_fiber_encode_spec(f_orig, f_val, st0, 0),
            f_enc.len() == axis_len,
            forall|k: int| #![trigger f_orig[k]] #![trigger f_val[k]] 0 <= k < axis_len ==> (
                f_orig[k] == old(vals)@[base + k * (inner as int) + (i as int)]
                && f_val[k] == valid@[base + k * (inner as int) + (i as int)]
            ),
            all_in_w ==> forall|k: int| 0 <= k < axis_len && #[trigger] f_val[k] ==> in_signed_width(f_orig[k], eff_width),
            forall|idx: int| #![trigger vals@[idx]]
                0 <= idx < total
                    && (idx < base || idx >= base + block || idx_mod(idx - base, inner as int) != i as int) ==>
                    vals@[idx] == old(vals)@[idx],
            forall|k: int| #![trigger f_orig[k]] #![trigger vals@[base + k * (inner as int) + (i as int)]]
                t <= k < axis_len ==> vals@[base + k * (inner as int) + (i as int)] == f_orig[k],
            all_in_w ==> (
                ar2_fiber_encode_spec(f_orig, f_val, st, t as int) =~= f_enc.subrange(t as int, axis_len as int)
                && (forall|k: int| #![trigger f_enc[k]] #![trigger vals@[base + k * (inner as int) + (i as int)]]
                    0 <= k < t ==> vals@[base + k * (inner as int) + (i as int)] == f_enc[k])
            ),
        decreases axis_len - t,
    {
        proof {
            assert((t as nat) * (inner as nat) + (i as nat) < (axis_len as nat) * (inner as nat)) by (nonlinear_arith)
                requires t < axis_len, i < inner;
        }
        let idx = base + t * inner + i;
        let ghost pre_vals = vals@;
        let ghost pre_st = st;
        proof {
            assert(idx as int == (base as int) + (t as int) * (inner as int) + (i as int));
            assert(vals@[idx as int] == f_orig[t as int]);
            assert(valid@[idx as int] == f_val[t as int]);
            lemma_idx_div_mod_converse(t as int, i as int, inner as int);
            assert(idx_mod((idx as int) - (base as int), inner as int) == i as int);
            lemma_ar2_fiber_encode_len(f_orig, f_val, pre_st, (t + 1) as int);
        }
        if valid[idx] {
            #[cfg_attr(verus_only, verifier::truncate)]
            let sv = sign_extend(vals[idx] as u64, eff_width);
            let v = st.encode_valid(sv);
            vals.set(idx, v);
            proof {
                assert forall|k: int| #![trigger f_orig[k]] #![trigger vals@[base + k * (inner as int) + (i as int)]]
                    t + 1 <= k < axis_len implies
                    vals@[base + k * (inner as int) + (i as int)] == f_orig[k]
                by {
                    assert(base + k * (inner as int) + (i as int) != idx as int) by (nonlinear_arith)
                        requires k > t, inner >= 1, idx as int == (base as int) + (t as int) * (inner as int) + (i as int);
                    assert(vals@[base + k * (inner as int) + (i as int)] == pre_vals[base + k * (inner as int) + (i as int)]);
                };
                if all_in_w {
                    assert(f_val[t as int]);
                    assert(in_signed_width(f_orig[t as int], eff_width));
                    assert(sv == f_orig[t as int]);
                    let (st_next, r) = ar2_state_step_encode(pre_st, f_orig[t as int], true);
                    assert(st == st_next && v == r);
                    assert(ar2_fiber_encode_spec(f_orig, f_val, pre_st, t as int)
                        =~= seq![r] + ar2_fiber_encode_spec(f_orig, f_val, st, (t + 1) as int));
                    lemma_seq_cons_tail_subrange(
                        r,
                        ar2_fiber_encode_spec(f_orig, f_val, st, (t + 1) as int),
                        f_enc,
                        t as int,
                        axis_len as int,
                    );
                    assert forall|k: int| #![trigger f_enc[k]] #![trigger vals@[base + k * (inner as int) + (i as int)]]
                        0 <= k < t + 1 implies
                        vals@[base + k * (inner as int) + (i as int)] == f_enc[k]
                    by {
                        if k < t {
                            assert(base + k * (inner as int) + (i as int) != idx as int) by (nonlinear_arith)
                                requires k < t, inner >= 1, idx as int == (base as int) + (t as int) * (inner as int) + (i as int);
                            assert(vals@[base + k * (inner as int) + (i as int)] == pre_vals[base + k * (inner as int) + (i as int)]);
                        }
                    };
                }
            }
        } else {
            st.on_nodata();
            proof {
                if all_in_w {
                    let (st_next, r) = ar2_state_step_encode(pre_st, f_orig[t as int], false);
                    assert(st == st_next && f_orig[t as int] == r);
                    assert(ar2_fiber_encode_spec(f_orig, f_val, pre_st, t as int)
                        =~= seq![r] + ar2_fiber_encode_spec(f_orig, f_val, st, (t + 1) as int));
                    lemma_seq_cons_tail_subrange(
                        r,
                        ar2_fiber_encode_spec(f_orig, f_val, st, (t + 1) as int),
                        f_enc,
                        t as int,
                        axis_len as int,
                    );
                }
            }
        }
        t += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn ar2_forward_one_block(
    vals: &mut Vec<i64>,
    valid: &[bool],
    base: usize,
    axis_len: usize,
    inner: usize,
    block: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
    known_all_valid: bool,
    Ghost(all_in_w): Ghost<bool>,
)
    requires
        axis_len >= 1,
        inner >= 1,
        block == axis_len * inner,
        old(vals)@.len() == valid@.len(),
        base + block <= old(vals)@.len(),
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
        known_all_valid ==> forall|k: int| base <= k < base + block ==> #[trigger] valid@[k],
        all_in_w ==> forall|idx: int| #![trigger old(vals)@[idx]]
            base <= idx < base + block && valid@[idx] ==> in_signed_width(old(vals)@[idx], eff_width),
    ensures
        final(vals)@.len() == old(vals)@.len(),
        forall|idx: int| #![trigger final(vals)@[idx]]
            0 <= idx < old(vals)@.len() && (idx < base || idx >= base + block) ==>
                final(vals)@[idx] == old(vals)@[idx],
        all_in_w ==> forall|idx: int| #![trigger final(vals)@[idx]]
            base <= idx < base + block ==>
                final(vals)@[idx] == ar2_fiber_encode_spec(
                    extract_fiber_i64(old(vals)@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                    extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                    Ar2State { x1: 0, x2: 0, coefs, width: eff_width },
                    0,
                )[idx_div(idx - base, inner as int)],
{
    let total = vals.len();
    let ghost init_vals = old(vals)@;
    let ghost st0 = Ar2State { x1: 0, x2: 0, coefs, width: eff_width };
    let block_all_valid = known_all_valid || check_all_valid_range(valid, base, block);
    if inner == 1 && block_all_valid {
        let ghost f_orig = extract_fiber_i64(init_vals, base as int, axis_len as nat, 1int, 0int);
        let ghost f_val = extract_fiber_bool(valid@, base as int, axis_len as nat, 1int, 0int);
        proof {
            assert forall|k: int| 0 <= k < f_val.len() implies f_val[k] by {
                assert(valid@[base + k * 1int + 0int]);
            };
        }
        let mut x1: i64 = 0;
        let mut x2: i64 = 0;
        let mut t: usize = 0;
        if eff_width <= 25 {
            let sh32: u32 = 32 - eff_width;
            let half32: i32 = 1i32 << (eff_width - 1);
            proof {
                assert(1i32 <= (1i32 << ((eff_width - 1) as u32))
                    && (1i32 << ((eff_width - 1) as u32)) <= 16_777_216i32) by (bit_vector)
                    requires 1 <= eff_width <= 25;
                assert(in_signed_width(0i64, eff_width)) by (bit_vector)
                    requires 1 <= eff_width <= 25;
            }
            let lo32: i32 = 0i32 - half32;
            let hi32: i32 = half32 - 1i32;
            while t < axis_len
                invariant
                    0 <= t <= axis_len,
                    axis_len >= 1,
                    inner == 1,
                    block == axis_len,
                    total == init_vals.len(),
                    valid@.len() == total,
                    vals@.len() == total,
                    base + block <= total,
                    1 <= eff_width <= 25,
                    sh32 == 32 - eff_width,
                    half32 == 1i32 << ((eff_width - 1) as u32),
                    lo32 == (0i32 - half32) as i32,
                    hi32 == (half32 - 1i32) as i32,
                    coefs.is_valid_q4(),
                    st0 == (Ar2State { x1: 0, x2: 0, coefs, width: eff_width }),
                    f_orig == extract_fiber_i64(init_vals, base as int, axis_len as nat, 1int, 0int),
                    f_val == extract_fiber_bool(valid@, base as int, axis_len as nat, 1int, 0int),
                    forall|k: int| 0 <= k < f_val.len() ==> f_val[k],
                    all_in_w ==> forall|idx: int| #![trigger init_vals[idx]]
                        base <= idx < base + block ==> in_signed_width(init_vals[idx], eff_width),
                    all_in_w ==> x1 == (if t == 0 { 0i64 } else { f_orig[t - 1] }),
                    all_in_w ==> x2 == (if t <= 1 { 0i64 } else { f_orig[t - 2] }),
                    all_in_w ==> (in_signed_width(x1, eff_width) && in_signed_width(x2, eff_width)),
                    forall|idx: int| #![trigger vals@[idx]]
                        0 <= idx < total && (idx < base || idx >= base + block) ==> vals@[idx] == init_vals[idx],
                    forall|idx: int| #![trigger vals@[idx]]
                        base + (t as int) <= idx < base + block ==> vals@[idx] == init_vals[idx],
                    all_in_w ==> forall|idx: int| #![trigger vals@[idx]]
                        base <= idx < base + (t as int) ==>
                            vals@[idx] == ar2_fiber_encode_spec(f_orig, f_val, st0, 0)[idx - base],
                decreases axis_len - t,
            {
                let idx = base + t;
                let cur = vals[idx];
                #[cfg_attr(verus_only, verifier::truncate)]
                let v = ar2_fwd_lane_i32(x2 as i32, x1 as i32, cur as i32, coefs.c1, coefs.c2, lo32, hi32, sh32);
                vals.set(idx, v);
                proof {
                    if all_in_w {
                        assert(cur == f_orig[t as int] && in_signed_width(cur, eff_width));
                        lemma_ar2_i32_step_equiv(x1, x2, cur, coefs, eff_width);
                        lemma_ar2_encode_all_valid_ind(f_orig, f_val, coefs, eff_width, t as int);
                    }
                }
                x2 = x1;
                x1 = cur;
                t += 1;
            }
        } else if eff_width <= 57 {
            let sh64: u32 = 64 - eff_width;
            let half64: i64 = 1i64 << (eff_width - 1);
            proof {
                assert(1i64 <= (1i64 << ((eff_width - 1) as u32))
                    && (1i64 << ((eff_width - 1) as u32)) <= 0x0100_0000_0000_0000i64) by (bit_vector)
                    requires 1 <= eff_width <= 57;
                assert(in_signed_width(0i64, eff_width)) by (bit_vector)
                    requires 1 <= eff_width <= 57;
            }
            let lo64: i64 = 0i64 - half64;
            let hi64: i64 = half64 - 1i64;
            let c1_64: i64 = coefs.c1 as i64;
            let c2_64: i64 = coefs.c2 as i64;
            while t < axis_len
                invariant
                    0 <= t <= axis_len,
                    axis_len >= 1,
                    inner == 1,
                    block == axis_len,
                    total == init_vals.len(),
                    valid@.len() == total,
                    vals@.len() == total,
                    base + block <= total,
                    1 <= eff_width <= 57,
                    sh64 == 64 - eff_width,
                    half64 == 1i64 << ((eff_width - 1) as u32),
                    lo64 == (0i64 - half64) as i64,
                    hi64 == (half64 - 1i64) as i64,
                    c1_64 == coefs.c1 as i64,
                    c2_64 == coefs.c2 as i64,
                    coefs.is_valid_q4(),
                    st0 == (Ar2State { x1: 0, x2: 0, coefs, width: eff_width }),
                    f_orig == extract_fiber_i64(init_vals, base as int, axis_len as nat, 1int, 0int),
                    f_val == extract_fiber_bool(valid@, base as int, axis_len as nat, 1int, 0int),
                    forall|k: int| 0 <= k < f_val.len() ==> f_val[k],
                    all_in_w ==> forall|idx: int| #![trigger init_vals[idx]]
                        base <= idx < base + block ==> in_signed_width(init_vals[idx], eff_width),
                    all_in_w ==> x1 == (if t == 0 { 0i64 } else { f_orig[t - 1] }),
                    all_in_w ==> x2 == (if t <= 1 { 0i64 } else { f_orig[t - 2] }),
                    all_in_w ==> (in_signed_width(x1, eff_width) && in_signed_width(x2, eff_width)),
                    forall|idx: int| #![trigger vals@[idx]]
                        0 <= idx < total && (idx < base || idx >= base + block) ==> vals@[idx] == init_vals[idx],
                    forall|idx: int| #![trigger vals@[idx]]
                        base + (t as int) <= idx < base + block ==> vals@[idx] == init_vals[idx],
                    all_in_w ==> forall|idx: int| #![trigger vals@[idx]]
                        base <= idx < base + (t as int) ==>
                            vals@[idx] == ar2_fiber_encode_spec(f_orig, f_val, st0, 0)[idx - base],
                decreases axis_len - t,
            {
                let idx = base + t;
                let cur = vals[idx];
                let v = ar2_fwd_lane_i64(x2, x1, cur, c1_64, c2_64, lo64, hi64, sh64);
                vals.set(idx, v);
                proof {
                    if all_in_w {
                        assert(cur == f_orig[t as int] && in_signed_width(cur, eff_width));
                        lemma_ar2_i64_step_equiv(x1, x2, cur, coefs, eff_width);
                        lemma_ar2_encode_all_valid_ind(f_orig, f_val, coefs, eff_width, t as int);
                    }
                }
                x2 = x1;
                x1 = cur;
                t += 1;
            }
        } else {
            while t < axis_len
                invariant
                    0 <= t <= axis_len,
                    axis_len >= 1,
                    inner == 1,
                    block == axis_len,
                    total == init_vals.len(),
                    valid@.len() == total,
                    vals@.len() == total,
                    base + block <= total,
                    1 <= eff_width <= 64,
                    coefs.is_valid_q4(),
                    st0 == (Ar2State { x1: 0, x2: 0, coefs, width: eff_width }),
                    f_orig == extract_fiber_i64(init_vals, base as int, axis_len as nat, 1int, 0int),
                    f_val == extract_fiber_bool(valid@, base as int, axis_len as nat, 1int, 0int),
                    forall|k: int| 0 <= k < f_val.len() ==> f_val[k],
                    all_in_w ==> forall|idx: int| #![trigger init_vals[idx]]
                        base <= idx < base + block ==> in_signed_width(init_vals[idx], eff_width),
                    all_in_w ==> x1 == (if t == 0 { 0i64 } else { f_orig[t - 1] }),
                    all_in_w ==> x2 == (if t <= 1 { 0i64 } else { f_orig[t - 2] }),
                    forall|idx: int| #![trigger vals@[idx]]
                        0 <= idx < total && (idx < base || idx >= base + block) ==> vals@[idx] == init_vals[idx],
                    forall|idx: int| #![trigger vals@[idx]]
                        base + (t as int) <= idx < base + block ==> vals@[idx] == init_vals[idx],
                    all_in_w ==> forall|idx: int| #![trigger vals@[idx]]
                        base <= idx < base + (t as int) ==>
                            vals@[idx] == ar2_fiber_encode_spec(f_orig, f_val, st0, 0)[idx - base],
                decreases axis_len - t,
            {
                let idx = base + t;
                #[cfg_attr(verus_only, verifier::truncate)]
                let sv = sign_extend(vals[idx] as u64, eff_width);
                let p = predict_ar2(x1, x2, coefs, eff_width);
                let v = wrap_sub(sv, p, eff_width);
                vals.set(idx, v);
                proof {
                    if all_in_w {
                        assert(in_signed_width(init_vals[idx as int], eff_width));
                        assert(sv == init_vals[idx as int]);
                        assert(sv == f_orig[t as int]);
                        lemma_ar2_encode_all_valid_ind(f_orig, f_val, coefs, eff_width, t as int);
                    }
                }
                x2 = x1;
                x1 = sv;
                t += 1;
            }
        }
        proof {
            if all_in_w {
                assert forall|idx: int| #![trigger vals@[idx]] base <= idx < base + block implies
                    vals@[idx] == ar2_fiber_encode_spec(
                        extract_fiber_i64(init_vals, base as int, axis_len as nat, 1int, idx_mod(idx - base, 1int)),
                        extract_fiber_bool(valid@, base as int, axis_len as nat, 1int, idx_mod(idx - base, 1int)),
                        st0,
                        0,
                    )[idx_div(idx - base, 1int)]
                by {
                    lemma_idx_div_mod_converse(idx - (base as int), 0int, 1int);
                };
            }
        }
        return;
    }
    if inner > 1 && block_all_valid {
        let mut t: usize = axis_len;
        while t > 0
            invariant
                0 <= t <= axis_len,
                axis_len >= 1,
                inner > 1,
                block == axis_len * inner,
                total == init_vals.len(),
                valid@.len() == total,
                vals@.len() == total,
                base + block <= total,
                1 <= eff_width <= 64,
                coefs.is_valid_q4(),
                st0 == (Ar2State { x1: 0, x2: 0, coefs, width: eff_width }),
                forall|k: int| base <= k < base + block ==> #[trigger] valid@[k],
                all_in_w ==> forall|idx: int| #![trigger init_vals[idx]]
                    base <= idx < base + block ==> in_signed_width(init_vals[idx], eff_width),
                forall|idx: int| #![trigger vals@[idx]]
                    0 <= idx < total && (idx < base || idx >= base + block) ==> vals@[idx] == init_vals[idx],
                forall|idx: int| #![trigger vals@[idx]]
                    base <= idx < base + (t as int) * (inner as int) ==> vals@[idx] == init_vals[idx],
                all_in_w ==> forall|idx: int| #![trigger vals@[idx]]
                    base + (t as int) * (inner as int) <= idx < base + block ==>
                        vals@[idx] == ar2_fiber_encode_spec(
                            extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                            extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                            st0,
                            0,
                        )[idx_div(idx - base, inner as int)],
            decreases t,
        {
            t -= 1;
            proof {
                assert(
                    (t as nat) * (inner as nat) + (inner as nat) == ((t + 1) as nat) * (inner as nat)
                    && ((t + 1) as nat) * (inner as nat) <= (block as nat)
                ) by (nonlinear_arith)
                    requires t < axis_len, inner > 1, block == axis_len * inner;
            }
            let row_t: usize = base + t * inner;
            if t >= 2 {
                proof {
                    assert(
                        (t as nat) * (inner as nat) >= 2 * (inner as nat)
                        && (t as nat) * (inner as nat) - (inner as nat) == ((t - 1) as nat) * (inner as nat)
                        && (t as nat) * (inner as nat) - 2 * (inner as nat) == ((t - 2) as nat) * (inner as nat)
                    ) by (nonlinear_arith)
                        requires 2 <= t < axis_len, inner > 1;
                }
                let row_m1: usize = row_t - inner;
                let row_m2: usize = row_m1 - inner;
                let ghost pre_row_vals = vals@;
                proof {
                    if all_in_w {
                        assert forall|c: int| 0 <= c < inner implies
                            in_signed_width(#[trigger] pre_row_vals[row_m1 + c], eff_width)
                            && in_signed_width(pre_row_vals[row_m2 + c], eff_width)
                            && in_signed_width(pre_row_vals[row_t + c], eff_width)
                        by {
                            assert(base <= row_m2 + c && row_m2 + c < row_t
                                && base <= row_m1 + c && row_m1 + c < row_t
                                && base <= row_t + c && row_t + c < base + block) by (nonlinear_arith)
                                requires 2 <= t < axis_len, inner > 1, 0 <= c < inner, block == axis_len * inner,
                                         row_t == base + t * inner, row_m1 == base + (t - 1) * inner, row_m2 == base + (t - 2) * inner;
                        };
                    }
                }
                ar2_fwd_row_fast(vals, row_m2, row_m1, row_t, inner, coefs, eff_width, Ghost(all_in_w));
                proof {
                    if all_in_w {
                        assert forall|idx: int| #![trigger vals@[idx]]
                            row_t <= idx < row_t + (inner as int) implies
                                vals@[idx] == ar2_fiber_encode_spec(
                                    extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                                    extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                                    st0,
                                    0,
                                )[idx_div(idx - base, inner as int)]
                        by {
                            let c = idx - (row_t as int);
                            let f_orig = extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, c);
                            let f_val = extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, c);
                            assert forall|k: int| 0 <= k < f_val.len() implies f_val[k] by {
                                let jk = (base as int) + k * (inner as int) + c;
                                assert(base <= jk < base + block) by (nonlinear_arith)
                                    requires 0 <= k < axis_len, 0 <= c < inner, block == axis_len * inner,
                                             jk == (base as int) + k * (inner as int) + c;
                            };
                            assert(base <= row_m2 + c && row_m2 + c < row_t && base <= row_m1 + c && row_m1 + c < row_t) by (nonlinear_arith)
                                requires 2 <= t, inner > 1, 0 <= c < inner,
                                         row_t == base + t * inner, row_m1 == base + (t - 1) * inner, row_m2 == base + (t - 2) * inner;
                            lemma_idx_div_mod_converse(t as int, c, inner as int);
                            lemma_ar2_encode_all_valid_ind(f_orig, f_val, coefs, eff_width, t as int);
                            assert(vals@[row_t + c] == wrap_sub_spec(
                                pre_row_vals[row_t + c],
                                predict_ar2_spec(pre_row_vals[row_m1 + c], pre_row_vals[row_m2 + c], coefs, eff_width),
                                eff_width,
                            ));
                        };
                    }
                }
            } else if t == 1 {
                let row_m1: usize = base;
                let mut i: usize = 0;
                while i < inner
                    invariant
                        0 <= i <= inner,
                        t == 1,
                        row_m1 == base,
                        row_t == base + inner,
                        axis_len >= 2,
                        inner > 1,
                        block == axis_len * inner,
                        total == init_vals.len(),
                        valid@.len() == total,
                        vals@.len() == total,
                        base + block <= total,
                        row_t + inner <= base + block,
                        1 <= eff_width <= 64,
                        coefs.is_valid_q4(),
                        st0 == (Ar2State { x1: 0, x2: 0, coefs, width: eff_width }),
                        forall|k: int| base <= k < base + block ==> #[trigger] valid@[k],
                        all_in_w ==> forall|idx: int| #![trigger init_vals[idx]]
                            base <= idx < base + block ==> in_signed_width(init_vals[idx], eff_width),
                        forall|idx: int| #![trigger vals@[idx]]
                            0 <= idx < total && (idx < base || idx >= base + block) ==> vals@[idx] == init_vals[idx],
                        forall|idx: int| #![trigger vals@[idx]]
                            base <= idx < row_t ==> vals@[idx] == init_vals[idx],
                        forall|idx: int| #![trigger vals@[idx]]
                            row_t + (i as int) <= idx < row_t + (inner as int) ==> vals@[idx] == init_vals[idx],
                        all_in_w ==> forall|idx: int| #![trigger vals@[idx]]
                            (row_t <= idx < row_t + (i as int) || row_t + (inner as int) <= idx < base + block) ==>
                                vals@[idx] == ar2_fiber_encode_spec(
                                    extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                                    extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                                    st0,
                                    0,
                                )[idx_div(idx - base, inner as int)],
                    decreases inner - i,
                {
                    let idx = row_t + i;
                    let x1 = vals[row_m1 + i];
                    #[cfg_attr(verus_only, verifier::truncate)]
                    let sv = sign_extend(vals[idx] as u64, eff_width);
                    let p = predict_ar2(x1, 0, coefs, eff_width);
                    let v = wrap_sub(sv, p, eff_width);
                    vals.set(idx, v);
                    proof {
                        if all_in_w {
                            let f_orig = extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, i as int);
                            let f_val = extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, i as int);
                            assert forall|k: int| 0 <= k < f_val.len() implies f_val[k] by {
                                let jk = (base as int) + k * (inner as int) + (i as int);
                                assert(base <= jk < base + block) by (nonlinear_arith)
                                    requires 0 <= k < axis_len, 0 <= i < inner, block == axis_len * inner,
                                             jk == (base as int) + k * (inner as int) + (i as int);
                            };
                            assert(sv == f_orig[1]);
                            lemma_idx_div_mod_converse(1, i as int, inner as int);
                            lemma_ar2_encode_all_valid_ind(f_orig, f_val, coefs, eff_width, 1);
                        }
                    }
                    i += 1;
                }
            } else {
                proof {
                    assert(row_t == base) by (nonlinear_arith)
                        requires t == 0, row_t == base + t * inner;
                }
                let mut i: usize = 0;
                while i < inner
                    invariant
                        0 <= i <= inner,
                        t == 0,
                        row_t == base,
                        axis_len >= 1,
                        inner > 1,
                        block == axis_len * inner,
                        total == init_vals.len(),
                        valid@.len() == total,
                        vals@.len() == total,
                        base + block <= total,
                        row_t + inner <= base + block,
                        1 <= eff_width <= 64,
                        coefs.is_valid_q4(),
                        st0 == (Ar2State { x1: 0, x2: 0, coefs, width: eff_width }),
                        forall|k: int| base <= k < base + block ==> #[trigger] valid@[k],
                        all_in_w ==> forall|idx: int| #![trigger init_vals[idx]]
                            base <= idx < base + block ==> in_signed_width(init_vals[idx], eff_width),
                        forall|idx: int| #![trigger vals@[idx]]
                            0 <= idx < total && (idx < base || idx >= base + block) ==> vals@[idx] == init_vals[idx],
                        forall|idx: int| #![trigger vals@[idx]]
                            row_t + (i as int) <= idx < row_t + (inner as int) ==> vals@[idx] == init_vals[idx],
                        all_in_w ==> forall|idx: int| #![trigger vals@[idx]]
                            (row_t <= idx < row_t + (i as int) || row_t + (inner as int) <= idx < base + block) ==>
                                vals@[idx] == ar2_fiber_encode_spec(
                                    extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                                    extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                                    st0,
                                    0,
                                )[idx_div(idx - base, inner as int)],
                    decreases inner - i,
                {
                    let idx = row_t + i;
                    #[cfg_attr(verus_only, verifier::truncate)]
                    let sv = sign_extend(vals[idx] as u64, eff_width);
                    let p = predict_ar2(0, 0, coefs, eff_width);
                    let v = wrap_sub(sv, p, eff_width);
                    vals.set(idx, v);
                    proof {
                        if all_in_w {
                            let f_orig = extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, i as int);
                            let f_val = extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, i as int);
                            assert forall|k: int| 0 <= k < f_val.len() implies f_val[k] by {
                                let jk = (base as int) + k * (inner as int) + (i as int);
                                assert(base <= jk < base + block) by (nonlinear_arith)
                                    requires 0 <= k < axis_len, 0 <= i < inner, block == axis_len * inner,
                                             jk == (base as int) + k * (inner as int) + (i as int);
                            };
                            assert(sv == f_orig[0]);
                            lemma_idx_div_mod_converse(0, i as int, inner as int);
                            lemma_ar2_encode_all_valid_ind(f_orig, f_val, coefs, eff_width, 0);
                        }
                    }
                    i += 1;
                }
            }
            proof {
                assert(((t + 1) as int) * (inner as int) == (t as int) * (inner as int) + (inner as int))
                    by (nonlinear_arith);
            }
        }
        return;
    }
    let mut i: usize = 0;
    while i < inner
        invariant
            0 <= i <= inner,
            axis_len >= 1,
            inner >= 1,
            block == axis_len * inner,
            total == init_vals.len(),
            valid@.len() == total,
            vals@.len() == total,
            base + block <= total,
            1 <= eff_width <= 64,
            coefs.is_valid_q4(),
            st0 == (Ar2State { x1: 0, x2: 0, coefs, width: eff_width }),
            all_in_w ==> forall|idx: int| #![trigger init_vals[idx]]
                base <= idx < base + block && valid@[idx] ==> in_signed_width(init_vals[idx], eff_width),
            forall|idx: int| #![trigger vals@[idx]]
                0 <= idx < total && (idx < base || idx >= base + block || idx_mod(idx - base, inner as int) >= i as int) ==>
                    vals@[idx] == init_vals[idx],
            all_in_w ==> forall|idx: int| #![trigger vals@[idx]]
                base <= idx < base + block && 0 <= idx_mod(idx - base, inner as int) < i as int ==>
                    vals@[idx] == ar2_fiber_encode_spec(
                        extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                        extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                        st0,
                        0,
                    )[idx_div(idx - base, inner as int)],
        decreases inner - i,
    {
        let ghost pre_vals = vals@;
        proof {
            assert forall|k: int| 0 <= k < axis_len implies
                extract_fiber_i64(pre_vals, base as int, axis_len as nat, inner as int, i as int)[k]
                    == extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, i as int)[k]
            by {
                let idx_k = (base as int) + k * (inner as int) + (i as int);
                assert(base <= idx_k < base + block) by (nonlinear_arith)
                    requires 0 <= k < axis_len, 0 <= i < inner, block == axis_len * inner, idx_k == (base as int) + k * (inner as int) + (i as int);
                lemma_idx_div_mod_converse(k, i as int, inner as int);
                assert(pre_vals[idx_k] == init_vals[idx_k]);
            };
            assert(extract_fiber_i64(pre_vals, base as int, axis_len as nat, inner as int, i as int)
                =~= extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, i as int));
            if all_in_w {
                assert forall|k: int|
                    #![trigger valid@[base + k * (inner as int) + (i as int)]]
                    #![trigger vals@[base + k * (inner as int) + (i as int)]]
                    0 <= k < axis_len && valid@[base + k * (inner as int) + (i as int)]
                implies in_signed_width(vals@[base + k * (inner as int) + (i as int)], eff_width) by {
                    let idx_k = (base as int) + k * (inner as int) + (i as int);
                    assert(base <= idx_k < base + block) by (nonlinear_arith)
                        requires 0 <= k < axis_len, 0 <= i < inner, block == axis_len * inner, idx_k == (base as int) + k * (inner as int) + (i as int);
                    lemma_idx_div_mod_converse(k, i as int, inner as int);
                    assert(vals@[idx_k] == init_vals[idx_k]);
                    assert(in_signed_width(init_vals[idx_k], eff_width));
                };
            }
        }
        ar2_forward_one_fiber(vals, valid, base, axis_len, inner, block, i, coefs, eff_width, Ghost(all_in_w));
        proof {
            if all_in_w {
                assert forall|idx: int| #![trigger vals@[idx]]
                    base <= idx < base + block && 0 <= idx_mod(idx - base, inner as int) < (i + 1) as int implies
                    vals@[idx] == ar2_fiber_encode_spec(
                        extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                        extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                        st0,
                        0,
                    )[idx_div(idx - base, inner as int)]
                by {
                    lemma_idx_div_mod_props(idx - (base as int), axis_len as int, inner as int);
                    if idx_mod(idx - base, inner as int) == i as int {
                        let k = idx_div(idx - base, inner as int);
                        assert(idx == (base as int) + k * (inner as int) + (i as int));
                        assert(vals@[idx] == vals@[base + k * (inner as int) + (i as int)]);
                    }
                };
            }
        }
        i += 1;
    }
    proof {
        if all_in_w {
            assert forall|idx: int| #![trigger vals@[idx]] base <= idx < base + block implies
                vals@[idx] == ar2_fiber_encode_spec(
                    extract_fiber_i64(init_vals, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                    extract_fiber_bool(valid@, base as int, axis_len as nat, inner as int, idx_mod(idx - base, inner as int)),
                    st0,
                    0,
                )[idx_div(idx - base, inner as int)]
            by {
                lemma_idx_div_mod_props(idx - (base as int), axis_len as int, inner as int);
            };
        }
    }
}

pub(crate) fn apply_ar2_forward_layer(
    layer: &mut Layer,
    eff_shape: &[usize],
    p: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
)
    requires
        p < eff_shape@.len(),
        old(layer).vals@.len() == old(layer).valid@.len(),
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
    ensures
        final(layer).vals@.len() == old(layer).vals@.len(),
        final(layer).valid@ == old(layer).valid@,
        final(layer).start_axis == old(layer).start_axis,
        (forall|idx: int| #![trigger old(layer).vals@[idx]]
            0 <= idx < old(layer).vals@.len() && old(layer).valid@[idx] ==>
                in_signed_width(old(layer).vals@[idx], eff_width))
            ==> (
                final(layer).vals@ =~= ar2_layer_exec_forward_spec(
                    old(layer).vals@, old(layer).valid@, eff_shape@, p as int, coefs, eff_width,
                )
                && forall|idx: int| #![trigger final(layer).vals@[idx]]
                    0 <= idx < final(layer).vals@.len() && final(layer).valid@[idx] ==>
                        in_signed_width(final(layer).vals@[idx], eff_width)
            ),
{
    if coefs.is_zero() {
        return;
    }
    let axis_len = eff_shape[p];
    let inner = match shape_product_checked(&eff_shape[p + 1..]) {
        Ok(v) => v,
        Err(_) => return,
    };
    if axis_len == 0 || inner == 0 || axis_len > usize::MAX / inner {
        proof {
            if inner > 0 && axis_len > usize::MAX / inner {
                assert((axis_len as nat) * (inner as nat) > usize::MAX as nat) by (nonlinear_arith)
                    requires inner >= 1, axis_len > usize::MAX / inner;
            }
        }
        return;
    }
    proof {
        assert(1 <= (axis_len as nat) * (inner as nat) <= usize::MAX as nat) by (nonlinear_arith)
            requires axis_len >= 1, inner >= 1, axis_len <= usize::MAX / inner;
        assert(ar2_exec_active_spec(eff_shape@, p as int, coefs));
    }
    let block: usize = axis_len * inner;
    let total = layer.vals.len();
    let outer = total / block;
    let all_true_from = find_all_true_from(layer.valid.as_slice());
    let ghost orig_vals = layer.vals@;
    let ghost all_in_w = forall|idx: int| #![trigger orig_vals[idx]]
        0 <= idx < orig_vals.len() && layer.valid@[idx] ==> in_signed_width(orig_vals[idx], eff_width);
    let ghost target = ar2_layer_forward_spec(orig_vals, layer.valid@, axis_len as nat, inner as nat, coefs, eff_width);

    let mut o: usize = 0;
    while o < outer
        invariant
            0 <= o <= outer,
            outer == total / block,
            outer as int == (total as int) / (block as int),
            axis_len >= 1,
            inner >= 1,
            block == axis_len * inner,
            block > 0,
            total == orig_vals.len(),
            all_true_from <= total,
            forall|j: int| all_true_from <= j < total ==> #[trigger] layer.valid@[j],
            layer.vals@.len() == total,
            layer.valid@.len() == total,
            layer.valid@ == old(layer).valid@,
            layer.start_axis == old(layer).start_axis,
            1 <= eff_width <= 64,
            coefs.is_valid_q4(),
            !(coefs.c1 == 0 && coefs.c2 == 0),
            all_in_w == (forall|idx: int| #![trigger orig_vals[idx]]
                0 <= idx < orig_vals.len() && layer.valid@[idx] ==> in_signed_width(orig_vals[idx], eff_width)),
            target == ar2_layer_forward_spec(orig_vals, layer.valid@, axis_len as nat, inner as nat, coefs, eff_width),
            all_in_w ==> forall|idx: int| #![trigger layer.vals@[idx]]
                0 <= idx < (o as int) * (block as int) ==> layer.vals@[idx] == target[idx],
            forall|idx: int| #![trigger layer.vals@[idx]]
                (o as int) * (block as int) <= idx < total ==> layer.vals@[idx] == orig_vals[idx],
        decreases outer - o,
    {
        proof {
            assert((o as nat) * (block as nat) + (block as nat) <= (total as nat)) by (nonlinear_arith)
                requires o < outer, outer == total / block, block > 0;
        }
        let base: usize = o * block;
        let ghost pre_vals = layer.vals@;
        proof {
            if all_in_w {
                assert forall|idx: int| #![trigger pre_vals[idx]]
                    base <= idx < base + block && layer.valid@[idx] implies in_signed_width(pre_vals[idx], eff_width)
                by {
                    assert((o as int) * (block as int) <= idx < total) by (nonlinear_arith)
                        requires base == o * block, base <= idx < base + block, base + block <= total;
                    assert(pre_vals[idx] == orig_vals[idx]);
                };
            }
        }
        ar2_forward_one_block(
            &mut layer.vals, layer.valid.as_slice(), base, axis_len, inner, block, coefs, eff_width, base >= all_true_from, Ghost(all_in_w),
        );
        proof {
            if all_in_w {
                reveal(ar2_layer_forward_spec);
                assert forall|idx: int| #![trigger layer.vals@[idx]]
                    0 <= idx < ((o + 1) as int) * (block as int) implies layer.vals@[idx] == target[idx]
                by {
                    if idx >= (o as int) * (block as int) {
                        let rem = idx - (o as int) * (block as int);
                        assert(0 <= rem < block && base as int == (o as int) * (block as int)
                            && (base + block) as int == ((o + 1) as int) * (block as int)
                            && (o as int) < (total as int) / (block as int)) by (nonlinear_arith)
                            requires (o as int) * (block as int) <= idx < ((o + 1) as int) * (block as int),
                                     rem == idx - (o as int) * (block as int),
                                     base == o * block, o < outer, outer as int == (total as int) / (block as int), block >= 1;
                        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                            idx, block as int, o as int, rem,
                        );
                        lemma_idx_div_mod_props(rem, axis_len as int, inner as int);
                        reveal(idx_div);
                        reveal(idx_mod);
                        let ii = rem % (inner as int);
                        assert(extract_fiber_i64(pre_vals, base as int, axis_len as nat, inner as int, ii)
                            =~= extract_fiber_i64(orig_vals, base as int, axis_len as nat, inner as int, ii)) by {
                            assert forall|k: int| 0 <= k < axis_len implies
                                #[trigger] pre_vals[(base as int) + k * (inner as int) + ii]
                                    == orig_vals[(base as int) + k * (inner as int) + ii]
                            by {
                                assert((o as int) * (block as int) <= (base as int) + k * (inner as int) + ii < total) by (nonlinear_arith)
                                    requires 0 <= k < axis_len, 0 <= ii < inner, block == axis_len * inner,
                                             base == o * block, (base + block) <= total;
                            };
                        };
                    }
                };
            }
            assert(((o + 1) as int) * (block as int) == (base + block) as int) by (nonlinear_arith)
                requires base == o * block, block >= 1;
        }
        o += 1;
    }
    proof {
        if all_in_w {
            reveal(ar2_layer_forward_spec);
            assert forall|idx: int| 0 <= idx < total implies layer.vals@[idx] == target[idx] by {
                if idx >= (outer as int) * (block as int) {
                    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(idx, block as int);
                    let q = idx / (block as int);
                    let r = idx % (block as int);
                    assert(q >= outer as int) by (nonlinear_arith)
                        requires idx >= (outer as int) * (block as int),
                                 idx == (block as int) * q + r, 0 <= r < block, block >= 1;
                }
            };
            assert(layer.vals@ =~= target);
            assert(ar2_layer_exec_forward_spec(orig_vals, layer.valid@, eff_shape@, p as int, coefs, eff_width) == target);
            lemma_ar2_exec_roundtrip(orig_vals, layer.valid@, eff_shape@, p as int, coefs, eff_width);
        }
    }
}

// =========================================================================
// 3. Anchor + Delta + AR(2) Peel (`derive_peel_masks`, `peel_undiff_forward`, `peel_undiff_inverse`)
// =========================================================================

fn find_first_valid_in_fiber(
    valid: &[bool],
    axis_len: usize,
    tail_len: usize,
    i: usize,
) -> (res: Option<usize>)
    requires
        axis_len >= 1,
        tail_len >= 1,
        i < tail_len,
        valid@.len() == (axis_len as nat) * (tail_len as nat),
    ensures
        match res {
            Some(t0) => {
                t0 < axis_len
                && first_valid_from(extract_fiber_bool(valid@, 0, axis_len as nat, tail_len as int, i as int), 0)
                    == Some(t0 as int)
            }
            None => {
                first_valid_from(extract_fiber_bool(valid@, 0, axis_len as nat, tail_len as int, i as int), 0)
                    .is_none()
            }
        },
{
    let vlen = valid.len();
    let ghost fv = extract_fiber_bool(valid@, 0, axis_len as nat, tail_len as int, i as int);
    let mut t: usize = 0;
    while t < axis_len
        invariant
            0 <= t <= axis_len,
            axis_len >= 1,
            tail_len >= 1,
            i < tail_len,
            vlen == valid@.len(),
            (vlen as nat) == (axis_len as nat) * (tail_len as nat),
            fv =~= extract_fiber_bool(valid@, 0, axis_len as nat, tail_len as int, i as int),
            first_valid_from(fv, 0) == first_valid_from(fv, t as int),
        decreases axis_len - t,
    {
        proof {
            assert((t as nat) * (tail_len as nat) + (i as nat) < (vlen as nat)
                && (t as nat) * (tail_len as nat) <= (vlen as nat)) by (nonlinear_arith)
                requires t < axis_len, i < tail_len, (vlen as nat) == (axis_len as nat) * (tail_len as nat);
            assert(fv[t as int] == valid@[(t as int) * (tail_len as int) + (i as int)]);
        }
        if valid[t * tail_len + i] {
            return Some(t);
        }
        t += 1;
    }
    None
}

/// Verified validity-mask peeler shared by `decode_subchunk_lp_body` Stage 1 and `peel_undiff_forward`.
pub(crate) fn derive_peel_masks(
    u_valid: &[bool],
    axis_len: usize,
    tail_len: usize,
) -> (res: (Vec<bool>, Vec<bool>))
    requires
        axis_len > 0,
        tail_len > 0,
        axis_len <= usize::MAX / tail_len,
        u_valid@.len() == (axis_len as nat) * (tail_len as nat),
    ensures
        res.0@.len() == tail_len,
        res.1@.len() == axis_len * tail_len,
        (res.0@, res.1@) == peel_validity_masks_spec(u_valid@, axis_len as nat, tail_len as nat),
{
    proof {
        assert((axis_len as nat) * (tail_len as nat) <= usize::MAX as nat) by (nonlinear_arith)
            requires tail_len > 0, axis_len <= usize::MAX / tail_len;
    }
    let body_len: usize = axis_len * tail_len;
    proof {
        assert(tail_len <= body_len) by (nonlinear_arith)
            requires axis_len >= 1, body_len == axis_len * tail_len;
    }
    if check_all_valid_range(u_valid, 0, body_len) {
        let next_valid = make_bool_vec(tail_len, true);
        let mut body_valid = make_bool_vec(body_len, true);
        let mut j: usize = 0;
        while j < tail_len
            invariant
                0 <= j <= tail_len,
                tail_len <= body_len,
                body_valid@.len() == body_len,
                forall|k: int| 0 <= k < j ==> !body_valid@[k],
                forall|k: int| j <= k < body_len ==> body_valid@[k],
            decreases tail_len - j,
        {
            body_valid.set(j, false);
            j += 1;
        }
        proof {
            reveal(peel_validity_masks_spec);
            let (exp_nv, exp_bv) = peel_validity_masks_spec(u_valid@, axis_len as nat, tail_len as nat);
            assert forall|col: int| 0 <= col < tail_len implies next_valid@[col] == exp_nv[col] by {
                let fv = extract_fiber_bool(u_valid@, 0, axis_len as nat, tail_len as int, col);
                assert(fv[0] == u_valid@[col]);
                assert(first_valid_from(fv, 0) == Some(0int));
            };
            assert(next_valid@ =~= exp_nv);
            assert forall|idx: int| 0 <= idx < body_len implies body_valid@[idx] == exp_bv[idx] by {
                lemma_idx_div_mod_props(idx, axis_len as int, tail_len as int);
                reveal(idx_div);
                reveal(idx_mod);
                let col = idx % (tail_len as int);
                let fv = extract_fiber_bool(u_valid@, 0, axis_len as nat, tail_len as int, col);
                assert(fv[0] == u_valid@[col]);
                assert(first_valid_from(fv, 0) == Some(0int));
                assert((idx / (tail_len as int) > 0) <==> (idx >= tail_len as int)) by (nonlinear_arith)
                    requires tail_len >= 1, 0 <= idx < body_len;
            };
            assert(body_valid@ =~= exp_bv);
        }
        return (next_valid, body_valid);
    }
    let mut next_valid = make_bool_vec(tail_len, false);
    let mut body_valid = make_bool_vec(body_len, false);

    let mut i: usize = 0;
    while i < tail_len
        invariant
            0 <= i <= tail_len,
            axis_len >= 1,
            tail_len >= 1,
            body_len == axis_len * tail_len,
            u_valid@.len() == body_len,
            next_valid@.len() == tail_len,
            body_valid@.len() == body_len,
            forall|col: int| #![trigger next_valid@[col]] i <= col < tail_len ==> !next_valid@[col],
            forall|col: int| #![trigger next_valid@[col]] 0 <= col < i ==>
                next_valid@[col] == first_valid_from(
                    extract_fiber_bool(u_valid@, 0, axis_len as nat, tail_len as int, col), 0,
                ).is_some(),
            forall|idx: int| #![trigger body_valid@[idx]]
                0 <= idx < body_len && idx_mod(idx, tail_len as int) >= i as int ==> !body_valid@[idx],
            forall|idx: int| #![trigger body_valid@[idx]]
                0 <= idx < body_len && 0 <= idx_mod(idx, tail_len as int) < i as int ==> (
                    body_valid@[idx] == match first_valid_from(
                        extract_fiber_bool(u_valid@, 0, axis_len as nat, tail_len as int, idx_mod(idx, tail_len as int)),
                        0,
                    ) {
                        Some(t0) => idx_div(idx, tail_len as int) > t0 && u_valid@[idx],
                        None => false,
                    }
                ),
        decreases tail_len - i,
    {
        let first_t = find_first_valid_in_fiber(u_valid, axis_len, tail_len, i);
        if let Some(t0) = first_t {
            next_valid.set(i, true);
            let mut t2: usize = t0 + 1;
            while t2 < axis_len
                invariant
                    t0 < axis_len,
                    t0 + 1 <= t2 <= axis_len,
                    i < tail_len,
                    axis_len >= 1,
                    tail_len >= 1,
                    body_len == axis_len * tail_len,
                    u_valid@.len() == body_len,
                    body_valid@.len() == body_len,
                    first_valid_from(
                        extract_fiber_bool(u_valid@, 0, axis_len as nat, tail_len as int, i as int), 0,
                    ) == Some(t0 as int),
                    forall|idx: int| #![trigger body_valid@[idx]]
                        0 <= idx < body_len && idx_mod(idx, tail_len as int) > i as int ==> !body_valid@[idx],
                    forall|idx: int| #![trigger body_valid@[idx]]
                        0 <= idx < body_len && idx_mod(idx, tail_len as int) == i as int && idx_div(idx, tail_len as int) >= t2 as int ==>
                            !body_valid@[idx],
                    forall|idx: int| #![trigger body_valid@[idx]]
                        0 <= idx < body_len && idx_mod(idx, tail_len as int) == i as int && idx_div(idx, tail_len as int) < t2 as int ==>
                            body_valid@[idx] == (idx_div(idx, tail_len as int) > t0 as int && u_valid@[idx]),
                    forall|idx: int| #![trigger body_valid@[idx]]
                        0 <= idx < body_len && 0 <= idx_mod(idx, tail_len as int) < i as int ==> (
                            body_valid@[idx] == match first_valid_from(
                                extract_fiber_bool(u_valid@, 0, axis_len as nat, tail_len as int, idx_mod(idx, tail_len as int)),
                                0,
                            ) {
                                Some(tf) => idx_div(idx, tail_len as int) > tf && u_valid@[idx],
                                None => false,
                            }
                        ),
                decreases axis_len - t2,
            {
                proof {
                    assert((t2 as nat) * (tail_len as nat) + (i as nat) < (axis_len as nat) * (tail_len as nat)) by (nonlinear_arith)
                        requires t2 < axis_len, i < tail_len;
                }
                let idx = t2 * tail_len + i;
                let ghost pre_bv = body_valid@;
                proof {
                    lemma_idx_div_mod_converse(t2 as int, i as int, tail_len as int);
                }
                if u_valid[idx] {
                    body_valid.set(idx, true);
                }
                proof {
                    assert forall|j: int| #![trigger body_valid@[j]]
                        0 <= j < body_len && idx_mod(j, tail_len as int) == i as int && idx_div(j, tail_len as int) < (t2 + 1) as int
                    implies body_valid@[j] == (idx_div(j, tail_len as int) > t0 as int && u_valid@[j]) by {
                        lemma_idx_div_mod_props(j, axis_len as int, tail_len as int);
                        if idx_div(j, tail_len as int) == t2 as int {
                            assert(j == idx as int);
                        } else {
                            assert(j != idx as int);
                            assert(body_valid@[j] == pre_bv[j]);
                        }
                    };
                }
                t2 += 1;
            }
            proof {
                assert forall|j: int| #![trigger body_valid@[j]]
                    0 <= j < body_len && idx_mod(j, tail_len as int) == i as int
                implies body_valid@[j] == (idx_div(j, tail_len as int) > t0 as int && u_valid@[j]) by {
                    lemma_idx_div_mod_props(j, axis_len as int, tail_len as int);
                };
            }
        } else {
            proof {
                assert(!next_valid@[i as int]);
            }
        }
        i += 1;
    }
    proof {
        reveal(peel_validity_masks_spec);
        let (exp_nv, exp_bv) = peel_validity_masks_spec(u_valid@, axis_len as nat, tail_len as nat);
        assert(next_valid@ =~= exp_nv);
        assert forall|idx: int| 0 <= idx < body_len implies body_valid@[idx] == exp_bv[idx] by {
            lemma_idx_div_mod_props(idx, axis_len as int, tail_len as int);
            reveal(idx_div);
            reveal(idx_mod);
        };
        assert(body_valid@ =~= exp_bv);
    }
    (next_valid, body_valid)
}

#[allow(clippy::too_many_arguments)]
fn peel_forward_one_fiber(
    undiff: &Layer,
    next_vals: &mut Vec<i64>,
    next_valid: &mut Vec<bool>,
    body_vals: &mut Vec<i64>,
    body_valid: &mut Vec<bool>,
    axis_len: usize,
    tail_len: usize,
    body_len: usize,
    i: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
    Ghost(all_in_w): Ghost<bool>,
)
    requires
        axis_len >= 1,
        tail_len >= 1,
        body_len == axis_len * tail_len,
        i < tail_len,
        undiff.vals@.len() == body_len,
        undiff.valid@.len() == body_len,
        old(next_vals)@.len() == tail_len,
        old(next_valid)@.len() == tail_len,
        !old(next_valid)@[i as int],
        old(next_vals)@[i as int] == 0i64,
        old(body_vals)@.len() == body_len,
        old(body_valid)@.len() == body_len,
        forall|idx: int| #![trigger old(body_vals)@[idx]] #![trigger old(body_valid)@[idx]]
            0 <= idx < body_len && idx_mod(idx, tail_len as int) == i as int ==>
                old(body_vals)@[idx] == 0i64 && !old(body_valid)@[idx],
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
        all_in_w ==> forall|k: int| #![trigger undiff.valid@[k * (tail_len as int) + (i as int)]]
            #![trigger undiff.vals@[k * (tail_len as int) + (i as int)]]
            0 <= k < axis_len && undiff.valid@[k * (tail_len as int) + (i as int)] ==>
                in_signed_width(undiff.vals@[k * (tail_len as int) + (i as int)], eff_width),
    ensures
        final(next_vals)@.len() == tail_len,
        final(next_valid)@.len() == tail_len,
        final(body_vals)@.len() == body_len,
        final(body_valid)@.len() == body_len,
        forall|col: int| #![trigger final(next_vals)@[col]] #![trigger final(next_valid)@[col]]
            0 <= col < tail_len && col != i as int ==> (
                final(next_vals)@[col] == old(next_vals)@[col]
                && final(next_valid)@[col] == old(next_valid)@[col]
            ),
        forall|idx: int| #![trigger final(body_vals)@[idx]] #![trigger final(body_valid)@[idx]]
            0 <= idx < body_len && idx_mod(idx, tail_len as int) != i as int ==> (
                final(body_vals)@[idx] == old(body_vals)@[idx]
                && final(body_valid)@[idx] == old(body_valid)@[idx]
            ),
        ({
            let fv = extract_fiber_bool(undiff.valid@, 0, axis_len as nat, tail_len as int, i as int);
            let fx = extract_fiber_i64(undiff.vals@, 0, axis_len as nat, tail_len as int, i as int);
            final(next_valid)@[i as int] == first_valid_from(fv, 0).is_some()
                && final(next_vals)@[i as int] == match first_valid_from(fv, 0) {
                    Some(t0) => undiff.vals@[t0 * (tail_len as int) + (i as int)],
                    None => 0i64,
                }
                && (forall|idx: int| #![trigger final(body_valid)@[idx]]
                    0 <= idx < body_len && idx_mod(idx, tail_len as int) == i as int ==>
                        final(body_valid)@[idx] == match first_valid_from(fv, 0) {
                            Some(t0) => idx_div(idx, tail_len as int) > t0 && undiff.valid@[idx],
                            None => false,
                        })
                && (all_in_w ==> forall|idx: int| #![trigger final(body_vals)@[idx]]
                    0 <= idx < body_len && idx_mod(idx, tail_len as int) == i as int ==>
                        final(body_vals)@[idx] == match first_valid_from(fv, 0) {
                            Some(t0) => {
                                let t = idx_div(idx, tail_len as int);
                                if t > t0 && undiff.valid@[idx] {
                                    let st0 = DeltaAr2State {
                                        level: fx[t0],
                                        d1: 0,
                                        d2: 0,
                                        gap: false,
                                        coefs,
                                        width: eff_width,
                                    };
                                    delta_ar2_fiber_encode_spec(fx, fv, st0, t0 + 1)[t - (t0 + 1)]
                                } else {
                                    0i64
                                }
                            }
                            None => 0i64,
                        })
        }),
{
    let ghost fv = extract_fiber_bool(undiff.valid@, 0, axis_len as nat, tail_len as int, i as int);
    let ghost fx = extract_fiber_i64(undiff.vals@, 0, axis_len as nat, tail_len as int, i as int);
    let first_t = find_first_valid_in_fiber(undiff.valid.as_slice(), axis_len, tail_len, i);
    if let Some(t0) = first_t {
        proof {
            assert((t0 as nat) * (tail_len as nat) + (i as nat) < (axis_len as nat) * (tail_len as nat)) by (nonlinear_arith)
                requires t0 < axis_len, i < tail_len;
        }
        let anchor = undiff.vals[t0 * tail_len + i];
        next_vals.set(i, anchor);
        next_valid.set(i, true);
        let ghost st0 = DeltaAr2State {
            level: fx[t0 as int],
            d1: 0,
            d2: 0,
            gap: false,
            coefs,
            width: eff_width,
        };
        let ghost enc_tail = delta_ar2_fiber_encode_spec(fx, fv, st0, (t0 + 1) as int);
        proof {
            lemma_delta_ar2_encode_len(fx, fv, st0, (t0 + 1) as int);
            assert(enc_tail.subrange(0, (axis_len - (t0 + 1)) as int) =~= enc_tail);
        }

        let mut st = DeltaAr2State::new(anchor, coefs, eff_width);
        let mut t2: usize = t0 + 1;
        while t2 < axis_len
            invariant
                t0 < axis_len,
                t0 + 1 <= t2 <= axis_len,
                i < tail_len,
                axis_len >= 1,
                tail_len >= 1,
                body_len == axis_len * tail_len,
                undiff.vals@.len() == body_len,
                undiff.valid@.len() == body_len,
                body_vals@.len() == body_len,
                body_valid@.len() == body_len,
                st.wf(),
                st.width == eff_width,
                fv =~= extract_fiber_bool(undiff.valid@, 0, axis_len as nat, tail_len as int, i as int),
                fx =~= extract_fiber_i64(undiff.vals@, 0, axis_len as nat, tail_len as int, i as int),
                first_valid_from(fv, 0) == Some(t0 as int),
                enc_tail == delta_ar2_fiber_encode_spec(fx, fv, st0, (t0 + 1) as int),
                enc_tail.len() == axis_len - (t0 + 1),
                all_in_w ==> forall|k: int| 0 <= k < axis_len && #[trigger] fv[k] ==> in_signed_width(fx[k], eff_width),
                all_in_w ==> delta_ar2_fiber_encode_spec(fx, fv, st, t2 as int)
                    =~= enc_tail.subrange((t2 - (t0 + 1)) as int, (axis_len - (t0 + 1)) as int),
                forall|idx: int| #![trigger body_vals@[idx]] #![trigger body_valid@[idx]]
                    0 <= idx < body_len && idx_mod(idx, tail_len as int) != i as int ==> (
                        body_vals@[idx] == old(body_vals)@[idx]
                        && body_valid@[idx] == old(body_valid)@[idx]
                    ),
                forall|idx: int| #![trigger body_vals@[idx]] #![trigger body_valid@[idx]]
                    0 <= idx < body_len && idx_mod(idx, tail_len as int) == i as int && idx_div(idx, tail_len as int) >= t2 as int ==>
                        body_vals@[idx] == 0i64 && !body_valid@[idx],
                forall|idx: int| #![trigger body_valid@[idx]]
                    0 <= idx < body_len && idx_mod(idx, tail_len as int) == i as int && idx_div(idx, tail_len as int) < t2 as int ==>
                        body_valid@[idx] == (idx_div(idx, tail_len as int) > t0 as int && undiff.valid@[idx]),
                all_in_w ==> forall|idx: int| #![trigger body_vals@[idx]]
                    0 <= idx < body_len && idx_mod(idx, tail_len as int) == i as int && idx_div(idx, tail_len as int) < t2 as int ==>
                        body_vals@[idx] == (if idx_div(idx, tail_len as int) > t0 as int && undiff.valid@[idx] {
                            enc_tail[idx_div(idx, tail_len as int) - (t0 + 1)]
                        } else {
                            0i64
                        }),
            decreases axis_len - t2,
        {
            proof {
                assert((t2 as nat) * (tail_len as nat) + (i as nat) < (axis_len as nat) * (tail_len as nat)) by (nonlinear_arith)
                    requires t2 < axis_len, i < tail_len;
            }
            let idx = t2 * tail_len + i;
            let ghost pre_bvals = body_vals@;
            let ghost pre_bvalid = body_valid@;
            let ghost pre_st = st;
            proof {
                lemma_idx_div_mod_converse(t2 as int, i as int, tail_len as int);
                lemma_delta_ar2_encode_len(fx, fv, pre_st, (t2 + 1) as int);
                assert(fx[t2 as int] == undiff.vals@[idx as int]);
                assert(fv[t2 as int] == undiff.valid@[idx as int]);
            }
            if undiff.valid[idx] {
                #[cfg_attr(verus_only, verifier::truncate)]
                let sv = sign_extend(undiff.vals[idx] as u64, eff_width);
                let r = st.encode_valid(sv);
                body_vals.set(idx, r);
                body_valid.set(idx, true);
                proof {
                    assert forall|j: int| #![trigger body_valid@[j]]
                        0 <= j < body_len && idx_mod(j, tail_len as int) == i as int && idx_div(j, tail_len as int) < (t2 + 1) as int
                    implies body_valid@[j] == (idx_div(j, tail_len as int) > t0 as int && undiff.valid@[j]) by {
                        lemma_idx_div_mod_props(j, axis_len as int, tail_len as int);
                        if idx_div(j, tail_len as int) == t2 as int {
                            assert(j == idx as int);
                        } else {
                            assert(j != idx as int);
                            assert(body_valid@[j] == pre_bvalid[j]);
                        }
                    };
                    if all_in_w {
                        assert(fv[t2 as int]);
                        assert(in_signed_width(fx[t2 as int], eff_width));
                        assert(sv == fx[t2 as int]);
                        let (st_next, r_spec) = delta_ar2_step_encode(pre_st, fx[t2 as int], true);
                        assert(st == st_next && r == r_spec);
                        let off = (t2 - (t0 + 1)) as int;
                        assert(delta_ar2_fiber_encode_spec(fx, fv, pre_st, t2 as int)
                            =~= seq![r_spec] + delta_ar2_fiber_encode_spec(fx, fv, st, (t2 + 1) as int));
                        lemma_seq_cons_tail_subrange(
                            r_spec,
                            delta_ar2_fiber_encode_spec(fx, fv, st, (t2 + 1) as int),
                            enc_tail,
                            off,
                            (axis_len - (t0 + 1)) as int,
                        );
                        assert forall|j: int| #![trigger body_vals@[j]]
                            0 <= j < body_len && idx_mod(j, tail_len as int) == i as int && idx_div(j, tail_len as int) < (t2 + 1) as int
                        implies body_vals@[j] == (if idx_div(j, tail_len as int) > t0 as int && undiff.valid@[j] {
                            enc_tail[idx_div(j, tail_len as int) - (t0 + 1)]
                        } else {
                            0i64
                        }) by {
                            lemma_idx_div_mod_props(j, axis_len as int, tail_len as int);
                            if idx_div(j, tail_len as int) == t2 as int {
                                assert(j == idx as int);
                            } else {
                                assert(j != idx as int);
                                assert(body_vals@[j] == pre_bvals[j]);
                            }
                        };
                    }
                }
            } else {
                st.on_nodata();
                proof {
                    assert forall|j: int| #![trigger body_valid@[j]]
                        0 <= j < body_len && idx_mod(j, tail_len as int) == i as int && idx_div(j, tail_len as int) < (t2 + 1) as int
                    implies body_valid@[j] == (idx_div(j, tail_len as int) > t0 as int && undiff.valid@[j]) by {
                        lemma_idx_div_mod_props(j, axis_len as int, tail_len as int);
                        if idx_div(j, tail_len as int) == t2 as int {
                            assert(j == idx as int);
                        }
                    };
                    if all_in_w {
                        let (st_next, r_spec) = delta_ar2_step_encode(pre_st, fx[t2 as int], false);
                        assert(st == st_next);
                        let off = (t2 - (t0 + 1)) as int;
                        assert(delta_ar2_fiber_encode_spec(fx, fv, pre_st, t2 as int)
                            =~= seq![r_spec] + delta_ar2_fiber_encode_spec(fx, fv, st, (t2 + 1) as int));
                        lemma_seq_cons_tail_subrange(
                            r_spec,
                            delta_ar2_fiber_encode_spec(fx, fv, st, (t2 + 1) as int),
                            enc_tail,
                            off,
                            (axis_len - (t0 + 1)) as int,
                        );
                        assert forall|j: int| #![trigger body_vals@[j]]
                            0 <= j < body_len && idx_mod(j, tail_len as int) == i as int && idx_div(j, tail_len as int) < (t2 + 1) as int
                        implies body_vals@[j] == (if idx_div(j, tail_len as int) > t0 as int && undiff.valid@[j] {
                            enc_tail[idx_div(j, tail_len as int) - (t0 + 1)]
                        } else {
                            0i64
                        }) by {
                            lemma_idx_div_mod_props(j, axis_len as int, tail_len as int);
                            if idx_div(j, tail_len as int) == t2 as int {
                                assert(j == idx as int);
                            }
                        };
                    }
                }
            }
            t2 += 1;
        }
        proof {
            assert forall|j: int| #![trigger body_valid@[j]]
                0 <= j < body_len && idx_mod(j, tail_len as int) == i as int
            implies body_valid@[j] == (idx_div(j, tail_len as int) > t0 as int && undiff.valid@[j]) by {
                lemma_idx_div_mod_props(j, axis_len as int, tail_len as int);
            };
            if all_in_w {
                assert forall|j: int| #![trigger body_vals@[j]]
                    0 <= j < body_len && idx_mod(j, tail_len as int) == i as int
                implies body_vals@[j] == (if idx_div(j, tail_len as int) > t0 as int && undiff.valid@[j] {
                    enc_tail[idx_div(j, tail_len as int) - (t0 + 1)]
                } else {
                    0i64
                }) by {
                    lemma_idx_div_mod_props(j, axis_len as int, tail_len as int);
                };
            }
        }
    }
}

pub(crate) fn peel_undiff_forward(
    undiff: &Layer,
    p: usize,
    axis_len: usize,
    tail_len: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
) -> (res: (Layer, Layer))
    requires
        p < usize::MAX,
        axis_len > 0,
        tail_len > 0,
        axis_len <= usize::MAX / tail_len,
        undiff.vals@.len() == axis_len * tail_len,
        undiff.valid@.len() == axis_len * tail_len,
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
    ensures
        res.0.start_axis == p + 1,
        res.1.start_axis == p,
        res.0.vals@.len() == tail_len,
        res.0.valid@.len() == tail_len,
        res.1.vals@.len() == axis_len * tail_len,
        res.1.valid@.len() == axis_len * tail_len,
        (res.0.valid@, res.1.valid@) == peel_validity_masks_spec(undiff.valid@, axis_len as nat, tail_len as nat),
        (forall|idx: int| #![trigger undiff.vals@[idx]]
            0 <= idx < undiff.vals@.len() && undiff.valid@[idx] ==> in_signed_width(undiff.vals@[idx], eff_width))
            ==> (
                (res.0.vals@, res.0.valid@, res.1.vals@, res.1.valid@)
                    == peel_layer_forward_spec(
                        undiff.vals@, undiff.valid@, axis_len as nat, tail_len as nat, coefs, eff_width,
                    )
                && (forall|i: int| #![trigger res.0.vals@[i]]
                    0 <= i < tail_len && res.0.valid@[i] ==> in_signed_width(res.0.vals@[i], eff_width))
                && (forall|idx: int| #![trigger res.1.vals@[idx]]
                    0 <= idx < res.1.vals@.len() && res.1.valid@[idx] ==> in_signed_width(res.1.vals@[idx], eff_width))
            ),
{
    proof {
        assert((axis_len as nat) * (tail_len as nat) <= usize::MAX as nat) by (nonlinear_arith)
            requires tail_len > 0, axis_len <= usize::MAX / tail_len;
    }
    let body_len: usize = axis_len * tail_len;
    proof {
        assert(tail_len <= body_len) by (nonlinear_arith)
            requires axis_len >= 1, body_len == axis_len * tail_len;
    }
    let ghost all_in_w = forall|idx: int| #![trigger undiff.vals@[idx]]
        0 <= idx < undiff.vals@.len() && undiff.valid@[idx] ==> in_signed_width(undiff.vals@[idx], eff_width);

    if tail_len == 1 && check_all_valid_range(undiff.valid.as_slice(), 0, body_len) {
        let mut next_vals = make_i64_zeros(1);
        next_vals.set(0, undiff.vals[0]);
        let next_valid = make_bool_vec(1, true);
        let mut body_vals = make_i64_zeros(body_len);
        let mut body_valid = make_bool_vec(body_len, true);
        body_valid.set(0, false);
        let ghost fx = extract_fiber_i64(undiff.vals@, 0, axis_len as nat, 1int, 0int);
        let ghost fv = extract_fiber_bool(undiff.valid@, 0, axis_len as nat, 1int, 0int);
        proof {
            assert forall|k: int| 0 <= k < fv.len() implies fv[k] by {
                assert(undiff.valid@[k * 1int + 0int]);
            };
        }
        let mut lv: i64 = undiff.vals[0];
        let mut d1: i64 = 0;
        let mut d2: i64 = 0;
        let mut t: usize = 1;
        while t < axis_len
            invariant
                1 <= t <= axis_len,
                axis_len >= 1,
                tail_len == 1,
                body_len == axis_len,
                undiff.vals@.len() == body_len,
                undiff.valid@.len() == body_len,
                next_vals@.len() == 1,
                next_valid@.len() == 1,
                next_vals@[0] == undiff.vals@[0] && next_valid@[0],
                body_vals@.len() == body_len,
                body_valid@.len() == body_len,
                !body_valid@[0] && body_vals@[0] == 0i64,
                forall|idx: int| 1 <= idx < body_len ==> body_valid@[idx],
                1 <= eff_width <= 64,
                coefs.is_valid_q4(),
                fx == extract_fiber_i64(undiff.vals@, 0, axis_len as nat, 1int, 0int),
                fv == extract_fiber_bool(undiff.valid@, 0, axis_len as nat, 1int, 0int),
                forall|k: int| 0 <= k < body_len ==> #[trigger] undiff.valid@[k] && fv[k],
                all_in_w == (forall|idx: int| #![trigger undiff.vals@[idx]]
                    0 <= idx < undiff.vals@.len() && undiff.valid@[idx] ==> in_signed_width(undiff.vals@[idx], eff_width)),
                all_in_w ==> lv == fx[t - 1],
                all_in_w ==> d1 == (if t == 1 { 0i64 } else { wrap_sub_spec(fx[t - 1], fx[t - 2], eff_width) }),
                all_in_w ==> d2 == (if t <= 2 { 0i64 } else { wrap_sub_spec(fx[t - 2], fx[t - 3], eff_width) }),
                all_in_w ==> forall|idx: int| #![trigger body_vals@[idx]]
                    1 <= idx < t ==> ({
                        let st0 = DeltaAr2State { level: fx[0], d1: 0, d2: 0, gap: false, coefs, width: eff_width };
                        body_vals@[idx] == delta_ar2_fiber_encode_spec(fx, fv, st0, 1)[idx - 1]
                    }),
            decreases axis_len - t,
        {
            #[cfg_attr(verus_only, verifier::truncate)]
            let sv = sign_extend(undiff.vals[t] as u64, eff_width);
            let pd = predict_ar2(d1, d2, coefs, eff_width);
            let pl = wrap_add(lv, pd, eff_width);
            let r = wrap_sub(sv, pl, eff_width);
            body_vals.set(t, r);
            proof {
                if all_in_w {
                    assert forall|k: int| 0 <= k < fv.len() implies fv[k] && in_signed_width(fx[k], eff_width) by {
                        assert(undiff.valid@[k]);
                        assert(in_signed_width(undiff.vals@[k], eff_width));
                    };
                    assert(sv == undiff.vals@[t as int] && sv == fx[t as int]);
                    lemma_delta_ar2_encode_all_valid_ind(fx, fv, coefs, eff_width, t as int);
                }
            }
            d2 = d1;
            d1 = wrap_sub(sv, lv, eff_width);
            lv = sv;
            t += 1;
        }
        proof {
            reveal(peel_validity_masks_spec);
            reveal(peel_layer_forward_spec);
            let (exp_nv, exp_bv) = peel_validity_masks_spec(undiff.valid@, axis_len as nat, 1nat);
            assert(fv[0] == undiff.valid@[0]);
            assert(first_valid_from(fv, 0) == Some(0int));
            assert(next_valid@ =~= exp_nv);
            assert forall|idx: int| 0 <= idx < body_len implies body_valid@[idx] == exp_bv[idx] by {
                lemma_idx_div_mod_converse(idx, 0int, 1int);
                reveal(idx_div);
                reveal(idx_mod);
            };
            assert(body_valid@ =~= exp_bv);
            if all_in_w {
                let (e_nx, _e_nv, e_bx, _e_bv) = peel_layer_forward_spec(
                    undiff.vals@, undiff.valid@, axis_len as nat, 1nat, coefs, eff_width,
                );
                assert(next_vals@ =~= e_nx);
                assert forall|idx: int| 0 <= idx < body_len implies body_vals@[idx] == e_bx[idx] by {
                    lemma_idx_div_mod_converse(idx, 0int, 1int);
                    reveal(idx_div);
                    reveal(idx_mod);
                };
                assert(body_vals@ =~= e_bx);
                lemma_peel_layer_roundtrip(
                    undiff.vals@, undiff.valid@, axis_len as nat, 1nat, coefs, eff_width,
                );
            }
        }
        return (
            Layer {
                start_axis: p + 1,
                vals: next_vals,
                valid: next_valid,
            },
            Layer {
                start_axis: p,
                vals: body_vals,
                valid: body_valid,
            },
        );
    }

    if tail_len > 1 && check_all_valid_range(undiff.valid.as_slice(), 0, body_len) {
        let mut next_vals = make_i64_zeros(tail_len);
        let next_valid = make_bool_vec(tail_len, true);
        let mut body_vals = make_i64_zeros(body_len);
        let mut body_valid = make_bool_vec(body_len, true);
        let mut j: usize = 0;
        while j < tail_len
            invariant
                0 <= j <= tail_len,
                tail_len <= body_len,
                undiff.vals@.len() == body_len,
                next_vals@.len() == tail_len,
                body_valid@.len() == body_len,
                forall|k: int| 0 <= k < j ==> next_vals@[k] == undiff.vals@[k] && !body_valid@[k],
                forall|k: int| j <= k < body_len ==> body_valid@[k],
            decreases tail_len - j,
        {
            next_vals.set(j, undiff.vals[j]);
            body_valid.set(j, false);
            j += 1;
        }
        let mut t: usize = 1;
        while t < axis_len
            invariant
                1 <= t <= axis_len,
                axis_len >= 1,
                tail_len > 1,
                body_len == axis_len * tail_len,
                undiff.vals@.len() == body_len,
                undiff.valid@.len() == body_len,
                next_vals@.len() == tail_len,
                next_valid@.len() == tail_len,
                body_vals@.len() == body_len,
                body_valid@.len() == body_len,
                1 <= eff_width <= 64,
                coefs.is_valid_q4(),
                forall|k: int| 0 <= k < body_len ==> #[trigger] undiff.valid@[k],
                all_in_w == (forall|idx: int| #![trigger undiff.vals@[idx]]
                    0 <= idx < undiff.vals@.len() && undiff.valid@[idx] ==> in_signed_width(undiff.vals@[idx], eff_width)),
                forall|col: int| 0 <= col < tail_len ==> next_vals@[col] == undiff.vals@[col] && next_valid@[col],
                forall|idx: int| 0 <= idx < tail_len ==> !body_valid@[idx] && body_vals@[idx] == 0i64,
                forall|idx: int| tail_len <= idx < body_len ==> body_valid@[idx],
                all_in_w ==> forall|idx: int| #![trigger body_vals@[idx]]
                    tail_len <= idx < (t as int) * (tail_len as int) ==> ({
                        let col = idx_mod(idx, tail_len as int);
                        let row = idx_div(idx, tail_len as int);
                        let fv = extract_fiber_bool(undiff.valid@, 0, axis_len as nat, tail_len as int, col);
                        let fx = extract_fiber_i64(undiff.vals@, 0, axis_len as nat, tail_len as int, col);
                        let st0 = DeltaAr2State { level: fx[0], d1: 0, d2: 0, gap: false, coefs, width: eff_width };
                        body_vals@[idx] == delta_ar2_fiber_encode_spec(fx, fv, st0, 1)[row - 1]
                    }),
            decreases axis_len - t,
        {
            proof {
                assert(
                    (t as nat) * (tail_len as nat) >= (tail_len as nat)
                    && (t as nat) * (tail_len as nat) - (tail_len as nat) == ((t - 1) as nat) * (tail_len as nat)
                    && (t as nat) * (tail_len as nat) + (tail_len as nat) <= (body_len as nat)
                ) by (nonlinear_arith)
                    requires 1 <= t < axis_len, tail_len > 1, body_len == axis_len * tail_len;
            }
            let row_t: usize = t * tail_len;
            let row_m1: usize = row_t - tail_len;
            if t == 1 {
                let mut i: usize = 0;
                while i < tail_len
                    invariant
                        0 <= i <= tail_len,
                        t == 1,
                        1 < axis_len,
                        row_m1 == 0,
                        row_t == tail_len,
                        tail_len > 1,
                        body_len == axis_len * tail_len,
                        row_t + tail_len <= body_len,
                        undiff.vals@.len() == body_len,
                        undiff.valid@.len() == body_len,
                        body_vals@.len() == body_len,
                        1 <= eff_width <= 64,
                        coefs.is_valid_q4(),
                        forall|k: int| 0 <= k < body_len ==> #[trigger] undiff.valid@[k],
                        all_in_w ==> forall|k: int| #![trigger undiff.vals@[k]] 0 <= k < body_len ==> in_signed_width(undiff.vals@[k], eff_width),
                        forall|idx: int| 0 <= idx < tail_len ==> body_vals@[idx] == 0i64,
                        all_in_w ==> forall|idx: int| #![trigger body_vals@[idx]]
                            tail_len <= idx < row_t + (i as int) ==> ({
                                let col = idx_mod(idx, tail_len as int);
                                let row = idx_div(idx, tail_len as int);
                                let fv = extract_fiber_bool(undiff.valid@, 0, axis_len as nat, tail_len as int, col);
                                let fx = extract_fiber_i64(undiff.vals@, 0, axis_len as nat, tail_len as int, col);
                                let st0 = DeltaAr2State { level: fx[0], d1: 0, d2: 0, gap: false, coefs, width: eff_width };
                                body_vals@[idx] == delta_ar2_fiber_encode_spec(fx, fv, st0, 1)[row - 1]
                            }),
                    decreases tail_len - i,
                {
                    let idx = row_t + i;
                    let lv = undiff.vals[row_m1 + i];
                    #[cfg_attr(verus_only, verifier::truncate)]
                    let sv = sign_extend(undiff.vals[idx] as u64, eff_width);
                    let pd = predict_ar2(0, 0, coefs, eff_width);
                    let pl = wrap_add(lv, pd, eff_width);
                    let r = wrap_sub(sv, pl, eff_width);
                    body_vals.set(idx, r);
                    proof {
                        if all_in_w {
                            let fx = extract_fiber_i64(undiff.vals@, 0, axis_len as nat, tail_len as int, i as int);
                            let fv = extract_fiber_bool(undiff.valid@, 0, axis_len as nat, tail_len as int, i as int);
                            assert forall|k: int| 0 <= k < fv.len() implies fv[k] && in_signed_width(fx[k], eff_width) by {
                                let jk = k * (tail_len as int) + (i as int);
                                assert(0 <= jk < body_len) by (nonlinear_arith)
                                    requires 0 <= k < axis_len, 0 <= i < tail_len, body_len == axis_len * tail_len,
                                             jk == k * (tail_len as int) + (i as int);
                                assert(undiff.valid@[jk]);
                                assert(in_signed_width(undiff.vals@[jk], eff_width));
                            };
                            assert(sv == fx[1]);
                            lemma_idx_div_mod_converse(1, i as int, tail_len as int);
                            lemma_delta_ar2_encode_all_valid_ind(fx, fv, coefs, eff_width, 1);
                        }
                    }
                    i += 1;
                }
            } else if t == 2 {
                let row_m2: usize = 0;
                let mut i: usize = 0;
                while i < tail_len
                    invariant
                        0 <= i <= tail_len,
                        t == 2,
                        2 < axis_len,
                        row_m2 == 0,
                        row_m1 == tail_len,
                        row_t == 2 * tail_len,
                        tail_len > 1,
                        body_len == axis_len * tail_len,
                        row_t + tail_len <= body_len,
                        undiff.vals@.len() == body_len,
                        undiff.valid@.len() == body_len,
                        body_vals@.len() == body_len,
                        1 <= eff_width <= 64,
                        coefs.is_valid_q4(),
                        forall|k: int| 0 <= k < body_len ==> #[trigger] undiff.valid@[k],
                        all_in_w ==> forall|k: int| #![trigger undiff.vals@[k]] 0 <= k < body_len ==> in_signed_width(undiff.vals@[k], eff_width),
                        forall|idx: int| 0 <= idx < tail_len ==> body_vals@[idx] == 0i64,
                        all_in_w ==> forall|idx: int| #![trigger body_vals@[idx]]
                            tail_len <= idx < row_t + (i as int) ==> ({
                                let col = idx_mod(idx, tail_len as int);
                                let row = idx_div(idx, tail_len as int);
                                let fv = extract_fiber_bool(undiff.valid@, 0, axis_len as nat, tail_len as int, col);
                                let fx = extract_fiber_i64(undiff.vals@, 0, axis_len as nat, tail_len as int, col);
                                let st0 = DeltaAr2State { level: fx[0], d1: 0, d2: 0, gap: false, coefs, width: eff_width };
                                body_vals@[idx] == delta_ar2_fiber_encode_spec(fx, fv, st0, 1)[row - 1]
                            }),
                    decreases tail_len - i,
                {
                    let idx = row_t + i;
                    let lv = undiff.vals[row_m1 + i];
                    let d1 = wrap_sub(lv, undiff.vals[row_m2 + i], eff_width);
                    #[cfg_attr(verus_only, verifier::truncate)]
                    let sv = sign_extend(undiff.vals[idx] as u64, eff_width);
                    let pd = predict_ar2(d1, 0, coefs, eff_width);
                    let pl = wrap_add(lv, pd, eff_width);
                    let r = wrap_sub(sv, pl, eff_width);
                    body_vals.set(idx, r);
                    proof {
                        if all_in_w {
                            let fx = extract_fiber_i64(undiff.vals@, 0, axis_len as nat, tail_len as int, i as int);
                            let fv = extract_fiber_bool(undiff.valid@, 0, axis_len as nat, tail_len as int, i as int);
                            assert forall|k: int| 0 <= k < fv.len() implies #[trigger] fv[k] && in_signed_width(fx[k], eff_width) by {
                                let jk = k * (tail_len as int) + (i as int);
                                assert(0 <= jk < body_len) by (nonlinear_arith)
                                    requires 0 <= k < axis_len, 0 <= i < tail_len, body_len == axis_len * tail_len,
                                             jk == k * (tail_len as int) + (i as int);
                                assert(undiff.valid@[jk]);
                                assert(in_signed_width(undiff.vals@[jk], eff_width));
                                assert(fv[k] == undiff.valid@[jk]);
                                assert(fx[k] == undiff.vals@[jk]);
                            };
                            assert(sv == fx[2]);
                            lemma_idx_div_mod_converse(2, i as int, tail_len as int);
                            lemma_delta_ar2_encode_all_valid_ind(fx, fv, coefs, eff_width, 2);
                        }
                    }
                    i += 1;
                }
            } else {
                proof {
                    assert(
                        (row_m1 as nat) >= 2 * (tail_len as nat)
                        && (row_m1 as nat) - (tail_len as nat) == ((t - 2) as nat) * (tail_len as nat)
                        && (row_m1 as nat) - 2 * (tail_len as nat) == ((t - 3) as nat) * (tail_len as nat)
                    ) by (nonlinear_arith)
                        requires 3 <= t < axis_len, tail_len > 1, row_m1 == (t - 1) * tail_len;
                }
                let row_m2: usize = row_m1 - tail_len;
                let row_m3: usize = row_m2 - tail_len;
                delta_ar2_fwd_row_fast(
                    undiff.vals.as_slice(),
                    &mut body_vals,
                    row_m3,
                    row_m2,
                    row_m1,
                    row_t,
                    tail_len,
                    coefs,
                    eff_width,
                );
                proof {
                    if all_in_w {
                        assert forall|idx: int| #![trigger body_vals@[idx]]
                            row_t <= idx < row_t + (tail_len as int) implies ({
                                let col = idx_mod(idx, tail_len as int);
                                let row = idx_div(idx, tail_len as int);
                                let fv = extract_fiber_bool(undiff.valid@, 0, axis_len as nat, tail_len as int, col);
                                let fx = extract_fiber_i64(undiff.vals@, 0, axis_len as nat, tail_len as int, col);
                                let st0 = DeltaAr2State { level: fx[0], d1: 0, d2: 0, gap: false, coefs, width: eff_width };
                                body_vals@[idx] == delta_ar2_fiber_encode_spec(fx, fv, st0, 1)[row - 1]
                            }) by {
                            let c = idx - (row_t as int);
                            let fx = extract_fiber_i64(undiff.vals@, 0, axis_len as nat, tail_len as int, c);
                            let fv = extract_fiber_bool(undiff.valid@, 0, axis_len as nat, tail_len as int, c);
                            assert forall|k: int| 0 <= k < fv.len() implies fv[k] && in_signed_width(fx[k], eff_width) by {
                                let jk = k * (tail_len as int) + c;
                                assert(0 <= jk < body_len) by (nonlinear_arith)
                                    requires 0 <= k < axis_len, 0 <= c < tail_len, body_len == axis_len * tail_len,
                                             jk == k * (tail_len as int) + c;
                                assert(undiff.valid@[jk]);
                                assert(in_signed_width(undiff.vals@[jk], eff_width));
                            };
                            lemma_idx_div_mod_converse(t as int, c, tail_len as int);
                            lemma_delta_ar2_encode_all_valid_ind(fx, fv, coefs, eff_width, t as int);
                            assert(body_vals@[row_t + c] == wrap_sub_spec(
                                sign_extend_spec(undiff.vals@[row_t + c] as u64, eff_width),
                                wrap_add_spec(
                                    undiff.vals@[row_m1 + c],
                                    predict_ar2_spec(
                                        wrap_sub_spec(undiff.vals@[row_m1 + c], undiff.vals@[row_m2 + c], eff_width),
                                        wrap_sub_spec(undiff.vals@[row_m2 + c], undiff.vals@[row_m3 + c], eff_width),
                                        coefs,
                                        eff_width,
                                    ),
                                    eff_width,
                                ),
                                eff_width,
                            ));
                        };
                    }
                }
            }
            proof {
                assert(((t + 1) as int) * (tail_len as int) == (t as int) * (tail_len as int) + (tail_len as int))
                    by (nonlinear_arith);
            }
            t += 1;
        }
        proof {
            reveal(peel_validity_masks_spec);
            reveal(peel_layer_forward_spec);
            let (exp_nv, exp_bv) = peel_validity_masks_spec(undiff.valid@, axis_len as nat, tail_len as nat);
            assert forall|col: int| 0 <= col < tail_len implies next_valid@[col] == exp_nv[col] by {
                let fv = extract_fiber_bool(undiff.valid@, 0, axis_len as nat, tail_len as int, col);
                assert(fv[0] == undiff.valid@[col]);
                assert(first_valid_from(fv, 0) == Some(0int));
            };
            assert(next_valid@ =~= exp_nv);
            assert forall|idx: int| 0 <= idx < body_len implies body_valid@[idx] == exp_bv[idx] by {
                lemma_idx_div_mod_props(idx, axis_len as int, tail_len as int);
                reveal(idx_div);
                reveal(idx_mod);
                let col = idx % (tail_len as int);
                let fv = extract_fiber_bool(undiff.valid@, 0, axis_len as nat, tail_len as int, col);
                assert(fv[0] == undiff.valid@[col]);
                assert(first_valid_from(fv, 0) == Some(0int));
                assert((idx / (tail_len as int) > 0) <==> (idx >= tail_len as int)) by (nonlinear_arith)
                    requires tail_len >= 1, 0 <= idx < body_len;
            };
            assert(body_valid@ =~= exp_bv);
            if all_in_w {
                let (e_nx, e_nv, e_bx, e_bv) = peel_layer_forward_spec(
                    undiff.vals@, undiff.valid@, axis_len as nat, tail_len as nat, coefs, eff_width,
                );
                assert forall|col: int| 0 <= col < tail_len implies next_vals@[col] == e_nx[col] by {
                    let fv = extract_fiber_bool(undiff.valid@, 0, axis_len as nat, tail_len as int, col);
                    assert(fv[0] == undiff.valid@[col]);
                    assert(first_valid_from(fv, 0) == Some(0int));
                };
                assert(next_vals@ =~= e_nx);
                assert forall|idx: int| 0 <= idx < body_len implies body_vals@[idx] == e_bx[idx] by {
                    lemma_idx_div_mod_props(idx, axis_len as int, tail_len as int);
                    reveal(idx_div);
                    reveal(idx_mod);
                    let col = idx % (tail_len as int);
                    let fv = extract_fiber_bool(undiff.valid@, 0, axis_len as nat, tail_len as int, col);
                    assert(fv[0] == undiff.valid@[col]);
                    assert(first_valid_from(fv, 0) == Some(0int));
                    assert((idx / (tail_len as int) > 0) <==> (idx >= tail_len as int)) by (nonlinear_arith)
                        requires tail_len >= 1, 0 <= idx < body_len;
                };
                assert(body_vals@ =~= e_bx);
                lemma_peel_layer_roundtrip(
                    undiff.vals@, undiff.valid@, axis_len as nat, tail_len as nat, coefs, eff_width,
                );
            }
        }
        return (
            Layer {
                start_axis: p + 1,
                vals: next_vals,
                valid: next_valid,
            },
            Layer {
                start_axis: p,
                vals: body_vals,
                valid: body_valid,
            },
        );
    }

    let mut next_vals = make_i64_zeros(tail_len);
    let mut next_valid = make_bool_vec(tail_len, false);
    let mut body_vals = make_i64_zeros(body_len);
    let mut body_valid = make_bool_vec(body_len, false);

    let mut i: usize = 0;
    while i < tail_len
        invariant
            0 <= i <= tail_len,
            axis_len >= 1,
            tail_len >= 1,
            body_len == axis_len * tail_len,
            undiff.vals@.len() == body_len,
            undiff.valid@.len() == body_len,
            next_vals@.len() == tail_len,
            next_valid@.len() == tail_len,
            body_vals@.len() == body_len,
            body_valid@.len() == body_len,
            1 <= eff_width <= 64,
            coefs.is_valid_q4(),
            all_in_w == (forall|idx: int| #![trigger undiff.vals@[idx]]
                0 <= idx < undiff.vals@.len() && undiff.valid@[idx] ==> in_signed_width(undiff.vals@[idx], eff_width)),
            forall|col: int| #![trigger next_vals@[col]] #![trigger next_valid@[col]]
                i <= col < tail_len ==> next_vals@[col] == 0i64 && !next_valid@[col],
            forall|col: int| #![trigger next_vals@[col]] #![trigger next_valid@[col]]
                0 <= col < i ==> ({
                    let fv = extract_fiber_bool(undiff.valid@, 0, axis_len as nat, tail_len as int, col);
                    next_valid@[col] == first_valid_from(fv, 0).is_some()
                        && next_vals@[col] == match first_valid_from(fv, 0) {
                            Some(t0) => undiff.vals@[t0 * (tail_len as int) + col],
                            None => 0i64,
                        }
                }),
            forall|idx: int| #![trigger body_vals@[idx]] #![trigger body_valid@[idx]]
                0 <= idx < body_len && idx_mod(idx, tail_len as int) >= i as int ==>
                    body_vals@[idx] == 0i64 && !body_valid@[idx],
            forall|idx: int| #![trigger body_valid@[idx]]
                0 <= idx < body_len && 0 <= idx_mod(idx, tail_len as int) < i as int ==> ({
                    let fv = extract_fiber_bool(undiff.valid@, 0, axis_len as nat, tail_len as int, idx_mod(idx, tail_len as int));
                    body_valid@[idx] == match first_valid_from(fv, 0) {
                        Some(t0) => idx_div(idx, tail_len as int) > t0 && undiff.valid@[idx],
                        None => false,
                    }
                }),
            all_in_w ==> forall|idx: int| #![trigger body_vals@[idx]]
                0 <= idx < body_len && 0 <= idx_mod(idx, tail_len as int) < i as int ==> ({
                    let col = idx_mod(idx, tail_len as int);
                    let t = idx_div(idx, tail_len as int);
                    let fv = extract_fiber_bool(undiff.valid@, 0, axis_len as nat, tail_len as int, col);
                    let fx = extract_fiber_i64(undiff.vals@, 0, axis_len as nat, tail_len as int, col);
                    body_vals@[idx] == match first_valid_from(fv, 0) {
                        Some(t0) => {
                            if t > t0 && undiff.valid@[idx] {
                                let st0 = DeltaAr2State {
                                    level: fx[t0],
                                    d1: 0,
                                    d2: 0,
                                    gap: false,
                                    coefs,
                                    width: eff_width,
                                };
                                delta_ar2_fiber_encode_spec(fx, fv, st0, t0 + 1)[t - (t0 + 1)]
                            } else {
                                0i64
                            }
                        }
                        None => 0i64,
                    }
                }),
        decreases tail_len - i,
    {
        proof {
            if all_in_w {
                assert forall|k: int| #![trigger undiff.valid@[k * (tail_len as int) + (i as int)]]
                    #![trigger undiff.vals@[k * (tail_len as int) + (i as int)]]
                    0 <= k < axis_len && undiff.valid@[k * (tail_len as int) + (i as int)]
                implies in_signed_width(undiff.vals@[k * (tail_len as int) + (i as int)], eff_width) by {
                    let idx_k = k * (tail_len as int) + (i as int);
                    assert(0 <= idx_k < body_len) by (nonlinear_arith)
                        requires 0 <= k < axis_len, 0 <= i < tail_len, body_len == axis_len * tail_len, idx_k == k * (tail_len as int) + (i as int);
                    assert(in_signed_width(undiff.vals@[idx_k], eff_width));
                };
            }
        }
        peel_forward_one_fiber(
            undiff,
            &mut next_vals,
            &mut next_valid,
            &mut body_vals,
            &mut body_valid,
            axis_len,
            tail_len,
            body_len,
            i,
            coefs,
            eff_width,
            Ghost(all_in_w),
        );
        i += 1;
    }
    proof {
        reveal(peel_validity_masks_spec);
        let (exp_nv, exp_bv) = peel_validity_masks_spec(undiff.valid@, axis_len as nat, tail_len as nat);
        assert(next_valid@ =~= exp_nv);
        assert forall|idx: int| 0 <= idx < body_len implies body_valid@[idx] == exp_bv[idx] by {
            lemma_idx_div_mod_props(idx, axis_len as int, tail_len as int);
            reveal(idx_div);
            reveal(idx_mod);
        };
        assert(body_valid@ =~= exp_bv);

        if all_in_w {
            reveal(peel_layer_forward_spec);
            let (fnv_vals, fnv_valid, fb_vals, fb_valid) =
                peel_layer_forward_spec(undiff.vals@, undiff.valid@, axis_len as nat, tail_len as nat, coefs, eff_width);
            assert(next_vals@ =~= fnv_vals);
            assert(next_valid@ =~= fnv_valid);
            assert(body_valid@ =~= fb_valid);
            assert forall|idx: int| 0 <= idx < body_len implies body_vals@[idx] == fb_vals[idx] by {
                lemma_idx_div_mod_props(idx, axis_len as int, tail_len as int);
                reveal(idx_div);
                reveal(idx_mod);
            };
            assert(body_vals@ =~= fb_vals);
            lemma_peel_layer_roundtrip(
                undiff.vals@, undiff.valid@, axis_len as nat, tail_len as nat, coefs, eff_width,
            );
        }
    }

    (
        Layer {
            start_axis: p + 1,
            vals: next_vals,
            valid: next_valid,
        },
        Layer {
            start_axis: p,
            vals: body_vals,
            valid: body_valid,
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn peel_inverse_one_fiber(
    next_undiff: &Layer,
    body_p: &Layer,
    prev_valid: &[bool],
    prev_vals: &mut Vec<i64>,
    axis_len: usize,
    tail_len: usize,
    body_len: usize,
    i: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
)
    requires
        axis_len >= 1,
        tail_len >= 1,
        body_len == axis_len * tail_len,
        i < tail_len,
        next_undiff.vals@.len() == tail_len,
        next_undiff.valid@.len() == tail_len,
        body_p.vals@.len() == body_len,
        prev_valid@.len() == body_len,
        old(prev_vals)@.len() == body_len,
        forall|idx: int| #![trigger old(prev_vals)@[idx]]
            0 <= idx < body_len && idx_mod(idx, tail_len as int) == i as int ==>
                old(prev_vals)@[idx] == 0i64,
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
    ensures
        final(prev_vals)@.len() == body_len,
        forall|idx: int| #![trigger final(prev_vals)@[idx]]
            0 <= idx < body_len && idx_mod(idx, tail_len as int) != i as int ==>
                final(prev_vals)@[idx] == old(prev_vals)@[idx],
        forall|idx: int| #![trigger final(prev_vals)@[idx]]
            0 <= idx < body_len && idx_mod(idx, tail_len as int) == i as int ==> ({
                let t = idx_div(idx, tail_len as int);
                let fv = extract_fiber_bool(prev_valid@, 0, axis_len as nat, tail_len as int, i as int);
                let fr = extract_fiber_i64(body_p.vals@, 0, axis_len as nat, tail_len as int, i as int);
                final(prev_vals)@[idx] == if !next_undiff.valid@[i as int] {
                    0i64
                } else {
                    match first_valid_from(fv, 0) {
                        Some(t0) => {
                            if t == t0 {
                                next_undiff.vals@[i as int]
                            } else if t > t0 && prev_valid@[idx] {
                                let st0 = DeltaAr2State {
                                    level: next_undiff.vals@[i as int],
                                    d1: 0,
                                    d2: 0,
                                    gap: false,
                                    coefs,
                                    width: eff_width,
                                };
                                delta_ar2_fiber_decode_spec(fr, fv, st0, t0 + 1)[t - (t0 + 1)]
                            } else {
                                0i64
                            }
                        }
                        None => 0i64,
                    }
                }
            }),
{
    let ghost fv = extract_fiber_bool(prev_valid@, 0, axis_len as nat, tail_len as int, i as int);
    let ghost fr = extract_fiber_i64(body_p.vals@, 0, axis_len as nat, tail_len as int, i as int);
    if next_undiff.valid[i] {
        let first_t = find_first_valid_in_fiber(prev_valid, axis_len, tail_len, i);
        if let Some(t0) = first_t {
            proof {
                assert((t0 as nat) * (tail_len as nat) + (i as nat) < (axis_len as nat) * (tail_len as nat)) by (nonlinear_arith)
                    requires t0 < axis_len, i < tail_len;
                lemma_idx_div_mod_converse(t0 as int, i as int, tail_len as int);
            }
            let anchor = next_undiff.vals[i];
            let anchor_idx = t0 * tail_len + i;
            let ghost pre_anchor = prev_vals@;
            prev_vals.set(anchor_idx, anchor);

            let ghost st0 = DeltaAr2State {
                level: anchor,
                d1: 0,
                d2: 0,
                gap: false,
                coefs,
                width: eff_width,
            };
            let ghost dec_tail = delta_ar2_fiber_decode_spec(fr, fv, st0, (t0 + 1) as int);
            proof {
                lemma_delta_ar2_decode_len(fr, fv, st0, (t0 + 1) as int);
                assert(dec_tail.subrange(0, (axis_len - (t0 + 1)) as int) =~= dec_tail);
                assert forall|j: int| #![trigger prev_vals@[j]]
                    0 <= j < body_len && idx_mod(j, tail_len as int) == i as int && idx_div(j, tail_len as int) < (t0 + 1) as int
                implies prev_vals@[j] == (if idx_div(j, tail_len as int) == t0 as int { anchor } else { 0i64 }) by {
                    lemma_idx_div_mod_props(j, axis_len as int, tail_len as int);
                    if idx_div(j, tail_len as int) == t0 as int {
                        assert(j == anchor_idx as int);
                    } else {
                        assert(j != anchor_idx as int);
                        assert(prev_vals@[j] == pre_anchor[j]);
                    }
                };
            }

            let mut st = DeltaAr2State::new(anchor, coefs, eff_width);
            let mut t2: usize = t0 + 1;
            while t2 < axis_len
                invariant
                    t0 < axis_len,
                    t0 + 1 <= t2 <= axis_len,
                    i < tail_len,
                    axis_len >= 1,
                    tail_len >= 1,
                    body_len == axis_len * tail_len,
                    body_p.vals@.len() == body_len,
                    prev_valid@.len() == body_len,
                    prev_vals@.len() == body_len,
                    st.wf(),
                    st.width == eff_width,
                    fv =~= extract_fiber_bool(prev_valid@, 0, axis_len as nat, tail_len as int, i as int),
                    fr =~= extract_fiber_i64(body_p.vals@, 0, axis_len as nat, tail_len as int, i as int),
                    first_valid_from(fv, 0) == Some(t0 as int),
                    anchor == next_undiff.vals@[i as int],
                    dec_tail == delta_ar2_fiber_decode_spec(fr, fv, st0, (t0 + 1) as int),
                    dec_tail.len() == axis_len - (t0 + 1),
                    delta_ar2_fiber_decode_spec(fr, fv, st, t2 as int)
                        =~= dec_tail.subrange((t2 - (t0 + 1)) as int, (axis_len - (t0 + 1)) as int),
                    forall|idx: int| #![trigger prev_vals@[idx]]
                        0 <= idx < body_len && idx_mod(idx, tail_len as int) != i as int ==>
                            prev_vals@[idx] == old(prev_vals)@[idx],
                    forall|idx: int| #![trigger prev_vals@[idx]]
                        0 <= idx < body_len && idx_mod(idx, tail_len as int) == i as int && idx_div(idx, tail_len as int) >= t2 as int ==>
                            prev_vals@[idx] == 0i64,
                    forall|idx: int| #![trigger prev_vals@[idx]]
                        0 <= idx < body_len && idx_mod(idx, tail_len as int) == i as int && idx_div(idx, tail_len as int) < t2 as int ==>
                            prev_vals@[idx] == (if idx_div(idx, tail_len as int) == t0 as int {
                                anchor
                            } else if idx_div(idx, tail_len as int) > t0 as int && prev_valid@[idx] {
                                dec_tail[idx_div(idx, tail_len as int) - (t0 + 1)]
                            } else {
                                0i64
                            }),
                decreases axis_len - t2,
            {
                proof {
                    assert((t2 as nat) * (tail_len as nat) + (i as nat) < (axis_len as nat) * (tail_len as nat)) by (nonlinear_arith)
                        requires t2 < axis_len, i < tail_len;
                }
                let idx = t2 * tail_len + i;
                let ghost pre_pvals = prev_vals@;
                let ghost pre_st = st;
                proof {
                    lemma_idx_div_mod_converse(t2 as int, i as int, tail_len as int);
                    lemma_delta_ar2_decode_len(fr, fv, pre_st, (t2 + 1) as int);
                    assert(fr[t2 as int] == body_p.vals@[idx as int]);
                    assert(fv[t2 as int] == prev_valid@[idx as int]);
                }
                if prev_valid[idx] {
                    let v = st.decode_valid(body_p.vals[idx]);
                    prev_vals.set(idx, v);
                    proof {
                        let (st_next, s_spec) = delta_ar2_step_decode(pre_st, fr[t2 as int], true);
                        assert(st == st_next && v == s_spec);
                        let off = (t2 - (t0 + 1)) as int;
                        assert(delta_ar2_fiber_decode_spec(fr, fv, pre_st, t2 as int)
                            =~= seq![s_spec] + delta_ar2_fiber_decode_spec(fr, fv, st, (t2 + 1) as int));
                        lemma_seq_cons_tail_subrange(
                            s_spec,
                            delta_ar2_fiber_decode_spec(fr, fv, st, (t2 + 1) as int),
                            dec_tail,
                            off,
                            (axis_len - (t0 + 1)) as int,
                        );
                        assert forall|j: int| #![trigger prev_vals@[j]]
                            0 <= j < body_len && idx_mod(j, tail_len as int) == i as int && idx_div(j, tail_len as int) < (t2 + 1) as int
                        implies prev_vals@[j] == (if idx_div(j, tail_len as int) == t0 as int {
                            anchor
                        } else if idx_div(j, tail_len as int) > t0 as int && prev_valid@[j] {
                            dec_tail[idx_div(j, tail_len as int) - (t0 + 1)]
                        } else {
                            0i64
                        }) by {
                            lemma_idx_div_mod_props(j, axis_len as int, tail_len as int);
                            if idx_div(j, tail_len as int) == t2 as int {
                                assert(j == idx as int);
                            } else {
                                assert(j != idx as int);
                                assert(prev_vals@[j] == pre_pvals[j]);
                            }
                        };
                    }
                } else {
                    st.on_nodata();
                    proof {
                        let (st_next, s_spec) = delta_ar2_step_decode(pre_st, fr[t2 as int], false);
                        assert(st == st_next);
                        let off = (t2 - (t0 + 1)) as int;
                        assert(delta_ar2_fiber_decode_spec(fr, fv, pre_st, t2 as int)
                            =~= seq![s_spec] + delta_ar2_fiber_decode_spec(fr, fv, st, (t2 + 1) as int));
                        lemma_seq_cons_tail_subrange(
                            s_spec,
                            delta_ar2_fiber_decode_spec(fr, fv, st, (t2 + 1) as int),
                            dec_tail,
                            off,
                            (axis_len - (t0 + 1)) as int,
                        );
                        assert forall|j: int| #![trigger prev_vals@[j]]
                            0 <= j < body_len && idx_mod(j, tail_len as int) == i as int && idx_div(j, tail_len as int) < (t2 + 1) as int
                        implies prev_vals@[j] == (if idx_div(j, tail_len as int) == t0 as int {
                            anchor
                        } else if idx_div(j, tail_len as int) > t0 as int && prev_valid@[j] {
                            dec_tail[idx_div(j, tail_len as int) - (t0 + 1)]
                        } else {
                            0i64
                        }) by {
                            lemma_idx_div_mod_props(j, axis_len as int, tail_len as int);
                            if idx_div(j, tail_len as int) == t2 as int {
                                assert(j == idx as int);
                            }
                        };
                    }
                }
                t2 += 1;
            }
            proof {
                assert forall|j: int| #![trigger prev_vals@[j]]
                    0 <= j < body_len && idx_mod(j, tail_len as int) == i as int
                implies prev_vals@[j] == (if idx_div(j, tail_len as int) == t0 as int {
                    anchor
                } else if idx_div(j, tail_len as int) > t0 as int && prev_valid@[j] {
                    dec_tail[idx_div(j, tail_len as int) - (t0 + 1)]
                } else {
                    0i64
                }) by {
                    lemma_idx_div_mod_props(j, axis_len as int, tail_len as int);
                };
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn peel_undiff_inverse(
    next_undiff: &Layer,
    body_p: Layer,
    prev_valid: Vec<bool>,
    p: usize,
    axis_len: usize,
    tail_len: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
) -> (res: Layer)
    requires
        axis_len > 0,
        tail_len > 0,
        axis_len <= usize::MAX / tail_len,
        next_undiff.vals@.len() == tail_len,
        next_undiff.valid@.len() == tail_len,
        body_p.vals@.len() == axis_len * tail_len,
        prev_valid@.len() == axis_len * tail_len,
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
    ensures
        res.vals@.len() == axis_len * tail_len,
        res.valid@.len() == axis_len * tail_len,
        res.valid@ == prev_valid@,
        res.start_axis == p,
        res.vals@ =~= peel_layer_inverse_spec(
            next_undiff.vals@,
            next_undiff.valid@,
            body_p.vals@,
            prev_valid@,
            axis_len as nat,
            tail_len as nat,
            coefs,
            eff_width,
        ),
{
    proof {
        assert((axis_len as nat) * (tail_len as nat) <= usize::MAX as nat) by (nonlinear_arith)
            requires tail_len > 0, axis_len <= usize::MAX / tail_len;
    }
    let body_len: usize = axis_len * tail_len;
    let ghost orig_body = body_p.vals@;
    proof {
        assert(tail_len <= body_len) by (nonlinear_arith)
            requires axis_len >= 1, body_len == axis_len * tail_len;
    }

    if tail_len == 1
        && check_all_valid_range(prev_valid.as_slice(), 0, body_len)
        && next_undiff.valid[0]
    {
        let mut prev_vals = body_p.vals;
        let anchor = next_undiff.vals[0];
        prev_vals.set(0, anchor);
        let ghost fr = extract_fiber_i64(orig_body, 0, axis_len as nat, 1int, 0int);
        let ghost fv = extract_fiber_bool(prev_valid@, 0, axis_len as nat, 1int, 0int);
        proof {
            assert forall|k: int| 0 <= k < fv.len() implies fv[k] by {
                assert(prev_valid@[k * 1int + 0int]);
            };
        }
        let mut lv: i64 = anchor;
        let mut d1: i64 = 0;
        let mut d2: i64 = 0;
        let mut t: usize = 1;
        while t < axis_len
            invariant
                1 <= t <= axis_len,
                axis_len >= 1,
                tail_len == 1,
                body_len == axis_len,
                next_undiff.vals@.len() == 1,
                next_undiff.valid@.len() == 1,
                next_undiff.valid@[0],
                anchor == next_undiff.vals@[0],
                orig_body.len() == body_len,
                prev_valid@.len() == body_len,
                prev_vals@.len() == body_len,
                prev_vals@[0] == anchor,
                forall|idx: int| #![trigger prev_vals@[idx]] t <= idx < body_len ==> prev_vals@[idx] == orig_body[idx],
                1 <= eff_width <= 64,
                coefs.is_valid_q4(),
                fr == extract_fiber_i64(orig_body, 0, axis_len as nat, 1int, 0int),
                fv == extract_fiber_bool(prev_valid@, 0, axis_len as nat, 1int, 0int),
                forall|k: int| 0 <= k < body_len ==> #[trigger] prev_valid@[k] && fv[k],
                ({
                    let st0 = DeltaAr2State { level: anchor, d1: 0, d2: 0, gap: false, coefs, width: eff_width };
                    let dec = delta_ar2_fiber_decode_spec(fr, fv, st0, 1);
                    let y_m1 = if t == 1 { anchor } else { dec[t - 2] };
                    let y_m2 = if t <= 2 { anchor } else { dec[t - 3] };
                    lv == y_m1
                    && d1 == (if t == 1 { 0i64 } else { wrap_sub_spec(y_m1, y_m2, eff_width) })
                    && d2 == (if t <= 2 { 0i64 } else { wrap_sub_spec(y_m2, if t <= 3 { anchor } else { dec[t - 4] }, eff_width) })
                    && forall|idx: int| #![trigger prev_vals@[idx]] 1 <= idx < t ==> prev_vals@[idx] == dec[idx - 1]
                }),
            decreases axis_len - t,
        {
            let pd = predict_ar2(d1, d2, coefs, eff_width);
            let pl = wrap_add(lv, pd, eff_width);
            let r_t = prev_vals[t];
            let s = wrap_add(pl, r_t, eff_width);
            prev_vals.set(t, s);
            proof {
                assert(fr[t as int] == orig_body[t as int]);
                assert(r_t == orig_body[t as int]);
                lemma_delta_ar2_decode_all_valid_ind(fr, fv, anchor, coefs, eff_width, t as int);
            }
            d2 = d1;
            d1 = wrap_sub(s, lv, eff_width);
            lv = s;
            t += 1;
        }
        proof {
            reveal(peel_layer_inverse_spec);
            let exp = peel_layer_inverse_spec(
                next_undiff.vals@,
                next_undiff.valid@,
                orig_body,
                prev_valid@,
                axis_len as nat,
                1nat,
                coefs,
                eff_width,
            );
            assert(fv[0] == prev_valid@[0]);
            assert(first_valid_from(fv, 0) == Some(0int));
            assert forall|idx: int| 0 <= idx < body_len implies prev_vals@[idx] == exp[idx] by {
                lemma_idx_div_mod_converse(idx, 0int, 1int);
                reveal(idx_div);
                reveal(idx_mod);
            };
            assert(prev_vals@ =~= exp);
        }
        return Layer {
            start_axis: p,
            vals: prev_vals,
            valid: prev_valid,
        };
    }

    if tail_len > 1
        && check_all_valid_range(prev_valid.as_slice(), 0, body_len)
        && check_all_valid_range(next_undiff.valid.as_slice(), 0, tail_len)
    {
        let mut prev_vals = body_p.vals;
        let mut j: usize = 0;
        while j < tail_len
            invariant
                0 <= j <= tail_len,
                tail_len <= body_len,
                next_undiff.vals@.len() == tail_len,
                orig_body.len() == body_len,
                prev_vals@.len() == body_len,
                forall|k: int| 0 <= k < j ==> prev_vals@[k] == next_undiff.vals@[k],
                forall|k: int| #![trigger prev_vals@[k]] tail_len <= k < body_len ==> prev_vals@[k] == orig_body[k],
            decreases tail_len - j,
        {
            prev_vals.set(j, next_undiff.vals[j]);
            j += 1;
        }
        let mut t: usize = 1;
        while t < axis_len
            invariant
                1 <= t <= axis_len,
                axis_len >= 1,
                tail_len > 1,
                body_len == axis_len * tail_len,
                next_undiff.vals@.len() == tail_len,
                next_undiff.valid@.len() == tail_len,
                orig_body.len() == body_len,
                prev_valid@.len() == body_len,
                prev_vals@.len() == body_len,
                1 <= eff_width <= 64,
                coefs.is_valid_q4(),
                forall|k: int| 0 <= k < body_len ==> #[trigger] prev_valid@[k],
                forall|k: int| 0 <= k < tail_len ==> #[trigger] next_undiff.valid@[k],
                forall|idx: int| 0 <= idx < tail_len ==> prev_vals@[idx] == next_undiff.vals@[idx],
                forall|idx: int| #![trigger prev_vals@[idx]]
                    (t as int) * (tail_len as int) <= idx < body_len ==> prev_vals@[idx] == orig_body[idx],
                forall|idx: int| #![trigger prev_vals@[idx]]
                    tail_len <= idx < (t as int) * (tail_len as int) ==> ({
                        let col = idx_mod(idx, tail_len as int);
                        let row = idx_div(idx, tail_len as int);
                        let fv = extract_fiber_bool(prev_valid@, 0, axis_len as nat, tail_len as int, col);
                        let fr = extract_fiber_i64(orig_body, 0, axis_len as nat, tail_len as int, col);
                        let st0 = DeltaAr2State { level: next_undiff.vals@[col], d1: 0, d2: 0, gap: false, coefs, width: eff_width };
                        prev_vals@[idx] == delta_ar2_fiber_decode_spec(fr, fv, st0, 1)[row - 1]
                    }),
            decreases axis_len - t,
        {
            proof {
                assert(
                    (t as nat) * (tail_len as nat) >= (tail_len as nat)
                    && (t as nat) * (tail_len as nat) - (tail_len as nat) == ((t - 1) as nat) * (tail_len as nat)
                    && (t as nat) * (tail_len as nat) + (tail_len as nat) <= (body_len as nat)
                ) by (nonlinear_arith)
                    requires 1 <= t < axis_len, tail_len > 1, body_len == axis_len * tail_len;
            }
            let row_t: usize = t * tail_len;
            let row_m1: usize = row_t - tail_len;
            if t == 1 {
                let mut i: usize = 0;
                while i < tail_len
                    invariant
                        0 <= i <= tail_len,
                        t == 1,
                        1 < axis_len,
                        row_m1 == 0,
                        row_t == tail_len,
                        tail_len > 1,
                        body_len == axis_len * tail_len,
                        row_t + tail_len <= body_len,
                        next_undiff.vals@.len() == tail_len,
                        next_undiff.valid@.len() == tail_len,
                        orig_body.len() == body_len,
                        prev_valid@.len() == body_len,
                        prev_vals@.len() == body_len,
                        1 <= eff_width <= 64,
                        coefs.is_valid_q4(),
                        forall|k: int| 0 <= k < body_len ==> #[trigger] prev_valid@[k],
                        forall|k: int| 0 <= k < tail_len ==> #[trigger] next_undiff.valid@[k],
                        forall|idx: int| 0 <= idx < tail_len ==> prev_vals@[idx] == next_undiff.vals@[idx],
                        forall|idx: int| #![trigger prev_vals@[idx]]
                            row_t + (i as int) <= idx < body_len ==> prev_vals@[idx] == orig_body[idx],
                        forall|idx: int| #![trigger prev_vals@[idx]]
                            tail_len <= idx < row_t + (i as int) ==> ({
                                let col = idx_mod(idx, tail_len as int);
                                let row = idx_div(idx, tail_len as int);
                                let fv = extract_fiber_bool(prev_valid@, 0, axis_len as nat, tail_len as int, col);
                                let fr = extract_fiber_i64(orig_body, 0, axis_len as nat, tail_len as int, col);
                                let st0 = DeltaAr2State { level: next_undiff.vals@[col], d1: 0, d2: 0, gap: false, coefs, width: eff_width };
                                prev_vals@[idx] == delta_ar2_fiber_decode_spec(fr, fv, st0, 1)[row - 1]
                            }),
                    decreases tail_len - i,
                {
                    let idx = row_t + i;
                    let lv = prev_vals[row_m1 + i];
                    let pd = predict_ar2(0, 0, coefs, eff_width);
                    let pl = wrap_add(lv, pd, eff_width);
                    let r_idx = prev_vals[idx];
                    let s = wrap_add(pl, r_idx, eff_width);
                    prev_vals.set(idx, s);
                    proof {
                        let fr = extract_fiber_i64(orig_body, 0, axis_len as nat, tail_len as int, i as int);
                        let fv = extract_fiber_bool(prev_valid@, 0, axis_len as nat, tail_len as int, i as int);
                        assert forall|k: int| 0 <= k < fv.len() implies fv[k] by {
                            let jk = k * (tail_len as int) + (i as int);
                            assert(0 <= jk < body_len) by (nonlinear_arith)
                                requires 0 <= k < axis_len, 0 <= i < tail_len, body_len == axis_len * tail_len,
                                         jk == k * (tail_len as int) + (i as int);
                        };
                        assert(r_idx == orig_body[idx as int]);
                        lemma_idx_div_mod_converse(1, i as int, tail_len as int);
                        lemma_delta_ar2_decode_all_valid_ind(fr, fv, next_undiff.vals@[i as int], coefs, eff_width, 1);
                    }
                    i += 1;
                }
            } else if t == 2 {
                let row_m2: usize = 0;
                let mut i: usize = 0;
                while i < tail_len
                    invariant
                        0 <= i <= tail_len,
                        t == 2,
                        2 < axis_len,
                        row_m2 == 0,
                        row_m1 == tail_len,
                        row_t == 2 * tail_len,
                        tail_len > 1,
                        body_len == axis_len * tail_len,
                        row_t + tail_len <= body_len,
                        next_undiff.vals@.len() == tail_len,
                        next_undiff.valid@.len() == tail_len,
                        orig_body.len() == body_len,
                        prev_valid@.len() == body_len,
                        prev_vals@.len() == body_len,
                        1 <= eff_width <= 64,
                        coefs.is_valid_q4(),
                        forall|k: int| 0 <= k < body_len ==> #[trigger] prev_valid@[k],
                        forall|k: int| 0 <= k < tail_len ==> #[trigger] next_undiff.valid@[k],
                        forall|idx: int| 0 <= idx < tail_len ==> prev_vals@[idx] == next_undiff.vals@[idx],
                        forall|idx: int| #![trigger prev_vals@[idx]]
                            row_t + (i as int) <= idx < body_len ==> prev_vals@[idx] == orig_body[idx],
                        forall|idx: int| #![trigger prev_vals@[idx]]
                            tail_len <= idx < row_t + (i as int) ==> ({
                                let col = idx_mod(idx, tail_len as int);
                                let row = idx_div(idx, tail_len as int);
                                let fv = extract_fiber_bool(prev_valid@, 0, axis_len as nat, tail_len as int, col);
                                let fr = extract_fiber_i64(orig_body, 0, axis_len as nat, tail_len as int, col);
                                let st0 = DeltaAr2State { level: next_undiff.vals@[col], d1: 0, d2: 0, gap: false, coefs, width: eff_width };
                                prev_vals@[idx] == delta_ar2_fiber_decode_spec(fr, fv, st0, 1)[row - 1]
                            }),
                    decreases tail_len - i,
                {
                    let idx = row_t + i;
                    let lv1 = prev_vals[row_m1 + i];
                    let lv2 = prev_vals[row_m2 + i];
                    let d1 = wrap_sub(lv1, lv2, eff_width);
                    let pd = predict_ar2(d1, 0, coefs, eff_width);
                    let pl = wrap_add(lv1, pd, eff_width);
                    let r_idx = prev_vals[idx];
                    let s = wrap_add(pl, r_idx, eff_width);
                    prev_vals.set(idx, s);
                    proof {
                        let fr = extract_fiber_i64(orig_body, 0, axis_len as nat, tail_len as int, i as int);
                        let fv = extract_fiber_bool(prev_valid@, 0, axis_len as nat, tail_len as int, i as int);
                        assert forall|k: int| 0 <= k < fv.len() implies fv[k] by {
                            let jk = k * (tail_len as int) + (i as int);
                            assert(0 <= jk < body_len) by (nonlinear_arith)
                                requires 0 <= k < axis_len, 0 <= i < tail_len, body_len == axis_len * tail_len,
                                         jk == k * (tail_len as int) + (i as int);
                        };
                        assert(r_idx == orig_body[idx as int]);
                        lemma_idx_div_mod_converse(1, i as int, tail_len as int);
                        lemma_idx_div_mod_converse(2, i as int, tail_len as int);
                        lemma_delta_ar2_decode_all_valid_ind(fr, fv, next_undiff.vals@[i as int], coefs, eff_width, 2);
                    }
                    i += 1;
                }
            } else {
                proof {
                    assert(
                        (row_m1 as nat) >= 2 * (tail_len as nat)
                        && (row_m1 as nat) - (tail_len as nat) == ((t - 2) as nat) * (tail_len as nat)
                        && (row_m1 as nat) - 2 * (tail_len as nat) == ((t - 3) as nat) * (tail_len as nat)
                    ) by (nonlinear_arith)
                        requires 3 <= t < axis_len, tail_len > 1, row_m1 == (t - 1) * tail_len;
                }
                let row_m2: usize = row_m1 - tail_len;
                let row_m3: usize = row_m2 - tail_len;
                let ghost pre_row_vals = prev_vals@;
                delta_ar2_inv_row_fast_inplace(
                    &mut prev_vals,
                    row_m3,
                    row_m2,
                    row_m1,
                    row_t,
                    tail_len,
                    coefs,
                    eff_width,
                );
                proof {
                    assert forall|idx: int| #![trigger prev_vals@[idx]]
                        row_t <= idx < row_t + (tail_len as int) implies ({
                            let col = idx_mod(idx, tail_len as int);
                            let row = idx_div(idx, tail_len as int);
                            let fv = extract_fiber_bool(prev_valid@, 0, axis_len as nat, tail_len as int, col);
                            let fr = extract_fiber_i64(orig_body, 0, axis_len as nat, tail_len as int, col);
                            let st0 = DeltaAr2State { level: next_undiff.vals@[col], d1: 0, d2: 0, gap: false, coefs, width: eff_width };
                            prev_vals@[idx] == delta_ar2_fiber_decode_spec(fr, fv, st0, 1)[row - 1]
                        }) by {
                        let c = idx - (row_t as int);
                        let fr = extract_fiber_i64(orig_body, 0, axis_len as nat, tail_len as int, c);
                        let fv = extract_fiber_bool(prev_valid@, 0, axis_len as nat, tail_len as int, c);
                        assert forall|k: int| 0 <= k < fv.len() implies fv[k] by {
                            let jk = k * (tail_len as int) + c;
                            assert(0 <= jk < body_len) by (nonlinear_arith)
                                requires 0 <= k < axis_len, 0 <= c < tail_len, body_len == axis_len * tail_len,
                                         jk == k * (tail_len as int) + c;
                        };
                        assert(tail_len <= row_m2 + c && row_m2 + c < row_t && row_m1 + c < row_t) by (nonlinear_arith)
                            requires 3 <= t, tail_len > 1, 0 <= c < tail_len,
                                     row_t == t * tail_len, row_m1 == (t - 1) * tail_len, row_m2 == (t - 2) * tail_len;
                        if t == 3 {
                            assert(row_m3 == 0) by (nonlinear_arith)
                                requires t == 3, row_m3 == (t - 3) * tail_len;
                        } else {
                            assert(tail_len <= row_m3 + c && row_m3 + c < row_t) by (nonlinear_arith)
                                requires 4 <= t, tail_len > 1, 0 <= c < tail_len,
                                         row_t == t * tail_len, row_m3 == (t - 3) * tail_len;
                        }
                        assert(pre_row_vals[row_t + c] == orig_body[row_t + c]);
                        lemma_idx_div_mod_converse((t - 3) as int, c, tail_len as int);
                        lemma_idx_div_mod_converse((t - 2) as int, c, tail_len as int);
                        lemma_idx_div_mod_converse((t - 1) as int, c, tail_len as int);
                        lemma_idx_div_mod_converse(t as int, c, tail_len as int);
                        lemma_delta_ar2_decode_all_valid_ind(fr, fv, next_undiff.vals@[c], coefs, eff_width, t as int);
                        assert(prev_vals@[row_t + c] == wrap_add_spec(
                            wrap_add_spec(
                                pre_row_vals[row_m1 + c],
                                predict_ar2_spec(
                                    wrap_sub_spec(pre_row_vals[row_m1 + c], pre_row_vals[row_m2 + c], eff_width),
                                    wrap_sub_spec(pre_row_vals[row_m2 + c], pre_row_vals[row_m3 + c], eff_width),
                                    coefs,
                                    eff_width,
                                ),
                                eff_width,
                            ),
                            orig_body[row_t + c],
                            eff_width,
                        ));
                    };
                }
            }
            proof {
                assert(((t + 1) as int) * (tail_len as int) == (t as int) * (tail_len as int) + (tail_len as int))
                    by (nonlinear_arith);
            }
            t += 1;
        }
        proof {
            reveal(peel_layer_inverse_spec);
            let exp = peel_layer_inverse_spec(
                next_undiff.vals@,
                next_undiff.valid@,
                orig_body,
                prev_valid@,
                axis_len as nat,
                tail_len as nat,
                coefs,
                eff_width,
            );
            assert forall|idx: int| 0 <= idx < body_len implies prev_vals@[idx] == exp[idx] by {
                lemma_idx_div_mod_props(idx, axis_len as int, tail_len as int);
                reveal(idx_div);
                reveal(idx_mod);
                let col = idx % (tail_len as int);
                let fv = extract_fiber_bool(prev_valid@, 0, axis_len as nat, tail_len as int, col);
                assert(fv[0] == prev_valid@[col]);
                assert(first_valid_from(fv, 0) == Some(0int));
                assert((idx / (tail_len as int) > 0) <==> (idx >= tail_len as int)) by (nonlinear_arith)
                    requires tail_len >= 1, 0 <= idx < body_len;
            };
            assert(prev_vals@ =~= exp);
        }
        return Layer {
            start_axis: p,
            vals: prev_vals,
            valid: prev_valid,
        };
    }

    let mut prev_vals = make_i64_zeros(body_len);
    let mut i: usize = 0;
    while i < tail_len
        invariant
            0 <= i <= tail_len,
            axis_len >= 1,
            tail_len >= 1,
            body_len == axis_len * tail_len,
            next_undiff.vals@.len() == tail_len,
            next_undiff.valid@.len() == tail_len,
            body_p.vals@.len() == body_len,
            body_p.vals@ == orig_body,
            prev_valid@.len() == body_len,
            prev_vals@.len() == body_len,
            1 <= eff_width <= 64,
            coefs.is_valid_q4(),
            forall|idx: int| #![trigger prev_vals@[idx]]
                0 <= idx < body_len && idx_mod(idx, tail_len as int) >= i as int ==> prev_vals@[idx] == 0i64,
            forall|idx: int| #![trigger prev_vals@[idx]]
                0 <= idx < body_len && 0 <= idx_mod(idx, tail_len as int) < i as int ==> ({
                    let col = idx_mod(idx, tail_len as int);
                    let t = idx_div(idx, tail_len as int);
                    let fv = extract_fiber_bool(prev_valid@, 0, axis_len as nat, tail_len as int, col);
                    let fr = extract_fiber_i64(orig_body, 0, axis_len as nat, tail_len as int, col);
                    prev_vals@[idx] == if !next_undiff.valid@[col] {
                        0i64
                    } else {
                        match first_valid_from(fv, 0) {
                            Some(t0) => {
                                if t == t0 {
                                    next_undiff.vals@[col]
                                } else if t > t0 && prev_valid@[idx] {
                                    let st0 = DeltaAr2State {
                                        level: next_undiff.vals@[col],
                                        d1: 0,
                                        d2: 0,
                                        gap: false,
                                        coefs,
                                        width: eff_width,
                                    };
                                    delta_ar2_fiber_decode_spec(fr, fv, st0, t0 + 1)[t - (t0 + 1)]
                                } else {
                                    0i64
                                }
                            }
                            None => 0i64,
                        }
                    }
                }),
        decreases tail_len - i,
    {
        peel_inverse_one_fiber(
            next_undiff,
            &body_p,
            prev_valid.as_slice(),
            &mut prev_vals,
            axis_len,
            tail_len,
            body_len,
            i,
            coefs,
            eff_width,
        );
        i += 1;
    }
    proof {
        reveal(peel_layer_inverse_spec);
        let exp = peel_layer_inverse_spec(
            next_undiff.vals@,
            next_undiff.valid@,
            orig_body,
            prev_valid@,
            axis_len as nat,
            tail_len as nat,
            coefs,
            eff_width,
        );
        assert forall|idx: int| 0 <= idx < body_len implies prev_vals@[idx] == exp[idx] by {
            lemma_idx_div_mod_props(idx, axis_len as int, tail_len as int);
            reveal(idx_div);
            reveal(idx_mod);
        };
        assert(prev_vals@ =~= exp);
    }
    Layer {
        start_axis: p,
        vals: prev_vals,
        valid: prev_valid,
    }
}

} // verus!
