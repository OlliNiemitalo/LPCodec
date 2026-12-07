//! Pure functional specifications and exact round-trip proofs for LPCodecD's ND cascade passes:
//! 1. Q4 AR(2) coefficient coding (`write_ar2_coefs` <-> `read_ar2_coefs`).
//! 2. 1D AR(2) fiber forward/inverse pass (`ar2_fiber_forward_spec` <-> `ar2_fiber_inverse_spec`).
//! 3. 1D cross-channel gain forward/inverse pass (`channel_fiber_forward_spec` <-> `channel_fiber_inverse_spec`).
//! 4. 1D Anchor + Delta + AR(2) peeling/unpeeling (`peel_fiber_forward_spec` <-> `peel_fiber_inverse_spec`).

#[cfg(verus_only)]
use crate::bitstream::is_bits;
#[cfg(verus_only)]
use crate::predictor::{
    Ar2Coefs, Ar2State, COEF_SHIFT, DeltaAr2State, lemma_ar2_step_roundtrip,
    lemma_delta_ar2_step_roundtrip, predict_ar2_spec, predict_gain_spec, sanitize_ar2_spec,
};
#[cfg(verus_only)]
use crate::subexp::{
    decode_signed_subexp_spec, in_signed_width, lemma_signed_subexp_prefix_roundtrip,
    lemma_wrap_add_sub_inverse, signed_subexp_bits, wrap_add_spec, wrap_sub_spec,
};
use vstd::prelude::*;

verus! {

/// Pure spec of `read_ar2_coefs` on bit sequence `bb` at bit offset `pos`.
#[verifier::opaque]
pub open spec fn read_ar2_coefs_spec(bb: Seq<nat>, pos: int) -> Option<(Ar2Coefs, int)> {
    if pos < 0 || pos + 1 > bb.len() {
        None
    } else if bb[pos] == 0 {
        Some((Ar2Coefs { c1: 0, c2: 0 }, pos + 1))
    } else {
        let k: u32 = (COEF_SHIFT - 1) as u32;
        match decode_signed_subexp_spec(bb, pos + 1, k, (COEF_SHIFT + 2) as u32) {
            Some((c1, p1)) => match decode_signed_subexp_spec(bb, p1, k, (COEF_SHIFT + 1) as u32) {
                Some((c2, p2)) => Some((sanitize_ar2_spec(c1 as i32, c2 as i32), p2)),
                None => None,
            },
            None => None,
        }
    }
}

/// Pure spec of the bit sequence emitted by `write_ar2_coefs`.
pub open spec fn write_ar2_coefs_bits(coefs: Option<Ar2Coefs>) -> Seq<nat> {
    match coefs {
        None => seq![0nat],
        Some(c) => {
            if c.c1 == 0 && c.c2 == 0 {
                seq![0nat]
            } else {
                let k: u32 = (COEF_SHIFT - 1) as u32;
                seq![1nat]
                    + signed_subexp_bits(c.c1 as i64, k, (COEF_SHIFT + 2) as u32)
                    + signed_subexp_bits(c.c2 as i64, k, (COEF_SHIFT + 1) as u32)
            }
        }
    }
}

/// Exact prefix-free round-trip proof for `write_ar2_coefs` -> `read_ar2_coefs_spec`!
pub proof fn lemma_ar2_coefs_prefix_roundtrip(bb: Seq<nat>, pos: int, coefs: Option<Ar2Coefs>)
    requires
        is_bits(bb),
        match coefs {
            None => true,
            Some(c) => c.is_valid_q4(),
        },
        0 <= pos,
        pos + write_ar2_coefs_bits(coefs).len() <= bb.len(),
        bb.subrange(pos, pos + write_ar2_coefs_bits(coefs).len()) =~= write_ar2_coefs_bits(coefs),
    ensures
        read_ar2_coefs_spec(bb, pos) == Some((
            match coefs {
                None => Ar2Coefs { c1: 0, c2: 0 },
                Some(c) => c,
            },
            pos + write_ar2_coefs_bits(coefs).len(),
        )),
{
    reveal(read_ar2_coefs_spec);
    let cw = write_ar2_coefs_bits(coefs);
    match coefs {
        None => {
            assert(bb[pos] == cw[0]);
        }
        Some(c) => {
            if c.c1 == 0 && c.c2 == 0 {
                assert(bb[pos] == cw[0]);
            } else {
                assert(bb[pos] == cw[0]);
                let k: u32 = (COEF_SHIFT - 1) as u32;
                let cw1 = signed_subexp_bits(c.c1 as i64, k, 6u32);
                let cw2 = signed_subexp_bits(c.c2 as i64, k, 5u32);
                assert(cw =~= seq![1nat] + cw1 + cw2);
                let c1_64: i64 = c.c1 as i64;
                let c2_64: i64 = c.c2 as i64;
                assert(in_signed_width(c1_64, 6u32)) by {
                    assert((((c1_64 as u64) << 58u32) as i64) >> 58u32 == c1_64) by (bit_vector)
                        requires -31i64 <= c1_64 && c1_64 <= 31i64;
                };
                assert(in_signed_width(c2_64, 5u32)) by {
                    assert((((c2_64 as u64) << 59u32) as i64) >> 59u32 == c2_64) by (bit_vector)
                        requires -15i64 <= c2_64 && c2_64 <= 15i64;
                };
                assert(cw.subrange(1, 1 + cw1.len() as int) =~= cw1);
                assert(bb.subrange(pos + 1, pos + 1 + cw1.len()) =~= cw1);
                lemma_signed_subexp_prefix_roundtrip(bb, pos + 1, c1_64, k, 6u32);
                assert(cw.subrange(1 + cw1.len() as int, 1 + cw1.len() as int + cw2.len() as int) =~= cw2);
                assert(bb.subrange(pos + 1 + cw1.len(), pos + 1 + cw1.len() + cw2.len()) =~= cw2);
                lemma_signed_subexp_prefix_roundtrip(bb, pos + 1 + cw1.len(), c2_64, k, 5u32);
                assert(sanitize_ar2_spec(c.c1, c.c2) == c);
            }
        }
    }
}

// =========================================================================
// 1D AR(2) Fiber Spec & Exact Round-Trip Proof
// =========================================================================

pub open spec fn ar2_state_step_encode(st: Ar2State, sample: i64, is_valid: bool) -> (Ar2State, i64) {
    if is_valid {
        let pred = predict_ar2_spec(st.x1, st.x2, st.coefs, st.width);
        let resid = wrap_sub_spec(sample, pred, st.width);
        (Ar2State { x1: sample, x2: st.x1, coefs: st.coefs, width: st.width }, resid)
    } else {
        (Ar2State { x1: 0, x2: 0, coefs: st.coefs, width: st.width }, sample)
    }
}

pub open spec fn ar2_state_step_decode(st: Ar2State, resid: i64, is_valid: bool) -> (Ar2State, i64) {
    if is_valid {
        let pred = predict_ar2_spec(st.x1, st.x2, st.coefs, st.width);
        let sample = wrap_add_spec(pred, resid, st.width);
        (Ar2State { x1: sample, x2: st.x1, coefs: st.coefs, width: st.width }, sample)
    } else {
        (Ar2State { x1: 0, x2: 0, coefs: st.coefs, width: st.width }, resid)
    }
}

/// Pure spec: run 1D AR(2) forward pass on a fiber `(f_vals, f_valid)` starting from state `st` at `t`.
pub open spec fn ar2_fiber_encode_spec(
    f_vals: Seq<i64>,
    f_valid: Seq<bool>,
    st: Ar2State,
    t: int,
) -> Seq<i64>
    decreases f_vals.len() - t,
{
    if t < 0 || t >= f_vals.len() {
        Seq::empty()
    } else {
        let (st_next, r) = ar2_state_step_encode(st, f_vals[t], f_valid[t]);
        seq![r] + ar2_fiber_encode_spec(f_vals, f_valid, st_next, t + 1)
    }
}

/// Pure spec: run 1D AR(2) inverse pass on a fiber `(r_vals, f_valid)` starting from state `st` at `t`.
pub open spec fn ar2_fiber_decode_spec(
    r_vals: Seq<i64>,
    f_valid: Seq<bool>,
    st: Ar2State,
    t: int,
) -> Seq<i64>
    decreases r_vals.len() - t,
{
    if t < 0 || t >= r_vals.len() {
        Seq::empty()
    } else {
        let (st_next, s) = ar2_state_step_decode(st, r_vals[t], f_valid[t]);
        seq![s] + ar2_fiber_decode_spec(r_vals, f_valid, st_next, t + 1)
    }
}

/// **THEOREM**: 1D AR(2) inverse fiber pass is the exact left-inverse of the forward fiber pass!
pub proof fn lemma_ar2_fiber_roundtrip(
    f_vals: Seq<i64>,
    f_valid: Seq<bool>,
    st: Ar2State,
    t: int,
)
    requires
        st.wf(),
        f_valid.len() == f_vals.len(),
        0 <= t <= f_vals.len(),
        forall|k: int| t <= k < f_vals.len() && f_valid[k] ==> in_signed_width(f_vals[k], st.width),
    ensures
        ({
            let enc_tail = ar2_fiber_encode_spec(f_vals, f_valid, st, t);
            let r_full = f_vals.subrange(0, t) + enc_tail;
            enc_tail.len() == f_vals.len() - t
                && (forall|k: int| 0 <= k < enc_tail.len() && f_valid[t + k] ==> in_signed_width(enc_tail[k], st.width))
                && ar2_fiber_decode_spec(r_full, f_valid, st, t) =~= f_vals.subrange(t, f_vals.len() as int)
        }),
    decreases f_vals.len() - t,
{
    if t < f_vals.len() {
        let (st_next, r) = ar2_state_step_encode(st, f_vals[t], f_valid[t]);
        if f_valid[t] {
            lemma_ar2_step_roundtrip(st, f_vals[t]);
            let pred = predict_ar2_spec(st.x1, st.x2, st.coefs, st.width);
            assert(in_signed_width(r, st.width)) by {
                let diff = sub(f_vals[t] as u64, pred as u64);
                let w = st.width;
                if w == 64 {
                    assert(((r as u64) as i64) == r) by (bit_vector);
                } else {
                    let sh: u32 = (64 - w) as u32;
                    assert(((((((diff << sh) as i64) >> sh) as u64) << sh) as i64) >> sh == (((diff << sh) as i64) >> sh)) by (bit_vector)
                        requires 1 <= w < 64, sh == (64 - w) as u32;
                }
            };
        }
        lemma_ar2_fiber_roundtrip(f_vals, f_valid, st_next, t + 1);
        let enc_rest = ar2_fiber_encode_spec(f_vals, f_valid, st_next, t + 1);
        let enc_tail = seq![r] + enc_rest;
        let r_full = f_vals.subrange(0, t) + enc_tail;
        let r_next = f_vals.subrange(0, t + 1) + enc_rest;
        // `ar2_fiber_decode_spec` at `t + 1` only reads indices `>= t + 1`, where `r_full` and `r_next` agree!
        lemma_ar2_decode_tail_ext(r_full, r_next, f_valid, st_next, t + 1);
        assert(r_full[t] == r);
        let (st_dec, s_dec) = ar2_state_step_decode(st, r, f_valid[t]);
        assert(st_dec == st_next);
        assert(s_dec == f_vals[t]);
        assert(seq![f_vals[t]] + f_vals.subrange(t + 1, f_vals.len() as int) =~= f_vals.subrange(t, f_vals.len() as int));
    }
}

proof fn lemma_ar2_decode_tail_ext(
    a: Seq<i64>,
    b: Seq<i64>,
    f_valid: Seq<bool>,
    st: Ar2State,
    t: int,
)
    requires
        a.len() == b.len(),
        f_valid.len() == a.len(),
        0 <= t <= a.len(),
        forall|k: int| t <= k < a.len() ==> a[k] == b[k],
    ensures
        ar2_fiber_decode_spec(a, f_valid, st, t) =~= ar2_fiber_decode_spec(b, f_valid, st, t),
    decreases a.len() - t,
{
    if t < a.len() {
        let (st_next, _) = ar2_state_step_decode(st, a[t], f_valid[t]);
        lemma_ar2_decode_tail_ext(a, b, f_valid, st_next, t + 1);
    }
}

// =========================================================================
// 1D Cross-Channel Fiber Spec & Exact Round-Trip Proof
// =========================================================================

/// Pure spec: cross-channel forward residual at slice `c` (`0 <= c < c_len`).
pub open spec fn channel_forward_elem(
    orig: Seq<i64>,
    valid: Seq<bool>,
    gains: Seq<i32>,
    eff_width: u32,
    c: int,
) -> i64 {
    if c == 0 {
        orig[0]
    } else {
        let g = gains[c - 1];
        if g != 0 && valid[c] && valid[c - 1] {
            wrap_sub_spec(orig[c], predict_gain_spec(orig[c - 1], g, eff_width), eff_width)
        } else {
            orig[c]
        }
    }
}

pub open spec fn channel_fiber_forward_spec(
    orig: Seq<i64>,
    valid: Seq<bool>,
    gains: Seq<i32>,
    eff_width: u32,
) -> Seq<i64> {
    Seq::new(orig.len(), |c: int| channel_forward_elem(orig, valid, gains, eff_width, c))
}

/// Pure spec: cross-channel inverse reconstruction at slice `c` (recursive in `c`).
pub open spec fn channel_inverse_elem(
    resid: Seq<i64>,
    valid: Seq<bool>,
    gains: Seq<i32>,
    eff_width: u32,
    c: int,
) -> i64
    decreases c,
{
    if c <= 0 {
        resid[0]
    } else {
        let g = gains[c - 1];
        if g != 0 && valid[c] && valid[c - 1] {
            let prev = channel_inverse_elem(resid, valid, gains, eff_width, c - 1);
            wrap_add_spec(resid[c], predict_gain_spec(prev, g, eff_width), eff_width)
        } else {
            resid[c]
        }
    }
}

pub open spec fn channel_fiber_inverse_spec(
    resid: Seq<i64>,
    valid: Seq<bool>,
    gains: Seq<i32>,
    eff_width: u32,
) -> Seq<i64> {
    Seq::new(resid.len(), |c: int| channel_inverse_elem(resid, valid, gains, eff_width, c))
}

/// **THEOREM**: 1D cross-channel inverse pass is the exact left-inverse of the forward pass!
pub proof fn lemma_channel_fiber_roundtrip(
    orig: Seq<i64>,
    valid: Seq<bool>,
    gains: Seq<i32>,
    eff_width: u32,
)
    requires
        orig.len() >= 2,
        valid.len() == orig.len(),
        gains.len() >= orig.len() - 1,
        1 <= eff_width <= 64,
        forall|c: int| 0 <= c < orig.len() && valid[c] ==> in_signed_width(orig[c], eff_width),
    ensures
        ({
            let resid = channel_fiber_forward_spec(orig, valid, gains, eff_width);
            (forall|c: int| 0 <= c < orig.len() && valid[c] ==> in_signed_width(resid[c], eff_width))
                && channel_fiber_inverse_spec(resid, valid, gains, eff_width) =~= orig
        }),
{
    let resid = channel_fiber_forward_spec(orig, valid, gains, eff_width);
    assert forall|c: int| 0 <= c < orig.len() && valid[c] implies in_signed_width(resid[c], eff_width) by {
        if c > 0 && gains[c - 1] != 0 && valid[c - 1] {
            let pred = predict_gain_spec(orig[c - 1], gains[c - 1], eff_width);
            let diff = sub(orig[c] as u64, pred as u64);
            let r = resid[c];
            if eff_width == 64 {
                assert(((r as u64) as i64) == r) by (bit_vector);
            } else {
                let sh: u32 = (64 - eff_width) as u32;
                assert(((((((diff << sh) as i64) >> sh) as u64) << sh) as i64) >> sh == (((diff << sh) as i64) >> sh)) by (bit_vector)
                    requires 1 <= eff_width < 64, sh == (64 - eff_width) as u32;
            }
        }
    };
    assert forall|c: int| 0 <= c < orig.len() implies channel_inverse_elem(resid, valid, gains, eff_width, c) == orig[c] by {
        lemma_channel_elem_roundtrip(orig, resid, valid, gains, eff_width, c);
    };
}

proof fn lemma_channel_elem_roundtrip(
    orig: Seq<i64>,
    resid: Seq<i64>,
    valid: Seq<bool>,
    gains: Seq<i32>,
    eff_width: u32,
    c: int,
)
    requires
        0 <= c < orig.len(),
        orig.len() >= 2,
        valid.len() == orig.len(),
        gains.len() >= orig.len() - 1,
        1 <= eff_width <= 64,
        forall|k: int| 0 <= k < orig.len() && valid[k] ==> in_signed_width(orig[k], eff_width),
        resid =~= channel_fiber_forward_spec(orig, valid, gains, eff_width),
    ensures
        channel_inverse_elem(resid, valid, gains, eff_width, c) == orig[c],
    decreases c,
{
    if c > 0 {
        let g = gains[c - 1];
        if g != 0 && valid[c] && valid[c - 1] {
            lemma_channel_elem_roundtrip(orig, resid, valid, gains, eff_width, c - 1);
            let pred = predict_gain_spec(orig[c - 1], g, eff_width);
            lemma_wrap_add_sub_inverse(orig[c], pred, eff_width);
        }
    }
}

// =========================================================================
// 1D Anchor + Delta + AR(2) Peel/Unpeel Fiber Spec & Exact Round-Trip Proof
// =========================================================================

pub open spec fn delta_ar2_step_encode(st: DeltaAr2State, sample: i64, is_valid: bool) -> (DeltaAr2State, i64) {
    if is_valid {
        let pred_delta = predict_ar2_spec(st.d1, st.d2, st.coefs, st.width);
        let pred_level = wrap_add_spec(st.level, pred_delta, st.width);
        let resid = wrap_sub_spec(sample, pred_level, st.width);
        let new_d1 = if st.gap { 0 } else { wrap_add_spec(pred_delta, resid, st.width) };
        (
            DeltaAr2State {
                level: sample,
                d1: new_d1,
                d2: st.d1,
                gap: false,
                coefs: st.coefs,
                width: st.width,
            },
            resid,
        )
    } else {
        (
            DeltaAr2State {
                level: st.level,
                d1: 0,
                d2: 0,
                gap: true,
                coefs: st.coefs,
                width: st.width,
            },
            0i64,
        )
    }
}

pub open spec fn delta_ar2_step_decode(st: DeltaAr2State, resid: i64, is_valid: bool) -> (DeltaAr2State, i64) {
    if is_valid {
        let pred_delta = predict_ar2_spec(st.d1, st.d2, st.coefs, st.width);
        let pred_level = wrap_add_spec(st.level, pred_delta, st.width);
        let sample = wrap_add_spec(pred_level, resid, st.width);
        let new_d1 = if st.gap { 0 } else { wrap_add_spec(pred_delta, resid, st.width) };
        (
            DeltaAr2State {
                level: sample,
                d1: new_d1,
                d2: st.d1,
                gap: false,
                coefs: st.coefs,
                width: st.width,
            },
            sample,
        )
    } else {
        (
            DeltaAr2State {
                level: st.level,
                d1: 0,
                d2: 0,
                gap: true,
                coefs: st.coefs,
                width: st.width,
            },
            0i64,
        )
    }
}

pub open spec fn delta_ar2_fiber_encode_spec(
    f_vals: Seq<i64>,
    f_valid: Seq<bool>,
    st: DeltaAr2State,
    t: int,
) -> Seq<i64>
    decreases f_vals.len() - t,
{
    if t < 0 || t >= f_vals.len() {
        Seq::empty()
    } else {
        let (st_next, r) = delta_ar2_step_encode(st, f_vals[t], f_valid[t]);
        seq![r] + delta_ar2_fiber_encode_spec(f_vals, f_valid, st_next, t + 1)
    }
}

pub open spec fn delta_ar2_fiber_decode_spec(
    r_vals: Seq<i64>,
    f_valid: Seq<bool>,
    st: DeltaAr2State,
    t: int,
) -> Seq<i64>
    decreases r_vals.len() - t,
{
    if t < 0 || t >= r_vals.len() {
        Seq::empty()
    } else {
        let (st_next, s) = delta_ar2_step_decode(st, r_vals[t], f_valid[t]);
        seq![s] + delta_ar2_fiber_decode_spec(r_vals, f_valid, st_next, t + 1)
    }
}

/// **THEOREM**: 1D Anchor+Delta+AR(2) unpeel fiber pass is the exact left-inverse of the peel fiber pass
/// on all valid positions `k >= t`!
pub proof fn lemma_delta_ar2_fiber_roundtrip(
    f_vals: Seq<i64>,
    f_valid: Seq<bool>,
    st: DeltaAr2State,
    t: int,
)
    requires
        st.wf(),
        f_valid.len() == f_vals.len(),
        0 <= t <= f_vals.len(),
        forall|k: int| t <= k < f_vals.len() && f_valid[k] ==> in_signed_width(f_vals[k], st.width),
    ensures
        ({
            let enc_tail = delta_ar2_fiber_encode_spec(f_vals, f_valid, st, t);
            let r_full = f_vals.subrange(0, t) + enc_tail;
            let dec_tail = delta_ar2_fiber_decode_spec(r_full, f_valid, st, t);
            enc_tail.len() == f_vals.len() - t
                && dec_tail.len() == f_vals.len() - t
                && (forall|k: int| 0 <= k < enc_tail.len() && f_valid[t + k] ==> in_signed_width(enc_tail[k], st.width))
                && (forall|k: int| 0 <= k < dec_tail.len() && f_valid[t + k] ==> dec_tail[k] == f_vals[t + k])
        }),
    decreases f_vals.len() - t,
{
    if t < f_vals.len() {
        let (st_next, r) = delta_ar2_step_encode(st, f_vals[t], f_valid[t]);
        if f_valid[t] {
            lemma_delta_ar2_step_roundtrip(st, f_vals[t]);
            let pred_delta = predict_ar2_spec(st.d1, st.d2, st.coefs, st.width);
            let pred_level = wrap_add_spec(st.level, pred_delta, st.width);
            assert(in_signed_width(r, st.width)) by {
                let diff = sub(f_vals[t] as u64, pred_level as u64);
                let w = st.width;
                if w == 64 {
                    assert(((r as u64) as i64) == r) by (bit_vector);
                } else {
                    let sh: u32 = (64 - w) as u32;
                    assert(((((((diff << sh) as i64) >> sh) as u64) << sh) as i64) >> sh == (((diff << sh) as i64) >> sh)) by (bit_vector)
                        requires 1 <= w < 64, sh == (64 - w) as u32;
                }
            };
        }
        lemma_delta_ar2_fiber_roundtrip(f_vals, f_valid, st_next, t + 1);
        let enc_rest = delta_ar2_fiber_encode_spec(f_vals, f_valid, st_next, t + 1);
        let enc_tail = seq![r] + enc_rest;
        let r_full = f_vals.subrange(0, t) + enc_tail;
        let r_next = f_vals.subrange(0, t + 1) + enc_rest;
        lemma_delta_ar2_decode_tail_ext(r_full, r_next, f_valid, st_next, t + 1);
        assert(r_full[t] == r);
        let (st_dec, s_dec) = delta_ar2_step_decode(st, r, f_valid[t]);
        assert(st_dec == st_next);
        if f_valid[t] {
            assert(s_dec == f_vals[t]);
        }
    }
}

proof fn lemma_delta_ar2_decode_tail_ext(
    a: Seq<i64>,
    b: Seq<i64>,
    f_valid: Seq<bool>,
    st: DeltaAr2State,
    t: int,
)
    requires
        a.len() == b.len(),
        f_valid.len() == a.len(),
        0 <= t <= a.len(),
        forall|k: int| t <= k < a.len() ==> a[k] == b[k],
    ensures
        delta_ar2_fiber_decode_spec(a, f_valid, st, t) =~= delta_ar2_fiber_decode_spec(b, f_valid, st, t),
    decreases a.len() - t,
{
    if t < a.len() {
        let (st_next, _) = delta_ar2_step_decode(st, a[t], f_valid[t]);
        lemma_delta_ar2_decode_tail_ext(a, b, f_valid, st_next, t + 1);
    }
}

// =========================================================================
// Full-Layer Pointwise Specs & Exact Round-Trip Theorems
// =========================================================================

/// Extract fiber `(o, i)` of length `axis_len` with stride `inner` and block `axis_len * inner`.
pub open spec fn extract_fiber_i64(
    vals: Seq<i64>,
    base: int,
    axis_len: nat,
    inner: int,
    i: int,
) -> Seq<i64> {
    Seq::new(axis_len, |t: int| vals[base + t * inner + i])
}

pub open spec fn extract_fiber_bool(
    valid: Seq<bool>,
    base: int,
    axis_len: nat,
    inner: int,
    i: int,
) -> Seq<bool> {
    Seq::new(axis_len, |t: int| valid[base + t * inner + i])
}

/// Full-layer AR(2) forward spec (exact pointwise decomposition into disjoint fibers).
#[verifier::opaque]
pub open spec fn ar2_layer_forward_spec(
    vals: Seq<i64>,
    valid: Seq<bool>,
    axis_len: nat,
    inner: nat,
    coefs: Ar2Coefs,
    eff_width: u32,
) -> Seq<i64> {
    if coefs.c1 == 0 && coefs.c2 == 0 || axis_len == 0 || inner == 0 {
        vals
    } else {
        let block: int = (axis_len * inner) as int;
        let outer: int = (vals.len() as int) / block;
        let st0 = Ar2State { x1: 0, x2: 0, coefs, width: eff_width };
        Seq::new(vals.len(), |idx: int| {
            let o = idx / block;
            let rem = idx % block;
            let t = rem / (inner as int);
            let i = rem % (inner as int);
            if o < outer {
                let f_vals = extract_fiber_i64(vals, o * block, axis_len, inner as int, i);
                let f_valid = extract_fiber_bool(valid, o * block, axis_len, inner as int, i);
                ar2_fiber_encode_spec(f_vals, f_valid, st0, 0)[t]
            } else {
                vals[idx]
            }
        })
    }
}

/// Full-layer AR(2) inverse spec (exact pointwise decomposition into disjoint fibers).
#[verifier::opaque]
pub open spec fn ar2_layer_inverse_spec(
    rvals: Seq<i64>,
    valid: Seq<bool>,
    axis_len: nat,
    inner: nat,
    coefs: Ar2Coefs,
    eff_width: u32,
) -> Seq<i64> {
    if coefs.c1 == 0 && coefs.c2 == 0 || axis_len == 0 || inner == 0 {
        rvals
    } else {
        let block: int = (axis_len * inner) as int;
        let outer: int = (rvals.len() as int) / block;
        let st0 = Ar2State { x1: 0, x2: 0, coefs, width: eff_width };
        Seq::new(rvals.len(), |idx: int| {
            let o = idx / block;
            let rem = idx % block;
            let t = rem / (inner as int);
            let i = rem % (inner as int);
            if o < outer {
                let f_vals = extract_fiber_i64(rvals, o * block, axis_len, inner as int, i);
                let f_valid = extract_fiber_bool(valid, o * block, axis_len, inner as int, i);
                ar2_fiber_decode_spec(f_vals, f_valid, st0, 0)[t]
            } else {
                rvals[idx]
            }
        })
    }
}

/// Helper: unique fiber index `(o, t, i)` recovery from `idx = o * (axis_len * inner) + t * inner + i`.
pub proof fn lemma_fiber_coords(o: int, t: int, i: int, axis_len: nat, inner: nat)
    requires
        o >= 0,
        0 <= t < axis_len,
        0 <= i < inner,
    ensures
        ({
            let block: int = (axis_len * inner) as int;
            let idx: int = o * block + t * (inner as int) + i;
            block >= 1
                && idx / block == o
                && idx % block == t * (inner as int) + i
                && (idx % block) / (inner as int) == t
                && (idx % block) % (inner as int) == i
        }),
{
    let block: int = (axis_len * inner) as int;
    let rem: int = t * (inner as int) + i;
    let idx: int = o * block + rem;
    assert(block >= 1 && 0 <= rem < block) by (nonlinear_arith)
        requires 0 <= t < axis_len, 0 <= i < inner, block == (axis_len * inner) as int, rem == t * (inner as int) + i;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(idx, block, o, rem);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(rem, inner as int, t, i);
}

/// **THEOREM**: Full-layer AR(2) inverse is the exact left-inverse of full-layer AR(2) forward!
pub proof fn lemma_ar2_layer_roundtrip(
    vals: Seq<i64>,
    valid: Seq<bool>,
    axis_len: nat,
    inner: nat,
    coefs: Ar2Coefs,
    eff_width: u32,
)
    requires
        valid.len() == vals.len(),
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
        forall|idx: int| 0 <= idx < vals.len() && valid[idx] ==> in_signed_width(vals[idx], eff_width),
    ensures
        ({
            let enc = ar2_layer_forward_spec(vals, valid, axis_len, inner, coefs, eff_width);
            enc.len() == vals.len()
                && (forall|idx: int| 0 <= idx < enc.len() && valid[idx] ==> in_signed_width(enc[idx], eff_width))
                && ar2_layer_inverse_spec(enc, valid, axis_len, inner, coefs, eff_width) =~= vals
        }),
{
    reveal(ar2_layer_forward_spec);
    reveal(ar2_layer_inverse_spec);
    let enc = ar2_layer_forward_spec(vals, valid, axis_len, inner, coefs, eff_width);
    let dec = ar2_layer_inverse_spec(enc, valid, axis_len, inner, coefs, eff_width);
    if !(coefs.c1 == 0 && coefs.c2 == 0 || axis_len == 0 || inner == 0) {
        let block: int = (axis_len * inner) as int;
        let outer: int = (vals.len() as int) / block;
        let st0 = Ar2State { x1: 0, x2: 0, coefs, width: eff_width };
        assert forall|idx: int| 0 <= idx < vals.len() implies
            (valid[idx] ==> in_signed_width(enc[idx], eff_width)) && dec[idx] == vals[idx]
        by {
            assert(block >= 1) by (nonlinear_arith)
                requires axis_len >= 1, inner >= 1, block == (axis_len * inner) as int;
            let o = idx / block;
            let rem = idx % block;
            let t = rem / (inner as int);
            let i = rem % (inner as int);
            assert(0 <= rem < block && 0 <= t < axis_len && 0 <= i < inner) by (nonlinear_arith)
                requires block == (axis_len * inner) as int, axis_len >= 1, inner >= 1, rem == idx % block, t == rem / (inner as int), i == rem % (inner as int);
            if o < outer {
                let f_vals = extract_fiber_i64(vals, o * block, axis_len, inner as int, i);
                let f_valid = extract_fiber_bool(valid, o * block, axis_len, inner as int, i);
                assert forall|k: int| 0 <= k < axis_len && f_valid[k] implies in_signed_width(f_vals[k], eff_width) by {
                    assert(o * block + k * (inner as int) + i < vals.len()) by (nonlinear_arith)
                        requires o < outer, outer == (vals.len() as int) / block, block == (axis_len * inner) as int, 0 <= k < axis_len, 0 <= i < inner;
                };
                lemma_ar2_fiber_roundtrip(f_vals, f_valid, st0, 0);
                let f_enc = extract_fiber_i64(enc, o * block, axis_len, inner as int, i);
                assert(f_enc =~= ar2_fiber_encode_spec(f_vals, f_valid, st0, 0)) by {
                    assert forall|k: int| 0 <= k < axis_len implies f_enc[k] == ar2_fiber_encode_spec(f_vals, f_valid, st0, 0)[k] by {
                        let idx_k = o * block + k * (inner as int) + i;
                        assert(0 <= idx_k < vals.len()) by (nonlinear_arith)
                            requires 0 <= o < outer, outer == (vals.len() as int) / block, block == (axis_len * inner) as int, 0 <= k < axis_len, 0 <= i < inner, idx_k == o * block + k * (inner as int) + i;
                        lemma_fiber_coords(o, k, i, axis_len, inner);
                        assert(f_enc[k] == enc[idx_k]);
                    };
                };
                assert(f_vals.subrange(0, 0) + f_enc =~= f_enc);
                assert(f_vals.subrange(0, axis_len as int) =~= f_vals);
                assert(dec[idx] == f_vals[t]);
                assert(idx == o * block + t * (inner as int) + i) by (nonlinear_arith)
                    requires o == idx / block, rem == idx % block, t == rem / (inner as int), i == rem % (inner as int), block >= 1, inner >= 1;
            }
        };
    }
}

/// Full-layer cross-channel forward spec.
#[verifier::opaque]
pub open spec fn channel_layer_forward_spec(
    vals: Seq<i64>,
    valid: Seq<bool>,
    c_len: nat,
    gains: Seq<i32>,
    eff_width: u32,
) -> Seq<i64> {
    if c_len < 2 {
        vals
    } else {
        let outer: int = (vals.len() as int) / (c_len as int);
        Seq::new(vals.len(), |idx: int| {
            let o = idx / (c_len as int);
            let c = idx % (c_len as int);
            if o < outer {
                let f_vals = vals.subrange(o * (c_len as int), (o + 1) * (c_len as int));
                let f_valid = valid.subrange(o * (c_len as int), (o + 1) * (c_len as int));
                channel_fiber_forward_spec(f_vals, f_valid, gains, eff_width)[c]
            } else {
                vals[idx]
            }
        })
    }
}

/// Full-layer cross-channel inverse spec.
#[verifier::opaque]
pub open spec fn channel_layer_inverse_spec(
    rvals: Seq<i64>,
    valid: Seq<bool>,
    c_len: nat,
    gains: Seq<i32>,
    eff_width: u32,
) -> Seq<i64> {
    if c_len < 2 {
        rvals
    } else {
        let outer: int = (rvals.len() as int) / (c_len as int);
        Seq::new(rvals.len(), |idx: int| {
            let o = idx / (c_len as int);
            let c = idx % (c_len as int);
            if o < outer {
                let f_vals = rvals.subrange(o * (c_len as int), (o + 1) * (c_len as int));
                let f_valid = valid.subrange(o * (c_len as int), (o + 1) * (c_len as int));
                channel_fiber_inverse_spec(f_vals, f_valid, gains, eff_width)[c]
            } else {
                rvals[idx]
            }
        })
    }
}

/// **THEOREM**: Full-layer cross-channel inverse is the exact left-inverse of full-layer forward!
pub proof fn lemma_channel_layer_roundtrip(
    vals: Seq<i64>,
    valid: Seq<bool>,
    c_len: nat,
    gains: Seq<i32>,
    eff_width: u32,
)
    requires
        valid.len() == vals.len(),
        c_len >= 2,
        gains.len() >= c_len - 1,
        1 <= eff_width <= 64,
        forall|idx: int| #![auto] 0 <= idx < vals.len() && valid[idx] ==> in_signed_width(vals[idx], eff_width),
    ensures
        ({
            let enc = channel_layer_forward_spec(vals, valid, c_len, gains, eff_width);
            enc.len() == vals.len()
                && (forall|idx: int| #![auto] 0 <= idx < enc.len() && valid[idx] ==> in_signed_width(enc[idx], eff_width))
                && channel_layer_inverse_spec(enc, valid, c_len, gains, eff_width) =~= vals
        }),
{
    reveal(channel_layer_forward_spec);
    reveal(channel_layer_inverse_spec);
    let enc = channel_layer_forward_spec(vals, valid, c_len, gains, eff_width);
    let dec = channel_layer_inverse_spec(enc, valid, c_len, gains, eff_width);
    let outer: int = (vals.len() as int) / (c_len as int);
    assert forall|idx: int| 0 <= idx < vals.len() implies
        (valid[idx] ==> in_signed_width(enc[idx], eff_width)) && dec[idx] == vals[idx]
    by {
        let o = idx / (c_len as int);
        let c = idx % (c_len as int);
        if o < outer {
            assert(0 <= o && 0 <= o * (c_len as int) && o * (c_len as int) + (c_len as int) == (o + 1) * (c_len as int) && (o + 1) * (c_len as int) <= vals.len()) by (nonlinear_arith)
                requires 0 <= idx, o == idx / (c_len as int), o < outer, outer == (vals.len() as int) / (c_len as int), c_len >= 2;
            let f_vals = vals.subrange(o * (c_len as int), (o + 1) * (c_len as int));
            let f_valid = valid.subrange(o * (c_len as int), (o + 1) * (c_len as int));
            assert forall|k: int| 0 <= k < c_len && f_valid[k] implies in_signed_width(f_vals[k], eff_width) by {
                assert(0 <= o * (c_len as int) + k && o * (c_len as int) + k < (o + 1) * (c_len as int)) by (nonlinear_arith)
                    requires o >= 0, 0 <= k < c_len;
                assert(f_vals[k] == vals[o * (c_len as int) + k]);
                assert(f_valid[k] == valid[o * (c_len as int) + k]);
            };
            lemma_channel_fiber_roundtrip(f_vals, f_valid, gains, eff_width);
            let f_enc = enc.subrange(o * (c_len as int), (o + 1) * (c_len as int));
            assert(f_enc =~= channel_fiber_forward_spec(f_vals, f_valid, gains, eff_width)) by {
                assert forall|k: int| 0 <= k < c_len implies f_enc[k] == channel_fiber_forward_spec(f_vals, f_valid, gains, eff_width)[k] by {
                    let idx_k = o * (c_len as int) + k;
                    assert(0 <= idx_k < vals.len());
                    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(idx_k, c_len as int, o, k);
                    assert(f_enc[k] == enc[idx_k]);
                };
            };
            assert(dec[idx] == f_vals[c]);
            assert(idx == o * (c_len as int) + c) by (nonlinear_arith)
                requires o == idx / (c_len as int), c == idx % (c_len as int), c_len >= 2;
        }
    };
}

/// First valid index `t0` in fiber `f_valid[start..]` (`None` if all false).
pub open spec fn first_valid_from(f_valid: Seq<bool>, start: int) -> Option<int>
    decreases f_valid.len() - start,
{
    if start < 0 || start >= f_valid.len() {
        None
    } else if f_valid[start] {
        Some(start)
    } else {
        first_valid_from(f_valid, start + 1)
    }
}

/// Full-layer peel forward spec: returns `(next_vals, next_valid, body_vals, body_valid)`.
#[verifier::opaque]
pub open spec fn peel_layer_forward_spec(
    vals: Seq<i64>,
    valid: Seq<bool>,
    axis_len: nat,
    tail_len: nat,
    coefs: Ar2Coefs,
    eff_width: u32,
) -> (Seq<i64>, Seq<bool>, Seq<i64>, Seq<bool>) {
    let body_len: nat = axis_len * tail_len;
    let next_valid = Seq::new(tail_len, |i: int| {
        let fv = extract_fiber_bool(valid, 0, axis_len, tail_len as int, i);
        first_valid_from(fv, 0).is_some()
    });
    let next_vals = Seq::new(tail_len, |i: int| {
        let fv = extract_fiber_bool(valid, 0, axis_len, tail_len as int, i);
        match first_valid_from(fv, 0) {
            Some(t0) => vals[t0 * (tail_len as int) + i],
            None => 0i64,
        }
    });
    let body_valid = Seq::new(body_len, |idx: int| {
        let t = idx / (tail_len as int);
        let i = idx % (tail_len as int);
        let fv = extract_fiber_bool(valid, 0, axis_len, tail_len as int, i);
        match first_valid_from(fv, 0) {
            Some(t0) => t > t0 && valid[idx],
            None => false,
        }
    });
    let body_vals = Seq::new(body_len, |idx: int| {
        let t = idx / (tail_len as int);
        let i = idx % (tail_len as int);
        let fv = extract_fiber_bool(valid, 0, axis_len, tail_len as int, i);
        let fx = extract_fiber_i64(vals, 0, axis_len, tail_len as int, i);
        match first_valid_from(fv, 0) {
            Some(t0) => {
                if t > t0 && valid[idx] {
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
    });
    (next_vals, next_valid, body_vals, body_valid)
}

/// Full-layer peel inverse spec: reconstructs `prev_vals` from `(next_vals, next_valid, body_vals, prev_valid)`.
#[verifier::opaque]
pub open spec fn peel_layer_inverse_spec(
    next_vals: Seq<i64>,
    next_valid: Seq<bool>,
    body_vals: Seq<i64>,
    prev_valid: Seq<bool>,
    axis_len: nat,
    tail_len: nat,
    coefs: Ar2Coefs,
    eff_width: u32,
) -> Seq<i64> {
    let body_len: nat = axis_len * tail_len;
    Seq::new(body_len, |idx: int| {
        let t = idx / (tail_len as int);
        let i = idx % (tail_len as int);
        if !next_valid[i] {
            0i64
        } else {
            let fv = extract_fiber_bool(prev_valid, 0, axis_len, tail_len as int, i);
            let fr = extract_fiber_i64(body_vals, 0, axis_len, tail_len as int, i);
            match first_valid_from(fv, 0) {
                Some(t0) => {
                    if t == t0 {
                        next_vals[i]
                    } else if t > t0 && prev_valid[idx] {
                        let st0 = DeltaAr2State {
                            level: next_vals[i],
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
    })
}

pub proof fn lemma_first_valid_bounds(fv: Seq<bool>, start: int)
    requires
        0 <= start <= fv.len(),
    ensures
        match first_valid_from(fv, start) {
            Some(t0) => start <= t0 < fv.len() && fv[t0] && (forall|k: int| start <= k < t0 ==> !fv[k]),
            None => forall|k: int| start <= k < fv.len() ==> !fv[k],
        },
    decreases fv.len() - start,
{
    if start < fv.len() && !fv[start] {
        lemma_first_valid_bounds(fv, start + 1);
    }
}

/// **THEOREM**: Full-layer peel inverse is the exact left-inverse of full-layer peel forward
/// on all valid positions!
pub proof fn lemma_peel_layer_roundtrip(
    vals: Seq<i64>,
    valid: Seq<bool>,
    axis_len: nat,
    tail_len: nat,
    coefs: Ar2Coefs,
    eff_width: u32,
)
    requires
        axis_len >= 1,
        tail_len >= 1,
        vals.len() == axis_len * tail_len,
        valid.len() == axis_len * tail_len,
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
        forall|idx: int| #![auto] 0 <= idx < vals.len() && valid[idx] ==> in_signed_width(vals[idx], eff_width),
    ensures
        ({
            let (next_vals, next_valid, body_vals, body_valid) =
                peel_layer_forward_spec(vals, valid, axis_len, tail_len, coefs, eff_width);
            let dec = peel_layer_inverse_spec(
                next_vals, next_valid, body_vals, valid, axis_len, tail_len, coefs, eff_width,
            );
            (forall|i: int| #![auto] 0 <= i < tail_len && next_valid[i] ==> in_signed_width(next_vals[i], eff_width))
                && (forall|idx: int| #![auto] 0 <= idx < body_vals.len() && body_valid[idx] ==> in_signed_width(body_vals[idx], eff_width))
                && (forall|idx: int| 0 <= idx < vals.len() && valid[idx] ==> dec[idx] == vals[idx])
                && next_vals.len() == tail_len
                && next_valid.len() == tail_len
                && body_vals.len() == axis_len * tail_len
                && body_valid.len() == axis_len * tail_len
                && (next_valid, body_valid) == peel_validity_masks_spec(valid, axis_len, tail_len)
                && eq_on_valid(dec, vals, valid)
        }),
{
    reveal(peel_layer_forward_spec);
    reveal(peel_layer_inverse_spec);
    reveal(peel_validity_masks_spec);
    reveal(eq_on_valid);
    let (next_vals, next_valid, body_vals, body_valid) =
        peel_layer_forward_spec(vals, valid, axis_len, tail_len, coefs, eff_width);
    let dec = peel_layer_inverse_spec(
        next_vals, next_valid, body_vals, valid, axis_len, tail_len, coefs, eff_width,
    );
    assert forall|i: int| 0 <= i < tail_len && next_valid[i] implies in_signed_width(next_vals[i], eff_width) by {
        let fv = extract_fiber_bool(valid, 0, axis_len, tail_len as int, i);
        lemma_first_valid_bounds(fv, 0);
        let t0 = first_valid_from(fv, 0).unwrap();
        assert(0 <= t0 * (tail_len as int) + i < vals.len()) by (nonlinear_arith)
            requires 0 <= t0 < axis_len, 0 <= i < tail_len, vals.len() == axis_len * tail_len;
    };
    assert forall|idx: int| 0 <= idx < vals.len() implies
        (body_valid[idx] ==> in_signed_width(body_vals[idx], eff_width))
        && (valid[idx] ==> dec[idx] == vals[idx])
    by {
        let t = idx / (tail_len as int);
        let i = idx % (tail_len as int);
        assert(0 <= t < axis_len && 0 <= i < tail_len && idx == t * (tail_len as int) + i) by (nonlinear_arith)
            requires 0 <= idx < axis_len * tail_len, tail_len >= 1, t == idx / (tail_len as int), i == idx % (tail_len as int);
        let fv = extract_fiber_bool(valid, 0, axis_len, tail_len as int, i);
        let fx = extract_fiber_i64(vals, 0, axis_len, tail_len as int, i);
        lemma_first_valid_bounds(fv, 0);
        match first_valid_from(fv, 0) {
            None => {
                assert(!fv[t]);
                assert(!valid[idx]);
            }
            Some(t0) => {
                assert(next_valid[i]);
                assert(next_vals[i] == fx[t0]);
                if t == t0 {
                    assert(dec[idx] == fx[t0]);
                } else if t > t0 && valid[idx] {
                    let st0 = DeltaAr2State {
                        level: fx[t0],
                        d1: 0,
                        d2: 0,
                        gap: false,
                        coefs,
                        width: eff_width,
                    };
                    assert forall|k: int| t0 + 1 <= k < axis_len && fv[k] implies in_signed_width(fx[k], eff_width) by {
                        assert(0 <= k * (tail_len as int) + i < vals.len()) by (nonlinear_arith)
                            requires 0 <= k < axis_len, 0 <= i < tail_len, vals.len() == axis_len * tail_len;
                    };
                    lemma_delta_ar2_fiber_roundtrip(fx, fv, st0, t0 + 1);
                    let fr = extract_fiber_i64(body_vals, 0, axis_len, tail_len as int, i);
                    let enc_tail = delta_ar2_fiber_encode_spec(fx, fv, st0, t0 + 1);
                    let r_full = fx.subrange(0, t0 + 1) + enc_tail;
                    assert forall|k: int| t0 + 1 <= k < axis_len implies fr[k] == r_full[k] by {
                        let idx_k = k * (tail_len as int) + i;
                        assert(0 <= idx_k < body_vals.len()) by (nonlinear_arith)
                            requires 0 <= k < axis_len, 0 <= i < tail_len, body_vals.len() == axis_len * tail_len, idx_k == k * (tail_len as int) + i;
                        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(idx_k, tail_len as int, k, i);
                        assert(fr[k] == body_vals[idx_k]);
                        if !fv[k] {
                            lemma_delta_ar2_encode_invalid_zero(fx, fv, st0, t0 + 1, k);
                        }
                    };
                    lemma_delta_ar2_decode_tail_ext(fr, r_full, fv, st0, t0 + 1);
                    assert(dec[idx] == fx[t]);
                } else if valid[idx] {
                    // t < t0 contradicts first_valid_from!
                    assert(!fv[t]);
                    assert(false);
                }
            }
        }
    };
}

proof fn lemma_delta_ar2_encode_invalid_zero(
    f_vals: Seq<i64>,
    f_valid: Seq<bool>,
    st: DeltaAr2State,
    t: int,
    k: int,
)
    requires
        f_valid.len() == f_vals.len(),
        0 <= t <= k < f_vals.len(),
        !f_valid[k],
    ensures
        delta_ar2_fiber_encode_spec(f_vals, f_valid, st, t).len() == f_vals.len() - t,
        delta_ar2_fiber_encode_spec(f_vals, f_valid, st, t)[k - t] == 0i64,
    decreases k - t,
{
    if t < k {
        let (st_next, r) = delta_ar2_step_encode(st, f_vals[t], f_valid[t]);
        lemma_delta_ar2_encode_invalid_zero(f_vals, f_valid, st_next, t + 1, k);
        assert(delta_ar2_fiber_encode_spec(f_vals, f_valid, st, t)
            =~= seq![r] + delta_ar2_fiber_encode_spec(f_vals, f_valid, st_next, t + 1));
    } else {
        assert(t == k);
        assert(!f_valid[t]);
        lemma_delta_ar2_encode_len(f_vals, f_valid, st, t);
        let (st_next, r) = delta_ar2_step_encode(st, f_vals[t], f_valid[t]);
        assert(r == 0i64);
        assert(delta_ar2_fiber_encode_spec(f_vals, f_valid, st, t)
            =~= seq![r] + delta_ar2_fiber_encode_spec(f_vals, f_valid, st_next, t + 1));
    }
}

pub proof fn lemma_delta_ar2_encode_len(f_vals: Seq<i64>, f_valid: Seq<bool>, st: DeltaAr2State, t: int)
    requires
        f_valid.len() == f_vals.len(),
        0 <= t <= f_vals.len(),
    ensures
        delta_ar2_fiber_encode_spec(f_vals, f_valid, st, t).len() == f_vals.len() - t,
    decreases f_vals.len() - t,
{
    if t < f_vals.len() {
        let (st_next, _) = delta_ar2_step_encode(st, f_vals[t], f_valid[t]);
        lemma_delta_ar2_encode_len(f_vals, f_valid, st_next, t + 1);
    }
}

// =========================================================================
// Valid-Only Equivalence (`eq_on_valid`) & Extensionality Theorems
// =========================================================================

/// Two value buffers `a` and `b` are equivalent modulo `valid` iff they have the same length
/// as `valid` and agree at every index where `valid[idx]` is `true`.
#[verifier::opaque]
pub open spec fn eq_on_valid(a: Seq<i64>, b: Seq<i64>, valid: Seq<bool>) -> bool {
    a.len() == valid.len()
        && b.len() == valid.len()
        && forall|idx: int| #![trigger a[idx]] #![trigger b[idx]] #![trigger valid[idx]]
            0 <= idx < valid.len() && valid[idx] ==> a[idx] == b[idx]
}

pub proof fn lemma_eq_on_valid_refl(a: Seq<i64>, valid: Seq<bool>)
    requires
        a.len() == valid.len(),
    ensures
        eq_on_valid(a, a, valid),
{
    reveal(eq_on_valid);
}

pub proof fn lemma_eq_on_valid_sym(a: Seq<i64>, b: Seq<i64>, valid: Seq<bool>)
    requires
        eq_on_valid(a, b, valid),
    ensures
        eq_on_valid(b, a, valid),
{
    reveal(eq_on_valid);
}

pub proof fn lemma_eq_on_valid_trans(a: Seq<i64>, b: Seq<i64>, c: Seq<i64>, valid: Seq<bool>)
    requires
        eq_on_valid(a, b, valid),
        eq_on_valid(b, c, valid),
    ensures
        eq_on_valid(a, c, valid),
{
    reveal(eq_on_valid);
    assert forall|idx: int| 0 <= idx < valid.len() && #[trigger] valid[idx] implies a[idx] == c[idx] by {
        assert(a[idx] == b[idx]);
        assert(b[idx] == c[idx]);
    };
}

pub proof fn lemma_masked_eq_on_valid(vals: Seq<i64>, valid: Seq<bool>)
    requires
        vals.len() == valid.len(),
    ensures
        eq_on_valid(crate::layer_entropy::masked_layer_vals_spec(vals, valid), vals, valid),
{
    reveal(eq_on_valid);
}

proof fn lemma_ar2_fiber_decode_ext_valid(
    a: Seq<i64>,
    b: Seq<i64>,
    fv: Seq<bool>,
    st: Ar2State,
    t: int,
)
    requires
        a.len() == fv.len(),
        b.len() == fv.len(),
        0 <= t <= fv.len(),
        forall|k: int| #![trigger a[k]] #![trigger b[k]] #![trigger fv[k]]
            t <= k < fv.len() && fv[k] ==> a[k] == b[k],
    ensures
        ar2_fiber_decode_spec(a, fv, st, t).len() == fv.len() - t,
        ar2_fiber_decode_spec(b, fv, st, t).len() == fv.len() - t,
        forall|k: int| 0 <= k < fv.len() - t && #[trigger] fv[t + k] ==>
            ar2_fiber_decode_spec(a, fv, st, t)[k] == ar2_fiber_decode_spec(b, fv, st, t)[k],
    decreases fv.len() - t,
{
    if t < fv.len() {
        if fv[t] {
            assert(a[t] == b[t]);
        }
        let (st_a, sa) = ar2_state_step_decode(st, a[t], fv[t]);
        let (st_b, sb) = ar2_state_step_decode(st, b[t], fv[t]);
        assert(st_a == st_b);
        lemma_ar2_fiber_decode_ext_valid(a, b, fv, st_a, t + 1);
        let ra = ar2_fiber_decode_spec(a, fv, st_a, t + 1);
        let rb = ar2_fiber_decode_spec(b, fv, st_a, t + 1);
        assert forall|k: int| 0 <= k < fv.len() - t && #[trigger] fv[t + k] implies
            (seq![sa] + ra)[k] == (seq![sb] + rb)[k]
        by {
            if k == 0 {
                assert(fv[t]);
                assert(sa == sb);
            } else {
                assert(fv[(t + 1) + (k - 1)]);
                assert(ra[k - 1] == rb[k - 1]);
            }
        };
    }
}

/// **THEOREM**: `ar2_layer_inverse_spec` preserves `eq_on_valid`!
pub proof fn lemma_ar2_layer_inverse_ext_valid(
    a: Seq<i64>,
    b: Seq<i64>,
    valid: Seq<bool>,
    axis_len: nat,
    inner: nat,
    coefs: Ar2Coefs,
    eff_width: u32,
)
    requires
        eq_on_valid(a, b, valid),
    ensures
        eq_on_valid(
            ar2_layer_inverse_spec(a, valid, axis_len, inner, coefs, eff_width),
            ar2_layer_inverse_spec(b, valid, axis_len, inner, coefs, eff_width),
            valid,
        ),
{
    reveal(eq_on_valid);
    reveal(ar2_layer_inverse_spec);
    let da = ar2_layer_inverse_spec(a, valid, axis_len, inner, coefs, eff_width);
    let db = ar2_layer_inverse_spec(b, valid, axis_len, inner, coefs, eff_width);
    if !(coefs.c1 == 0 && coefs.c2 == 0 || axis_len == 0 || inner == 0) {
        let block: int = (axis_len * inner) as int;
        let outer: int = (valid.len() as int) / block;
        let st0 = Ar2State { x1: 0, x2: 0, coefs, width: eff_width };
        assert forall|idx: int| 0 <= idx < valid.len() && #[trigger] valid[idx] implies da[idx] == db[idx] by {
            assert(block >= 1) by (nonlinear_arith)
                requires axis_len >= 1, inner >= 1, block == (axis_len * inner) as int;
            let o = idx / block;
            let rem = idx % block;
            let t = rem / (inner as int);
            let i = rem % (inner as int);
            assert(0 <= o && 0 <= rem < block && 0 <= t < axis_len && 0 <= i < inner) by (nonlinear_arith)
                requires 0 <= idx, block == (axis_len * inner) as int, axis_len >= 1, inner >= 1,
                         o == idx / block, rem == idx % block, t == rem / (inner as int), i == rem % (inner as int);
            if o < outer {
                let fa = extract_fiber_i64(a, o * block, axis_len, inner as int, i);
                let fb = extract_fiber_i64(b, o * block, axis_len, inner as int, i);
                let fv = extract_fiber_bool(valid, o * block, axis_len, inner as int, i);
                assert forall|k: int| 0 <= k < axis_len && #[trigger] fv[k] implies fa[k] == fb[k] by {
                    let idx_k = o * block + k * (inner as int) + i;
                    assert(0 <= idx_k < valid.len()) by (nonlinear_arith)
                        requires 0 <= o < outer, outer == (valid.len() as int) / block,
                                 block == (axis_len * inner) as int, 0 <= k < axis_len, 0 <= i < inner,
                                 idx_k == o * block + k * (inner as int) + i;
                    assert(fv[k] == valid[idx_k]);
                    assert(fa[k] == a[idx_k] && fb[k] == b[idx_k]);
                };
                lemma_ar2_fiber_decode_ext_valid(fa, fb, fv, st0, 0);
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(idx, block);
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(rem, inner as int);
                assert(idx == o * block + t * (inner as int) + i) by (nonlinear_arith)
                    requires idx == block * o + rem, rem == (inner as int) * t + i;
                assert(fv[0 + t] == valid[idx]);
                assert(ar2_fiber_decode_spec(fa, fv, st0, 0)[t] == ar2_fiber_decode_spec(fb, fv, st0, 0)[t]);
            }
        };
    }
}

proof fn lemma_channel_elem_ext_valid(
    a: Seq<i64>,
    b: Seq<i64>,
    fv: Seq<bool>,
    gains: Seq<i32>,
    eff_width: u32,
    c: int,
)
    requires
        0 <= c < fv.len(),
        a.len() == fv.len(),
        b.len() == fv.len(),
        gains.len() >= fv.len() - 1,
        fv[c],
        forall|k: int| #![trigger a[k]] #![trigger b[k]] #![trigger fv[k]]
            0 <= k < fv.len() && fv[k] ==> a[k] == b[k],
    ensures
        channel_inverse_elem(a, fv, gains, eff_width, c)
            == channel_inverse_elem(b, fv, gains, eff_width, c),
    decreases c,
{
    assert(a[c] == b[c]);
    if c > 0 && gains[c - 1] != 0 && fv[c - 1] {
        lemma_channel_elem_ext_valid(a, b, fv, gains, eff_width, c - 1);
    }
}

/// **THEOREM**: `channel_layer_inverse_spec` preserves `eq_on_valid`!
pub proof fn lemma_channel_layer_inverse_ext_valid(
    a: Seq<i64>,
    b: Seq<i64>,
    valid: Seq<bool>,
    c_len: nat,
    gains: Seq<i32>,
    eff_width: u32,
)
    requires
        eq_on_valid(a, b, valid),
        c_len >= 2,
        gains.len() >= c_len - 1,
    ensures
        eq_on_valid(
            channel_layer_inverse_spec(a, valid, c_len, gains, eff_width),
            channel_layer_inverse_spec(b, valid, c_len, gains, eff_width),
            valid,
        ),
{
    reveal(eq_on_valid);
    reveal(channel_layer_inverse_spec);
    let da = channel_layer_inverse_spec(a, valid, c_len, gains, eff_width);
    let db = channel_layer_inverse_spec(b, valid, c_len, gains, eff_width);
    let outer: int = (valid.len() as int) / (c_len as int);
    assert forall|idx: int| 0 <= idx < valid.len() && #[trigger] valid[idx] implies da[idx] == db[idx] by {
        let o = idx / (c_len as int);
        let c = idx % (c_len as int);
        if o < outer {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(idx, c_len as int);
            assert(0 <= o && 0 <= o * (c_len as int) && 0 <= c < c_len
                && (o + 1) * (c_len as int) == o * (c_len as int) + (c_len as int)
                && (o + 1) * (c_len as int) <= valid.len()
                && idx == o * (c_len as int) + c) by (nonlinear_arith)
                requires 0 <= idx, o == idx / (c_len as int), c == idx % (c_len as int),
                         idx == (c_len as int) * o + c,
                         o < outer, outer == (valid.len() as int) / (c_len as int), c_len >= 2;
            let fa = a.subrange(o * (c_len as int), (o + 1) * (c_len as int));
            let fb = b.subrange(o * (c_len as int), (o + 1) * (c_len as int));
            let fv = valid.subrange(o * (c_len as int), (o + 1) * (c_len as int));
            assert forall|k: int| 0 <= k < c_len && #[trigger] fv[k] implies fa[k] == fb[k] by {
                assert(0 <= o * (c_len as int) + k < (o + 1) * (c_len as int)) by (nonlinear_arith)
                    requires 0 <= o, 0 <= k < c_len;
                assert(fv[k] == valid[o * (c_len as int) + k]);
                assert(fa[k] == a[o * (c_len as int) + k] && fb[k] == b[o * (c_len as int) + k]);
            };
            assert(fv[c]);
            lemma_channel_elem_ext_valid(fa, fb, fv, gains, eff_width, c);
        }
    };
}

proof fn lemma_delta_ar2_fiber_decode_ext_valid(
    a: Seq<i64>,
    b: Seq<i64>,
    fv: Seq<bool>,
    st: DeltaAr2State,
    t: int,
)
    requires
        a.len() == fv.len(),
        b.len() == fv.len(),
        0 <= t <= fv.len(),
        forall|k: int| #![trigger a[k]] #![trigger b[k]] #![trigger fv[k]]
            t <= k < fv.len() && fv[k] ==> a[k] == b[k],
    ensures
        delta_ar2_fiber_decode_spec(a, fv, st, t).len() == fv.len() - t,
        delta_ar2_fiber_decode_spec(b, fv, st, t).len() == fv.len() - t,
        forall|k: int| 0 <= k < fv.len() - t && #[trigger] fv[t + k] ==>
            delta_ar2_fiber_decode_spec(a, fv, st, t)[k] == delta_ar2_fiber_decode_spec(b, fv, st, t)[k],
    decreases fv.len() - t,
{
    if t < fv.len() {
        if fv[t] {
            assert(a[t] == b[t]);
        }
        let (st_a, sa) = delta_ar2_step_decode(st, a[t], fv[t]);
        let (st_b, sb) = delta_ar2_step_decode(st, b[t], fv[t]);
        assert(st_a == st_b);
        lemma_delta_ar2_fiber_decode_ext_valid(a, b, fv, st_a, t + 1);
        let ra = delta_ar2_fiber_decode_spec(a, fv, st_a, t + 1);
        let rb = delta_ar2_fiber_decode_spec(b, fv, st_a, t + 1);
        assert forall|k: int| 0 <= k < fv.len() - t && #[trigger] fv[t + k] implies
            (seq![sa] + ra)[k] == (seq![sb] + rb)[k]
        by {
            if k == 0 {
                assert(fv[t]);
                assert(sa == sb);
            } else {
                assert(fv[(t + 1) + (k - 1)]);
                assert(ra[k - 1] == rb[k - 1]);
            }
        };
    }
}

/// Pure spec: validity masks produced by peeling `prev_valid` along `(axis_len, tail_len)`:
/// returns `(next_valid, body_valid)`.
#[verifier::opaque]
pub open spec fn peel_validity_masks_spec(
    prev_valid: Seq<bool>,
    axis_len: nat,
    tail_len: nat,
) -> (Seq<bool>, Seq<bool>) {
    let body_len: nat = axis_len * tail_len;
    let next_valid = Seq::new(tail_len, |i: int| {
        let fv = extract_fiber_bool(prev_valid, 0, axis_len, tail_len as int, i);
        first_valid_from(fv, 0).is_some()
    });
    let body_valid = Seq::new(body_len, |idx: int| {
        let t = idx / (tail_len as int);
        let i = idx % (tail_len as int);
        let fv = extract_fiber_bool(prev_valid, 0, axis_len, tail_len as int, i);
        match first_valid_from(fv, 0) {
            Some(t0) => t > t0 && prev_valid[idx],
            None => false,
        }
    });
    (next_valid, body_valid)
}

/// **THEOREM**: `peel_layer_inverse_spec` preserves `eq_on_valid`!
pub proof fn lemma_peel_layer_inverse_ext_valid(
    na: Seq<i64>,
    nb: Seq<i64>,
    next_valid: Seq<bool>,
    ba: Seq<i64>,
    bb: Seq<i64>,
    body_valid: Seq<bool>,
    prev_valid: Seq<bool>,
    axis_len: nat,
    tail_len: nat,
    coefs: Ar2Coefs,
    eff_width: u32,
)
    requires
        axis_len >= 1,
        tail_len >= 1,
        prev_valid.len() == axis_len * tail_len,
        (next_valid, body_valid) == peel_validity_masks_spec(prev_valid, axis_len, tail_len),
        eq_on_valid(na, nb, next_valid),
        eq_on_valid(ba, bb, body_valid),
    ensures
        eq_on_valid(
            peel_layer_inverse_spec(na, next_valid, ba, prev_valid, axis_len, tail_len, coefs, eff_width),
            peel_layer_inverse_spec(nb, next_valid, bb, prev_valid, axis_len, tail_len, coefs, eff_width),
            prev_valid,
        ),
{
    reveal(eq_on_valid);
    reveal(peel_layer_inverse_spec);
    reveal(peel_validity_masks_spec);
    let da = peel_layer_inverse_spec(na, next_valid, ba, prev_valid, axis_len, tail_len, coefs, eff_width);
    let db = peel_layer_inverse_spec(nb, next_valid, bb, prev_valid, axis_len, tail_len, coefs, eff_width);
    assert forall|idx: int| 0 <= idx < prev_valid.len() && #[trigger] prev_valid[idx] implies da[idx] == db[idx] by {
        let t = idx / (tail_len as int);
        let i = idx % (tail_len as int);
        assert(0 <= t < axis_len && 0 <= i < tail_len && idx == t * (tail_len as int) + i) by (nonlinear_arith)
            requires 0 <= idx < axis_len * tail_len, tail_len >= 1,
                     t == idx / (tail_len as int), i == idx % (tail_len as int);
        let fv = extract_fiber_bool(prev_valid, 0, axis_len, tail_len as int, i);
        lemma_first_valid_bounds(fv, 0);
        match first_valid_from(fv, 0) {
            None => {
                assert(!fv[t]);
                assert(false);
            }
            Some(t0) => {
                assert(next_valid[i]);
                assert(na[i] == nb[i]);
                if t > t0 {
                    let fra = extract_fiber_i64(ba, 0, axis_len, tail_len as int, i);
                    let frb = extract_fiber_i64(bb, 0, axis_len, tail_len as int, i);
                    assert forall|k: int| t0 + 1 <= k < axis_len && #[trigger] fv[k] implies fra[k] == frb[k] by {
                        let idx_k = k * (tail_len as int) + i;
                        assert(0 <= idx_k < body_valid.len()) by (nonlinear_arith)
                            requires 0 <= k < axis_len, 0 <= i < tail_len,
                                     body_valid.len() == axis_len * tail_len, idx_k == k * (tail_len as int) + i;
                        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(idx_k, tail_len as int, k, i);
                        assert(body_valid[idx_k]);
                        assert(ba[idx_k] == bb[idx_k]);
                    };
                    let st0 = DeltaAr2State {
                        level: na[i],
                        d1: 0,
                        d2: 0,
                        gap: false,
                        coefs,
                        width: eff_width,
                    };
                    lemma_delta_ar2_fiber_decode_ext_valid(fra, frb, fv, st0, t0 + 1);
                    let off = t - (t0 + 1);
                    assert(fv[(t0 + 1) + off] == prev_valid[idx]);
                    assert(delta_ar2_fiber_decode_spec(fra, fv, st0, t0 + 1)[off]
                        == delta_ar2_fiber_decode_spec(frb, fv, st0, t0 + 1)[off]);
                } else if t < t0 {
                    assert(!fv[t]);
                    assert(false);
                }
            }
        }
    };
}

pub proof fn lemma_ar2_fiber_encode_len(f_vals: Seq<i64>, f_valid: Seq<bool>, st: Ar2State, t: int)
    requires
        0 <= t <= f_vals.len(),
    ensures
        ar2_fiber_encode_spec(f_vals, f_valid, st, t).len() == f_vals.len() - t,
    decreases f_vals.len() - t,
{
    if t < f_vals.len() {
        let (st_next, _) = ar2_state_step_encode(st, f_vals[t], f_valid[t]);
        lemma_ar2_fiber_encode_len(f_vals, f_valid, st_next, t + 1);
    }
}

pub proof fn lemma_ar2_fiber_decode_len(r_vals: Seq<i64>, f_valid: Seq<bool>, st: Ar2State, t: int)
    requires
        0 <= t <= r_vals.len(),
    ensures
        ar2_fiber_decode_spec(r_vals, f_valid, st, t).len() == r_vals.len() - t,
    decreases r_vals.len() - t,
{
    if t < r_vals.len() {
        let (st_next, _) = ar2_state_step_decode(st, r_vals[t], f_valid[t]);
        lemma_ar2_fiber_decode_len(r_vals, f_valid, st_next, t + 1);
    }
}

pub proof fn lemma_delta_ar2_decode_len(r_vals: Seq<i64>, f_valid: Seq<bool>, st: DeltaAr2State, t: int)
    requires
        0 <= t <= r_vals.len(),
    ensures
        delta_ar2_fiber_decode_spec(r_vals, f_valid, st, t).len() == r_vals.len() - t,
    decreases r_vals.len() - t,
{
    if t < r_vals.len() {
        let (st_next, _) = delta_ar2_step_decode(st, r_vals[t], f_valid[t]);
        lemma_delta_ar2_decode_len(r_vals, f_valid, st_next, t + 1);
    }
}

pub open spec fn ar2_tail_inner_spec(eff_shape: Seq<usize>, p: int) -> nat {
    let tail = eff_shape.subrange(p + 1, eff_shape.len() as int);
    crate::dtype::shape_prod_spec(tail, tail.len() as int)
}

pub open spec fn ar2_exec_active_spec(eff_shape: Seq<usize>, p: int, coefs: Ar2Coefs) -> bool {
    let axis_len = eff_shape[p] as nat;
    let inner = ar2_tail_inner_spec(eff_shape, p);
    !(coefs.c1 == 0 && coefs.c2 == 0)
        && axis_len >= 1
        && inner >= 1
        && inner <= usize::MAX as nat
        && axis_len * inner <= usize::MAX as nat
}

pub open spec fn ar2_layer_exec_forward_spec(
    vals: Seq<i64>,
    valid: Seq<bool>,
    eff_shape: Seq<usize>,
    p: int,
    coefs: Ar2Coefs,
    eff_width: u32,
) -> Seq<i64> {
    if ar2_exec_active_spec(eff_shape, p, coefs) {
        ar2_layer_forward_spec(vals, valid, eff_shape[p] as nat, ar2_tail_inner_spec(eff_shape, p), coefs, eff_width)
    } else {
        vals
    }
}

pub open spec fn ar2_layer_exec_inverse_spec(
    rvals: Seq<i64>,
    valid: Seq<bool>,
    eff_shape: Seq<usize>,
    p: int,
    coefs: Ar2Coefs,
    eff_width: u32,
) -> Seq<i64> {
    if ar2_exec_active_spec(eff_shape, p, coefs) {
        ar2_layer_inverse_spec(rvals, valid, eff_shape[p] as nat, ar2_tail_inner_spec(eff_shape, p), coefs, eff_width)
    } else {
        rvals
    }
}

pub proof fn lemma_ar2_exec_roundtrip(
    vals: Seq<i64>,
    valid: Seq<bool>,
    eff_shape: Seq<usize>,
    p: int,
    coefs: Ar2Coefs,
    eff_width: u32,
)
    requires
        0 <= p < eff_shape.len(),
        valid.len() == vals.len(),
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
        forall|idx: int| #![trigger vals[idx]] 0 <= idx < vals.len() && valid[idx] ==> in_signed_width(vals[idx], eff_width),
    ensures
        ({
            let enc = ar2_layer_exec_forward_spec(vals, valid, eff_shape, p, coefs, eff_width);
            enc.len() == vals.len()
                && (forall|idx: int| #![trigger enc[idx]] 0 <= idx < enc.len() && valid[idx] ==> in_signed_width(enc[idx], eff_width))
                && ar2_layer_exec_inverse_spec(enc, valid, eff_shape, p, coefs, eff_width) =~= vals
                && eq_on_valid(
                    ar2_layer_exec_inverse_spec(enc, valid, eff_shape, p, coefs, eff_width),
                    vals,
                    valid,
                )
        }),
{
    if ar2_exec_active_spec(eff_shape, p, coefs) {
        lemma_ar2_layer_roundtrip(vals, valid, eff_shape[p] as nat, ar2_tail_inner_spec(eff_shape, p), coefs, eff_width);
    }
    lemma_eq_on_valid_refl(vals, valid);
}

pub proof fn lemma_ar2_exec_inverse_ext_valid(
    a: Seq<i64>,
    b: Seq<i64>,
    valid: Seq<bool>,
    eff_shape: Seq<usize>,
    p: int,
    coefs: Ar2Coefs,
    eff_width: u32,
)
    requires
        0 <= p < eff_shape.len(),
        eq_on_valid(a, b, valid),
    ensures
        eq_on_valid(
            ar2_layer_exec_inverse_spec(a, valid, eff_shape, p, coefs, eff_width),
            ar2_layer_exec_inverse_spec(b, valid, eff_shape, p, coefs, eff_width),
            valid,
        ),
{
    if ar2_exec_active_spec(eff_shape, p, coefs) {
        lemma_ar2_layer_inverse_ext_valid(
            a, b, valid, eff_shape[p] as nat, ar2_tail_inner_spec(eff_shape, p), coefs, eff_width,
        );
    }
}

pub proof fn lemma_peel_validity_masks_len(prev_valid: Seq<bool>, axis_len: nat, tail_len: nat)
    ensures
        peel_validity_masks_spec(prev_valid, axis_len, tail_len).0.len() == tail_len,
        peel_validity_masks_spec(prev_valid, axis_len, tail_len).1.len() == axis_len * tail_len,
{
    reveal(peel_validity_masks_spec);
}

pub proof fn lemma_peel_inverse_len(
    next_vals: Seq<i64>,
    next_valid: Seq<bool>,
    body_vals: Seq<i64>,
    prev_valid: Seq<bool>,
    axis_len: nat,
    tail_len: nat,
    coefs: Ar2Coefs,
    eff_width: u32,
)
    ensures
        peel_layer_inverse_spec(
            next_vals, next_valid, body_vals, prev_valid, axis_len, tail_len, coefs, eff_width,
        ).len() == axis_len * tail_len,
{
    reveal(peel_layer_inverse_spec);
}

pub proof fn lemma_channel_inverse_len(
    rvals: Seq<i64>,
    valid: Seq<bool>,
    c_len: nat,
    gains: Seq<i32>,
    eff_width: u32,
)
    ensures
        channel_layer_inverse_spec(rvals, valid, c_len, gains, eff_width).len() == rvals.len(),
{
    reveal(channel_layer_inverse_spec);
}

pub proof fn lemma_ar2_exec_inverse_len(
    rvals: Seq<i64>,
    valid: Seq<bool>,
    eff_shape: Seq<usize>,
    p: int,
    coefs: Ar2Coefs,
    eff_width: u32,
)
    ensures
        ar2_layer_exec_inverse_spec(rvals, valid, eff_shape, p, coefs, eff_width).len() == rvals.len(),
{
    reveal(ar2_layer_inverse_spec);
}

} // verus!
