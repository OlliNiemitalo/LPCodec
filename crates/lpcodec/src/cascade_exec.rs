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
use crate::predictor::{Ar2Coefs, Ar2State, DeltaAr2State, predict_gain};
#[cfg(verus_only)]
use crate::subexp::in_signed_width;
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

fn ar2_inverse_one_block(
    vals: &mut Vec<i64>,
    valid: &[bool],
    base: usize,
    axis_len: usize,
    inner: usize,
    block: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
)
    requires
        axis_len >= 1,
        inner >= 1,
        block == axis_len * inner,
        old(vals)@.len() == valid@.len(),
        base + block <= old(vals)@.len(),
        1 <= eff_width <= 64,
        coefs.is_valid_q4(),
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
            &mut layer.vals, layer.valid.as_slice(), base, axis_len, inner, block, coefs, eff_width,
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
            &mut layer.vals, layer.valid.as_slice(), base, axis_len, inner, block, coefs, eff_width, Ghost(all_in_w),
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
    let mut next_vals = make_i64_zeros(tail_len);
    let mut next_valid = make_bool_vec(tail_len, false);
    let mut body_vals = make_i64_zeros(body_len);
    let mut body_valid = make_bool_vec(body_len, false);
    let ghost all_in_w = forall|idx: int| #![trigger undiff.vals@[idx]]
        0 <= idx < undiff.vals@.len() && undiff.valid@[idx] ==> in_signed_width(undiff.vals@[idx], eff_width);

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
    body_p: &Layer,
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
                    let fr = extract_fiber_i64(body_p.vals@, 0, axis_len as nat, tail_len as int, col);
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
            body_p,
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
            body_p.vals@,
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
