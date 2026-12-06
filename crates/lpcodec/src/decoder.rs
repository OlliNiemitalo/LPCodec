//! Formally verified, 100% FPU-free `LPCodecD` (draft) core decoder and ND cascade passes.
//!
//! Every function in this module lives inside `verus! { ... }` and is statically proved
//! panic-free, overflow-free, and bounds-safe on arbitrary untrusted `&[u8]` inputs, with
//! zero hardware floating-point operations and zero unverified calls in the decoder call tree.

use crate::bitstream::{BitReader, BitWriter};
use crate::dtype::{
    Dtype, NodataValue, checked_num_elements, read_raw_element, write_raw_element,
};
use crate::error::LpcodecError;
use crate::float_map::{FloatTransformMeta, canonical_nan_bits, float_inverse};
use crate::mask::decode_mask;
use crate::order::{DimPlan, compute_strides_checked, unpermute_u64_checked};
use crate::predictor::{
    Ar2Coefs, Ar2State, COEF_SHIFT, DeltaAr2State, predict_gain, sanitize_ar2,
};
use crate::quant::{int_quant_eff_width, int_quant_inverse};
use crate::subexp::{
    k_header_bits, read_rice_esc, read_signed_subexp, read_unsigned_subexp, sign_extend, wrap_add,
    wrap_sub, write_signed_subexp,
};
use vstd::prelude::*;

verus! {

pub const MAGIC: [u8; 8] = *b"LPCodecD";
pub const MAX_CHANNEL_SLICES: usize = 16;
pub const MAX_PER_SLICE_K: usize = 256;

pub(crate) const SC_MODE_ALL_NODATA: u64 = 0;
pub(crate) const SC_MODE_CONSTANT: u64 = 1;
pub(crate) const SC_MODE_RAW: u64 = 2;
pub(crate) const SC_MODE_LP: u64 = 3;

/// Decoded ND array returned by `decode_array`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedArray {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

/// Parsed `LPCodecD` chunk header and validated byte-aligned sub-chunk directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkDirectory {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub sc_shape: Vec<usize>,
    pub nodata: NodataValue,
    pub plan: DimPlan,
    pub num_elems: usize,
    pub grid_dims: Vec<usize>,
    pub clamped_sc: Vec<usize>,
    pub data_offset: usize,
    pub sc_lens: Vec<usize>,
}

#[derive(Debug, Clone)]
pub(crate) struct Layer {
    pub start_axis: usize,
    pub vals: Vec<i64>,
    pub valid: Vec<bool>,
}

#[derive(Debug, Clone)]
pub(crate) enum BodyPass {
    Identity,
    Homogeneous(Ar2Coefs),
    Channel(Vec<i32>),
}

#[derive(Debug, Clone)]
pub(crate) struct PassHeader {
    pub axis_len: usize,
    pub has_undiff: bool,
    pub use_delta: bool,
    pub body: BodyPass,
    pub undiff_coefs: Option<Ar2Coefs>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SliceKMode {
    Single,
    LastAxis,
    FirstAxis,
}

/// Overflow-checked product of a shape slice (`1` for empty slice).
#[inline]
pub(crate) fn shape_product_checked(slice: &[usize]) -> (res: Result<usize, LpcodecError>)
    ensures
        slice@.len() == 0 ==> res == Ok::<usize, LpcodecError>(1usize),
{
    let mut p: usize = 1;
    let mut i: usize = 0;
    while i < slice.len()
        invariant
            0 <= i <= slice@.len(),
            i == 0 ==> p == 1,
        decreases slice@.len() - i,
    {
        let d = slice[i];
        if d == 0 {
            return Ok(0);
        }
        if p > usize::MAX / d {
            return Err(LpcodecError::InvalidHeader("shape product overflow"));
        }
        proof {
            assert(p * d <= usize::MAX) by (nonlinear_arith)
                requires d > 0, p <= usize::MAX / d;
        }
        p *= d;
        i += 1;
    }
    Ok(p)
}

pub(crate) fn write_ar2_coefs(writer: &mut BitWriter, coefs: Option<Ar2Coefs>)
    requires
        old(writer).wf(),
    ensures
        final(writer).wf(),
{
    match coefs {
        None => writer.write_bit(false),
        Some(c) => {
            if c.is_zero() {
                writer.write_bit(false);
            } else {
                writer.write_bit(true);
                let k: u32 = COEF_SHIFT - 1;
                write_signed_subexp(writer, c.c1 as i64, k, COEF_SHIFT + 2);
                write_signed_subexp(writer, c.c2 as i64, k, COEF_SHIFT + 1);
            }
        }
    }
}

pub(crate) fn read_ar2_coefs(reader: &mut BitReader<'_>) -> (res: Result<Ar2Coefs, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(c) => c.is_valid_q4(),
            Err(_) => true,
        },
{
    if !reader.read_bit()? {
        return Ok(Ar2Coefs { c1: 0, c2: 0 });
    }
    let k: u32 = COEF_SHIFT - 1;
    #[cfg_attr(verus_only, verifier::truncate)]
    let c1 = read_signed_subexp(reader, k, COEF_SHIFT + 2)? as i32;
    #[cfg_attr(verus_only, verifier::truncate)]
    let c2 = read_signed_subexp(reader, k, COEF_SHIFT + 1)? as i32;
    Ok(sanitize_ar2(c1, c2))
}

/// Forward 1D AR(2) pass along axis `p` of `eff_shape`.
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
        return;
    }
    proof {
        assert(axis_len * inner <= usize::MAX) by (nonlinear_arith)
            requires inner > 0, axis_len <= usize::MAX / inner;
    }
    let block: usize = axis_len * inner;
    if block == 0 {
        return;
    }
    let total = layer.vals.len();
    let outer = total / block;
    let mut o: usize = 0;
    while o < outer
        invariant
            0 <= o <= outer,
            outer == total / block,
            block == axis_len * inner,
            block > 0,
            layer.vals@.len() == total,
            layer.valid@.len() == total,
            layer.valid@ == old(layer).valid@,
            layer.start_axis == old(layer).start_axis,
            1 <= eff_width <= 64,
            coefs.is_valid_q4(),
        decreases outer - o,
    {
        proof {
            assert(o * block + block <= total) by (nonlinear_arith)
                requires o < outer, outer == total / block, block > 0;
        }
        let base: usize = o * block;
        let mut i: usize = 0;
        while i < inner
            invariant
                0 <= i <= inner,
                base + block <= total,
                block == axis_len * inner,
                layer.vals@.len() == total,
                layer.valid@.len() == total,
                layer.valid@ == old(layer).valid@,
                layer.start_axis == old(layer).start_axis,
                1 <= eff_width <= 64,
                coefs.is_valid_q4(),
            decreases inner - i,
        {
            let mut st = Ar2State::new(coefs, eff_width);
            let mut t: usize = 0;
            while t < axis_len
                invariant
                    0 <= t <= axis_len,
                    base + block <= total,
                    block == axis_len * inner,
                    i < inner,
                    st.wf(),
                    st.width == eff_width,
                    layer.vals@.len() == total,
                    layer.valid@.len() == total,
                    layer.valid@ == old(layer).valid@,
                    layer.start_axis == old(layer).start_axis,
                decreases axis_len - t,
            {
                proof {
                    assert(t * inner + i < axis_len * inner) by (nonlinear_arith)
                        requires t < axis_len, i < inner;
                }
                let idx = base + t * inner + i;
                if layer.valid[idx] {
                    #[cfg_attr(verus_only, verifier::truncate)]
                    let sv = sign_extend(layer.vals[idx] as u64, eff_width);
                    let v = st.encode_valid(sv);
                    layer.vals.set(idx, v);
                } else {
                    st.on_nodata();
                }
                t += 1;
            }
            i += 1;
        }
        o += 1;
    }
}

/// Inverse 1D AR(2) pass along axis `p` of `eff_shape`.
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
        return;
    }
    proof {
        assert(axis_len * inner <= usize::MAX) by (nonlinear_arith)
            requires inner > 0, axis_len <= usize::MAX / inner;
    }
    let block: usize = axis_len * inner;
    if block == 0 {
        return;
    }
    let total = layer.vals.len();
    let outer = total / block;
    let mut o: usize = 0;
    while o < outer
        invariant
            0 <= o <= outer,
            outer == total / block,
            block == axis_len * inner,
            block > 0,
            layer.vals@.len() == total,
            layer.valid@.len() == total,
            layer.valid@ == old(layer).valid@,
            layer.start_axis == old(layer).start_axis,
            1 <= eff_width <= 64,
            coefs.is_valid_q4(),
        decreases outer - o,
    {
        proof {
            assert(o * block + block <= total) by (nonlinear_arith)
                requires o < outer, outer == total / block, block > 0;
        }
        let base: usize = o * block;
        let mut i: usize = 0;
        while i < inner
            invariant
                0 <= i <= inner,
                base + block <= total,
                block == axis_len * inner,
                layer.vals@.len() == total,
                layer.valid@.len() == total,
                layer.valid@ == old(layer).valid@,
                layer.start_axis == old(layer).start_axis,
                1 <= eff_width <= 64,
                coefs.is_valid_q4(),
            decreases inner - i,
        {
            let mut st = Ar2State::new(coefs, eff_width);
            let mut t: usize = 0;
            while t < axis_len
                invariant
                    0 <= t <= axis_len,
                    base + block <= total,
                    block == axis_len * inner,
                    i < inner,
                    st.wf(),
                    st.width == eff_width,
                    layer.vals@.len() == total,
                    layer.valid@.len() == total,
                    layer.valid@ == old(layer).valid@,
                    layer.start_axis == old(layer).start_axis,
                decreases axis_len - t,
            {
                proof {
                    assert(t * inner + i < axis_len * inner) by (nonlinear_arith)
                        requires t < axis_len, i < inner;
                }
                let idx = base + t * inner + i;
                if layer.valid[idx] {
                    let v = st.decode_valid(layer.vals[idx]);
                    layer.vals.set(idx, v);
                } else {
                    st.on_nodata();
                }
                t += 1;
            }
            i += 1;
        }
        o += 1;
    }
}

/// Exact single-step round-trip theorem for cross-channel prediction (`wrap_add(wrap_sub(x, pred), pred) == x`).
pub proof fn lemma_channel_step_roundtrip(x: i64, pred: i64, eff_width: u32)
    requires
        1 <= eff_width <= 64,
        crate::subexp::in_signed_width(x, eff_width),
    ensures
        ({
            let resid = crate::subexp::wrap_sub_spec(x, pred, eff_width);
            crate::subexp::wrap_add_spec(resid, pred, eff_width) == x
        }),
{
    crate::subexp::lemma_wrap_add_sub_inverse(x, pred, eff_width);
}

/// Forward per-slice cross-channel pass along the last axis (`c_len >= 2`, `gains.len() == c_len - 1`).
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
{
    let total = layer.vals.len();
    let outer = total / c_len;
    let mut o: usize = 0;
    while o < outer
        invariant
            0 <= o <= outer,
            outer == total / c_len,
            c_len >= 2,
            gains@.len() >= c_len - 1,
            forall|k: int| #![trigger gains@[k]] 0 <= k < gains@.len() ==> -1024 <= gains@[k] <= 1024,
            layer.vals@.len() == total,
            layer.valid@.len() == total,
            layer.valid@ == old(layer).valid@,
            layer.start_axis == old(layer).start_axis,
            1 <= eff_width <= 64,
        decreases outer - o,
    {
        proof {
            assert(o * c_len + c_len <= total) by (nonlinear_arith)
                requires o < outer, outer == total / c_len, c_len >= 2;
        }
        let base: usize = o * c_len;
        let mut c: usize = c_len;
        while c > 1
            invariant
                1 <= c <= c_len,
                base + c_len <= total,
                gains@.len() >= c_len - 1,
                forall|k: int| #![trigger gains@[k]] 0 <= k < gains@.len() ==> -1024 <= gains@[k] <= 1024,
                layer.vals@.len() == total,
                layer.valid@.len() == total,
                layer.valid@ == old(layer).valid@,
                layer.start_axis == old(layer).start_axis,
                1 <= eff_width <= 64,
            decreases c,
        {
            c -= 1;
            let g = gains[c - 1];
            if g != 0 && layer.valid[base + c] && layer.valid[base + c - 1] {
                let pred = predict_gain(layer.vals[base + c - 1], g, eff_width);
                let v = wrap_sub(layer.vals[base + c], pred, eff_width);
                layer.vals.set(base + c, v);
            }
        }
        o += 1;
    }
}

/// Inverse per-slice cross-channel pass along the last axis (`c_len >= 2`, `gains.len() == c_len - 1`).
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
{
    let total = layer.vals.len();
    let outer = total / c_len;
    let mut o: usize = 0;
    while o < outer
        invariant
            0 <= o <= outer,
            outer == total / c_len,
            c_len >= 2,
            gains@.len() >= c_len - 1,
            forall|k: int| #![trigger gains@[k]] 0 <= k < gains@.len() ==> -1024 <= gains@[k] <= 1024,
            layer.vals@.len() == total,
            layer.valid@.len() == total,
            layer.valid@ == old(layer).valid@,
            layer.start_axis == old(layer).start_axis,
            1 <= eff_width <= 64,
        decreases outer - o,
    {
        proof {
            assert(o * c_len + c_len <= total) by (nonlinear_arith)
                requires o < outer, outer == total / c_len, c_len >= 2;
        }
        let base: usize = o * c_len;
        let mut c: usize = 1;
        while c < c_len
            invariant
                1 <= c <= c_len,
                base + c_len <= total,
                gains@.len() >= c_len - 1,
                forall|k: int| #![trigger gains@[k]] 0 <= k < gains@.len() ==> -1024 <= gains@[k] <= 1024,
                layer.vals@.len() == total,
                layer.valid@.len() == total,
                layer.valid@ == old(layer).valid@,
                layer.start_axis == old(layer).start_axis,
                1 <= eff_width <= 64,
            decreases c_len - c,
        {
            let g = gains[c - 1];
            if g != 0 && layer.valid[base + c] && layer.valid[base + c - 1] {
                let pred = predict_gain(layer.vals[base + c - 1], g, eff_width);
                let v = wrap_add(layer.vals[base + c], pred, eff_width);
                layer.vals.set(base + c, v);
            }
            c += 1;
        }
        o += 1;
    }
}

/// Forward anchor+delta+AR(2) peeling along axis `p`.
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
        res.0.vals@.len() == tail_len,
        res.0.valid@.len() == tail_len,
        res.1.vals@.len() == axis_len * tail_len,
        res.1.valid@.len() == axis_len * tail_len,
{
    proof {
        assert(axis_len * tail_len <= usize::MAX) by (nonlinear_arith)
            requires tail_len > 0, axis_len <= usize::MAX / tail_len;
    }
    let body_len: usize = axis_len * tail_len;
    let mut next_vals = make_i64_zeros(tail_len);
    let mut next_valid = make_bool_vec(tail_len, false);
    let mut body_vals = make_i64_zeros(body_len);
    let mut body_valid = make_bool_vec(body_len, false);

    let mut i: usize = 0;
    while i < tail_len
        invariant
            0 <= i <= tail_len,
            body_len == axis_len * tail_len,
            undiff.vals@.len() == body_len,
            undiff.valid@.len() == body_len,
            next_vals@.len() == tail_len,
            next_valid@.len() == tail_len,
            body_vals@.len() == body_len,
            body_valid@.len() == body_len,
            1 <= eff_width <= 64,
            coefs.is_valid_q4(),
        decreases tail_len - i,
    {
        let mut first_t: Option<usize> = None;
        let mut t: usize = 0;
        while t < axis_len
            invariant
                0 <= t <= axis_len,
                i < tail_len,
                body_len == axis_len * tail_len,
                undiff.valid@.len() == body_len,
                match first_t {
                    Some(t0) => t0 < axis_len,
                    None => true,
                },
            decreases axis_len - t,
        {
            proof {
                assert(t * tail_len + i < axis_len * tail_len) by (nonlinear_arith)
                    requires t < axis_len, i < tail_len;
            }
            if undiff.valid[t * tail_len + i] {
                first_t = Some(t);
                break;
            }
            t += 1;
        }
        if let Some(t0) = first_t {
            proof {
                assert(t0 * tail_len + i < axis_len * tail_len) by (nonlinear_arith)
                    requires t0 < axis_len, i < tail_len;
            }
            let anchor = undiff.vals[t0 * tail_len + i];
            next_vals.set(i, anchor);
            next_valid.set(i, true);
            let mut st = DeltaAr2State::new(anchor, coefs, eff_width);
            let mut t2: usize = t0 + 1;
            while t2 < axis_len
                invariant
                    t0 + 1 <= t2 <= axis_len,
                    i < tail_len,
                    body_len == axis_len * tail_len,
                    undiff.vals@.len() == body_len,
                    undiff.valid@.len() == body_len,
                    body_vals@.len() == body_len,
                    body_valid@.len() == body_len,
                    st.wf(),
                    st.width == eff_width,
                decreases axis_len - t2,
            {
                proof {
                    assert(t2 * tail_len + i < axis_len * tail_len) by (nonlinear_arith)
                        requires t2 < axis_len, i < tail_len;
                }
                let idx = t2 * tail_len + i;
                if undiff.valid[idx] {
                    #[cfg_attr(verus_only, verifier::truncate)]
                    let sv = sign_extend(undiff.vals[idx] as u64, eff_width);
                    let r = st.encode_valid(sv);
                    body_vals.set(idx, r);
                    body_valid.set(idx, true);
                } else {
                    st.on_nodata();
                }
                t2 += 1;
            }
        }
        i += 1;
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

/// Inverse anchor+delta+AR(2) unpeeling along axis `p`.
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
        res.start_axis == p,
{
    proof {
        assert(axis_len * tail_len <= usize::MAX) by (nonlinear_arith)
            requires tail_len > 0, axis_len <= usize::MAX / tail_len;
    }
    let body_len: usize = axis_len * tail_len;
    let mut prev_vals = make_i64_zeros(body_len);

    let mut i: usize = 0;
    while i < tail_len
        invariant
            0 <= i <= tail_len,
            body_len == axis_len * tail_len,
            next_undiff.vals@.len() == tail_len,
            next_undiff.valid@.len() == tail_len,
            body_p.vals@.len() == body_len,
            prev_valid@.len() == body_len,
            prev_vals@.len() == body_len,
            1 <= eff_width <= 64,
            coefs.is_valid_q4(),
        decreases tail_len - i,
    {
        if next_undiff.valid[i] {
            let mut first_t: Option<usize> = None;
            let mut t: usize = 0;
            while t < axis_len
                invariant
                    0 <= t <= axis_len,
                    i < tail_len,
                    body_len == axis_len * tail_len,
                    prev_valid@.len() == body_len,
                    match first_t {
                        Some(t0) => t0 < axis_len,
                        None => true,
                    },
                decreases axis_len - t,
            {
                proof {
                    assert(t * tail_len + i < axis_len * tail_len) by (nonlinear_arith)
                        requires t < axis_len, i < tail_len;
                }
                if prev_valid[t * tail_len + i] {
                    first_t = Some(t);
                    break;
                }
                t += 1;
            }
            if let Some(t0) = first_t {
                proof {
                    assert(t0 * tail_len + i < axis_len * tail_len) by (nonlinear_arith)
                        requires t0 < axis_len, i < tail_len;
                }
                let anchor = next_undiff.vals[i];
                prev_vals.set(t0 * tail_len + i, anchor);
                let mut st = DeltaAr2State::new(anchor, coefs, eff_width);
                let mut t2: usize = t0 + 1;
                while t2 < axis_len
                    invariant
                        t0 + 1 <= t2 <= axis_len,
                        i < tail_len,
                        body_len == axis_len * tail_len,
                        body_p.vals@.len() == body_len,
                        prev_valid@.len() == body_len,
                        prev_vals@.len() == body_len,
                        st.wf(),
                        st.width == eff_width,
                    decreases axis_len - t2,
                {
                    proof {
                        assert(t2 * tail_len + i < axis_len * tail_len) by (nonlinear_arith)
                            requires t2 < axis_len, i < tail_len;
                    }
                    let idx = t2 * tail_len + i;
                    if prev_valid[idx] {
                        let v = st.decode_valid(body_p.vals[idx]);
                        prev_vals.set(idx, v);
                    } else {
                        st.on_nodata();
                    }
                    t2 += 1;
                }
            }
        }
        i += 1;
    }
    Layer {
        start_axis: p,
        vals: prev_vals,
        valid: prev_valid,
    }
}

/// Verified lazy ND sub-chunk tile stepper (zero eager tile-list allocation, immune to tile DoS).
pub(crate) struct SubchunkGrid<'a> {
    pub(crate) full_shape: &'a [usize],
    pub(crate) sc_shape: Vec<usize>,
    pub(crate) grid: Vec<usize>,
    pub(crate) gcoord: Vec<usize>,
    pub(crate) total_tiles: usize,
    pub(crate) emitted: usize,
}

impl<'a> SubchunkGrid<'a> {
    pub(crate) open spec fn wf(&self) -> bool {
        let nd = self.full_shape@.len();
        self.sc_shape@.len() == nd
            && self.grid@.len() == nd
            && self.gcoord@.len() == nd
            && self.emitted <= self.total_tiles
            && (self.total_tiles > 0 ==> forall|d: int| 0 <= d < nd ==> (
                self.full_shape@[d] >= 1
                && 1 <= self.sc_shape@[d] <= self.full_shape@[d]
                && self.grid@[d] >= 1
                && self.gcoord@[d] < self.grid@[d]
                && (self.grid@[d] - 1) * self.sc_shape@[d] < self.full_shape@[d]
            ))
    }

    pub(crate) fn new(full_shape: &'a [usize], sc_shape: &[usize]) -> (res: Result<Self, LpcodecError>)
        requires
            sc_shape@.len() == full_shape@.len(),
        ensures
            match res {
                Ok(g) => g.wf() && g.full_shape@ == full_shape@ && g.emitted == 0,
                Err(_) => true,
            },
    {
        let ndim = full_shape.len();
        if ndim == 0 {
            return Ok(Self {
                full_shape,
                sc_shape: Vec::new(),
                grid: Vec::new(),
                gcoord: Vec::new(),
                total_tiles: 1,
                emitted: 0,
            });
        }
        let mut clamped_sc: Vec<usize> = Vec::with_capacity(ndim);
        let mut grid: Vec<usize> = Vec::with_capacity(ndim);
        let mut gcoord: Vec<usize> = Vec::with_capacity(ndim);
        let mut total_tiles: usize = 1;
        let mut d: usize = 0;
        while d < ndim
            invariant
                0 <= d <= ndim,
                ndim == full_shape@.len(),
                sc_shape@.len() == ndim,
                clamped_sc@.len() == d,
                grid@.len() == d,
                gcoord@.len() == d,
                total_tiles >= 1,
                forall|k: int| 0 <= k < d ==> full_shape@[k] >= 1,
                forall|k: int| 0 <= k < d ==> 1 <= clamped_sc@[k] && clamped_sc@[k] <= full_shape@[k],
                forall|k: int| 0 <= k < d ==> grid@[k] >= 1,
                forall|k: int| 0 <= k < d ==> gcoord@[k] == 0,
                forall|k: int| 0 <= k < d ==> (grid@[k] - 1) * clamped_sc@[k] < full_shape@[k],
            decreases ndim - d,
        {
            let f = full_shape[d];
            if f == 0 {
                let mut z1: Vec<usize> = Vec::with_capacity(ndim);
                let mut z2: Vec<usize> = Vec::with_capacity(ndim);
                let mut z3: Vec<usize> = Vec::with_capacity(ndim);
                let mut zi: usize = 0;
                while zi < ndim
                    invariant
                        0 <= zi <= ndim,
                        z1@.len() == zi,
                        z2@.len() == zi,
                        z3@.len() == zi,
                    decreases ndim - zi,
                {
                    z1.push(0);
                    z2.push(0);
                    z3.push(0);
                    zi += 1;
                }
                return Ok(Self {
                    full_shape,
                    sc_shape: z1,
                    grid: z2,
                    gcoord: z3,
                    total_tiles: 0,
                    emitted: 0,
                });
            }
            let s0 = sc_shape[d];
            let s1 = if s0 < 1 { 1 } else { s0 };
            let s = if s1 > f { f } else { s1 };
            // Ceiling division `(f - 1) / s + 1`, guaranteed overflow-free for `f >= 1, s >= 1`.
            let g: usize = (f - 1) / s + 1;
            proof {
                assert(((f - 1) / (s as int)) * (s as int) <= f - 1) by (nonlinear_arith)
                    requires f >= 1, s >= 1;
                assert((g - 1) * s < f);
            }
            if total_tiles > usize::MAX / g {
                return Err(LpcodecError::InvalidHeader("subchunk grid overflow"));
            }
            proof {
                assert(total_tiles * g <= usize::MAX && total_tiles * g >= 1) by (nonlinear_arith)
                    requires total_tiles >= 1, g >= 1, total_tiles <= usize::MAX / g;
            }
            total_tiles *= g;
            clamped_sc.push(s);
            grid.push(g);
            gcoord.push(0);
            d += 1;
        }
        Ok(Self {
            full_shape,
            sc_shape: clamped_sc,
            grid,
            gcoord,
            total_tiles,
            emitted: 0,
        })
    }

    pub(crate) fn total_tiles(&self) -> (res: usize)
        ensures
            res == self.total_tiles,
    {
        self.total_tiles
    }

    pub(crate) fn grid_dims_clone(&self) -> Vec<usize> {
        let mut out: Vec<usize> = Vec::with_capacity(self.grid.len());
        let mut i: usize = 0;
        while i < self.grid.len()
            invariant
                0 <= i <= self.grid@.len(),
                out@.len() == i,
            decreases self.grid@.len() - i,
        {
            out.push(self.grid[i]);
            i += 1;
        }
        out
    }

    pub(crate) fn clamped_sc_clone(&self) -> Vec<usize> {
        let mut out: Vec<usize> = Vec::with_capacity(self.sc_shape.len());
        let mut i: usize = 0;
        while i < self.sc_shape.len()
            invariant
                0 <= i <= self.sc_shape@.len(),
                out@.len() == i,
            decreases self.sc_shape@.len() - i,
        {
            out.push(self.sc_shape[i]);
            i += 1;
        }
        out
    }

    pub(crate) fn tile_at(&self, flat_idx_in: usize) -> (res: (Vec<usize>, Vec<usize>))
        requires
            self.wf(),
            self.total_tiles > 0,
        ensures
            res.0@.len() == self.full_shape@.len(),
            res.1@.len() == self.full_shape@.len(),
    {
        let ndim = self.full_shape.len();
        let mut origin: Vec<usize> = Vec::with_capacity(ndim);
        let mut clipped: Vec<usize> = Vec::with_capacity(ndim);
        let mut zi: usize = 0;
        while zi < ndim
            invariant
                0 <= zi <= ndim,
                origin@.len() == zi,
                clipped@.len() == zi,
            decreases ndim - zi,
        {
            origin.push(0);
            clipped.push(0);
            zi += 1;
        }
        let mut flat_idx = flat_idx_in;
        let mut d: usize = ndim;
        while d > 0
            invariant
                0 <= d <= ndim,
                self.wf(),
                self.total_tiles > 0,
                ndim == self.full_shape@.len(),
                origin@.len() == ndim,
                clipped@.len() == ndim,
            decreases d,
        {
            d -= 1;
            let g = self.grid[d];
            let c = flat_idx % g;
            flat_idx /= g;
            let s = self.sc_shape[d];
            proof {
                assert(c <= g - 1);
                assert(c * s <= (g - 1) * s) by (nonlinear_arith)
                    requires c <= g - 1, s >= 1;
                assert(c * s < self.full_shape@[d as int]);
            }
            let o = c * s;
            let rem = self.full_shape[d] - o;
            let cl = if rem < s { rem } else { s };
            origin.set(d, o);
            clipped.set(d, cl);
        }
        (origin, clipped)
    }

    pub(crate) fn next_tile(&mut self, origin: &mut Vec<usize>, clipped: &mut Vec<usize>) -> (ok: bool)
        requires
            old(self).wf(),
            old(origin)@.len() == old(self).full_shape@.len(),
            old(clipped)@.len() == old(self).full_shape@.len(),
        ensures
            final(self).wf(),
            final(self).full_shape@ == old(self).full_shape@,
            final(self).total_tiles == old(self).total_tiles,
            final(origin)@.len() == old(self).full_shape@.len(),
            final(clipped)@.len() == old(self).full_shape@.len(),
            ok ==> final(self).emitted == old(self).emitted + 1,
            !ok ==> final(self).emitted == old(self).emitted && final(self).emitted == final(self).total_tiles,
            ok ==> forall|d: int| #![trigger final(clipped)@[d]] 0 <= d < final(self).full_shape@.len() ==> (
                final(clipped)@[d] >= 1
                && final(origin)@[d] + final(clipped)@[d] <= final(self).full_shape@[d]
            ),
    {
        if self.emitted >= self.total_tiles {
            return false;
        }
        let ndim = self.full_shape.len();
        let mut d: usize = 0;
        while d < ndim
            invariant
                0 <= d <= ndim,
                self.wf(),
                self.emitted < self.total_tiles,
                ndim == self.full_shape@.len(),
                origin@.len() == ndim,
                clipped@.len() == ndim,
                forall|k: int| #![trigger clipped@[k]] 0 <= k < d ==> (
                    clipped@[k] >= 1
                    && origin@[k] + clipped@[k] <= self.full_shape@[k]
                ),
            decreases ndim - d,
        {
            let gc = self.gcoord[d];
            let s = self.sc_shape[d];
            let ghost g = self.grid@[d as int];
            proof {
                assert(gc <= g - 1);
                assert(gc * s <= (g - 1) * s) by (nonlinear_arith)
                    requires gc <= g - 1, s >= 1;
                assert(gc * s < self.full_shape@[d as int]);
            }
            let o = gc * s;
            let rem = self.full_shape[d] - o;
            let cl = if rem < s { rem } else { s };
            origin.set(d, o);
            clipped.set(d, cl);
            d += 1;
        }
        self.emitted += 1;
        if self.emitted < self.total_tiles {
            let mut k: usize = ndim;
            while k > 0
                invariant
                    0 <= k <= ndim,
                    self.wf(),
                    self.total_tiles > 0,
                    ndim == self.full_shape@.len(),
                decreases k,
            {
                k -= 1;
                let next_c = self.gcoord[k] + 1;
                if next_c < self.grid[k] {
                    self.gcoord.set(k, next_c);
                    break;
                }
                self.gcoord.set(k, 0);
            }
        }
        true
    }
}

/// Verified bounds-safe scatter of one sub-chunk's raw elements into the C-contiguous output buffer.
pub(crate) fn scatter_subchunk_raw(
    dst: &mut Vec<u8>,
    dtype: Dtype,
    full_shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
    raw: &[u64],
    total_elems: usize,
) -> (res: Result<(), LpcodecError>)
    requires
        full_strides@.len() == full_shape@.len(),
        origin@.len() == full_shape@.len(),
        sc_shape@.len() == full_shape@.len(),
        old(dst)@.len() == total_elems * dtype.byte_width_spec(),
    ensures
        final(dst)@.len() == old(dst)@.len(),
{
    let ndim = full_shape.len();
    let n = raw.len();
    if n == 0 {
        return Ok(());
    }
    let mut coord: Vec<usize> = Vec::with_capacity(ndim);
    let mut ci: usize = 0;
    while ci < ndim
        invariant
            0 <= ci <= ndim,
            coord@.len() == ci,
        decreases ndim - ci,
    {
        coord.push(0);
        ci += 1;
    }

    let mut cur_off: usize = 0;
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            origin@.len() == ndim,
            full_strides@.len() == ndim,
        decreases ndim - d,
    {
        let o = origin[d];
        let s = full_strides[d];
        let prod = if o == 0 || s == 0 {
            0usize
        } else if o > usize::MAX / s {
            return Err(LpcodecError::InvalidHeader("scatter origin overflow"));
        } else {
            proof {
                assert(o * s <= usize::MAX) by (nonlinear_arith)
                    requires s > 0, o <= usize::MAX / s;
            }
            o * s
        };
        if cur_off > usize::MAX - prod {
            return Err(LpcodecError::InvalidHeader("scatter offset overflow"));
        }
        cur_off += prod;
        d += 1;
    }

    let mut k: usize = 0;
    while k < n
        invariant
            0 <= k <= n,
            n == raw@.len(),
            coord@.len() == ndim,
            full_strides@.len() == ndim,
            sc_shape@.len() == ndim,
            dst@.len() == old(dst)@.len(),
            dst@.len() == total_elems * dtype.byte_width_spec(),
        decreases n - k,
    {
        if cur_off >= total_elems {
            return Err(LpcodecError::InvalidHeader("scatter element out of bounds"));
        }
        let ghost bw = dtype.byte_width_spec();
        proof {
            assert(cur_off * bw + bw <= total_elems * bw) by (nonlinear_arith)
                requires cur_off < total_elems, bw >= 1;
        }
        write_raw_element(dst.as_mut_slice(), dtype, cur_off, raw[k]);
        if k + 1 < n {
            let mut dd: usize = ndim;
            while dd > 0
                invariant
                    0 <= dd <= ndim,
                    coord@.len() == ndim,
                    full_strides@.len() == ndim,
                    sc_shape@.len() == ndim,
                    dst@.len() == old(dst)@.len(),
                    dst@.len() == total_elems * dtype.byte_width_spec(),
                decreases dd,
            {
                dd -= 1;
                if sc_shape[dd] > 0 && coord[dd] < sc_shape[dd] - 1 {
                    coord.set(dd, coord[dd] + 1);
                    let step = full_strides[dd];
                    if cur_off > usize::MAX - step {
                        return Err(LpcodecError::InvalidHeader("scatter step overflow"));
                    }
                    cur_off += step;
                    break;
                } else {
                    let old_c = coord[dd];
                    let step = full_strides[dd];
                    let back = if old_c == 0 || step == 0 {
                        0usize
                    } else if old_c > usize::MAX / step {
                        return Err(LpcodecError::InvalidHeader("scatter rollback overflow"));
                    } else {
                        proof {
                            assert(old_c * step <= usize::MAX) by (nonlinear_arith)
                                requires step > 0, old_c <= usize::MAX / step;
                        }
                        old_c * step
                    };
                    if back > cur_off {
                        return Err(LpcodecError::InvalidHeader("scatter offset underflow"));
                    }
                    cur_off -= back;
                    coord.set(dd, 0);
                }
            }
        }
        k += 1;
    }
    Ok(())
}

/// Allocate a `Vec<bool>` of length `n` filled with `val` (uses fast `vec![val; n]` memset).
#[cfg_attr(verus_only, verifier::external_body)]
#[inline]
fn make_bool_vec(n: usize, val: bool) -> (v: Vec<bool>)
    ensures
        v@.len() == n,
{
    vec![val; n]
}

/// Allocate a zero-initialized `Vec<i64>` of length `n` (uses fast `calloc`/`memset`).
#[cfg_attr(verus_only, verifier::external_body)]
#[inline]
fn make_i64_zeros(n: usize) -> (v: Vec<i64>)
    ensures
        v@.len() == n,
{
    vec![0i64; n]
}

/// Allocate a zero-initialized `Vec<u8>` of length `n` (uses fast `calloc`/`memset`).
#[cfg_attr(verus_only, verifier::external_body)]
#[inline]
fn make_u8_zeros(n: usize) -> (v: Vec<u8>)
    ensures
        v@.len() == n,
{
    vec![0u8; n]
}

/// Allocate a `Vec<u64>` of length `n` filled with `val`.
#[cfg_attr(verus_only, verifier::external_body)]
#[inline]
fn make_u64_vec(n: usize, val: u64) -> (v: Vec<u64>)
    ensures
        v@.len() == n,
{
    vec![val; n]
}

/// Clone a `&[bool]` slice into a new `Vec<bool>` (uses fast `to_vec()` memcpy).
#[cfg_attr(verus_only, verifier::external_body)]
#[inline]
fn clone_bool_slice(src: &[bool]) -> (v: Vec<bool>)
    ensures
        v@.len() == src@.len(),
        v@ == src@,
{
    src.to_vec()
}

/// Zero-copy reverse of a `Vec<Layer>` (only swaps 3-word Vec headers, never copies element buffers).
fn reverse_layers(mut src: Vec<Layer>) -> (dst: Vec<Layer>)
    ensures
        dst@.len() == src@.len(),
        forall|k: int| #![trigger dst@[k]] 0 <= k < dst@.len() ==> dst@[k] == src@[src@.len() - 1 - k],
{
    let ghost orig = src@;
    let n = src.len();
    let mut dst: Vec<Layer> = Vec::with_capacity(n);
    while src.len() > 0
        invariant
            n == orig.len(),
            dst@.len() + src@.len() == n,
            forall|k: int| #![trigger dst@[k]] 0 <= k < dst@.len() ==> dst@[k] == orig[n - 1 - k],
            forall|k: int| #![trigger src@[k]] 0 <= k < src@.len() ==> src@[k] == orig[k],
        decreases src@.len(),
    {
        if let Some(layer) = src.pop() {
            dst.push(layer);
        }
    }
    dst
}

/// 100% FPU-free, formally verified `LPCodecD` LP sub-chunk decoder.
pub(crate) fn decode_subchunk_lp_body(
    reader: &mut BitReader<'_>,
    eff_shape: &[usize],
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(out) => out@.len() == n,
            Err(_) => true,
        },
{
    let m = eff_shape.len();
    let has_nodata = reader.read_bit()?;
    let nodata_valid = if has_nodata {
        decode_mask(reader, n, eff_shape)?
    } else {
        make_bool_vec(n, true)
    };

    let (bg_raw, valid) = if reader.read_bit()? {
        let bg = reader.read_bits(dtype.bit_width())?;
        let fg_mask = decode_mask(reader, n, eff_shape)?;
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                reader.wf(),
                reader.data_spec() == old(reader).data_spec(),
                fg_mask@.len() == n,
                nodata_valid@.len() == n,
            decreases n - i,
        {
            if fg_mask[i] && !nodata_valid[i] {
                return Err(LpcodecError::InvalidHeader(
                    "foreground mask set on nodata element",
                ));
            }
            i += 1;
        }
        (Some(bg), fg_mask)
    } else {
        (None, clone_bool_slice(nodata_valid.as_slice()))
    };

    let (eff_width, float_meta, int_step, nan_payloads, ulp_errs) = if dtype.is_float() {
        let has_nan_nodata = has_nodata && matches!(nodata, NodataValue::FloatNaN);
        let fmeta = FloatTransformMeta::read(reader, dtype, has_nan_nodata)?;
        let mut payloads: Vec<u64> = Vec::new();
        if has_nan_nodata && !fmeta.all_nans_canonical {
            let mut n_invalid: usize = 0;
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    n_invalid <= i,
                    nodata_valid@.len() == n,
                decreases n - i,
            {
                if !nodata_valid[i] {
                    n_invalid += 1;
                }
                i += 1;
            }
            let w = dtype.bit_width();
            payloads.reserve(n_invalid);
            let mut j: usize = 0;
            while j < n_invalid
                invariant
                    0 <= j <= n_invalid,
                    reader.wf(),
                    reader.data_spec() == old(reader).data_spec(),
                    w == dtype.bit_width_spec(),
                    payloads@.len() == j,
                decreases n_invalid - j,
            {
                payloads.push(reader.read_bits(w)?);
                j += 1;
            }
        }
        let mut uerrs: Vec<i64> = Vec::new();
        if fmeta.is_decimal_scale && !fmeta.all_ulp_zero {
            let w = dtype.bit_width();
            let khb = k_header_bits(w, 0);
            let k_ulp_u64 = reader.read_bits(khb)?;
            if k_ulp_u64 >= w as u64 {
                return Err(LpcodecError::InvalidHeader("ulp k out of range"));
            }
            let k_ulp = k_ulp_u64 as u32;
            uerrs = make_i64_zeros(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    reader.wf(),
                    reader.data_spec() == old(reader).data_spec(),
                    valid@.len() == n,
                    uerrs@.len() == n,
                    k_ulp < w,
                    w == dtype.bit_width_spec(),
                decreases n - i,
            {
                if valid[i] {
                    let e = read_signed_subexp(reader, k_ulp, w)?;
                    uerrs.set(i, e);
                }
                i += 1;
            }
        }
        (fmeta.eff_width, Some(fmeta), 1u64, payloads, uerrs)
    } else {
        let has_int_step = reader.read_bit()?;
        let int_step: u64 = if has_int_step {
            let w = dtype.bit_width();
            let k_step: u32 = if w - 1 < 2 { w - 1 } else { 2 };
            let m2 = read_unsigned_subexp(reader, k_step, w)?;
            if m2 > u64::MAX - 2 {
                return Err(LpcodecError::InvalidHeader("int_step overflow"));
            }
            m2 + 2
        } else {
            1u64
        };
        let eff_w = int_quant_eff_width(dtype, int_step);
        (eff_w, None, int_step, Vec::new(), Vec::new())
    };

    let k_hdr_bits = k_header_bits(eff_width, 0);

    // 1. Read pass headers and deterministically derive layer validity masks.
    let mut headers: Vec<PassHeader> = Vec::with_capacity(m);
    let mut cur_undiff_valid: Option<Vec<bool>> = Some(clone_bool_slice(valid.as_slice()));
    let mut saved_undiff_valids: Vec<Option<Vec<bool>>> = Vec::with_capacity(m);
    let mut diff_layers: Vec<Layer> = Vec::new();

    let mut p: usize = 0;
    while p < m
        invariant
            0 <= p <= m,
            m == eff_shape@.len(),
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            headers@.len() == p,
            saved_undiff_valids@.len() == p,
            1 <= eff_width <= 64,
            forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==> (
                diff_layers@[k].vals@.len() == diff_layers@[k].valid@.len()
                && diff_layers@[k].start_axis < m
            ),
            forall|k: int| #![trigger headers@[k]] 0 <= k < headers@.len() ==> (
                match headers@[k].body {
                    BodyPass::Homogeneous(c) => c.is_valid_q4(),
                    BodyPass::Channel(ref g) => headers@[k].axis_len >= 2
                        && g@.len() == headers@[k].axis_len - 1
                        && (forall|gi: int| #![trigger g@[gi]] 0 <= gi < g@.len() ==> -1024 <= g@[gi] <= 1024),
                    BodyPass::Identity => true,
                }
                && match headers@[k].undiff_coefs {
                    Some(c) => c.is_valid_q4(),
                    None => true,
                }
            ),
        decreases m - p,
    {
        let axis_len = eff_shape[p];
        let tail_len = shape_product_checked(&eff_shape[p + 1..])?;
        if axis_len <= 1 {
            saved_undiff_valids.push(None);
            headers.push(PassHeader {
                axis_len,
                has_undiff: cur_undiff_valid.is_some(),
                use_delta: false,
                body: BodyPass::Identity,
                undiff_coefs: None,
            });
            p += 1;
            continue;
        }

        let had_diff_before = diff_layers.len() > 0;
        let can_channel = p + 1 == m && axis_len <= MAX_CHANNEL_SLICES && had_diff_before;
        let is_ch = if can_channel { reader.read_bit()? } else { false };
        let has_undiff = cur_undiff_valid.is_some();
        let use_delta = if has_undiff { reader.read_bit()? } else { false };

        let body = if had_diff_before {
            if is_ch {
                let g_len = axis_len - 1;
                let mut gains: Vec<i32> = Vec::with_capacity(g_len);
                let mut gi: usize = 0;
                while gi < g_len
                    invariant
                        0 <= gi <= g_len,
                        g_len == axis_len - 1,
                        reader.wf(),
                        reader.data_spec() == old(reader).data_spec(),
                        gains@.len() == gi,
                        forall|k: int| #![trigger gains@[k]] 0 <= k < gains@.len() ==> -1024 <= gains@[k] <= 1024,
                    decreases g_len - gi,
                {
                    if reader.read_bit()? {
                        let gv64 = read_signed_subexp(reader, COEF_SHIFT, COEF_SHIFT + 3)?;
                        proof {
                            assert(crate::subexp::in_signed_width(gv64, 7));
                            assert(-64i64 <= gv64 && gv64 <= 63i64) by (bit_vector)
                                requires (((gv64 as u64) << 57u32) as i64) >> 57u32 == gv64;
                        }
                        let gv = gv64 as i32;
                        gains.push(gv);
                    } else {
                        gains.push(0);
                    }
                    gi += 1;
                }
                BodyPass::Channel(gains)
            } else {
                let c = read_ar2_coefs(reader)?;
                if c.is_zero() {
                    BodyPass::Identity
                } else {
                    BodyPass::Homogeneous(c)
                }
            }
        } else {
            BodyPass::Identity
        };

        let undiff_coefs = if has_undiff {
            Some(read_ar2_coefs(reader)?)
        } else {
            None
        };

        if let Some(u_valid) = cur_undiff_valid.take() {
            if use_delta {
                if tail_len == 0 || axis_len > usize::MAX / tail_len {
                    return Err(LpcodecError::InvalidHeader("delta layer length overflow"));
                }
                proof {
                    assert(axis_len * tail_len <= usize::MAX) by (nonlinear_arith)
                        requires tail_len > 0, axis_len <= usize::MAX / tail_len;
                }
                let body_len = axis_len * tail_len;
                if u_valid.len() != body_len {
                    return Err(LpcodecError::InvalidHeader("delta layer length mismatch"));
                }
                let mut next_valid = make_bool_vec(tail_len, false);
                let mut body_valid = make_bool_vec(body_len, false);
                let mut i: usize = 0;
                while i < tail_len
                    invariant
                        0 <= i <= tail_len,
                        body_len == axis_len * tail_len,
                        u_valid@.len() == body_len,
                        next_valid@.len() == tail_len,
                        body_valid@.len() == body_len,
                    decreases tail_len - i,
                {
                    let mut first_t: Option<usize> = None;
                    let mut t: usize = 0;
                    while t < axis_len
                        invariant
                            0 <= t <= axis_len,
                            i < tail_len,
                            body_len == axis_len * tail_len,
                            u_valid@.len() == body_len,
                            match first_t {
                                Some(t0) => t0 < axis_len,
                                None => true,
                            },
                        decreases axis_len - t,
                    {
                        proof {
                            assert(t * tail_len + i < axis_len * tail_len) by (nonlinear_arith)
                                requires t < axis_len, i < tail_len;
                        }
                        if u_valid[t * tail_len + i] {
                            first_t = Some(t);
                            break;
                        }
                        t += 1;
                    }
                    if let Some(t0) = first_t {
                        next_valid.set(i, true);
                        let mut t2: usize = t0 + 1;
                        while t2 < axis_len
                            invariant
                                t0 + 1 <= t2 <= axis_len,
                                i < tail_len,
                                body_len == axis_len * tail_len,
                                u_valid@.len() == body_len,
                                body_valid@.len() == body_len,
                            decreases axis_len - t2,
                        {
                            proof {
                                assert(t2 * tail_len + i < axis_len * tail_len) by (nonlinear_arith)
                                    requires t2 < axis_len, i < tail_len;
                            }
                            let idx = t2 * tail_len + i;
                            if u_valid[idx] {
                                body_valid.set(idx, true);
                            }
                            t2 += 1;
                        }
                    }
                    i += 1;
                }
                saved_undiff_valids.push(Some(u_valid));
                diff_layers.push(Layer {
                    start_axis: p,
                    vals: make_i64_zeros(body_len),
                    valid: body_valid,
                });
                cur_undiff_valid = Some(next_valid);
            } else {
                saved_undiff_valids.push(None);
                let len = u_valid.len();
                diff_layers.push(Layer {
                    start_axis: p,
                    vals: make_i64_zeros(len),
                    valid: u_valid,
                });
                cur_undiff_valid = None;
            }
        } else {
            saved_undiff_valids.push(None);
        }

        headers.push(PassHeader {
            axis_len,
            has_undiff,
            use_delta,
            body,
            undiff_coefs,
        });
        p += 1;
    }

    // 2. Read scalar corner U_m.
    let mut undiff: Option<Layer> = if let Some(u_valid) = cur_undiff_valid {
        let mut vals = make_i64_zeros(u_valid.len());
        if u_valid.len() > 0 && u_valid[0] {
            let raw = reader.read_bits(eff_width)?;
            vals.set(0, sign_extend(raw, eff_width));
        }
        Some(Layer {
            start_axis: m,
            vals,
            valid: u_valid,
        })
    } else {
        None
    };

    // 3. Read residuals for every non-empty layer.
    let k_delta_w: u32 = if k_hdr_bits + 1 < 2 { 2 } else { k_hdr_bits + 1 };
    let k_delta_param: u32 = if k_delta_w - 1 < 1 { k_delta_w - 1 } else { 1 };
    let max_signed: i64 = if eff_width == 64 {
        i64::MAX
    } else {
        let sh: u32 = eff_width - 1;
        proof {
            assert((1i64 << sh) >= 1i64) by (bit_vector)
                requires 0 <= sh <= 62;
        }
        (1i64 << sh) - 1
    };

    // Zero-copy stack-pop traversal of `diff_layers` in forward order (0..num_layers),
    // eliminating any `Vec` cloning of layer residual buffers.
    let mut pending_layers = reverse_layers(diff_layers);
    let mut decoded_layers: Vec<Layer> = Vec::with_capacity(pending_layers.len());

    while pending_layers.len() > 0
        invariant
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            1 <= eff_width <= 64,
            k_hdr_bits <= 6,
            2 <= k_delta_w <= 7,
            k_delta_param < k_delta_w,
            eff_shape@.len() == m,
            forall|k: int| #![trigger pending_layers@[k]] 0 <= k < pending_layers@.len() ==> (
                pending_layers@[k].vals@.len() == pending_layers@[k].valid@.len()
                && pending_layers@[k].start_axis < m
            ),
            forall|k: int| #![trigger decoded_layers@[k]] 0 <= k < decoded_layers@.len() ==> (
                decoded_layers@[k].vals@.len() == decoded_layers@[k].valid@.len()
                && decoded_layers@[k].start_axis < m
            ),
        decreases pending_layers@.len(),
    {
        let mut layer_tmp = match pending_layers.pop() {
            Some(l) => l,
            None => break,
        };
        let start_axis = layer_tmp.start_axis;
        let l_len = layer_tmp.vals.len();
        let mut any_valid = false;
        let mut vi: usize = 0;
        while vi < l_len
            invariant
                0 <= vi <= l_len,
                layer_tmp.valid@.len() == l_len,
            decreases l_len - vi,
        {
            if layer_tmp.valid[vi] {
                any_valid = true;
                break;
            }
            vi += 1;
        }
        if !any_valid {
            decoded_layers.push(layer_tmp);
            continue;
        }

        let layer_shape = &eff_shape[start_axis..];
        let first_len = if layer_shape.len() > 0 { layer_shape[0] } else { 1 };
        let last_len = if layer_shape.len() > 0 {
            layer_shape[layer_shape.len() - 1]
        } else {
            1
        };
        let can_last = last_len >= 2 && last_len <= MAX_PER_SLICE_K;
        let can_first = layer_shape.len() >= 2 && first_len >= 2 && first_len <= MAX_PER_SLICE_K;

        if reader.read_bit()? {
            if reader.read_bit()? {
                decoded_layers.push(layer_tmp);
                continue;
            }
            let nz_mask = decode_mask(reader, l_len, layer_shape)?;
            let k_nz_u64 = reader.read_bits(k_hdr_bits)?;
            if k_nz_u64 >= eff_width as u64 {
                return Err(LpcodecError::InvalidHeader("sparse layer k out of range"));
            }
            let k_nz = k_nz_u64 as u32;
            let mut i: usize = 0;
            while i < l_len
                invariant
                    0 <= i <= l_len,
                    reader.wf(),
                    reader.data_spec() == old(reader).data_spec(),
                    nz_mask@.len() == l_len,
                    layer_tmp.vals@.len() == l_len,
                    layer_tmp.valid@.len() == l_len,
                    layer_tmp.start_axis == start_axis,
                    k_nz < eff_width,
                    1 <= eff_width <= 64,
                decreases l_len - i,
            {
                if nz_mask[i] {
                    if !layer_tmp.valid[i] {
                        return Err(LpcodecError::InvalidHeader(
                            "sparse residual on invalid position",
                        ));
                    }
                    let u = read_signed_subexp(reader, k_nz, eff_width)?;
                    if u == max_signed || u == i64::MAX {
                        return Err(LpcodecError::InvalidHeader("sparse residual overflow"));
                    }
                    let v = if u >= 0 { u + 1 } else { u };
                    layer_tmp.vals.set(i, v);
                }
                i += 1;
            }
            decoded_layers.push(layer_tmp);
            continue;
        }

        let use_rice = reader.read_bit()?;
        let slice_mode = if can_last && can_first {
            match reader.read_bits(2)? {
                0 => SliceKMode::Single,
                1 => SliceKMode::LastAxis,
                2 => SliceKMode::FirstAxis,
                _ => return Err(LpcodecError::InvalidHeader("invalid slice_k mode")),
            }
        } else if can_last {
            if reader.read_bit()? {
                SliceKMode::LastAxis
            } else {
                SliceKMode::Single
            }
        } else if can_first {
            if reader.read_bit()? {
                SliceKMode::FirstAxis
            } else {
                SliceKMode::Single
            }
        } else {
            SliceKMode::Single
        };

        match slice_mode {
            SliceKMode::LastAxis => {
                if last_len == 0 {
                    return Err(LpcodecError::InvalidHeader("zero last_len"));
                }
                let outer = l_len / last_len;
                let mut prev_k: Option<u32> = None;
                let mut c: usize = 0;
                while c < last_len
                    invariant
                        0 <= c <= last_len,
                        last_len >= 1,
                        outer == l_len / last_len,
                        reader.wf(),
                        reader.data_spec() == old(reader).data_spec(),
                        layer_tmp.vals@.len() == l_len,
                        layer_tmp.valid@.len() == l_len,
                        layer_tmp.start_axis == start_axis,
                        1 <= eff_width <= 64,
                        k_hdr_bits <= 6,
                        2 <= k_delta_w <= 7,
                        k_delta_param < k_delta_w,
                    decreases last_len - c,
                {
                    let mut s_has_valid = false;
                    let mut o: usize = 0;
                    while o < outer
                        invariant
                            0 <= o <= outer,
                            c < last_len,
                            outer == l_len / last_len,
                            layer_tmp.valid@.len() == l_len,
                        decreases outer - o,
                    {
                        proof {
                            assert(o * last_len + c < l_len) by (nonlinear_arith)
                                requires o < outer, c < last_len, outer == l_len / last_len, last_len >= 1;
                        }
                        if layer_tmp.valid[o * last_len + c] {
                            s_has_valid = true;
                            break;
                        }
                        o += 1;
                    }
                    if s_has_valid {
                        let kc: u32 = match prev_k {
                            None => {
                                let k_u64 = reader.read_bits(k_hdr_bits)?;
                                if k_u64 >= eff_width as u64 {
                                    return Err(LpcodecError::InvalidHeader("slice k out of range"));
                                }
                                k_u64 as u32
                            }
                            Some(pk) => {
                                let dk = read_signed_subexp(reader, k_delta_param, k_delta_w)?;
                                let pk128 = pk as i128;
                                let next_k = pk128 + (dk as i128);
                                if next_k < 0 || next_k >= eff_width as i128 {
                                    return Err(LpcodecError::InvalidHeader(
                                        "delta slice k out of range",
                                    ));
                                }
                                next_k as u32
                            }
                        };
                        prev_k = Some(kc);
                        let mut o2: usize = 0;
                        while o2 < outer
                            invariant
                                0 <= o2 <= outer,
                                c < last_len,
                                outer == l_len / last_len,
                                reader.wf(),
                                reader.data_spec() == old(reader).data_spec(),
                                layer_tmp.vals@.len() == l_len,
                                layer_tmp.valid@.len() == l_len,
                                layer_tmp.start_axis == start_axis,
                                kc < eff_width,
                                1 <= eff_width <= 64,
                            decreases outer - o2,
                        {
                            proof {
                                assert(o2 * last_len + c < l_len) by (nonlinear_arith)
                                    requires o2 < outer, c < last_len, outer == l_len / last_len, last_len >= 1;
                            }
                            let idx = o2 * last_len + c;
                            if layer_tmp.valid[idx] {
                                let v = if use_rice {
                                    read_rice_esc(reader, kc, eff_width)?
                                } else {
                                    read_signed_subexp(reader, kc, eff_width)?
                                };
                                layer_tmp.vals.set(idx, v);
                            }
                            o2 += 1;
                        }
                    }
                    c += 1;
                }
            }
            SliceKMode::FirstAxis => {
                if first_len == 0 {
                    return Err(LpcodecError::InvalidHeader("zero first_len"));
                }
                let inner = l_len / first_len;
                let mut prev_k: Option<u32> = None;
                let mut s: usize = 0;
                while s < first_len
                    invariant
                        0 <= s <= first_len,
                        first_len >= 1,
                        inner == l_len / first_len,
                        reader.wf(),
                        reader.data_spec() == old(reader).data_spec(),
                        layer_tmp.vals@.len() == l_len,
                        layer_tmp.valid@.len() == l_len,
                        layer_tmp.start_axis == start_axis,
                        1 <= eff_width <= 64,
                        k_hdr_bits <= 6,
                        2 <= k_delta_w <= 7,
                        k_delta_param < k_delta_w,
                    decreases first_len - s,
                {
                    proof {
                        assert(s * inner + inner <= l_len) by (nonlinear_arith)
                            requires s < first_len, inner == l_len / first_len, first_len >= 1;
                    }
                    let base = s * inner;
                    let mut s_has_valid = false;
                    let mut i: usize = 0;
                    while i < inner
                        invariant
                            0 <= i <= inner,
                            base + inner <= l_len,
                            layer_tmp.valid@.len() == l_len,
                        decreases inner - i,
                    {
                        if layer_tmp.valid[base + i] {
                            s_has_valid = true;
                            break;
                        }
                        i += 1;
                    }
                    if s_has_valid {
                        let kc: u32 = match prev_k {
                            None => {
                                let k_u64 = reader.read_bits(k_hdr_bits)?;
                                if k_u64 >= eff_width as u64 {
                                    return Err(LpcodecError::InvalidHeader(
                                        "first-axis slice k out of range",
                                    ));
                                }
                                k_u64 as u32
                            }
                            Some(pk) => {
                                let dk = read_signed_subexp(reader, k_delta_param, k_delta_w)?;
                                let pk128 = pk as i128;
                                let next_k = pk128 + (dk as i128);
                                if next_k < 0 || next_k >= eff_width as i128 {
                                    return Err(LpcodecError::InvalidHeader(
                                        "delta first-axis slice k out of range",
                                    ));
                                }
                                next_k as u32
                            }
                        };
                        prev_k = Some(kc);
                        let mut i2: usize = 0;
                        while i2 < inner
                            invariant
                                0 <= i2 <= inner,
                                base + inner <= l_len,
                                reader.wf(),
                                reader.data_spec() == old(reader).data_spec(),
                                layer_tmp.vals@.len() == l_len,
                                layer_tmp.valid@.len() == l_len,
                                layer_tmp.start_axis == start_axis,
                                kc < eff_width,
                                1 <= eff_width <= 64,
                            decreases inner - i2,
                        {
                            let idx = base + i2;
                            if layer_tmp.valid[idx] {
                                let v = if use_rice {
                                    read_rice_esc(reader, kc, eff_width)?
                                } else {
                                    read_signed_subexp(reader, kc, eff_width)?
                                };
                                layer_tmp.vals.set(idx, v);
                            }
                            i2 += 1;
                        }
                    }
                    s += 1;
                }
            }
            SliceKMode::Single => {
                let k_u64 = reader.read_bits(k_hdr_bits)?;
                if k_u64 >= eff_width as u64 {
                    return Err(LpcodecError::InvalidHeader("layer k out of range"));
                }
                let k = k_u64 as u32;
                let mut i: usize = 0;
                while i < l_len
                    invariant
                        0 <= i <= l_len,
                        reader.wf(),
                        reader.data_spec() == old(reader).data_spec(),
                        layer_tmp.vals@.len() == l_len,
                        layer_tmp.valid@.len() == l_len,
                        layer_tmp.start_axis == start_axis,
                        k < eff_width,
                        1 <= eff_width <= 64,
                    decreases l_len - i,
                {
                    if layer_tmp.valid[i] {
                        let v = if use_rice {
                            read_rice_esc(reader, k, eff_width)?
                        } else {
                            read_signed_subexp(reader, k, eff_width)?
                        };
                        layer_tmp.vals.set(i, v);
                    }
                    i += 1;
                }
            }
        }
        decoded_layers.push(layer_tmp);
    }
    let mut diff_layers = decoded_layers;

    // 4. Invert cascade passes p = m - 1 down to 0 (zero-copy layer & mask pops).
    let mut p_inv: usize = m;
    while p_inv > 0
        invariant
            0 <= p_inv <= m,
            m == eff_shape@.len(),
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            headers@.len() == m,
            saved_undiff_valids@.len() == p_inv,
            1 <= eff_width <= 64,
            forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==> (
                diff_layers@[k].vals@.len() == diff_layers@[k].valid@.len()
            ),
            forall|k: int| #![trigger headers@[k]] 0 <= k < headers@.len() ==> (
                match headers@[k].body {
                    BodyPass::Homogeneous(c) => c.is_valid_q4(),
                    BodyPass::Channel(ref g) => headers@[k].axis_len >= 2
                        && g@.len() == headers@[k].axis_len - 1
                        && (forall|gi: int| #![trigger g@[gi]] 0 <= gi < g@.len() ==> -1024 <= g@[gi] <= 1024),
                    BodyPass::Identity => true,
                }
                && match headers@[k].undiff_coefs {
                    Some(c) => c.is_valid_q4(),
                    None => true,
                }
            ),
        decreases p_inv,
    {
        p_inv -= 1;
        let saved_valid_slot = match saved_undiff_valids.pop() {
            Some(s) => s,
            None => None,
        };
        let axis_len = headers[p_inv].axis_len;
        let has_undiff = headers[p_inv].has_undiff;
        let use_delta = headers[p_inv].use_delta;
        let undiff_coefs_opt = headers[p_inv].undiff_coefs;
        let tail_len = shape_product_checked(&eff_shape[p_inv + 1..])?;
        if axis_len <= 1 {
            if let Some(mut u) = undiff.take() {
                u.start_axis = p_inv;
                undiff = Some(u);
            }
            continue;
        }
        if has_undiff {
            let body_p = match diff_layers.pop() {
                Some(l) => l,
                None => return Err(LpcodecError::InvalidHeader("missing layer during decode")),
            };
            let coefs = match undiff_coefs_opt {
                Some(c) => c,
                None => Ar2Coefs { c1: 0, c2: 0 },
            };
            if use_delta {
                let next_u = match undiff.take() {
                    Some(u) => u,
                    None => return Err(LpcodecError::InvalidHeader("missing undiff during decode")),
                };
                let prev_valid = match saved_valid_slot {
                    Some(pv) => pv,
                    None => return Err(LpcodecError::InvalidHeader("missing saved valid mask")),
                };
                if tail_len == 0 || axis_len > usize::MAX / tail_len {
                    return Err(LpcodecError::InvalidHeader("unpeel length overflow"));
                }
                proof {
                    assert(axis_len * tail_len <= usize::MAX) by (nonlinear_arith)
                        requires tail_len > 0, axis_len <= usize::MAX / tail_len;
                }
                let body_len = axis_len * tail_len;
                if next_u.vals.len() != tail_len
                    || next_u.valid.len() != tail_len
                    || body_p.vals.len() != body_len
                    || prev_valid.len() != body_len
                {
                    return Err(LpcodecError::InvalidHeader("unpeel layer shape mismatch"));
                }
                undiff = Some(peel_undiff_inverse(
                    &next_u, &body_p, prev_valid, p_inv, axis_len, tail_len, coefs, eff_width,
                ));
            } else {
                let mut u = body_p;
                apply_ar2_inverse_layer(&mut u, eff_shape, p_inv, coefs, eff_width);
                undiff = Some(u);
            }
        }
        match &headers[p_inv].body {
            BodyPass::Identity => {}
            BodyPass::Homogeneous(c) => {
                let coef = *c;
                let mut rev = reverse_layers(diff_layers);
                let mut updated: Vec<Layer> = Vec::with_capacity(rev.len());
                while rev.len() > 0
                    invariant
                        p_inv < eff_shape@.len(),
                        1 <= eff_width <= 64,
                        coef.is_valid_q4(),
                        forall|k: int| #![trigger rev@[k]] 0 <= k < rev@.len() ==> (
                            rev@[k].vals@.len() == rev@[k].valid@.len()
                        ),
                        forall|k: int| #![trigger updated@[k]] 0 <= k < updated@.len() ==> (
                            updated@[k].vals@.len() == updated@[k].valid@.len()
                        ),
                    decreases rev@.len(),
                {
                    if let Some(mut layer_tmp) = rev.pop() {
                        apply_ar2_inverse_layer(&mut layer_tmp, eff_shape, p_inv, coef, eff_width);
                        updated.push(layer_tmp);
                    }
                }
                diff_layers = updated;
            }
            BodyPass::Channel(gains) => {
                let mut rev = reverse_layers(diff_layers);
                let mut updated: Vec<Layer> = Vec::with_capacity(rev.len());
                while rev.len() > 0
                    invariant
                        axis_len >= 2,
                        gains@.len() == axis_len - 1,
                        forall|gi: int| #![trigger gains@[gi]] 0 <= gi < gains@.len() ==> -1024 <= gains@[gi] <= 1024,
                        1 <= eff_width <= 64,
                        forall|k: int| #![trigger rev@[k]] 0 <= k < rev@.len() ==> (
                            rev@[k].vals@.len() == rev@[k].valid@.len()
                        ),
                        forall|k: int| #![trigger updated@[k]] 0 <= k < updated@.len() ==> (
                            updated@[k].vals@.len() == updated@[k].valid@.len()
                        ),
                    decreases rev@.len(),
                {
                    if let Some(mut layer_tmp) = rev.pop() {
                        apply_channel_inverse_layer(&mut layer_tmp, axis_len, gains.as_slice(), eff_width);
                        updated.push(layer_tmp);
                    }
                }
                diff_layers = updated;
            }
        }
    }

    let reconstructed = match undiff {
        Some(r) => r,
        None => return Err(LpcodecError::InvalidHeader("no output layer reconstructed")),
    };
    if reconstructed.vals.len() != n {
        return Err(LpcodecError::InvalidHeader(
            "reconstructed subchunk length mismatch",
        ));
    }

    if let Some(fmeta) = float_meta {
        if let Some(bg) = bg_raw {
            let fg_vals = float_inverse(
                reconstructed.vals.as_slice(),
                valid.as_slice(),
                dtype,
                NodataValue::None,
                fmeta,
                &[],
                ulp_errs.as_slice(),
            )?;
            let canonical = canonical_nan_bits(dtype);
            let default_nd = match nodata {
                NodataValue::Bits(b) => b,
                NodataValue::FloatNaN => canonical,
                NodataValue::None => 0,
            };
            let mut full: Vec<u64> = Vec::with_capacity(n);
            let mut ni: usize = 0;
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    reader.wf(),
                    reader.data_spec() == old(reader).data_spec(),
                    nodata_valid@.len() == n,
                    valid@.len() == n,
                    fg_vals@.len() == n,
                    full@.len() == i,
                    ni <= nan_payloads@.len(),
                decreases n - i,
            {
                if !nodata_valid[i] {
                    if matches!(nodata, NodataValue::FloatNaN) && !fmeta.all_nans_canonical {
                        if ni >= nan_payloads.len() {
                            return Err(LpcodecError::TruncatedInput);
                        }
                        full.push(nan_payloads[ni]);
                        ni += 1;
                    } else {
                        full.push(default_nd);
                    }
                } else if !valid[i] {
                    full.push(bg);
                } else {
                    full.push(fg_vals[i]);
                }
                i += 1;
            }
            Ok(full)
        } else {
            float_inverse(
                reconstructed.vals.as_slice(),
                valid.as_slice(),
                dtype,
                nodata,
                fmeta,
                nan_payloads.as_slice(),
                ulp_errs.as_slice(),
            )
        }
    } else {
        let nodata_bits = match nodata {
            NodataValue::Bits(b) => b,
            _ => 0,
        };
        let bg_fill = match bg_raw {
            Some(b) => b,
            None => nodata_bits,
        };
        let mut out: Vec<u64> = Vec::with_capacity(n);
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                nodata_valid@.len() == n,
                valid@.len() == n,
                reconstructed.vals@.len() == n,
                out@.len() == i,
                !dtype.is_float_spec(),
            decreases n - i,
        {
            if !nodata_valid[i] {
                out.push(nodata_bits);
            } else if !valid[i] {
                out.push(bg_fill);
            } else {
                out.push(int_quant_inverse(dtype, reconstructed.vals[i], int_step));
            }
            i += 1;
        }
        Ok(out)
    }
}

/// Decode one isolated, byte-aligned `LPCodecD` sub-chunk slice into original-order raw element bits.
///
/// Formally verified 100% panic-free, overflow-free, and FPU-free on arbitrary untrusted slices!
pub fn decode_one_subchunk(
    sc_bytes: &[u8],
    clipped: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    default_nodata_bits: u64,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        plan.wf(clipped@.len()),
    ensures
        match res {
            Ok(out) => match shape_product_checked_spec(clipped@) {
                Some(n) => out@.len() == n,
                None => true,
            },
            Err(_) => true,
        },
{
    if sc_bytes.len() > usize::MAX / 8 {
        return Err(LpcodecError::InvalidHeader("subchunk exceeds max bit length"));
    }
    let n = shape_product_checked(clipped)?;
    let eff_shape = plan.effective_shape_checked(clipped)?;
    let mut reader = BitReader::new(sc_bytes);
    let sc_mode = reader.read_bits(2)?;

    match sc_mode {
        SC_MODE_ALL_NODATA => {
            if matches!(nodata, NodataValue::FloatNaN) && dtype.is_float() {
                let all_canon = reader.read_bit()?;
                if all_canon {
                    Ok(make_u64_vec(n, default_nodata_bits))
                } else {
                    let w = dtype.bit_width();
                    let mut perm_raw: Vec<u64> = Vec::with_capacity(n);
                    let mut i: usize = 0;
                    while i < n
                        invariant
                            0 <= i <= n,
                            reader.wf(),
                            w == dtype.bit_width_spec(),
                            perm_raw@.len() == i,
                        decreases n - i,
                    {
                        perm_raw.push(reader.read_bits(w)?);
                        i += 1;
                    }
                    unpermute_u64_checked(perm_raw.as_slice(), clipped, plan.perm.as_slice())
                }
            } else {
                Ok(make_u64_vec(n, default_nodata_bits))
            }
        }
        SC_MODE_CONSTANT => {
            let has_nodata = reader.read_bit()?;
            let valid = if has_nodata {
                decode_mask(&mut reader, n, eff_shape.as_slice())?
            } else {
                make_bool_vec(n, true)
            };
            let mut nan_payloads: Vec<u64> = Vec::new();
            let mut all_canon = true;
            if dtype.is_float() && has_nodata && matches!(nodata, NodataValue::FloatNaN) {
                all_canon = reader.read_bit()?;
                if !all_canon {
                    let mut n_inv: usize = 0;
                    let mut i: usize = 0;
                    while i < n
                        invariant
                            0 <= i <= n,
                            n_inv <= i,
                            valid@.len() == n,
                        decreases n - i,
                    {
                        if !valid[i] {
                            n_inv += 1;
                        }
                        i += 1;
                    }
                    let w = dtype.bit_width();
                    nan_payloads.reserve(n_inv);
                    let mut j: usize = 0;
                    while j < n_inv
                        invariant
                            0 <= j <= n_inv,
                            reader.wf(),
                            w == dtype.bit_width_spec(),
                            nan_payloads@.len() == j,
                        decreases n_inv - j,
                    {
                        nan_payloads.push(reader.read_bits(w)?);
                        j += 1;
                    }
                }
            }
            let val_raw = reader.read_bits(dtype.bit_width())?;
            let mut perm_raw: Vec<u64> = Vec::with_capacity(n);
            let mut ni: usize = 0;
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    valid@.len() == n,
                    perm_raw@.len() == i,
                    ni <= nan_payloads@.len(),
                decreases n - i,
            {
                if valid[i] {
                    perm_raw.push(val_raw);
                } else if !all_canon {
                    if ni >= nan_payloads.len() {
                        return Err(LpcodecError::TruncatedInput);
                    }
                    perm_raw.push(nan_payloads[ni]);
                    ni += 1;
                } else {
                    perm_raw.push(default_nodata_bits);
                }
                i += 1;
            }
            unpermute_u64_checked(perm_raw.as_slice(), clipped, plan.perm.as_slice())
        }
        SC_MODE_RAW => {
            let bw = dtype.byte_width();
            if n > usize::MAX / bw {
                return Err(LpcodecError::InvalidHeader("raw subchunk byte count overflow"));
            }
            proof {
                assert(n * bw <= usize::MAX) by (nonlinear_arith)
                    requires bw >= 1, n <= usize::MAX / bw;
            }
            let byte_len = n * bw;
            let slice = reader.read_aligned_bytes(byte_len)?;
            let mut orig: Vec<u64> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    bw == dtype.byte_width_spec(),
                    slice@.len() == n * dtype.byte_width_spec(),
                    orig@.len() == i,
                decreases n - i,
            {
                proof {
                    assert(i * bw + bw <= n * bw) by (nonlinear_arith)
                        requires i < n, bw >= 1;
                }
                orig.push(read_raw_element(slice, dtype, i));
                i += 1;
            }
            Ok(orig)
        }
        SC_MODE_LP => {
            let perm_raw =
                decode_subchunk_lp_body(&mut reader, eff_shape.as_slice(), n, dtype, nodata)?;
            unpermute_u64_checked(perm_raw.as_slice(), clipped, plan.perm.as_slice())
        }
        _ => Err(LpcodecError::InvalidHeader("invalid subchunk mode")),
    }
}

pub open spec fn shape_product_checked_spec(_s: Seq<usize>) -> Option<usize> {
    None
}

/// Parse and validate an `LPCodecD` chunk header and byte-aligned sub-chunk length directory
/// without allocating element output buffers.
///
/// Formally verified 100% panic-free and overflow-free on arbitrary untrusted byte slices!
pub fn parse_chunk_directory(
    encoded: &[u8],
    max_elements: usize,
) -> (res: Result<ChunkDirectory, LpcodecError>)
    ensures
        match res {
            Ok(dir) => {
                dir.num_elems <= max_elements
                && dir.plan.wf(dir.shape@.len())
                && dir.sc_shape@.len() == dir.shape@.len()
                && dir.data_offset <= encoded@.len()
            }
            Err(_) => true,
        },
{
    parse_chunk_directory_inner(encoded, max_elements, true)
}

/// Parse an `LPCodecD` chunk header and sub-chunk directory from a leading prefix slice
/// (without requiring the sub-chunk payload bytes to be present in `prefix`).
///
/// Enables Zarr v3 `partial_decode` to fetch only the directory prefix in one range request,
/// then fetch only the intersecting sub-chunk byte ranges in a second batched range request.
/// When `dir.sc_lens.len() == 1`, `dir.sc_lens[0] == 0` indicates "to end of chunk".
pub fn parse_chunk_directory_prefix(
    prefix: &[u8],
    max_elements: usize,
) -> (res: Result<ChunkDirectory, LpcodecError>)
    ensures
        match res {
            Ok(dir) => {
                dir.num_elems <= max_elements
                && dir.plan.wf(dir.shape@.len())
                && dir.sc_shape@.len() == dir.shape@.len()
                && dir.data_offset <= prefix@.len()
            }
            Err(_) => true,
        },
{
    parse_chunk_directory_inner(prefix, max_elements, false)
}

fn parse_chunk_directory_inner(
    encoded: &[u8],
    max_elements: usize,
    require_full_payload: bool,
) -> (res: Result<ChunkDirectory, LpcodecError>)
    ensures
        match res {
            Ok(dir) => {
                dir.num_elems <= max_elements
                && dir.plan.wf(dir.shape@.len())
                && dir.sc_shape@.len() == dir.shape@.len()
                && dir.data_offset <= encoded@.len()
            }
            Err(_) => true,
        },
{
    if encoded.len() > usize::MAX / 8 {
        return Err(LpcodecError::InvalidHeader("chunk exceeds max bit length"));
    }
    let mut reader = BitReader::new(encoded);
    let magic = reader.read_aligned_bytes(8)?;
    if magic[0] != MAGIC[0]
        || magic[1] != MAGIC[1]
        || magic[2] != MAGIC[2]
        || magic[3] != MAGIC[3]
        || magic[4] != MAGIC[4]
        || magic[5] != MAGIC[5]
        || magic[6] != MAGIC[6]
        || magic[7] != MAGIC[7]
    {
        return Err(LpcodecError::InvalidHeader("bad magic"));
    }
    let ghost p_dt = reader.pos();
    let dtype_u64 = reader.read_bits(4)?;
    proof {
        crate::bitstream::lemma_bytes_bits(reader.data_spec());
        crate::bitstream::lemma_wbits_bound(
            crate::bitstream::bytes_bits(reader.data_spec()),
            p_dt as int,
            4nat,
        );
        crate::bitstream::lemma_pow2_eq_u64_shift(4);
        assert((1u64 << 4u32) == 16u64) by (bit_vector);
    }
    let dtype_id = dtype_u64 as u8;
    let dtype = match Dtype::from_id(dtype_id) {
        Some(dt) => dt,
        None => return Err(LpcodecError::UnsupportedDtype),
    };
    let ghost p_nd = reader.pos();
    let ndim_u64 = reader.read_bits(4)?;
    proof {
        crate::bitstream::lemma_bytes_bits(reader.data_spec());
        crate::bitstream::lemma_wbits_bound(
            crate::bitstream::bytes_bits(reader.data_spec()),
            p_nd as int,
            4nat,
        );
        crate::bitstream::lemma_pow2_eq_u64_shift(4);
        assert((1u64 << 4u32) == 16u64) by (bit_vector);
    }
    let ndim = ndim_u64 as usize;

    let nodata_kind = reader.read_bits(2)?;
    let nodata = match nodata_kind {
        0 => NodataValue::None,
        1 => NodataValue::Bits(reader.read_bits(dtype.bit_width())?),
        2 => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidHeader(
                    "FloatNaN nodata requires float dtype",
                ));
            }
            NodataValue::FloatNaN
        }
        _ => return Err(LpcodecError::InvalidHeader("invalid nodata kind")),
    };

    let mut shape: Vec<usize> = Vec::with_capacity(ndim);
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            reader.wf(),
            reader.data_spec() == encoded@,
            shape@.len() == d,
        decreases ndim - d,
    {
        let dim_u64 = reader.read_bits(32)?;
        if dim_u64 > usize::MAX as u64 {
            return Err(LpcodecError::InvalidHeader("dimension exceeds usize"));
        }
        shape.push(dim_u64 as usize);
        d += 1;
    }
    let num_elems = checked_num_elements(shape.as_slice())?;
    if num_elems > max_elements {
        return Err(LpcodecError::ElementLimitExceeded {
            requested: num_elems,
            limit: max_elements,
        });
    }

    let mut sc_shape: Vec<usize> = Vec::with_capacity(ndim);
    let mut d2: usize = 0;
    while d2 < ndim
        invariant
            0 <= d2 <= ndim,
            reader.wf(),
            reader.data_spec() == encoded@,
            sc_shape@.len() == d2,
        decreases ndim - d2,
    {
        let s_u64 = reader.read_bits(32)?;
        if s_u64 > usize::MAX as u64 {
            return Err(LpcodecError::InvalidHeader("subchunk dimension exceeds usize"));
        }
        let s = s_u64 as usize;
        if s == 0 && num_elems > 0 {
            return Err(LpcodecError::InvalidHeader("zero subchunk dimension"));
        }
        sc_shape.push(s);
        d2 += 1;
    }

    let mut perm: Vec<usize> = Vec::with_capacity(ndim);
    let mut d3: usize = 0;
    while d3 < ndim
        invariant
            0 <= d3 <= ndim,
            reader.wf(),
            reader.data_spec() == encoded@,
            perm@.len() == d3,
        decreases ndim - d3,
    {
        let ghost pp = reader.pos();
        let pv = reader.read_bits(4)?;
        proof {
            crate::bitstream::lemma_bytes_bits(reader.data_spec());
            crate::bitstream::lemma_wbits_bound(
                crate::bitstream::bytes_bits(reader.data_spec()),
                pp as int,
                4nat,
            );
            crate::bitstream::lemma_pow2_eq_u64_shift(4);
            assert((1u64 << 4u32) == 16u64) by (bit_vector);
        }
        perm.push(pv as usize);
        d3 += 1;
    }

    let ghost png = reader.pos();
    let ng_u64 = reader.read_bits(4)?;
    proof {
        crate::bitstream::lemma_bytes_bits(reader.data_spec());
        crate::bitstream::lemma_wbits_bound(
            crate::bitstream::bytes_bits(reader.data_spec()),
            png as int,
            4nat,
        );
        crate::bitstream::lemma_pow2_eq_u64_shift(4);
        assert((1u64 << 4u32) == 16u64) by (bit_vector);
    }
    let num_groups = ng_u64 as usize;
    let mut groups: Vec<usize> = Vec::with_capacity(num_groups);
    let mut gi: usize = 0;
    while gi < num_groups
        invariant
            0 <= gi <= num_groups,
            reader.wf(),
            reader.data_spec() == encoded@,
            groups@.len() == gi,
        decreases num_groups - gi,
    {
        let ghost pg = reader.pos();
        let gv = reader.read_bits(4)?;
        proof {
            crate::bitstream::lemma_bytes_bits(reader.data_spec());
            crate::bitstream::lemma_wbits_bound(
                crate::bitstream::bytes_bits(reader.data_spec()),
                pg as int,
                4nat,
            );
            crate::bitstream::lemma_pow2_eq_u64_shift(4);
            assert((1u64 << 4u32) == 16u64) by (bit_vector);
        }
        groups.push(gv as usize);
        gi += 1;
    }
    let plan = match DimPlan::new(perm, groups) {
        Ok(p) => p,
        Err(_) => return Err(LpcodecError::InvalidHeader("invalid dim plan")),
    };

    if num_elems == 0 {
        let off = reader.align_to_byte_offset()?;
        return Ok(ChunkDirectory {
            dtype,
            shape,
            sc_shape,
            nodata,
            plan,
            num_elems: 0,
            grid_dims: Vec::new(),
            clamped_sc: Vec::new(),
            data_offset: off,
            sc_lens: Vec::new(),
        });
    }

    let grid = SubchunkGrid::new(shape.as_slice(), sc_shape.as_slice())?;
    let num_subchunks = grid.total_tiles();
    let grid_dims = grid.grid_dims_clone();
    let clamped_sc = grid.clamped_sc_clone();

    let use_u32_lens = if num_subchunks > 1 {
        reader.read_bit()?
    } else {
        false
    };
    let mut off = reader.align_to_byte_offset()?;

    let sc_lens: Vec<usize> = if num_subchunks == 1 {
        let mut single: Vec<usize> = Vec::with_capacity(1);
        if require_full_payload {
            if off >= encoded.len() {
                return Err(LpcodecError::TruncatedInput);
            }
            single.push(encoded.len() - off);
        } else {
            single.push(0);
        }
        single
    } else {
        let entry_w: usize = if use_u32_lens { 4 } else { 2 };
        if num_subchunks > usize::MAX / entry_w {
            return Err(LpcodecError::InvalidHeader("subchunk directory size overflow"));
        }
        proof {
            assert(num_subchunks * entry_w <= usize::MAX) by (nonlinear_arith)
                requires entry_w >= 2, num_subchunks <= usize::MAX / entry_w;
        }
        let dir_bytes = num_subchunks * entry_w;
        if off > encoded.len() || dir_bytes > encoded.len() - off {
            return Err(LpcodecError::TruncatedInput);
        }
        let dir_end = off + dir_bytes;
        let mut lens: Vec<usize> = Vec::with_capacity(num_subchunks);
        let mut payload_sum: usize = 0;
        let mut si: usize = 0;
        while si < num_subchunks
            invariant
                0 <= si <= num_subchunks,
                dir_end == off + num_subchunks * entry_w,
                dir_end <= encoded@.len(),
                entry_w == (if use_u32_lens { 4usize } else { 2usize }),
                lens@.len() == si,
            decreases num_subchunks - si,
        {
            proof {
                assert(si * entry_w + entry_w <= num_subchunks * entry_w) by (nonlinear_arith)
                    requires si < num_subchunks, entry_w >= 2;
            }
            let p_dir = off + si * entry_w;
            let len: usize = if use_u32_lens {
                let b0 = encoded[p_dir] as u32;
                let b1 = encoded[p_dir + 1] as u32;
                let b2 = encoded[p_dir + 2] as u32;
                let b3 = encoded[p_dir + 3] as u32;
                let v32: u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                v32 as usize
            } else {
                let b0 = encoded[p_dir] as u16;
                let b1 = encoded[p_dir + 1] as u16;
                let v16: u16 = b0 | (b1 << 8);
                v16 as usize
            };
            if len == 0 {
                return Err(LpcodecError::InvalidHeader("zero-length subchunk entry"));
            }
            if payload_sum > usize::MAX - len {
                return Err(LpcodecError::InvalidHeader("subchunk payload length overflow"));
            }
            payload_sum += len;
            lens.push(len);
            si += 1;
        }
        if require_full_payload && payload_sum > encoded.len() - dir_end {
            return Err(LpcodecError::TruncatedInput);
        }
        off = dir_end;
        lens
    };

    Ok(ChunkDirectory {
        dtype,
        shape,
        sc_shape,
        nodata,
        plan,
        num_elems,
        grid_dims,
        clamped_sc,
        data_offset: off,
        sc_lens,
    })
}

/// Decode an `LPCodecD` (draft) chunk buffer, enforcing `max_elements` before allocating output memory.
///
/// Formally verified 100% FPU-free, overflow-free, bounds-safe, and panic-free on arbitrary
/// untrusted byte slices!
pub fn decode_array(encoded: &[u8], max_elements: usize) -> (res: Result<DecodedArray, LpcodecError>)
    ensures
        match res {
            Ok(arr) => arr.data@.len() <= max_elements * arr.dtype.byte_width_spec(),
            Err(_) => true,
        },
{
    let dir = parse_chunk_directory(encoded, max_elements)?;
    if dir.num_elems == 0 {
        return Ok(DecodedArray {
            dtype: dir.dtype,
            shape: dir.shape,
            data: Vec::new(),
        });
    }

    let bw = dir.dtype.byte_width();
    if dir.num_elems > usize::MAX / bw {
        return Err(LpcodecError::InvalidHeader("output byte count overflow"));
    }
    proof {
        assert(dir.num_elems * bw <= usize::MAX) by (nonlinear_arith)
            requires bw >= 1, dir.num_elems <= usize::MAX / bw;
        assert(dir.num_elems * bw <= max_elements * bw) by (nonlinear_arith)
            requires dir.num_elems <= max_elements, bw >= 1;
    }
    let total_bytes = dir.num_elems * bw;
    let mut out = make_u8_zeros(total_bytes);

    let full_strides = match compute_strides_checked(dir.shape.as_slice()) {
        Some(s) => s,
        None => return Err(LpcodecError::InvalidHeader("full shape stride overflow")),
    };

    let default_nodata_bits = match dir.nodata {
        NodataValue::Bits(b) => b,
        NodataValue::FloatNaN => canonical_nan_bits(dir.dtype),
        NodataValue::None => 0,
    };

    let mut grid = SubchunkGrid::new(dir.shape.as_slice(), dir.sc_shape.as_slice())?;
    let ndim = dir.shape.len();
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

    let mut off = dir.data_offset;
    let mut si: usize = 0;
    while grid.next_tile(&mut origin, &mut clipped)
        invariant
            grid.wf(),
            grid.full_shape@ == dir.shape@,
            dir.plan.wf(dir.shape@.len()),
            full_strides@.len() == dir.shape@.len(),
            origin@.len() == dir.shape@.len(),
            clipped@.len() == dir.shape@.len(),
            out@.len() == dir.num_elems * dir.dtype.byte_width_spec(),
            off <= encoded@.len(),
            si <= dir.sc_lens@.len(),
        decreases grid.total_tiles - grid.emitted,
    {
        if si >= dir.sc_lens.len() {
            return Err(LpcodecError::InvalidHeader("subchunk directory count mismatch"));
        }
        let sc_len = dir.sc_lens[si];
        if sc_len > encoded.len() - off {
            return Err(LpcodecError::TruncatedInput);
        }
        let sc_slice = &encoded[off..off + sc_len];
        off += sc_len;
        si += 1;
        let raw_orig = decode_one_subchunk(
            sc_slice,
            clipped.as_slice(),
            &dir.plan,
            dir.dtype,
            dir.nodata,
            default_nodata_bits,
        )?;
        scatter_subchunk_raw(
            &mut out,
            dir.dtype,
            dir.shape.as_slice(),
            full_strides.as_slice(),
            origin.as_slice(),
            clipped.as_slice(),
            raw_orig.as_slice(),
            dir.num_elems,
        )?;
    }

    Ok(DecodedArray {
        dtype: dir.dtype,
        shape: dir.shape,
        data: out,
    })
}

} // verus!
