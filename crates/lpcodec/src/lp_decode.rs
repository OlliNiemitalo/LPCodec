//! Complete, modular pure specification and verified `exec` implementation of `LPCodec1`
//! sub-chunk decompression (`SC_MODE_ALL_NODATA`, `SC_MODE_CONSTANT`, `SC_MODE_RAW`, `SC_MODE_LP`).
//!
//! Every `exec` decoder function in this module is proved **both sound and complete** against
//! its pure mathematical specification (`Ok(y) ==> spec == Some(y@)` AND `Err(_) ==> spec.is_none()`).

use crate::bitstream::BitReader;
#[cfg(verus_only)]
use crate::bitstream::{align_zero_padded_spec, bytes_bits, finish_exact_spec, lemma_bytes_bits, wbits};
use crate::cascade_exec::{
    apply_ar2_inverse_layer, apply_channel_inverse_layer, derive_peel_masks, peel_undiff_inverse,
};
#[cfg(verus_only)]
use crate::cascade_proofs::{
    ar2_layer_exec_inverse_spec, channel_layer_inverse_spec, lemma_ar2_exec_inverse_len,
    lemma_channel_inverse_len, lemma_peel_inverse_len, lemma_peel_validity_masks_len,
    peel_layer_inverse_spec, peel_validity_masks_spec, read_ar2_coefs_spec,
};
use crate::decoder::{
    BodyPass, Layer, MAX_CHANNEL_SLICES, PassHeader, SC_MODE_ALL_NODATA, SC_MODE_CONSTANT,
    SC_MODE_LP, SC_MODE_RAW, clone_bool_slice, make_bool_vec, make_i64_zeros, make_u64_vec,
    read_ar2_coefs, reverse_layers, shape_product_checked,
};
use crate::dtype::{Dtype, NodataValue, read_raw_element};
#[cfg(verus_only)]
use crate::dtype::{le_bytes_to_u64_spec, shape_prod_spec};
use crate::error::LpcodecError;
#[cfg(verus_only)]
use crate::float_map::{canonical_nan_bits_spec, float_inverse_at_spec};
use crate::float_map::{FloatTransformMeta, canonical_nan_bits, float_inverse};
use crate::layer_entropy::read_layer_residuals;
#[cfg(verus_only)]
use crate::layer_entropy::decode_layer_residuals_spec;
use crate::mask::decode_mask;
#[cfg(verus_only)]
use crate::mask::decode_mask_spec;
use crate::order::{DimPlan, unpermute_u64_owned};
#[cfg(verus_only)]
use crate::order::{
    effective_shape_checked_spec, lemma_shape_prod_eq_suffix_prod, shape_suffix_prod,
    unpermute_u64_spec,
};
use crate::predictor::{Ar2Coefs, COEF_SHIFT};
use crate::quant::{int_quant_eff_width, int_quant_inverse};
#[cfg(verus_only)]
use crate::quant::{int_quant_eff_width_spec, int_quant_inverse_spec};
#[cfg(verus_only)]
use crate::subexp::{
    decode_signed_subexp_spec, decode_unsigned_subexp_spec, in_signed_width, k_header_bits_spec,
    sign_extend_spec,
};
use crate::subexp::{k_header_bits, read_signed_subexp, read_unsigned_subexp, sign_extend};
use vstd::prelude::*;

verus! {

// =========================================================================
// 1. Pure Spec Views for `Layer`, `BodyPass`, `PassHeader`, `LpPreamble`
// =========================================================================

pub struct LayerSpec {
    pub start_axis: usize,
    pub vals: Seq<i64>,
    pub valid: Seq<bool>,
}

pub enum BodyPassSpec {
    Identity,
    Homogeneous(Ar2Coefs),
    Channel(Seq<i32>),
}

pub struct PassHeaderSpec {
    pub axis_len: usize,
    pub has_undiff: bool,
    pub use_delta: bool,
    pub body: BodyPassSpec,
    pub undiff_coefs: Option<Ar2Coefs>,
}

pub struct LpPreambleSpec {
    pub has_nodata: bool,
    pub nodata_valid: Seq<bool>,
    pub bg_raw: Option<u64>,
    pub valid: Seq<bool>,
    pub eff_width: u32,
    pub float_meta: Option<FloatTransformMeta>,
    pub int_step: u64,
    pub nan_payloads: Seq<u64>,
    pub ulp_errs: Seq<i64>,
    pub float_signs: Seq<bool>,
}

pub(crate) struct LpPreamble {
    pub has_nodata: bool,
    pub nodata_valid: Vec<bool>,
    pub bg_raw: Option<u64>,
    pub valid: Vec<bool>,
    pub eff_width: u32,
    pub float_meta: Option<FloatTransformMeta>,
    pub int_step: u64,
    pub nan_payloads: Vec<u64>,
    pub ulp_errs: Vec<i64>,
    pub float_signs: Vec<bool>,
}

impl Layer {
    pub(crate) open spec fn spec_view(&self) -> LayerSpec {
        LayerSpec {
            start_axis: self.start_axis,
            vals: self.vals@,
            valid: self.valid@,
        }
    }
}

impl BodyPass {
    pub(crate) open spec fn spec_view(&self) -> BodyPassSpec {
        match self {
            BodyPass::Identity => BodyPassSpec::Identity,
            BodyPass::Homogeneous(c) => BodyPassSpec::Homogeneous(*c),
            BodyPass::Channel(g) => BodyPassSpec::Channel(g@),
        }
    }
}

impl PassHeader {
    pub(crate) open spec fn spec_view(&self) -> PassHeaderSpec {
        PassHeaderSpec {
            axis_len: self.axis_len,
            has_undiff: self.has_undiff,
            use_delta: self.use_delta,
            body: self.body.spec_view(),
            undiff_coefs: self.undiff_coefs,
        }
    }

    pub(crate) open spec fn wf_spec(s: PassHeaderSpec) -> bool {
        (match s.body {
            BodyPassSpec::Homogeneous(c) => c.is_valid_q4(),
            BodyPassSpec::Channel(g) => {
                s.axis_len >= 2
                    && g.len() == s.axis_len - 1
                    && (forall|gi: int| #![trigger g[gi]] 0 <= gi < g.len() ==> -1024 <= g[gi] <= 1024)
            }
            BodyPassSpec::Identity => true,
        }) && (match s.undiff_coefs {
            Some(c) => c.is_valid_q4(),
            None => true,
        })
    }
}

impl LpPreamble {
    pub(crate) open spec fn spec_view(&self) -> LpPreambleSpec {
        LpPreambleSpec {
            has_nodata: self.has_nodata,
            nodata_valid: self.nodata_valid@,
            bg_raw: self.bg_raw,
            valid: self.valid@,
            eff_width: self.eff_width,
            float_meta: self.float_meta,
            int_step: self.int_step,
            nan_payloads: self.nan_payloads@,
            ulp_errs: self.ulp_errs@,
            float_signs: self.float_signs@,
        }
    }

    pub(crate) open spec fn wf(&self, n: usize, dtype: Dtype) -> bool {
        self.nodata_valid@.len() == n
            && self.valid@.len() == n
            && 1 <= self.eff_width <= 64
            && (dtype.is_float_spec() ==> match self.float_meta {
                Some(fm) => fm.wf(dtype) && fm.eff_width == self.eff_width,
                None => false,
            })
            && (!dtype.is_float_spec() ==> self.float_meta.is_none())
    }
}

pub(crate) open spec fn layers_to_spec(layers: Seq<Layer>) -> Seq<LayerSpec> {
    Seq::new(layers.len(), |i: int| layers[i].spec_view())
}

pub(crate) open spec fn headers_to_spec(headers: Seq<PassHeader>) -> Seq<PassHeaderSpec> {
    Seq::new(headers.len(), |i: int| headers[i].spec_view())
}

pub(crate) open spec fn saved_valids_to_spec(sv: Seq<Option<Vec<bool>>>) -> Seq<Option<Seq<bool>>> {
    Seq::new(sv.len(), |i: int| match sv[i] {
        Some(v) => Some(v@),
        None => None,
    })
}

pub(crate) open spec fn opt_vec_bool_to_spec(ov: Option<Vec<bool>>) -> Option<Seq<bool>> {
    match ov {
        Some(v) => Some(v@),
        None => None,
    }
}

pub(crate) open spec fn opt_layer_to_spec(ol: Option<Layer>) -> Option<LayerSpec> {
    match ol {
        Some(l) => Some(l.spec_view()),
        None => None,
    }
}

// =========================================================================
// 2. Shared Small Helper Specs & `exec` Functions
// =========================================================================

pub open spec fn count_false_from_spec(valid: Seq<bool>, i: int) -> nat
    decreases valid.len() - i,
{
    if i < 0 || i >= valid.len() {
        0nat
    } else {
        (if !valid[i] { 1nat } else { 0nat }) + count_false_from_spec(valid, i + 1)
    }
}

pub proof fn lemma_count_false_bound(valid: Seq<bool>, i: int)
    requires
        0 <= i <= valid.len(),
    ensures
        count_false_from_spec(valid, i) <= (valid.len() - i) as nat,
    decreases valid.len() - i,
{
    if i < valid.len() {
        lemma_count_false_bound(valid, i + 1);
    }
}

pub(crate) fn count_false_exec(valid: &[bool]) -> (cnt: usize)
    ensures
        cnt <= valid@.len(),
        cnt as nat == count_false_from_spec(valid@, 0),
{
    let n = valid.len();
    let mut cnt: usize = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == valid@.len(),
            cnt <= i,
            (cnt as nat) + count_false_from_spec(valid@, i as int) == count_false_from_spec(valid@, 0),
        decreases n - i,
    {
        if !valid[i] {
            cnt += 1;
        }
        i += 1;
    }
    cnt
}

pub open spec fn check_fg_subset_spec(fg: Seq<bool>, nd_valid: Seq<bool>, i: int) -> bool
    decreases fg.len() - i,
{
    if i < 0 || i >= fg.len() {
        true
    } else if fg[i] && !nd_valid[i] {
        false
    } else {
        check_fg_subset_spec(fg, nd_valid, i + 1)
    }
}

pub(crate) fn check_fg_subset_exec(fg: &[bool], nd_valid: &[bool]) -> (ok: bool)
    requires
        fg@.len() == nd_valid@.len(),
    ensures
        ok == check_fg_subset_spec(fg@, nd_valid@, 0),
{
    let n = fg.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == fg@.len(),
            nd_valid@.len() == n,
            check_fg_subset_spec(fg@, nd_valid@, 0) == check_fg_subset_spec(fg@, nd_valid@, i as int),
        decreases n - i,
    {
        if fg[i] && !nd_valid[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[verifier::opaque]
pub open spec fn read_n_words_into_spec(
    bb: Seq<nat>,
    pos: int,
    acc: Seq<u64>,
    rem: nat,
    w: u32,
) -> Option<(Seq<u64>, int)>
    decreases rem,
{
    if rem == 0 {
        Some((acc, pos))
    } else if pos < 0 || pos + (w as int) > bb.len() {
        None
    } else {
        let v = wbits(bb, pos, w as nat) as u64;
        read_n_words_into_spec(bb, pos + (w as int), acc.push(v), (rem - 1) as nat, w)
    }
}

pub(crate) fn read_n_words_exec(
    reader: &mut BitReader<'_>,
    count: usize,
    w: u32,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
        w <= 64,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(out) => {
                out@.len() == count
                && read_n_words_into_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    Seq::empty(),
                    count as nat,
                    w,
                ) == Some((out@, final(reader).pos() as int))
            }
            Err(_) => {
                read_n_words_into_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    Seq::empty(),
                    count as nat,
                    w,
                ).is_none()
            }
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    proof { lemma_bytes_bits(reader.data_spec()); }
    let mut out: Vec<u64> = Vec::with_capacity(count);
    proof { assert(out@ =~= Seq::empty()); }
    let mut j: usize = 0;
    while j < count
        invariant
            0 <= j <= count,
            w <= 64,
            out@.len() == j,
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            bb.len() == 8 * old(reader).data_spec().len(),
            read_n_words_into_spec(bb, old(reader).pos() as int, Seq::empty(), count as nat, w)
                == read_n_words_into_spec(bb, reader.pos() as int, out@, (count - j) as nat, w),
        decreases count - j,
    {
        proof { reveal(read_n_words_into_spec); }
        let ghost pre_pos = reader.pos() as int;
        let ghost pre_out = out@;
        let v = reader.read_bits(w)?;
        proof {
            assert(v == wbits(bb, pre_pos, w as nat) as u64);
        }
        out.push(v);
        proof {
            assert(out@ =~= pre_out.push(v));
        }
        j += 1;
    }
    proof { reveal(read_n_words_into_spec); }
    Ok(out)
}

#[verifier::opaque]
pub open spec fn read_ulp_errs_into_spec(
    bb: Seq<nat>,
    pos: int,
    cur: Seq<i64>,
    valid: Seq<bool>,
    k_ulp: u32,
    w: u32,
    i: int,
) -> Option<(Seq<i64>, int)>
    decreases valid.len() - i,
{
    if i < 0 || i >= valid.len() {
        Some((cur, pos))
    } else if !valid[i] {
        read_ulp_errs_into_spec(bb, pos, cur, valid, k_ulp, w, i + 1)
    } else {
        match decode_signed_subexp_spec(bb, pos, k_ulp, w) {
            Some((e, next_pos)) => read_ulp_errs_into_spec(
                bb, next_pos, cur.update(i, e), valid, k_ulp, w, i + 1,
            ),
            None => None,
        }
    }
}

pub(crate) fn read_ulp_errs_exec(
    reader: &mut BitReader<'_>,
    valid: &[bool],
    k_ulp: u32,
    w: u32,
) -> (res: Result<Vec<i64>, LpcodecError>)
    requires
        old(reader).wf(),
        1 <= w <= 64,
        k_ulp < w,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(uerrs) => {
                uerrs@.len() == valid@.len()
                && read_ulp_errs_into_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    Seq::new(valid@.len(), |_i: int| 0i64),
                    valid@,
                    k_ulp,
                    w,
                    0,
                ) == Some((uerrs@, final(reader).pos() as int))
            }
            Err(_) => {
                read_ulp_errs_into_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    Seq::new(valid@.len(), |_i: int| 0i64),
                    valid@,
                    k_ulp,
                    w,
                    0,
                ).is_none()
            }
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    let n = valid.len();
    let mut uerrs = make_i64_zeros(n);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == valid@.len(),
            1 <= w <= 64,
            k_ulp < w,
            uerrs@.len() == n,
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            read_ulp_errs_into_spec(
                bb, old(reader).pos() as int, Seq::new(valid@.len(), |_i: int| 0i64), valid@, k_ulp, w, 0,
            ) == read_ulp_errs_into_spec(bb, reader.pos() as int, uerrs@, valid@, k_ulp, w, i as int),
        decreases n - i,
    {
        proof { reveal(read_ulp_errs_into_spec); }
        let ghost pre_pos = reader.pos() as int;
        let ghost pre_u = uerrs@;
        if valid[i] {
            let e = read_signed_subexp(reader, k_ulp, w)?;
            uerrs.set(i, e);
            proof {
                assert(uerrs@ =~= pre_u.update(i as int, e));
                assert(read_ulp_errs_into_spec(bb, pre_pos, pre_u, valid@, k_ulp, w, i as int)
                    == read_ulp_errs_into_spec(bb, reader.pos() as int, uerrs@, valid@, k_ulp, w, (i + 1) as int));
            }
        }
        i += 1;
    }
    proof { reveal(read_ulp_errs_into_spec); }
    Ok(uerrs)
}

// =========================================================================
// 3. Stage A: `read_lp_preamble` <-> `decode_lp_preamble_spec`
// =========================================================================

#[verifier::opaque]
pub open spec fn decode_lp_preamble_spec(
    bb: Seq<nat>,
    pos: int,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
) -> Option<(LpPreambleSpec, int)> {
    if pos < 0 || pos + 1 > bb.len() {
        None
    } else {
        let has_nodata = bb[pos] != 0;
        let nd_opt: Option<(Seq<bool>, int)> = if has_nodata {
            decode_mask_spec(bb, pos + 1, n as nat, eff_shape)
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
                    let bg_opt: Option<(Option<u64>, Seq<bool>, int)> = if has_bg {
                        if p1 + 1 + (w as int) > bb.len() {
                            None
                        } else {
                            let bg = wbits(bb, p1 + 1, w as nat) as u64;
                            match decode_mask_spec(bb, p1 + 1 + (w as int), n as nat, eff_shape) {
                                None => None,
                                Some((fg_mask, p2)) => {
                                    if !check_fg_subset_spec(fg_mask, nodata_valid, 0) {
                                        None
                                    } else {
                                        Some((Some(bg), fg_mask, p2))
                                    }
                                }
                            }
                        }
                    } else {
                        Some((None, nodata_valid, p1 + 1))
                    };
                    match bg_opt {
                        None => None,
                        Some((bg_raw, valid, p2)) => {
                            if dtype.is_float_spec() {
                                let has_nan_nodata = has_nodata && matches!(nodata, NodataValue::FloatNaN);
                                match FloatTransformMeta::decode_spec(bb, p2, dtype, has_nan_nodata) {
                                    None => None,
                                    Some((fmeta, p3)) => {
                                        let pay_opt: Option<(Seq<u64>, int)> = if has_nan_nodata && !fmeta.all_nans_canonical {
                                            let n_inv = count_false_from_spec(nodata_valid, 0);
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
                                                            decode_mask_spec(bb, p5, n as nat, eff_shape)
                                                        } else {
                                                            Some((Seq::empty(), p5))
                                                        };
                                                        match signs_opt {
                                                            None => None,
                                                            Some((float_signs, p6)) => Some((
                                                                LpPreambleSpec {
                                                                    has_nodata,
                                                                    nodata_valid,
                                                                    bg_raw,
                                                                    valid,
                                                                    eff_width: fmeta.eff_width,
                                                                    float_meta: Some(fmeta),
                                                                    int_step: 1u64,
                                                                    nan_payloads,
                                                                    ulp_errs,
                                                                    float_signs,
                                                                },
                                                                p6,
                                                            )),
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            } else {
                                if p2 < 0 || p2 + 1 > bb.len() {
                                    None
                                } else {
                                    let has_int_step = bb[p2] != 0;
                                    let step_opt: Option<(u64, int)> = if has_int_step {
                                        let k_step: u32 = if w - 1 < 2 { (w - 1) as u32 } else { 2u32 };
                                        match decode_unsigned_subexp_spec(bb, p2 + 1, k_step, w) {
                                            None => None,
                                            Some((m2, p3)) => {
                                                if m2 > (u64::MAX - 2) {
                                                    None
                                                } else {
                                                    Some(((m2 + 2) as u64, p3))
                                                }
                                            }
                                        }
                                    } else {
                                        Some((1u64, p2 + 1))
                                    };
                                    match step_opt {
                                        None => None,
                                        Some((int_step, p3)) => Some((
                                            LpPreambleSpec {
                                                has_nodata,
                                                nodata_valid,
                                                bg_raw,
                                                valid,
                                                eff_width: int_quant_eff_width_spec(dtype, int_step),
                                                float_meta: None,
                                                int_step,
                                                nan_payloads: Seq::empty(),
                                                ulp_errs: Seq::empty(),
                                                float_signs: Seq::empty(),
                                            },
                                            p3,
                                        )),
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[verifier::rlimit(30)]
pub(crate) fn read_lp_preamble(
    reader: &mut BitReader<'_>,
    eff_shape: &[usize],
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
) -> (res: Result<LpPreamble, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(pre) => {
                pre.wf(n, dtype)
                && decode_lp_preamble_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                    n,
                    dtype,
                    nodata,
                ) == Some((pre.spec_view(), final(reader).pos() as int))
            }
            Err(_) => {
                decode_lp_preamble_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                    n,
                    dtype,
                    nodata,
                ).is_none()
            }
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    proof {
        reveal(decode_lp_preamble_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let has_nodata = reader.read_bit()?;
    let nodata_valid = if has_nodata {
        decode_mask(reader, n, eff_shape)?
    } else {
        make_bool_vec(n, true)
    };

    let (bg_raw, valid) = if reader.read_bit()? {
        let w = dtype.bit_width();
        let ghost pre_bg_pos = reader.pos() as int;
        let bg = reader.read_bits(w)?;
        proof {
            assert(bg == wbits(bb, pre_bg_pos, w as nat) as u64);
        }
        let fg_mask = decode_mask(reader, n, eff_shape)?;
        if !check_fg_subset_exec(fg_mask.as_slice(), nodata_valid.as_slice()) {
            return Err(LpcodecError::InvalidHeader(
                "foreground mask set on nodata element",
            ));
        }
        (Some(bg), fg_mask)
    } else {
        (None, clone_bool_slice(nodata_valid.as_slice()))
    };

    if dtype.is_float() {
        let has_nan_nodata = has_nodata && matches!(nodata, NodataValue::FloatNaN);
        let fmeta = FloatTransformMeta::read(reader, dtype, has_nan_nodata)?;
        let w = dtype.bit_width();
        let payloads = if has_nan_nodata && !fmeta.all_nans_canonical {
            let n_invalid = count_false_exec(nodata_valid.as_slice());
            read_n_words_exec(reader, n_invalid, w)?
        } else {
            Vec::new()
        };
        let uerrs = if fmeta.is_decimal_scale && !fmeta.all_ulp_zero {
            let khb = k_header_bits(w, 0);
            let k_ulp_u64 = reader.read_bits(khb)?;
            if k_ulp_u64 >= w as u64 {
                return Err(LpcodecError::InvalidHeader("ulp k out of range"));
            }
            let k_ulp = k_ulp_u64 as u32;
            read_ulp_errs_exec(reader, valid.as_slice(), k_ulp, w)?
        } else {
            Vec::new()
        };
        let fsigns = if fmeta.is_sign_mag {
            decode_mask(reader, n, eff_shape)?
        } else {
            Vec::new()
        };
        Ok(LpPreamble {
            has_nodata,
            nodata_valid,
            bg_raw,
            valid,
            eff_width: fmeta.eff_width,
            float_meta: Some(fmeta),
            int_step: 1u64,
            nan_payloads: payloads,
            ulp_errs: uerrs,
            float_signs: fsigns,
        })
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
        Ok(LpPreamble {
            has_nodata,
            nodata_valid,
            bg_raw,
            valid,
            eff_width: eff_w,
            float_meta: None,
            int_step,
            nan_payloads: Vec::new(),
            ulp_errs: Vec::new(),
            float_signs: Vec::new(),
        })
    }
}

// =========================================================================
// 4. Stage B: `read_lp_pass_headers` <-> `decode_lp_pass_headers_spec`
// =========================================================================

#[verifier::opaque]
pub open spec fn read_channel_gains_into_spec(
    bb: Seq<nat>,
    pos: int,
    acc: Seq<i32>,
    rem: nat,
) -> Option<(Seq<i32>, int)>
    decreases rem,
{
    if rem == 0 {
        Some((acc, pos))
    } else if pos < 0 || pos + 1 > bb.len() {
        None
    } else if bb[pos] != 0 {
        match decode_signed_subexp_spec(bb, pos + 1, COEF_SHIFT, (COEF_SHIFT + 3) as u32) {
            Some((gv64, p1)) => {
                read_channel_gains_into_spec(bb, p1, acc.push(gv64 as i32), (rem - 1) as nat)
            }
            None => None,
        }
    } else {
        read_channel_gains_into_spec(bb, pos + 1, acc.push(0i32), (rem - 1) as nat)
    }
}

pub(crate) fn read_channel_gains_exec(
    reader: &mut BitReader<'_>,
    g_len: usize,
) -> (res: Result<Vec<i32>, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(gains) => {
                gains@.len() == g_len
                && (forall|k: int| #![trigger gains@[k]] 0 <= k < gains@.len() ==> -1024 <= gains@[k] <= 1024)
                && read_channel_gains_into_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    Seq::empty(),
                    g_len as nat,
                ) == Some((gains@, final(reader).pos() as int))
            }
            Err(_) => {
                read_channel_gains_into_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    Seq::empty(),
                    g_len as nat,
                ).is_none()
            }
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    proof { lemma_bytes_bits(reader.data_spec()); }
    let mut gains: Vec<i32> = Vec::with_capacity(g_len);
    let mut gi: usize = 0;
    while gi < g_len
        invariant
            0 <= gi <= g_len,
            gains@.len() == gi,
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            bb.len() == 8 * old(reader).data_spec().len(),
            forall|k: int| #![trigger gains@[k]] 0 <= k < gains@.len() ==> -1024 <= gains@[k] <= 1024,
            read_channel_gains_into_spec(bb, old(reader).pos() as int, Seq::empty(), g_len as nat)
                == read_channel_gains_into_spec(bb, reader.pos() as int, gains@, (g_len - gi) as nat),
        decreases g_len - gi,
    {
        proof { reveal(read_channel_gains_into_spec); }
        let ghost pre_gains = gains@;
        if reader.read_bit()? {
            let gv64 = read_signed_subexp(reader, COEF_SHIFT, COEF_SHIFT + 3)?;
            proof {
                assert(in_signed_width(gv64, 7));
                assert(-64i64 <= gv64 && gv64 <= 63i64) by (bit_vector)
                    requires (((gv64 as u64) << 57u32) as i64) >> 57u32 == gv64;
            }
            let gv = gv64 as i32;
            gains.push(gv);
            proof { assert(gains@ =~= pre_gains.push(gv)); }
        } else {
            gains.push(0);
            proof { assert(gains@ =~= pre_gains.push(0i32)); }
        }
        gi += 1;
    }
    proof { reveal(read_channel_gains_into_spec); }
    Ok(gains)
}

pub open spec fn decode_one_pass_header_spec(
    bb: Seq<nat>,
    pos: int,
    eff_shape: Seq<usize>,
    p: usize,
    cur_u_valid: Option<Seq<bool>>,
    had_diff_before: bool,
) -> Option<(PassHeaderSpec, Option<Seq<bool>>, Option<LayerSpec>, Option<Seq<bool>>, int)> {
    let m = eff_shape.len();
    let axis_len = eff_shape[p as int];
    let tail_slice = eff_shape.subrange((p + 1) as int, m as int);
    let tail_prod = shape_prod_spec(tail_slice, tail_slice.len() as int);
    if tail_prod > usize::MAX as nat {
        None
    } else {
        let tail_len: usize = tail_prod as usize;
        if axis_len <= 1 {
            Some((
                PassHeaderSpec {
                    axis_len,
                    has_undiff: cur_u_valid.is_some(),
                    use_delta: false,
                    body: BodyPassSpec::Identity,
                    undiff_coefs: None,
                },
                None,
                None,
                cur_u_valid,
                pos,
            ))
        } else {
            let can_channel = (p + 1 == m) && axis_len <= MAX_CHANNEL_SLICES && had_diff_before;
            let ch_opt: Option<(bool, int)> = if can_channel {
                if pos < 0 || pos + 1 > bb.len() {
                    None
                } else {
                    Some((bb[pos] != 0, pos + 1))
                }
            } else {
                Some((false, pos))
            };
            match ch_opt {
                None => None,
                Some((is_ch, p1)) => {
                    let has_undiff = cur_u_valid.is_some();
                    let delta_opt: Option<(bool, int)> = if has_undiff {
                        if p1 < 0 || p1 + 1 > bb.len() {
                            None
                        } else {
                            Some((bb[p1] != 0, p1 + 1))
                        }
                    } else {
                        Some((false, p1))
                    };
                    match delta_opt {
                        None => None,
                        Some((use_delta, p2)) => {
                            let body_opt: Option<(BodyPassSpec, int)> = if had_diff_before {
                                if is_ch {
                                    match read_channel_gains_into_spec(bb, p2, Seq::empty(), (axis_len - 1) as nat) {
                                        Some((gains, p3)) => Some((BodyPassSpec::Channel(gains), p3)),
                                        None => None,
                                    }
                                } else {
                                    match read_ar2_coefs_spec(bb, p2) {
                                        Some((c, p3)) => {
                                            if c.c1 == 0 && c.c2 == 0 {
                                                Some((BodyPassSpec::Identity, p3))
                                            } else {
                                                Some((BodyPassSpec::Homogeneous(c), p3))
                                            }
                                        }
                                        None => None,
                                    }
                                }
                            } else {
                                Some((BodyPassSpec::Identity, p2))
                            };
                            match body_opt {
                                None => None,
                                Some((body, p3)) => {
                                    let uc_opt: Option<(Option<Ar2Coefs>, int)> = if has_undiff {
                                        match read_ar2_coefs_spec(bb, p3) {
                                            Some((c, p4)) => Some((Some(c), p4)),
                                            None => None,
                                        }
                                    } else {
                                        Some((None, p3))
                                    };
                                    match uc_opt {
                                        None => None,
                                        Some((undiff_coefs, p4)) => {
                                            let hdr = PassHeaderSpec {
                                                axis_len,
                                                has_undiff,
                                                use_delta,
                                                body,
                                                undiff_coefs,
                                            };
                                            match cur_u_valid {
                                                None => Some((hdr, None, None, None, p4)),
                                                Some(u_valid) => {
                                                    if use_delta {
                                                        if tail_len == 0 || (axis_len as nat) * (tail_len as nat) > usize::MAX as nat {
                                                            None
                                                        } else {
                                                            let body_len: nat = (axis_len as nat) * (tail_len as nat);
                                                            if u_valid.len() != body_len {
                                                                None
                                                            } else {
                                                                let (next_valid, body_valid) =
                                                                    peel_validity_masks_spec(u_valid, axis_len as nat, tail_len as nat);
                                                                let pushed = LayerSpec {
                                                                    start_axis: p,
                                                                    vals: Seq::new(body_len, |_i: int| 0i64),
                                                                    valid: body_valid,
                                                                };
                                                                Some((hdr, Some(u_valid), Some(pushed), Some(next_valid), p4))
                                                            }
                                                        }
                                                    } else {
                                                        let len = u_valid.len();
                                                        let pushed = LayerSpec {
                                                            start_axis: p,
                                                            vals: Seq::new(len, |_i: int| 0i64),
                                                            valid: u_valid,
                                                        };
                                                        Some((hdr, None, Some(pushed), None, p4))
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_pass_headers_loop_spec(
    bb: Seq<nat>,
    pos: int,
    eff_shape: Seq<usize>,
    cur_u_valid: Option<Seq<bool>>,
    headers_acc: Seq<PassHeaderSpec>,
    saved_acc: Seq<Option<Seq<bool>>>,
    layers_acc: Seq<LayerSpec>,
    p: int,
) -> Option<(
    Seq<PassHeaderSpec>,
    Seq<Option<Seq<bool>>>,
    Seq<LayerSpec>,
    Option<Seq<bool>>,
    int,
)>
    decreases eff_shape.len() - p,
{
    if p < 0 || p >= eff_shape.len() {
        Some((headers_acc, saved_acc, layers_acc, cur_u_valid, pos))
    } else {
        match decode_one_pass_header_spec(
            bb, pos, eff_shape, p as usize, cur_u_valid, layers_acc.len() > 0,
        ) {
            None => None,
            Some((hdr, saved_slot, pushed_opt, next_u_valid, p_next)) => {
                let next_layers = match pushed_opt {
                    Some(l) => layers_acc.push(l),
                    None => layers_acc,
                };
                decode_pass_headers_loop_spec(
                    bb,
                    p_next,
                    eff_shape,
                    next_u_valid,
                    headers_acc.push(hdr),
                    saved_acc.push(saved_slot),
                    next_layers,
                    p + 1,
                )
            }
        }
    }
}

fn read_one_pass_header_exec(
    reader: &mut BitReader<'_>,
    eff_shape: &[usize],
    p: usize,
    cur_undiff_valid: &mut Option<Vec<bool>>,
    headers: &mut Vec<PassHeader>,
    saved_undiff_valids: &mut Vec<Option<Vec<bool>>>,
    diff_layers: &mut Vec<Layer>,
) -> (res: Result<(), LpcodecError>)
    requires
        old(reader).wf(),
        p < eff_shape@.len(),
        old(headers)@.len() == p,
        old(saved_undiff_valids)@.len() == p,
        forall|k: int| #![trigger old(diff_layers)@[k]] 0 <= k < old(diff_layers)@.len() ==> (
            old(diff_layers)@[k].vals@.len() == old(diff_layers)@[k].valid@.len()
            && old(diff_layers)@[k].vals@ =~= Seq::new(old(diff_layers)@[k].valid@.len(), |_i: int| 0i64)
            && old(diff_layers)@[k].start_axis < eff_shape@.len()
        ),
        forall|k: int| #![trigger old(headers)@[k]] 0 <= k < old(headers)@.len() ==>
            PassHeader::wf_spec(old(headers)@[k].spec_view()),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(()) => {
                final(headers)@.len() == p + 1
                && final(saved_undiff_valids)@.len() == p + 1
                && (forall|k: int| #![trigger final(diff_layers)@[k]] 0 <= k < final(diff_layers)@.len() ==> (
                    final(diff_layers)@[k].vals@.len() == final(diff_layers)@[k].valid@.len()
                    && final(diff_layers)@[k].vals@ =~= Seq::new(final(diff_layers)@[k].valid@.len(), |_i: int| 0i64)
                    && final(diff_layers)@[k].start_axis < eff_shape@.len()
                ))
                && (forall|k: int| #![trigger final(headers)@[k]] 0 <= k < final(headers)@.len() ==>
                    PassHeader::wf_spec(final(headers)@[k].spec_view()))
                && match decode_one_pass_header_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                    p,
                    opt_vec_bool_to_spec(*old(cur_undiff_valid)),
                    old(diff_layers)@.len() > 0,
                ) {
                    Some((hdr, sv_slot, pushed_opt, next_uv, p_end)) => {
                        final(reader).pos() as int == p_end
                        && opt_vec_bool_to_spec(*final(cur_undiff_valid)) == next_uv
                        && headers_to_spec(final(headers)@) =~= headers_to_spec(old(headers)@).push(hdr)
                        && saved_valids_to_spec(final(saved_undiff_valids)@)
                            =~= saved_valids_to_spec(old(saved_undiff_valids)@).push(sv_slot)
                        && layers_to_spec(final(diff_layers)@) =~= match pushed_opt {
                            Some(l) => layers_to_spec(old(diff_layers)@).push(l),
                            None => layers_to_spec(old(diff_layers)@),
                        }
                    }
                    None => false,
                }
            }
            Err(_) => {
                decode_one_pass_header_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                    p,
                    opt_vec_bool_to_spec(*old(cur_undiff_valid)),
                    old(diff_layers)@.len() > 0,
                ).is_none()
            }
        },
{
    proof { lemma_bytes_bits(reader.data_spec()); }
    let m = eff_shape.len();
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
        return Ok(());
    }

    let had_diff_before = diff_layers.len() > 0;
    let can_channel = p + 1 == m && axis_len <= MAX_CHANNEL_SLICES && had_diff_before;
    let is_ch = if can_channel { reader.read_bit()? } else { false };
    let has_undiff = cur_undiff_valid.is_some();
    let use_delta = if has_undiff { reader.read_bit()? } else { false };

    let body = if had_diff_before {
        if is_ch {
            let gains = read_channel_gains_exec(reader, axis_len - 1)?;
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
                proof {
                    if tail_len > 0 && axis_len > usize::MAX / tail_len {
                        assert((axis_len as nat) * (tail_len as nat) > usize::MAX as nat) by (nonlinear_arith)
                            requires tail_len >= 1, axis_len > usize::MAX / tail_len;
                    }
                }
                return Err(LpcodecError::InvalidHeader("delta layer length overflow"));
            }
            proof {
                assert((axis_len as nat) * (tail_len as nat) <= usize::MAX as nat) by (nonlinear_arith)
                    requires tail_len > 0, axis_len <= usize::MAX / tail_len;
                lemma_peel_validity_masks_len(u_valid@, axis_len as nat, tail_len as nat);
            }
            let body_len = axis_len * tail_len;
            if u_valid.len() != body_len {
                return Err(LpcodecError::InvalidHeader("delta layer length mismatch"));
            }
            let (next_valid, body_valid) = derive_peel_masks(u_valid.as_slice(), axis_len, tail_len);
            saved_undiff_valids.push(Some(u_valid));
            diff_layers.push(Layer {
                start_axis: p,
                vals: make_i64_zeros(body_len),
                valid: body_valid,
            });
            *cur_undiff_valid = Some(next_valid);
        } else {
            saved_undiff_valids.push(None);
            let len = u_valid.len();
            diff_layers.push(Layer {
                start_axis: p,
                vals: make_i64_zeros(len),
                valid: u_valid,
            });
            *cur_undiff_valid = None;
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
    Ok(())
}

#[allow(clippy::type_complexity)]
pub(crate) fn read_lp_pass_headers(
    reader: &mut BitReader<'_>,
    eff_shape: &[usize],
    valid: &[bool],
) -> (res: Result<
    (Vec<PassHeader>, Vec<Option<Vec<bool>>>, Vec<Layer>, Option<Vec<bool>>),
    LpcodecError,
>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok((headers, saved_valids, diff_layers, cur_uv)) => {
                headers@.len() == eff_shape@.len()
                && saved_valids@.len() == eff_shape@.len()
                && (forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==> (
                    diff_layers@[k].vals@.len() == diff_layers@[k].valid@.len()
                    && diff_layers@[k].vals@ =~= Seq::new(diff_layers@[k].valid@.len(), |_i: int| 0i64)
                    && diff_layers@[k].start_axis < eff_shape@.len()
                ))
                && (forall|k: int| #![trigger headers@[k]] 0 <= k < headers@.len() ==>
                    PassHeader::wf_spec(headers@[k].spec_view()))
                && decode_pass_headers_loop_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                    Some(valid@),
                    Seq::empty(),
                    Seq::empty(),
                    Seq::empty(),
                    0,
                ) == Some((
                    headers_to_spec(headers@),
                    saved_valids_to_spec(saved_valids@),
                    layers_to_spec(diff_layers@),
                    opt_vec_bool_to_spec(cur_uv),
                    final(reader).pos() as int,
                ))
            }
            Err(_) => {
                decode_pass_headers_loop_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                    Some(valid@),
                    Seq::empty(),
                    Seq::empty(),
                    Seq::empty(),
                    0,
                ).is_none()
            }
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    let m = eff_shape.len();
    let mut headers: Vec<PassHeader> = Vec::with_capacity(m);
    let mut cur_undiff_valid: Option<Vec<bool>> = Some(clone_bool_slice(valid));
    let mut saved_undiff_valids: Vec<Option<Vec<bool>>> = Vec::with_capacity(m);
    let mut diff_layers: Vec<Layer> = Vec::new();
    proof {
        assert(headers_to_spec(headers@) =~= Seq::empty());
        assert(saved_valids_to_spec(saved_undiff_valids@) =~= Seq::empty());
        assert(layers_to_spec(diff_layers@) =~= Seq::empty());
    }

    let mut p: usize = 0;
    while p < m
        invariant
            0 <= p <= m,
            m == eff_shape@.len(),
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            headers@.len() == p,
            saved_undiff_valids@.len() == p,
            forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==> (
                diff_layers@[k].vals@.len() == diff_layers@[k].valid@.len()
                && diff_layers@[k].vals@ =~= Seq::new(diff_layers@[k].valid@.len(), |_i: int| 0i64)
                && diff_layers@[k].start_axis < m
            ),
            forall|k: int| #![trigger headers@[k]] 0 <= k < headers@.len() ==>
                PassHeader::wf_spec(headers@[k].spec_view()),
            decode_pass_headers_loop_spec(
                bb, old(reader).pos() as int, eff_shape@, Some(valid@), Seq::empty(), Seq::empty(), Seq::empty(), 0,
            ) == decode_pass_headers_loop_spec(
                bb,
                reader.pos() as int,
                eff_shape@,
                opt_vec_bool_to_spec(cur_undiff_valid),
                headers_to_spec(headers@),
                saved_valids_to_spec(saved_undiff_valids@),
                layers_to_spec(diff_layers@),
                p as int,
            ),
        decreases m - p,
    {
        proof { reveal(decode_pass_headers_loop_spec); }
        read_one_pass_header_exec(
            reader,
            eff_shape,
            p,
            &mut cur_undiff_valid,
            &mut headers,
            &mut saved_undiff_valids,
            &mut diff_layers,
        )?;
        p += 1;
    }
    proof { reveal(decode_pass_headers_loop_spec); }
    Ok((headers, saved_undiff_valids, diff_layers, cur_undiff_valid))
}

// =========================================================================
// 5. Stage C: `read_lp_corner_and_residuals` <-> `decode_lp_corner_and_layers_spec`
// =========================================================================

pub open spec fn decode_corner_spec(
    bb: Seq<nat>,
    pos: int,
    cur_u_valid: Option<Seq<bool>>,
    m: usize,
    eff_width: u32,
) -> Option<(Option<LayerSpec>, int)> {
    match cur_u_valid {
        None => Some((None, pos)),
        Some(u_valid) => {
            let zeros = Seq::new(u_valid.len(), |_i: int| 0i64);
            if u_valid.len() > 0 && u_valid[0] {
                if pos < 0 || pos + (eff_width as int) > bb.len() {
                    None
                } else {
                    let raw = wbits(bb, pos, eff_width as nat) as u64;
                    let v0 = sign_extend_spec(raw, eff_width);
                    Some((
                        Some(LayerSpec {
                            start_axis: m,
                            vals: zeros.update(0, v0),
                            valid: u_valid,
                        }),
                        pos + (eff_width as int),
                    ))
                }
            } else {
                Some((
                    Some(LayerSpec {
                        start_axis: m,
                        vals: zeros,
                        valid: u_valid,
                    }),
                    pos,
                ))
            }
        }
    }
}

/// Tail-recursive spec: decode `pending_rev` from back (`last`) to front (`0`), pushing onto `decoded_acc`.
#[verifier::opaque]
pub open spec fn decode_layers_loop_spec(
    bb: Seq<nat>,
    pos: int,
    pending_rev: Seq<LayerSpec>,
    decoded_acc: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    eff_width: u32,
    k_hdr_bits: u32,
) -> Option<(Seq<LayerSpec>, int)>
    decreases pending_rev.len(),
{
    if pending_rev.len() == 0 {
        Some((decoded_acc, pos))
    } else {
        let top = pending_rev[pending_rev.len() - 1];
        let rest = pending_rev.subrange(0, (pending_rev.len() - 1) as int);
        let lshape = eff_shape.subrange(top.start_axis as int, eff_shape.len() as int);
        match decode_layer_residuals_spec(bb, pos, top.valid, lshape, eff_width, k_hdr_bits) {
            Some((vals, p_next)) => decode_layers_loop_spec(
                bb,
                p_next,
                rest,
                decoded_acc.push(LayerSpec {
                    start_axis: top.start_axis,
                    vals,
                    valid: top.valid,
                }),
                eff_shape,
                eff_width,
                k_hdr_bits,
            ),
            None => None,
        }
    }
}

pub open spec fn reverse_layer_specs(s: Seq<LayerSpec>) -> Seq<LayerSpec> {
    Seq::new(s.len(), |k: int| s[s.len() - 1 - k])
}

#[verifier::opaque]
pub open spec fn decode_lp_corner_and_layers_spec(
    bb: Seq<nat>,
    pos: int,
    cur_u_valid: Option<Seq<bool>>,
    empty_layers: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    eff_width: u32,
    k_hdr_bits: u32,
) -> Option<(Option<LayerSpec>, Seq<LayerSpec>, int)> {
    match decode_corner_spec(bb, pos, cur_u_valid, eff_shape.len() as usize, eff_width) {
        None => None,
        Some((undiff, p1)) => {
            match decode_layers_loop_spec(
                bb,
                p1,
                reverse_layer_specs(empty_layers),
                Seq::empty(),
                eff_shape,
                eff_width,
                k_hdr_bits,
            ) {
                Some((decoded, p2)) => Some((undiff, decoded, p2)),
                None => None,
            }
        }
    }
}

pub(crate) fn read_lp_corner_and_residuals(
    reader: &mut BitReader<'_>,
    cur_undiff_valid: Option<Vec<bool>>,
    diff_layers: Vec<Layer>,
    eff_shape: &[usize],
    eff_width: u32,
    k_hdr_bits: u32,
) -> (res: Result<(Option<Layer>, Vec<Layer>), LpcodecError>)
    requires
        old(reader).wf(),
        1 <= eff_width <= 64,
        k_hdr_bits <= 6,
        forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==> (
            diff_layers@[k].vals@.len() == diff_layers@[k].valid@.len()
            && diff_layers@[k].vals@ =~= Seq::new(diff_layers@[k].valid@.len(), |_i: int| 0i64)
            && diff_layers@[k].start_axis < eff_shape@.len()
        ),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok((undiff, decoded_layers)) => {
                (match undiff {
                    Some(ref u) => u.vals@.len() == u.valid@.len(),
                    None => true,
                })
                && (forall|k: int| #![trigger decoded_layers@[k]] 0 <= k < decoded_layers@.len() ==>
                    decoded_layers@[k].vals@.len() == decoded_layers@[k].valid@.len())
                && decode_lp_corner_and_layers_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    opt_vec_bool_to_spec(cur_undiff_valid),
                    layers_to_spec(diff_layers@),
                    eff_shape@,
                    eff_width,
                    k_hdr_bits,
                ) == Some((
                    opt_layer_to_spec(undiff),
                    layers_to_spec(decoded_layers@),
                    final(reader).pos() as int,
                ))
            }
            Err(_) => {
                decode_lp_corner_and_layers_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    opt_vec_bool_to_spec(cur_undiff_valid),
                    layers_to_spec(diff_layers@),
                    eff_shape@,
                    eff_width,
                    k_hdr_bits,
                ).is_none()
            }
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    let ghost p0 = reader.pos() as int;
    let ghost init_uv_spec = opt_vec_bool_to_spec(cur_undiff_valid);
    let ghost init_layers_spec = layers_to_spec(diff_layers@);
    proof {
        reveal(decode_lp_corner_and_layers_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let m = eff_shape.len();
    let undiff: Option<Layer> = if let Some(u_valid) = cur_undiff_valid {
        let mut vals = make_i64_zeros(u_valid.len());
        let ghost zeros = vals@;
        if u_valid.len() > 0 && u_valid[0] {
            let ghost pre_cpos = reader.pos() as int;
            let raw = reader.read_bits(eff_width)?;
            proof {
                assert(raw == wbits(bb, pre_cpos, eff_width as nat) as u64);
            }
            vals.set(0, sign_extend(raw, eff_width));
            proof { assert(vals@ =~= zeros.update(0, sign_extend_spec(raw, eff_width))); }
        }
        Some(Layer {
            start_axis: m,
            vals,
            valid: u_valid,
        })
    } else {
        None
    };

    let ghost p1 = reader.pos() as int;
    let mut pending_layers = reverse_layers(diff_layers);
    let mut decoded_layers: Vec<Layer> = Vec::with_capacity(pending_layers.len());
    proof {
        assert(layers_to_spec(pending_layers@) =~= reverse_layer_specs(init_layers_spec));
        assert(layers_to_spec(decoded_layers@) =~= Seq::empty());
        assert(decode_corner_spec(bb, p0, init_uv_spec, m, eff_width) == Some((opt_layer_to_spec(undiff), p1)));
    }

    while pending_layers.len() > 0
        invariant
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            p0 == old(reader).pos() as int,
            init_uv_spec == opt_vec_bool_to_spec(cur_undiff_valid),
            init_layers_spec == layers_to_spec(diff_layers@),
            1 <= eff_width <= 64,
            k_hdr_bits <= 6,
            eff_shape@.len() == m,
            match undiff {
                Some(ref u) => u.vals@.len() == u.valid@.len(),
                None => true,
            },
            decode_corner_spec(bb, p0, init_uv_spec, m, eff_width)
                == Some((opt_layer_to_spec(undiff), p1)),
            forall|k: int| #![trigger pending_layers@[k]] 0 <= k < pending_layers@.len() ==> (
                pending_layers@[k].vals@.len() == pending_layers@[k].valid@.len()
                && pending_layers@[k].vals@ =~= Seq::new(pending_layers@[k].valid@.len(), |_i: int| 0i64)
                && pending_layers@[k].start_axis < m
            ),
            forall|k: int| #![trigger decoded_layers@[k]] 0 <= k < decoded_layers@.len() ==> (
                decoded_layers@[k].vals@.len() == decoded_layers@[k].valid@.len()
            ),
            decode_layers_loop_spec(
                bb, p1, reverse_layer_specs(init_layers_spec), Seq::empty(), eff_shape@, eff_width, k_hdr_bits,
            ) == decode_layers_loop_spec(
                bb,
                reader.pos() as int,
                layers_to_spec(pending_layers@),
                layers_to_spec(decoded_layers@),
                eff_shape@,
                eff_width,
                k_hdr_bits,
            ),
        decreases pending_layers@.len(),
    {
        proof {
            reveal(decode_lp_corner_and_layers_spec);
            reveal(decode_layers_loop_spec);
        }
        let ghost pre_pend = layers_to_spec(pending_layers@);
        let ghost pre_dec = layers_to_spec(decoded_layers@);
        let mut layer_tmp = pending_layers.pop().unwrap();
        proof {
            assert(layer_tmp.spec_view() == pre_pend[pre_pend.len() - 1]);
            assert(layers_to_spec(pending_layers@) =~= pre_pend.subrange(0, (pre_pend.len() - 1) as int));
        }
        read_layer_residuals(reader, &mut layer_tmp, eff_shape, eff_width, k_hdr_bits)?;
        let ghost done_spec = layer_tmp.spec_view();
        decoded_layers.push(layer_tmp);
        proof {
            assert(layers_to_spec(decoded_layers@) =~= pre_dec.push(done_spec));
        }
    }
    proof {
        reveal(decode_lp_corner_and_layers_spec);
        reveal(decode_layers_loop_spec);
        assert(layers_to_spec(pending_layers@).len() == 0);
    }
    Ok((undiff, decoded_layers))
}

// =========================================================================
// 6. Stage D: `invert_lp_cascade` <-> `invert_cascade_from_spec`
// =========================================================================

pub open spec fn map_ar2_inv_layers_spec(
    layers: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    p: int,
    coefs: Ar2Coefs,
    eff_width: u32,
) -> Seq<LayerSpec> {
    Seq::new(layers.len(), |j: int| LayerSpec {
        start_axis: layers[j].start_axis,
        vals: ar2_layer_exec_inverse_spec(layers[j].vals, layers[j].valid, eff_shape, p, coefs, eff_width),
        valid: layers[j].valid,
    })
}

pub open spec fn map_channel_inv_layers_spec(
    layers: Seq<LayerSpec>,
    axis_len: nat,
    gains: Seq<i32>,
    eff_width: u32,
) -> Seq<LayerSpec> {
    Seq::new(layers.len(), |j: int| LayerSpec {
        start_axis: layers[j].start_axis,
        vals: channel_layer_inverse_spec(layers[j].vals, layers[j].valid, axis_len, gains, eff_width),
        valid: layers[j].valid,
    })
}

pub open spec fn invert_one_pass_spec(
    hdr: PassHeaderSpec,
    saved_valid_slot: Option<Seq<bool>>,
    undiff: Option<LayerSpec>,
    diff_layers: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    p_inv: usize,
    eff_width: u32,
) -> Option<(Option<LayerSpec>, Seq<LayerSpec>)> {
    let tail_slice = eff_shape.subrange((p_inv + 1) as int, eff_shape.len() as int);
    let tail_prod = shape_prod_spec(tail_slice, tail_slice.len() as int);
    if tail_prod > usize::MAX as nat {
        None
    } else {
        let tail_len: usize = tail_prod as usize;
        if hdr.axis_len <= 1 {
            let next_u = match undiff {
                Some(u) => Some(LayerSpec {
                    start_axis: p_inv,
                    vals: u.vals,
                    valid: u.valid,
                }),
                None => None,
            };
            Some((next_u, diff_layers))
        } else {
            let step_u_opt: Option<(Option<LayerSpec>, Seq<LayerSpec>)> = if hdr.has_undiff {
                if diff_layers.len() == 0 {
                    None
                } else {
                    let body_p = diff_layers[diff_layers.len() - 1];
                    let rem_layers = diff_layers.subrange(0, (diff_layers.len() - 1) as int);
                    let coefs = match hdr.undiff_coefs {
                        Some(c) => c,
                        None => Ar2Coefs { c1: 0, c2: 0 },
                    };
                    if hdr.use_delta {
                        match (undiff, saved_valid_slot) {
                            (Some(next_u), Some(prev_valid)) => {
                                if tail_len == 0
                                    || (hdr.axis_len as nat) * (tail_len as nat) > usize::MAX as nat
                                {
                                    None
                                } else {
                                    let body_len: nat = (hdr.axis_len as nat) * (tail_len as nat);
                                    if next_u.vals.len() != tail_len
                                        || next_u.valid.len() != tail_len
                                        || body_p.vals.len() != body_len
                                        || prev_valid.len() != body_len
                                    {
                                        None
                                    } else {
                                        let rec_vals = peel_layer_inverse_spec(
                                            next_u.vals,
                                            next_u.valid,
                                            body_p.vals,
                                            prev_valid,
                                            hdr.axis_len as nat,
                                            tail_len as nat,
                                            coefs,
                                            eff_width,
                                        );
                                        Some((
                                            Some(LayerSpec {
                                                start_axis: p_inv,
                                                vals: rec_vals,
                                                valid: prev_valid,
                                            }),
                                            rem_layers,
                                        ))
                                    }
                                }
                            }
                            _ => None,
                        }
                    } else {
                        let rec_vals = ar2_layer_exec_inverse_spec(
                            body_p.vals, body_p.valid, eff_shape, p_inv as int, coefs, eff_width,
                        );
                        Some((
                            Some(LayerSpec {
                                start_axis: body_p.start_axis,
                                vals: rec_vals,
                                valid: body_p.valid,
                            }),
                            rem_layers,
                        ))
                    }
                }
            } else {
                Some((undiff, diff_layers))
            };
            match step_u_opt {
                None => None,
                Some((u_out, rem_layers)) => {
                    let d_out = match hdr.body {
                        BodyPassSpec::Identity => rem_layers,
                        BodyPassSpec::Homogeneous(c) => {
                            map_ar2_inv_layers_spec(rem_layers, eff_shape, p_inv as int, c, eff_width)
                        }
                        BodyPassSpec::Channel(gains) => {
                            map_channel_inv_layers_spec(rem_layers, hdr.axis_len as nat, gains, eff_width)
                        }
                    };
                    Some((u_out, d_out))
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn invert_cascade_from_spec(
    headers: Seq<PassHeaderSpec>,
    saved_valids: Seq<Option<Seq<bool>>>,
    undiff: Option<LayerSpec>,
    diff_layers: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    eff_width: u32,
    p_top: int,
) -> Option<(Option<LayerSpec>, Seq<LayerSpec>)>
    decreases p_top,
{
    if p_top <= 0 {
        Some((undiff, diff_layers))
    } else {
        let p = (p_top - 1) as usize;
        match invert_one_pass_spec(
            headers[p_top - 1],
            saved_valids[p_top - 1],
            undiff,
            diff_layers,
            eff_shape,
            p,
            eff_width,
        ) {
            Some((u_prev, d_prev)) => invert_cascade_from_spec(
                headers, saved_valids, u_prev, d_prev, eff_shape, eff_width, p_top - 1,
            ),
            None => None,
        }
    }
}

fn map_ar2_inv_layers_exec(
    diff_layers: Vec<Layer>,
    eff_shape: &[usize],
    p_inv: usize,
    coef: Ar2Coefs,
    eff_width: u32,
) -> (updated: Vec<Layer>)
    requires
        p_inv < eff_shape@.len(),
        1 <= eff_width <= 64,
        coef.is_valid_q4(),
        forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==>
            diff_layers@[k].vals@.len() == diff_layers@[k].valid@.len(),
    ensures
        forall|k: int| #![trigger updated@[k]] 0 <= k < updated@.len() ==>
            updated@[k].vals@.len() == updated@[k].valid@.len(),
        layers_to_spec(updated@)
            =~= map_ar2_inv_layers_spec(layers_to_spec(diff_layers@), eff_shape@, p_inv as int, coef, eff_width),
{
    let ghost orig_specs = layers_to_spec(diff_layers@);
    let n_l = diff_layers.len();
    let mut rev = reverse_layers(diff_layers);
    let mut updated: Vec<Layer> = Vec::with_capacity(n_l);
    while rev.len() > 0
        invariant
            p_inv < eff_shape@.len(),
            1 <= eff_width <= 64,
            coef.is_valid_q4(),
            n_l == orig_specs.len(),
            updated@.len() + rev@.len() == n_l,
            forall|k: int| #![trigger rev@[k]] 0 <= k < rev@.len() ==> (
                rev@[k].vals@.len() == rev@[k].valid@.len()
                && rev@[k].spec_view() == orig_specs[n_l - 1 - k]
            ),
            forall|k: int| #![trigger updated@[k]] 0 <= k < updated@.len() ==> (
                updated@[k].vals@.len() == updated@[k].valid@.len()
                && updated@[k].spec_view()
                    == map_ar2_inv_layers_spec(orig_specs, eff_shape@, p_inv as int, coef, eff_width)[k]
            ),
        decreases rev@.len(),
    {
        if let Some(mut layer_tmp) = rev.pop() {
            let ghost idx = updated@.len() as int;
            proof {
                assert(layer_tmp.spec_view() == orig_specs[idx]);
                lemma_ar2_exec_inverse_len(
                    layer_tmp.vals@, layer_tmp.valid@, eff_shape@, p_inv as int, coef, eff_width,
                );
            }
            apply_ar2_inverse_layer(&mut layer_tmp, eff_shape, p_inv, coef, eff_width);
            updated.push(layer_tmp);
        }
    }
    updated
}

fn map_channel_inv_layers_exec(
    diff_layers: Vec<Layer>,
    axis_len: usize,
    gains: &[i32],
    eff_width: u32,
) -> (updated: Vec<Layer>)
    requires
        axis_len >= 2,
        gains@.len() == axis_len - 1,
        forall|gi: int| #![trigger gains@[gi]] 0 <= gi < gains@.len() ==> -1024 <= gains@[gi] <= 1024,
        1 <= eff_width <= 64,
        forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==>
            diff_layers@[k].vals@.len() == diff_layers@[k].valid@.len(),
    ensures
        forall|k: int| #![trigger updated@[k]] 0 <= k < updated@.len() ==>
            updated@[k].vals@.len() == updated@[k].valid@.len(),
        layers_to_spec(updated@)
            =~= map_channel_inv_layers_spec(layers_to_spec(diff_layers@), axis_len as nat, gains@, eff_width),
{
    let ghost orig_specs = layers_to_spec(diff_layers@);
    let n_l = diff_layers.len();
    let mut rev = reverse_layers(diff_layers);
    let mut updated: Vec<Layer> = Vec::with_capacity(n_l);
    while rev.len() > 0
        invariant
            axis_len >= 2,
            gains@.len() == axis_len - 1,
            forall|gi: int| #![trigger gains@[gi]] 0 <= gi < gains@.len() ==> -1024 <= gains@[gi] <= 1024,
            1 <= eff_width <= 64,
            n_l == orig_specs.len(),
            updated@.len() + rev@.len() == n_l,
            forall|k: int| #![trigger rev@[k]] 0 <= k < rev@.len() ==> (
                rev@[k].vals@.len() == rev@[k].valid@.len()
                && rev@[k].spec_view() == orig_specs[n_l - 1 - k]
            ),
            forall|k: int| #![trigger updated@[k]] 0 <= k < updated@.len() ==> (
                updated@[k].vals@.len() == updated@[k].valid@.len()
                && updated@[k].spec_view()
                    == map_channel_inv_layers_spec(orig_specs, axis_len as nat, gains@, eff_width)[k]
            ),
        decreases rev@.len(),
    {
        if let Some(mut layer_tmp) = rev.pop() {
            let ghost idx = updated@.len() as int;
            proof {
                assert(layer_tmp.spec_view() == orig_specs[idx]);
                lemma_channel_inverse_len(layer_tmp.vals@, layer_tmp.valid@, axis_len as nat, gains@, eff_width);
            }
            apply_channel_inverse_layer(&mut layer_tmp, axis_len, gains, eff_width);
            updated.push(layer_tmp);
        }
    }
    updated
}

fn invert_one_pass_exec(
    hdr: &PassHeader,
    saved_valid_slot: Option<Vec<bool>>,
    undiff: Option<Layer>,
    mut diff_layers: Vec<Layer>,
    eff_shape: &[usize],
    p_inv: usize,
    eff_width: u32,
) -> (res: Result<(Option<Layer>, Vec<Layer>), LpcodecError>)
    requires
        p_inv < eff_shape@.len(),
        1 <= eff_width <= 64,
        PassHeader::wf_spec(hdr.spec_view()),
        match undiff {
            Some(ref u) => u.vals@.len() == u.valid@.len(),
            None => true,
        },
        forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==>
            diff_layers@[k].vals@.len() == diff_layers@[k].valid@.len(),
    ensures
        match res {
            Ok((u_out, d_out)) => {
                (match u_out {
                    Some(ref u) => u.vals@.len() == u.valid@.len(),
                    None => true,
                })
                && (forall|k: int| #![trigger d_out@[k]] 0 <= k < d_out@.len() ==>
                    d_out@[k].vals@.len() == d_out@[k].valid@.len())
                && invert_one_pass_spec(
                    hdr.spec_view(),
                    opt_vec_bool_to_spec(saved_valid_slot),
                    opt_layer_to_spec(undiff),
                    layers_to_spec(diff_layers@),
                    eff_shape@,
                    p_inv,
                    eff_width,
                ) == Some((opt_layer_to_spec(u_out), layers_to_spec(d_out@)))
            }
            Err(_) => {
                invert_one_pass_spec(
                    hdr.spec_view(),
                    opt_vec_bool_to_spec(saved_valid_slot),
                    opt_layer_to_spec(undiff),
                    layers_to_spec(diff_layers@),
                    eff_shape@,
                    p_inv,
                    eff_width,
                ).is_none()
            }
        },
{
    let ghost init_d_specs = layers_to_spec(diff_layers@);
    let m = eff_shape.len();
    let axis_len = hdr.axis_len;
    let has_undiff = hdr.has_undiff;
    let use_delta = hdr.use_delta;
    let undiff_coefs_opt = hdr.undiff_coefs;
    let tail_len = shape_product_checked(&eff_shape[p_inv + 1..])?;
    if axis_len <= 1 {
        let next_u = if let Some(mut u) = undiff {
            u.start_axis = p_inv;
            Some(u)
        } else {
            None
        };
        return Ok((next_u, diff_layers));
    }

    let u_out = if has_undiff {
        let body_p = match diff_layers.pop() {
            Some(l) => l,
            None => return Err(LpcodecError::InvalidHeader("missing layer during decode")),
        };
        proof {
            assert(layers_to_spec(diff_layers@)
                =~= init_d_specs.subrange(0, (init_d_specs.len() - 1) as int));
        }
        let coefs = match undiff_coefs_opt {
            Some(c) => c,
            None => Ar2Coefs { c1: 0, c2: 0 },
        };
        if use_delta {
            let next_u = match undiff {
                Some(u) => u,
                None => return Err(LpcodecError::InvalidHeader("missing undiff during decode")),
            };
            let prev_valid = match saved_valid_slot {
                Some(pv) => pv,
                None => return Err(LpcodecError::InvalidHeader("missing saved valid mask")),
            };
            if tail_len == 0 || axis_len > usize::MAX / tail_len {
                proof {
                    if tail_len > 0 && axis_len > usize::MAX / tail_len {
                        assert((axis_len as nat) * (tail_len as nat) > usize::MAX as nat) by (nonlinear_arith)
                            requires tail_len >= 1, axis_len > usize::MAX / tail_len;
                    }
                }
                return Err(LpcodecError::InvalidHeader("unpeel length overflow"));
            }
            proof {
                assert((axis_len as nat) * (tail_len as nat) <= usize::MAX as nat) by (nonlinear_arith)
                    requires tail_len > 0, axis_len <= usize::MAX / tail_len;
                lemma_peel_inverse_len(
                    next_u.vals@, next_u.valid@, body_p.vals@, prev_valid@,
                    axis_len as nat, tail_len as nat, coefs, eff_width,
                );
            }
            let body_len = axis_len * tail_len;
            if next_u.vals.len() != tail_len
                || next_u.valid.len() != tail_len
                || body_p.vals.len() != body_len
                || prev_valid.len() != body_len
            {
                return Err(LpcodecError::InvalidHeader("unpeel layer shape mismatch"));
            }
            Some(peel_undiff_inverse(
                &next_u, body_p, prev_valid, p_inv, axis_len, tail_len, coefs, eff_width,
            ))
        } else {
            let mut u = body_p;
            apply_ar2_inverse_layer(&mut u, eff_shape, p_inv, coefs, eff_width);
            Some(u)
        }
    } else {
        undiff
    };

    let d_out = match &hdr.body {
        BodyPass::Identity => diff_layers,
        BodyPass::Homogeneous(c) => {
            map_ar2_inv_layers_exec(diff_layers, eff_shape, p_inv, *c, eff_width)
        }
        BodyPass::Channel(gains) => {
            map_channel_inv_layers_exec(diff_layers, axis_len, gains.as_slice(), eff_width)
        }
    };
    Ok((u_out, d_out))
}

pub(crate) fn invert_lp_cascade(
    headers: &[PassHeader],
    saved_undiff_valids_in: Vec<Option<Vec<bool>>>,
    undiff_in: Option<Layer>,
    diff_layers_in: Vec<Layer>,
    eff_shape: &[usize],
    eff_width: u32,
) -> (res: Result<Layer, LpcodecError>)
    requires
        headers@.len() == eff_shape@.len(),
        saved_undiff_valids_in@.len() == eff_shape@.len(),
        1 <= eff_width <= 64,
        match undiff_in {
            Some(ref u) => u.vals@.len() == u.valid@.len(),
            None => true,
        },
        forall|k: int| #![trigger diff_layers_in@[k]] 0 <= k < diff_layers_in@.len() ==>
            diff_layers_in@[k].vals@.len() == diff_layers_in@[k].valid@.len(),
        forall|k: int| #![trigger headers@[k]] 0 <= k < headers@.len() ==>
            PassHeader::wf_spec(headers@[k].spec_view()),
    ensures
        match res {
            Ok(rec) => {
                rec.vals@.len() == rec.valid@.len()
                && match invert_cascade_from_spec(
                    headers_to_spec(headers@),
                    saved_valids_to_spec(saved_undiff_valids_in@),
                    opt_layer_to_spec(undiff_in),
                    layers_to_spec(diff_layers_in@),
                    eff_shape@,
                    eff_width,
                    eff_shape@.len() as int,
                ) {
                    Some((Some(r_spec), _)) => rec.spec_view() == r_spec,
                    _ => false,
                }
            }
            Err(_) => {
                match invert_cascade_from_spec(
                    headers_to_spec(headers@),
                    saved_valids_to_spec(saved_undiff_valids_in@),
                    opt_layer_to_spec(undiff_in),
                    layers_to_spec(diff_layers_in@),
                    eff_shape@,
                    eff_width,
                    eff_shape@.len() as int,
                ) {
                    None => true,
                    Some((None, _)) => true,
                    Some((Some(_), _)) => false,
                }
            }
        },
{
    let m = eff_shape.len();
    let ghost h_specs = headers_to_spec(headers@);
    let ghost sv_specs = saved_valids_to_spec(saved_undiff_valids_in@);
    let ghost init_u = opt_layer_to_spec(undiff_in);
    let ghost init_d = layers_to_spec(diff_layers_in@);
    let mut saved_undiff_valids = saved_undiff_valids_in;
    let mut undiff = undiff_in;
    let mut diff_layers = diff_layers_in;

    let mut p_inv: usize = m;
    while p_inv > 0
        invariant
            0 <= p_inv <= m,
            m == eff_shape@.len(),
            headers@.len() == m,
            saved_undiff_valids@.len() == p_inv,
            1 <= eff_width <= 64,
            h_specs == headers_to_spec(headers@),
            sv_specs == saved_valids_to_spec(saved_undiff_valids_in@),
            init_u == opt_layer_to_spec(undiff_in),
            init_d == layers_to_spec(diff_layers_in@),
            sv_specs.len() == m,
            forall|k: int| 0 <= k < p_inv ==>
                opt_vec_bool_to_spec(#[trigger] saved_undiff_valids@[k]) == sv_specs[k],
            match undiff {
                Some(ref u) => u.vals@.len() == u.valid@.len(),
                None => true,
            },
            forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==>
                diff_layers@[k].vals@.len() == diff_layers@[k].valid@.len(),
            forall|k: int| #![trigger headers@[k]] 0 <= k < headers@.len() ==>
                PassHeader::wf_spec(headers@[k].spec_view()),
            invert_cascade_from_spec(
                h_specs, sv_specs, init_u, init_d, eff_shape@, eff_width, m as int,
            ) == invert_cascade_from_spec(
                h_specs,
                sv_specs,
                opt_layer_to_spec(undiff),
                layers_to_spec(diff_layers@),
                eff_shape@,
                eff_width,
                p_inv as int,
            ),
        decreases p_inv,
    {
        proof { reveal(invert_cascade_from_spec); }
        p_inv -= 1;
        let saved_valid_slot = match saved_undiff_valids.pop() {
            Some(s) => s,
            None => None,
        };
        proof {
            assert(opt_vec_bool_to_spec(saved_valid_slot) == sv_specs[p_inv as int]);
            assert(headers@[p_inv as int].spec_view() == h_specs[p_inv as int]);
        }
        let (u_prev, d_prev) = invert_one_pass_exec(
            &headers[p_inv],
            saved_valid_slot,
            undiff,
            diff_layers,
            eff_shape,
            p_inv,
            eff_width,
        )?;
        undiff = u_prev;
        diff_layers = d_prev;
    }
    proof { reveal(invert_cascade_from_spec); }
    match undiff {
        Some(r) => Ok(r),
        None => Err(LpcodecError::InvalidHeader("no output layer reconstructed")),
    }
}

// =========================================================================
// 7. Stage E: `reconstruct_lp_elements` <-> `reconstruct_lp_elements_spec`
// =========================================================================

pub open spec fn collect_float_inverse_spec(
    mapped: Seq<i64>,
    valid: Seq<bool>,
    dtype: Dtype,
    nodata: NodataValue,
    meta: FloatTransformMeta,
    nan_payloads: Seq<u64>,
    ulp_errs: Seq<i64>,
    float_signs: Seq<bool>,
    i: int,
) -> Option<Seq<u64>>
    decreases mapped.len() - i,
{
    if i < 0 || i >= mapped.len() {
        Some(Seq::empty())
    } else {
        match float_inverse_at_spec(
            mapped, valid, dtype, nodata, meta, nan_payloads, ulp_errs, float_signs, i,
        ) {
            Some(v) => match collect_float_inverse_spec(
                mapped, valid, dtype, nodata, meta, nan_payloads, ulp_errs, float_signs, i + 1,
            ) {
                Some(rest) => Some(seq![v] + rest),
                None => None,
            },
            None => None,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub proof fn lemma_collect_float_inverse_ok(
    mapped: Seq<i64>,
    valid: Seq<bool>,
    dtype: Dtype,
    nodata: NodataValue,
    meta: FloatTransformMeta,
    nan_payloads: Seq<u64>,
    ulp_errs: Seq<i64>,
    float_signs: Seq<bool>,
    out: Seq<u64>,
    i: int,
)
    requires
        out.len() == mapped.len(),
        0 <= i <= mapped.len(),
        forall|k: int| #![trigger out[k]] i <= k < mapped.len() ==>
            float_inverse_at_spec(
                mapped, valid, dtype, nodata, meta, nan_payloads, ulp_errs, float_signs, k,
            ) == Some(out[k]),
    ensures
        collect_float_inverse_spec(
            mapped, valid, dtype, nodata, meta, nan_payloads, ulp_errs, float_signs, i,
        ) == Some(out.subrange(i, mapped.len() as int)),
    decreases mapped.len() - i,
{
    if i < mapped.len() {
        assert(float_inverse_at_spec(
            mapped, valid, dtype, nodata, meta, nan_payloads, ulp_errs, float_signs, i,
        ) == Some(out[i]));
        lemma_collect_float_inverse_ok(
            mapped, valid, dtype, nodata, meta, nan_payloads, ulp_errs, float_signs, out, i + 1,
        );
        assert(seq![out[i]] + out.subrange(i + 1, mapped.len() as int) =~= out.subrange(i, mapped.len() as int));
    }
}

#[allow(clippy::too_many_arguments)]
pub proof fn lemma_collect_float_inverse_err(
    mapped: Seq<i64>,
    valid: Seq<bool>,
    dtype: Dtype,
    nodata: NodataValue,
    meta: FloatTransformMeta,
    nan_payloads: Seq<u64>,
    ulp_errs: Seq<i64>,
    float_signs: Seq<bool>,
    i: int,
    bad_i: int,
)
    requires
        0 <= i <= bad_i < mapped.len(),
        float_inverse_at_spec(
            mapped, valid, dtype, nodata, meta, nan_payloads, ulp_errs, float_signs, bad_i,
        ).is_none(),
    ensures
        collect_float_inverse_spec(
            mapped, valid, dtype, nodata, meta, nan_payloads, ulp_errs, float_signs, i,
        ).is_none(),
    decreases bad_i - i,
{
    if i < bad_i {
        lemma_collect_float_inverse_err(
            mapped, valid, dtype, nodata, meta, nan_payloads, ulp_errs, float_signs, i + 1, bad_i,
        );
    }
}

#[verifier::opaque]
pub open spec fn merge_float_bg_into_spec(
    acc: Seq<u64>,
    nodata_valid: Seq<bool>,
    valid: Seq<bool>,
    fg_vals: Seq<u64>,
    nan_payloads: Seq<u64>,
    use_payloads: bool,
    default_nd: u64,
    bg: u64,
    ni: nat,
    i: int,
) -> Option<Seq<u64>>
    decreases nodata_valid.len() - i,
{
    if i < 0 || i >= nodata_valid.len() {
        Some(acc)
    } else if !nodata_valid[i] {
        if use_payloads {
            if ni >= nan_payloads.len() {
                None
            } else {
                merge_float_bg_into_spec(
                    acc.push(nan_payloads[ni as int]),
                    nodata_valid,
                    valid,
                    fg_vals,
                    nan_payloads,
                    use_payloads,
                    default_nd,
                    bg,
                    ni + 1,
                    i + 1,
                )
            }
        } else {
            merge_float_bg_into_spec(
                acc.push(default_nd),
                nodata_valid,
                valid,
                fg_vals,
                nan_payloads,
                use_payloads,
                default_nd,
                bg,
                ni,
                i + 1,
            )
        }
    } else if !valid[i] {
        merge_float_bg_into_spec(
            acc.push(bg),
            nodata_valid,
            valid,
            fg_vals,
            nan_payloads,
            use_payloads,
            default_nd,
            bg,
            ni,
            i + 1,
        )
    } else {
        merge_float_bg_into_spec(
            acc.push(fg_vals[i]),
            nodata_valid,
            valid,
            fg_vals,
            nan_payloads,
            use_payloads,
            default_nd,
            bg,
            ni,
            i + 1,
        )
    }
}

#[verifier::opaque]
pub open spec fn reconstruct_lp_elements_spec(
    pre: LpPreambleSpec,
    rec_vals: Seq<i64>,
    dtype: Dtype,
    nodata: NodataValue,
) -> Option<Seq<u64>> {
    let n = pre.valid.len();
    if rec_vals.len() != n {
        None
    } else {
        match pre.float_meta {
            Some(fmeta) => {
                match pre.bg_raw {
                    Some(bg) => {
                        match collect_float_inverse_spec(
                            rec_vals,
                            pre.valid,
                            dtype,
                            NodataValue::None,
                            fmeta,
                            Seq::empty(),
                            pre.ulp_errs,
                            pre.float_signs,
                            0,
                        ) {
                            None => None,
                            Some(fg_vals) => {
                                let canonical = canonical_nan_bits_spec(dtype);
                                let default_nd = match nodata {
                                    NodataValue::Bits(b) => b,
                                    NodataValue::FloatNaN => canonical,
                                    NodataValue::None => 0u64,
                                };
                                let use_payloads = matches!(nodata, NodataValue::FloatNaN) && !fmeta.all_nans_canonical;
                                merge_float_bg_into_spec(
                                    Seq::empty(),
                                    pre.nodata_valid,
                                    pre.valid,
                                    fg_vals,
                                    pre.nan_payloads,
                                    use_payloads,
                                    default_nd,
                                    bg,
                                    0nat,
                                    0int,
                                )
                            }
                        }
                    }
                    None => collect_float_inverse_spec(
                        rec_vals,
                        pre.valid,
                        dtype,
                        nodata,
                        fmeta,
                        pre.nan_payloads,
                        pre.ulp_errs,
                        pre.float_signs,
                        0,
                    ),
                }
            }
            None => {
                let nodata_bits: u64 = match nodata {
                    NodataValue::Bits(b) => b,
                    _ => 0u64,
                };
                let bg_fill: u64 = match pre.bg_raw {
                    Some(b) => b,
                    None => nodata_bits,
                };
                Some(Seq::new(n, |i: int| {
                    if !pre.nodata_valid[i] {
                        nodata_bits
                    } else if !pre.valid[i] {
                        bg_fill
                    } else {
                        int_quant_inverse_spec(dtype, rec_vals[i], pre.int_step)
                    }
                }))
            }
        }
    }
}

pub(crate) fn reconstruct_lp_elements(
    pre: &LpPreamble,
    rec_vals: &[i64],
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        pre.wf(n, dtype),
    ensures
        match res {
            Ok(out) => {
                out@.len() == n
                && reconstruct_lp_elements_spec(pre.spec_view(), rec_vals@, dtype, nodata) == Some(out@)
            }
            Err(_) => {
                reconstruct_lp_elements_spec(pre.spec_view(), rec_vals@, dtype, nodata).is_none()
            }
        },
{
    proof { reveal(reconstruct_lp_elements_spec); }
    if rec_vals.len() != n {
        return Err(LpcodecError::InvalidHeader(
            "reconstructed subchunk length mismatch",
        ));
    }

    if let Some(fmeta) = pre.float_meta {
        if let Some(bg) = pre.bg_raw {
            let empty_u64: Vec<u64> = Vec::new();
            proof { assert(empty_u64@ =~= Seq::<u64>::empty()); }
            let fg_vals = match float_inverse(
                rec_vals,
                pre.valid.as_slice(),
                dtype,
                NodataValue::None,
                fmeta,
                empty_u64.as_slice(),
                pre.ulp_errs.as_slice(),
                pre.float_signs.as_slice(),
            ) {
                Ok(v) => {
                    proof {
                        lemma_collect_float_inverse_ok(
                            rec_vals@,
                            pre.valid@,
                            dtype,
                            NodataValue::None,
                            fmeta,
                            Seq::empty(),
                            pre.ulp_errs@,
                            pre.float_signs@,
                            v@,
                            0,
                        );
                        assert(v@.subrange(0, n as int) =~= v@);
                    }
                    v
                }
                Err(e) => {
                    proof {
                        let bad_i = choose|k: int| 0 <= k < rec_vals@.len()
                            && float_inverse_at_spec(
                                rec_vals@,
                                pre.valid@,
                                dtype,
                                NodataValue::None,
                                fmeta,
                                empty_u64@,
                                pre.ulp_errs@,
                                pre.float_signs@,
                                k,
                            ).is_none();
                        assert(empty_u64@ == Seq::<u64>::empty());
                        lemma_collect_float_inverse_err(
                            rec_vals@,
                            pre.valid@,
                            dtype,
                            NodataValue::None,
                            fmeta,
                            Seq::empty(),
                            pre.ulp_errs@,
                            pre.float_signs@,
                            0,
                            bad_i,
                        );
                    }
                    return Err(e);
                }
            };
            let canonical = canonical_nan_bits(dtype);
            let default_nd = match nodata {
                NodataValue::Bits(b) => b,
                NodataValue::FloatNaN => canonical,
                NodataValue::None => 0,
            };
            let use_payloads = matches!(nodata, NodataValue::FloatNaN) && !fmeta.all_nans_canonical;
            let mut full: Vec<u64> = Vec::with_capacity(n);
            proof {
                assert(full@ =~= Seq::empty());
                assert(reconstruct_lp_elements_spec(pre.spec_view(), rec_vals@, dtype, nodata)
                    == merge_float_bg_into_spec(
                        Seq::empty(), pre.nodata_valid@, pre.valid@, fg_vals@, pre.nan_payloads@,
                        use_payloads, default_nd, bg, 0nat, 0int,
                    ));
            }
            let mut ni: usize = 0;
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    pre.nodata_valid@.len() == n,
                    pre.valid@.len() == n,
                    fg_vals@.len() == n,
                    full@.len() == i,
                    ni <= pre.nan_payloads@.len(),
                    reconstruct_lp_elements_spec(pre.spec_view(), rec_vals@, dtype, nodata)
                        == merge_float_bg_into_spec(
                            full@, pre.nodata_valid@, pre.valid@, fg_vals@, pre.nan_payloads@,
                            use_payloads, default_nd, bg, ni as nat, i as int,
                        ),
                decreases n - i,
            {
                proof { reveal(merge_float_bg_into_spec); }
                let ghost pre_full = full@;
                if !pre.nodata_valid[i] {
                    if use_payloads {
                        if ni >= pre.nan_payloads.len() {
                            return Err(LpcodecError::TruncatedInput);
                        }
                        let pv = pre.nan_payloads[ni];
                        full.push(pv);
                        proof { assert(full@ =~= pre_full.push(pv)); }
                        ni += 1;
                    } else {
                        full.push(default_nd);
                        proof { assert(full@ =~= pre_full.push(default_nd)); }
                    }
                } else if !pre.valid[i] {
                    full.push(bg);
                    proof { assert(full@ =~= pre_full.push(bg)); }
                } else {
                    let fv = fg_vals[i];
                    full.push(fv);
                    proof { assert(full@ =~= pre_full.push(fv)); }
                }
                i += 1;
            }
            proof {
                reveal(reconstruct_lp_elements_spec);
                reveal(merge_float_bg_into_spec);
            }
            Ok(full)
        } else {
            match float_inverse(
                rec_vals,
                pre.valid.as_slice(),
                dtype,
                nodata,
                fmeta,
                pre.nan_payloads.as_slice(),
                pre.ulp_errs.as_slice(),
                pre.float_signs.as_slice(),
            ) {
                Ok(v) => {
                    proof {
                        lemma_collect_float_inverse_ok(
                            rec_vals@,
                            pre.valid@,
                            dtype,
                            nodata,
                            fmeta,
                            pre.nan_payloads@,
                            pre.ulp_errs@,
                            pre.float_signs@,
                            v@,
                            0,
                        );
                        assert(v@.subrange(0, n as int) =~= v@);
                    }
                    Ok(v)
                }
                Err(e) => {
                    proof {
                        let bad_i = choose|k: int| 0 <= k < rec_vals@.len()
                            && float_inverse_at_spec(
                                rec_vals@,
                                pre.valid@,
                                dtype,
                                nodata,
                                fmeta,
                                pre.nan_payloads@,
                                pre.ulp_errs@,
                                pre.float_signs@,
                                k,
                            ).is_none();
                        lemma_collect_float_inverse_err(
                            rec_vals@,
                            pre.valid@,
                            dtype,
                            nodata,
                            fmeta,
                            pre.nan_payloads@,
                            pre.ulp_errs@,
                            pre.float_signs@,
                            0,
                            bad_i,
                        );
                    }
                    Err(e)
                }
            }
        }
    } else {
        let nodata_bits = match nodata {
            NodataValue::Bits(b) => b,
            _ => 0,
        };
        let bg_fill = match pre.bg_raw {
            Some(b) => b,
            None => nodata_bits,
        };
        let mut out: Vec<u64> = Vec::with_capacity(n);
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                pre.nodata_valid@.len() == n,
                pre.valid@.len() == n,
                rec_vals@.len() == n,
                out@.len() == i,
                !dtype.is_float_spec(),
                forall|j: int| #![trigger out@[j]] 0 <= j < i ==>
                    out@[j] == (if !pre.nodata_valid@[j] {
                        nodata_bits
                    } else if !pre.valid@[j] {
                        bg_fill
                    } else {
                        int_quant_inverse_spec(dtype, rec_vals@[j], pre.int_step)
                    }),
            decreases n - i,
        {
            if !pre.nodata_valid[i] {
                out.push(nodata_bits);
            } else if !pre.valid[i] {
                out.push(bg_fill);
            } else {
                out.push(int_quant_inverse(dtype, rec_vals[i], pre.int_step));
            }
            i += 1;
        }
        proof {
            reveal(reconstruct_lp_elements_spec);
            assert(out@ =~= Seq::new(n as nat, |j: int| {
                if !pre.nodata_valid@[j] {
                    nodata_bits
                } else if !pre.valid@[j] {
                    bg_fill
                } else {
                    int_quant_inverse_spec(dtype, rec_vals@[j], pre.int_step)
                }
            }));
        }
        Ok(out)
    }
}

// =========================================================================
// 8. Composed `decode_subchunk_lp_body_verified` & `decode_one_subchunk_verified`
// =========================================================================

#[verifier::opaque]
pub open spec fn spec_decode_subchunk_lp_body(
    bb: Seq<nat>,
    pos: int,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
) -> Option<(Seq<u64>, int)> {
    match decode_lp_preamble_spec(bb, pos, eff_shape, n, dtype, nodata) {
        None => None,
        Some((pre, p1)) => {
            let k_hdr_bits = k_header_bits_spec(pre.eff_width, 0);
            match decode_pass_headers_loop_spec(
                bb, p1, eff_shape, Some(pre.valid), Seq::empty(), Seq::empty(), Seq::empty(), 0,
            ) {
                None => None,
                Some((headers, saved_valids, empty_layers, cur_uv, p2)) => {
                    match decode_lp_corner_and_layers_spec(
                        bb, p2, cur_uv, empty_layers, eff_shape, pre.eff_width, k_hdr_bits,
                    ) {
                        None => None,
                        Some((undiff, diff_layers, p3)) => {
                            match invert_cascade_from_spec(
                                headers, saved_valids, undiff, diff_layers, eff_shape, pre.eff_width, eff_shape.len() as int,
                            ) {
                                Some((Some(rec), _)) => {
                                    match reconstruct_lp_elements_spec(pre, rec.vals, dtype, nodata) {
                                        Some(out) => Some((out, p3)),
                                        None => None,
                                    }
                                }
                                _ => None,
                            }
                        }
                    }
                }
            }
        }
    }
}

pub(crate) fn decode_subchunk_lp_body_verified(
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
            Ok(out) => {
                out@.len() == n
                && spec_decode_subchunk_lp_body(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                    n,
                    dtype,
                    nodata,
                ) == Some((out@, final(reader).pos() as int))
            }
            Err(_) => {
                spec_decode_subchunk_lp_body(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                    n,
                    dtype,
                    nodata,
                ).is_none()
            }
        },
{
    proof { reveal(spec_decode_subchunk_lp_body); }
    let pre = read_lp_preamble(reader, eff_shape, n, dtype, nodata)?;
    let k_hdr_bits = k_header_bits(pre.eff_width, 0);
    let (headers, saved_valids, empty_layers, cur_uv) =
        read_lp_pass_headers(reader, eff_shape, pre.valid.as_slice())?;
    let (undiff, diff_layers) = read_lp_corner_and_residuals(
        reader, cur_uv, empty_layers, eff_shape, pre.eff_width, k_hdr_bits,
    )?;
    let rec = invert_lp_cascade(
        headers.as_slice(), saved_valids, undiff, diff_layers, eff_shape, pre.eff_width,
    )?;
    reconstruct_lp_elements(&pre, rec.vals.as_slice(), n, dtype, nodata)
}

#[verifier::opaque]
pub open spec fn merge_constant_into_spec(
    acc: Seq<u64>,
    valid: Seq<bool>,
    val_raw: u64,
    all_canon: bool,
    nan_payloads: Seq<u64>,
    default_nodata_bits: u64,
    ni: nat,
    i: int,
) -> Option<Seq<u64>>
    decreases valid.len() - i,
{
    if i < 0 || i >= valid.len() {
        Some(acc)
    } else if valid[i] {
        merge_constant_into_spec(
            acc.push(val_raw), valid, val_raw, all_canon, nan_payloads, default_nodata_bits, ni, i + 1,
        )
    } else if !all_canon {
        if ni >= nan_payloads.len() {
            None
        } else {
            merge_constant_into_spec(
                acc.push(nan_payloads[ni as int]), valid, val_raw, all_canon, nan_payloads, default_nodata_bits, ni + 1, i + 1,
            )
        }
    } else {
        merge_constant_into_spec(
            acc.push(default_nodata_bits), valid, val_raw, all_canon, nan_payloads, default_nodata_bits, ni, i + 1,
        )
    }
}

/// Pure specification of core (`ALL_NODATA`, `CONSTANT`, `RAW = 0x02`, `LP`) sub-chunks.
pub open spec fn spec_decode_core_subchunk_seq(
    sc_bytes: Seq<u8>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    groups: Seq<usize>,
    dtype: Dtype,
    nodata: NodataValue,
    default_nodata_bits: u64,
) -> Option<Seq<u64>> {
    if sc_bytes.len() > (usize::MAX / 8) as nat {
        None
    } else {
        let n_prod = shape_prod_spec(clipped, clipped.len() as int);
        if n_prod > ((isize::MAX as usize) / 8) as nat {
            None
        } else {
            let n: usize = n_prod as usize;
            match crate::order::effective_shape_from_seqs_spec(perm, groups, clipped) {
                None => None,
                Some(eff_shape) => {
                    let bb = bytes_bits(sc_bytes);
                    if 2 > bb.len() {
                        None
                    } else {
                        let sc_mode = wbits(bb, 0, 2);
                        let w = dtype.bit_width_spec();
                        if sc_mode == SC_MODE_ALL_NODATA as nat {
                            if matches!(nodata, NodataValue::FloatNaN) && dtype.is_float_spec() {
                                if 3 > bb.len() {
                                    None
                                } else if bb[2] != 0 {
                                    if !finish_exact_spec(bb, 3) {
                                        None
                                    } else {
                                        Some(Seq::new(n as nat, |_i: int| default_nodata_bits))
                                    }
                                } else {
                                    match read_n_words_into_spec(bb, 3, Seq::empty(), n as nat, w) {
                                        Some((perm_raw, p_end)) => {
                                            if !finish_exact_spec(bb, p_end) {
                                                None
                                            } else if n == 0 {
                                                Some(Seq::empty())
                                            } else {
                                                Some(unpermute_u64_spec(perm_raw, clipped, perm))
                                            }
                                        }
                                        None => None,
                                    }
                                }
                            } else if !finish_exact_spec(bb, 2) {
                                None
                            } else {
                                Some(Seq::new(n as nat, |_i: int| default_nodata_bits))
                            }
                        } else if sc_mode == SC_MODE_CONSTANT as nat {
                            if 3 > bb.len() {
                                None
                            } else {
                                let has_nodata = bb[2] != 0;
                                let v_opt: Option<(Seq<bool>, int)> = if has_nodata {
                                    decode_mask_spec(bb, 3, n as nat, eff_shape)
                                } else {
                                    Some((Seq::new(n as nat, |_i: int| true), 3))
                                };
                                match v_opt {
                                    None => None,
                                    Some((valid, p1)) => {
                                        let pay_opt: Option<(bool, Seq<u64>, int)> =
                                            if dtype.is_float_spec() && has_nodata && matches!(nodata, NodataValue::FloatNaN) {
                                                if p1 < 0 || p1 + 1 > bb.len() {
                                                    None
                                                } else if bb[p1] != 0 {
                                                    Some((true, Seq::empty(), p1 + 1))
                                                } else {
                                                    let n_inv = count_false_from_spec(valid, 0);
                                                    match read_n_words_into_spec(bb, p1 + 1, Seq::empty(), n_inv, w) {
                                                        Some((payloads, p2)) => Some((false, payloads, p2)),
                                                        None => None,
                                                    }
                                                }
                                            } else {
                                                Some((true, Seq::empty(), p1))
                                            };
                                        match pay_opt {
                                            None => None,
                                            Some((all_canon, nan_payloads, p2)) => {
                                                if p2 < 0 || p2 + (w as int) > bb.len() || !finish_exact_spec(bb, p2 + (w as int)) {
                                                    None
                                                } else {
                                                    let val_raw = wbits(bb, p2, w as nat) as u64;
                                                    match merge_constant_into_spec(
                                                        Seq::empty(),
                                                        valid,
                                                        val_raw,
                                                        all_canon,
                                                        nan_payloads,
                                                        default_nodata_bits,
                                                        0nat,
                                                        0int,
                                                    ) {
                                                        None => None,
                                                        Some(perm_raw) => {
                                                            if n == 0 {
                                                                Some(Seq::empty())
                                                            } else {
                                                                Some(unpermute_u64_spec(perm_raw, clipped, perm))
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } else if sc_mode == SC_MODE_RAW as nat {
                            let bw = dtype.byte_width_spec();
                            if (n as nat) * (bw as nat) > usize::MAX as nat {
                                None
                            } else {
                                let byte_len: nat = (n as nat) * (bw as nat);
                                if !align_zero_padded_spec(bb, 2) || 1 + byte_len != sc_bytes.len() {
                                    None
                                } else {
                                    let raw_slice = sc_bytes.subrange(1, (1 + byte_len) as int);
                                    Some(Seq::new(n as nat, |i: int| {
                                        le_bytes_to_u64_spec(raw_slice, dtype, i * (bw as int))
                                    }))
                                }
                            }
                        } else if sc_mode == SC_MODE_LP as nat {
                            match spec_decode_subchunk_lp_body(bb, 2, eff_shape, n, dtype, nodata) {
                                None => None,
                                Some((perm_raw, p_end)) => {
                                    if !finish_exact_spec(bb, p_end) {
                                        None
                                    } else if n == 0 {
                                        Some(Seq::empty())
                                    } else {
                                        Some(unpermute_u64_spec(perm_raw, clipped, perm))
                                    }
                                }
                            }
                        } else {
                            None
                        }
                    }
                }
            }
        }
    }
}

/// Complete pure specification of `decode_one_subchunk` parameterized by pure `(perm, groups)` sequences
/// (dispatching `SC_TAG_DITHERED = 0xA6` to `dither::spec_decode_dithered_subchunk_seq` and all core
/// modes to `spec_decode_core_subchunk_seq`).
#[verifier::opaque]
pub open spec fn spec_decode_one_subchunk_seq(
    sc_bytes: Seq<u8>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    groups: Seq<usize>,
    dtype: Dtype,
    nodata: NodataValue,
    default_nodata_bits: u64,
) -> Option<Seq<u64>> {
    if sc_bytes.len() > (usize::MAX / 8) as nat {
        None
    } else {
        let n_prod = shape_prod_spec(clipped, clipped.len() as int);
        if n_prod > ((isize::MAX as usize) / 8) as nat {
            None
        } else {
            match crate::order::effective_shape_from_seqs_spec(perm, groups, clipped) {
                None => None,
                Some(_eff_shape) => {
                    let bb = bytes_bits(sc_bytes);
                    if 2 > bb.len() {
                        None
                    } else if wbits(bb, 0, 2) == (SC_MODE_RAW as nat)
                        && sc_bytes.len() >= 1
                        && sc_bytes[0] == crate::dither::SC_TAG_DITHERED
                    {
                        crate::dither::spec_decode_dithered_subchunk_seq(
                            sc_bytes, clipped, perm, groups, dtype, nodata, default_nodata_bits,
                        )
                    } else {
                        spec_decode_core_subchunk_seq(
                            sc_bytes, clipped, perm, groups, dtype, nodata, default_nodata_bits,
                        )
                    }
                }
            }
        }
    }
}

pub(crate) proof fn lemma_core_eq_one_subchunk_non_dithered(
    sc_bytes: Seq<u8>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    groups: Seq<usize>,
    dtype: Dtype,
    nodata: NodataValue,
    default_nodata_bits: u64,
)
    requires
        sc_bytes.len() >= 1,
        sc_bytes[0] != crate::dither::SC_TAG_DITHERED,
    ensures
        spec_decode_core_subchunk_seq(
            sc_bytes, clipped, perm, groups, dtype, nodata, default_nodata_bits,
        ) == spec_decode_one_subchunk_seq(
            sc_bytes, clipped, perm, groups, dtype, nodata, default_nodata_bits,
        ),
{
    reveal(spec_decode_one_subchunk_seq);
}

pub open spec fn spec_decode_one_subchunk(
    sc_bytes: Seq<u8>,
    clipped: Seq<usize>,
    plan: DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    default_nodata_bits: u64,
) -> Option<Seq<u64>> {
    spec_decode_one_subchunk_seq(sc_bytes, clipped, plan.perm_spec(), plan.groups_spec(), dtype, nodata, default_nodata_bits)
}

fn unpermute_subchunk_exec(
    perm_raw: Vec<u64>,
    clipped: &[usize],
    plan: &DimPlan,
    n: usize,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        plan.wf(clipped@.len()),
        perm_raw@.len() == n,
        n as nat == shape_prod_spec(clipped@, clipped@.len() as int),
    ensures
        res.is_ok(),
        res.unwrap()@.len() == n,
        res.unwrap()@ =~= (if n == 0 {
            Seq::empty()
        } else {
            unpermute_u64_spec(perm_raw@, clipped@, plan.perm@)
        }),
{
    proof {
        if n > 0 {
            crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(clipped@, clipped@.len() as int);
            lemma_shape_prod_eq_suffix_prod(clipped@);
        }
    }
    let out = unpermute_u64_owned(perm_raw, clipped, plan.perm.as_slice())?;
    proof {
        if n == 0 {
            assert(out@ =~= Seq::empty());
        }
    }
    Ok(out)
}

fn decode_subchunk_constant_body(
    reader: &mut BitReader<'_>,
    eff_shape: &[usize],
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
    default_nodata_bits: u64,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
        old(reader).pos() == 2,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        ({
            let bb = bytes_bits(old(reader).data_spec());
            let w = dtype.bit_width_spec();
            let spec_opt: Option<Seq<u64>> = if 3 > bb.len() {
                None
            } else {
                let has_nodata = bb[2] != 0;
                let v_opt: Option<(Seq<bool>, int)> = if has_nodata {
                    decode_mask_spec(bb, 3, n as nat, eff_shape@)
                } else {
                    Some((Seq::new(n as nat, |_i: int| true), 3))
                };
                match v_opt {
                    None => None,
                    Some((valid, p1)) => {
                        let pay_opt: Option<(bool, Seq<u64>, int)> =
                            if dtype.is_float_spec() && has_nodata && matches!(nodata, NodataValue::FloatNaN) {
                                if p1 < 0 || p1 + 1 > bb.len() {
                                    None
                                } else if bb[p1] != 0 {
                                    Some((true, Seq::empty(), p1 + 1))
                                } else {
                                    let n_inv = count_false_from_spec(valid, 0);
                                    match read_n_words_into_spec(bb, p1 + 1, Seq::empty(), n_inv, w) {
                                        Some((payloads, p2)) => Some((false, payloads, p2)),
                                        None => None,
                                    }
                                }
                            } else {
                                Some((true, Seq::empty(), p1))
                            };
                        match pay_opt {
                            None => None,
                            Some((all_canon, nan_payloads, p2)) => {
                                if p2 < 0 || p2 + (w as int) > bb.len() || !finish_exact_spec(bb, p2 + (w as int)) {
                                    None
                                } else {
                                    let val_raw = wbits(bb, p2, w as nat) as u64;
                                    merge_constant_into_spec(
                                        Seq::empty(), valid, val_raw, all_canon, nan_payloads, default_nodata_bits, 0nat, 0int,
                                    )
                                }
                            }
                        }
                    }
                }
            };
            match res {
                Ok(perm_raw) => perm_raw@.len() == n && spec_opt == Some(perm_raw@),
                Err(_) => spec_opt.is_none(),
            }
        }),
{
    let ghost bb = bytes_bits(reader.data_spec());
    proof { lemma_bytes_bits(reader.data_spec()); }
    let has_nodata = reader.read_bit()?;
    let valid = if has_nodata {
        decode_mask(reader, n, eff_shape)?
    } else {
        make_bool_vec(n, true)
    };
    let mut nan_payloads: Vec<u64> = Vec::new();
    let mut all_canon = true;
    let w = dtype.bit_width();
    if dtype.is_float() && has_nodata && matches!(nodata, NodataValue::FloatNaN) {
        all_canon = reader.read_bit()?;
        if !all_canon {
            let n_inv = count_false_exec(valid.as_slice());
            nan_payloads = read_n_words_exec(reader, n_inv, w)?;
        }
    }
    let ghost pre_vpos = reader.pos() as int;
    let val_raw = reader.read_bits(w)?;
    reader.finish_exact()?;
    proof {
        assert(val_raw == wbits(bb, pre_vpos, w as nat) as u64);
    }
    let mut perm_raw: Vec<u64> = Vec::with_capacity(n);
    let ghost spec_opt: Option<Seq<u64>> = {
        let w_s = dtype.bit_width_spec();
        if 3 > bb.len() {
            None
        } else {
            let hn = bb[2] != 0;
            let v_opt: Option<(Seq<bool>, int)> = if hn {
                decode_mask_spec(bb, 3, n as nat, eff_shape@)
            } else {
                Some((Seq::new(n as nat, |_i: int| true), 3))
            };
            match v_opt {
                None => None,
                Some((v_s, p1)) => {
                    let pay_opt: Option<(bool, Seq<u64>, int)> =
                        if dtype.is_float_spec() && hn && matches!(nodata, NodataValue::FloatNaN) {
                            if p1 < 0 || p1 + 1 > bb.len() {
                                None
                            } else if bb[p1] != 0 {
                                Some((true, Seq::empty(), p1 + 1))
                            } else {
                                let n_inv = count_false_from_spec(v_s, 0);
                                match read_n_words_into_spec(bb, p1 + 1, Seq::empty(), n_inv, w_s) {
                                    Some((payloads, p2)) => Some((false, payloads, p2)),
                                    None => None,
                                }
                            }
                        } else {
                            Some((true, Seq::empty(), p1))
                        };
                    match pay_opt {
                        None => None,
                        Some((ac_s, np_s, p2)) => {
                            if p2 < 0 || p2 + (w_s as int) > bb.len() || !finish_exact_spec(bb, p2 + (w_s as int)) {
                                None
                            } else {
                                let vr_s = wbits(bb, p2, w_s as nat) as u64;
                                merge_constant_into_spec(
                                    Seq::empty(), v_s, vr_s, ac_s, np_s, default_nodata_bits, 0nat, 0int,
                                )
                            }
                        }
                    }
                }
            }
        }
    };
    proof {
        assert(perm_raw@ =~= Seq::empty());
        assert(spec_opt == merge_constant_into_spec(
            Seq::empty(), valid@, val_raw, all_canon, nan_payloads@, default_nodata_bits, 0nat, 0int,
        ));
    }
    let mut ni: usize = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            valid@.len() == n,
            perm_raw@.len() == i,
            ni <= nan_payloads@.len(),
            spec_opt == ({
                let bb_i = bytes_bits(old(reader).data_spec());
                let w_s = dtype.bit_width_spec();
                if 3 > bb_i.len() {
                    None
                } else {
                    let hn = bb_i[2] != 0;
                    let v_opt: Option<(Seq<bool>, int)> = if hn {
                        decode_mask_spec(bb_i, 3, n as nat, eff_shape@)
                    } else {
                        Some((Seq::new(n as nat, |_i: int| true), 3))
                    };
                    match v_opt {
                        None => None,
                        Some((v_s, p1)) => {
                            let pay_opt: Option<(bool, Seq<u64>, int)> =
                                if dtype.is_float_spec() && hn && matches!(nodata, NodataValue::FloatNaN) {
                                    if p1 < 0 || p1 + 1 > bb_i.len() {
                                        None
                                    } else if bb_i[p1] != 0 {
                                        Some((true, Seq::empty(), p1 + 1))
                                    } else {
                                        let n_inv = count_false_from_spec(v_s, 0);
                                        match read_n_words_into_spec(bb_i, p1 + 1, Seq::empty(), n_inv, w_s) {
                                            Some((payloads, p2)) => Some((false, payloads, p2)),
                                            None => None,
                                        }
                                    }
                                } else {
                                    Some((true, Seq::empty(), p1))
                                };
                            match pay_opt {
                                None => None,
                                Some((ac_s, np_s, p2)) => {
                                    if p2 < 0 || p2 + (w_s as int) > bb_i.len() || !finish_exact_spec(bb_i, p2 + (w_s as int)) {
                                        None
                                    } else {
                                        let vr_s = wbits(bb_i, p2, w_s as nat) as u64;
                                        merge_constant_into_spec(
                                            Seq::empty(), v_s, vr_s, ac_s, np_s, default_nodata_bits, 0nat, 0int,
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }),
            spec_opt == merge_constant_into_spec(
                perm_raw@, valid@, val_raw, all_canon, nan_payloads@, default_nodata_bits, ni as nat, i as int,
            ),
        decreases n - i,
    {
        proof { reveal(merge_constant_into_spec); }
        let ghost pre_pr = perm_raw@;
        if valid[i] {
            perm_raw.push(val_raw);
            proof { assert(perm_raw@ =~= pre_pr.push(val_raw)); }
        } else if !all_canon {
            if ni >= nan_payloads.len() {
                return Err(LpcodecError::TruncatedInput);
            }
            let pv = nan_payloads[ni];
            perm_raw.push(pv);
            proof { assert(perm_raw@ =~= pre_pr.push(pv)); }
            ni += 1;
        } else {
            perm_raw.push(default_nodata_bits);
            proof { assert(perm_raw@ =~= pre_pr.push(default_nodata_bits)); }
        }
        i += 1;
    }
    proof { reveal(merge_constant_into_spec); }
    Ok(perm_raw)
}

/// Verified implementation of core (`ALL_NODATA`, `CONSTANT`, `RAW = 0x02`, `LP`) sub-chunk decoding.
pub(crate) fn decode_core_subchunk_verified(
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
            Ok(out) => {
                out@.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int)
                && spec_decode_core_subchunk_seq(
                    sc_bytes@, clipped@, plan.perm_spec(), plan.groups_spec(),
                    dtype, nodata, default_nodata_bits,
                ) == Some(out@)
                && (sc_bytes@.len() >= 1 && sc_bytes@[0] == SC_MODE_RAW as u8
                    && sc_bytes@.len() == 1 + out@.len() * dtype.byte_width_spec()
                    ==> forall|i: int| #![trigger out@[i]] 0 <= i < out@.len() ==>
                        out@[i] == le_bytes_to_u64_spec(
                            sc_bytes@.subrange(1, sc_bytes@.len() as int),
                            dtype,
                            i * dtype.byte_width_spec(),
                        ))
            }
            Err(_) => {
                spec_decode_core_subchunk_seq(
                    sc_bytes@, clipped@, plan.perm_spec(), plan.groups_spec(),
                    dtype, nodata, default_nodata_bits,
                ).is_none()
            }
        },
{
    if sc_bytes.len() > usize::MAX / 8 {
        return Err(LpcodecError::InvalidHeader("subchunk exceeds max bit length"));
    }
    let n = shape_product_checked(clipped)?;
    if n > (isize::MAX as usize) / 8 {
        return Err(LpcodecError::InvalidHeader("subchunk element count exceeds layout limit"));
    }
    let eff_shape = plan.effective_shape_checked_wf(clipped)?;
    let mut reader = BitReader::new(sc_bytes);
    let ghost bb = bytes_bits(sc_bytes@);
    proof { lemma_bytes_bits(sc_bytes@); }
    let sc_mode = reader.read_bits(2)?;
    proof {
        if sc_bytes@.len() >= 1 && sc_bytes@[0] == SC_MODE_RAW as u8 {
            assert(wbits(bb, 8 * 0int, 8) == sc_bytes@[0] as nat);
            crate::bitstream::lemma_wbits_split(bb, 0, 2, 6);
            crate::bitstream::lemma_wbits_bound(bb, 0, 2);
            vstd::arithmetic::power2::lemma2_to64();
            assert(wbits(bb, 0, 2) == 2nat) by (nonlinear_arith)
                requires wbits(bb, 0, 8) == 2nat,
                         wbits(bb, 0, 8) == wbits(bb, 0, 2) + 4nat * wbits(bb, 2, 6),
                         wbits(bb, 0, 2) < 4nat;
            assert(sc_mode == SC_MODE_RAW);
        }
    }

    match sc_mode {
        SC_MODE_ALL_NODATA => {
            if matches!(nodata, NodataValue::FloatNaN) && dtype.is_float() {
                let all_canon = reader.read_bit()?;
                if all_canon {
                    reader.finish_exact()?;
                    Ok(make_u64_vec(n, default_nodata_bits))
                } else {
                    let w = dtype.bit_width();
                    let perm_raw = read_n_words_exec(&mut reader, n, w)?;
                    reader.finish_exact()?;
                    unpermute_subchunk_exec(perm_raw, clipped, plan, n)
                }
            } else {
                reader.finish_exact()?;
                Ok(make_u64_vec(n, default_nodata_bits))
            }
        }
        SC_MODE_CONSTANT => {
            let perm_raw = decode_subchunk_constant_body(
                &mut reader, eff_shape.as_slice(), n, dtype, nodata, default_nodata_bits,
            )?;
            unpermute_subchunk_exec(perm_raw, clipped, plan, n)
        }
        SC_MODE_RAW => {
            let bw = dtype.byte_width();
            if n > usize::MAX / bw {
                proof {
                    assert((n as nat) * (bw as nat) > usize::MAX as nat) by (nonlinear_arith)
                        requires bw >= 1, n > usize::MAX / bw;
                }
                return Err(LpcodecError::InvalidHeader("raw subchunk byte count overflow"));
            }
            proof {
                assert((n as nat) * (bw as nat) <= usize::MAX as nat) by (nonlinear_arith)
                    requires bw >= 1, n <= usize::MAX / bw;
            }
            let byte_len = n * bw;
            let slice = reader.read_aligned_bytes(byte_len)?;
            reader.finish_exact()?;
            let mut orig: Vec<u64> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    bw == dtype.byte_width_spec(),
                    slice@.len() == n * dtype.byte_width_spec(),
                    slice@ =~= sc_bytes@.subrange(1, (1 + byte_len) as int),
                    orig@.len() == i,
                    forall|j: int| #![trigger orig@[j]] 0 <= j < i ==>
                        orig@[j] == le_bytes_to_u64_spec(slice@, dtype, j * bw),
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
                decode_subchunk_lp_body_verified(&mut reader, eff_shape.as_slice(), n, dtype, nodata)?;
            reader.finish_exact()?;
            unpermute_subchunk_exec(perm_raw, clipped, plan, n)
        }
        _ => Err(LpcodecError::InvalidHeader("invalid subchunk mode")),
    }
}

/// Verified implementation of `decode_one_subchunk` with **both soundness and completeness**
/// against `spec_decode_one_subchunk`!
pub(crate) fn decode_one_subchunk_verified(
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
            Ok(out) => {
                out@.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int)
                && out@.len() <= (isize::MAX as usize) / 8
                && spec_decode_one_subchunk(
                    sc_bytes@, clipped@, *plan, dtype, nodata, default_nodata_bits,
                ) == Some(out@)
                && (sc_bytes@.len() >= 1 && sc_bytes@[0] == SC_MODE_RAW as u8
                    && sc_bytes@.len() == 1 + out@.len() * dtype.byte_width_spec()
                    ==> forall|i: int| #![trigger out@[i]] 0 <= i < out@.len() ==>
                        out@[i] == le_bytes_to_u64_spec(
                            sc_bytes@.subrange(1, sc_bytes@.len() as int),
                            dtype,
                            i * dtype.byte_width_spec(),
                        ))
            }
            Err(_) => {
                spec_decode_one_subchunk(
                    sc_bytes@, clipped@, *plan, dtype, nodata, default_nodata_bits,
                ).is_none()
            }
        },
{
    proof { reveal(spec_decode_one_subchunk_seq); }
    if sc_bytes.len() > usize::MAX / 8 {
        return Err(LpcodecError::InvalidHeader("subchunk exceeds max bit length"));
    }
    let n = shape_product_checked(clipped)?;
    if n > (isize::MAX as usize) / 8 {
        return Err(LpcodecError::InvalidHeader("subchunk element count exceeds layout limit"));
    }
    let _eff_shape = plan.effective_shape_checked_wf(clipped)?;
    if !sc_bytes.is_empty() && sc_bytes[0] == crate::dither::SC_TAG_DITHERED {
        proof {
            let bb = bytes_bits(sc_bytes@);
            lemma_bytes_bits(sc_bytes@);
            assert(wbits(bb, 8 * 0int, 8) == 166nat);
            assert(wbits(bb, 0, 8) == 166nat);
            crate::bitstream::lemma_wbits_split(bb, 0, 2, 6);
            crate::bitstream::lemma_wbits_bound(bb, 0, 2);
            vstd::arithmetic::power2::lemma2_to64();
            // 166 == 2 + 4 * 41; since wbits(bb, 0, 2) < 4, wbits(bb, 0, 2) == 2!
            assert(wbits(bb, 0, 2) == 2nat) by (nonlinear_arith)
                requires wbits(bb, 0, 8) == 166nat,
                         wbits(bb, 0, 8) == wbits(bb, 0, 2) + 4nat * wbits(bb, 2, 6),
                         wbits(bb, 0, 2) < 4nat;
        }
        return crate::dither::decode_dithered_subchunk_verified(
            sc_bytes, clipped, plan, dtype, nodata, default_nodata_bits, n,
        );
    }
    decode_core_subchunk_verified(sc_bytes, clipped, plan, dtype, nodata, default_nodata_bits)
}

} // verus!
