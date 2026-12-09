//! Formally verified per-layer residual entropy encoder & decoder (`LPCodec1`).
//!
//! Covers all layer entropy modes:
//! - Empty layer (`no valid elements`) -> 0 bits
//! - `all_zero` (`11`) -> 2 bits
//! - `sparse_zero` (`10` + `mask` + `k_nz` + nonzero shifted residuals)
//! - Dense `Single` / `LastAxis` / `FirstAxis` × (`Subexp(k)` | `Rice(k)+Esc16`) with delta-coded `k`
//!
//! Proves BOTH panic-free untrusted-input decoding (`read_layer_residuals == read_layer_residuals_spec`)
//! AND exact prefix-free round-trip (`write_layer_residuals` -> `read_layer_residuals_spec` restores
//! every valid residual identically regardless of trailing bits or heuristic choices).

use crate::bitstream::{BitReader, BitWriter};
#[cfg(verus_only)]
use crate::bitstream::{bits_of, bytes_bits, is_bits, lemma_bits_of, lemma_bytes_bits, lemma_wbits_bits_of, wbits};
use crate::decoder::{Layer, MAX_PER_SLICE_K, SliceKMode, make_bool_vec};
use crate::error::LpcodecError;
use crate::mask::{decode_mask, encode_mask};
#[cfg(verus_only)]
use crate::mask::{decode_mask_spec, lemma_mask_cw_decode, mask_cw_ok};
use crate::subexp::{read_rice_esc, read_signed_subexp, write_rice_esc, write_signed_subexp};
#[cfg(verus_only)]
use crate::subexp::{
    decode_rice_esc_spec, decode_signed_subexp_spec, in_signed_width,
    lemma_rice_esc_prefix_roundtrip, lemma_signed_subexp_prefix_roundtrip, rice_esc_bits,
    signed_subexp_bits,
};
use vstd::prelude::*;

verus! {

/// Untrusted heuristic choice for `write_layer_residuals`.
/// Every field is validated/clamped inside verified `write_layer_residuals` before emission.
#[derive(Debug, Clone)]
pub(crate) enum LayerEntropyChoice {
    AllZero,
    Sparse { k_nz: u32 },
    Dense { use_rice: bool, slice_mode: SliceKMode, ks: Vec<u32> },
}

/// Computable recursive spec: whether any element in `valid[i..]` is `true` (quantifier-free!).
pub open spec fn has_any_true_spec(valid: Seq<bool>, i: int) -> bool
    decreases valid.len() - i,
{
    if i < 0 || i >= valid.len() {
        false
    } else {
        valid[i] || has_any_true_spec(valid, i + 1)
    }
}

/// Canonical valid-masked layer values (`vals[i]` where `valid[i]`, `0` elsewhere).
pub open spec fn masked_layer_vals_spec(vals: Seq<i64>, valid: Seq<bool>) -> Seq<i64> {
    Seq::new(vals.len(), |i: int| if valid[i] { vals[i] } else { 0i64 })
}

/// Spec: maximum canonical signed value in `eff_width` bits (`2^(eff_width-1) - 1`).
pub open spec fn max_signed_spec(eff_width: u32) -> i64 {
    if eff_width == 64 {
        i64::MAX
    } else {
        ((1i64 << ((eff_width - 1) as u32)) - 1) as i64
    }
}

/// Tail-recursive spec: decode `Single`-k residuals into `cur_vals` for indices `i..valid.len()`.
#[verifier::opaque]
pub open spec fn decode_single_into_spec(
    bb: Seq<nat>,
    pos: int,
    cur_vals: Seq<i64>,
    valid: Seq<bool>,
    k: u32,
    eff_width: u32,
    use_rice: bool,
    i: int,
) -> Option<(Seq<i64>, int)>
    decreases valid.len() - i,
{
    if i < 0 || i >= valid.len() {
        Some((cur_vals, pos))
    } else if !valid[i] {
        decode_single_into_spec(bb, pos, cur_vals, valid, k, eff_width, use_rice, i + 1)
    } else {
        let sym = if use_rice {
            decode_rice_esc_spec(bb, pos, k, eff_width)
        } else {
            decode_signed_subexp_spec(bb, pos, k, eff_width)
        };
        match sym {
            Some((v, next_pos)) => decode_single_into_spec(
                bb, next_pos, cur_vals.update(i, v), valid, k, eff_width, use_rice, i + 1,
            ),
            None => None,
        }
    }
}

/// Tail-recursive spec: decode `sparse_zero` residuals into `cur_vals` for indices `i..valid.len()`.
#[verifier::opaque]
pub open spec fn decode_sparse_into_spec(
    bb: Seq<nat>,
    pos: int,
    cur_vals: Seq<i64>,
    valid: Seq<bool>,
    nz_mask: Seq<bool>,
    k_nz: u32,
    eff_width: u32,
    i: int,
) -> Option<(Seq<i64>, int)>
    decreases valid.len() - i,
{
    if i < 0 || i >= valid.len() {
        Some((cur_vals, pos))
    } else if !nz_mask[i] {
        decode_sparse_into_spec(bb, pos, cur_vals, valid, nz_mask, k_nz, eff_width, i + 1)
    } else if !valid[i] {
        None
    } else {
        match decode_signed_subexp_spec(bb, pos, k_nz, eff_width) {
            Some((u, next_pos)) => {
                if u == max_signed_spec(eff_width) || u == i64::MAX {
                    None
                } else {
                    let v = if u >= 0 { (u + 1) as i64 } else { u };
                    decode_sparse_into_spec(
                        bb, next_pos, cur_vals.update(i, v), valid, nz_mask, k_nz, eff_width, i + 1,
                    )
                }
            }
            None => None,
        }
    }
}

/// Computable recursive spec: whether slice `c` along `LastAxis` has any valid element.
pub open spec fn slice_last_has_valid_spec(
    valid: Seq<bool>,
    last_len: int,
    outer: int,
    c: int,
    o: int,
) -> bool
    decreases outer - o,
{
    if o < 0 || o >= outer {
        false
    } else {
        valid[o * last_len + c] || slice_last_has_valid_spec(valid, last_len, outer, c, o + 1)
    }
}

/// Tail-recursive spec: decode one `LastAxis` slice `c` into `cur_vals` across `o = o..outer`.
pub open spec fn decode_last_axis_slice_into_spec(
    bb: Seq<nat>,
    pos: int,
    cur_vals: Seq<i64>,
    valid: Seq<bool>,
    last_len: int,
    outer: int,
    c: int,
    k: u32,
    eff_width: u32,
    use_rice: bool,
    o: int,
) -> Option<(Seq<i64>, int)>
    decreases outer - o,
{
    if o < 0 || o >= outer {
        Some((cur_vals, pos))
    } else {
        let idx = o * last_len + c;
        if !valid[idx] {
            decode_last_axis_slice_into_spec(
                bb, pos, cur_vals, valid, last_len, outer, c, k, eff_width, use_rice, o + 1,
            )
        } else {
            let sym = if use_rice {
                decode_rice_esc_spec(bb, pos, k, eff_width)
            } else {
                decode_signed_subexp_spec(bb, pos, k, eff_width)
            };
            match sym {
                Some((v, next_pos)) => decode_last_axis_slice_into_spec(
                    bb, next_pos, cur_vals.update(idx, v), valid, last_len, outer, c, k, eff_width, use_rice, o + 1,
                ),
                None => None,
            }
        }
    }
}

/// Computable recursive spec: whether slice `s` along `FirstAxis` has any valid element.
pub open spec fn slice_first_has_valid_spec(
    valid: Seq<bool>,
    base: int,
    inner: int,
    i: int,
) -> bool
    decreases inner - i,
{
    if i < 0 || i >= inner {
        false
    } else {
        valid[base + i] || slice_first_has_valid_spec(valid, base, inner, i + 1)
    }
}

/// Tail-recursive spec: decode one `FirstAxis` slice `s` into `cur_vals` across `i = i..inner`.
pub open spec fn decode_first_axis_slice_into_spec(
    bb: Seq<nat>,
    pos: int,
    cur_vals: Seq<i64>,
    valid: Seq<bool>,
    base: int,
    inner: int,
    k: u32,
    eff_width: u32,
    use_rice: bool,
    i: int,
) -> Option<(Seq<i64>, int)>
    decreases inner - i,
{
    if i < 0 || i >= inner {
        Some((cur_vals, pos))
    } else {
        let idx = base + i;
        if !valid[idx] {
            decode_first_axis_slice_into_spec(
                bb, pos, cur_vals, valid, base, inner, k, eff_width, use_rice, i + 1,
            )
        } else {
            let sym = if use_rice {
                decode_rice_esc_spec(bb, pos, k, eff_width)
            } else {
                decode_signed_subexp_spec(bb, pos, k, eff_width)
            };
            match sym {
                Some((v, next_pos)) => decode_first_axis_slice_into_spec(
                    bb, next_pos, cur_vals.update(idx, v), valid, base, inner, k, eff_width, use_rice, i + 1,
                ),
                None => None,
            }
        }
    }
}

/// Spec: decode a delta-coded slice `k` given `prev_k: Option<u32>`.
pub open spec fn decode_slice_k_spec(
    bb: Seq<nat>,
    pos: int,
    prev_k: Option<u32>,
    eff_width: u32,
    k_hdr_bits: u32,
) -> Option<(u32, int)> {
    let k_delta_w: u32 = if k_hdr_bits + 1 < 2 { 2 } else { (k_hdr_bits + 1) as u32 };
    let k_delta_param: u32 = if k_delta_w - 1 < 1 { (k_delta_w - 1) as u32 } else { 1 };
    match prev_k {
        None => {
            if pos < 0 || pos + (k_hdr_bits as int) > bb.len() {
                None
            } else {
                let kv = wbits(bb, pos, k_hdr_bits as nat);
                if kv >= eff_width as nat {
                    None
                } else {
                    Some((kv as u32, pos + (k_hdr_bits as int)))
                }
            }
        }
        Some(pk) => {
            match decode_signed_subexp_spec(bb, pos, k_delta_param, k_delta_w) {
                Some((dk, next_pos)) => {
                    let next_k: int = (pk as int) + (dk as int);
                    if next_k < 0 || next_k >= eff_width as int {
                        None
                    } else {
                        Some((next_k as u32, next_pos))
                    }
                }
                None => None,
            }
        }
    }
}

/// Tail-recursive spec: decode all `LastAxis` slices `c..last_len` into `cur_vals`.
#[verifier::opaque]
pub open spec fn decode_last_axis_all_spec(
    bb: Seq<nat>,
    pos: int,
    cur_vals: Seq<i64>,
    valid: Seq<bool>,
    last_len: int,
    outer: int,
    prev_k: Option<u32>,
    eff_width: u32,
    k_hdr_bits: u32,
    use_rice: bool,
    c: int,
) -> Option<(Seq<i64>, int)>
    decreases last_len - c,
{
    if c < 0 || c >= last_len {
        Some((cur_vals, pos))
    } else if !slice_last_has_valid_spec(valid, last_len, outer, c, 0) {
        decode_last_axis_all_spec(
            bb, pos, cur_vals, valid, last_len, outer, prev_k, eff_width, k_hdr_bits, use_rice, c + 1,
        )
    } else {
        match decode_slice_k_spec(bb, pos, prev_k, eff_width, k_hdr_bits) {
            Some((kc, p1)) => match decode_last_axis_slice_into_spec(
                bb, p1, cur_vals, valid, last_len, outer, c, kc, eff_width, use_rice, 0,
            ) {
                Some((next_vals, p2)) => decode_last_axis_all_spec(
                    bb, p2, next_vals, valid, last_len, outer, Some(kc), eff_width, k_hdr_bits, use_rice, c + 1,
                ),
                None => None,
            },
            None => None,
        }
    }
}

/// Tail-recursive spec: decode all `FirstAxis` slices `s..first_len` into `cur_vals`.
#[verifier::opaque]
pub open spec fn decode_first_axis_all_spec(
    bb: Seq<nat>,
    pos: int,
    cur_vals: Seq<i64>,
    valid: Seq<bool>,
    first_len: int,
    inner: int,
    prev_k: Option<u32>,
    eff_width: u32,
    k_hdr_bits: u32,
    use_rice: bool,
    s: int,
) -> Option<(Seq<i64>, int)>
    decreases first_len - s,
{
    if s < 0 || s >= first_len {
        Some((cur_vals, pos))
    } else if !slice_first_has_valid_spec(valid, s * inner, inner, 0) {
        decode_first_axis_all_spec(
            bb, pos, cur_vals, valid, first_len, inner, prev_k, eff_width, k_hdr_bits, use_rice, s + 1,
        )
    } else {
        match decode_slice_k_spec(bb, pos, prev_k, eff_width, k_hdr_bits) {
            Some((kc, p1)) => match decode_first_axis_slice_into_spec(
                bb, p1, cur_vals, valid, s * inner, inner, kc, eff_width, use_rice, 0,
            ) {
                Some((next_vals, p2)) => decode_first_axis_all_spec(
                    bb, p2, next_vals, valid, first_len, inner, Some(kc), eff_width, k_hdr_bits, use_rice, s + 1,
                ),
                None => None,
            },
            None => None,
        }
    }
}

/// Complete pure specification of `read_layer_residuals` on bit sequence `bb` at bit offset `pos`.
#[verifier::opaque]
pub open spec fn decode_layer_residuals_spec(
    bb: Seq<nat>,
    pos: int,
    valid: Seq<bool>,
    layer_shape: Seq<usize>,
    eff_width: u32,
    k_hdr_bits: u32,
) -> Option<(Seq<i64>, int)> {
    let l_len = valid.len();
    let zeros = Seq::new(l_len, |_i: int| 0i64);
    if !has_any_true_spec(valid, 0) {
        Some((zeros, pos))
    } else if pos < 0 || pos + 2 > bb.len() {
        None
    } else if bb[pos] != 0 {
        if bb[pos + 1] != 0 {
            Some((zeros, pos + 2))
        } else {
            match decode_mask_spec(bb, pos + 2, l_len, layer_shape) {
                Some((nz_mask, p_mask)) => {
                    if p_mask < 0 || p_mask + (k_hdr_bits as int) > bb.len() {
                        None
                    } else {
                        let k_nz_nat = wbits(bb, p_mask, k_hdr_bits as nat);
                        if k_nz_nat >= eff_width as nat {
                            None
                        } else {
                            decode_sparse_into_spec(
                                bb,
                                p_mask + (k_hdr_bits as int),
                                zeros,
                                valid,
                                nz_mask,
                                k_nz_nat as u32,
                                eff_width,
                                0,
                            )
                        }
                    }
                }
                None => None,
            }
        }
    } else {
        let use_rice = bb[pos + 1] != 0;
        let first_len: usize = if layer_shape.len() > 0 { layer_shape[0] } else { 1 };
        let last_len: usize = if layer_shape.len() > 0 {
            layer_shape[layer_shape.len() - 1]
        } else {
            1
        };
        let can_last = last_len >= 2 && last_len <= MAX_PER_SLICE_K;
        let can_first = layer_shape.len() >= 2 && first_len >= 2 && first_len <= MAX_PER_SLICE_K;
        let mode_opt: Option<(SliceKMode, int)> = if can_last && can_first {
            if pos + 4 > bb.len() {
                None
            } else {
                let code = wbits(bb, pos + 2, 2);
                if code == 0 {
                    Some((SliceKMode::Single, pos + 4))
                } else if code == 1 {
                    Some((SliceKMode::LastAxis, pos + 4))
                } else if code == 2 {
                    Some((SliceKMode::FirstAxis, pos + 4))
                } else {
                    None
                }
            }
        } else if can_last {
            if pos + 3 > bb.len() {
                None
            } else if bb[pos + 2] != 0 {
                Some((SliceKMode::LastAxis, pos + 3))
            } else {
                Some((SliceKMode::Single, pos + 3))
            }
        } else if can_first {
            if pos + 3 > bb.len() {
                None
            } else if bb[pos + 2] != 0 {
                Some((SliceKMode::FirstAxis, pos + 3))
            } else {
                Some((SliceKMode::Single, pos + 3))
            }
        } else {
            Some((SliceKMode::Single, pos + 2))
        };
        match mode_opt {
            None => None,
            Some((SliceKMode::Single, p_m)) => {
                if p_m < 0 || p_m + (k_hdr_bits as int) > bb.len() {
                    None
                } else {
                    let kv = wbits(bb, p_m, k_hdr_bits as nat);
                    if kv >= eff_width as nat {
                        None
                    } else {
                        decode_single_into_spec(
                            bb,
                            p_m + (k_hdr_bits as int),
                            zeros,
                            valid,
                            kv as u32,
                            eff_width,
                            use_rice,
                            0,
                        )
                    }
                }
            }
            Some((SliceKMode::LastAxis, p_m)) => {
                if last_len == 0 {
                    None
                } else {
                    let outer: int = (l_len as int) / (last_len as int);
                    decode_last_axis_all_spec(
                        bb, p_m, zeros, valid, last_len as int, outer, None, eff_width, k_hdr_bits, use_rice, 0,
                    )
                }
            }
            Some((SliceKMode::FirstAxis, p_m)) => {
                if first_len == 0 {
                    None
                } else {
                    let inner: int = (l_len as int) / (first_len as int);
                    decode_first_axis_all_spec(
                        bb, p_m, zeros, valid, first_len as int, inner, None, eff_width, k_hdr_bits, use_rice, 0,
                    )
                }
            }
        }
    }
}

// =========================================================================
// Encoder Bit-Sequence Specs & Prefix Round-Trip Proofs
// =========================================================================

#[verifier::opaque]
pub open spec fn encode_single_resids_bits(
    vals: Seq<i64>,
    valid: Seq<bool>,
    k: u32,
    eff_width: u32,
    use_rice: bool,
    i: int,
) -> Seq<nat>
    decreases vals.len() - i,
{
    if i < 0 || i >= vals.len() {
        Seq::empty()
    } else if !valid[i] {
        encode_single_resids_bits(vals, valid, k, eff_width, use_rice, i + 1)
    } else {
        let cw0 = if use_rice {
            rice_esc_bits(vals[i], k, eff_width)
        } else {
            signed_subexp_bits(vals[i], k, eff_width)
        };
        cw0 + encode_single_resids_bits(vals, valid, k, eff_width, use_rice, i + 1)
    }
}

#[verifier::opaque]
pub open spec fn encode_sparse_resids_bits(
    vals: Seq<i64>,
    nz_mask: Seq<bool>,
    k_nz: u32,
    eff_width: u32,
    i: int,
) -> Seq<nat>
    decreases vals.len() - i,
{
    if i < 0 || i >= vals.len() {
        Seq::empty()
    } else if !nz_mask[i] {
        encode_sparse_resids_bits(vals, nz_mask, k_nz, eff_width, i + 1)
    } else {
        let enc_v: i64 = if vals[i] > 0 { (vals[i] - 1) as i64 } else { vals[i] };
        signed_subexp_bits(enc_v, k_nz, eff_width)
            + encode_sparse_resids_bits(vals, nz_mask, k_nz, eff_width, i + 1)
    }
}

pub open spec fn encode_slice_k_bits(
    prev_k: Option<u32>,
    kc: u32,
    k_hdr_bits: u32,
) -> Seq<nat> {
    let k_delta_w: u32 = if k_hdr_bits + 1 < 2 { 2 } else { (k_hdr_bits + 1) as u32 };
    let k_delta_param: u32 = if k_delta_w - 1 < 1 { (k_delta_w - 1) as u32 } else { 1 };
    match prev_k {
        None => bits_of(kc as nat, k_hdr_bits as nat),
        Some(pk) => signed_subexp_bits((kc as i64 - pk as i64) as i64, k_delta_param, k_delta_w),
    }
}

pub open spec fn encode_last_axis_slice_bits(
    vals: Seq<i64>,
    valid: Seq<bool>,
    last_len: int,
    outer: int,
    c: int,
    kc: u32,
    eff_width: u32,
    use_rice: bool,
    o: int,
) -> Seq<nat>
    decreases outer - o,
{
    if o < 0 || o >= outer {
        Seq::empty()
    } else {
        let idx = o * last_len + c;
        if !valid[idx] {
            encode_last_axis_slice_bits(vals, valid, last_len, outer, c, kc, eff_width, use_rice, o + 1)
        } else {
            let cw0 = if use_rice {
                rice_esc_bits(vals[idx], kc, eff_width)
            } else {
                signed_subexp_bits(vals[idx], kc, eff_width)
            };
            cw0 + encode_last_axis_slice_bits(vals, valid, last_len, outer, c, kc, eff_width, use_rice, o + 1)
        }
    }
}

#[verifier::opaque]
pub open spec fn encode_last_axis_all_bits(
    vals: Seq<i64>,
    valid: Seq<bool>,
    last_len: int,
    outer: int,
    ks: Seq<u32>,
    prev_k: Option<u32>,
    eff_width: u32,
    k_hdr_bits: u32,
    use_rice: bool,
    c: int,
) -> Seq<nat>
    decreases last_len - c,
{
    if c < 0 || c >= last_len {
        Seq::empty()
    } else if !slice_last_has_valid_spec(valid, last_len, outer, c, 0) {
        encode_last_axis_all_bits(vals, valid, last_len, outer, ks, prev_k, eff_width, k_hdr_bits, use_rice, c + 1)
    } else {
        let kc = ks[c];
        encode_slice_k_bits(prev_k, kc, k_hdr_bits)
            + encode_last_axis_slice_bits(vals, valid, last_len, outer, c, kc, eff_width, use_rice, 0)
            + encode_last_axis_all_bits(vals, valid, last_len, outer, ks, Some(kc), eff_width, k_hdr_bits, use_rice, c + 1)
    }
}

pub open spec fn encode_first_axis_slice_bits(
    vals: Seq<i64>,
    valid: Seq<bool>,
    base: int,
    inner: int,
    kc: u32,
    eff_width: u32,
    use_rice: bool,
    i: int,
) -> Seq<nat>
    decreases inner - i,
{
    if i < 0 || i >= inner {
        Seq::empty()
    } else {
        let idx = base + i;
        if !valid[idx] {
            encode_first_axis_slice_bits(vals, valid, base, inner, kc, eff_width, use_rice, i + 1)
        } else {
            let cw0 = if use_rice {
                rice_esc_bits(vals[idx], kc, eff_width)
            } else {
                signed_subexp_bits(vals[idx], kc, eff_width)
            };
            cw0 + encode_first_axis_slice_bits(vals, valid, base, inner, kc, eff_width, use_rice, i + 1)
        }
    }
}

#[verifier::opaque]
pub open spec fn encode_first_axis_all_bits(
    vals: Seq<i64>,
    valid: Seq<bool>,
    first_len: int,
    inner: int,
    ks: Seq<u32>,
    prev_k: Option<u32>,
    eff_width: u32,
    k_hdr_bits: u32,
    use_rice: bool,
    s: int,
) -> Seq<nat>
    decreases first_len - s,
{
    if s < 0 || s >= first_len {
        Seq::empty()
    } else if !slice_first_has_valid_spec(valid, s * inner, inner, 0) {
        encode_first_axis_all_bits(vals, valid, first_len, inner, ks, prev_k, eff_width, k_hdr_bits, use_rice, s + 1)
    } else {
        let kc = ks[s];
        encode_slice_k_bits(prev_k, kc, k_hdr_bits)
            + encode_first_axis_slice_bits(vals, valid, s * inner, inner, kc, eff_width, use_rice, 0)
            + encode_first_axis_all_bits(vals, valid, first_len, inner, ks, Some(kc), eff_width, k_hdr_bits, use_rice, s + 1)
    }
}

proof fn lemma_single_into_roundtrip(
    bb: Seq<nat>,
    pos: int,
    cur_vals: Seq<i64>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    k: u32,
    eff_width: u32,
    use_rice: bool,
    i: int,
)
    requires
        is_bits(bb),
        valid.len() == vals.len(),
        cur_vals.len() == vals.len(),
        1 <= eff_width <= 64,
        k < eff_width,
        0 <= i <= vals.len(),
        forall|j: int| #![trigger cur_vals[j]] 0 <= j < i ==> cur_vals[j] == (if valid[j] { vals[j] } else { 0i64 }),
        forall|j: int| #![trigger cur_vals[j]] i <= j < vals.len() ==> cur_vals[j] == 0i64,
        forall|j: int| #![trigger vals[j]] i <= j < vals.len() && valid[j] ==> in_signed_width(vals[j], eff_width),
        0 <= pos,
        pos + encode_single_resids_bits(vals, valid, k, eff_width, use_rice, i).len() <= bb.len(),
        bb.subrange(pos, pos + encode_single_resids_bits(vals, valid, k, eff_width, use_rice, i).len())
            =~= encode_single_resids_bits(vals, valid, k, eff_width, use_rice, i),
    ensures
        decode_single_into_spec(bb, pos, cur_vals, valid, k, eff_width, use_rice, i) == Some((
            masked_layer_vals_spec(vals, valid),
            pos + encode_single_resids_bits(vals, valid, k, eff_width, use_rice, i).len(),
        )),
    decreases vals.len() - i,
{
    reveal(decode_single_into_spec);
    reveal(encode_single_resids_bits);
    if i == vals.len() {
        assert(cur_vals =~= masked_layer_vals_spec(vals, valid));
    } else if !valid[i] {
        assert(cur_vals[i] == 0i64);
        lemma_single_into_roundtrip(bb, pos, cur_vals, vals, valid, k, eff_width, use_rice, i + 1);
    } else {
        let cw0 = if use_rice {
            rice_esc_bits(vals[i], k, eff_width)
        } else {
            signed_subexp_bits(vals[i], k, eff_width)
        };
        let cw_rest = encode_single_resids_bits(vals, valid, k, eff_width, use_rice, i + 1);
        let cw_all = encode_single_resids_bits(vals, valid, k, eff_width, use_rice, i);
        assert(cw_all =~= cw0 + cw_rest);
        assert(bb.subrange(pos, pos + cw0.len()) =~= cw0);
        if use_rice {
            lemma_rice_esc_prefix_roundtrip(bb, pos, vals[i], k, eff_width);
        } else {
            lemma_signed_subexp_prefix_roundtrip(bb, pos, vals[i], k, eff_width);
        }
        assert(cw_all.subrange(cw0.len() as int, cw_all.len() as int) =~= cw_rest);
        assert(bb.subrange(pos + cw0.len(), pos + cw0.len() + cw_rest.len()) =~= cw_rest);
        lemma_single_into_roundtrip(
            bb, pos + cw0.len(), cur_vals.update(i, vals[i]), vals, valid, k, eff_width, use_rice, i + 1,
        );
    }
}

proof fn lemma_sparse_into_roundtrip(
    bb: Seq<nat>,
    pos: int,
    cur_vals: Seq<i64>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    nz_mask: Seq<bool>,
    k_nz: u32,
    eff_width: u32,
    i: int,
)
    requires
        is_bits(bb),
        valid.len() == vals.len(),
        nz_mask.len() == vals.len(),
        cur_vals.len() == vals.len(),
        1 <= eff_width <= 64,
        k_nz < eff_width,
        0 <= i <= vals.len(),
        forall|j: int| #![trigger cur_vals[j]] 0 <= j < i ==> cur_vals[j] == (if valid[j] { vals[j] } else { 0i64 }),
        forall|j: int| #![trigger cur_vals[j]] i <= j < vals.len() ==> cur_vals[j] == 0i64,
        forall|j: int| #![trigger nz_mask[j]] i <= j < vals.len() ==> nz_mask[j] == (valid[j] && vals[j] != 0),
        forall|j: int| #![trigger vals[j]] i <= j < vals.len() && valid[j] ==> in_signed_width(vals[j], eff_width),
        0 <= pos,
        pos + encode_sparse_resids_bits(vals, nz_mask, k_nz, eff_width, i).len() <= bb.len(),
        bb.subrange(pos, pos + encode_sparse_resids_bits(vals, nz_mask, k_nz, eff_width, i).len())
            =~= encode_sparse_resids_bits(vals, nz_mask, k_nz, eff_width, i),
    ensures
        decode_sparse_into_spec(bb, pos, cur_vals, valid, nz_mask, k_nz, eff_width, i) == Some((
            masked_layer_vals_spec(vals, valid),
            pos + encode_sparse_resids_bits(vals, nz_mask, k_nz, eff_width, i).len(),
        )),
    decreases vals.len() - i,
{
    reveal(decode_sparse_into_spec);
    reveal(encode_sparse_resids_bits);
    if i == vals.len() {
        assert(cur_vals =~= masked_layer_vals_spec(vals, valid));
    } else if !nz_mask[i] {
        assert(cur_vals[i] == 0i64);
        assert(!nz_mask[i] == !(valid[i] && vals[i] != 0));
        lemma_sparse_into_roundtrip(bb, pos, cur_vals, vals, valid, nz_mask, k_nz, eff_width, i + 1);
    } else {
        let v = vals[i];
        assert(nz_mask[i]);
        assert(valid[i] && v != 0);
        let enc_v: i64 = if v > 0 { (v - 1) as i64 } else { v };
        assert(in_signed_width(enc_v, eff_width) && enc_v != max_signed_spec(eff_width) && enc_v != i64::MAX) by {
            if eff_width == 64 {
                assert(((enc_v as u64) as i64) == enc_v) by (bit_vector);
            } else {
                let sh: u32 = (64 - eff_width) as u32;
                let w1: u32 = (eff_width - 1) as u32;
                assert(
                    ((((v as u64) << sh) as i64) >> sh == v && v != 0i64)
                    ==> (
                        ((((enc_v as u64) << sh) as i64) >> sh == enc_v)
                        && enc_v != (((1i64 << w1) - 1i64) as i64)
                        && enc_v != 0x7FFF_FFFF_FFFF_FFFFi64
                    )
                ) by (bit_vector)
                    requires 1 <= eff_width < 64, sh == (64 - eff_width) as u32, w1 == (eff_width - 1) as u32,
                             enc_v == (if v > 0i64 { sub(v as u64, 1u64) as i64 } else { v });
            }
        };
        let cw0 = signed_subexp_bits(enc_v, k_nz, eff_width);
        let cw_rest = encode_sparse_resids_bits(vals, nz_mask, k_nz, eff_width, i + 1);
        let cw_all = encode_sparse_resids_bits(vals, nz_mask, k_nz, eff_width, i);
        assert(cw_all =~= cw0 + cw_rest);
        assert(bb.subrange(pos, pos + cw0.len()) =~= cw0);
        lemma_signed_subexp_prefix_roundtrip(bb, pos, enc_v, k_nz, eff_width);
        assert(cw_all.subrange(cw0.len() as int, cw_all.len() as int) =~= cw_rest);
        assert(bb.subrange(pos + cw0.len(), pos + cw0.len() + cw_rest.len()) =~= cw_rest);
        lemma_sparse_into_roundtrip(
            bb, pos + cw0.len(), cur_vals.update(i, v), vals, valid, nz_mask, k_nz, eff_width, i + 1,
        );
    }
}

/// Pure proof: writing a delta-coded `k` decodes back to exact `kc`!
pub proof fn lemma_slice_k_prefix_roundtrip(
    bb: Seq<nat>,
    pos: int,
    prev_k: Option<u32>,
    kc: u32,
    eff_width: u32,
    k_hdr_bits: u32,
)
    requires
        is_bits(bb),
        1 <= eff_width <= 64,
        kc < eff_width,
        k_hdr_bits <= 6,
        (kc as nat) < vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
        match prev_k {
            None => true,
            Some(pk) => pk < eff_width && (pk as nat) < vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
        },
        0 <= pos,
        pos + encode_slice_k_bits(prev_k, kc, k_hdr_bits).len() <= bb.len(),
        bb.subrange(pos, pos + encode_slice_k_bits(prev_k, kc, k_hdr_bits).len())
            =~= encode_slice_k_bits(prev_k, kc, k_hdr_bits),
    ensures
        decode_slice_k_spec(bb, pos, prev_k, eff_width, k_hdr_bits)
            == Some((kc, pos + encode_slice_k_bits(prev_k, kc, k_hdr_bits).len())),
{
    let k_delta_w: u32 = if k_hdr_bits + 1 < 2 { 2 } else { (k_hdr_bits + 1) as u32 };
    let k_delta_param: u32 = if k_delta_w - 1 < 1 { (k_delta_w - 1) as u32 } else { 1 };
    match prev_k {
        None => {
            lemma_bits_of(kc as nat, k_hdr_bits as nat);
            lemma_wbits_bits_of(bb, pos, kc as u64, k_hdr_bits as nat);
            vstd::arithmetic::div_mod::lemma_small_mod(kc as nat, vstd::arithmetic::power2::pow2(k_hdr_bits as nat));
        }
        Some(pk) => {
            let dk: i64 = (kc as i64 - pk as i64) as i64;
            vstd::arithmetic::power2::lemma2_to64();
            assert(in_signed_width(dk, k_delta_w)) by {
                let sh: u32 = (64 - k_delta_w) as u32;
                assert(
                    (k_hdr_bits == 0 ==> (kc == 0 && pk == 0))
                    && (k_hdr_bits == 1 ==> (kc < 2 && pk < 2))
                    && (k_hdr_bits == 2 ==> (kc < 4 && pk < 4))
                    && (k_hdr_bits == 3 ==> (kc < 8 && pk < 8))
                    && (k_hdr_bits == 4 ==> (kc < 16 && pk < 16))
                    && (k_hdr_bits == 5 ==> (kc < 32 && pk < 32))
                    && (k_hdr_bits == 6 ==> (kc < 64 && pk < 64))
                );
                assert((((dk as u64) << sh) as i64) >> sh == dk) by (bit_vector)
                    requires
                        (k_hdr_bits == 0 && k_delta_w == 2 && sh == 62 && -1i64 <= dk && dk <= 1i64)
                        || (k_hdr_bits == 1 && k_delta_w == 2 && sh == 62 && -1i64 <= dk && dk <= 1i64)
                        || (k_hdr_bits == 2 && k_delta_w == 3 && sh == 61 && -3i64 <= dk && dk <= 3i64)
                        || (k_hdr_bits == 3 && k_delta_w == 4 && sh == 60 && -7i64 <= dk && dk <= 7i64)
                        || (k_hdr_bits == 4 && k_delta_w == 5 && sh == 59 && -15i64 <= dk && dk <= 15i64)
                        || (k_hdr_bits == 5 && k_delta_w == 6 && sh == 58 && -31i64 <= dk && dk <= 31i64)
                        || (k_hdr_bits == 6 && k_delta_w == 7 && sh == 57 && -63i64 <= dk && dk <= 63i64);
            };
            lemma_signed_subexp_prefix_roundtrip(bb, pos, dk, k_delta_param, k_delta_w);
        }
    }
}

proof fn lemma_no_last_valid_means_false(
    valid: Seq<bool>,
    last_len: int,
    outer: int,
    c: int,
    o0: int,
    o: int,
)
    requires
        last_len >= 1,
        outer >= 0,
        0 <= c < last_len,
        0 <= o0 <= o < outer,
        outer * last_len <= valid.len(),
        !slice_last_has_valid_spec(valid, last_len, outer, c, o0),
    ensures
        !valid[o * last_len + c],
    decreases o - o0,
{
    assert(o0 * last_len + c < outer * last_len) by (nonlinear_arith)
        requires 0 <= o0 < outer, 0 <= c < last_len, last_len >= 1;
    if o0 < o {
        lemma_no_last_valid_means_false(valid, last_len, outer, c, o0 + 1, o);
    }
}

#[verifier::opaque]
pub open spec fn col_of(idx: int, last_len: int) -> int {
    idx % last_len
}

#[verifier::opaque]
pub open spec fn row_of(idx: int, last_len: int) -> int {
    idx / last_len
}

proof fn lemma_row_col_props(idx: int, outer: int, last_len: int)
    requires
        last_len >= 2,
        outer >= 0,
        0 <= idx < outer * last_len,
    ensures
        0 <= col_of(idx, last_len) < last_len,
        0 <= row_of(idx, last_len) < outer,
        idx == row_of(idx, last_len) * last_len + col_of(idx, last_len),
{
    reveal(col_of);
    reveal(row_of);
    let r = idx / last_len;
    let c = idx % last_len;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(idx, last_len);
    assert(0 <= c < last_len && 0 <= r < outer && idx == r * last_len + c) by (nonlinear_arith)
        requires last_len >= 2, outer >= 0, 0 <= idx < outer * last_len,
                 r == idx / last_len, c == idx % last_len, idx == last_len * r + c;
}

proof fn lemma_row_col_converse(o: int, c: int, last_len: int)
    requires
        last_len >= 2,
        o >= 0,
        0 <= c < last_len,
    ensures
        row_of(o * last_len + c, last_len) == o,
        col_of(o * last_len + c, last_len) == c,
{
    reveal(col_of);
    reveal(row_of);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(o * last_len + c, last_len, o, c);
}

proof fn lemma_last_axis_slice_into_roundtrip(
    bb: Seq<nat>,
    pos: int,
    cur_vals: Seq<i64>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    last_len: int,
    outer: int,
    c: int,
    kc: u32,
    eff_width: u32,
    use_rice: bool,
    o: int,
)
    requires
        is_bits(bb),
        last_len >= 2,
        outer >= 0,
        0 <= c < last_len,
        0 <= o <= outer,
        vals.len() == outer * last_len,
        valid.len() == vals.len(),
        cur_vals.len() == vals.len(),
        1 <= eff_width <= 64,
        kc < eff_width,
        forall|idx: int| #![trigger vals[idx]] 0 <= idx < vals.len() && valid[idx] ==> in_signed_width(vals[idx], eff_width),
        forall|idx: int| #![trigger cur_vals[idx]] 0 <= idx < vals.len() ==> (
            if col_of(idx, last_len) < c {
                cur_vals[idx] == (if valid[idx] { vals[idx] } else { 0i64 })
            } else if col_of(idx, last_len) == c && row_of(idx, last_len) < o {
                cur_vals[idx] == (if valid[idx] { vals[idx] } else { 0i64 })
            } else {
                cur_vals[idx] == 0i64
            }
        ),
        0 <= pos,
        pos + encode_last_axis_slice_bits(vals, valid, last_len, outer, c, kc, eff_width, use_rice, o).len() <= bb.len(),
        bb.subrange(
            pos,
            pos + encode_last_axis_slice_bits(vals, valid, last_len, outer, c, kc, eff_width, use_rice, o).len(),
        ) =~= encode_last_axis_slice_bits(vals, valid, last_len, outer, c, kc, eff_width, use_rice, o),
    ensures
        ({
            let cw = encode_last_axis_slice_bits(vals, valid, last_len, outer, c, kc, eff_width, use_rice, o);
            match decode_last_axis_slice_into_spec(bb, pos, cur_vals, valid, last_len, outer, c, kc, eff_width, use_rice, o) {
                Some((out, end)) => {
                    end == pos + cw.len()
                    && out.len() == vals.len()
                    && forall|idx: int| #![trigger out[idx]] 0 <= idx < vals.len() ==> (
                        if col_of(idx, last_len) < c + 1 {
                            out[idx] == (if valid[idx] { vals[idx] } else { 0i64 })
                        } else {
                            out[idx] == 0i64
                        }
                    )
                }
                None => false,
            }
        }),
    decreases outer - o,
{
    if o == outer {
        assert forall|idx: int| #![trigger cur_vals[idx]] 0 <= idx < vals.len() implies (
            if col_of(idx, last_len) < c + 1 {
                cur_vals[idx] == (if valid[idx] { vals[idx] } else { 0i64 })
            } else {
                cur_vals[idx] == 0i64
            }
        ) by {
            lemma_row_col_props(idx, outer, last_len);
        };
    } else {
        let idx0 = o * last_len + c;
        assert(0 <= idx0 < outer * last_len) by (nonlinear_arith)
            requires idx0 == o * last_len + c, 0 <= o < outer, 0 <= c < last_len, last_len >= 2;
        lemma_row_col_converse(o, c, last_len);
        if !valid[idx0] {
            assert(cur_vals[idx0] == 0i64);
            assert forall|idx: int| #![trigger cur_vals[idx]] 0 <= idx < vals.len() implies (
                if col_of(idx, last_len) < c {
                    cur_vals[idx] == (if valid[idx] { vals[idx] } else { 0i64 })
                } else if col_of(idx, last_len) == c && row_of(idx, last_len) < o + 1 {
                    cur_vals[idx] == (if valid[idx] { vals[idx] } else { 0i64 })
                } else {
                    cur_vals[idx] == 0i64
                }
            ) by {
                lemma_row_col_props(idx, outer, last_len);
                if col_of(idx, last_len) == c && row_of(idx, last_len) == o {
                    assert(idx == idx0);
                }
            };
            lemma_last_axis_slice_into_roundtrip(
                bb, pos, cur_vals, vals, valid, last_len, outer, c, kc, eff_width, use_rice, o + 1,
            );
        } else {
            let cw0 = if use_rice {
                rice_esc_bits(vals[idx0], kc, eff_width)
            } else {
                signed_subexp_bits(vals[idx0], kc, eff_width)
            };
            let cw_rest = encode_last_axis_slice_bits(vals, valid, last_len, outer, c, kc, eff_width, use_rice, o + 1);
            let cw_all = encode_last_axis_slice_bits(vals, valid, last_len, outer, c, kc, eff_width, use_rice, o);
            assert(cw_all =~= cw0 + cw_rest);
            assert(bb.subrange(pos, pos + cw0.len()) =~= cw0);
            if use_rice {
                lemma_rice_esc_prefix_roundtrip(bb, pos, vals[idx0], kc, eff_width);
            } else {
                lemma_signed_subexp_prefix_roundtrip(bb, pos, vals[idx0], kc, eff_width);
            }
            assert(cw_all.subrange(cw0.len() as int, cw_all.len() as int) =~= cw_rest);
            assert(bb.subrange(pos + cw0.len(), pos + cw0.len() + cw_rest.len()) =~= cw_rest);
            let upd = cur_vals.update(idx0, vals[idx0]);
            assert forall|idx: int| #![trigger upd[idx]] 0 <= idx < vals.len() implies (
                if col_of(idx, last_len) < c {
                    upd[idx] == (if valid[idx] { vals[idx] } else { 0i64 })
                } else if col_of(idx, last_len) == c && row_of(idx, last_len) < o + 1 {
                    upd[idx] == (if valid[idx] { vals[idx] } else { 0i64 })
                } else {
                    upd[idx] == 0i64
                }
            ) by {
                lemma_row_col_props(idx, outer, last_len);
                if idx == idx0 {
                    assert(col_of(idx, last_len) == c && row_of(idx, last_len) == o);
                } else {
                    assert(upd[idx] == cur_vals[idx]);
                    if col_of(idx, last_len) == c && row_of(idx, last_len) == o {
                        assert(idx == idx0);
                        assert(false);
                    }
                }
            };
            lemma_last_axis_slice_into_roundtrip(
                bb, pos + cw0.len(), upd, vals, valid, last_len, outer, c, kc, eff_width, use_rice, o + 1,
            );
        }
    }
}

#[cfg_attr(verus_only, verifier::rlimit(20))]
proof fn lemma_last_axis_all_roundtrip(
    bb: Seq<nat>,
    pos: int,
    cur_vals: Seq<i64>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    last_len: int,
    outer: int,
    ks: Seq<u32>,
    prev_k: Option<u32>,
    eff_width: u32,
    k_hdr_bits: u32,
    use_rice: bool,
    c: int,
)
    requires
        is_bits(bb),
        last_len >= 2,
        outer >= 0,
        0 <= c <= last_len,
        vals.len() == outer * last_len,
        valid.len() == vals.len(),
        cur_vals.len() == vals.len(),
        ks.len() >= last_len,
        1 <= eff_width <= 64,
        k_hdr_bits <= 6,
        (eff_width as nat) <= vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
        forall|col: int| #![trigger ks[col]] 0 <= col < last_len ==> ks[col] < eff_width,
        match prev_k {
            None => true,
            Some(pk) => pk < eff_width,
        },
        forall|idx: int| #![trigger vals[idx]] 0 <= idx < vals.len() && valid[idx] ==> in_signed_width(vals[idx], eff_width),
        forall|idx: int| #![trigger cur_vals[idx]] 0 <= idx < vals.len() ==> (
            if col_of(idx, last_len) < c {
                cur_vals[idx] == (if valid[idx] { vals[idx] } else { 0i64 })
            } else {
                cur_vals[idx] == 0i64
            }
        ),
        0 <= pos,
        pos + encode_last_axis_all_bits(vals, valid, last_len, outer, ks, prev_k, eff_width, k_hdr_bits, use_rice, c).len() <= bb.len(),
        bb.subrange(
            pos,
            pos + encode_last_axis_all_bits(vals, valid, last_len, outer, ks, prev_k, eff_width, k_hdr_bits, use_rice, c).len(),
        ) =~= encode_last_axis_all_bits(vals, valid, last_len, outer, ks, prev_k, eff_width, k_hdr_bits, use_rice, c),
    ensures
        decode_last_axis_all_spec(
            bb, pos, cur_vals, valid, last_len, outer, prev_k, eff_width, k_hdr_bits, use_rice, c,
        ) == Some((
            masked_layer_vals_spec(vals, valid),
            pos + encode_last_axis_all_bits(vals, valid, last_len, outer, ks, prev_k, eff_width, k_hdr_bits, use_rice, c).len(),
        )),
    decreases last_len - c,
{
    reveal(decode_last_axis_all_spec);
    reveal(encode_last_axis_all_bits);
    if c == last_len {
        assert forall|idx: int| 0 <= idx < vals.len() implies cur_vals[idx] == masked_layer_vals_spec(vals, valid)[idx] by {
            lemma_row_col_props(idx, outer, last_len);
            assert(cur_vals[idx] == (if valid[idx] { vals[idx] } else { 0i64 }));
        };
        assert(cur_vals =~= masked_layer_vals_spec(vals, valid));
    } else if !slice_last_has_valid_spec(valid, last_len, outer, c, 0) {
        assert forall|idx: int| #![trigger cur_vals[idx]] 0 <= idx < vals.len() implies (
            if col_of(idx, last_len) < c + 1 {
                cur_vals[idx] == (if valid[idx] { vals[idx] } else { 0i64 })
            } else {
                cur_vals[idx] == 0i64
            }
        ) by {
            lemma_row_col_props(idx, outer, last_len);
            if col_of(idx, last_len) == c {
                let o = row_of(idx, last_len);
                lemma_no_last_valid_means_false(valid, last_len, outer, c, 0, o);
                assert(!valid[idx]);
                assert(cur_vals[idx] == 0i64);
            }
        };
        lemma_last_axis_all_roundtrip(
            bb, pos, cur_vals, vals, valid, last_len, outer, ks, prev_k, eff_width, k_hdr_bits, use_rice, c + 1,
        );
    } else {
        let kc = ks[c];
        assert(kc < eff_width);
        let cw_k = encode_slice_k_bits(prev_k, kc, k_hdr_bits);
        let cw_sl = encode_last_axis_slice_bits(vals, valid, last_len, outer, c, kc, eff_width, use_rice, 0);
        let cw_rest = encode_last_axis_all_bits(vals, valid, last_len, outer, ks, Some(kc), eff_width, k_hdr_bits, use_rice, c + 1);
        let cw_all = encode_last_axis_all_bits(vals, valid, last_len, outer, ks, prev_k, eff_width, k_hdr_bits, use_rice, c);
        assert(cw_all =~= cw_k + cw_sl + cw_rest);
        assert(bb.subrange(pos, pos + cw_k.len()) =~= cw_k);
        lemma_slice_k_prefix_roundtrip(bb, pos, prev_k, kc, eff_width, k_hdr_bits);
        let p1 = pos + cw_k.len();
        assert(cw_all.subrange(cw_k.len() as int, (cw_k.len() + cw_sl.len()) as int) =~= cw_sl);
        assert(bb.subrange(p1, p1 + cw_sl.len()) =~= cw_sl);
        assert forall|idx: int| #![trigger cur_vals[idx]] 0 <= idx < vals.len() implies (
            if col_of(idx, last_len) < c {
                cur_vals[idx] == (if valid[idx] { vals[idx] } else { 0i64 })
            } else if col_of(idx, last_len) == c && row_of(idx, last_len) < 0 {
                cur_vals[idx] == (if valid[idx] { vals[idx] } else { 0i64 })
            } else {
                cur_vals[idx] == 0i64
            }
        ) by {
            lemma_row_col_props(idx, outer, last_len);
        };
        lemma_last_axis_slice_into_roundtrip(
            bb, p1, cur_vals, vals, valid, last_len, outer, c, kc, eff_width, use_rice, 0,
        );
        match decode_last_axis_slice_into_spec(
            bb, p1, cur_vals, valid, last_len, outer, c, kc, eff_width, use_rice, 0,
        ) {
            Some((next_vals, p2)) => {
                assert(cw_all.subrange((cw_k.len() + cw_sl.len()) as int, cw_all.len() as int) =~= cw_rest);
                assert(bb.subrange(p2, p2 + cw_rest.len()) =~= cw_rest);
                lemma_last_axis_all_roundtrip(
                    bb, p2, next_vals, vals, valid, last_len, outer, ks, Some(kc), eff_width, k_hdr_bits, use_rice, c + 1,
                );
            }
            None => {
                assert(false);
            }
        }
    }
}

proof fn lemma_no_first_valid_means_false(
    valid: Seq<bool>,
    base: int,
    inner: int,
    i0: int,
    i: int,
)
    requires
        base >= 0,
        inner >= 0,
        0 <= i0 <= i < inner,
        base + inner <= valid.len(),
        !slice_first_has_valid_spec(valid, base, inner, i0),
    ensures
        !valid[base + i],
    decreases i - i0,
{
    if i0 < i {
        lemma_no_first_valid_means_false(valid, base, inner, i0 + 1, i);
    }
}

proof fn lemma_first_axis_slice_into_roundtrip(
    bb: Seq<nat>,
    pos: int,
    cur_vals: Seq<i64>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    base: int,
    inner: int,
    kc: u32,
    eff_width: u32,
    use_rice: bool,
    i: int,
)
    requires
        is_bits(bb),
        base >= 0,
        inner >= 0,
        0 <= i <= inner,
        base + inner <= vals.len(),
        valid.len() == vals.len(),
        cur_vals.len() == vals.len(),
        1 <= eff_width <= 64,
        kc < eff_width,
        forall|idx: int| #![trigger vals[idx]] 0 <= idx < vals.len() && valid[idx] ==> in_signed_width(vals[idx], eff_width),
        forall|idx: int| #![trigger cur_vals[idx]] 0 <= idx < vals.len() ==> (
            if idx < base + i {
                cur_vals[idx] == (if valid[idx] { vals[idx] } else { 0i64 })
            } else {
                cur_vals[idx] == 0i64
            }
        ),
        0 <= pos,
        pos + encode_first_axis_slice_bits(vals, valid, base, inner, kc, eff_width, use_rice, i).len() <= bb.len(),
        bb.subrange(
            pos,
            pos + encode_first_axis_slice_bits(vals, valid, base, inner, kc, eff_width, use_rice, i).len(),
        ) =~= encode_first_axis_slice_bits(vals, valid, base, inner, kc, eff_width, use_rice, i),
    ensures
        ({
            let cw = encode_first_axis_slice_bits(vals, valid, base, inner, kc, eff_width, use_rice, i);
            match decode_first_axis_slice_into_spec(bb, pos, cur_vals, valid, base, inner, kc, eff_width, use_rice, i) {
                Some((out, end)) => {
                    end == pos + cw.len()
                    && out.len() == vals.len()
                    && forall|idx: int| #![trigger out[idx]] 0 <= idx < vals.len() ==> (
                        if idx < base + inner {
                            out[idx] == (if valid[idx] { vals[idx] } else { 0i64 })
                        } else {
                            out[idx] == 0i64
                        }
                    )
                }
                None => false,
            }
        }),
    decreases inner - i,
{
    if i < inner {
        let idx0 = base + i;
        if !valid[idx0] {
            assert(cur_vals[idx0] == 0i64);
            lemma_first_axis_slice_into_roundtrip(
                bb, pos, cur_vals, vals, valid, base, inner, kc, eff_width, use_rice, i + 1,
            );
        } else {
            let cw0 = if use_rice {
                rice_esc_bits(vals[idx0], kc, eff_width)
            } else {
                signed_subexp_bits(vals[idx0], kc, eff_width)
            };
            let cw_rest = encode_first_axis_slice_bits(vals, valid, base, inner, kc, eff_width, use_rice, i + 1);
            let cw_all = encode_first_axis_slice_bits(vals, valid, base, inner, kc, eff_width, use_rice, i);
            assert(cw_all =~= cw0 + cw_rest);
            assert(bb.subrange(pos, pos + cw0.len()) =~= cw0);
            if use_rice {
                lemma_rice_esc_prefix_roundtrip(bb, pos, vals[idx0], kc, eff_width);
            } else {
                lemma_signed_subexp_prefix_roundtrip(bb, pos, vals[idx0], kc, eff_width);
            }
            assert(cw_all.subrange(cw0.len() as int, cw_all.len() as int) =~= cw_rest);
            assert(bb.subrange(pos + cw0.len(), pos + cw0.len() + cw_rest.len()) =~= cw_rest);
            lemma_first_axis_slice_into_roundtrip(
                bb, pos + cw0.len(), cur_vals.update(idx0, vals[idx0]), vals, valid, base, inner, kc, eff_width, use_rice, i + 1,
            );
        }
    }
}

proof fn lemma_split_three_bit_subranges(
    bb: Seq<nat>,
    pos: int,
    cw_all: Seq<nat>,
    cw_a: Seq<nat>,
    cw_b: Seq<nat>,
    cw_c: Seq<nat>,
)
    requires
        0 <= pos,
        pos + cw_all.len() <= bb.len(),
        bb.subrange(pos, pos + cw_all.len() as int) =~= cw_all,
        cw_all =~= cw_a + cw_b + cw_c,
    ensures
        cw_all.len() == cw_a.len() + cw_b.len() + cw_c.len(),
        bb.subrange(pos, pos + cw_a.len() as int) =~= cw_a,
        bb.subrange(pos + cw_a.len() as int, pos + (cw_a.len() + cw_b.len()) as int) =~= cw_b,
        bb.subrange(pos + (cw_a.len() + cw_b.len()) as int, pos + cw_all.len() as int) =~= cw_c,
{
    let la = cw_a.len() as int;
    let lb = cw_b.len() as int;
    let lc = cw_c.len() as int;
    assert(cw_all.subrange(0, la) =~= cw_a);
    assert(cw_all.subrange(la, la + lb) =~= cw_b);
    assert(cw_all.subrange(la + lb, la + lb + lc) =~= cw_c);
    assert(bb.subrange(pos, pos + cw_all.len() as int).subrange(0, la) =~= bb.subrange(pos, pos + la));
    assert(bb.subrange(pos, pos + cw_all.len() as int).subrange(la, la + lb) =~= bb.subrange(pos + la, pos + la + lb));
    assert(bb.subrange(pos, pos + cw_all.len() as int).subrange(la + lb, la + lb + lc) =~= bb.subrange(pos + la + lb, pos + la + lb + lc));
}

proof fn lemma_first_axis_all_roundtrip(
    bb: Seq<nat>,
    pos: int,
    cur_vals: Seq<i64>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    first_len: int,
    inner: int,
    ks: Seq<u32>,
    prev_k: Option<u32>,
    eff_width: u32,
    k_hdr_bits: u32,
    use_rice: bool,
    s: int,
)
    requires
        is_bits(bb),
        first_len >= 2,
        inner >= 0,
        0 <= s <= first_len,
        vals.len() == first_len * inner,
        valid.len() == vals.len(),
        cur_vals.len() == vals.len(),
        ks.len() >= first_len,
        1 <= eff_width <= 64,
        k_hdr_bits <= 6,
        (eff_width as nat) <= vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
        forall|sl: int| #![trigger ks[sl]] 0 <= sl < first_len ==> ks[sl] < eff_width,
        match prev_k {
            None => true,
            Some(pk) => pk < eff_width,
        },
        forall|idx: int| #![trigger vals[idx]] 0 <= idx < vals.len() && valid[idx] ==> in_signed_width(vals[idx], eff_width),
        forall|idx: int| #![trigger cur_vals[idx]] 0 <= idx < vals.len() ==> (
            if idx < s * inner {
                cur_vals[idx] == (if valid[idx] { vals[idx] } else { 0i64 })
            } else {
                cur_vals[idx] == 0i64
            }
        ),
        0 <= pos,
        pos + encode_first_axis_all_bits(vals, valid, first_len, inner, ks, prev_k, eff_width, k_hdr_bits, use_rice, s).len() <= bb.len(),
        bb.subrange(
            pos,
            pos + encode_first_axis_all_bits(vals, valid, first_len, inner, ks, prev_k, eff_width, k_hdr_bits, use_rice, s).len(),
        ) =~= encode_first_axis_all_bits(vals, valid, first_len, inner, ks, prev_k, eff_width, k_hdr_bits, use_rice, s),
    ensures
        decode_first_axis_all_spec(
            bb, pos, cur_vals, valid, first_len, inner, prev_k, eff_width, k_hdr_bits, use_rice, s,
        ) == Some((
            masked_layer_vals_spec(vals, valid),
            pos + encode_first_axis_all_bits(vals, valid, first_len, inner, ks, prev_k, eff_width, k_hdr_bits, use_rice, s).len(),
        )),
    decreases first_len - s,
{
    reveal(decode_first_axis_all_spec);
    reveal(encode_first_axis_all_bits);
    if s == first_len {
        assert(cur_vals =~= masked_layer_vals_spec(vals, valid));
    } else {
        let base = s * inner;
        assert(0 <= base && base + inner == (s + 1) * inner && (s + 1) * inner <= first_len * inner) by (nonlinear_arith)
            requires base == s * inner, 0 <= s < first_len, inner >= 0;
        if !slice_first_has_valid_spec(valid, base, inner, 0) {
            assert forall|idx: int| #![trigger cur_vals[idx]] 0 <= idx < vals.len() implies (
                if idx < (s + 1) * inner {
                    cur_vals[idx] == (if valid[idx] { vals[idx] } else { 0i64 })
                } else {
                    cur_vals[idx] == 0i64
                }
            ) by {
                if base <= idx < base + inner {
                    lemma_no_first_valid_means_false(valid, base, inner, 0, idx - base);
                    assert(!valid[idx]);
                    assert(cur_vals[idx] == 0i64);
                }
            };
            lemma_first_axis_all_roundtrip(
                bb, pos, cur_vals, vals, valid, first_len, inner, ks, prev_k, eff_width, k_hdr_bits, use_rice, s + 1,
            );
        } else {
            let kc = ks[s];
            assert(kc < eff_width);
            let cw_k = encode_slice_k_bits(prev_k, kc, k_hdr_bits);
            let cw_sl = encode_first_axis_slice_bits(vals, valid, base, inner, kc, eff_width, use_rice, 0);
            let cw_rest = encode_first_axis_all_bits(vals, valid, first_len, inner, ks, Some(kc), eff_width, k_hdr_bits, use_rice, s + 1);
            let cw_all = encode_first_axis_all_bits(vals, valid, first_len, inner, ks, prev_k, eff_width, k_hdr_bits, use_rice, s);
            lemma_split_three_bit_subranges(bb, pos, cw_all, cw_k, cw_sl, cw_rest);
            lemma_slice_k_prefix_roundtrip(bb, pos, prev_k, kc, eff_width, k_hdr_bits);
            let p1 = pos + cw_k.len();
            lemma_first_axis_slice_into_roundtrip(
                bb, p1, cur_vals, vals, valid, base, inner, kc, eff_width, use_rice, 0,
            );
            match decode_first_axis_slice_into_spec(
                bb, p1, cur_vals, valid, base, inner, kc, eff_width, use_rice, 0,
            ) {
                Some((next_vals, p2)) => {
                    lemma_first_axis_all_roundtrip(
                        bb, p2, next_vals, vals, valid, first_len, inner, ks, Some(kc), eff_width, k_hdr_bits, use_rice, s + 1,
                    );
                }
                None => {
                    assert(false);
                }
            }
        }
    }
}

/// Opaque prefix-decoding witness for `write_layer_residuals` (zero ambient quantifiers in callers!).
#[verifier::opaque]
pub open spec fn layer_cw_ok(
    cw: Seq<nat>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    layer_shape: Seq<usize>,
    eff_width: u32,
    k_hdr_bits: u32,
) -> bool {
    forall|bb: Seq<nat>, p: int|
        #![trigger decode_layer_residuals_spec(bb, p, valid, layer_shape, eff_width, k_hdr_bits)]
        is_bits(bb)
        && 0 <= p
        && p + cw.len() <= bb.len()
        && bb.subrange(p, p + cw.len()) =~= cw
        ==> decode_layer_residuals_spec(bb, p, valid, layer_shape, eff_width, k_hdr_bits)
            == Some((masked_layer_vals_spec(vals, valid), p + cw.len()))
}

pub proof fn lemma_layer_cw_decode(
    bb: Seq<nat>,
    p: int,
    cw: Seq<nat>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    layer_shape: Seq<usize>,
    eff_width: u32,
    k_hdr_bits: u32,
)
    requires
        layer_cw_ok(cw, vals, valid, layer_shape, eff_width, k_hdr_bits),
        is_bits(bb),
        0 <= p,
        p + cw.len() <= bb.len(),
        bb.subrange(p, p + cw.len()) =~= cw,
    ensures
        decode_layer_residuals_spec(bb, p, valid, layer_shape, eff_width, k_hdr_bits)
            == Some((masked_layer_vals_spec(vals, valid), p + cw.len())),
{
    reveal(layer_cw_ok);
}

// =========================================================================
// Verified `exec` Decoder: `read_layer_residuals`
// =========================================================================

fn check_any_true(valid: &[bool]) -> (b: bool)
    ensures
        b == has_any_true_spec(valid@, 0),
{
    let n = valid.len();
    let mut vi: usize = 0;
    while vi < n
        invariant
            0 <= vi <= n,
            n == valid@.len(),
            has_any_true_spec(valid@, 0) == has_any_true_spec(valid@, vi as int),
        decreases n - vi,
    {
        if valid[vi] {
            return true;
        }
        vi += 1;
    }
    false
}

fn read_slice_k_exec(
    reader: &mut BitReader<'_>,
    prev_k: Option<u32>,
    eff_width: u32,
    k_hdr_bits: u32,
) -> (res: Result<u32, LpcodecError>)
    requires
        old(reader).wf(),
        1 <= eff_width <= 64,
        k_hdr_bits <= 6,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(kc) => {
                kc < eff_width
                && decode_slice_k_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    prev_k,
                    eff_width,
                    k_hdr_bits,
                ) == Some((kc, final(reader).pos() as int))
            }
            Err(_) => {
                decode_slice_k_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    prev_k,
                    eff_width,
                    k_hdr_bits,
                ).is_none()
            }
        },
{
    proof { lemma_bytes_bits(reader.data_spec()); }
    let k_delta_w: u32 = if k_hdr_bits + 1 < 2 { 2 } else { k_hdr_bits + 1 };
    let k_delta_param: u32 = if k_delta_w - 1 < 1 { k_delta_w - 1 } else { 1 };
    match prev_k {
        None => {
            let k_u64 = reader.read_bits(k_hdr_bits)?;
            if k_u64 >= eff_width as u64 {
                Err(LpcodecError::InvalidHeader("slice k out of range"))
            } else {
                Ok(k_u64 as u32)
            }
        }
        Some(pk) => {
            let dk = read_signed_subexp(reader, k_delta_param, k_delta_w)?;
            let pk128 = pk as i128;
            let next_k = pk128 + (dk as i128);
            if next_k < 0 || next_k >= eff_width as i128 {
                Err(LpcodecError::InvalidHeader("delta slice k out of range"))
            } else {
                Ok(next_k as u32)
            }
        }
    }
}

fn read_sparse_resids_into(
    reader: &mut BitReader<'_>,
    vals: &mut Vec<i64>,
    valid: &[bool],
    nz_mask: &[bool],
    k_nz: u32,
    eff_width: u32,
) -> (res: Result<(), LpcodecError>)
    requires
        old(reader).wf(),
        old(vals)@.len() == valid@.len(),
        nz_mask@.len() == valid@.len(),
        1 <= eff_width <= 64,
        k_nz < eff_width,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        final(vals)@.len() == valid@.len(),
        match res {
            Ok(()) => {
                decode_sparse_into_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    old(vals)@,
                    valid@,
                    nz_mask@,
                    k_nz,
                    eff_width,
                    0,
                ) == Some((final(vals)@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_sparse_into_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    old(vals)@,
                    valid@,
                    nz_mask@,
                    k_nz,
                    eff_width,
                    0,
                ).is_none()
            }
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    let l_len = valid.len();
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
    let mut i: usize = 0;
    while i < l_len
        invariant
            0 <= i <= l_len,
            l_len == valid@.len(),
            nz_mask@.len() == l_len,
            vals@.len() == l_len,
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            1 <= eff_width <= 64,
            k_nz < eff_width,
            max_signed == max_signed_spec(eff_width),
            decode_sparse_into_spec(bb, old(reader).pos() as int, old(vals)@, valid@, nz_mask@, k_nz, eff_width, 0)
                == decode_sparse_into_spec(bb, reader.pos() as int, vals@, valid@, nz_mask@, k_nz, eff_width, i as int),
        decreases l_len - i,
    {
        proof { reveal_with_fuel(decode_sparse_into_spec, 2); }
        let ghost pre_pos = reader.pos() as int;
        let ghost pre_vals = vals@;
        if nz_mask[i] {
            if !valid[i] {
                return Err(LpcodecError::InvalidHeader("sparse residual on invalid position"));
            }
            let u = read_signed_subexp(reader, k_nz, eff_width)?;
            if u == max_signed || u == i64::MAX {
                return Err(LpcodecError::InvalidHeader("sparse residual overflow"));
            }
            let v = if u >= 0 { u + 1 } else { u };
            vals.set(i, v);
            proof {
                assert(vals@ =~= pre_vals.update(i as int, v));
                assert(decode_sparse_into_spec(bb, pre_pos, pre_vals, valid@, nz_mask@, k_nz, eff_width, i as int)
                    == decode_sparse_into_spec(bb, reader.pos() as int, vals@, valid@, nz_mask@, k_nz, eff_width, (i + 1) as int));
            }
        }
        i += 1;
    }
    proof { reveal(decode_sparse_into_spec); }
    Ok(())
}

fn find_all_true_suffix(valid: &[bool]) -> (res: Option<usize>)
    ensures
        match res {
            Some(k0) => {
                k0 <= valid@.len()
                && (forall|j: int| 0 <= j < k0 ==> !#[trigger] valid@[j])
                && (forall|j: int| k0 <= j < valid@.len() ==> #[trigger] valid@[j])
            }
            None => true,
        },
{
    let n = valid.len();
    let mut k0: usize = 0;
    while k0 < n && !valid[k0]
        invariant
            0 <= k0 <= n,
            n == valid@.len(),
            forall|j: int| 0 <= j < k0 ==> !#[trigger] valid@[j],
        decreases n - k0,
    {
        k0 += 1;
    }
    let mut i: usize = k0;
    while n - i >= 8
        invariant
            k0 <= i <= n,
            n == valid@.len(),
            forall|j: int| 0 <= j < k0 ==> !#[trigger] valid@[j],
            forall|j: int| k0 <= j < i ==> #[trigger] valid@[j],
        decreases n - i,
    {
        let ok = valid[i]
            & valid[i + 1]
            & valid[i + 2]
            & valid[i + 3]
            & valid[i + 4]
            & valid[i + 5]
            & valid[i + 6]
            & valid[i + 7];
        if !ok {
            return None;
        }
        i += 8;
    }
    while i < n
        invariant
            k0 <= i <= n,
            n == valid@.len(),
            forall|j: int| 0 <= j < k0 ==> !#[trigger] valid@[j],
            forall|j: int| k0 <= j < i ==> #[trigger] valid@[j],
        decreases n - i,
    {
        if !valid[i] {
            return None;
        }
        i += 1;
    }
    Some(k0)
}

fn check_slice_all_true(valid: &[bool], base: usize, len: usize) -> (b: bool)
    requires
        base + len <= valid@.len(),
    ensures
        b <==> forall|j: int| base <= j < base + len ==> #[trigger] valid@[j],
{
    let vlen = valid.len();
    if base > vlen || len > vlen - base {
        return false;
    }
    let mut i: usize = 0;
    while len - i >= 8
        invariant
            0 <= i <= len,
            vlen == valid@.len(),
            base + len <= vlen,
            forall|j: int| base <= j < base + i ==> #[trigger] valid@[j],
        decreases len - i,
    {
        let p = base + i;
        let ok = valid[p]
            & valid[p + 1]
            & valid[p + 2]
            & valid[p + 3]
            & valid[p + 4]
            & valid[p + 5]
            & valid[p + 6]
            & valid[p + 7];
        if !ok {
            return false;
        }
        i += 8;
    }
    while i < len
        invariant
            0 <= i <= len,
            vlen == valid@.len(),
            base + len <= vlen,
            forall|j: int| base <= j < base + i ==> #[trigger] valid@[j],
        decreases len - i,
    {
        if !valid[base + i] {
            return false;
        }
        i += 1;
    }
    true
}

proof fn lemma_decode_single_skip_false(
    bb: Seq<nat>,
    pos: int,
    vals: Seq<i64>,
    valid: Seq<bool>,
    k: u32,
    eff_width: u32,
    use_rice: bool,
    i: int,
    k0: int,
)
    requires
        0 <= i <= k0 <= valid.len(),
        forall|j: int| i <= j < k0 ==> !#[trigger] valid[j],
    ensures
        decode_single_into_spec(bb, pos, vals, valid, k, eff_width, use_rice, i)
            == decode_single_into_spec(bb, pos, vals, valid, k, eff_width, use_rice, k0),
    decreases k0 - i,
{
    if i < k0 {
        reveal_with_fuel(decode_single_into_spec, 2);
        assert(!valid[i]);
        lemma_decode_single_skip_false(bb, pos, vals, valid, k, eff_width, use_rice, i + 1, k0);
    }
}

proof fn lemma_encode_single_skip_false(
    vals: Seq<i64>,
    valid: Seq<bool>,
    k: u32,
    eff_width: u32,
    use_rice: bool,
    i: int,
    k0: int,
)
    requires
        vals.len() == valid.len(),
        0 <= i <= k0 <= valid.len(),
        forall|j: int| i <= j < k0 ==> !#[trigger] valid[j],
    ensures
        encode_single_resids_bits(vals, valid, k, eff_width, use_rice, i)
            == encode_single_resids_bits(vals, valid, k, eff_width, use_rice, k0),
    decreases k0 - i,
{
    if i < k0 {
        reveal(encode_single_resids_bits);
        assert(!valid[i]);
        lemma_encode_single_skip_false(vals, valid, k, eff_width, use_rice, i + 1, k0);
    }
}

fn read_single_resids_into(
    reader: &mut BitReader<'_>,
    vals: &mut Vec<i64>,
    valid: &[bool],
    k: u32,
    eff_width: u32,
    use_rice: bool,
) -> (res: Result<(), LpcodecError>)
    requires
        old(reader).wf(),
        old(vals)@.len() == valid@.len(),
        1 <= eff_width <= 64,
        k < eff_width,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        final(vals)@.len() == valid@.len(),
        match res {
            Ok(()) => {
                decode_single_into_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    old(vals)@,
                    valid@,
                    k,
                    eff_width,
                    use_rice,
                    0,
                ) == Some((final(vals)@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_single_into_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    old(vals)@,
                    valid@,
                    k,
                    eff_width,
                    use_rice,
                    0,
                ).is_none()
            }
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    let l_len = valid.len();
    if let Some(k0) = find_all_true_suffix(valid) {
        proof {
            lemma_decode_single_skip_false(
                bb,
                old(reader).pos() as int,
                old(vals)@,
                valid@,
                k,
                eff_width,
                use_rice,
                0,
                k0 as int,
            );
        }
        let mut i: usize = k0;
        if use_rice {
            while i < l_len
                invariant
                    k0 <= i <= l_len,
                    l_len == valid@.len(),
                    vals@.len() == l_len,
                    reader.wf(),
                    reader.data_spec() == old(reader).data_spec(),
                    bb == bytes_bits(old(reader).data_spec()),
                    1 <= eff_width <= 64,
                    k < eff_width,
                    use_rice,
                    forall|j: int| k0 <= j < l_len ==> #[trigger] valid@[j],
                    decode_single_into_spec(bb, old(reader).pos() as int, old(vals)@, valid@, k, eff_width, use_rice, 0)
                        == decode_single_into_spec(bb, reader.pos() as int, vals@, valid@, k, eff_width, use_rice, i as int),
                decreases l_len - i,
            {
                proof {
                    reveal_with_fuel(decode_single_into_spec, 2);
                    assert(valid@[i as int]);
                }
                let ghost pre_pos = reader.pos() as int;
                let ghost pre_vals = vals@;
                let v = read_rice_esc(reader, k, eff_width)?;
                vals.set(i, v);
                proof {
                    assert(vals@ =~= pre_vals.update(i as int, v));
                    assert(decode_single_into_spec(bb, pre_pos, pre_vals, valid@, k, eff_width, use_rice, i as int)
                        == decode_single_into_spec(bb, reader.pos() as int, vals@, valid@, k, eff_width, use_rice, (i + 1) as int));
                }
                i += 1;
            }
        } else {
            while i < l_len
                invariant
                    k0 <= i <= l_len,
                    l_len == valid@.len(),
                    vals@.len() == l_len,
                    reader.wf(),
                    reader.data_spec() == old(reader).data_spec(),
                    bb == bytes_bits(old(reader).data_spec()),
                    1 <= eff_width <= 64,
                    k < eff_width,
                    !use_rice,
                    forall|j: int| k0 <= j < l_len ==> #[trigger] valid@[j],
                    decode_single_into_spec(bb, old(reader).pos() as int, old(vals)@, valid@, k, eff_width, use_rice, 0)
                        == decode_single_into_spec(bb, reader.pos() as int, vals@, valid@, k, eff_width, use_rice, i as int),
                decreases l_len - i,
            {
                proof {
                    reveal_with_fuel(decode_single_into_spec, 2);
                    assert(valid@[i as int]);
                }
                let ghost pre_pos = reader.pos() as int;
                let ghost pre_vals = vals@;
                let v = read_signed_subexp(reader, k, eff_width)?;
                vals.set(i, v);
                proof {
                    assert(vals@ =~= pre_vals.update(i as int, v));
                    assert(decode_single_into_spec(bb, pre_pos, pre_vals, valid@, k, eff_width, use_rice, i as int)
                        == decode_single_into_spec(bb, reader.pos() as int, vals@, valid@, k, eff_width, use_rice, (i + 1) as int));
                }
                i += 1;
            }
        }
        proof { reveal_with_fuel(decode_single_into_spec, 2); }
        return Ok(());
    }
    let mut i: usize = 0;
    if use_rice {
        while i < l_len
            invariant
                0 <= i <= l_len,
                l_len == valid@.len(),
                vals@.len() == l_len,
                reader.wf(),
                reader.data_spec() == old(reader).data_spec(),
                bb == bytes_bits(old(reader).data_spec()),
                1 <= eff_width <= 64,
                k < eff_width,
                use_rice,
                decode_single_into_spec(bb, old(reader).pos() as int, old(vals)@, valid@, k, eff_width, use_rice, 0)
                    == decode_single_into_spec(bb, reader.pos() as int, vals@, valid@, k, eff_width, use_rice, i as int),
            decreases l_len - i,
        {
            proof { reveal_with_fuel(decode_single_into_spec, 2); }
            let ghost pre_pos = reader.pos() as int;
            let ghost pre_vals = vals@;
            if valid[i] {
                let v = read_rice_esc(reader, k, eff_width)?;
                vals.set(i, v);
                proof {
                    assert(vals@ =~= pre_vals.update(i as int, v));
                    assert(decode_single_into_spec(bb, pre_pos, pre_vals, valid@, k, eff_width, use_rice, i as int)
                        == decode_single_into_spec(bb, reader.pos() as int, vals@, valid@, k, eff_width, use_rice, (i + 1) as int));
                }
            }
            i += 1;
        }
    } else {
        while i < l_len
            invariant
                0 <= i <= l_len,
                l_len == valid@.len(),
                vals@.len() == l_len,
                reader.wf(),
                reader.data_spec() == old(reader).data_spec(),
                bb == bytes_bits(old(reader).data_spec()),
                1 <= eff_width <= 64,
                k < eff_width,
                !use_rice,
                decode_single_into_spec(bb, old(reader).pos() as int, old(vals)@, valid@, k, eff_width, use_rice, 0)
                    == decode_single_into_spec(bb, reader.pos() as int, vals@, valid@, k, eff_width, use_rice, i as int),
            decreases l_len - i,
        {
            proof { reveal_with_fuel(decode_single_into_spec, 2); }
            let ghost pre_pos = reader.pos() as int;
            let ghost pre_vals = vals@;
            if valid[i] {
                let v = read_signed_subexp(reader, k, eff_width)?;
                vals.set(i, v);
                proof {
                    assert(vals@ =~= pre_vals.update(i as int, v));
                    assert(decode_single_into_spec(bb, pre_pos, pre_vals, valid@, k, eff_width, use_rice, i as int)
                        == decode_single_into_spec(bb, reader.pos() as int, vals@, valid@, k, eff_width, use_rice, (i + 1) as int));
                }
            }
            i += 1;
        }
    }
    proof { reveal_with_fuel(decode_single_into_spec, 2); }
    Ok(())
}

fn check_last_slice_has_valid(valid: &[bool], last_len: usize, outer: usize, c: usize) -> (b: bool)
    requires
        last_len >= 1,
        c < last_len,
        outer as nat == valid@.len() / (last_len as nat),
    ensures
        b == slice_last_has_valid_spec(valid@, last_len as int, outer as int, c as int, 0),
{
    let vlen = valid.len();
    let mut o: usize = 0;
    while o < outer
        invariant
            0 <= o <= outer,
            last_len >= 1,
            c < last_len,
            vlen == valid@.len(),
            outer as nat == (vlen as nat) / (last_len as nat),
            slice_last_has_valid_spec(valid@, last_len as int, outer as int, c as int, 0)
                == slice_last_has_valid_spec(valid@, last_len as int, outer as int, c as int, o as int),
        decreases outer - o,
    {
        proof {
            assert((o as nat) * (last_len as nat) + (c as nat) < (vlen as nat)
                && (o as nat) * (last_len as nat) <= (vlen as nat)) by (nonlinear_arith)
                requires o < outer, c < last_len, outer as nat == (vlen as nat) / (last_len as nat), last_len >= 1;
        }
        if valid[o * last_len + c] {
            return true;
        }
        o += 1;
    }
    false
}

fn read_last_axis_slice_into(
    reader: &mut BitReader<'_>,
    vals: &mut Vec<i64>,
    valid: &[bool],
    last_len: usize,
    outer: usize,
    c: usize,
    kc: u32,
    eff_width: u32,
    use_rice: bool,
) -> (res: Result<(), LpcodecError>)
    requires
        old(reader).wf(),
        old(vals)@.len() == valid@.len(),
        last_len >= 1,
        c < last_len,
        outer as nat == valid@.len() / (last_len as nat),
        1 <= eff_width <= 64,
        kc < eff_width,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        final(vals)@.len() == valid@.len(),
        match res {
            Ok(()) => {
                decode_last_axis_slice_into_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    old(vals)@,
                    valid@,
                    last_len as int,
                    outer as int,
                    c as int,
                    kc,
                    eff_width,
                    use_rice,
                    0,
                ) == Some((final(vals)@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_last_axis_slice_into_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    old(vals)@,
                    valid@,
                    last_len as int,
                    outer as int,
                    c as int,
                    kc,
                    eff_width,
                    use_rice,
                    0,
                ).is_none()
            }
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    let vlen = valid.len();
    let mut o: usize = 0;
    if use_rice {
        while o < outer
            invariant
                0 <= o <= outer,
                last_len >= 1,
                c < last_len,
                vlen == valid@.len(),
                outer as nat == (vlen as nat) / (last_len as nat),
                vals@.len() == vlen,
                reader.wf(),
                reader.data_spec() == old(reader).data_spec(),
                bb == bytes_bits(old(reader).data_spec()),
                1 <= eff_width <= 64,
                kc < eff_width,
                use_rice,
                decode_last_axis_slice_into_spec(
                    bb, old(reader).pos() as int, old(vals)@, valid@, last_len as int, outer as int, c as int, kc, eff_width, use_rice, 0,
                ) == decode_last_axis_slice_into_spec(
                    bb, reader.pos() as int, vals@, valid@, last_len as int, outer as int, c as int, kc, eff_width, use_rice, o as int,
                ),
            decreases outer - o,
        {
            proof {
                assert((o as nat) * (last_len as nat) + (c as nat) < (vlen as nat)
                    && (o as nat) * (last_len as nat) <= (vlen as nat)) by (nonlinear_arith)
                    requires o < outer, c < last_len, outer as nat == (vlen as nat) / (last_len as nat), last_len >= 1;
            }
            let idx = o * last_len + c;
            let ghost pre_pos = reader.pos() as int;
            let ghost pre_vals = vals@;
            if valid[idx] {
                let v = read_rice_esc(reader, kc, eff_width)?;
                vals.set(idx, v);
                proof {
                    assert(idx as int == (o as int) * (last_len as int) + (c as int));
                    assert(vals@ =~= pre_vals.update(idx as int, v));
                    assert(decode_last_axis_slice_into_spec(
                        bb, pre_pos, pre_vals, valid@, last_len as int, outer as int, c as int, kc, eff_width, use_rice, o as int,
                    ) == decode_last_axis_slice_into_spec(
                        bb, reader.pos() as int, vals@, valid@, last_len as int, outer as int, c as int, kc, eff_width, use_rice, (o + 1) as int,
                    ));
                }
            }
            o += 1;
        }
    } else {
        while o < outer
            invariant
                0 <= o <= outer,
                last_len >= 1,
                c < last_len,
                vlen == valid@.len(),
                outer as nat == (vlen as nat) / (last_len as nat),
                vals@.len() == vlen,
                reader.wf(),
                reader.data_spec() == old(reader).data_spec(),
                bb == bytes_bits(old(reader).data_spec()),
                1 <= eff_width <= 64,
                kc < eff_width,
                !use_rice,
                decode_last_axis_slice_into_spec(
                    bb, old(reader).pos() as int, old(vals)@, valid@, last_len as int, outer as int, c as int, kc, eff_width, use_rice, 0,
                ) == decode_last_axis_slice_into_spec(
                    bb, reader.pos() as int, vals@, valid@, last_len as int, outer as int, c as int, kc, eff_width, use_rice, o as int,
                ),
            decreases outer - o,
        {
            proof {
                assert((o as nat) * (last_len as nat) + (c as nat) < (vlen as nat)
                    && (o as nat) * (last_len as nat) <= (vlen as nat)) by (nonlinear_arith)
                    requires o < outer, c < last_len, outer as nat == (vlen as nat) / (last_len as nat), last_len >= 1;
            }
            let idx = o * last_len + c;
            let ghost pre_pos = reader.pos() as int;
            let ghost pre_vals = vals@;
            if valid[idx] {
                let v = read_signed_subexp(reader, kc, eff_width)?;
                vals.set(idx, v);
                proof {
                    assert(idx as int == (o as int) * (last_len as int) + (c as int));
                    assert(vals@ =~= pre_vals.update(idx as int, v));
                    assert(decode_last_axis_slice_into_spec(
                        bb, pre_pos, pre_vals, valid@, last_len as int, outer as int, c as int, kc, eff_width, use_rice, o as int,
                    ) == decode_last_axis_slice_into_spec(
                        bb, reader.pos() as int, vals@, valid@, last_len as int, outer as int, c as int, kc, eff_width, use_rice, (o + 1) as int,
                    ));
                }
            }
            o += 1;
        }
    }
    Ok(())
}

fn read_last_axis_all_into(
    reader: &mut BitReader<'_>,
    vals: &mut Vec<i64>,
    valid: &[bool],
    last_len: usize,
    eff_width: u32,
    k_hdr_bits: u32,
    use_rice: bool,
) -> (res: Result<(), LpcodecError>)
    requires
        old(reader).wf(),
        old(vals)@.len() == valid@.len(),
        last_len >= 1,
        1 <= eff_width <= 64,
        k_hdr_bits <= 6,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        final(vals)@.len() == valid@.len(),
        match res {
            Ok(()) => {
                decode_last_axis_all_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    old(vals)@,
                    valid@,
                    last_len as int,
                    (valid@.len() as int) / (last_len as int),
                    None,
                    eff_width,
                    k_hdr_bits,
                    use_rice,
                    0,
                ) == Some((final(vals)@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_last_axis_all_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    old(vals)@,
                    valid@,
                    last_len as int,
                    (valid@.len() as int) / (last_len as int),
                    None,
                    eff_width,
                    k_hdr_bits,
                    use_rice,
                    0,
                ).is_none()
            }
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    let outer = valid.len() / last_len;
    let mut prev_k: Option<u32> = None;
    let mut c: usize = 0;
    while c < last_len
        invariant
            0 <= c <= last_len,
            last_len >= 1,
            outer as nat == valid@.len() / (last_len as nat),
            outer as int == (valid@.len() as int) / (last_len as int),
            vals@.len() == valid@.len(),
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            1 <= eff_width <= 64,
            k_hdr_bits <= 6,
            decode_last_axis_all_spec(
                bb, old(reader).pos() as int, old(vals)@, valid@, last_len as int, outer as int, None, eff_width, k_hdr_bits, use_rice, 0,
            ) == decode_last_axis_all_spec(
                bb, reader.pos() as int, vals@, valid@, last_len as int, outer as int, prev_k, eff_width, k_hdr_bits, use_rice, c as int,
            ),
        decreases last_len - c,
    {
        proof { reveal_with_fuel(decode_last_axis_all_spec, 2); }
        let s_has_valid = check_last_slice_has_valid(valid, last_len, outer, c);
        if s_has_valid {
            let kc = read_slice_k_exec(reader, prev_k, eff_width, k_hdr_bits)?;
            prev_k = Some(kc);
            read_last_axis_slice_into(reader, vals, valid, last_len, outer, c, kc, eff_width, use_rice)?;
        }
        c += 1;
    }
    proof { reveal_with_fuel(decode_last_axis_all_spec, 2); }
    Ok(())
}

fn check_first_slice_has_valid(valid: &[bool], base: usize, inner: usize) -> (b: bool)
    requires
        base + inner <= valid@.len(),
    ensures
        b == slice_first_has_valid_spec(valid@, base as int, inner as int, 0),
{
    let vlen = valid.len();
    let mut i: usize = 0;
    while i < inner
        invariant
            0 <= i <= inner,
            vlen == valid@.len(),
            base + inner <= vlen,
            slice_first_has_valid_spec(valid@, base as int, inner as int, 0)
                == slice_first_has_valid_spec(valid@, base as int, inner as int, i as int),
        decreases inner - i,
    {
        if valid[base + i] {
            return true;
        }
        i += 1;
    }
    false
}

fn read_first_axis_slice_into(
    reader: &mut BitReader<'_>,
    vals: &mut Vec<i64>,
    valid: &[bool],
    base: usize,
    inner: usize,
    kc: u32,
    eff_width: u32,
    use_rice: bool,
) -> (res: Result<(), LpcodecError>)
    requires
        old(reader).wf(),
        old(vals)@.len() == valid@.len(),
        base + inner <= valid@.len(),
        1 <= eff_width <= 64,
        kc < eff_width,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        final(vals)@.len() == valid@.len(),
        match res {
            Ok(()) => {
                decode_first_axis_slice_into_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    old(vals)@,
                    valid@,
                    base as int,
                    inner as int,
                    kc,
                    eff_width,
                    use_rice,
                    0,
                ) == Some((final(vals)@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_first_axis_slice_into_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    old(vals)@,
                    valid@,
                    base as int,
                    inner as int,
                    kc,
                    eff_width,
                    use_rice,
                    0,
                ).is_none()
            }
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    let vlen = valid.len();
    if check_slice_all_true(valid, base, inner) {
        let mut i: usize = 0;
        if use_rice {
            while i < inner
                invariant
                    0 <= i <= inner,
                    vlen == valid@.len(),
                    base + inner <= vlen,
                    vals@.len() == vlen,
                    reader.wf(),
                    reader.data_spec() == old(reader).data_spec(),
                    bb == bytes_bits(old(reader).data_spec()),
                    1 <= eff_width <= 64,
                    kc < eff_width,
                    use_rice,
                    forall|j: int| base <= j < base + inner ==> #[trigger] valid@[j],
                    decode_first_axis_slice_into_spec(
                        bb, old(reader).pos() as int, old(vals)@, valid@, base as int, inner as int, kc, eff_width, use_rice, 0,
                    ) == decode_first_axis_slice_into_spec(
                        bb, reader.pos() as int, vals@, valid@, base as int, inner as int, kc, eff_width, use_rice, i as int,
                    ),
                decreases inner - i,
            {
                let idx = base + i;
                let ghost pre_pos = reader.pos() as int;
                let ghost pre_vals = vals@;
                proof { assert(valid@[idx as int]); }
                let v = read_rice_esc(reader, kc, eff_width)?;
                vals.set(idx, v);
                proof {
                    assert(idx as int == (base as int) + (i as int));
                    assert(vals@ =~= pre_vals.update(idx as int, v));
                    assert(decode_first_axis_slice_into_spec(
                        bb, pre_pos, pre_vals, valid@, base as int, inner as int, kc, eff_width, use_rice, i as int,
                    ) == decode_first_axis_slice_into_spec(
                        bb, reader.pos() as int, vals@, valid@, base as int, inner as int, kc, eff_width, use_rice, (i + 1) as int,
                    ));
                }
                i += 1;
            }
        } else {
            while i < inner
                invariant
                    0 <= i <= inner,
                    vlen == valid@.len(),
                    base + inner <= vlen,
                    vals@.len() == vlen,
                    reader.wf(),
                    reader.data_spec() == old(reader).data_spec(),
                    bb == bytes_bits(old(reader).data_spec()),
                    1 <= eff_width <= 64,
                    kc < eff_width,
                    !use_rice,
                    forall|j: int| base <= j < base + inner ==> #[trigger] valid@[j],
                    decode_first_axis_slice_into_spec(
                        bb, old(reader).pos() as int, old(vals)@, valid@, base as int, inner as int, kc, eff_width, use_rice, 0,
                    ) == decode_first_axis_slice_into_spec(
                        bb, reader.pos() as int, vals@, valid@, base as int, inner as int, kc, eff_width, use_rice, i as int,
                    ),
                decreases inner - i,
            {
                let idx = base + i;
                let ghost pre_pos = reader.pos() as int;
                let ghost pre_vals = vals@;
                proof { assert(valid@[idx as int]); }
                let v = read_signed_subexp(reader, kc, eff_width)?;
                vals.set(idx, v);
                proof {
                    assert(idx as int == (base as int) + (i as int));
                    assert(vals@ =~= pre_vals.update(idx as int, v));
                    assert(decode_first_axis_slice_into_spec(
                        bb, pre_pos, pre_vals, valid@, base as int, inner as int, kc, eff_width, use_rice, i as int,
                    ) == decode_first_axis_slice_into_spec(
                        bb, reader.pos() as int, vals@, valid@, base as int, inner as int, kc, eff_width, use_rice, (i + 1) as int,
                    ));
                }
                i += 1;
            }
        }
        return Ok(());
    }
    let mut i: usize = 0;
    if use_rice {
        while i < inner
            invariant
                0 <= i <= inner,
                vlen == valid@.len(),
                base + inner <= vlen,
                vals@.len() == vlen,
                reader.wf(),
                reader.data_spec() == old(reader).data_spec(),
                bb == bytes_bits(old(reader).data_spec()),
                1 <= eff_width <= 64,
                kc < eff_width,
                use_rice,
                decode_first_axis_slice_into_spec(
                    bb, old(reader).pos() as int, old(vals)@, valid@, base as int, inner as int, kc, eff_width, use_rice, 0,
                ) == decode_first_axis_slice_into_spec(
                    bb, reader.pos() as int, vals@, valid@, base as int, inner as int, kc, eff_width, use_rice, i as int,
                ),
            decreases inner - i,
        {
            let idx = base + i;
            let ghost pre_pos = reader.pos() as int;
            let ghost pre_vals = vals@;
            if valid[idx] {
                let v = read_rice_esc(reader, kc, eff_width)?;
                vals.set(idx, v);
                proof {
                    assert(idx as int == (base as int) + (i as int));
                    assert(vals@ =~= pre_vals.update(idx as int, v));
                    assert(decode_first_axis_slice_into_spec(
                        bb, pre_pos, pre_vals, valid@, base as int, inner as int, kc, eff_width, use_rice, i as int,
                    ) == decode_first_axis_slice_into_spec(
                        bb, reader.pos() as int, vals@, valid@, base as int, inner as int, kc, eff_width, use_rice, (i + 1) as int,
                    ));
                }
            }
            i += 1;
        }
    } else {
        while i < inner
            invariant
                0 <= i <= inner,
                vlen == valid@.len(),
                base + inner <= vlen,
                vals@.len() == vlen,
                reader.wf(),
                reader.data_spec() == old(reader).data_spec(),
                bb == bytes_bits(old(reader).data_spec()),
                1 <= eff_width <= 64,
                kc < eff_width,
                !use_rice,
                decode_first_axis_slice_into_spec(
                    bb, old(reader).pos() as int, old(vals)@, valid@, base as int, inner as int, kc, eff_width, use_rice, 0,
                ) == decode_first_axis_slice_into_spec(
                    bb, reader.pos() as int, vals@, valid@, base as int, inner as int, kc, eff_width, use_rice, i as int,
                ),
            decreases inner - i,
        {
            let idx = base + i;
            let ghost pre_pos = reader.pos() as int;
            let ghost pre_vals = vals@;
            if valid[idx] {
                let v = read_signed_subexp(reader, kc, eff_width)?;
                vals.set(idx, v);
                proof {
                    assert(idx as int == (base as int) + (i as int));
                    assert(vals@ =~= pre_vals.update(idx as int, v));
                    assert(decode_first_axis_slice_into_spec(
                        bb, pre_pos, pre_vals, valid@, base as int, inner as int, kc, eff_width, use_rice, i as int,
                    ) == decode_first_axis_slice_into_spec(
                        bb, reader.pos() as int, vals@, valid@, base as int, inner as int, kc, eff_width, use_rice, (i + 1) as int,
                    ));
                }
            }
            i += 1;
        }
    }
    Ok(())
}

fn read_first_axis_all_into(
    reader: &mut BitReader<'_>,
    vals: &mut Vec<i64>,
    valid: &[bool],
    first_len: usize,
    eff_width: u32,
    k_hdr_bits: u32,
    use_rice: bool,
) -> (res: Result<(), LpcodecError>)
    requires
        old(reader).wf(),
        old(vals)@.len() == valid@.len(),
        first_len >= 1,
        1 <= eff_width <= 64,
        k_hdr_bits <= 6,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        final(vals)@.len() == valid@.len(),
        match res {
            Ok(()) => {
                decode_first_axis_all_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    old(vals)@,
                    valid@,
                    first_len as int,
                    (valid@.len() as int) / (first_len as int),
                    None,
                    eff_width,
                    k_hdr_bits,
                    use_rice,
                    0,
                ) == Some((final(vals)@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_first_axis_all_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    old(vals)@,
                    valid@,
                    first_len as int,
                    (valid@.len() as int) / (first_len as int),
                    None,
                    eff_width,
                    k_hdr_bits,
                    use_rice,
                    0,
                ).is_none()
            }
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    let vlen = valid.len();
    let inner = vlen / first_len;
    let mut prev_k: Option<u32> = None;
    let mut s: usize = 0;
    while s < first_len
        invariant
            0 <= s <= first_len,
            first_len >= 1,
            vlen == valid@.len(),
            inner as nat == (vlen as nat) / (first_len as nat),
            inner as int == (vlen as int) / (first_len as int),
            vals@.len() == vlen,
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            1 <= eff_width <= 64,
            k_hdr_bits <= 6,
            decode_first_axis_all_spec(
                bb, old(reader).pos() as int, old(vals)@, valid@, first_len as int, inner as int, None, eff_width, k_hdr_bits, use_rice, 0,
            ) == decode_first_axis_all_spec(
                bb, reader.pos() as int, vals@, valid@, first_len as int, inner as int, prev_k, eff_width, k_hdr_bits, use_rice, s as int,
            ),
        decreases first_len - s,
    {
        proof {
            reveal_with_fuel(decode_first_axis_all_spec, 2);
            assert((s as nat) * (inner as nat) + (inner as nat) <= (vlen as nat)
                && ((s as int) * (inner as int)) >= 0) by (nonlinear_arith)
                requires s < first_len, inner as nat == (vlen as nat) / (first_len as nat), first_len >= 1;
        }
        let base = s * inner;
        let s_has_valid = check_first_slice_has_valid(valid, base, inner);
        if s_has_valid {
            let kc = read_slice_k_exec(reader, prev_k, eff_width, k_hdr_bits)?;
            prev_k = Some(kc);
            read_first_axis_slice_into(reader, vals, valid, base, inner, kc, eff_width, use_rice)?;
        }
        s += 1;
    }
    proof { reveal_with_fuel(decode_first_axis_all_spec, 2); }
    Ok(())
}

/// Verified per-layer residual reader: sound + complete against `decode_layer_residuals_spec`!
pub(crate) fn read_layer_residuals(
    reader: &mut BitReader<'_>,
    layer: &mut Layer,
    eff_shape: &[usize],
    eff_width: u32,
    k_hdr_bits: u32,
) -> (res: Result<(), LpcodecError>)
    requires
        old(reader).wf(),
        old(layer).vals@.len() == old(layer).valid@.len(),
        old(layer).vals@ =~= Seq::new(old(layer).valid@.len(), |_i: int| 0i64),
        old(layer).start_axis <= eff_shape@.len(),
        1 <= eff_width <= 64,
        k_hdr_bits <= 6,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        final(layer).valid@ == old(layer).valid@,
        final(layer).start_axis == old(layer).start_axis,
        final(layer).vals@.len() == old(layer).valid@.len(),
        match res {
            Ok(()) => {
                decode_layer_residuals_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    old(layer).valid@,
                    eff_shape@.subrange(old(layer).start_axis as int, eff_shape@.len() as int),
                    eff_width,
                    k_hdr_bits,
                ) == Some((final(layer).vals@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_layer_residuals_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    old(layer).valid@,
                    eff_shape@.subrange(old(layer).start_axis as int, eff_shape@.len() as int),
                    eff_width,
                    k_hdr_bits,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_layer_residuals_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let l_len = layer.valid.len();
    if !check_any_true(layer.valid.as_slice()) {
        return Ok(());
    }
    let layer_shape = &eff_shape[layer.start_axis..];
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
            return Ok(());
        }
        let nz_mask = decode_mask(reader, l_len, layer_shape)?;
        let k_nz_u64 = reader.read_bits(k_hdr_bits)?;
        if k_nz_u64 >= eff_width as u64 {
            return Err(LpcodecError::InvalidHeader("sparse layer k out of range"));
        }
        let k_nz = k_nz_u64 as u32;
        read_sparse_resids_into(
            reader,
            &mut layer.vals,
            layer.valid.as_slice(),
            nz_mask.as_slice(),
            k_nz,
            eff_width,
        )
    } else {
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
            SliceKMode::Single => {
                let k_u64 = reader.read_bits(k_hdr_bits)?;
                if k_u64 >= eff_width as u64 {
                    return Err(LpcodecError::InvalidHeader("layer k out of range"));
                }
                let k = k_u64 as u32;
                read_single_resids_into(
                    reader,
                    &mut layer.vals,
                    layer.valid.as_slice(),
                    k,
                    eff_width,
                    use_rice,
                )
            }
            SliceKMode::LastAxis => {
                read_last_axis_all_into(
                    reader,
                    &mut layer.vals,
                    layer.valid.as_slice(),
                    last_len,
                    eff_width,
                    k_hdr_bits,
                    use_rice,
                )
            }
            SliceKMode::FirstAxis => {
                read_first_axis_all_into(
                    reader,
                    &mut layer.vals,
                    layer.valid.as_slice(),
                    first_len,
                    eff_width,
                    k_hdr_bits,
                    use_rice,
                )
            }
        }
    }
}

// =========================================================================
// Verified `exec` Encoder: `write_layer_residuals`
// =========================================================================

fn check_all_valid_zero(vals: &[i64], valid: &[bool]) -> (b: bool)
    requires
        vals@.len() == valid@.len(),
    ensures
        b ==> forall|i: int| #![trigger vals@[i]] #![trigger valid@[i]]
            0 <= i < vals@.len() && valid@[i] ==> vals@[i] == 0i64,
{
    let n = vals.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == vals@.len(),
            valid@.len() == n,
            forall|j: int| #![trigger vals@[j]] #![trigger valid@[j]]
                0 <= j < i && valid@[j] ==> vals@[j] == 0i64,
        decreases n - i,
    {
        if valid[i] && vals[i] != 0 {
            return false;
        }
        i += 1;
    }
    true
}

fn write_slice_k_exec(writer: &mut BitWriter, prev_k: Option<u32>, kc: u32, k_hdr_bits: u32)
    requires
        old(writer).wf(),
        k_hdr_bits <= 6,
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + encode_slice_k_bits(prev_k, kc, k_hdr_bits),
{
    let k_delta_w: u32 = if k_hdr_bits + 1 < 2 { 2 } else { k_hdr_bits + 1 };
    let k_delta_param: u32 = if k_delta_w - 1 < 1 { k_delta_w - 1 } else { 1 };
    match prev_k {
        None => writer.write_bits(kc as u64, k_hdr_bits),
        Some(pk) => {
            let dk = (kc as i64) - (pk as i64);
            write_signed_subexp(writer, dk, k_delta_param, k_delta_w);
        }
    }
}

fn write_sparse_resids_exec(
    writer: &mut BitWriter,
    vals: &[i64],
    nz_mask: &[bool],
    k_nz: u32,
    eff_width: u32,
)
    requires
        old(writer).wf(),
        vals@.len() == nz_mask@.len(),
        1 <= eff_width <= 64,
        k_nz < eff_width,
        forall|j: int| #![trigger nz_mask@[j]] #![trigger vals@[j]]
            0 <= j < vals@.len() && nz_mask@[j] ==> in_signed_width(vals@[j], eff_width) && vals@[j] != 0,
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + encode_sparse_resids_bits(vals@, nz_mask@, k_nz, eff_width, 0),
{
    let ghost w0 = writer.bits();
    let n = vals.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == vals@.len(),
            nz_mask@.len() == n,
            writer.wf(),
            1 <= eff_width <= 64,
            k_nz < eff_width,
            forall|j: int| #![trigger nz_mask@[j]] #![trigger vals@[j]]
                0 <= j < n && nz_mask@[j] ==> in_signed_width(vals@[j], eff_width) && vals@[j] != 0,
            writer.bits() + encode_sparse_resids_bits(vals@, nz_mask@, k_nz, eff_width, i as int)
                =~= w0 + encode_sparse_resids_bits(vals@, nz_mask@, k_nz, eff_width, 0),
        decreases n - i,
    {
        proof { reveal(encode_sparse_resids_bits); }
        if nz_mask[i] {
            let v = vals[i];
            let enc_v = if v > 0 { v - 1 } else { v };
            write_signed_subexp(writer, enc_v, k_nz, eff_width);
        }
        i += 1;
    }
    proof { reveal(encode_sparse_resids_bits); }
}

fn write_single_resids_exec(
    writer: &mut BitWriter,
    vals: &[i64],
    valid: &[bool],
    k: u32,
    eff_width: u32,
    use_rice: bool,
)
    requires
        old(writer).wf(),
        vals@.len() == valid@.len(),
        1 <= eff_width <= 64,
        k < eff_width,
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + encode_single_resids_bits(vals@, valid@, k, eff_width, use_rice, 0),
{
    let ghost w0 = writer.bits();
    let n = vals.len();
    if let Some(k0) = find_all_true_suffix(valid) {
        proof {
            lemma_encode_single_skip_false(vals@, valid@, k, eff_width, use_rice, 0, k0 as int);
        }
        let mut i: usize = k0;
        if use_rice {
            while i < n
                invariant
                    k0 <= i <= n,
                    n == vals@.len(),
                    valid@.len() == n,
                    writer.wf(),
                    1 <= eff_width <= 64,
                    k < eff_width,
                    use_rice,
                    forall|j: int| k0 <= j < n ==> #[trigger] valid@[j],
                    writer.bits() + encode_single_resids_bits(vals@, valid@, k, eff_width, use_rice, i as int)
                        =~= w0 + encode_single_resids_bits(vals@, valid@, k, eff_width, use_rice, 0),
                decreases n - i,
            {
                proof {
                    reveal(encode_single_resids_bits);
                    assert(valid@[i as int]);
                }
                write_rice_esc(writer, vals[i], k, eff_width);
                i += 1;
            }
        } else {
            while i < n
                invariant
                    k0 <= i <= n,
                    n == vals@.len(),
                    valid@.len() == n,
                    writer.wf(),
                    1 <= eff_width <= 64,
                    k < eff_width,
                    !use_rice,
                    forall|j: int| k0 <= j < n ==> #[trigger] valid@[j],
                    writer.bits() + encode_single_resids_bits(vals@, valid@, k, eff_width, use_rice, i as int)
                        =~= w0 + encode_single_resids_bits(vals@, valid@, k, eff_width, use_rice, 0),
                decreases n - i,
            {
                proof {
                    reveal(encode_single_resids_bits);
                    assert(valid@[i as int]);
                }
                write_signed_subexp(writer, vals[i], k, eff_width);
                i += 1;
            }
        }
        proof { reveal(encode_single_resids_bits); }
        return;
    }
    let mut i: usize = 0;
    if use_rice {
        while i < n
            invariant
                0 <= i <= n,
                n == vals@.len(),
                valid@.len() == n,
                writer.wf(),
                1 <= eff_width <= 64,
                k < eff_width,
                use_rice,
                writer.bits() + encode_single_resids_bits(vals@, valid@, k, eff_width, use_rice, i as int)
                    =~= w0 + encode_single_resids_bits(vals@, valid@, k, eff_width, use_rice, 0),
            decreases n - i,
        {
            proof { reveal(encode_single_resids_bits); }
            if valid[i] {
                write_rice_esc(writer, vals[i], k, eff_width);
            }
            i += 1;
        }
    } else {
        while i < n
            invariant
                0 <= i <= n,
                n == vals@.len(),
                valid@.len() == n,
                writer.wf(),
                1 <= eff_width <= 64,
                k < eff_width,
                !use_rice,
                writer.bits() + encode_single_resids_bits(vals@, valid@, k, eff_width, use_rice, i as int)
                    =~= w0 + encode_single_resids_bits(vals@, valid@, k, eff_width, use_rice, 0),
            decreases n - i,
        {
            proof { reveal(encode_single_resids_bits); }
            if valid[i] {
                write_signed_subexp(writer, vals[i], k, eff_width);
            }
            i += 1;
        }
    }
    proof { reveal(encode_single_resids_bits); }
}

fn write_last_axis_slice_exec(
    writer: &mut BitWriter,
    vals: &[i64],
    valid: &[bool],
    last_len: usize,
    outer: usize,
    c: usize,
    kc: u32,
    eff_width: u32,
    use_rice: bool,
)
    requires
        old(writer).wf(),
        vals@.len() == valid@.len(),
        last_len >= 1,
        c < last_len,
        outer as nat == valid@.len() / (last_len as nat),
        1 <= eff_width <= 64,
        kc < eff_width,
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits()
            + encode_last_axis_slice_bits(vals@, valid@, last_len as int, outer as int, c as int, kc, eff_width, use_rice, 0),
{
    let ghost w0 = writer.bits();
    let vlen = valid.len();
    let mut o: usize = 0;
    if use_rice {
        while o < outer
            invariant
                0 <= o <= outer,
                last_len >= 1,
                c < last_len,
                vlen == valid@.len(),
                outer as nat == (vlen as nat) / (last_len as nat),
                vals@.len() == vlen,
                writer.wf(),
                1 <= eff_width <= 64,
                kc < eff_width,
                use_rice,
                writer.bits()
                    + encode_last_axis_slice_bits(vals@, valid@, last_len as int, outer as int, c as int, kc, eff_width, use_rice, o as int)
                    =~= w0
                        + encode_last_axis_slice_bits(vals@, valid@, last_len as int, outer as int, c as int, kc, eff_width, use_rice, 0),
            decreases outer - o,
        {
            proof {
                assert((o as nat) * (last_len as nat) + (c as nat) < (vlen as nat)
                    && (o as nat) * (last_len as nat) <= (vlen as nat)) by (nonlinear_arith)
                    requires o < outer, c < last_len, outer as nat == (vlen as nat) / (last_len as nat), last_len >= 1;
            }
            let idx = o * last_len + c;
            if valid[idx] {
                write_rice_esc(writer, vals[idx], kc, eff_width);
            }
            o += 1;
        }
    } else {
        while o < outer
            invariant
                0 <= o <= outer,
                last_len >= 1,
                c < last_len,
                vlen == valid@.len(),
                outer as nat == (vlen as nat) / (last_len as nat),
                vals@.len() == vlen,
                writer.wf(),
                1 <= eff_width <= 64,
                kc < eff_width,
                !use_rice,
                writer.bits()
                    + encode_last_axis_slice_bits(vals@, valid@, last_len as int, outer as int, c as int, kc, eff_width, use_rice, o as int)
                    =~= w0
                        + encode_last_axis_slice_bits(vals@, valid@, last_len as int, outer as int, c as int, kc, eff_width, use_rice, 0),
            decreases outer - o,
        {
            proof {
                assert((o as nat) * (last_len as nat) + (c as nat) < (vlen as nat)
                    && (o as nat) * (last_len as nat) <= (vlen as nat)) by (nonlinear_arith)
                    requires o < outer, c < last_len, outer as nat == (vlen as nat) / (last_len as nat), last_len >= 1;
            }
            let idx = o * last_len + c;
            if valid[idx] {
                write_signed_subexp(writer, vals[idx], kc, eff_width);
            }
            o += 1;
        }
    }
}

fn write_last_axis_all_exec(
    writer: &mut BitWriter,
    vals: &[i64],
    valid: &[bool],
    last_len: usize,
    ks: &[u32],
    eff_width: u32,
    k_hdr_bits: u32,
    use_rice: bool,
)
    requires
        old(writer).wf(),
        vals@.len() == valid@.len(),
        last_len >= 2,
        ks@.len() >= last_len,
        1 <= eff_width <= 64,
        k_hdr_bits <= 6,
        forall|col: int| #![trigger ks@[col]] 0 <= col < last_len ==> ks@[col] < eff_width,
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits()
            + encode_last_axis_all_bits(
                vals@,
                valid@,
                last_len as int,
                (valid@.len() as int) / (last_len as int),
                ks@,
                None,
                eff_width,
                k_hdr_bits,
                use_rice,
                0,
            ),
{
    let ghost w0 = writer.bits();
    let outer = valid.len() / last_len;
    let mut prev_k: Option<u32> = None;
    let mut c: usize = 0;
    while c < last_len
        invariant
            0 <= c <= last_len,
            last_len >= 2,
            ks@.len() >= last_len,
            outer as nat == valid@.len() / (last_len as nat),
            outer as int == (valid@.len() as int) / (last_len as int),
            vals@.len() == valid@.len(),
            writer.wf(),
            1 <= eff_width <= 64,
            k_hdr_bits <= 6,
            forall|col: int| #![trigger ks@[col]] 0 <= col < last_len ==> ks@[col] < eff_width,
            writer.bits()
                + encode_last_axis_all_bits(
                    vals@, valid@, last_len as int, outer as int, ks@, prev_k, eff_width, k_hdr_bits, use_rice, c as int,
                )
                =~= w0
                    + encode_last_axis_all_bits(
                        vals@, valid@, last_len as int, outer as int, ks@, None, eff_width, k_hdr_bits, use_rice, 0,
                    ),
        decreases last_len - c,
    {
        proof { reveal(encode_last_axis_all_bits); }
        if check_last_slice_has_valid(valid, last_len, outer, c) {
            let kc = ks[c];
            write_slice_k_exec(writer, prev_k, kc, k_hdr_bits);
            prev_k = Some(kc);
            write_last_axis_slice_exec(writer, vals, valid, last_len, outer, c, kc, eff_width, use_rice);
        }
        c += 1;
    }
    proof { reveal(encode_last_axis_all_bits); }
}

fn write_first_axis_slice_exec(
    writer: &mut BitWriter,
    vals: &[i64],
    valid: &[bool],
    base: usize,
    inner: usize,
    kc: u32,
    eff_width: u32,
    use_rice: bool,
)
    requires
        old(writer).wf(),
        vals@.len() == valid@.len(),
        base + inner <= valid@.len(),
        1 <= eff_width <= 64,
        kc < eff_width,
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits()
            + encode_first_axis_slice_bits(vals@, valid@, base as int, inner as int, kc, eff_width, use_rice, 0),
{
    let ghost w0 = writer.bits();
    let vlen = valid.len();
    if check_slice_all_true(valid, base, inner) {
        let mut i: usize = 0;
        if use_rice {
            while i < inner
                invariant
                    0 <= i <= inner,
                    vlen == valid@.len(),
                    base + inner <= vlen,
                    vals@.len() == vlen,
                    writer.wf(),
                    1 <= eff_width <= 64,
                    kc < eff_width,
                    use_rice,
                    forall|j: int| base <= j < base + inner ==> #[trigger] valid@[j],
                    writer.bits()
                        + encode_first_axis_slice_bits(vals@, valid@, base as int, inner as int, kc, eff_width, use_rice, i as int)
                        =~= w0
                            + encode_first_axis_slice_bits(vals@, valid@, base as int, inner as int, kc, eff_width, use_rice, 0),
                decreases inner - i,
            {
                let idx = base + i;
                proof { assert(valid@[idx as int]); }
                write_rice_esc(writer, vals[idx], kc, eff_width);
                i += 1;
            }
        } else {
            while i < inner
                invariant
                    0 <= i <= inner,
                    vlen == valid@.len(),
                    base + inner <= vlen,
                    vals@.len() == vlen,
                    writer.wf(),
                    1 <= eff_width <= 64,
                    kc < eff_width,
                    !use_rice,
                    forall|j: int| base <= j < base + inner ==> #[trigger] valid@[j],
                    writer.bits()
                        + encode_first_axis_slice_bits(vals@, valid@, base as int, inner as int, kc, eff_width, use_rice, i as int)
                        =~= w0
                            + encode_first_axis_slice_bits(vals@, valid@, base as int, inner as int, kc, eff_width, use_rice, 0),
                decreases inner - i,
            {
                let idx = base + i;
                proof { assert(valid@[idx as int]); }
                write_signed_subexp(writer, vals[idx], kc, eff_width);
                i += 1;
            }
        }
        return;
    }
    let mut i: usize = 0;
    if use_rice {
        while i < inner
            invariant
                0 <= i <= inner,
                vlen == valid@.len(),
                base + inner <= vlen,
                vals@.len() == vlen,
                writer.wf(),
                1 <= eff_width <= 64,
                kc < eff_width,
                use_rice,
                writer.bits()
                    + encode_first_axis_slice_bits(vals@, valid@, base as int, inner as int, kc, eff_width, use_rice, i as int)
                    =~= w0
                        + encode_first_axis_slice_bits(vals@, valid@, base as int, inner as int, kc, eff_width, use_rice, 0),
            decreases inner - i,
        {
            let idx = base + i;
            if valid[idx] {
                write_rice_esc(writer, vals[idx], kc, eff_width);
            }
            i += 1;
        }
    } else {
        while i < inner
            invariant
                0 <= i <= inner,
                vlen == valid@.len(),
                base + inner <= vlen,
                vals@.len() == vlen,
                writer.wf(),
                1 <= eff_width <= 64,
                kc < eff_width,
                !use_rice,
                writer.bits()
                    + encode_first_axis_slice_bits(vals@, valid@, base as int, inner as int, kc, eff_width, use_rice, i as int)
                    =~= w0
                        + encode_first_axis_slice_bits(vals@, valid@, base as int, inner as int, kc, eff_width, use_rice, 0),
            decreases inner - i,
        {
            let idx = base + i;
            if valid[idx] {
                write_signed_subexp(writer, vals[idx], kc, eff_width);
            }
            i += 1;
        }
    }
}

fn write_first_axis_all_exec(
    writer: &mut BitWriter,
    vals: &[i64],
    valid: &[bool],
    first_len: usize,
    ks: &[u32],
    eff_width: u32,
    k_hdr_bits: u32,
    use_rice: bool,
)
    requires
        old(writer).wf(),
        vals@.len() == valid@.len(),
        first_len >= 2,
        ks@.len() >= first_len,
        1 <= eff_width <= 64,
        k_hdr_bits <= 6,
        forall|sl: int| #![trigger ks@[sl]] 0 <= sl < first_len ==> ks@[sl] < eff_width,
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits()
            + encode_first_axis_all_bits(
                vals@,
                valid@,
                first_len as int,
                (valid@.len() as int) / (first_len as int),
                ks@,
                None,
                eff_width,
                k_hdr_bits,
                use_rice,
                0,
            ),
{
    let ghost w0 = writer.bits();
    let vlen = valid.len();
    let inner = vlen / first_len;
    let mut prev_k: Option<u32> = None;
    let mut s: usize = 0;
    while s < first_len
        invariant
            0 <= s <= first_len,
            first_len >= 2,
            ks@.len() >= first_len,
            vlen == valid@.len(),
            inner as nat == (vlen as nat) / (first_len as nat),
            inner as int == (vlen as int) / (first_len as int),
            vals@.len() == vlen,
            writer.wf(),
            1 <= eff_width <= 64,
            k_hdr_bits <= 6,
            forall|sl: int| #![trigger ks@[sl]] 0 <= sl < first_len ==> ks@[sl] < eff_width,
            writer.bits()
                + encode_first_axis_all_bits(
                    vals@, valid@, first_len as int, inner as int, ks@, prev_k, eff_width, k_hdr_bits, use_rice, s as int,
                )
                =~= w0
                    + encode_first_axis_all_bits(
                        vals@, valid@, first_len as int, inner as int, ks@, None, eff_width, k_hdr_bits, use_rice, 0,
                    ),
        decreases first_len - s,
    {
        proof {
            reveal(encode_first_axis_all_bits);
            assert((s as nat) * (inner as nat) + (inner as nat) <= (vlen as nat)
                && ((s as int) * (inner as int)) >= 0) by (nonlinear_arith)
                requires s < first_len, inner as nat == (vlen as nat) / (first_len as nat), first_len >= 2;
        }
        let base = s * inner;
        if check_first_slice_has_valid(valid, base, inner) {
            let kc = ks[s];
            write_slice_k_exec(writer, prev_k, kc, k_hdr_bits);
            prev_k = Some(kc);
            write_first_axis_slice_exec(writer, vals, valid, base, inner, kc, eff_width, use_rice);
        }
        s += 1;
    }
    proof { reveal(encode_first_axis_all_bits); }
}

fn sanitize_ks_vec(ks: &[u32], needed: usize, eff_width: u32) -> (out: Vec<u32>)
    requires
        1 <= eff_width <= 64,
    ensures
        out@.len() == needed,
        forall|i: int| #![trigger out@[i]] 0 <= i < needed ==> out@[i] < eff_width,
{
    let mut out: Vec<u32> = Vec::with_capacity(needed);
    let mut i: usize = 0;
    while i < needed
        invariant
            0 <= i <= needed,
            1 <= eff_width <= 64,
            out@.len() == i,
            forall|j: int| #![trigger out@[j]] 0 <= j < i ==> out@[j] < eff_width,
        decreases needed - i,
    {
        let raw_k = if i < ks.len() { ks[i] } else { 0u32 };
        let clean_k = if raw_k < eff_width { raw_k } else { eff_width - 1 };
        out.push(clean_k);
        i += 1;
    }
    out
}

proof fn lemma_prove_layer_cw_empty(
    cw: Seq<nat>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    lshape: Seq<usize>,
    eff_width: u32,
    k_hdr_bits: u32,
)
    requires
        vals.len() == valid.len(),
        cw.len() == 0,
        !has_any_true_spec(valid, 0),
    ensures
        layer_cw_ok(cw, vals, valid, lshape, eff_width, k_hdr_bits),
{
    reveal(layer_cw_ok);
    reveal(decode_layer_residuals_spec);
    assert forall|i: int| 0 <= i < vals.len() implies !valid[i] by {
        lemma_no_first_valid_means_false_flat(valid, 0, i);
    };
    assert(masked_layer_vals_spec(vals, valid) =~= Seq::new(vals.len(), |_i: int| 0i64));
}

proof fn lemma_prove_layer_cw_all_zero(
    cw: Seq<nat>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    lshape: Seq<usize>,
    eff_width: u32,
    k_hdr_bits: u32,
)
    requires
        vals.len() == valid.len(),
        has_any_true_spec(valid, 0),
        cw =~= seq![1nat, 1nat],
        forall|i: int| #![trigger vals[i]] #![trigger valid[i]]
            0 <= i < vals.len() && valid[i] ==> vals[i] == 0i64,
    ensures
        layer_cw_ok(cw, vals, valid, lshape, eff_width, k_hdr_bits),
{
    reveal(layer_cw_ok);
    reveal(decode_layer_residuals_spec);
    assert(masked_layer_vals_spec(vals, valid) =~= Seq::new(vals.len(), |_i: int| 0i64));
    assert forall|bb: Seq<nat>, p: int|
        #![trigger decode_layer_residuals_spec(bb, p, valid, lshape, eff_width, k_hdr_bits)]
        is_bits(bb) && 0 <= p && p + cw.len() <= bb.len() && bb.subrange(p, p + cw.len()) =~= cw
    implies decode_layer_residuals_spec(bb, p, valid, lshape, eff_width, k_hdr_bits)
        == Some((masked_layer_vals_spec(vals, valid), p + cw.len()))
    by {
        assert(bb[p] == cw[0] && bb[p + 1] == cw[1]);
    };
}

#[cfg_attr(verus_only, verifier::rlimit(40))]
proof fn lemma_layer_sparse_at(
    bb: Seq<nat>,
    p: int,
    cw: Seq<nat>,
    cw_mask: Seq<nat>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    nz_mask: Seq<bool>,
    lshape: Seq<usize>,
    k_nz: u32,
    eff_width: u32,
    k_hdr_bits: u32,
)
    requires
        is_bits(bb),
        0 <= p,
        p + cw.len() <= bb.len(),
        bb.subrange(p, p + cw.len()) =~= cw,
        vals.len() == valid.len(),
        nz_mask.len() == vals.len(),
        has_any_true_spec(valid, 0),
        1 <= eff_width <= 64,
        k_nz < eff_width,
        k_hdr_bits <= 6,
        (eff_width as nat) <= vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
        mask_cw_ok(cw_mask, nz_mask, lshape),
        forall|j: int| #![trigger nz_mask[j]] 0 <= j < vals.len() ==> nz_mask[j] == (valid[j] && vals[j] != 0),
        forall|j: int| #![trigger vals[j]] 0 <= j < vals.len() && valid[j] ==> in_signed_width(vals[j], eff_width),
        cw =~= seq![1nat, 0nat]
            + cw_mask
            + bits_of(k_nz as nat, k_hdr_bits as nat)
            + encode_sparse_resids_bits(vals, nz_mask, k_nz, eff_width, 0),
    ensures
        decode_layer_residuals_spec(bb, p, valid, lshape, eff_width, k_hdr_bits)
            == Some((masked_layer_vals_spec(vals, valid), p + cw.len())),
{
    reveal(decode_layer_residuals_spec);
    let cw_k = bits_of(k_nz as nat, k_hdr_bits as nat);
    let cw_body = encode_sparse_resids_bits(vals, nz_mask, k_nz, eff_width, 0);
    lemma_bits_of(k_nz as nat, k_hdr_bits as nat);
    vstd::arithmetic::div_mod::lemma_small_mod(k_nz as nat, vstd::arithmetic::power2::pow2(k_hdr_bits as nat));
    let zeros = Seq::new(vals.len(), |_i: int| 0i64);
    assert(bb[p] == cw[0] && bb[p + 1] == cw[1]);
    let pm = p + 2;
    assert(cw.subrange(2, 2 + cw_mask.len() as int) =~= cw_mask);
    assert(bb.subrange(pm, pm + cw_mask.len()) =~= cw_mask);
    lemma_mask_cw_decode(bb, pm, cw_mask, nz_mask, lshape);
    let pk = pm + cw_mask.len();
    assert(cw.subrange(2 + cw_mask.len() as int, 2 + cw_mask.len() as int + cw_k.len() as int) =~= cw_k);
    assert(bb.subrange(pk, pk + cw_k.len()) =~= cw_k);
    lemma_wbits_bits_of(bb, pk, k_nz as u64, k_hdr_bits as nat);
    let pb = pk + cw_k.len();
    assert(cw.subrange(2 + cw_mask.len() as int + cw_k.len() as int, cw.len() as int) =~= cw_body);
    assert(bb.subrange(pb, pb + cw_body.len()) =~= cw_body);
    lemma_sparse_into_roundtrip(bb, pb, zeros, vals, valid, nz_mask, k_nz, eff_width, 0);
}

proof fn lemma_prove_layer_cw_sparse(
    cw: Seq<nat>,
    cw_mask: Seq<nat>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    nz_mask: Seq<bool>,
    lshape: Seq<usize>,
    k_nz: u32,
    eff_width: u32,
    k_hdr_bits: u32,
)
    requires
        vals.len() == valid.len(),
        nz_mask.len() == vals.len(),
        has_any_true_spec(valid, 0),
        1 <= eff_width <= 64,
        k_nz < eff_width,
        k_hdr_bits <= 6,
        (eff_width as nat) <= vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
        mask_cw_ok(cw_mask, nz_mask, lshape),
        forall|j: int| #![trigger nz_mask[j]] 0 <= j < vals.len() ==> nz_mask[j] == (valid[j] && vals[j] != 0),
        forall|j: int| #![trigger vals[j]] 0 <= j < vals.len() && valid[j] ==> in_signed_width(vals[j], eff_width),
        cw =~= seq![1nat, 0nat]
            + cw_mask
            + bits_of(k_nz as nat, k_hdr_bits as nat)
            + encode_sparse_resids_bits(vals, nz_mask, k_nz, eff_width, 0),
    ensures
        layer_cw_ok(cw, vals, valid, lshape, eff_width, k_hdr_bits),
{
    reveal(layer_cw_ok);
    assert forall|bb: Seq<nat>, p: int|
        #![trigger decode_layer_residuals_spec(bb, p, valid, lshape, eff_width, k_hdr_bits)]
        is_bits(bb) && 0 <= p && p + cw.len() <= bb.len() && bb.subrange(p, p + cw.len()) =~= cw
    implies decode_layer_residuals_spec(bb, p, valid, lshape, eff_width, k_hdr_bits)
        == Some((masked_layer_vals_spec(vals, valid), p + cw.len()))
    by {
        lemma_layer_sparse_at(bb, p, cw, cw_mask, vals, valid, nz_mask, lshape, k_nz, eff_width, k_hdr_bits);
    };
}

#[cfg_attr(verus_only, verifier::rlimit(40))]
proof fn lemma_layer_single_at(
    bb: Seq<nat>,
    p: int,
    cw: Seq<nat>,
    cw_hdr: Seq<nat>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    lshape: Seq<usize>,
    k: u32,
    eff_width: u32,
    k_hdr_bits: u32,
    use_rice: bool,
)
    requires
        is_bits(bb),
        0 <= p,
        p + cw.len() <= bb.len(),
        bb.subrange(p, p + cw.len()) =~= cw,
        vals.len() == valid.len(),
        has_any_true_spec(valid, 0),
        1 <= eff_width <= 64,
        k < eff_width,
        k_hdr_bits <= 6,
        (eff_width as nat) <= vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
        forall|j: int| #![trigger vals[j]] 0 <= j < vals.len() && valid[j] ==> in_signed_width(vals[j], eff_width),
        ({
            let first_len: usize = if lshape.len() > 0 { lshape[0] } else { 1 };
            let last_len: usize = if lshape.len() > 0 { lshape[lshape.len() - 1] } else { 1 };
            let can_last = last_len >= 2 && last_len <= MAX_PER_SLICE_K;
            let can_first = lshape.len() >= 2 && first_len >= 2 && first_len <= MAX_PER_SLICE_K;
            let rb: nat = if use_rice { 1nat } else { 0nat };
            cw_hdr =~= if can_last && can_first {
                seq![0nat, rb] + bits_of(0nat, 2)
            } else if can_last || can_first {
                seq![0nat, rb, 0nat]
            } else {
                seq![0nat, rb]
            }
        }),
        cw =~= cw_hdr + bits_of(k as nat, k_hdr_bits as nat) + encode_single_resids_bits(vals, valid, k, eff_width, use_rice, 0),
    ensures
        decode_layer_residuals_spec(bb, p, valid, lshape, eff_width, k_hdr_bits)
            == Some((masked_layer_vals_spec(vals, valid), p + cw.len())),
{
    reveal(decode_layer_residuals_spec);
    vstd::arithmetic::power2::lemma2_to64();
    let first_len: usize = if lshape.len() > 0 { lshape[0] } else { 1 };
    let last_len: usize = if lshape.len() > 0 { lshape[lshape.len() - 1] } else { 1 };
    let can_last = last_len >= 2 && last_len <= MAX_PER_SLICE_K;
    let can_first = lshape.len() >= 2 && first_len >= 2 && first_len <= MAX_PER_SLICE_K;
    let cw_k = bits_of(k as nat, k_hdr_bits as nat);
    let cw_body = encode_single_resids_bits(vals, valid, k, eff_width, use_rice, 0);
    lemma_bits_of(k as nat, k_hdr_bits as nat);
    lemma_bits_of(0nat, 2);
    vstd::arithmetic::div_mod::lemma_small_mod(k as nat, vstd::arithmetic::power2::pow2(k_hdr_bits as nat));
    let zeros = Seq::new(vals.len(), |_i: int| 0i64);
    assert(bb[p] == cw[0] && bb[p + 1] == cw[1]);
    if can_last && can_first {
        assert(cw.subrange(2, 4) =~= bits_of(0nat, 2));
        assert(bb.subrange(p + 2, p + 4) =~= bits_of(0nat, 2));
        lemma_wbits_bits_of(bb, p + 2, 0u64, 2);
        assert(wbits(bb, p + 2, 2) == 0);
    } else if can_last || can_first {
        assert(bb[p + 2] == cw[2]);
    }
    let pm = p + cw_hdr.len();
    assert(cw.subrange(cw_hdr.len() as int, (cw_hdr.len() + cw_k.len()) as int) =~= cw_k);
    assert(bb.subrange(pm, pm + cw_k.len()) =~= cw_k);
    lemma_wbits_bits_of(bb, pm, k as u64, k_hdr_bits as nat);
    let pb = pm + cw_k.len();
    assert(cw.subrange((cw_hdr.len() + cw_k.len()) as int, cw.len() as int) =~= cw_body);
    assert(bb.subrange(pb, pb + cw_body.len()) =~= cw_body);
    lemma_single_into_roundtrip(bb, pb, zeros, vals, valid, k, eff_width, use_rice, 0);
}

proof fn lemma_prove_layer_cw_single(
    cw: Seq<nat>,
    cw_hdr: Seq<nat>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    lshape: Seq<usize>,
    k: u32,
    eff_width: u32,
    k_hdr_bits: u32,
    use_rice: bool,
)
    requires
        vals.len() == valid.len(),
        has_any_true_spec(valid, 0),
        1 <= eff_width <= 64,
        k < eff_width,
        k_hdr_bits <= 6,
        (eff_width as nat) <= vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
        forall|j: int| #![trigger vals[j]] 0 <= j < vals.len() && valid[j] ==> in_signed_width(vals[j], eff_width),
        ({
            let first_len: usize = if lshape.len() > 0 { lshape[0] } else { 1 };
            let last_len: usize = if lshape.len() > 0 { lshape[lshape.len() - 1] } else { 1 };
            let can_last = last_len >= 2 && last_len <= MAX_PER_SLICE_K;
            let can_first = lshape.len() >= 2 && first_len >= 2 && first_len <= MAX_PER_SLICE_K;
            let rb: nat = if use_rice { 1nat } else { 0nat };
            cw_hdr =~= if can_last && can_first {
                seq![0nat, rb] + bits_of(0nat, 2)
            } else if can_last || can_first {
                seq![0nat, rb, 0nat]
            } else {
                seq![0nat, rb]
            }
        }),
        cw =~= cw_hdr + bits_of(k as nat, k_hdr_bits as nat) + encode_single_resids_bits(vals, valid, k, eff_width, use_rice, 0),
    ensures
        layer_cw_ok(cw, vals, valid, lshape, eff_width, k_hdr_bits),
{
    reveal(layer_cw_ok);
    assert forall|bb: Seq<nat>, p: int|
        #![trigger decode_layer_residuals_spec(bb, p, valid, lshape, eff_width, k_hdr_bits)]
        is_bits(bb) && 0 <= p && p + cw.len() <= bb.len() && bb.subrange(p, p + cw.len()) =~= cw
    implies decode_layer_residuals_spec(bb, p, valid, lshape, eff_width, k_hdr_bits)
        == Some((masked_layer_vals_spec(vals, valid), p + cw.len()))
    by {
        lemma_layer_single_at(bb, p, cw, cw_hdr, vals, valid, lshape, k, eff_width, k_hdr_bits, use_rice);
    };
}

#[cfg_attr(verus_only, verifier::rlimit(40))]
proof fn lemma_layer_last_at(
    bb: Seq<nat>,
    p: int,
    cw: Seq<nat>,
    cw_hdr: Seq<nat>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    lshape: Seq<usize>,
    last_len: usize,
    ks: Seq<u32>,
    eff_width: u32,
    k_hdr_bits: u32,
    use_rice: bool,
)
    requires
        is_bits(bb),
        0 <= p,
        p + cw.len() <= bb.len(),
        bb.subrange(p, p + cw.len()) =~= cw,
        vals.len() == valid.len(),
        has_any_true_spec(valid, 0),
        lshape.len() > 0,
        last_len == lshape[lshape.len() - 1],
        last_len >= 2 && last_len <= MAX_PER_SLICE_K,
        vals.len() % (last_len as nat) == 0,
        ks.len() >= last_len,
        1 <= eff_width <= 64,
        k_hdr_bits <= 6,
        (eff_width as nat) <= vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
        forall|col: int| #![trigger ks[col]] 0 <= col < last_len ==> ks[col] < eff_width,
        forall|j: int| #![trigger vals[j]] 0 <= j < vals.len() && valid[j] ==> in_signed_width(vals[j], eff_width),
        ({
            let first_len: usize = lshape[0];
            let can_first = lshape.len() >= 2 && first_len >= 2 && first_len <= MAX_PER_SLICE_K;
            let rb: nat = if use_rice { 1nat } else { 0nat };
            cw_hdr =~= if can_first {
                seq![0nat, rb] + bits_of(1nat, 2)
            } else {
                seq![0nat, rb, 1nat]
            }
        }),
        cw =~= cw_hdr + encode_last_axis_all_bits(
            vals, valid, last_len as int, (vals.len() as int) / (last_len as int), ks, None, eff_width, k_hdr_bits, use_rice, 0,
        ),
    ensures
        decode_layer_residuals_spec(bb, p, valid, lshape, eff_width, k_hdr_bits)
            == Some((masked_layer_vals_spec(vals, valid), p + cw.len())),
{
    reveal(decode_layer_residuals_spec);
    vstd::arithmetic::power2::lemma2_to64();
    let first_len: usize = lshape[0];
    let can_first = lshape.len() >= 2 && first_len >= 2 && first_len <= MAX_PER_SLICE_K;
    let outer_int = (vals.len() as int) / (last_len as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(vals.len() as int, last_len as int);
    assert(vals.len() as int == outer_int * (last_len as int)) by (nonlinear_arith)
        requires (vals.len() as int) == (last_len as int) * outer_int + ((vals.len() as int) % (last_len as int)),
                 vals.len() % (last_len as nat) == 0, last_len >= 2;
    let cw_body = encode_last_axis_all_bits(
        vals, valid, last_len as int, outer_int, ks, None, eff_width, k_hdr_bits, use_rice, 0,
    );
    lemma_bits_of(1nat, 2);
    let zeros = Seq::new(vals.len(), |_i: int| 0i64);
    assert(bb[p] == cw[0] && bb[p + 1] == cw[1]);
    if can_first {
        assert(cw.subrange(2, 4) =~= bits_of(1nat, 2));
        assert(bb.subrange(p + 2, p + 4) =~= bits_of(1nat, 2));
        lemma_wbits_bits_of(bb, p + 2, 1u64, 2);
        assert(wbits(bb, p + 2, 2) == 1);
    } else {
        assert(bb[p + 2] == cw[2]);
    }
    let pm = p + cw_hdr.len();
    assert(cw.subrange(cw_hdr.len() as int, cw.len() as int) =~= cw_body);
    assert(bb.subrange(pm, pm + cw_body.len()) =~= cw_body);
    assert forall|idx: int| #![trigger zeros[idx]] 0 <= idx < vals.len() implies (
        if col_of(idx, last_len as int) < 0 {
            zeros[idx] == (if valid[idx] { vals[idx] } else { 0i64 })
        } else {
            zeros[idx] == 0i64
        }
    ) by {
        lemma_row_col_props(idx, outer_int, last_len as int);
    };
    lemma_last_axis_all_roundtrip(
        bb, pm, zeros, vals, valid, last_len as int, outer_int, ks, None, eff_width, k_hdr_bits, use_rice, 0,
    );
}

proof fn lemma_prove_layer_cw_last(
    cw: Seq<nat>,
    cw_hdr: Seq<nat>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    lshape: Seq<usize>,
    last_len: usize,
    ks: Seq<u32>,
    eff_width: u32,
    k_hdr_bits: u32,
    use_rice: bool,
)
    requires
        vals.len() == valid.len(),
        has_any_true_spec(valid, 0),
        lshape.len() > 0,
        last_len == lshape[lshape.len() - 1],
        last_len >= 2 && last_len <= MAX_PER_SLICE_K,
        vals.len() % (last_len as nat) == 0,
        ks.len() >= last_len,
        1 <= eff_width <= 64,
        k_hdr_bits <= 6,
        (eff_width as nat) <= vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
        forall|col: int| #![trigger ks[col]] 0 <= col < last_len ==> ks[col] < eff_width,
        forall|j: int| #![trigger vals[j]] 0 <= j < vals.len() && valid[j] ==> in_signed_width(vals[j], eff_width),
        ({
            let first_len: usize = lshape[0];
            let can_first = lshape.len() >= 2 && first_len >= 2 && first_len <= MAX_PER_SLICE_K;
            let rb: nat = if use_rice { 1nat } else { 0nat };
            cw_hdr =~= if can_first {
                seq![0nat, rb] + bits_of(1nat, 2)
            } else {
                seq![0nat, rb, 1nat]
            }
        }),
        cw =~= cw_hdr + encode_last_axis_all_bits(
            vals, valid, last_len as int, (vals.len() as int) / (last_len as int), ks, None, eff_width, k_hdr_bits, use_rice, 0,
        ),
    ensures
        layer_cw_ok(cw, vals, valid, lshape, eff_width, k_hdr_bits),
{
    reveal(layer_cw_ok);
    assert forall|bb: Seq<nat>, p: int|
        #![trigger decode_layer_residuals_spec(bb, p, valid, lshape, eff_width, k_hdr_bits)]
        is_bits(bb) && 0 <= p && p + cw.len() <= bb.len() && bb.subrange(p, p + cw.len()) =~= cw
    implies decode_layer_residuals_spec(bb, p, valid, lshape, eff_width, k_hdr_bits)
        == Some((masked_layer_vals_spec(vals, valid), p + cw.len()))
    by {
        lemma_layer_last_at(bb, p, cw, cw_hdr, vals, valid, lshape, last_len, ks, eff_width, k_hdr_bits, use_rice);
    };
}

#[cfg_attr(verus_only, verifier::rlimit(40))]
proof fn lemma_layer_first_at(
    bb: Seq<nat>,
    p: int,
    cw: Seq<nat>,
    cw_hdr: Seq<nat>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    lshape: Seq<usize>,
    first_len: usize,
    ks: Seq<u32>,
    eff_width: u32,
    k_hdr_bits: u32,
    use_rice: bool,
)
    requires
        is_bits(bb),
        0 <= p,
        p + cw.len() <= bb.len(),
        bb.subrange(p, p + cw.len()) =~= cw,
        vals.len() == valid.len(),
        has_any_true_spec(valid, 0),
        lshape.len() >= 2,
        first_len == lshape[0],
        first_len >= 2 && first_len <= MAX_PER_SLICE_K,
        vals.len() % (first_len as nat) == 0,
        ks.len() >= first_len,
        1 <= eff_width <= 64,
        k_hdr_bits <= 6,
        (eff_width as nat) <= vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
        forall|sl: int| #![trigger ks[sl]] 0 <= sl < first_len ==> ks[sl] < eff_width,
        forall|j: int| #![trigger vals[j]] 0 <= j < vals.len() && valid[j] ==> in_signed_width(vals[j], eff_width),
        ({
            let last_len: usize = lshape[lshape.len() - 1];
            let can_last = last_len >= 2 && last_len <= MAX_PER_SLICE_K;
            let rb: nat = if use_rice { 1nat } else { 0nat };
            cw_hdr =~= if can_last {
                seq![0nat, rb] + bits_of(2nat, 2)
            } else {
                seq![0nat, rb, 1nat]
            }
        }),
        cw =~= cw_hdr + encode_first_axis_all_bits(
            vals, valid, first_len as int, (vals.len() as int) / (first_len as int), ks, None, eff_width, k_hdr_bits, use_rice, 0,
        ),
    ensures
        decode_layer_residuals_spec(bb, p, valid, lshape, eff_width, k_hdr_bits)
            == Some((masked_layer_vals_spec(vals, valid), p + cw.len())),
{
    reveal(decode_layer_residuals_spec);
    vstd::arithmetic::power2::lemma2_to64();
    let last_len: usize = lshape[lshape.len() - 1];
    let can_last = last_len >= 2 && last_len <= MAX_PER_SLICE_K;
    let inner_int = (vals.len() as int) / (first_len as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(vals.len() as int, first_len as int);
    assert(vals.len() as int == (first_len as int) * inner_int) by (nonlinear_arith)
        requires (vals.len() as int) == (first_len as int) * inner_int + ((vals.len() as int) % (first_len as int)),
                 vals.len() % (first_len as nat) == 0, first_len >= 2;
    let cw_body = encode_first_axis_all_bits(
        vals, valid, first_len as int, inner_int, ks, None, eff_width, k_hdr_bits, use_rice, 0,
    );
    lemma_bits_of(2nat, 2);
    let zeros = Seq::new(vals.len(), |_i: int| 0i64);
    assert(bb[p] == cw[0] && bb[p + 1] == cw[1]);
    if can_last {
        assert(cw.subrange(2, 4) =~= bits_of(2nat, 2));
        assert(bb.subrange(p + 2, p + 4) =~= bits_of(2nat, 2));
        lemma_wbits_bits_of(bb, p + 2, 2u64, 2);
        assert(wbits(bb, p + 2, 2) == 2);
    } else {
        assert(bb[p + 2] == cw[2]);
    }
    let pm = p + cw_hdr.len();
    assert(cw.subrange(cw_hdr.len() as int, cw.len() as int) =~= cw_body);
    assert(bb.subrange(pm, pm + cw_body.len()) =~= cw_body);
    lemma_first_axis_all_roundtrip(
        bb, pm, zeros, vals, valid, first_len as int, inner_int, ks, None, eff_width, k_hdr_bits, use_rice, 0,
    );
}

proof fn lemma_prove_layer_cw_first(
    cw: Seq<nat>,
    cw_hdr: Seq<nat>,
    vals: Seq<i64>,
    valid: Seq<bool>,
    lshape: Seq<usize>,
    first_len: usize,
    ks: Seq<u32>,
    eff_width: u32,
    k_hdr_bits: u32,
    use_rice: bool,
)
    requires
        vals.len() == valid.len(),
        has_any_true_spec(valid, 0),
        lshape.len() >= 2,
        first_len == lshape[0],
        first_len >= 2 && first_len <= MAX_PER_SLICE_K,
        vals.len() % (first_len as nat) == 0,
        ks.len() >= first_len,
        1 <= eff_width <= 64,
        k_hdr_bits <= 6,
        (eff_width as nat) <= vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
        forall|sl: int| #![trigger ks[sl]] 0 <= sl < first_len ==> ks[sl] < eff_width,
        forall|j: int| #![trigger vals[j]] 0 <= j < vals.len() && valid[j] ==> in_signed_width(vals[j], eff_width),
        ({
            let last_len: usize = lshape[lshape.len() - 1];
            let can_last = last_len >= 2 && last_len <= MAX_PER_SLICE_K;
            let rb: nat = if use_rice { 1nat } else { 0nat };
            cw_hdr =~= if can_last {
                seq![0nat, rb] + bits_of(2nat, 2)
            } else {
                seq![0nat, rb, 1nat]
            }
        }),
        cw =~= cw_hdr + encode_first_axis_all_bits(
            vals, valid, first_len as int, (vals.len() as int) / (first_len as int), ks, None, eff_width, k_hdr_bits, use_rice, 0,
        ),
    ensures
        layer_cw_ok(cw, vals, valid, lshape, eff_width, k_hdr_bits),
{
    reveal(layer_cw_ok);
    assert forall|bb: Seq<nat>, p: int|
        #![trigger decode_layer_residuals_spec(bb, p, valid, lshape, eff_width, k_hdr_bits)]
        is_bits(bb) && 0 <= p && p + cw.len() <= bb.len() && bb.subrange(p, p + cw.len()) =~= cw
    implies decode_layer_residuals_spec(bb, p, valid, lshape, eff_width, k_hdr_bits)
        == Some((masked_layer_vals_spec(vals, valid), p + cw.len()))
    by {
        lemma_layer_first_at(bb, p, cw, cw_hdr, vals, valid, lshape, first_len, ks, eff_width, k_hdr_bits, use_rice);
    };
}

/// Verified per-layer residual writer: validates/clamps any untrusted `LayerEntropyChoice`
/// and proves exact prefix-free round-trip (`layer_cw_ok`) through `decode_layer_residuals_spec`!
pub(crate) fn write_layer_residuals(
    writer: &mut BitWriter,
    layer: &Layer,
    eff_shape: &[usize],
    eff_width: u32,
    k_hdr_bits: u32,
    choice: LayerEntropyChoice,
)
    requires
        old(writer).wf(),
        layer.vals@.len() == layer.valid@.len(),
        layer.start_axis <= eff_shape@.len(),
        1 <= eff_width <= 64,
        k_hdr_bits <= 6,
        (eff_width as nat) <= vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
        forall|i: int| #![trigger layer.vals@[i]] #![trigger layer.valid@[i]]
            0 <= i < layer.vals@.len() && layer.valid@[i] ==> in_signed_width(layer.vals@[i], eff_width),
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        layer_cw_ok(
            final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int),
            layer.vals@,
            layer.valid@,
            eff_shape@.subrange(layer.start_axis as int, eff_shape@.len() as int),
            eff_width,
            k_hdr_bits,
        ),
{
    let ghost w0 = writer.bits();
    let l_len = layer.vals.len();
    let layer_shape = &eff_shape[layer.start_axis..];
    let ghost lshape_seq = eff_shape@.subrange(layer.start_axis as int, eff_shape@.len() as int);
    assert(layer_shape@ =~= lshape_seq);

    if !check_any_true(layer.valid.as_slice()) {
        let ghost cw = writer.bits().subrange(w0.len() as int, writer.bits().len() as int);
        proof {
            lemma_prove_layer_cw_empty(cw, layer.vals@, layer.valid@, lshape_seq, eff_width, k_hdr_bits);
        }
        return;
    }

    match choice {
        LayerEntropyChoice::AllZero => {
            if check_all_valid_zero(layer.vals.as_slice(), layer.valid.as_slice()) {
                writer.write_bit(true);
                writer.write_bit(true);
                let ghost cw = writer.bits().subrange(w0.len() as int, writer.bits().len() as int);
                proof {
                    assert(cw =~= seq![1nat, 1nat]);
                    lemma_prove_layer_cw_all_zero(cw, layer.vals@, layer.valid@, lshape_seq, eff_width, k_hdr_bits);
                }
                return;
            }
            write_layer_dense(writer, layer, layer_shape, eff_width, k_hdr_bits, false, SliceKMode::Single, &[]);
        }
        LayerEntropyChoice::Sparse { k_nz: raw_k_nz } => {
            let k_nz = if raw_k_nz < eff_width { raw_k_nz } else { eff_width - 1 };
            let mut nz_mask = make_bool_vec(l_len, false);
            let mut i: usize = 0;
            while i < l_len
                invariant
                    0 <= i <= l_len,
                    l_len == layer.vals@.len(),
                    layer.valid@.len() == l_len,
                    nz_mask@.len() == l_len,
                    forall|j: int| #![trigger nz_mask@[j]] 0 <= j < i ==> nz_mask@[j] == (layer.valid@[j] && layer.vals@[j] != 0),
                    forall|j: int| #![trigger nz_mask@[j]] i <= j < l_len ==> !nz_mask@[j],
                decreases l_len - i,
            {
                if layer.valid[i] && layer.vals[i] != 0 {
                    nz_mask.set(i, true);
                }
                i += 1;
            }
            writer.write_bit(true);
            writer.write_bit(false);
            let ghost w_pre_mask = writer.bits();
            encode_mask(writer, nz_mask.as_slice(), layer_shape);
            let ghost w_post_mask = writer.bits();
            let ghost cw_mask = w_post_mask.subrange(w_pre_mask.len() as int, w_post_mask.len() as int);
            writer.write_bits(k_nz as u64, k_hdr_bits);
            write_sparse_resids_exec(writer, layer.vals.as_slice(), nz_mask.as_slice(), k_nz, eff_width);

            let ghost cw = writer.bits().subrange(w0.len() as int, writer.bits().len() as int);
            proof {
                let cw_k = bits_of(k_nz as nat, k_hdr_bits as nat);
                let cw_body = encode_sparse_resids_bits(layer.vals@, nz_mask@, k_nz, eff_width, 0);
                assert(w_pre_mask =~= w0 + seq![1nat, 0nat]);
                assert(w_post_mask =~= w_pre_mask + cw_mask);
                assert(writer.bits() =~= w0 + (seq![1nat, 0nat] + cw_mask + cw_k + cw_body));
                assert(cw =~= seq![1nat, 0nat] + cw_mask + cw_k + cw_body);
                lemma_prove_layer_cw_sparse(
                    cw, cw_mask, layer.vals@, layer.valid@, nz_mask@, lshape_seq, k_nz, eff_width, k_hdr_bits,
                );
            }
        }
        LayerEntropyChoice::Dense { use_rice, slice_mode, ks } => {
            write_layer_dense(
                writer,
                layer,
                layer_shape,
                eff_width,
                k_hdr_bits,
                use_rice,
                slice_mode,
                ks.as_slice(),
            );
        }
    }
}

proof fn lemma_no_first_valid_means_false_flat(valid: Seq<bool>, i0: int, i: int)
    requires
        0 <= i0 <= i < valid.len(),
        !has_any_true_spec(valid, i0),
    ensures
        !valid[i],
    decreases i - i0,
{
    if i0 < i {
        lemma_no_first_valid_means_false_flat(valid, i0 + 1, i);
    }
}

#[cfg_attr(verus_only, verifier::rlimit(40))]
#[allow(clippy::too_many_arguments)]
fn write_layer_dense(
    writer: &mut BitWriter,
    layer: &Layer,
    layer_shape: &[usize],
    eff_width: u32,
    k_hdr_bits: u32,
    use_rice: bool,
    slice_mode: SliceKMode,
    ks: &[u32],
)
    requires
        old(writer).wf(),
        layer.vals@.len() == layer.valid@.len(),
        has_any_true_spec(layer.valid@, 0),
        1 <= eff_width <= 64,
        k_hdr_bits <= 6,
        (eff_width as nat) <= vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
        forall|i: int| #![trigger layer.vals@[i]] #![trigger layer.valid@[i]]
            0 <= i < layer.vals@.len() && layer.valid@[i] ==> in_signed_width(layer.vals@[i], eff_width),
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        layer_cw_ok(
            final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int),
            layer.vals@,
            layer.valid@,
            layer_shape@,
            eff_width,
            k_hdr_bits,
        ),
{
    let ghost w0 = writer.bits();
    let l_len = layer.vals.len();
    let first_len = if layer_shape.len() > 0 { layer_shape[0] } else { 1 };
    let last_len = if layer_shape.len() > 0 {
        layer_shape[layer_shape.len() - 1]
    } else {
        1
    };
    let can_last = last_len >= 2 && last_len <= MAX_PER_SLICE_K;
    let can_first = layer_shape.len() >= 2 && first_len >= 2 && first_len <= MAX_PER_SLICE_K;

    let eff_mode = match slice_mode {
        SliceKMode::LastAxis => {
            if can_last && l_len % last_len == 0 {
                SliceKMode::LastAxis
            } else {
                SliceKMode::Single
            }
        }
        SliceKMode::FirstAxis => {
            if can_first && l_len % first_len == 0 {
                SliceKMode::FirstAxis
            } else {
                SliceKMode::Single
            }
        }
        SliceKMode::Single => SliceKMode::Single,
    };

    writer.write_bit(false);
    writer.write_bit(use_rice);
    let ghost w_rb = writer.bits();

    if can_last && can_first {
        let code: u64 = match eff_mode {
            SliceKMode::Single => 0,
            SliceKMode::LastAxis => 1,
            SliceKMode::FirstAxis => 2,
        };
        writer.write_bits(code, 2);
    } else if can_last {
        writer.write_bit(matches!(eff_mode, SliceKMode::LastAxis));
    } else if can_first {
        writer.write_bit(matches!(eff_mode, SliceKMode::FirstAxis));
    }

    let ghost w_hdr = writer.bits();
    let ghost cw_hdr = w_hdr.subrange(w0.len() as int, w_hdr.len() as int);
    proof {
        let rb: nat = if use_rice { 1nat } else { 0nat };
        assert(w_rb =~= w0 + seq![0nat, rb]);
        assert(w_hdr =~= w0 + cw_hdr);
        if can_last && can_first {
            let code_nat: nat = match eff_mode {
                SliceKMode::Single => 0nat,
                SliceKMode::LastAxis => 1nat,
                SliceKMode::FirstAxis => 2nat,
            };
            assert(w_hdr =~= w0 + (seq![0nat, rb] + bits_of(code_nat, 2)));
            assert(cw_hdr =~= seq![0nat, rb] + bits_of(code_nat, 2));
        } else if can_last {
            let mb: nat = if matches!(eff_mode, SliceKMode::LastAxis) { 1nat } else { 0nat };
            assert(w_hdr =~= w0 + seq![0nat, rb, mb]);
            assert(cw_hdr =~= seq![0nat, rb, mb]);
        } else if can_first {
            let mb: nat = if matches!(eff_mode, SliceKMode::FirstAxis) { 1nat } else { 0nat };
            assert(w_hdr =~= w0 + seq![0nat, rb, mb]);
            assert(cw_hdr =~= seq![0nat, rb, mb]);
        } else {
            assert(cw_hdr =~= seq![0nat, rb]);
        }
    }

    match eff_mode {
        SliceKMode::Single => {
            let clean_ks = sanitize_ks_vec(ks, 1, eff_width);
            let k = clean_ks[0];
            writer.write_bits(k as u64, k_hdr_bits);
            write_single_resids_exec(writer, layer.vals.as_slice(), layer.valid.as_slice(), k, eff_width, use_rice);
            let ghost cw = writer.bits().subrange(w0.len() as int, writer.bits().len() as int);
            proof {
                let cw_k = bits_of(k as nat, k_hdr_bits as nat);
                let cw_body = encode_single_resids_bits(layer.vals@, layer.valid@, k, eff_width, use_rice, 0);
                assert(writer.bits() =~= w0 + (cw_hdr + cw_k + cw_body));
                assert(cw =~= cw_hdr + cw_k + cw_body);
                lemma_prove_layer_cw_single(
                    cw, cw_hdr, layer.vals@, layer.valid@, layer_shape@, k, eff_width, k_hdr_bits, use_rice,
                );
            }
        }
        SliceKMode::LastAxis => {
            let clean_ks = sanitize_ks_vec(ks, last_len, eff_width);
            write_last_axis_all_exec(
                writer,
                layer.vals.as_slice(),
                layer.valid.as_slice(),
                last_len,
                clean_ks.as_slice(),
                eff_width,
                k_hdr_bits,
                use_rice,
            );
            let ghost cw = writer.bits().subrange(w0.len() as int, writer.bits().len() as int);
            proof {
                let outer_int = (l_len as int) / (last_len as int);
                let cw_body = encode_last_axis_all_bits(
                    layer.vals@, layer.valid@, last_len as int, outer_int, clean_ks@, None, eff_width, k_hdr_bits, use_rice, 0,
                );
                assert(writer.bits() =~= w0 + (cw_hdr + cw_body));
                assert(cw =~= cw_hdr + cw_body);
                lemma_prove_layer_cw_last(
                    cw, cw_hdr, layer.vals@, layer.valid@, layer_shape@, last_len, clean_ks@, eff_width, k_hdr_bits, use_rice,
                );
            }
        }
        SliceKMode::FirstAxis => {
            let clean_ks = sanitize_ks_vec(ks, first_len, eff_width);
            write_first_axis_all_exec(
                writer,
                layer.vals.as_slice(),
                layer.valid.as_slice(),
                first_len,
                clean_ks.as_slice(),
                eff_width,
                k_hdr_bits,
                use_rice,
            );
            let ghost cw = writer.bits().subrange(w0.len() as int, writer.bits().len() as int);
            proof {
                let inner_int = (l_len as int) / (first_len as int);
                let cw_body = encode_first_axis_all_bits(
                    layer.vals@, layer.valid@, first_len as int, inner_int, clean_ks@, None, eff_width, k_hdr_bits, use_rice, 0,
                );
                assert(writer.bits() =~= w0 + (cw_hdr + cw_body));
                assert(cw =~= cw_hdr + cw_body);
                lemma_prove_layer_cw_first(
                    cw, cw_hdr, layer.vals@, layer.valid@, layer_shape@, first_len, clean_ks@, eff_width, k_hdr_bits, use_rice,
                );
            }
        }
    }
}

/// Verified helper: check that `k_header_bits(eff_width, 0)` always satisfies `eff_width <= pow2(k_hdr_bits)`.
pub proof fn lemma_k_hdr_bits_covers(eff_width: u32, k_hdr_bits: u32)
    requires
        1 <= eff_width <= 64,
        k_hdr_bits == (if eff_width <= 1 { 0u32 } else { crate::subexp::unsigned_bit_depth_spec((eff_width - 1) as u64) }),
    ensures
        k_hdr_bits <= 6,
        (eff_width as nat) <= vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
{
    vstd::arithmetic::power2::lemma2_to64();
    if eff_width == 1 {
        assert(k_hdr_bits == 0);
    } else {
        crate::subexp::lemma_unsigned_bit_depth_bounds((eff_width - 1) as u64);
        assert(((eff_width - 1) as nat) < vstd::arithmetic::power2::pow2(k_hdr_bits as nat));
        if k_hdr_bits > 6 {
            vstd::arithmetic::power2::lemma_pow2_strictly_increases(6, (k_hdr_bits - 1) as nat);
            assert(false);
        }
    }
}

} // verus!
