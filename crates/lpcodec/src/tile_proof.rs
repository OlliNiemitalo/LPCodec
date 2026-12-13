//! Formally verified ND sub-chunk tile extraction, scattering, and global-to-tile partition
//! bijection for `LPCodec1` (Link 2).

use crate::dtype::{Dtype, read_raw_element, write_raw_element};
#[cfg(verus_only)]
use crate::dtype::{le_bytes_to_u64_spec, shape_prod_spec};
use crate::error::LpcodecError;
#[cfg(verus_only)]
use crate::framing_proof::{lemma_le_bytes_frame, lemma_tile_coord_disjoint, lemma_tile_coord_partition};
#[cfg(verus_only)]
use crate::order::{
    coord_at, dot_from, lemma_coord_at_row_col, lemma_dot_from_add, lemma_dot_from_term_le,
    lemma_dot_from_update, lemma_dot_from_zeros, lemma_mixed_radix_decode,
    lemma_mixed_radix_reconstruct, lemma_odometer_next, lemma_odometer_next_row,
    lemma_odometer_tail_max, lemma_shape_prod_eq_suffix_prod, lemma_suffix_prod_mono_pointwise,
    lemma_suffix_prod_pos, shape_suffix_prod,
};
use vstd::prelude::*;

verus! {

/// Deterministic clamped sub-chunk shape `sc[d].max(1).min(full[d])` for non-empty `full`.
pub open spec fn clamped_sc_spec(full_shape: Seq<usize>, sc_shape: Seq<usize>) -> Seq<usize> {
    Seq::new(full_shape.len(), |d: int| {
        let f = full_shape[d];
        let s0 = sc_shape[d];
        let s1 = if s0 < 1 { 1usize } else { s0 };
        if s1 > f { f } else { s1 }
    })
}

/// Deterministic grid dimensions `(full[d] - 1) / clamped_sc[d] + 1` for non-empty `full`.
pub open spec fn grid_dims_spec(full_shape: Seq<usize>, sc_shape: Seq<usize>) -> Seq<usize> {
    let csc = clamped_sc_spec(full_shape, sc_shape);
    Seq::new(full_shape.len(), |d: int| (((full_shape[d] - 1) as nat) / (csc[d] as nat) + 1) as usize)
}

/// Global ND coordinate of local tile index `k` (`0 <= k < prod(sc_shape)`).
pub open spec fn tile_global_coord(origin: Seq<usize>, sc_shape: Seq<usize>, k: nat) -> Seq<nat> {
    Seq::new(sc_shape.len(), |d: int| (origin[d] as nat) + coord_at(k, sc_shape, d))
}

/// Global row-major flat index of local tile index `k` inside `full_shape`.
pub open spec fn tile_global_idx(
    full_shape: Seq<usize>,
    origin: Seq<usize>,
    sc_shape: Seq<usize>,
    k: nat,
) -> nat {
    let gc = tile_global_coord(origin, sc_shape, k);
    let strides = Seq::new(full_shape.len(), |d: int| shape_suffix_prod(full_shape, d + 1));
    dot_from(gc, strides, 0)
}

/// Whether global flat index `g` lies inside the tile box `[origin, origin + sc_shape)`.
#[verifier::opaque]
pub open spec fn in_tile_box(
    full_shape: Seq<usize>,
    origin: Seq<usize>,
    sc_shape: Seq<usize>,
    g: nat,
) -> bool {
    forall|d: int| 0 <= d < full_shape.len() ==>
        (origin[d] as nat) <= #[trigger] coord_at(g, full_shape, d)
        && coord_at(g, full_shape, d) < (origin[d] as nat) + (sc_shape[d] as nat)
}

/// Well-formedness of tile `(origin, sc_shape)` inside `full_shape` with strides `full_strides`.
#[verifier::opaque]
pub open spec fn tile_valid_spec(
    full_shape: Seq<usize>,
    full_strides: Seq<usize>,
    origin: Seq<usize>,
    sc_shape: Seq<usize>,
    total_elems: usize,
) -> bool {
    let ndim = full_shape.len();
    full_strides.len() == ndim
        && origin.len() == ndim
        && sc_shape.len() == ndim
        && total_elems as nat == shape_suffix_prod(full_shape, 0)
        && (forall|d: int| #![trigger full_strides[d]] #![trigger shape_suffix_prod(full_shape, d + 1)]
            0 <= d < ndim ==> full_strides[d] as nat == shape_suffix_prod(full_shape, d + 1))
        && (forall|d: int| #![trigger sc_shape[d]] #![trigger origin[d]] #![trigger full_shape[d]]
            0 <= d < ndim ==> sc_shape[d] >= 1 && (origin[d] as nat) + (sc_shape[d] as nat) <= (full_shape[d] as nat))
}

pub proof fn lemma_establish_tile_valid(
    full_shape: Seq<usize>,
    full_strides: Seq<usize>,
    origin: Seq<usize>,
    sc_shape: Seq<usize>,
    total_elems: usize,
)
    requires
        full_strides.len() == full_shape.len(),
        origin.len() == full_shape.len(),
        sc_shape.len() == full_shape.len(),
        total_elems as nat == shape_suffix_prod(full_shape, 0),
        forall|d: int| 0 <= d < full_shape.len() ==> #[trigger] full_strides[d] as nat == shape_suffix_prod(full_shape, d + 1),
        forall|d: int| 0 <= d < full_shape.len() ==> #[trigger] sc_shape[d] >= 1 && (origin[d] as nat) + (sc_shape[d] as nat) <= (full_shape[d] as nat),
    ensures
        tile_valid_spec(full_shape, full_strides, origin, sc_shape, total_elems),
{
    reveal(tile_valid_spec);
}

pub proof fn lemma_tile_global_idx_props(
    full_shape: Seq<usize>,
    origin: Seq<usize>,
    sc_shape: Seq<usize>,
    k: nat,
)
    requires
        origin.len() == full_shape.len(),
        sc_shape.len() == full_shape.len(),
        forall|d: int| 0 <= d < full_shape.len() ==> #[trigger] sc_shape[d] >= 1
            && (origin[d] as nat) + (sc_shape[d] as nat) <= (full_shape[d] as nat),
        k < shape_suffix_prod(sc_shape, 0),
    ensures
        tile_global_idx(full_shape, origin, sc_shape, k) < shape_suffix_prod(full_shape, 0),
        forall|d: int| 0 <= d < full_shape.len() ==>
            #[trigger] coord_at(tile_global_idx(full_shape, origin, sc_shape, k), full_shape, d)
                == (origin[d] as nat) + coord_at(k, sc_shape, d),
        in_tile_box(full_shape, origin, sc_shape, tile_global_idx(full_shape, origin, sc_shape, k)),
{
    reveal(in_tile_box);
    let ndim = full_shape.len();
    let gc = tile_global_coord(origin, sc_shape, k);
    assert forall|d: int| 0 <= d < ndim implies full_shape[d] >= 1 && gc[d] < full_shape[d] by {
        assert(sc_shape[d] >= 1);
        lemma_suffix_prod_pos(sc_shape, d + 1);
        assert(coord_at(k, sc_shape, d) < sc_shape[d] as nat);
    };
    lemma_mixed_radix_decode(gc, full_shape, 0);
    let g = tile_global_idx(full_shape, origin, sc_shape, k);
    assert forall|d: int| 0 <= d < ndim implies
        (origin[d] as nat) <= #[trigger] coord_at(g, full_shape, d)
        && coord_at(g, full_shape, d) < (origin[d] as nat) + (sc_shape[d] as nat)
    by {
        assert(sc_shape[d] >= 1);
        lemma_suffix_prod_pos(sc_shape, d + 1);
        assert(coord_at(k, sc_shape, d) < sc_shape[d] as nat);
    };
}

pub proof fn lemma_tile_global_idx_injective(
    full_shape: Seq<usize>,
    origin: Seq<usize>,
    sc_shape: Seq<usize>,
    k1: nat,
    k2: nat,
)
    requires
        origin.len() == full_shape.len(),
        sc_shape.len() == full_shape.len(),
        forall|d: int| 0 <= d < full_shape.len() ==> #[trigger] sc_shape[d] >= 1
            && (origin[d] as nat) + (sc_shape[d] as nat) <= (full_shape[d] as nat),
        k1 < shape_suffix_prod(sc_shape, 0),
        k2 < shape_suffix_prod(sc_shape, 0),
        tile_global_idx(full_shape, origin, sc_shape, k1) == tile_global_idx(full_shape, origin, sc_shape, k2),
    ensures
        k1 == k2,
{
    let ndim = full_shape.len();
    let total_sc = shape_suffix_prod(sc_shape, 0);
    lemma_tile_global_idx_props(full_shape, origin, sc_shape, k1);
    lemma_tile_global_idx_props(full_shape, origin, sc_shape, k2);
    let g = tile_global_idx(full_shape, origin, sc_shape, k1);
    let c1 = Seq::new(ndim, |d: int| coord_at(k1, sc_shape, d));
    let c2 = Seq::new(ndim, |d: int| coord_at(k2, sc_shape, d));
    assert forall|d: int| 0 <= d < ndim implies c1[d] == c2[d] by {
        assert(coord_at(g, full_shape, d) == (origin[d] as nat) + c1[d]);
        assert(coord_at(g, full_shape, d) == (origin[d] as nat) + c2[d]);
    };
    assert(c1 =~= c2);
    lemma_mixed_radix_reconstruct(k1, sc_shape, 0);
    lemma_mixed_radix_reconstruct(k2, sc_shape, 0);
    vstd::arithmetic::div_mod::lemma_small_mod(k1, total_sc);
    vstd::arithmetic::div_mod::lemma_small_mod(k2, total_sc);
}

pub proof fn lemma_in_tile_box_has_local_idx(
    full_shape: Seq<usize>,
    origin: Seq<usize>,
    sc_shape: Seq<usize>,
    g: nat,
) -> (k: nat)
    requires
        origin.len() == full_shape.len(),
        sc_shape.len() == full_shape.len(),
        forall|d: int| 0 <= d < full_shape.len() ==> #[trigger] sc_shape[d] >= 1
            && (origin[d] as nat) + (sc_shape[d] as nat) <= (full_shape[d] as nat),
        g < shape_suffix_prod(full_shape, 0),
        in_tile_box(full_shape, origin, sc_shape, g),
    ensures
        k < shape_suffix_prod(sc_shape, 0),
        tile_global_idx(full_shape, origin, sc_shape, k) == g,
{
    reveal(in_tile_box);
    let ndim = full_shape.len();
    assert forall|d: int| 0 <= d < ndim implies full_shape[d] >= 1 by {
        assert(sc_shape[d] >= 1);
    };
    let lc = Seq::new(ndim, |d: int| (coord_at(g, full_shape, d) - (origin[d] as nat)) as nat);
    assert forall|d: int| 0 <= d < ndim implies sc_shape[d] >= 1 && lc[d] < sc_shape[d] by {
        assert((origin[d] as nat) <= coord_at(g, full_shape, d));
        assert(coord_at(g, full_shape, d) < (origin[d] as nat) + (sc_shape[d] as nat));
    };
    let sc_strides = Seq::new(ndim, |d: int| shape_suffix_prod(sc_shape, d + 1));
    let k = dot_from(lc, sc_strides, 0);
    lemma_mixed_radix_decode(lc, sc_shape, 0);
    let gc = tile_global_coord(origin, sc_shape, k);
    let g_coords = Seq::new(ndim, |d: int| coord_at(g, full_shape, d));
    assert forall|d: int| 0 <= d < ndim implies gc[d] == g_coords[d] by {
        assert(coord_at(k, sc_shape, d) == lc[d]);
        assert((origin[d] as nat) <= g_coords[d]);
    };
    assert(gc =~= g_coords);
    lemma_mixed_radix_reconstruct(g, full_shape, 0);
    vstd::arithmetic::div_mod::lemma_small_mod(g, shape_suffix_prod(full_shape, 0));
    k
}

proof fn lemma_origin_prefix_dot(
    origin: Seq<usize>,
    strides: Seq<nat>,
    d: int,
)
    requires
        origin.len() == strides.len(),
        0 <= d < origin.len(),
    ensures
        ({
            let o_cur = Seq::new(origin.len(), |i: int| if i < d { origin[i] as nat } else { 0nat });
            let o_next = Seq::new(origin.len(), |i: int| if i < d + 1 { origin[i] as nat } else { 0nat });
            dot_from(o_next, strides, 0) == dot_from(o_cur, strides, 0) + (origin[d] as nat) * strides[d]
        }),
{
    let o_cur = Seq::new(origin.len(), |i: int| if i < d { origin[i] as nat } else { 0nat });
    let o_next = Seq::new(origin.len(), |i: int| if i < d + 1 { origin[i] as nat } else { 0nat });
    assert(o_next =~= o_cur.update(d, origin[d] as nat));
    assert(o_cur[d] == 0nat);
    lemma_dot_from_update(o_cur, strides, 0, d, origin[d] as nat);
}

fn compute_origin_offset(
    full_shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
    total_elems: usize,
) -> (res: Result<usize, LpcodecError>)
    requires
        full_strides@.len() == full_shape@.len(),
        origin@.len() == full_shape@.len(),
        sc_shape@.len() == full_shape@.len(),
    ensures
        tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems) ==> res.is_ok(),
        match res {
            Ok(off) => {
                off as nat == dot_from(
                    Seq::new(origin@.len(), |d: int| origin@[d] as nat),
                    Seq::new(full_strides@.len(), |d: int| full_strides@[d] as nat),
                    0,
                )
            }
            Err(_) => true,
        },
{
    let ndim = full_shape.len();
    let ghost tv = tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems);
    let ghost strides_nat = Seq::new(ndim as nat, |d: int| full_strides@[d] as nat);
    proof {
        reveal(tile_valid_spec);
        lemma_dot_from_zeros(ndim as nat, strides_nat, 0);
        assert(Seq::new(ndim as nat, |i: int| if i < 0 { origin@[i] as nat } else { 0nat })
            =~= Seq::new(ndim as nat, |_i: int| 0nat));
    }
    let mut cur_off: usize = 0;
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            ndim == full_shape@.len(),
            origin@.len() == ndim,
            full_strides@.len() == ndim,
            sc_shape@.len() == ndim,
            strides_nat =~= Seq::new(ndim as nat, |i: int| full_strides@[i] as nat),
            tv == tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems),
            cur_off as nat == dot_from(
                Seq::new(ndim as nat, |i: int| if i < d as int { origin@[i] as nat } else { 0nat }),
                strides_nat,
                0,
            ),
        decreases ndim - d,
    {
        let o = origin[d];
        let s = full_strides[d];
        let prod = if o == 0 || s == 0 {
            0usize
        } else if o > usize::MAX / s {
            proof {
                reveal(tile_valid_spec);
                if tv {
                    let single_o = Seq::new(ndim as nat, |i: int| if i == d as int { o as nat } else { 0nat });
                    assert forall|i: int| 0 <= i < ndim implies full_shape@[i] >= 1 && single_o[i] < full_shape@[i] by {
                        let _ = sc_shape@[i];
                        let _ = origin@[i];
                        if i == d as int {
                            assert(single_o[i] == origin@[i] as nat);
                        } else {
                            assert(single_o[i] == 0nat);
                        }
                    };
                    lemma_mixed_radix_decode(single_o, full_shape@, 0);
                    let full_s = Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1));
                    assert(strides_nat =~= full_s);
                    lemma_dot_from_term_le(single_o, full_s, 0, d as int);
                    assert(single_o[d as int] == o as nat);
                    assert(full_s[d as int] == full_strides@[d as int] as nat);
                    assert((o as nat) * (s as nat) <= dot_from(single_o, full_s, 0));
                    assert(dot_from(single_o, full_s, 0) < total_elems as nat);
                    assert((o as nat) * (s as nat) > usize::MAX as nat) by (nonlinear_arith)
                        requires s > 0, o > usize::MAX / s;
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidConfig("tile origin overflow"));
        } else {
            proof {
                assert(o * s <= usize::MAX) by (nonlinear_arith)
                    requires s > 0, o <= usize::MAX / s;
            }
            o * s
        };
        proof {
            lemma_origin_prefix_dot(origin@, strides_nat, d as int);
            assert(prod as nat == (o as nat) * strides_nat[d as int]) by (nonlinear_arith)
                requires (o == 0 || s == 0) ==> prod == 0,
                         (o > 0 && s > 0) ==> prod == o * s,
                         strides_nat[d as int] == s as nat;
        }
        if cur_off > usize::MAX - prod {
            proof {
                reveal(tile_valid_spec);
                if tv {
                    let o_next = Seq::new(ndim as nat, |i: int| if i < (d + 1) as int { origin@[i] as nat } else { 0nat });
                    assert forall|i: int| 0 <= i < ndim implies full_shape@[i] >= 1 && o_next[i] < full_shape@[i] by {
                        let _ = sc_shape@[i];
                        let _ = origin@[i];
                        if i < (d + 1) as int {
                            assert(o_next[i] == origin@[i] as nat);
                        } else {
                            assert(o_next[i] == 0nat);
                        }
                    };
                    let full_s = Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1));
                    assert(strides_nat =~= full_s);
                    lemma_mixed_radix_decode(o_next, full_shape@, 0);
                    assert(dot_from(o_next, full_s, 0) < total_elems as nat);
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidConfig("tile offset overflow"));
        }
        cur_off += prod;
        d += 1;
    }
    proof {
        assert(Seq::new(ndim as nat, |i: int| if i < ndim as int { origin@[i] as nat } else { 0nat })
            =~= Seq::new(ndim as nat, |i: int| origin@[i] as nat));
    }
    Ok(cur_off)
}

/// Advance mixed-radix `coord` and `cur_off` by one step within `sc_shape`.
fn step_tile_odometer(
    coord: &mut Vec<usize>,
    cur_off: &mut usize,
    full_shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
    total_elems: usize,
    Ghost(k): Ghost<nat>,
    Ghost(n): Ghost<nat>,
    Ghost(base_off): Ghost<nat>,
) -> (res: Result<(), LpcodecError>)
    requires
        old(coord)@.len() == full_shape@.len(),
        full_strides@.len() == full_shape@.len(),
        origin@.len() == full_shape@.len(),
        sc_shape@.len() == full_shape@.len(),
        k + 1 < n,
        base_off == dot_from(
            Seq::new(origin@.len(), |i: int| origin@[i] as nat),
            Seq::new(full_strides@.len(), |i: int| full_strides@[i] as nat),
            0,
        ),
        *old(cur_off) as nat == base_off + dot_from(
            Seq::new(old(coord)@.len(), |i: int| old(coord)@[i] as nat),
            Seq::new(full_strides@.len(), |i: int| full_strides@[i] as nat),
            0,
        ),
        (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
            && n == shape_suffix_prod(sc_shape@, 0)) ==> (
            forall|i: int| 0 <= i < full_shape@.len() ==> old(coord)@[i] < sc_shape@[i]
                && old(coord)@[i] as nat == coord_at(k, sc_shape@, i)
        ),
    ensures
        final(coord)@.len() == full_shape@.len(),
        (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
            && n == shape_suffix_prod(sc_shape@, 0)) ==> res.is_ok(),
        match res {
            Ok(()) => {
                *final(cur_off) as nat == base_off + dot_from(
                    Seq::new(final(coord)@.len(), |i: int| final(coord)@[i] as nat),
                    Seq::new(full_strides@.len(), |i: int| full_strides@[i] as nat),
                    0,
                )
                && ((tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
                    && n == shape_suffix_prod(sc_shape@, 0)) ==>
                    forall|i: int| 0 <= i < full_shape@.len() ==> final(coord)@[i] < sc_shape@[i]
                        && final(coord)@[i] as nat == coord_at(k + 1, sc_shape@, i))
            }
            Err(_) => true,
        },
{
    let ndim = full_shape.len();
    let ghost tv = tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
        && n == shape_suffix_prod(sc_shape@, 0);
    let ghost strides_nat = Seq::new(ndim as nat, |i: int| full_strides@[i] as nat);
    let ghost origin_nat = Seq::new(ndim as nat, |i: int| origin@[i] as nat);
    let ghost orig_coord = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
    proof { reveal(tile_valid_spec); }

    let mut dd: usize = ndim;
    let mut broke = false;
    while dd > 0 && !broke
        invariant
            0 <= dd <= ndim,
            ndim == full_shape@.len(),
            origin@.len() == ndim,
            coord@.len() == ndim,
            orig_coord.len() == ndim,
            full_strides@.len() == ndim,
            sc_shape@.len() == ndim,
            strides_nat =~= Seq::new(ndim as nat, |i: int| full_strides@[i] as nat),
            origin_nat =~= Seq::new(ndim as nat, |i: int| origin@[i] as nat),
            base_off == dot_from(origin_nat, strides_nat, 0),
            k + 1 < n,
            *cur_off as nat == base_off + dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), strides_nat, 0),
            tv == (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
                && n == shape_suffix_prod(sc_shape@, 0)),
            tv ==> (
                n == shape_suffix_prod(sc_shape@, 0)
                && total_elems as nat == shape_suffix_prod(full_shape@, 0)
                && (forall|d: int| #![trigger full_strides@[d]] #![trigger shape_suffix_prod(full_shape@, d + 1)]
                    0 <= d < ndim ==> full_strides@[d] as nat == shape_suffix_prod(full_shape@, d + 1))
                && (forall|d: int| #![trigger sc_shape@[d]] #![trigger origin@[d]] #![trigger full_shape@[d]]
                    0 <= d < ndim ==> sc_shape@[d] >= 1 && (origin@[d] as nat) + (sc_shape@[d] as nat) <= (full_shape@[d] as nat))
                && (forall|i: int| 0 <= i < ndim ==> orig_coord[i] < sc_shape@[i] && orig_coord[i] == coord_at(k, sc_shape@, i))
            ),
            !broke ==> (
                (forall|i: int| 0 <= i < dd ==> coord@[i] as nat == orig_coord[i])
                && (forall|i: int| dd <= i < ndim ==> coord@[i] == 0usize)
                && (tv ==> forall|i: int| dd <= i < ndim ==> orig_coord[i] == sc_shape@[i] - 1)
            ),
            broke ==> (tv ==> (
                forall|i: int| 0 <= i < ndim ==> coord@[i] < sc_shape@[i] && coord@[i] as nat == coord_at(k + 1, sc_shape@, i)
            )),
        decreases dd,
    {
        dd -= 1;
        if sc_shape[dd] > 0 && coord[dd] < sc_shape[dd] - 1 {
            let old_c = coord[dd];
            let step = full_strides[dd];
            let ghost c_before = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
            if *cur_off > usize::MAX - step {
                proof {
                    if tv {
                        let c_after = c_before.update(dd as int, (old_c + 1) as nat);
                        assert(c_before[dd as int] == old_c as nat);
                        assert(strides_nat[dd as int] == step as nat);
                        lemma_dot_from_update(c_before, strides_nat, 0, dd as int, (old_c + 1) as nat);
                        assert(((old_c + 1) as nat) * strides_nat[dd as int]
                            == (old_c as nat) * strides_nat[dd as int] + strides_nat[dd as int]) by (nonlinear_arith);
                        assert(orig_coord[dd as int] == old_c as nat);
                        lemma_odometer_next(orig_coord, sc_shape@, strides_nat, k, dd as int);
                        let expected_c = Seq::new(ndim as nat, |d: int|
                            if d < dd as int { orig_coord[d] } else if d == dd as int { orig_coord[dd as int] + 1 } else { 0nat });
                        assert(c_after =~= expected_c);
                        assert forall|i: int| 0 <= i < ndim implies c_after[i] == coord_at(k + 1, sc_shape@, i) by {
                            assert(c_after[i] == expected_c[i]);
                        };
                        lemma_dot_from_add(origin_nat, c_after, strides_nat, 0);
                        assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + c_after[i])
                            =~= tile_global_coord(origin@, sc_shape@, k + 1));
                        assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                        assert((*cur_off as nat) + (step as nat) == tile_global_idx(full_shape@, origin@, sc_shape@, k + 1));
                        lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, k + 1);
                        assert(false);
                    }
                }
                return Err(LpcodecError::InvalidHeader("tile step overflow"));
            }
            coord.set(dd, old_c + 1);
            *cur_off += step;
            broke = true;
            proof {
                let c_after = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                assert(c_after =~= c_before.update(dd as int, (old_c + 1) as nat));
                assert(c_before[dd as int] == old_c as nat);
                assert(strides_nat[dd as int] == step as nat);
                lemma_dot_from_update(c_before, strides_nat, 0, dd as int, (old_c + 1) as nat);
                assert(((old_c + 1) as nat) * strides_nat[dd as int]
                    == (old_c as nat) * strides_nat[dd as int] + strides_nat[dd as int]) by (nonlinear_arith);
                if tv {
                    assert(orig_coord[dd as int] == old_c as nat);
                    lemma_odometer_next(orig_coord, sc_shape@, strides_nat, k, dd as int);
                    let expected_c = Seq::new(ndim as nat, |d: int|
                        if d < dd as int { orig_coord[d] } else if d == dd as int { orig_coord[dd as int] + 1 } else { 0nat });
                    assert(c_after =~= expected_c);
                    assert forall|i: int| 0 <= i < ndim implies coord@[i] < sc_shape@[i] && coord@[i] as nat == coord_at(k + 1, sc_shape@, i) by {
                        assert(coord@[i] as nat == expected_c[i]);
                    };
                }
            }
        } else {
            let old_c = coord[dd];
            let step = full_strides[dd];
            let ghost c_before = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
            let back = if old_c == 0 || step == 0 {
                0usize
            } else if old_c > usize::MAX / step {
                proof {
                    lemma_dot_from_term_le(c_before, strides_nat, 0, dd as int);
                    assert(c_before[dd as int] == old_c as nat);
                    assert(strides_nat[dd as int] == step as nat);
                    assert((old_c as nat) * (step as nat) > usize::MAX as nat) by (nonlinear_arith)
                        requires step > 0, old_c > usize::MAX / step;
                    assert(false);
                }
                return Err(LpcodecError::InvalidHeader("tile rollback overflow"));
            } else {
                proof {
                    assert(old_c * step <= usize::MAX) by (nonlinear_arith)
                        requires step > 0, old_c <= usize::MAX / step;
                }
                old_c * step
            };
            if back > *cur_off {
                proof {
                    lemma_dot_from_term_le(c_before, strides_nat, 0, dd as int);
                    assert(c_before[dd as int] == old_c as nat);
                    assert(strides_nat[dd as int] == step as nat);
                    assert(back as nat == (old_c as nat) * (step as nat)) by (nonlinear_arith)
                        requires (old_c == 0 || step == 0) ==> back == 0,
                                 (old_c > 0 && step > 0) ==> back == old_c * step;
                    assert(false);
                }
                return Err(LpcodecError::InvalidHeader("tile offset underflow"));
            }
            *cur_off -= back;
            coord.set(dd, 0);
            proof {
                let c_after = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                assert(c_after =~= c_before.update(dd as int, 0nat));
                assert(c_before[dd as int] == old_c as nat);
                assert(strides_nat[dd as int] == step as nat);
                lemma_dot_from_update(c_before, strides_nat, 0, dd as int, 0nat);
                assert(back as nat == (old_c as nat) * strides_nat[dd as int]) by (nonlinear_arith)
                    requires (old_c == 0 || step == 0) ==> back == 0,
                             (old_c > 0 && step > 0) ==> back == old_c * step,
                             strides_nat[dd as int] == step as nat;
            }
        }
    }
    proof {
        if !broke && tv {
            lemma_odometer_tail_max(orig_coord, sc_shape@, 0);
            lemma_mixed_radix_reconstruct(k, sc_shape@, 0);
            assert(orig_coord =~= Seq::new(ndim as nat, |i: int| coord_at(k, sc_shape@, i)));
            vstd::arithmetic::div_mod::lemma_small_mod(k, n);
            assert(false);
        }
    }
    Ok(())
}

/// Advance mixed-radix `coord` and `cur_off` by one full innermost row (`sc_shape[ndim - 1]`),
/// leaving `coord[ndim - 1] == 0` permanently and running the odometer ONLY on outer axes `0..ndim-1`.
fn step_tile_odometer_outer(
    coord: &mut Vec<usize>,
    cur_off: &mut usize,
    full_shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
    total_elems: usize,
    Ghost(r): Ghost<nat>,
    Ghost(n): Ghost<nat>,
    Ghost(base_off): Ghost<nat>,
) -> (res: Result<(), LpcodecError>)
    requires
        full_shape@.len() >= 2,
        old(coord)@.len() == full_shape@.len(),
        old(coord)@[full_shape@.len() - 1] == 0usize,
        full_strides@.len() == full_shape@.len(),
        origin@.len() == full_shape@.len(),
        sc_shape@.len() == full_shape@.len(),
        sc_shape@[full_shape@.len() - 1] >= 1,
        (r + 1) * (sc_shape@[full_shape@.len() - 1] as nat) < n,
        base_off == dot_from(
            Seq::new(origin@.len(), |i: int| origin@[i] as nat),
            Seq::new(full_strides@.len(), |i: int| full_strides@[i] as nat),
            0,
        ),
        *old(cur_off) as nat == base_off + dot_from(
            Seq::new(old(coord)@.len(), |i: int| old(coord)@[i] as nat),
            Seq::new(full_strides@.len(), |i: int| full_strides@[i] as nat),
            0,
        ),
        (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
            && n == shape_suffix_prod(sc_shape@, 0)) ==> (
            forall|i: int| 0 <= i < full_shape@.len() ==> old(coord)@[i] < sc_shape@[i]
                && old(coord)@[i] as nat == coord_at(r * (sc_shape@[full_shape@.len() - 1] as nat), sc_shape@, i)
        ),
    ensures
        final(coord)@.len() == full_shape@.len(),
        final(coord)@[full_shape@.len() - 1] == 0usize,
        (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
            && n == shape_suffix_prod(sc_shape@, 0)) ==> res.is_ok(),
        match res {
            Ok(()) => {
                *final(cur_off) as nat == base_off + dot_from(
                    Seq::new(final(coord)@.len(), |i: int| final(coord)@[i] as nat),
                    Seq::new(full_strides@.len(), |i: int| full_strides@[i] as nat),
                    0,
                )
                && ((tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
                    && n == shape_suffix_prod(sc_shape@, 0)) ==>
                    forall|i: int| 0 <= i < full_shape@.len() ==> final(coord)@[i] < sc_shape@[i]
                        && final(coord)@[i] as nat == coord_at((r + 1) * (sc_shape@[full_shape@.len() - 1] as nat), sc_shape@, i))
            }
            Err(_) => true,
        },
{
    let ndim = full_shape.len();
    let ghost last: nat = sc_shape@[ndim - 1] as nat;
    let ghost row_base: nat = r * last;
    let ghost next_base: nat = (r + 1) * last;
    let ghost tv = tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
        && n == shape_suffix_prod(sc_shape@, 0);
    let ghost strides_nat = Seq::new(ndim as nat, |i: int| full_strides@[i] as nat);
    let ghost origin_nat = Seq::new(ndim as nat, |i: int| origin@[i] as nat);
    let ghost orig_coord = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
    proof { reveal(tile_valid_spec); }

    let mut dd: usize = ndim - 1;
    let mut broke = false;
    while dd > 0 && !broke
        invariant
            0 <= dd <= ndim - 1,
            ndim >= 2,
            ndim == full_shape@.len(),
            origin@.len() == ndim,
            coord@.len() == ndim,
            coord@[ndim - 1] == 0usize,
            orig_coord.len() == ndim,
            orig_coord[ndim - 1] == 0nat,
            full_strides@.len() == ndim,
            sc_shape@.len() == ndim,
            last == sc_shape@[ndim - 1] as nat,
            last >= 1,
            row_base == r * last,
            next_base == (r + 1) * last,
            next_base < n,
            strides_nat =~= Seq::new(ndim as nat, |i: int| full_strides@[i] as nat),
            origin_nat =~= Seq::new(ndim as nat, |i: int| origin@[i] as nat),
            base_off == dot_from(origin_nat, strides_nat, 0),
            *cur_off as nat == base_off + dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), strides_nat, 0),
            tv == (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
                && n == shape_suffix_prod(sc_shape@, 0)),
            tv ==> (
                n == shape_suffix_prod(sc_shape@, 0)
                && total_elems as nat == shape_suffix_prod(full_shape@, 0)
                && (forall|d: int| #![trigger full_strides@[d]] #![trigger shape_suffix_prod(full_shape@, d + 1)]
                    0 <= d < ndim ==> full_strides@[d] as nat == shape_suffix_prod(full_shape@, d + 1))
                && (forall|d: int| #![trigger sc_shape@[d]] #![trigger origin@[d]] #![trigger full_shape@[d]]
                    0 <= d < ndim ==> sc_shape@[d] >= 1 && (origin@[d] as nat) + (sc_shape@[d] as nat) <= (full_shape@[d] as nat))
                && (forall|i: int| 0 <= i < ndim ==> orig_coord[i] < sc_shape@[i] && orig_coord[i] == coord_at(row_base, sc_shape@, i))
            ),
            !broke ==> (
                (forall|i: int| 0 <= i < dd ==> coord@[i] as nat == orig_coord[i])
                && (forall|i: int| dd <= i < ndim ==> coord@[i] == 0usize)
                && (tv ==> forall|i: int| dd <= i < ndim - 1 ==> orig_coord[i] == sc_shape@[i] - 1)
            ),
            broke ==> (tv ==> (
                forall|i: int| 0 <= i < ndim ==> coord@[i] < sc_shape@[i] && coord@[i] as nat == coord_at(next_base, sc_shape@, i)
            )),
        decreases dd,
    {
        dd -= 1;
        if sc_shape[dd] > 0 && coord[dd] < sc_shape[dd] - 1 {
            let old_c = coord[dd];
            let step = full_strides[dd];
            let ghost c_before = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
            if *cur_off > usize::MAX - step {
                proof {
                    if tv {
                        let c_after = c_before.update(dd as int, (old_c + 1) as nat);
                        lemma_dot_from_update(c_before, strides_nat, 0, dd as int, (old_c + 1) as nat);
                        assert(((old_c + 1) as nat) * strides_nat[dd as int]
                            == (old_c as nat) * strides_nat[dd as int] + strides_nat[dd as int]) by (nonlinear_arith);
                        lemma_odometer_next_row(orig_coord, sc_shape@, strides_nat, r, dd as int);
                        let expected_c = Seq::new(ndim as nat, |d: int|
                            if d < dd as int { orig_coord[d] } else if d == dd as int { orig_coord[dd as int] + 1 } else { 0nat });
                        assert(c_after =~= expected_c);
                        assert forall|i: int| 0 <= i < ndim implies c_after[i] == coord_at(next_base, sc_shape@, i) by {
                            assert(c_after[i] == expected_c[i]);
                        };
                        lemma_dot_from_add(origin_nat, c_after, strides_nat, 0);
                        assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + c_after[i])
                            =~= tile_global_coord(origin@, sc_shape@, next_base));
                        assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                        assert((*cur_off as nat) + (step as nat) == tile_global_idx(full_shape@, origin@, sc_shape@, next_base));
                        lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, next_base);
                        assert(false);
                    }
                }
                return Err(LpcodecError::InvalidHeader("tile step overflow"));
            }
            coord.set(dd, old_c + 1);
            *cur_off += step;
            broke = true;
            proof {
                let c_after = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                assert(c_after =~= c_before.update(dd as int, (old_c + 1) as nat));
                lemma_dot_from_update(c_before, strides_nat, 0, dd as int, (old_c + 1) as nat);
                assert(((old_c + 1) as nat) * strides_nat[dd as int]
                    == (old_c as nat) * strides_nat[dd as int] + strides_nat[dd as int]) by (nonlinear_arith);
                if tv {
                    lemma_odometer_next_row(orig_coord, sc_shape@, strides_nat, r, dd as int);
                    let expected_c = Seq::new(ndim as nat, |d: int|
                        if d < dd as int { orig_coord[d] } else if d == dd as int { orig_coord[dd as int] + 1 } else { 0nat });
                    assert(c_after =~= expected_c);
                    assert forall|i: int| 0 <= i < ndim implies coord@[i] < sc_shape@[i] && coord@[i] as nat == coord_at(next_base, sc_shape@, i) by {
                        assert(coord@[i] as nat == expected_c[i]);
                    };
                }
            }
        } else {
            let old_c = coord[dd];
            let step = full_strides[dd];
            let ghost c_before = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
            let back = if old_c == 0 || step == 0 {
                0usize
            } else if old_c > usize::MAX / step {
                proof {
                    lemma_dot_from_term_le(c_before, strides_nat, 0, dd as int);
                    assert((old_c as nat) * (step as nat) > usize::MAX as nat) by (nonlinear_arith)
                        requires step > 0, old_c > usize::MAX / step;
                    assert(false);
                }
                return Err(LpcodecError::InvalidHeader("tile rollback overflow"));
            } else {
                proof {
                    assert(old_c * step <= usize::MAX) by (nonlinear_arith)
                        requires step > 0, old_c <= usize::MAX / step;
                }
                old_c * step
            };
            if back > *cur_off {
                proof {
                    lemma_dot_from_term_le(c_before, strides_nat, 0, dd as int);
                    assert(back as nat == (old_c as nat) * (step as nat)) by (nonlinear_arith)
                        requires (old_c == 0 || step == 0) ==> back == 0,
                                 (old_c > 0 && step > 0) ==> back == old_c * step;
                    assert(false);
                }
                return Err(LpcodecError::InvalidHeader("tile offset underflow"));
            }
            *cur_off -= back;
            coord.set(dd, 0);
            proof {
                let c_after = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                assert(c_after =~= c_before.update(dd as int, 0nat));
                lemma_dot_from_update(c_before, strides_nat, 0, dd as int, 0nat);
                assert(back as nat == (old_c as nat) * strides_nat[dd as int]) by (nonlinear_arith)
                    requires (old_c == 0 || step == 0) ==> back == 0,
                             (old_c > 0 && step > 0) ==> back == old_c * step,
                             strides_nat[dd as int] == step as nat;
            }
        }
    }
    proof {
        if !broke && tv {
            let end_idx = (row_base + last - 1) as nat;
            assert(end_idx + 1 == next_base) by (nonlinear_arith)
                requires row_base == r * last, next_base == (r + 1) * last, last >= 1, end_idx == (row_base + last - 1) as nat;
            let end_coord = orig_coord.update(ndim - 1, (last - 1) as nat);
            lemma_coord_at_row_col(sc_shape@, strides_nat, r, (last - 1) as nat);
            assert(end_coord =~= Seq::new(ndim as nat, |i: int| coord_at(end_idx, sc_shape@, i)));
            lemma_odometer_tail_max(end_coord, sc_shape@, 0);
            lemma_mixed_radix_reconstruct(end_idx, sc_shape@, 0);
            vstd::arithmetic::div_mod::lemma_small_mod(end_idx, n);
            assert(false);
        }
    }
    Ok(())
}

/// Dtype-specialized contiguous row reader: eliminates per-element `match dtype` and odometer overhead.
fn read_contiguous_row(
    data: &[u8],
    dtype: Dtype,
    start_elem: usize,
    count: usize,
    out: &mut Vec<u64>,
)
    requires
        ((start_elem as nat) + (count as nat)) * (dtype.byte_width_spec() as nat) <= data@.len(),
    ensures
        final(out)@.len() == old(out)@.len() + count,
        forall|k: int| 0 <= k < old(out)@.len() ==> final(out)@[k] == old(out)@[k],
        forall|j: int| 0 <= j < count ==> (
            #[trigger] final(out)@[old(out)@.len() + j]
                == le_bytes_to_u64_spec(data@, dtype, (start_elem as int + j) * (dtype.byte_width_spec() as int))
            && (final(out)@[old(out)@.len() + j] & dtype.width_mask_spec()) == final(out)@[old(out)@.len() + j]
        ),
{
    let dlen = data.len();
    let ghost bw = dtype.byte_width_spec();
    let ghost old_len = out@.len();
    match dtype {
        Dtype::I8 | Dtype::U8 => {
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    matches!(dtype, Dtype::I8 | Dtype::U8),
                    bw == 1,
                    dlen == data@.len(),
                    start_elem + count <= dlen,
                    out@.len() == old_len + j,
                    forall|k: int| 0 <= k < old_len ==> out@[k] == old(out)@[k],
                    forall|q: int| 0 <= q < j ==> (
                        #[trigger] out@[old_len + q] == le_bytes_to_u64_spec(data@, dtype, start_elem as int + q)
                        && (out@[old_len + q] & dtype.width_mask_spec()) == out@[old_len + q]
                    ),
                decreases count - j,
            {
                let v = data[start_elem + j] as u64;
                let ghost pre = out@;
                out.push(v);
                proof {
                    assert((v & 0xFFu64) == v) by (bit_vector) requires v < 256u64;
                    assert(dtype.width_mask_spec() == 0xFFu64);
                    assert forall|q: int| 0 <= q < j + 1 implies (
                        #[trigger] out@[old_len + q] == le_bytes_to_u64_spec(data@, dtype, start_elem as int + q)
                        && (out@[old_len + q] & dtype.width_mask_spec()) == out@[old_len + q]
                    ) by {
                        if q < j {
                            assert(out@[old_len + q] == pre[old_len + q]);
                        }
                    };
                }
                j += 1;
            }
        }
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            let mut off: usize = start_elem * 2;
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    matches!(dtype, Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16),
                    bw == 2,
                    dlen == data@.len(),
                    ((start_elem as nat) + (count as nat)) * 2 <= dlen,
                    off == (start_elem + j) * 2,
                    out@.len() == old_len + j,
                    forall|k: int| 0 <= k < old_len ==> out@[k] == old(out)@[k],
                    forall|q: int| 0 <= q < j ==> (
                        #[trigger] out@[old_len + q] == le_bytes_to_u64_spec(data@, dtype, (start_elem as int + q) * 2)
                        && (out@[old_len + q] & dtype.width_mask_spec()) == out@[old_len + q]
                    ),
                decreases count - j,
            {
                let b0 = data[off] as u64;
                let b1 = data[off + 1] as u64;
                let v = b0 | (b1 << 8);
                let ghost pre = out@;
                out.push(v);
                proof {
                    assert((v & 0xFFFFu64) == v) by (bit_vector)
                        requires b0 < 256u64, b1 < 256u64, v == (b0 | (b1 << 8u64));
                    assert(dtype.width_mask_spec() == 0xFFFFu64);
                    assert forall|q: int| 0 <= q < j + 1 implies (
                        #[trigger] out@[old_len + q] == le_bytes_to_u64_spec(data@, dtype, (start_elem as int + q) * 2)
                        && (out@[old_len + q] & dtype.width_mask_spec()) == out@[old_len + q]
                    ) by {
                        if q < j {
                            assert(out@[old_len + q] == pre[old_len + q]);
                        }
                    };
                }
                off += 2;
                j += 1;
            }
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => {
            let mut off: usize = start_elem * 4;
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    matches!(dtype, Dtype::I32 | Dtype::U32 | Dtype::F32),
                    bw == 4,
                    dlen == data@.len(),
                    ((start_elem as nat) + (count as nat)) * 4 <= dlen,
                    off == (start_elem + j) * 4,
                    out@.len() == old_len + j,
                    forall|k: int| 0 <= k < old_len ==> out@[k] == old(out)@[k],
                    forall|q: int| 0 <= q < j ==> (
                        #[trigger] out@[old_len + q] == le_bytes_to_u64_spec(data@, dtype, (start_elem as int + q) * 4)
                        && (out@[old_len + q] & dtype.width_mask_spec()) == out@[old_len + q]
                    ),
                decreases count - j,
            {
                let b0 = data[off] as u64;
                let b1 = data[off + 1] as u64;
                let b2 = data[off + 2] as u64;
                let b3 = data[off + 3] as u64;
                let v = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                let ghost pre = out@;
                out.push(v);
                proof {
                    assert((v & 0xFFFF_FFFFu64) == v) by (bit_vector)
                        requires b0 < 256u64, b1 < 256u64, b2 < 256u64, b3 < 256u64,
                                 v == (b0 | (b1 << 8u64) | (b2 << 16u64) | (b3 << 24u64));
                    assert(dtype.width_mask_spec() == 0xFFFF_FFFFu64);
                    assert forall|q: int| 0 <= q < j + 1 implies (
                        #[trigger] out@[old_len + q] == le_bytes_to_u64_spec(data@, dtype, (start_elem as int + q) * 4)
                        && (out@[old_len + q] & dtype.width_mask_spec()) == out@[old_len + q]
                    ) by {
                        if q < j {
                            assert(out@[old_len + q] == pre[old_len + q]);
                        }
                    };
                }
                off += 4;
                j += 1;
            }
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 => {
            let mut off: usize = start_elem * 8;
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    matches!(dtype, Dtype::I64 | Dtype::U64 | Dtype::F64),
                    bw == 8,
                    dlen == data@.len(),
                    ((start_elem as nat) + (count as nat)) * 8 <= dlen,
                    off == (start_elem + j) * 8,
                    out@.len() == old_len + j,
                    forall|k: int| 0 <= k < old_len ==> out@[k] == old(out)@[k],
                    forall|q: int| 0 <= q < j ==> (
                        #[trigger] out@[old_len + q] == le_bytes_to_u64_spec(data@, dtype, (start_elem as int + q) * 8)
                        && (out@[old_len + q] & dtype.width_mask_spec()) == out@[old_len + q]
                    ),
                decreases count - j,
            {
                let b0 = data[off] as u64;
                let b1 = data[off + 1] as u64;
                let b2 = data[off + 2] as u64;
                let b3 = data[off + 3] as u64;
                let b4 = data[off + 4] as u64;
                let b5 = data[off + 5] as u64;
                let b6 = data[off + 6] as u64;
                let b7 = data[off + 7] as u64;
                let v = b0
                    | (b1 << 8)
                    | (b2 << 16)
                    | (b3 << 24)
                    | (b4 << 32)
                    | (b5 << 40)
                    | (b6 << 48)
                    | (b7 << 56);
                let ghost pre = out@;
                out.push(v);
                proof {
                    assert((v & 0xFFFF_FFFF_FFFF_FFFFu64) == v) by (bit_vector);
                    assert(dtype.width_mask_spec() == 0xFFFF_FFFF_FFFF_FFFFu64);
                    assert forall|q: int| 0 <= q < j + 1 implies (
                        #[trigger] out@[old_len + q] == le_bytes_to_u64_spec(data@, dtype, (start_elem as int + q) * 8)
                        && (out@[old_len + q] & dtype.width_mask_spec()) == out@[old_len + q]
                    ) by {
                        if q < j {
                            assert(out@[old_len + q] == pre[old_len + q]);
                        }
                    };
                }
                off += 8;
                j += 1;
            }
        }
    }
}

/// Dtype-specialized contiguous row writer: eliminates per-element `match dtype` and odometer overhead.
fn write_contiguous_row(
    dst: &mut Vec<u8>,
    dtype: Dtype,
    start_elem: usize,
    raw: &[u64],
    raw_start: usize,
    count: usize,
)
    requires
        raw_start + count <= raw@.len(),
        ((start_elem as nat) + (count as nat)) * (dtype.byte_width_spec() as nat) <= old(dst)@.len(),
    ensures
        final(dst)@.len() == old(dst)@.len(),
        forall|j: int| 0 <= j < count ==>
            le_bytes_to_u64_spec(final(dst)@, dtype, (start_elem as int + j) * (dtype.byte_width_spec() as int))
                == (#[trigger] raw@[raw_start as int + j] & dtype.width_mask_spec()),
        forall|b: int| 0 <= b < old(dst)@.len()
            && (b < (start_elem as int) * (dtype.byte_width_spec() as int)
                || b >= ((start_elem + count) as int) * (dtype.byte_width_spec() as int)) ==>
            final(dst)@[b] == old(dst)@[b],
{
    let dst_len_u = dst.len();
    let raw_len_u = raw.len();
    let ghost bw = dtype.byte_width_spec();
    let ghost dst_len = dst@.len();
    let ghost lo_byte = (start_elem as int) * (bw as int);
    let ghost hi_byte = ((start_elem + count) as int) * (bw as int);
    match dtype {
        Dtype::I8 | Dtype::U8 => {
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    matches!(dtype, Dtype::I8 | Dtype::U8),
                    bw == 1,
                    dst_len == dst_len_u as int,
                    raw_len_u == raw@.len(),
                    lo_byte == start_elem as int,
                    hi_byte == (start_elem + count) as int,
                    hi_byte <= dst_len_u,
                    raw_start + count <= raw_len_u,
                    dst@.len() == dst_len,
                    forall|q: int| 0 <= q < j ==>
                        le_bytes_to_u64_spec(dst@, dtype, start_elem as int + q)
                            == (#[trigger] raw@[raw_start as int + q] & dtype.width_mask_spec()),
                    forall|b: int| 0 <= b < dst_len && (b < lo_byte || b >= hi_byte) ==>
                        dst@[b] == old(dst)@[b],
                decreases count - j,
            {
                let v = raw[raw_start + j];
                #[cfg_attr(verus_only, verifier::truncate)]
                let b0 = v as u8;
                dst.set(start_elem + j, b0);
                proof {
                    assert((b0 as u64) == (v & 0xFFu64)) by (bit_vector) requires b0 == (v as u8);
                }
                j += 1;
            }
        }
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            let mut off: usize = start_elem * 2;
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    matches!(dtype, Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16),
                    bw == 2,
                    dst_len == dst_len_u as int,
                    raw_len_u == raw@.len(),
                    lo_byte == (start_elem as int) * 2,
                    hi_byte == ((start_elem + count) as int) * 2,
                    hi_byte <= dst_len_u,
                    off == (start_elem + j) * 2,
                    raw_start + count <= raw_len_u,
                    dst@.len() == dst_len,
                    forall|q: int| 0 <= q < j ==>
                        le_bytes_to_u64_spec(dst@, dtype, (start_elem as int + q) * 2)
                            == (#[trigger] raw@[raw_start as int + q] & dtype.width_mask_spec()),
                    forall|b: int| 0 <= b < dst_len && (b < lo_byte || b >= hi_byte) ==>
                        dst@[b] == old(dst)@[b],
                decreases count - j,
            {
                let v = raw[raw_start + j];
                #[cfg_attr(verus_only, verifier::truncate)]
                let b0 = v as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b1 = (v >> 8) as u8;
                let ghost pre = dst@;
                dst.set(off, b0);
                dst.set(off + 1, b1);
                proof {
                    assert(((b0 as u64) | ((b1 as u64) << 8u64)) == (v & 0xFFFFu64)) by (bit_vector)
                        requires b0 == (v as u8), b1 == ((v >> 8u64) as u8);
                    assert forall|q: int| 0 <= q < j + 1 implies
                        le_bytes_to_u64_spec(dst@, dtype, (start_elem as int + q) * 2)
                            == (#[trigger] raw@[raw_start as int + q] & dtype.width_mask_spec())
                    by {
                        if q < j {
                            lemma_le_bytes_frame(pre, dst@, dtype, start_elem as int + q, off as int, (off + 2) as int);
                        }
                    };
                }
                off += 2;
                j += 1;
            }
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => {
            let mut off: usize = start_elem * 4;
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    matches!(dtype, Dtype::I32 | Dtype::U32 | Dtype::F32),
                    bw == 4,
                    dst_len == dst_len_u as int,
                    raw_len_u == raw@.len(),
                    lo_byte == (start_elem as int) * 4,
                    hi_byte == ((start_elem + count) as int) * 4,
                    hi_byte <= dst_len_u,
                    off == (start_elem + j) * 4,
                    raw_start + count <= raw_len_u,
                    dst@.len() == dst_len,
                    forall|q: int| 0 <= q < j ==>
                        le_bytes_to_u64_spec(dst@, dtype, (start_elem as int + q) * 4)
                            == (#[trigger] raw@[raw_start as int + q] & dtype.width_mask_spec()),
                    forall|b: int| 0 <= b < dst_len && (b < lo_byte || b >= hi_byte) ==>
                        dst@[b] == old(dst)@[b],
                decreases count - j,
            {
                let v = raw[raw_start + j];
                #[cfg_attr(verus_only, verifier::truncate)]
                let b0 = v as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b1 = (v >> 8) as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b2 = (v >> 16) as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b3 = (v >> 24) as u8;
                let ghost pre = dst@;
                dst.set(off, b0);
                dst.set(off + 1, b1);
                dst.set(off + 2, b2);
                dst.set(off + 3, b3);
                proof {
                    assert(((b0 as u64) | ((b1 as u64) << 8u64) | ((b2 as u64) << 16u64) | ((b3 as u64) << 24u64))
                        == (v & 0xFFFF_FFFFu64)) by (bit_vector)
                        requires b0 == (v as u8), b1 == ((v >> 8u64) as u8),
                                 b2 == ((v >> 16u64) as u8), b3 == ((v >> 24u64) as u8);
                    assert forall|q: int| 0 <= q < j + 1 implies
                        le_bytes_to_u64_spec(dst@, dtype, (start_elem as int + q) * 4)
                            == (#[trigger] raw@[raw_start as int + q] & dtype.width_mask_spec())
                    by {
                        if q < j {
                            lemma_le_bytes_frame(pre, dst@, dtype, start_elem as int + q, off as int, (off + 4) as int);
                        }
                    };
                }
                off += 4;
                j += 1;
            }
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 => {
            let mut off: usize = start_elem * 8;
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    matches!(dtype, Dtype::I64 | Dtype::U64 | Dtype::F64),
                    bw == 8,
                    dst_len == dst_len_u as int,
                    raw_len_u == raw@.len(),
                    lo_byte == (start_elem as int) * 8,
                    hi_byte == ((start_elem + count) as int) * 8,
                    hi_byte <= dst_len_u,
                    off == (start_elem + j) * 8,
                    raw_start + count <= raw_len_u,
                    dst@.len() == dst_len,
                    forall|q: int| 0 <= q < j ==>
                        le_bytes_to_u64_spec(dst@, dtype, (start_elem as int + q) * 8)
                            == (#[trigger] raw@[raw_start as int + q] & dtype.width_mask_spec()),
                    forall|b: int| 0 <= b < dst_len && (b < lo_byte || b >= hi_byte) ==>
                        dst@[b] == old(dst)@[b],
                decreases count - j,
            {
                let v = raw[raw_start + j];
                #[cfg_attr(verus_only, verifier::truncate)]
                let b0 = v as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b1 = (v >> 8) as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b2 = (v >> 16) as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b3 = (v >> 24) as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b4 = (v >> 32) as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b5 = (v >> 40) as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b6 = (v >> 48) as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b7 = (v >> 56) as u8;
                let ghost pre = dst@;
                dst.set(off, b0);
                dst.set(off + 1, b1);
                dst.set(off + 2, b2);
                dst.set(off + 3, b3);
                dst.set(off + 4, b4);
                dst.set(off + 5, b5);
                dst.set(off + 6, b6);
                dst.set(off + 7, b7);
                proof {
                    assert(((b0 as u64)
                        | ((b1 as u64) << 8u64)
                        | ((b2 as u64) << 16u64)
                        | ((b3 as u64) << 24u64)
                        | ((b4 as u64) << 32u64)
                        | ((b5 as u64) << 40u64)
                        | ((b6 as u64) << 48u64)
                        | ((b7 as u64) << 56u64)) == (v & 0xFFFF_FFFF_FFFF_FFFFu64)) by (bit_vector)
                        requires b0 == (v as u8), b1 == ((v >> 8u64) as u8),
                                 b2 == ((v >> 16u64) as u8), b3 == ((v >> 24u64) as u8),
                                 b4 == ((v >> 32u64) as u8), b5 == ((v >> 40u64) as u8),
                                 b6 == ((v >> 48u64) as u8), b7 == ((v >> 56u64) as u8);
                    assert forall|q: int| 0 <= q < j + 1 implies
                        le_bytes_to_u64_spec(dst@, dtype, (start_elem as int + q) * 8)
                            == (#[trigger] raw@[raw_start as int + q] & dtype.width_mask_spec())
                    by {
                        if q < j {
                            lemma_le_bytes_frame(pre, dst@, dtype, start_elem as int + q, off as int, (off + 8) as int);
                        }
                    };
                }
                off += 8;
                j += 1;
            }
        }
    }
}

/// Trailing-ones suffix-product lemma: when `shape[d] == 1` for all `d > d_act`,
/// `shape_suffix_prod(shape, d)` equals `shape_suffix_prod(shape.subrange(0, d_act + 1), d)`.
proof fn lemma_suffix_prod_trailing_ones(shape: Seq<usize>, d_act: int, start: int)
    requires
        0 <= d_act < shape.len(),
        0 <= start <= shape.len(),
        forall|d: int| d_act < d < shape.len() ==> #[trigger] shape[d] == 1usize,
    ensures
        start > d_act ==> shape_suffix_prod(shape, start) == 1nat,
        start <= d_act + 1 ==> shape_suffix_prod(shape, start)
            == shape_suffix_prod(shape.subrange(0, d_act + 1), start),
    decreases shape.len() - start,
{
    if start < shape.len() {
        lemma_suffix_prod_trailing_ones(shape, d_act, start + 1);
        if start > d_act {
            assert(shape[start] == 1usize);
            assert((1nat) * 1nat == 1nat);
        } else if start <= d_act {
            assert(shape.subrange(0, d_act + 1)[start] == shape[start]);
        }
    }
}

/// Generalized row/column coordinate lemma for any rightmost active dimension `d_act`
/// (`shape[d] == 1` for all `d > d_act`).
proof fn lemma_coord_at_row_col_at(
    shape: Seq<usize>,
    strides: Seq<nat>,
    d_act: int,
    r: nat,
    j: nat,
)
    requires
        0 <= d_act < shape.len(),
        strides.len() == shape.len(),
        forall|d: int| 0 <= d < shape.len() ==> #[trigger] shape[d] >= 1,
        forall|d: int| d_act < d < shape.len() ==> #[trigger] shape[d] == 1usize,
        j < shape[d_act] as nat,
    ensures
        ({
            let ndim = shape.len() as int;
            let last = shape[d_act] as nat;
            let row_base = r * last;
            let k = row_base + j;
            let c0 = Seq::new(shape.len(), |d: int| coord_at(row_base, shape, d));
            let ck = Seq::new(shape.len(), |d: int| coord_at(k, shape, d));
            coord_at(row_base, shape, d_act) == 0nat
                && coord_at(k, shape, d_act) == j
                && (forall|d: int| 0 <= d < d_act ==> coord_at(k, shape, d) == coord_at(row_base, shape, d))
                && (forall|d: int| d_act < d < ndim ==> coord_at(row_base, shape, d) == 0nat && coord_at(k, shape, d) == 0nat)
                && dot_from(ck, strides, 0) == dot_from(c0, strides, 0) + j * strides[d_act]
        }),
{
    let ndim = shape.len() as int;
    let last = shape[d_act] as nat;
    let row_base = r * last;
    let k = row_base + j;
    let pref = shape.subrange(0, d_act + 1);
    let pstrides = strides.subrange(0, d_act + 1);
    assert forall|d: int| 0 <= d < pref.len() implies #[trigger] pref[d] >= 1 by {
        assert(pref[d] == shape[d]);
    };
    lemma_coord_at_row_col(pref, pstrides, r, j);
    assert forall|d: int| 0 <= d < ndim implies
        (d <= d_act ==> coord_at(row_base, shape, d) == coord_at(row_base, pref, d)
            && coord_at(k, shape, d) == coord_at(k, pref, d))
        && (d > d_act ==> coord_at(row_base, shape, d) == 0nat && coord_at(k, shape, d) == 0nat)
    by {
        lemma_suffix_prod_trailing_ones(shape, d_act, d + 1);
        if d <= d_act {
            assert(pref[d] == shape[d]);
        } else {
            assert(shape[d] == 1usize);
        }
    };
    let c0 = Seq::new(shape.len(), |d: int| coord_at(row_base, shape, d));
    let ck = Seq::new(shape.len(), |d: int| coord_at(k, shape, d));
    assert(ck =~= c0.update(d_act, j));
    lemma_dot_from_update(c0, strides, 0, d_act, j);
    assert(c0[d_act] == 0nat);
    assert(0nat * strides[d_act] == 0nat) by (nonlinear_arith);
}

/// Generalized outer-axis odometer lemma for any rightmost active dimension `d_act`.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
proof fn lemma_odometer_next_row_at(
    coord: Seq<nat>,
    pshape: Seq<usize>,
    pstrides: Seq<nat>,
    d_act: int,
    r: nat,
    k: int,
)
    requires
        coord.len() == pshape.len(),
        pstrides.len() == pshape.len(),
        1 <= d_act < pshape.len(),
        0 <= k < d_act,
        forall|d: int| 0 <= d < pshape.len() ==> #[trigger] pshape[d] >= 1 && #[trigger] coord[d] < pshape[d],
        forall|d: int| d_act < d < pshape.len() ==> #[trigger] pshape[d] == 1usize,
        forall|d: int| 0 <= d < pshape.len() ==> #[trigger] coord[d] == coord_at(r * (pshape[d_act] as nat), pshape, d),
        coord[d_act] == 0nat,
        (r + 1) * (pshape[d_act] as nat) < shape_suffix_prod(pshape, 0),
        coord[k] + 1 < pshape[k],
        forall|d: int| k < d < d_act ==> #[trigger] coord[d] == pshape[d] - 1,
    ensures
        ({
            let last = pshape[d_act] as nat;
            let next_c = Seq::new(pshape.len(), |d: int|
                if d < k { coord[d] } else if d == k { coord[k] + 1 } else { 0nat });
            forall|d: int| 0 <= d < pshape.len() ==> next_c[d] == coord_at((r + 1) * last, pshape, d)
        }),
{
    let ndim = pshape.len() as int;
    let last = pshape[d_act] as nat;
    let pref = pshape.subrange(0, d_act + 1);
    let pcoord = coord.subrange(0, d_act + 1);
    let pstr = pstrides.subrange(0, d_act + 1);
    lemma_suffix_prod_trailing_ones(pshape, d_act, 0);
    assert(shape_suffix_prod(pshape, 0) == shape_suffix_prod(pref, 0));
    assert forall|d: int| #![auto] 0 <= d < pref.len() implies
        pref[d] >= 1 && pcoord[d] < pref[d]
    by {
        assert(pref[d] == pshape[d]);
        assert(pcoord[d] == coord[d]);
    };
    assert forall|d: int| 0 <= d < pref.len() implies
        #[trigger] pcoord[d] == coord_at(r * (pref[d_act] as nat), pref, d)
    by {
        assert(pref[d] == pshape[d]);
        assert(pcoord[d] == coord[d]);
        lemma_suffix_prod_trailing_ones(pshape, d_act, d + 1);
    };
    assert forall|d: int| k < d < d_act implies #[trigger] pcoord[d] == pref[d] - 1 by {
        assert(pcoord[d] == coord[d] && pref[d] == pshape[d]);
    };
    lemma_odometer_next_row(pcoord, pref, pstr, r, k);
    let pnext_c = Seq::new(pref.len(), |d: int|
        if d < k { pcoord[d] } else if d == k { pcoord[k] + 1 } else { 0nat });
    let next_c = Seq::new(pshape.len(), |d: int|
        if d < k { coord[d] } else if d == k { coord[k] + 1 } else { 0nat });
    assert forall|d: int| 0 <= d < ndim implies next_c[d] == coord_at((r + 1) * last, pshape, d) by {
        lemma_suffix_prod_trailing_ones(pshape, d_act, d + 1);
        if d <= d_act {
            assert(pref[d] == pshape[d]);
            assert(next_c[d] == pnext_c[d]);
            assert(pnext_c[d] == coord_at((r + 1) * last, pref, d));
            assert(coord_at((r + 1) * last, pshape, d) == coord_at((r + 1) * last, pref, d));
        } else {
            assert(pshape[d] == 1usize);
            assert(coord_at((r + 1) * last, pshape, d) == 0nat);
        }
    };
}

/// Step the tile odometer across outer axes `0..d_act` when `coord[d_act..ndim] == 0`
/// and `sc_shape[d_act + 1..ndim] == 1` (advancing from row `r` to row `r + 1`).
#[allow(clippy::too_many_arguments)]
fn step_tile_odometer_outer_at(
    coord: &mut Vec<usize>,
    cur_off: &mut usize,
    full_shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
    total_elems: usize,
    d_act: usize,
    Ghost(r): Ghost<nat>,
    Ghost(n): Ghost<nat>,
    Ghost(base_off): Ghost<nat>,
) -> (res: Result<(), LpcodecError>)
    requires
        1 <= d_act < full_shape@.len(),
        full_strides@.len() == full_shape@.len(),
        origin@.len() == full_shape@.len(),
        sc_shape@.len() == full_shape@.len(),
        old(coord)@.len() == full_shape@.len(),
        forall|d: int| d_act < d < full_shape@.len() ==> #[trigger] sc_shape@[d] == 1usize,
        forall|d: int| d_act <= d < full_shape@.len() ==> #[trigger] old(coord)@[d] == 0usize,
        sc_shape@[d_act as int] >= 1,
        (r + 1) * (sc_shape@[d_act as int] as nat) < n,
        base_off == dot_from(
            Seq::new(origin@.len(), |i: int| origin@[i] as nat),
            Seq::new(full_strides@.len(), |i: int| full_strides@[i] as nat),
            0,
        ),
        *old(cur_off) as nat == base_off + dot_from(
            Seq::new(old(coord)@.len(), |i: int| old(coord)@[i] as nat),
            Seq::new(full_strides@.len(), |i: int| full_strides@[i] as nat),
            0,
        ),
        (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
            && n == shape_suffix_prod(sc_shape@, 0)) ==> (
            forall|i: int| 0 <= i < full_shape@.len() ==> old(coord)@[i] < sc_shape@[i]
                && old(coord)@[i] as nat == coord_at(r * (sc_shape@[d_act as int] as nat), sc_shape@, i)
        ),
    ensures
        final(coord)@.len() == full_shape@.len(),
        forall|d: int| d_act <= d < full_shape@.len() ==> #[trigger] final(coord)@[d] == 0usize,
        (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
            && n == shape_suffix_prod(sc_shape@, 0)) ==> res.is_ok(),
        match res {
            Ok(()) => {
                *final(cur_off) as nat == base_off + dot_from(
                    Seq::new(final(coord)@.len(), |i: int| final(coord)@[i] as nat),
                    Seq::new(full_strides@.len(), |i: int| full_strides@[i] as nat),
                    0,
                )
                && ((tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
                    && n == shape_suffix_prod(sc_shape@, 0)) ==>
                    forall|i: int| 0 <= i < full_shape@.len() ==> final(coord)@[i] < sc_shape@[i]
                        && final(coord)@[i] as nat == coord_at((r + 1) * (sc_shape@[d_act as int] as nat), sc_shape@, i))
            }
            Err(_) => true,
        },
{
    let ndim = full_shape.len();
    let ghost last: nat = sc_shape@[d_act as int] as nat;
    let ghost row_base: nat = r * last;
    let ghost next_base: nat = (r + 1) * last;
    let ghost tv = tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
        && n == shape_suffix_prod(sc_shape@, 0);
    let ghost strides_nat = Seq::new(ndim as nat, |i: int| full_strides@[i] as nat);
    let ghost origin_nat = Seq::new(ndim as nat, |i: int| origin@[i] as nat);
    let ghost orig_coord = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
    proof { reveal(tile_valid_spec); }

    let mut dd: usize = d_act;
    let mut broke = false;
    while dd > 0 && !broke
        invariant
            0 <= dd <= d_act,
            1 <= d_act < ndim,
            ndim == full_shape@.len(),
            origin@.len() == ndim,
            coord@.len() == ndim,
            forall|d: int| d_act <= d < ndim ==> #[trigger] coord@[d] == 0usize,
            forall|d: int| d_act <= d < ndim ==> #[trigger] orig_coord[d] == 0nat,
            forall|d: int| d_act < d < ndim ==> #[trigger] sc_shape@[d] == 1usize,
            orig_coord.len() == ndim,
            full_strides@.len() == ndim,
            sc_shape@.len() == ndim,
            last == sc_shape@[d_act as int] as nat,
            last >= 1,
            row_base == r * last,
            next_base == (r + 1) * last,
            next_base < n,
            strides_nat =~= Seq::new(ndim as nat, |i: int| full_strides@[i] as nat),
            origin_nat =~= Seq::new(ndim as nat, |i: int| origin@[i] as nat),
            base_off == dot_from(origin_nat, strides_nat, 0),
            *cur_off as nat == base_off + dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), strides_nat, 0),
            tv == (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
                && n == shape_suffix_prod(sc_shape@, 0)),
            tv ==> (
                n == shape_suffix_prod(sc_shape@, 0)
                && total_elems as nat == shape_suffix_prod(full_shape@, 0)
                && (forall|d: int| #![trigger full_strides@[d]] #![trigger shape_suffix_prod(full_shape@, d + 1)]
                    0 <= d < ndim ==> full_strides@[d] as nat == shape_suffix_prod(full_shape@, d + 1))
                && (forall|d: int| #![trigger sc_shape@[d]] #![trigger origin@[d]] #![trigger full_shape@[d]]
                    0 <= d < ndim ==> sc_shape@[d] >= 1 && (origin@[d] as nat) + (sc_shape@[d] as nat) <= (full_shape@[d] as nat))
                && (forall|i: int| 0 <= i < ndim ==> orig_coord[i] < sc_shape@[i] && orig_coord[i] == coord_at(row_base, sc_shape@, i))
            ),
            !broke ==> (
                (forall|i: int| 0 <= i < dd ==> coord@[i] as nat == orig_coord[i])
                && (forall|i: int| dd <= i < ndim ==> coord@[i] == 0usize)
                && (tv ==> forall|i: int| dd <= i < d_act ==> orig_coord[i] == sc_shape@[i] - 1)
            ),
            broke ==> (tv ==> (
                forall|i: int| 0 <= i < ndim ==> coord@[i] < sc_shape@[i] && coord@[i] as nat == coord_at(next_base, sc_shape@, i)
            )),
        decreases dd,
    {
        dd -= 1;
        if sc_shape[dd] > 0 && coord[dd] < sc_shape[dd] - 1 {
            let old_c = coord[dd];
            let step = full_strides[dd];
            let ghost c_before = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
            if *cur_off > usize::MAX - step {
                proof {
                    if tv {
                        let c_after = c_before.update(dd as int, (old_c + 1) as nat);
                        lemma_dot_from_update(c_before, strides_nat, 0, dd as int, (old_c + 1) as nat);
                        assert(((old_c + 1) as nat) * strides_nat[dd as int]
                            == (old_c as nat) * strides_nat[dd as int] + strides_nat[dd as int]) by (nonlinear_arith);
                        lemma_odometer_next_row_at(orig_coord, sc_shape@, strides_nat, d_act as int, r, dd as int);
                        let expected_c = Seq::new(ndim as nat, |d: int|
                            if d < dd as int { orig_coord[d] } else if d == dd as int { orig_coord[dd as int] + 1 } else { 0nat });
                        assert(c_after =~= expected_c);
                        assert forall|i: int| 0 <= i < ndim implies c_after[i] == coord_at(next_base, sc_shape@, i) by {
                            assert(c_after[i] == expected_c[i]);
                        };
                        lemma_dot_from_add(origin_nat, c_after, strides_nat, 0);
                        assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + c_after[i])
                            =~= tile_global_coord(origin@, sc_shape@, next_base));
                        assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                        assert((*cur_off as nat) + (step as nat) == tile_global_idx(full_shape@, origin@, sc_shape@, next_base));
                        lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, next_base);
                        assert(false);
                    }
                }
                return Err(LpcodecError::InvalidHeader("tile step overflow"));
            }
            coord.set(dd, old_c + 1);
            *cur_off += step;
            broke = true;
            proof {
                let c_after = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                assert(c_after =~= c_before.update(dd as int, (old_c + 1) as nat));
                lemma_dot_from_update(c_before, strides_nat, 0, dd as int, (old_c + 1) as nat);
                assert(((old_c + 1) as nat) * strides_nat[dd as int]
                    == (old_c as nat) * strides_nat[dd as int] + strides_nat[dd as int]) by (nonlinear_arith);
                if tv {
                    lemma_odometer_next_row_at(orig_coord, sc_shape@, strides_nat, d_act as int, r, dd as int);
                    let expected_c = Seq::new(ndim as nat, |d: int|
                        if d < dd as int { orig_coord[d] } else if d == dd as int { orig_coord[dd as int] + 1 } else { 0nat });
                    assert(c_after =~= expected_c);
                    assert forall|i: int| 0 <= i < ndim implies coord@[i] < sc_shape@[i] && coord@[i] as nat == coord_at(next_base, sc_shape@, i) by {
                        assert(coord@[i] as nat == expected_c[i]);
                    };
                }
            }
        } else {
            let old_c = coord[dd];
            let step = full_strides[dd];
            let ghost c_before = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
            let back = if old_c == 0 || step == 0 {
                0usize
            } else if old_c > usize::MAX / step {
                proof {
                    lemma_dot_from_term_le(c_before, strides_nat, 0, dd as int);
                    assert((old_c as nat) * (step as nat) > usize::MAX as nat) by (nonlinear_arith)
                        requires step > 0, old_c > usize::MAX / step;
                    assert(false);
                }
                return Err(LpcodecError::InvalidHeader("tile rollback overflow"));
            } else {
                proof {
                    assert(old_c * step <= usize::MAX) by (nonlinear_arith)
                        requires step > 0, old_c <= usize::MAX / step;
                }
                old_c * step
            };
            if back > *cur_off {
                proof {
                    lemma_dot_from_term_le(c_before, strides_nat, 0, dd as int);
                    assert(back as nat == (old_c as nat) * (step as nat)) by (nonlinear_arith)
                        requires (old_c == 0 || step == 0) ==> back == 0,
                                 (old_c > 0 && step > 0) ==> back == old_c * step;
                    assert(false);
                }
                return Err(LpcodecError::InvalidHeader("tile offset underflow"));
            }
            *cur_off -= back;
            coord.set(dd, 0);
            proof {
                let c_after = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                assert(c_after =~= c_before.update(dd as int, 0nat));
                lemma_dot_from_update(c_before, strides_nat, 0, dd as int, 0nat);
                assert(back as nat == (old_c as nat) * strides_nat[dd as int]) by (nonlinear_arith)
                    requires (old_c == 0 || step == 0) ==> back == 0,
                             (old_c > 0 && step > 0) ==> back == old_c * step,
                             strides_nat[dd as int] == step as nat;
            }
        }
    }
    proof {
        if !broke && tv {
            let end_idx = (row_base + last - 1) as nat;
            assert(end_idx + 1 == next_base) by (nonlinear_arith)
                requires row_base == r * last, next_base == (r + 1) * last, last >= 1, end_idx == (row_base + last - 1) as nat;
            let end_coord = orig_coord.update(d_act as int, (last - 1) as nat);
            lemma_coord_at_row_col_at(sc_shape@, strides_nat, d_act as int, r, (last - 1) as nat);
            assert(end_coord =~= Seq::new(ndim as nat, |i: int| coord_at(end_idx, sc_shape@, i)));
            assert forall|i: int| 0 <= i < ndim implies end_coord[i] == sc_shape@[i] - 1 by {
                if i < d_act as int {
                    assert(orig_coord[i] == sc_shape@[i] - 1);
                } else if i == d_act as int {
                    assert(end_coord[i] == (last - 1) as nat);
                } else {
                    assert(sc_shape@[i] == 1usize && orig_coord[i] == 0nat);
                }
            };
            lemma_odometer_tail_max(end_coord, sc_shape@, 0);
            lemma_mixed_radix_reconstruct(end_idx, sc_shape@, 0);
            vstd::arithmetic::div_mod::lemma_small_mod(end_idx, n);
            assert(false);
        }
    }
    Ok(())
}

/// Dtype-specialized strided row reader (for tiles with trailing unit dimensions `sc_shape[d] == 1`).
fn read_strided_row(
    data: &[u8],
    dtype: Dtype,
    start_elem: usize,
    step: usize,
    count: usize,
    out: &mut Vec<u64>,
)
    requires
        step >= 1,
        count >= 2,
        ((start_elem as nat) + ((count - 1) as nat) * (step as nat) + 1) * (dtype.byte_width_spec() as nat) <= data@.len(),
    ensures
        final(out)@.len() == old(out)@.len() + count,
        forall|k: int| 0 <= k < old(out)@.len() ==> final(out)@[k] == old(out)@[k],
        forall|j: int| 0 <= j < count ==> (
            #[trigger] final(out)@[old(out)@.len() + j]
                == le_bytes_to_u64_spec(data@, dtype, (start_elem as int + j * (step as int)) * (dtype.byte_width_spec() as int))
            && (final(out)@[old(out)@.len() + j] & dtype.width_mask_spec()) == final(out)@[old(out)@.len() + j]
        ),
{
    let dlen = data.len();
    let bw = dtype.byte_width();
    let ghost old_len = out@.len();
    proof {
        assert((start_elem as nat) * (bw as nat) <= dlen
            && (step as nat) * (bw as nat) <= dlen) by (nonlinear_arith)
            requires step >= 1, count >= 2, bw >= 1,
                     ((start_elem as nat) + ((count - 1) as nat) * (step as nat) + 1) * (bw as nat) <= dlen;
    }
    let byte_step: usize = step * bw;
    match dtype {
        Dtype::I8 | Dtype::U8 => {
            proof {
                assert(bw == 1);
                assert(byte_step == step && ((start_elem as nat) + ((count - 1) as nat) * (step as nat) + 1) * 1nat == (start_elem as nat) + ((count - 1) as nat) * (step as nat) + 1) by (nonlinear_arith)
                    requires bw == 1, byte_step == step * bw;
            }
            let mut off: usize = start_elem;
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    matches!(dtype, Dtype::I8 | Dtype::U8),
                    bw == 1,
                    step >= 1,
                    byte_step == step,
                    dlen == data@.len(),
                    (start_elem as nat) + ((count - 1) as nat) * (step as nat) + 1 <= dlen,
                    j < count ==> off as nat == (start_elem as nat) + (j as nat) * (step as nat),
                    out@.len() == old_len + j,
                    forall|k: int| 0 <= k < old_len ==> out@[k] == old(out)@[k],
                    forall|q: int| 0 <= q < j ==> (
                        #[trigger] out@[old_len + q] == le_bytes_to_u64_spec(data@, dtype, start_elem as int + q * (step as int))
                        && (out@[old_len + q] & dtype.width_mask_spec()) == out@[old_len + q]
                    ),
                decreases count - j,
            {
                proof {
                    assert((off as nat) < dlen) by (nonlinear_arith)
                        requires j < count, step >= 1,
                                 off as nat == (start_elem as nat) + (j as nat) * (step as nat),
                                 (start_elem as nat) + ((count - 1) as nat) * (step as nat) + 1 <= dlen;
                }
                let v = data[off] as u64;
                let ghost pre = out@;
                out.push(v);
                proof {
                    assert((v & 0xFFu64) == v) by (bit_vector) requires v < 256u64;
                    assert(dtype.width_mask_spec() == 0xFFu64);
                    assert forall|q: int| 0 <= q < j + 1 implies (
                        #[trigger] out@[old_len + q] == le_bytes_to_u64_spec(data@, dtype, start_elem as int + q * (step as int))
                        && (out@[old_len + q] & dtype.width_mask_spec()) == out@[old_len + q]
                    ) by {
                        if q < j {
                            assert(out@[old_len + q] == pre[old_len + q]);
                        }
                    };
                }
                if j + 1 < count {
                    proof {
                        assert((off as nat) + (byte_step as nat) == (start_elem as nat) + ((j + 1) as nat) * (step as nat)
                            && (off as nat) + (byte_step as nat) < dlen) by (nonlinear_arith)
                            requires j + 1 < count, step >= 1, byte_step == step,
                                     off as nat == (start_elem as nat) + (j as nat) * (step as nat),
                                     (start_elem as nat) + ((count - 1) as nat) * (step as nat) + 1 <= dlen;
                    }
                    off += byte_step;
                }
                j += 1;
            }
            proof {
                assert forall|q: int| 0 <= q < count implies (
                    #[trigger] out@[old_len + q]
                        == le_bytes_to_u64_spec(data@, dtype, (start_elem as int + q * (step as int)) * (dtype.byte_width_spec() as int))
                ) by {
                    assert((start_elem as int + q * (step as int)) * 1int == start_elem as int + q * (step as int));
                };
            }
        }
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            let mut off: usize = start_elem * 2;
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    matches!(dtype, Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16),
                    bw == 2,
                    step >= 1,
                    byte_step == step * 2,
                    dlen == data@.len(),
                    ((start_elem as nat) + ((count - 1) as nat) * (step as nat) + 1) * 2 <= dlen,
                    j < count ==> off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 2,
                    out@.len() == old_len + j,
                    forall|k: int| 0 <= k < old_len ==> out@[k] == old(out)@[k],
                    forall|q: int| 0 <= q < j ==> (
                        #[trigger] out@[old_len + q] == le_bytes_to_u64_spec(data@, dtype, (start_elem as int + q * (step as int)) * 2)
                        && (out@[old_len + q] & dtype.width_mask_spec()) == out@[old_len + q]
                    ),
                decreases count - j,
            {
                proof {
                    assert((off as nat) + 2 <= dlen) by (nonlinear_arith)
                        requires j < count, step >= 1,
                                 off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 2,
                                 ((start_elem as nat) + ((count - 1) as nat) * (step as nat) + 1) * 2 <= dlen;
                }
                let b0 = data[off] as u64;
                let b1 = data[off + 1] as u64;
                let v = b0 | (b1 << 8);
                let ghost pre = out@;
                out.push(v);
                proof {
                    assert((v & 0xFFFFu64) == v) by (bit_vector)
                        requires b0 < 256u64, b1 < 256u64, v == (b0 | (b1 << 8u64));
                    assert(dtype.width_mask_spec() == 0xFFFFu64);
                    assert forall|q: int| 0 <= q < j + 1 implies (
                        #[trigger] out@[old_len + q] == le_bytes_to_u64_spec(data@, dtype, (start_elem as int + q * (step as int)) * 2)
                        && (out@[old_len + q] & dtype.width_mask_spec()) == out@[old_len + q]
                    ) by {
                        if q < j {
                            assert(out@[old_len + q] == pre[old_len + q]);
                        }
                    };
                }
                if j + 1 < count {
                    proof {
                        assert((off as nat) + (byte_step as nat) == ((start_elem as nat) + ((j + 1) as nat) * (step as nat)) * 2
                            && (off as nat) + (byte_step as nat) < dlen) by (nonlinear_arith)
                            requires j + 1 < count, step >= 1, byte_step == step * 2,
                                     off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 2,
                                     ((start_elem as nat) + ((count - 1) as nat) * (step as nat) + 1) * 2 <= dlen;
                    }
                    off += byte_step;
                }
                j += 1;
            }
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => {
            let mut off: usize = start_elem * 4;
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    matches!(dtype, Dtype::I32 | Dtype::U32 | Dtype::F32),
                    bw == 4,
                    step >= 1,
                    byte_step == step * 4,
                    dlen == data@.len(),
                    ((start_elem as nat) + ((count - 1) as nat) * (step as nat) + 1) * 4 <= dlen,
                    j < count ==> off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 4,
                    out@.len() == old_len + j,
                    forall|k: int| 0 <= k < old_len ==> out@[k] == old(out)@[k],
                    forall|q: int| 0 <= q < j ==> (
                        #[trigger] out@[old_len + q] == le_bytes_to_u64_spec(data@, dtype, (start_elem as int + q * (step as int)) * 4)
                        && (out@[old_len + q] & dtype.width_mask_spec()) == out@[old_len + q]
                    ),
                decreases count - j,
            {
                proof {
                    assert((off as nat) + 4 <= dlen) by (nonlinear_arith)
                        requires j < count, step >= 1,
                                 off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 4,
                                 ((start_elem as nat) + ((count - 1) as nat) * (step as nat) + 1) * 4 <= dlen;
                }
                let b0 = data[off] as u64;
                let b1 = data[off + 1] as u64;
                let b2 = data[off + 2] as u64;
                let b3 = data[off + 3] as u64;
                let v = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                let ghost pre = out@;
                out.push(v);
                proof {
                    assert((v & 0xFFFF_FFFFu64) == v) by (bit_vector)
                        requires b0 < 256u64, b1 < 256u64, b2 < 256u64, b3 < 256u64,
                                 v == (b0 | (b1 << 8u64) | (b2 << 16u64) | (b3 << 24u64));
                    assert(dtype.width_mask_spec() == 0xFFFF_FFFFu64);
                    assert forall|q: int| 0 <= q < j + 1 implies (
                        #[trigger] out@[old_len + q] == le_bytes_to_u64_spec(data@, dtype, (start_elem as int + q * (step as int)) * 4)
                        && (out@[old_len + q] & dtype.width_mask_spec()) == out@[old_len + q]
                    ) by {
                        if q < j {
                            assert(out@[old_len + q] == pre[old_len + q]);
                        }
                    };
                }
                if j + 1 < count {
                    proof {
                        assert((off as nat) + (byte_step as nat) == ((start_elem as nat) + ((j + 1) as nat) * (step as nat)) * 4
                            && (off as nat) + (byte_step as nat) < dlen) by (nonlinear_arith)
                            requires j + 1 < count, step >= 1, byte_step == step * 4,
                                     off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 4,
                                     ((start_elem as nat) + ((count - 1) as nat) * (step as nat) + 1) * 4 <= dlen;
                    }
                    off += byte_step;
                }
                j += 1;
            }
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 => {
            let mut off: usize = start_elem * 8;
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    matches!(dtype, Dtype::I64 | Dtype::U64 | Dtype::F64),
                    bw == 8,
                    step >= 1,
                    byte_step == step * 8,
                    dlen == data@.len(),
                    ((start_elem as nat) + ((count - 1) as nat) * (step as nat) + 1) * 8 <= dlen,
                    j < count ==> off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 8,
                    out@.len() == old_len + j,
                    forall|k: int| 0 <= k < old_len ==> out@[k] == old(out)@[k],
                    forall|q: int| 0 <= q < j ==> (
                        #[trigger] out@[old_len + q] == le_bytes_to_u64_spec(data@, dtype, (start_elem as int + q * (step as int)) * 8)
                        && (out@[old_len + q] & dtype.width_mask_spec()) == out@[old_len + q]
                    ),
                decreases count - j,
            {
                proof {
                    assert((off as nat) + 8 <= dlen) by (nonlinear_arith)
                        requires j < count, step >= 1,
                                 off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 8,
                                 ((start_elem as nat) + ((count - 1) as nat) * (step as nat) + 1) * 8 <= dlen;
                }
                let b0 = data[off] as u64;
                let b1 = data[off + 1] as u64;
                let b2 = data[off + 2] as u64;
                let b3 = data[off + 3] as u64;
                let b4 = data[off + 4] as u64;
                let b5 = data[off + 5] as u64;
                let b6 = data[off + 6] as u64;
                let b7 = data[off + 7] as u64;
                let v = b0
                    | (b1 << 8)
                    | (b2 << 16)
                    | (b3 << 24)
                    | (b4 << 32)
                    | (b5 << 40)
                    | (b6 << 48)
                    | (b7 << 56);
                let ghost pre = out@;
                out.push(v);
                proof {
                    assert((v & 0xFFFF_FFFF_FFFF_FFFFu64) == v) by (bit_vector);
                    assert(dtype.width_mask_spec() == 0xFFFF_FFFF_FFFF_FFFFu64);
                    assert forall|q: int| 0 <= q < j + 1 implies (
                        #[trigger] out@[old_len + q] == le_bytes_to_u64_spec(data@, dtype, (start_elem as int + q * (step as int)) * 8)
                        && (out@[old_len + q] & dtype.width_mask_spec()) == out@[old_len + q]
                    ) by {
                        if q < j {
                            assert(out@[old_len + q] == pre[old_len + q]);
                        }
                    };
                }
                if j + 1 < count {
                    proof {
                        assert((off as nat) + (byte_step as nat) == ((start_elem as nat) + ((j + 1) as nat) * (step as nat)) * 8
                            && (off as nat) + (byte_step as nat) < dlen) by (nonlinear_arith)
                            requires j + 1 < count, step >= 1, byte_step == step * 8,
                                     off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 8,
                                     ((start_elem as nat) + ((count - 1) as nat) * (step as nat) + 1) * 8 <= dlen;
                    }
                    off += byte_step;
                }
                j += 1;
            }
        }
    }
}

pub open spec fn strided_pos_spec(start: int, step: int, q: int) -> int {
    start + q * step
}

/// Dtype-specialized strided row writer (for tiles with trailing unit dimensions `sc_shape[d] == 1`).
#[allow(clippy::too_many_arguments)]
fn write_strided_row(
    dst: &mut Vec<u8>,
    dtype: Dtype,
    start_elem: usize,
    step: usize,
    raw: &[u64],
    raw_start: usize,
    count: usize,
    total_elems: usize,
)
    requires
        step >= 1,
        count >= 2,
        raw_start + count <= raw@.len(),
        old(dst)@.len() == total_elems * dtype.byte_width_spec(),
        (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
    ensures
        final(dst)@.len() == old(dst)@.len(),
        forall|j: int| 0 <= j < count ==>
            le_bytes_to_u64_spec(final(dst)@, dtype, (start_elem as int + j * (step as int)) * (dtype.byte_width_spec() as int))
                == (#[trigger] raw@[raw_start as int + j] & dtype.width_mask_spec()),
        forall|g: nat| #![trigger le_bytes_to_u64_spec(final(dst)@, dtype, (g as int) * (dtype.byte_width_spec() as int))]
            g < total_elems as nat
            && (forall|q: int| 0 <= q < count ==> g as int != #[trigger] strided_pos_spec(start_elem as int, step as int, q)) ==>
            le_bytes_to_u64_spec(final(dst)@, dtype, (g as int) * (dtype.byte_width_spec() as int))
                == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * (dtype.byte_width_spec() as int)),
{
    let dst_len_u = dst.len();
    let raw_len_u = raw.len();
    let bw = dtype.byte_width();
    let ghost dst_len = dst@.len();
    proof {
        assert((start_elem as nat) * (bw as nat) <= dst_len
            && (step as nat) * (bw as nat) <= dst_len) by (nonlinear_arith)
            requires step >= 1, count >= 2, bw >= 1,
                     (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
                     dst_len == total_elems * bw;
    }
    let byte_step: usize = step * bw;
    match dtype {
        Dtype::I8 | Dtype::U8 => {
            proof {
                assert(bw == 1);
                assert(byte_step == step && dst_len == total_elems as int) by (nonlinear_arith)
                    requires bw == 1, byte_step == step * bw, dst_len == total_elems * bw;
            }
            let mut off: usize = start_elem;
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    matches!(dtype, Dtype::I8 | Dtype::U8),
                    bw == 1,
                    step >= 1,
                    byte_step == step,
                    dst_len == dst_len_u as int,
                    dst_len == total_elems,
                    raw_len_u == raw@.len(),
                    raw_start + count <= raw_len_u,
                    (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
                    j < count ==> off as nat == (start_elem as nat) + (j as nat) * (step as nat),
                    dst@.len() == dst_len,
                    forall|q: int| 0 <= q < j ==>
                        le_bytes_to_u64_spec(dst@, dtype, start_elem as int + q * (step as int))
                            == (#[trigger] raw@[raw_start as int + q] & dtype.width_mask_spec()),
                    forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, g as int)]
                        g < total_elems as nat
                        && (forall|q: int| 0 <= q < j ==> g as int != #[trigger] strided_pos_spec(start_elem as int, step as int, q)) ==>
                        le_bytes_to_u64_spec(dst@, dtype, g as int)
                            == le_bytes_to_u64_spec(old(dst)@, dtype, g as int),
                decreases count - j,
            {
                proof {
                    assert((off as nat) < total_elems as nat) by (nonlinear_arith)
                        requires j < count, step >= 1,
                                 off as nat == (start_elem as nat) + (j as nat) * (step as nat),
                                 (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat;
                }
                let v = raw[raw_start + j];
                #[cfg_attr(verus_only, verifier::truncate)]
                let b0 = v as u8;
                let ghost pre = dst@;
                dst.set(off, b0);
                proof {
                    assert((b0 as u64) == (v & 0xFFu64)) by (bit_vector) requires b0 == (v as u8);
                    assert forall|q: int| 0 <= q < j + 1 implies
                        le_bytes_to_u64_spec(dst@, dtype, start_elem as int + q * (step as int))
                            == (#[trigger] raw@[raw_start as int + q] & dtype.width_mask_spec())
                    by {
                        if q < j {
                            assert(start_elem as int + q * (step as int) < off as int) by (nonlinear_arith)
                                requires 0 <= q < j, step >= 1, off as int == start_elem as int + (j as int) * (step as int);
                            lemma_le_bytes_frame(pre, dst@, dtype, start_elem as int + q * (step as int), off as int, (off + 1) as int);
                        }
                    };
                    assert forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, g as int)]
                        g < total_elems as nat
                        && (forall|q: int| 0 <= q < j + 1 ==> g as int != #[trigger] strided_pos_spec(start_elem as int, step as int, q))
                    implies le_bytes_to_u64_spec(dst@, dtype, g as int)
                        == le_bytes_to_u64_spec(old(dst)@, dtype, g as int)
                    by {
                        assert(g as int != strided_pos_spec(start_elem as int, step as int, j as int));
                        lemma_le_bytes_frame(pre, dst@, dtype, g as int, off as int, (off + 1) as int);
                    };
                }
                if j + 1 < count {
                    proof {
                        assert((off as nat) + (byte_step as nat) == (start_elem as nat) + ((j + 1) as nat) * (step as nat)
                            && (off as nat) + (byte_step as nat) < total_elems as nat) by (nonlinear_arith)
                            requires j + 1 < count, step >= 1, byte_step == step,
                                     off as nat == (start_elem as nat) + (j as nat) * (step as nat),
                                     (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat;
                    }
                    off += byte_step;
                }
                j += 1;
            }
        }
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            let mut off: usize = start_elem * 2;
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    matches!(dtype, Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16),
                    bw == 2,
                    step >= 1,
                    byte_step == step * 2,
                    dst_len == dst_len_u as int,
                    dst_len == total_elems * 2,
                    raw_len_u == raw@.len(),
                    raw_start + count <= raw_len_u,
                    (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
                    j < count ==> off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 2,
                    dst@.len() == dst_len,
                    forall|q: int| 0 <= q < j ==>
                        le_bytes_to_u64_spec(dst@, dtype, (start_elem as int + q * (step as int)) * 2)
                            == (#[trigger] raw@[raw_start as int + q] & dtype.width_mask_spec()),
                    forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * 2)]
                        g < total_elems as nat
                        && (forall|q: int| 0 <= q < j ==> g as int != #[trigger] strided_pos_spec(start_elem as int, step as int, q)) ==>
                        le_bytes_to_u64_spec(dst@, dtype, (g as int) * 2)
                            == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * 2),
                decreases count - j,
            {
                proof {
                    assert((off as nat) + 2 <= dst_len as nat) by (nonlinear_arith)
                        requires j < count, step >= 1,
                                 off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 2,
                                 (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
                                 dst_len == total_elems * 2;
                }
                let v = raw[raw_start + j];
                #[cfg_attr(verus_only, verifier::truncate)]
                let b0 = v as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b1 = (v >> 8) as u8;
                let ghost pre = dst@;
                dst.set(off, b0);
                dst.set(off + 1, b1);
                proof {
                    assert(((b0 as u64) | ((b1 as u64) << 8u64)) == (v & 0xFFFFu64)) by (bit_vector)
                        requires b0 == (v as u8), b1 == ((v >> 8u64) as u8);
                    assert forall|q: int| 0 <= q < j + 1 implies
                        le_bytes_to_u64_spec(dst@, dtype, (start_elem as int + q * (step as int)) * 2)
                            == (#[trigger] raw@[raw_start as int + q] & dtype.width_mask_spec())
                    by {
                        if q < j {
                            assert((start_elem as int + q * (step as int)) * 2 + 2 <= off as int) by (nonlinear_arith)
                                requires 0 <= q < j, step >= 1, off as int == (start_elem as int + (j as int) * (step as int)) * 2;
                            lemma_le_bytes_frame(pre, dst@, dtype, start_elem as int + q * (step as int), off as int, (off + 2) as int);
                        }
                    };
                    assert forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * 2)]
                        g < total_elems as nat
                        && (forall|q: int| 0 <= q < j + 1 ==> g as int != #[trigger] strided_pos_spec(start_elem as int, step as int, q))
                    implies le_bytes_to_u64_spec(dst@, dtype, (g as int) * 2)
                        == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * 2)
                    by {
                        assert(g as int != strided_pos_spec(start_elem as int, step as int, j as int));
                        assert((g as int) * 2 + 2 <= off as int || (off + 2) as int <= (g as int) * 2) by (nonlinear_arith)
                            requires g as int != start_elem as int + (j as int) * (step as int),
                                     off as int == (start_elem as int + (j as int) * (step as int)) * 2;
                        lemma_le_bytes_frame(pre, dst@, dtype, g as int, off as int, (off + 2) as int);
                    };
                }
                if j + 1 < count {
                    proof {
                        assert((off as nat) + (byte_step as nat) == ((start_elem as nat) + ((j + 1) as nat) * (step as nat)) * 2
                            && (off as nat) + (byte_step as nat) < dst_len as nat) by (nonlinear_arith)
                            requires j + 1 < count, step >= 1, byte_step == step * 2,
                                     off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 2,
                                     (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
                                     dst_len == total_elems * 2;
                    }
                    off += byte_step;
                }
                j += 1;
            }
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => {
            let mut off: usize = start_elem * 4;
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    matches!(dtype, Dtype::I32 | Dtype::U32 | Dtype::F32),
                    bw == 4,
                    step >= 1,
                    byte_step == step * 4,
                    dst_len == dst_len_u as int,
                    dst_len == total_elems * 4,
                    raw_len_u == raw@.len(),
                    raw_start + count <= raw_len_u,
                    (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
                    j < count ==> off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 4,
                    dst@.len() == dst_len,
                    forall|q: int| 0 <= q < j ==>
                        le_bytes_to_u64_spec(dst@, dtype, (start_elem as int + q * (step as int)) * 4)
                            == (#[trigger] raw@[raw_start as int + q] & dtype.width_mask_spec()),
                    forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * 4)]
                        g < total_elems as nat
                        && (forall|q: int| 0 <= q < j ==> g as int != #[trigger] strided_pos_spec(start_elem as int, step as int, q)) ==>
                        le_bytes_to_u64_spec(dst@, dtype, (g as int) * 4)
                            == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * 4),
                decreases count - j,
            {
                proof {
                    assert((off as nat) + 4 <= dst_len as nat) by (nonlinear_arith)
                        requires j < count, step >= 1,
                                 off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 4,
                                 (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
                                 dst_len == total_elems * 4;
                }
                let v = raw[raw_start + j];
                #[cfg_attr(verus_only, verifier::truncate)]
                let b0 = v as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b1 = (v >> 8) as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b2 = (v >> 16) as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b3 = (v >> 24) as u8;
                let ghost pre = dst@;
                dst.set(off, b0);
                dst.set(off + 1, b1);
                dst.set(off + 2, b2);
                dst.set(off + 3, b3);
                proof {
                    assert(((b0 as u64) | ((b1 as u64) << 8u64) | ((b2 as u64) << 16u64) | ((b3 as u64) << 24u64))
                        == (v & 0xFFFF_FFFFu64)) by (bit_vector)
                        requires b0 == (v as u8), b1 == ((v >> 8u64) as u8),
                                 b2 == ((v >> 16u64) as u8), b3 == ((v >> 24u64) as u8);
                    assert forall|q: int| 0 <= q < j + 1 implies
                        le_bytes_to_u64_spec(dst@, dtype, (start_elem as int + q * (step as int)) * 4)
                            == (#[trigger] raw@[raw_start as int + q] & dtype.width_mask_spec())
                    by {
                        if q < j {
                            assert((start_elem as int + q * (step as int)) * 4 + 4 <= off as int) by (nonlinear_arith)
                                requires 0 <= q < j, step >= 1, off as int == (start_elem as int + (j as int) * (step as int)) * 4;
                            lemma_le_bytes_frame(pre, dst@, dtype, start_elem as int + q * (step as int), off as int, (off + 4) as int);
                        }
                    };
                    assert forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * 4)]
                        g < total_elems as nat
                        && (forall|q: int| 0 <= q < j + 1 ==> g as int != #[trigger] strided_pos_spec(start_elem as int, step as int, q))
                    implies le_bytes_to_u64_spec(dst@, dtype, (g as int) * 4)
                        == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * 4)
                    by {
                        assert(g as int != strided_pos_spec(start_elem as int, step as int, j as int));
                        assert((g as int) * 4 + 4 <= off as int || (off + 4) as int <= (g as int) * 4) by (nonlinear_arith)
                            requires g as int != start_elem as int + (j as int) * (step as int),
                                     off as int == (start_elem as int + (j as int) * (step as int)) * 4;
                        lemma_le_bytes_frame(pre, dst@, dtype, g as int, off as int, (off + 4) as int);
                    };
                }
                if j + 1 < count {
                    proof {
                        assert((off as nat) + (byte_step as nat) == ((start_elem as nat) + ((j + 1) as nat) * (step as nat)) * 4
                            && (off as nat) + (byte_step as nat) < dst_len as nat) by (nonlinear_arith)
                            requires j + 1 < count, step >= 1, byte_step == step * 4,
                                     off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 4,
                                     (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
                                     dst_len == total_elems * 4;
                    }
                    off += byte_step;
                }
                j += 1;
            }
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 => {
            let mut off: usize = start_elem * 8;
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    matches!(dtype, Dtype::I64 | Dtype::U64 | Dtype::F64),
                    bw == 8,
                    step >= 1,
                    byte_step == step * 8,
                    dst_len == dst_len_u as int,
                    dst_len == total_elems * 8,
                    raw_len_u == raw@.len(),
                    raw_start + count <= raw_len_u,
                    (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
                    j < count ==> off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 8,
                    dst@.len() == dst_len,
                    forall|q: int| 0 <= q < j ==>
                        le_bytes_to_u64_spec(dst@, dtype, (start_elem as int + q * (step as int)) * 8)
                            == (#[trigger] raw@[raw_start as int + q] & dtype.width_mask_spec()),
                    forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * 8)]
                        g < total_elems as nat
                        && (forall|q: int| 0 <= q < j ==> g as int != #[trigger] strided_pos_spec(start_elem as int, step as int, q)) ==>
                        le_bytes_to_u64_spec(dst@, dtype, (g as int) * 8)
                            == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * 8),
                decreases count - j,
            {
                proof {
                    assert((off as nat) + 8 <= dst_len as nat) by (nonlinear_arith)
                        requires j < count, step >= 1,
                                 off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 8,
                                 (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
                                 dst_len == total_elems * 8;
                }
                let v = raw[raw_start + j];
                #[cfg_attr(verus_only, verifier::truncate)]
                let b0 = v as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b1 = (v >> 8) as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b2 = (v >> 16) as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b3 = (v >> 24) as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b4 = (v >> 32) as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b5 = (v >> 40) as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b6 = (v >> 48) as u8;
                #[cfg_attr(verus_only, verifier::truncate)]
                let b7 = (v >> 56) as u8;
                let ghost pre = dst@;
                dst.set(off, b0);
                dst.set(off + 1, b1);
                dst.set(off + 2, b2);
                dst.set(off + 3, b3);
                dst.set(off + 4, b4);
                dst.set(off + 5, b5);
                dst.set(off + 6, b6);
                dst.set(off + 7, b7);
                proof {
                    assert(((b0 as u64)
                        | ((b1 as u64) << 8u64)
                        | ((b2 as u64) << 16u64)
                        | ((b3 as u64) << 24u64)
                        | ((b4 as u64) << 32u64)
                        | ((b5 as u64) << 40u64)
                        | ((b6 as u64) << 48u64)
                        | ((b7 as u64) << 56u64)) == (v & 0xFFFF_FFFF_FFFF_FFFFu64)) by (bit_vector)
                        requires b0 == (v as u8), b1 == ((v >> 8u64) as u8),
                                 b2 == ((v >> 16u64) as u8), b3 == ((v >> 24u64) as u8),
                                 b4 == ((v >> 32u64) as u8), b5 == ((v >> 40u64) as u8),
                                 b6 == ((v >> 48u64) as u8), b7 == ((v >> 56u64) as u8);
                    assert forall|q: int| 0 <= q < j + 1 implies
                        le_bytes_to_u64_spec(dst@, dtype, (start_elem as int + q * (step as int)) * 8)
                            == (#[trigger] raw@[raw_start as int + q] & dtype.width_mask_spec())
                    by {
                        if q < j {
                            assert((start_elem as int + q * (step as int)) * 8 + 8 <= off as int) by (nonlinear_arith)
                                requires 0 <= q < j, step >= 1, off as int == (start_elem as int + (j as int) * (step as int)) * 8;
                            lemma_le_bytes_frame(pre, dst@, dtype, start_elem as int + q * (step as int), off as int, (off + 8) as int);
                        }
                    };
                    assert forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * 8)]
                        g < total_elems as nat
                        && (forall|q: int| 0 <= q < j + 1 ==> g as int != #[trigger] strided_pos_spec(start_elem as int, step as int, q))
                    implies le_bytes_to_u64_spec(dst@, dtype, (g as int) * 8)
                        == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * 8)
                    by {
                        assert(g as int != strided_pos_spec(start_elem as int, step as int, j as int));
                        assert((g as int) * 8 + 8 <= off as int || (off + 8) as int <= (g as int) * 8) by (nonlinear_arith)
                            requires g as int != start_elem as int + (j as int) * (step as int),
                                     off as int == (start_elem as int + (j as int) * (step as int)) * 8;
                        lemma_le_bytes_frame(pre, dst@, dtype, g as int, off as int, (off + 8) as int);
                    };
                }
                if j + 1 < count {
                    proof {
                        assert((off as nat) + (byte_step as nat) == ((start_elem as nat) + ((j + 1) as nat) * (step as nat)) * 8
                            && (off as nat) + (byte_step as nat) < dst_len as nat) by (nonlinear_arith)
                            requires j + 1 < count, step >= 1, byte_step == step * 8,
                                     off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * 8,
                                     (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
                                     dst_len == total_elems * 8;
                    }
                    off += byte_step;
                }
                j += 1;
            }
        }
    }
}

/// Verified panic-free, overflow-free ND sub-chunk extractor (used directly by `encode_array`).
pub fn extract_subchunk_raw_verified(
    data: &[u8],
    dtype: Dtype,
    full_shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
    total_elems: usize,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        full_strides@.len() == full_shape@.len(),
        origin@.len() == full_shape@.len(),
        sc_shape@.len() == full_shape@.len(),
        data@.len() == total_elems * dtype.byte_width_spec(),
    ensures
        tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems) ==> res.is_ok(),
        match res {
            Ok(out) => {
                out@.len() as nat == shape_prod_spec(sc_shape@, sc_shape@.len() as int)
                && (forall|k: int| #![trigger out@[k]] 0 <= k < out@.len() ==>
                    (out@[k] & dtype.width_mask_spec()) == out@[k])
                && (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems) ==>
                    forall|k: int| #![trigger out@[k]] 0 <= k < out@.len() ==>
                        out@[k] == le_bytes_to_u64_spec(
                            data@,
                            dtype,
                            (tile_global_idx(full_shape@, origin@, sc_shape@, k as nat) as int) * (dtype.byte_width_spec() as int),
                        ))
            }
            Err(_) => true,
        },
{
    let ndim = full_shape.len();
    let ghost tv = tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems);
    let ghost strides_nat = Seq::new(ndim as nat, |d: int| full_strides@[d] as nat);
    let ghost origin_nat = Seq::new(ndim as nat, |d: int| origin@[d] as nat);
    proof {
        reveal(tile_valid_spec);
        lemma_shape_prod_eq_suffix_prod(sc_shape@);
        if tv {
            assert forall|d: int| 0 <= d < ndim implies #[trigger] sc_shape@[d] <= full_shape@[d] by {
                assert(sc_shape@[d] >= 1);
            };
            lemma_suffix_prod_mono_pointwise(sc_shape@, full_shape@, 0);
        }
    }
    let n = crate::decoder::shape_product_checked(sc_shape)?;
    let mut out: Vec<u64> = Vec::with_capacity(n);
    if n == 0 {
        proof {
            if tv {
                lemma_suffix_prod_pos(sc_shape@, 0);
                assert(false);
            }
        }
        return Ok(out);
    }
    let mut coord: Vec<usize> = Vec::with_capacity(ndim);
    let mut ci: usize = 0;
    while ci < ndim
        invariant
            0 <= ci <= ndim,
            coord@.len() == ci,
            forall|i: int| 0 <= i < ci ==> coord@[i] == 0usize,
        decreases ndim - ci,
    {
        coord.push(0);
        ci += 1;
    }

    let mut cur_off = compute_origin_offset(full_shape, full_strides, origin, sc_shape, total_elems)?;
    let ghost base_off: nat = cur_off as nat;
    proof {
        lemma_dot_from_zeros(ndim as nat, strides_nat, 0);
        assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat) =~= Seq::new(ndim as nat, |_i: int| 0nat));
        if tv {
            assert forall|i: int| 0 <= i < ndim implies coord_at(0nat, sc_shape@, i) == 0nat by {
                assert(sc_shape@[i] >= 1);
                lemma_suffix_prod_pos(sc_shape@, i + 1);
                assert(0nat / shape_suffix_prod(sc_shape@, i + 1) == 0nat);
            };
        }
    }

    let ghost bw = dtype.byte_width_spec();
    if ndim >= 1 && sc_shape[ndim - 1] >= 2 && full_strides[ndim - 1] == 1 && n % sc_shape[ndim - 1] == 0 {
        let last = sc_shape[ndim - 1];
        let row_count = n / last;
        proof {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n as int, last as int);
            assert((row_count as nat) * (last as nat) == n as nat) by (nonlinear_arith)
                requires n as int == (last as int) * (row_count as int) + ((n as int) % (last as int)),
                         n % last == 0;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                (total_elems as int) * (bw as int), bw as int, total_elems as int, 0,
            );
        }
        let mut r: usize = 0;
        let mut row_base: usize = 0;
        while r < row_count
            invariant
                0 <= r <= row_count,
                (row_count as nat) * (last as nat) == n as nat,
                row_base as nat == (r as nat) * (last as nat),
                row_base <= n,
                last >= 2,
                ndim >= 1,
                n as nat == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
                n as nat == shape_suffix_prod(sc_shape@, 0),
                ndim == full_shape@.len(),
                origin@.len() == ndim,
                coord@.len() == ndim,
                coord@[ndim - 1] == 0usize,
                full_strides@.len() == ndim,
                sc_shape@.len() == ndim,
                last == sc_shape@[ndim - 1],
                full_strides@[ndim - 1] == 1usize,
                strides_nat =~= Seq::new(ndim as nat, |i: int| full_strides@[i] as nat),
                origin_nat =~= Seq::new(ndim as nat, |i: int| origin@[i] as nat),
                base_off == dot_from(origin_nat, strides_nat, 0),
                cur_off as nat == base_off + dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), strides_nat, 0),
                bw == dtype.byte_width_spec(),
                data@.len() == total_elems * bw,
                out@.len() == row_base,
                tv == tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems),
                forall|j: int| #![trigger out@[j]] 0 <= j < row_base ==>
                    (out@[j] & dtype.width_mask_spec()) == out@[j],
                tv ==> (
                    total_elems as nat == shape_suffix_prod(full_shape@, 0)
                    && (forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(full_shape@, d + 1))
                    && (forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1 && (origin@[d] as nat) + (sc_shape@[d] as nat) <= (full_shape@[d] as nat))
                    && (r < row_count ==> forall|i: int| 0 <= i < ndim ==> coord@[i] < sc_shape@[i] && coord@[i] as nat == coord_at(row_base as nat, sc_shape@, i))
                    && (forall|j: int| #![trigger out@[j]] 0 <= j < row_base ==>
                        out@[j] == le_bytes_to_u64_spec(
                            data@,
                            dtype,
                            (tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) as int) * (bw as int),
                        ))
                ),
            decreases row_count - r,
        {
            proof {
                assert(((r + 1) as nat) * (last as nat) == (row_base as nat) + (last as nat)
                    && (row_base as nat) + (last as nat) <= (n as nat)
                    && ((r + 1 < row_count) <==> ((row_base as nat) + (last as nat) < (n as nat)))) by (nonlinear_arith)
                    requires r < row_count, (row_count as nat) * (last as nat) == n as nat,
                             row_base as nat == (r as nat) * (last as nat), last >= 2;
            }
            if cur_off > total_elems || last > total_elems - cur_off {
                proof {
                    if tv {
                        let end_k: nat = (row_base + last - 1) as nat;
                        lemma_coord_at_row_col(sc_shape@, strides_nat, r as nat, (last - 1) as nat);
                        let c0 = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                        assert(c0 =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, sc_shape@, i)));
                        let ce = Seq::new(ndim as nat, |i: int| coord_at(end_k, sc_shape@, i));
                        assert(strides_nat[ndim - 1] == 1nat && ((last - 1) as nat) * 1nat == (last - 1) as nat);
                        assert(dot_from(ce, strides_nat, 0) == dot_from(c0, strides_nat, 0) + (last - 1) as nat);
                        lemma_dot_from_add(origin_nat, ce, strides_nat, 0);
                        assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + ce[i])
                            =~= tile_global_coord(origin@, sc_shape@, end_k));
                        assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                        assert((cur_off as nat) + ((last - 1) as nat) == tile_global_idx(full_shape@, origin@, sc_shape@, end_k));
                        lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, end_k);
                        assert(false);
                    }
                }
                return Err(LpcodecError::InvalidConfig("extract row out of bounds"));
            }
            proof {
                assert(((cur_off as nat) + (last as nat)) * (bw as nat) <= (total_elems as nat) * (bw as nat)) by (nonlinear_arith)
                    requires (cur_off as nat) + (last as nat) <= total_elems as nat, bw >= 1;
            }
            let ghost pre_out = out@;
            read_contiguous_row(data, dtype, cur_off, last, &mut out);
            proof {
                assert forall|j: int| #![trigger out@[j]] 0 <= j < row_base + last implies
                    (out@[j] & dtype.width_mask_spec()) == out@[j]
                by {
                    if j < row_base {
                        assert(out@[j] == pre_out[j]);
                    } else {
                        let col = j - row_base;
                        assert(out@[row_base + col] == out@[j]);
                    }
                };
                if tv {
                    let c0 = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                    assert(c0 =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, sc_shape@, i)));
                    assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                    assert forall|j: int| #![trigger out@[j]] 0 <= j < row_base + last implies
                        out@[j] == le_bytes_to_u64_spec(
                            data@,
                            dtype,
                            (tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) as int) * (bw as int),
                        )
                    by {
                        if j < row_base {
                            assert(out@[j] == pre_out[j]);
                        } else {
                            let col: nat = (j - row_base) as nat;
                            lemma_coord_at_row_col(sc_shape@, strides_nat, r as nat, col);
                            let cj = Seq::new(ndim as nat, |i: int| coord_at(j as nat, sc_shape@, i));
                            assert(strides_nat[ndim - 1] == 1nat && col * 1nat == col);
                            lemma_dot_from_add(origin_nat, cj, strides_nat, 0);
                            assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + cj[i])
                                =~= tile_global_coord(origin@, sc_shape@, j as nat));
                            assert(tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) == (cur_off as nat) + col);
                            assert(out@[row_base + (col as int)]
                                == le_bytes_to_u64_spec(data@, dtype, ((cur_off as int) + (col as int)) * (bw as int)));
                        }
                    };
                }
            }
            if r + 1 < row_count {
                if ndim < 2 {
                    proof {
                        if tv {
                            assert(ndim == 1);
                            assert(shape_suffix_prod(sc_shape@, 0) == (sc_shape@[0] as nat) * 1nat);
                            assert(n == last);
                            assert(row_count == 1) by (nonlinear_arith)
                                requires (row_count as nat) * (last as nat) == n as nat, n == last, last >= 2;
                            assert(false);
                        }
                    }
                    return Err(LpcodecError::InvalidConfig("extract 1d row count mismatch"));
                }
                step_tile_odometer_outer(
                    &mut coord,
                    &mut cur_off,
                    full_shape,
                    full_strides,
                    origin,
                    sc_shape,
                    total_elems,
                    Ghost(r as nat),
                    Ghost(n as nat),
                    Ghost(base_off),
                )?;
            }
            row_base += last;
            r += 1;
        }
        return Ok(out);
    }

    // Fast path 2: find the rightmost dimension `d_act` with `sc_shape[d_act] >= 2`
    // (all trailing dims `d > d_act` have `sc_shape[d] == 1`) and read rows at constant stride!
    if ndim >= 1 {
        proof {
            crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(sc_shape@, ndim as int);
        }
        let mut d_scan: usize = ndim;
        let mut found_act = false;
        let mut d_act: usize = 0;
        while d_scan > 0 && !found_act
            invariant
                0 <= d_scan <= ndim,
                ndim == sc_shape@.len(),
                !found_act ==> forall|d: int| d_scan <= d < ndim ==> #[trigger] sc_shape@[d] == 1usize,
                found_act ==> (
                    d_act < ndim
                    && sc_shape@[d_act as int] >= 2
                    && forall|d: int| d_act < d < ndim ==> #[trigger] sc_shape@[d] == 1usize
                ),
                forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1,
            decreases d_scan,
        {
            d_scan -= 1;
            if sc_shape[d_scan] >= 2 {
                d_act = d_scan;
                found_act = true;
            }
        }
        if found_act && full_strides[d_act] >= 1 && n % sc_shape[d_act] == 0 {
            let last = sc_shape[d_act];
            let step = full_strides[d_act];
            let row_count = n / last;
            proof {
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n as int, last as int);
                assert((row_count as nat) * (last as nat) == n as nat) by (nonlinear_arith)
                    requires n as int == (last as int) * (row_count as int) + ((n as int) % (last as int)),
                             n % last == 0;
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                    (total_elems as int) * (bw as int), bw as int, total_elems as int, 0,
                );
            }
            let mut r: usize = 0;
            let mut row_base: usize = 0;
            while r < row_count
                invariant
                    0 <= r <= row_count,
                    (row_count as nat) * (last as nat) == n as nat,
                    row_base as nat == (r as nat) * (last as nat),
                    row_base <= n,
                    d_act < ndim,
                    last >= 2,
                    step >= 1,
                    ndim >= 1,
                    n as nat == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
                    n as nat == shape_suffix_prod(sc_shape@, 0),
                    ndim == full_shape@.len(),
                    origin@.len() == ndim,
                    coord@.len() == ndim,
                    forall|d: int| d_act <= d < ndim ==> #[trigger] coord@[d] == 0usize,
                    forall|d: int| d_act < d < ndim ==> #[trigger] sc_shape@[d] == 1usize,
                    full_strides@.len() == ndim,
                    sc_shape@.len() == ndim,
                    last == sc_shape@[d_act as int],
                    step == full_strides@[d_act as int],
                    strides_nat =~= Seq::new(ndim as nat, |i: int| full_strides@[i] as nat),
                    origin_nat =~= Seq::new(ndim as nat, |i: int| origin@[i] as nat),
                    base_off == dot_from(origin_nat, strides_nat, 0),
                    cur_off as nat == base_off + dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), strides_nat, 0),
                    bw == dtype.byte_width_spec(),
                    data@.len() == total_elems * bw,
                    out@.len() == row_base,
                    tv == tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems),
                    forall|j: int| #![trigger out@[j]] 0 <= j < row_base ==>
                        (out@[j] & dtype.width_mask_spec()) == out@[j],
                    tv ==> (
                        total_elems as nat == shape_suffix_prod(full_shape@, 0)
                        && (forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(full_shape@, d + 1))
                        && (forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1 && (origin@[d] as nat) + (sc_shape@[d] as nat) <= (full_shape@[d] as nat))
                        && (r < row_count ==> forall|i: int| 0 <= i < ndim ==> coord@[i] < sc_shape@[i] && coord@[i] as nat == coord_at(row_base as nat, sc_shape@, i))
                        && (forall|j: int| #![trigger out@[j]] 0 <= j < row_base ==>
                            out@[j] == le_bytes_to_u64_spec(
                                data@,
                                dtype,
                                (tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) as int) * (bw as int),
                            ))
                    ),
                decreases row_count - r,
            {
                proof {
                    assert(((r + 1) as nat) * (last as nat) == (row_base as nat) + (last as nat)
                        && (row_base as nat) + (last as nat) <= (n as nat)
                        && ((r + 1 < row_count) <==> ((row_base as nat) + (last as nat) < (n as nat)))) by (nonlinear_arith)
                        requires r < row_count, (row_count as nat) * (last as nat) == n as nat,
                                 row_base as nat == (r as nat) * (last as nat), last >= 2;
                }
                let span_m1: usize = match (last - 1).checked_mul(step) {
                    Some(v) => v,
                    None => {
                        proof {
                            if tv {
                                let end_k: nat = (row_base + last - 1) as nat;
                                lemma_coord_at_row_col_at(sc_shape@, strides_nat, d_act as int, r as nat, (last - 1) as nat);
                                let c0 = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                                assert(c0 =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, sc_shape@, i)));
                                let ce = Seq::new(ndim as nat, |i: int| coord_at(end_k, sc_shape@, i));
                                lemma_dot_from_add(origin_nat, ce, strides_nat, 0);
                                assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + ce[i])
                                    =~= tile_global_coord(origin@, sc_shape@, end_k));
                                assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                                assert((cur_off as nat) + ((last - 1) as nat) * (step as nat)
                                    == tile_global_idx(full_shape@, origin@, sc_shape@, end_k));
                                lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, end_k);
                                assert(false);
                            }
                        }
                        return Err(LpcodecError::InvalidConfig("extract strided span overflow"));
                    }
                };
                if cur_off >= total_elems || span_m1 >= total_elems - cur_off {
                    proof {
                        if tv {
                            let end_k: nat = (row_base + last - 1) as nat;
                            lemma_coord_at_row_col_at(sc_shape@, strides_nat, d_act as int, r as nat, (last - 1) as nat);
                            let c0 = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                            assert(c0 =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, sc_shape@, i)));
                            let ce = Seq::new(ndim as nat, |i: int| coord_at(end_k, sc_shape@, i));
                            lemma_dot_from_add(origin_nat, ce, strides_nat, 0);
                            assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + ce[i])
                                =~= tile_global_coord(origin@, sc_shape@, end_k));
                            assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                            assert((cur_off as nat) + (span_m1 as nat)
                                == tile_global_idx(full_shape@, origin@, sc_shape@, end_k));
                            lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, end_k);
                            assert(false);
                        }
                    }
                    return Err(LpcodecError::InvalidConfig("extract strided row out of bounds"));
                }
                proof {
                    assert(((cur_off as nat) + ((last - 1) as nat) * (step as nat) + 1) * (bw as nat) <= (total_elems as nat) * (bw as nat))
                        by (nonlinear_arith)
                        requires (cur_off as nat) + (span_m1 as nat) < total_elems as nat,
                                 span_m1 as nat == ((last - 1) as nat) * (step as nat), bw >= 1;
                }
                let ghost pre_out = out@;
                if step == 1 {
                    proof {
                        assert(((cur_off as nat) + (last as nat)) * (bw as nat) <= (total_elems as nat) * (bw as nat))
                            by (nonlinear_arith)
                            requires (cur_off as nat) + (span_m1 as nat) < total_elems as nat,
                                     span_m1 as nat == ((last - 1) as nat) * 1nat, last >= 2, bw >= 1;
                    }
                    read_contiguous_row(data, dtype, cur_off, last, &mut out);
                } else {
                    read_strided_row(data, dtype, cur_off, step, last, &mut out);
                }
                proof {
                    assert forall|j: int| #![trigger out@[j]] 0 <= j < row_base + last implies
                        (out@[j] & dtype.width_mask_spec()) == out@[j]
                    by {
                        if j < row_base {
                            assert(out@[j] == pre_out[j]);
                        } else {
                            let col = j - row_base;
                            assert(out@[row_base + col] == out@[j]);
                        }
                    };
                    if tv {
                        let c0 = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                        assert(c0 =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, sc_shape@, i)));
                        assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                        assert forall|j: int| #![trigger out@[j]] 0 <= j < row_base + last implies
                            out@[j] == le_bytes_to_u64_spec(
                                data@,
                                dtype,
                                (tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) as int) * (bw as int),
                            )
                        by {
                            if j < row_base {
                                assert(out@[j] == pre_out[j]);
                            } else {
                                let col: nat = (j - row_base) as nat;
                                lemma_coord_at_row_col_at(sc_shape@, strides_nat, d_act as int, r as nat, col);
                                let cj = Seq::new(ndim as nat, |i: int| coord_at(j as nat, sc_shape@, i));
                                lemma_dot_from_add(origin_nat, cj, strides_nat, 0);
                                assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + cj[i])
                                    =~= tile_global_coord(origin@, sc_shape@, j as nat));
                                assert(tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) == (cur_off as nat) + col * (step as nat));
                                if step == 1 {
                                    assert(col * 1nat == col);
                                }
                                assert(out@[row_base + (col as int)]
                                    == le_bytes_to_u64_spec(data@, dtype, ((cur_off as int) + (col as int) * (step as int)) * (bw as int)));
                            }
                        };
                    }
                }
                if r + 1 < row_count {
                    if d_act == 0 {
                        proof {
                            if tv {
                                lemma_suffix_prod_trailing_ones(sc_shape@, 0int, 1int);
                                assert(shape_suffix_prod(sc_shape@, 0) == (sc_shape@[0] as nat) * 1nat);
                                assert(n == last);
                                assert(row_count == 1) by (nonlinear_arith)
                                    requires (row_count as nat) * (last as nat) == n as nat, n == last, last >= 2;
                                assert(false);
                            }
                        }
                        return Err(LpcodecError::InvalidConfig("extract active-0 row count mismatch"));
                    }
                    step_tile_odometer_outer_at(
                        &mut coord,
                        &mut cur_off,
                        full_shape,
                        full_strides,
                        origin,
                        sc_shape,
                        total_elems,
                        d_act,
                        Ghost(r as nat),
                        Ghost(n as nat),
                        Ghost(base_off),
                    )?;
                }
                row_base += last;
                r += 1;
            }
            return Ok(out);
        }
    }

    let mut k: usize = 0;
    while k < n
        invariant
            0 <= k <= n,
            n as nat == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
            n as nat == shape_suffix_prod(sc_shape@, 0),
            ndim == full_shape@.len(),
            origin@.len() == ndim,
            coord@.len() == ndim,
            full_strides@.len() == ndim,
            sc_shape@.len() == ndim,
            strides_nat =~= Seq::new(ndim as nat, |i: int| full_strides@[i] as nat),
            origin_nat =~= Seq::new(ndim as nat, |i: int| origin@[i] as nat),
            base_off == dot_from(origin_nat, strides_nat, 0),
            cur_off as nat == base_off + dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), strides_nat, 0),
            bw == dtype.byte_width_spec(),
            data@.len() == total_elems * bw,
            out@.len() == k,
            tv == tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems),
            forall|j: int| #![trigger out@[j]] 0 <= j < k ==>
                (out@[j] & dtype.width_mask_spec()) == out@[j],
            tv ==> (
                total_elems as nat == shape_suffix_prod(full_shape@, 0)
                && (forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(full_shape@, d + 1))
                && (forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1 && (origin@[d] as nat) + (sc_shape@[d] as nat) <= (full_shape@[d] as nat))
                && (k < n ==> forall|i: int| 0 <= i < ndim ==> coord@[i] < sc_shape@[i] && coord@[i] as nat == coord_at(k as nat, sc_shape@, i))
                && (forall|j: int| #![trigger out@[j]] 0 <= j < k ==>
                    out@[j] == le_bytes_to_u64_spec(
                        data@,
                        dtype,
                        (tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) as int) * (bw as int),
                    ))
            ),
        decreases n - k,
    {
        proof {
            if tv {
                let c_seq = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                assert(c_seq =~= Seq::new(ndim as nat, |i: int| coord_at(k as nat, sc_shape@, i)));
                lemma_dot_from_add(origin_nat, c_seq, strides_nat, 0);
                assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + c_seq[i])
                    =~= tile_global_coord(origin@, sc_shape@, k as nat));
                assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                assert(cur_off as nat == tile_global_idx(full_shape@, origin@, sc_shape@, k as nat));
                lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, k as nat);
            }
        }
        if cur_off >= total_elems {
            return Err(LpcodecError::InvalidConfig("extract element out of bounds"));
        }
        proof {
            assert(cur_off * bw + bw <= total_elems * bw) by (nonlinear_arith)
                requires cur_off < total_elems, bw >= 1;
        }
        let val = read_raw_element(data, dtype, cur_off);
        out.push(val);
        if k + 1 < n {
            step_tile_odometer(
                &mut coord,
                &mut cur_off,
                full_shape,
                full_strides,
                origin,
                sc_shape,
                total_elems,
                Ghost(k as nat),
                Ghost(n as nat),
                Ghost(base_off),
            )?;
        }
        k += 1;
    }
    Ok(out)
}

/// Verified bounds-safe scatter of one sub-chunk's raw elements into the C-contiguous output buffer,
/// with both inside-tile element write guarantees and outside-tile frame preservation!
pub fn scatter_subchunk_raw_verified(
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
        (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
            && raw@.len() as nat == shape_suffix_prod(sc_shape@, 0)) ==> res.is_ok(),
        match res {
            Ok(()) => {
                (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
                    && raw@.len() as nat == shape_suffix_prod(sc_shape@, 0)) ==> (
                    (forall|k: int| #![trigger raw@[k]] 0 <= k < raw@.len() ==>
                        le_bytes_to_u64_spec(
                            final(dst)@,
                            dtype,
                            (tile_global_idx(full_shape@, origin@, sc_shape@, k as nat) as int) * (dtype.byte_width_spec() as int),
                        ) == (raw@[k] & dtype.width_mask_spec()))
                    && (forall|g: nat| #![trigger le_bytes_to_u64_spec(final(dst)@, dtype, (g as int) * (dtype.byte_width_spec() as int))]
                        g < total_elems as nat && !in_tile_box(full_shape@, origin@, sc_shape@, g) ==>
                        le_bytes_to_u64_spec(final(dst)@, dtype, (g as int) * (dtype.byte_width_spec() as int))
                            == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * (dtype.byte_width_spec() as int)))
                )
            }
            Err(_) => true,
        },
{
    let ndim = full_shape.len();
    let n = raw.len();
    let ghost tv_and_len = tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
        && raw@.len() as nat == shape_suffix_prod(sc_shape@, 0);
    proof { reveal(tile_valid_spec); }
    if n == 0 {
        proof {
            if tv_and_len {
                lemma_suffix_prod_pos(sc_shape@, 0);
                assert(false);
            }
        }
        return Ok(());
    }
    let mut coord: Vec<usize> = Vec::with_capacity(ndim);
    let mut ci: usize = 0;
    while ci < ndim
        invariant
            0 <= ci <= ndim,
            coord@.len() == ci,
            forall|i: int| 0 <= i < ci ==> coord@[i] == 0usize,
        decreases ndim - ci,
    {
        coord.push(0);
        ci += 1;
    }

    let mut cur_off = compute_origin_offset(full_shape, full_strides, origin, sc_shape, total_elems)?;
    let ghost strides_nat = Seq::new(ndim as nat, |d: int| full_strides@[d] as nat);
    let ghost origin_nat = Seq::new(ndim as nat, |d: int| origin@[d] as nat);
    let ghost base_off: nat = cur_off as nat;
    proof {
        lemma_dot_from_zeros(ndim as nat, strides_nat, 0);
        assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat) =~= Seq::new(ndim as nat, |_i: int| 0nat));
        if tv_and_len {
            assert forall|i: int| 0 <= i < ndim implies coord_at(0nat, sc_shape@, i) == 0nat by {
                assert(sc_shape@[i] >= 1);
                lemma_suffix_prod_pos(sc_shape@, i + 1);
                assert(0nat / shape_suffix_prod(sc_shape@, i + 1) == 0nat);
            };
        }
    }

    let ghost bw = dtype.byte_width_spec();
    if ndim >= 1 && sc_shape[ndim - 1] >= 2 && full_strides[ndim - 1] == 1 && n % sc_shape[ndim - 1] == 0 {
        let last = sc_shape[ndim - 1];
        let row_count = n / last;
        proof {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n as int, last as int);
            assert((row_count as nat) * (last as nat) == n as nat) by (nonlinear_arith)
                requires n as int == (last as int) * (row_count as int) + ((n as int) % (last as int)),
                         n % last == 0;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                (total_elems as int) * (bw as int), bw as int, total_elems as int, 0,
            );
        }
        let mut r: usize = 0;
        let mut row_base: usize = 0;
        while r < row_count
            invariant
                0 <= r <= row_count,
                (row_count as nat) * (last as nat) == n as nat,
                row_base as nat == (r as nat) * (last as nat),
                row_base <= n,
                last >= 2,
                ndim >= 1,
                n == raw@.len(),
                ndim == full_shape@.len(),
                origin@.len() == ndim,
                coord@.len() == ndim,
                coord@[ndim - 1] == 0usize,
                full_strides@.len() == ndim,
                sc_shape@.len() == ndim,
                last == sc_shape@[ndim - 1],
                full_strides@[ndim - 1] == 1usize,
                strides_nat =~= Seq::new(ndim as nat, |i: int| full_strides@[i] as nat),
                origin_nat =~= Seq::new(ndim as nat, |i: int| origin@[i] as nat),
                base_off == dot_from(origin_nat, strides_nat, 0),
                cur_off as nat == base_off + dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), strides_nat, 0),
                bw == dtype.byte_width_spec(),
                dst@.len() == old(dst)@.len(),
                dst@.len() == total_elems * bw,
                tv_and_len == (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
                    && raw@.len() as nat == shape_suffix_prod(sc_shape@, 0)),
                tv_and_len ==> (
                    n as nat == shape_suffix_prod(sc_shape@, 0)
                    && total_elems as nat == shape_suffix_prod(full_shape@, 0)
                    && (forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(full_shape@, d + 1))
                    && (forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1 && (origin@[d] as nat) + (sc_shape@[d] as nat) <= (full_shape@[d] as nat))
                    && (r < row_count ==> forall|i: int| 0 <= i < ndim ==> coord@[i] < sc_shape@[i] && coord@[i] as nat == coord_at(row_base as nat, sc_shape@, i))
                    && (forall|j: int| #![trigger raw@[j]] 0 <= j < row_base ==>
                        le_bytes_to_u64_spec(
                            dst@,
                            dtype,
                            (tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) as int) * (bw as int),
                        ) == (raw@[j] & dtype.width_mask_spec()))
                    && (forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * (bw as int))]
                        g < total_elems as nat && !in_tile_box(full_shape@, origin@, sc_shape@, g) ==>
                        le_bytes_to_u64_spec(dst@, dtype, (g as int) * (bw as int))
                            == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * (bw as int)))
                ),
            decreases row_count - r,
        {
            proof {
                assert(((r + 1) as nat) * (last as nat) == (row_base as nat) + (last as nat)
                    && (row_base as nat) + (last as nat) <= (n as nat)
                    && ((r + 1 < row_count) <==> ((row_base as nat) + (last as nat) < (n as nat)))) by (nonlinear_arith)
                    requires r < row_count, (row_count as nat) * (last as nat) == n as nat,
                             row_base as nat == (r as nat) * (last as nat), last >= 2;
            }
            if cur_off > total_elems || last > total_elems - cur_off {
                proof {
                    if tv_and_len {
                        let end_k: nat = (row_base + last - 1) as nat;
                        lemma_coord_at_row_col(sc_shape@, strides_nat, r as nat, (last - 1) as nat);
                        let c0 = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                        assert(c0 =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, sc_shape@, i)));
                        let ce = Seq::new(ndim as nat, |i: int| coord_at(end_k, sc_shape@, i));
                        assert(strides_nat[ndim - 1] == 1nat && ((last - 1) as nat) * 1nat == (last - 1) as nat);
                        assert(dot_from(ce, strides_nat, 0) == dot_from(c0, strides_nat, 0) + (last - 1) as nat);
                        lemma_dot_from_add(origin_nat, ce, strides_nat, 0);
                        assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + ce[i])
                            =~= tile_global_coord(origin@, sc_shape@, end_k));
                        assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                        assert((cur_off as nat) + ((last - 1) as nat) == tile_global_idx(full_shape@, origin@, sc_shape@, end_k));
                        lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, end_k);
                        assert(false);
                    }
                }
                return Err(LpcodecError::InvalidHeader("scatter row out of bounds"));
            }
            proof {
                assert(((cur_off as nat) + (last as nat)) * (bw as nat) <= (total_elems as nat) * (bw as nat)) by (nonlinear_arith)
                    requires (cur_off as nat) + (last as nat) <= total_elems as nat, bw >= 1;
            }
            let ghost prev_dst = dst@;
            write_contiguous_row(dst, dtype, cur_off, raw, row_base, last);
            proof {
                if tv_and_len {
                    let bwi = bw as int;
                    let mod_lo = (cur_off as int) * bwi;
                    let mod_hi = ((cur_off + last) as int) * bwi;
                    let c0 = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                    assert(c0 =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, sc_shape@, i)));
                    assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                    assert forall|col: nat| col < last as nat implies
                        #[trigger] tile_global_idx(full_shape@, origin@, sc_shape@, (row_base as nat) + col) == (cur_off as nat) + col
                    by {
                        lemma_coord_at_row_col(sc_shape@, strides_nat, r as nat, col);
                        let cj = Seq::new(ndim as nat, |i: int| coord_at((row_base as nat) + col, sc_shape@, i));
                        assert(strides_nat[ndim - 1] == 1nat && col * 1nat == col);
                        lemma_dot_from_add(origin_nat, cj, strides_nat, 0);
                        assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + cj[i])
                            =~= tile_global_coord(origin@, sc_shape@, (row_base as nat) + col));
                    };
                    assert forall|j: int| #![trigger raw@[j]] 0 <= j < row_base + last implies
                        le_bytes_to_u64_spec(
                            dst@,
                            dtype,
                            (tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) as int) * bwi,
                        ) == (raw@[j] & dtype.width_mask_spec())
                    by {
                        if j < row_base {
                            let gj = tile_global_idx(full_shape@, origin@, sc_shape@, j as nat);
                            lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, j as nat);
                            if (cur_off as nat) <= gj && gj < (cur_off as nat) + (last as nat) {
                                let col: nat = (gj - (cur_off as nat)) as nat;
                                assert(tile_global_idx(full_shape@, origin@, sc_shape@, (row_base as nat) + col) == gj);
                                lemma_tile_global_idx_injective(full_shape@, origin@, sc_shape@, j as nat, (row_base as nat) + col);
                                assert(false);
                            }
                            assert((gj as int) * bwi + bwi <= (total_elems as int) * bwi) by (nonlinear_arith)
                                requires gj < total_elems as nat, bwi >= 1;
                            assert((gj as int) * bwi + bwi <= mod_lo || mod_hi <= (gj as int) * bwi) by (nonlinear_arith)
                                requires !((cur_off as nat) <= gj && gj < (cur_off as nat) + (last as nat)),
                                         bwi >= 1, mod_lo == (cur_off as int) * bwi, mod_hi == ((cur_off + last) as int) * bwi;
                            lemma_le_bytes_frame(prev_dst, dst@, dtype, gj as int, mod_lo, mod_hi);
                        } else {
                            let col: nat = (j - row_base) as nat;
                            assert((row_base as nat) + col == j as nat);
                            assert(tile_global_idx(full_shape@, origin@, sc_shape@, (row_base as nat) + col) == (cur_off as nat) + col);
                            assert(raw@[row_base as int + col as int] == raw@[j]);
                        }
                    };
                    assert forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * bwi)]
                        g < total_elems as nat && !in_tile_box(full_shape@, origin@, sc_shape@, g)
                    implies le_bytes_to_u64_spec(dst@, dtype, (g as int) * bwi)
                        == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * bwi)
                    by {
                        if (cur_off as nat) <= g && g < (cur_off as nat) + (last as nat) {
                            let col: nat = (g - (cur_off as nat)) as nat;
                            assert(tile_global_idx(full_shape@, origin@, sc_shape@, (row_base as nat) + col) == g);
                            lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, (row_base as nat) + col);
                            assert(false);
                        }
                        assert((g as int) * bwi + bwi <= (total_elems as int) * bwi) by (nonlinear_arith)
                            requires g < total_elems as nat, bwi >= 1;
                        assert((g as int) * bwi + bwi <= mod_lo || mod_hi <= (g as int) * bwi) by (nonlinear_arith)
                            requires !((cur_off as nat) <= g && g < (cur_off as nat) + (last as nat)),
                                     bwi >= 1, mod_lo == (cur_off as int) * bwi, mod_hi == ((cur_off + last) as int) * bwi;
                        lemma_le_bytes_frame(prev_dst, dst@, dtype, g as int, mod_lo, mod_hi);
                    };
                }
            }
            if r + 1 < row_count {
                if ndim < 2 {
                    proof {
                        if tv_and_len {
                            assert(ndim == 1);
                            assert(shape_suffix_prod(sc_shape@, 0) == (sc_shape@[0] as nat) * 1nat);
                            assert(n == last);
                            assert(row_count == 1) by (nonlinear_arith)
                                requires (row_count as nat) * (last as nat) == n as nat, n == last, last >= 2;
                            assert(false);
                        }
                    }
                    return Err(LpcodecError::InvalidHeader("scatter 1d row count mismatch"));
                }
                step_tile_odometer_outer(
                    &mut coord,
                    &mut cur_off,
                    full_shape,
                    full_strides,
                    origin,
                    sc_shape,
                    total_elems,
                    Ghost(r as nat),
                    Ghost(n as nat),
                    Ghost(base_off),
                )?;
            }
            row_base += last;
            r += 1;
        }
        return Ok(());
    }

    // Fast path 2: rightmost dimension `d_act` with `sc_shape[d_act] >= 2`
    // (all trailing dims `d > d_act` have `sc_shape[d] == 1`) — scatter rows at constant stride!
    if ndim >= 1 {
        let mut all_pos = true;
        let mut pi: usize = 0;
        while pi < ndim && all_pos
            invariant
                0 <= pi <= ndim,
                ndim == sc_shape@.len(),
                all_pos ==> forall|d: int| 0 <= d < pi ==> #[trigger] sc_shape@[d] >= 1,
            decreases ndim - pi,
        {
            if sc_shape[pi] == 0 {
                all_pos = false;
            }
            pi += 1;
        }
        if all_pos {
            let mut d_scan: usize = ndim;
            let mut found_act = false;
            let mut d_act: usize = 0;
            while d_scan > 0 && !found_act
                invariant
                    0 <= d_scan <= ndim,
                    ndim == sc_shape@.len(),
                    !found_act ==> forall|d: int| d_scan <= d < ndim ==> #[trigger] sc_shape@[d] == 1usize,
                    found_act ==> (
                        d_act < ndim
                        && sc_shape@[d_act as int] >= 2
                        && forall|d: int| d_act < d < ndim ==> #[trigger] sc_shape@[d] == 1usize
                    ),
                    forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1,
                decreases d_scan,
            {
                d_scan -= 1;
                if sc_shape[d_scan] >= 2 {
                    d_act = d_scan;
                    found_act = true;
                }
            }
            if found_act && full_strides[d_act] >= 1 && n % sc_shape[d_act] == 0 {
                let last = sc_shape[d_act];
                let step = full_strides[d_act];
                let row_count = n / last;
                proof {
                    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n as int, last as int);
                    assert((row_count as nat) * (last as nat) == n as nat) by (nonlinear_arith)
                        requires n as int == (last as int) * (row_count as int) + ((n as int) % (last as int)),
                                 n % last == 0;
                    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                        (total_elems as int) * (bw as int), bw as int, total_elems as int, 0,
                    );
                }
                let mut r: usize = 0;
                let mut row_base: usize = 0;
                while r < row_count
                    invariant
                        0 <= r <= row_count,
                        (row_count as nat) * (last as nat) == n as nat,
                        row_base as nat == (r as nat) * (last as nat),
                        row_base <= n,
                        d_act < ndim,
                        last >= 2,
                        step >= 1,
                        ndim >= 1,
                        n == raw@.len(),
                        ndim == full_shape@.len(),
                        origin@.len() == ndim,
                        coord@.len() == ndim,
                        forall|d: int| d_act <= d < ndim ==> #[trigger] coord@[d] == 0usize,
                        forall|d: int| d_act < d < ndim ==> #[trigger] sc_shape@[d] == 1usize,
                        full_strides@.len() == ndim,
                        sc_shape@.len() == ndim,
                        last == sc_shape@[d_act as int],
                        step == full_strides@[d_act as int],
                        strides_nat =~= Seq::new(ndim as nat, |i: int| full_strides@[i] as nat),
                        origin_nat =~= Seq::new(ndim as nat, |i: int| origin@[i] as nat),
                        base_off == dot_from(origin_nat, strides_nat, 0),
                        cur_off as nat == base_off + dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), strides_nat, 0),
                        bw == dtype.byte_width_spec(),
                        dst@.len() == old(dst)@.len(),
                        dst@.len() == total_elems * bw,
                        tv_and_len == (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
                            && raw@.len() as nat == shape_suffix_prod(sc_shape@, 0)),
                        tv_and_len ==> (
                            n as nat == shape_suffix_prod(sc_shape@, 0)
                            && total_elems as nat == shape_suffix_prod(full_shape@, 0)
                            && (forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(full_shape@, d + 1))
                            && (forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1 && (origin@[d] as nat) + (sc_shape@[d] as nat) <= (full_shape@[d] as nat))
                            && (r < row_count ==> forall|i: int| 0 <= i < ndim ==> coord@[i] < sc_shape@[i] && coord@[i] as nat == coord_at(row_base as nat, sc_shape@, i))
                            && (forall|j: int| #![trigger raw@[j]] 0 <= j < row_base ==>
                                le_bytes_to_u64_spec(
                                    dst@,
                                    dtype,
                                    (tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) as int) * (bw as int),
                                ) == (raw@[j] & dtype.width_mask_spec()))
                            && (forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * (bw as int))]
                                g < total_elems as nat && !in_tile_box(full_shape@, origin@, sc_shape@, g) ==>
                                le_bytes_to_u64_spec(dst@, dtype, (g as int) * (bw as int))
                                    == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * (bw as int)))
                        ),
                    decreases row_count - r,
                {
                    proof {
                        assert(((r + 1) as nat) * (last as nat) == (row_base as nat) + (last as nat)
                            && (row_base as nat) + (last as nat) <= (n as nat)
                            && ((r + 1 < row_count) <==> ((row_base as nat) + (last as nat) < (n as nat)))) by (nonlinear_arith)
                            requires r < row_count, (row_count as nat) * (last as nat) == n as nat,
                                     row_base as nat == (r as nat) * (last as nat), last >= 2;
                    }
                    let span_m1: usize = match (last - 1).checked_mul(step) {
                        Some(v) => v,
                        None => {
                            proof {
                                if tv_and_len {
                                    let end_k: nat = (row_base + last - 1) as nat;
                                    lemma_coord_at_row_col_at(sc_shape@, strides_nat, d_act as int, r as nat, (last - 1) as nat);
                                    let c0 = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                                    assert(c0 =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, sc_shape@, i)));
                                    let ce = Seq::new(ndim as nat, |i: int| coord_at(end_k, sc_shape@, i));
                                    lemma_dot_from_add(origin_nat, ce, strides_nat, 0);
                                    assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + ce[i])
                                        =~= tile_global_coord(origin@, sc_shape@, end_k));
                                    assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                                    assert((cur_off as nat) + ((last - 1) as nat) * (step as nat)
                                        == tile_global_idx(full_shape@, origin@, sc_shape@, end_k));
                                    lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, end_k);
                                    assert(false);
                                }
                            }
                            return Err(LpcodecError::InvalidHeader("scatter strided span overflow"));
                        }
                    };
                    if cur_off >= total_elems || span_m1 >= total_elems - cur_off {
                        proof {
                            if tv_and_len {
                                let end_k: nat = (row_base + last - 1) as nat;
                                lemma_coord_at_row_col_at(sc_shape@, strides_nat, d_act as int, r as nat, (last - 1) as nat);
                                let c0 = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                                assert(c0 =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, sc_shape@, i)));
                                let ce = Seq::new(ndim as nat, |i: int| coord_at(end_k, sc_shape@, i));
                                lemma_dot_from_add(origin_nat, ce, strides_nat, 0);
                                assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + ce[i])
                                    =~= tile_global_coord(origin@, sc_shape@, end_k));
                                assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                                assert((cur_off as nat) + (span_m1 as nat)
                                    == tile_global_idx(full_shape@, origin@, sc_shape@, end_k));
                                lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, end_k);
                                assert(false);
                            }
                        }
                        return Err(LpcodecError::InvalidHeader("scatter strided row out of bounds"));
                    }
                    proof {
                        assert((cur_off as nat) + ((last - 1) as nat) * (step as nat) < total_elems as nat) by (nonlinear_arith)
                            requires (cur_off as nat) + (span_m1 as nat) < total_elems as nat,
                                     span_m1 as nat == ((last - 1) as nat) * (step as nat);
                    }
                    let ghost prev_dst = dst@;
                    if step == 1 {
                        proof {
                            assert(((cur_off as nat) + (last as nat)) * (bw as nat) <= (total_elems as nat) * (bw as nat))
                                by (nonlinear_arith)
                                requires (cur_off as nat) + ((last - 1) as nat) * 1nat < total_elems as nat, last >= 2, bw >= 1;
                        }
                        write_contiguous_row(dst, dtype, cur_off, raw, row_base, last);
                    } else {
                        write_strided_row(dst, dtype, cur_off, step, raw, row_base, last, total_elems);
                    }
                    proof {
                        if tv_and_len {
                            let bwi = bw as int;
                            let c0 = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                            assert(c0 =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, sc_shape@, i)));
                            assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                            assert forall|col: nat| col < last as nat implies
                                #[trigger] tile_global_idx(full_shape@, origin@, sc_shape@, (row_base as nat) + col)
                                    == (cur_off as nat) + col * (step as nat)
                            by {
                                lemma_coord_at_row_col_at(sc_shape@, strides_nat, d_act as int, r as nat, col);
                                let cj = Seq::new(ndim as nat, |i: int| coord_at((row_base as nat) + col, sc_shape@, i));
                                lemma_dot_from_add(origin_nat, cj, strides_nat, 0);
                                assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + cj[i])
                                    =~= tile_global_coord(origin@, sc_shape@, (row_base as nat) + col));
                            };
                            assert forall|j: int| #![trigger raw@[j]] 0 <= j < row_base + last implies
                                le_bytes_to_u64_spec(
                                    dst@,
                                    dtype,
                                    (tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) as int) * bwi,
                                ) == (raw@[j] & dtype.width_mask_spec())
                            by {
                                if j < row_base {
                                    let gj = tile_global_idx(full_shape@, origin@, sc_shape@, j as nat);
                                    lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, j as nat);
                                    assert forall|q: int| 0 <= q < last implies gj as int != #[trigger] strided_pos_spec(cur_off as int, step as int, q) by {
                                        if gj as int == strided_pos_spec(cur_off as int, step as int, q) {
                                            assert(tile_global_idx(full_shape@, origin@, sc_shape@, (row_base as nat) + (q as nat)) == gj);
                                            lemma_tile_global_idx_injective(full_shape@, origin@, sc_shape@, j as nat, (row_base as nat) + (q as nat));
                                            assert(false);
                                        }
                                    };
                                    if step == 1 {
                                        let mod_lo = (cur_off as int) * bwi;
                                        let mod_hi = ((cur_off + last) as int) * bwi;
                                        if (cur_off as nat) <= gj && gj < (cur_off as nat) + (last as nat) {
                                            let q = (gj - (cur_off as nat)) as int;
                                            assert(gj as int == strided_pos_spec(cur_off as int, step as int, q));
                                            assert(false);
                                        }
                                        assert((gj as int) * bwi + bwi <= (total_elems as int) * bwi) by (nonlinear_arith)
                                            requires gj < total_elems as nat, bwi >= 1;
                                        assert((gj as int) * bwi + bwi <= mod_lo || mod_hi <= (gj as int) * bwi) by (nonlinear_arith)
                                            requires !((cur_off as nat) <= gj && gj < (cur_off as nat) + (last as nat)),
                                                     bwi >= 1, mod_lo == (cur_off as int) * bwi, mod_hi == ((cur_off + last) as int) * bwi;
                                        lemma_le_bytes_frame(prev_dst, dst@, dtype, gj as int, mod_lo, mod_hi);
                                    }
                                } else {
                                    let col: nat = (j - row_base) as nat;
                                    assert((row_base as nat) + col == j as nat);
                                    assert(tile_global_idx(full_shape@, origin@, sc_shape@, (row_base as nat) + col) == (cur_off as nat) + col * (step as nat));
                                    if step == 1 {
                                        assert(col * 1nat == col);
                                    }
                                    assert(raw@[row_base as int + col as int] == raw@[j]);
                                }
                            };
                            assert forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * bwi)]
                                g < total_elems as nat && !in_tile_box(full_shape@, origin@, sc_shape@, g)
                            implies le_bytes_to_u64_spec(dst@, dtype, (g as int) * bwi)
                                == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * bwi)
                            by {
                                assert forall|q: int| 0 <= q < last implies g as int != #[trigger] strided_pos_spec(cur_off as int, step as int, q) by {
                                    if g as int == strided_pos_spec(cur_off as int, step as int, q) {
                                        assert(tile_global_idx(full_shape@, origin@, sc_shape@, (row_base as nat) + (q as nat)) == g);
                                        lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, (row_base as nat) + (q as nat));
                                        assert(false);
                                    }
                                };
                                if step == 1 {
                                    let mod_lo = (cur_off as int) * bwi;
                                    let mod_hi = ((cur_off + last) as int) * bwi;
                                    if (cur_off as nat) <= g && g < (cur_off as nat) + (last as nat) {
                                        let q = (g - (cur_off as nat)) as int;
                                        assert(g as int == strided_pos_spec(cur_off as int, step as int, q));
                                        assert(false);
                                    }
                                    assert((g as int) * bwi + bwi <= (total_elems as int) * bwi) by (nonlinear_arith)
                                        requires g < total_elems as nat, bwi >= 1;
                                    assert((g as int) * bwi + bwi <= mod_lo || mod_hi <= (g as int) * bwi) by (nonlinear_arith)
                                        requires !((cur_off as nat) <= g && g < (cur_off as nat) + (last as nat)),
                                                 bwi >= 1, mod_lo == (cur_off as int) * bwi, mod_hi == ((cur_off + last) as int) * bwi;
                                    lemma_le_bytes_frame(prev_dst, dst@, dtype, g as int, mod_lo, mod_hi);
                                }
                            };
                        }
                    }
                    if r + 1 < row_count {
                        if d_act == 0 {
                            proof {
                                if tv_and_len {
                                    lemma_suffix_prod_trailing_ones(sc_shape@, 0int, 1int);
                                    assert(shape_suffix_prod(sc_shape@, 0) == (sc_shape@[0] as nat) * 1nat);
                                    assert(n == last);
                                    assert(row_count == 1) by (nonlinear_arith)
                                        requires (row_count as nat) * (last as nat) == n as nat, n == last, last >= 2;
                                    assert(false);
                                }
                            }
                            return Err(LpcodecError::InvalidHeader("scatter active-0 row count mismatch"));
                        }
                        step_tile_odometer_outer_at(
                            &mut coord,
                            &mut cur_off,
                            full_shape,
                            full_strides,
                            origin,
                            sc_shape,
                            total_elems,
                            d_act,
                            Ghost(r as nat),
                            Ghost(n as nat),
                            Ghost(base_off),
                        )?;
                    }
                    row_base += last;
                    r += 1;
                }
                return Ok(());
            }
        }
    }

    let mut k: usize = 0;
    while k < n
        invariant
            0 <= k <= n,
            n == raw@.len(),
            ndim == full_shape@.len(),
            origin@.len() == ndim,
            coord@.len() == ndim,
            full_strides@.len() == ndim,
            sc_shape@.len() == ndim,
            strides_nat =~= Seq::new(ndim as nat, |i: int| full_strides@[i] as nat),
            origin_nat =~= Seq::new(ndim as nat, |i: int| origin@[i] as nat),
            base_off == dot_from(origin_nat, strides_nat, 0),
            cur_off as nat == base_off + dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), strides_nat, 0),
            bw == dtype.byte_width_spec(),
            dst@.len() == old(dst)@.len(),
            dst@.len() == total_elems * bw,
            tv_and_len == (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
                && raw@.len() as nat == shape_suffix_prod(sc_shape@, 0)),
            tv_and_len ==> (
                n as nat == shape_suffix_prod(sc_shape@, 0)
                && total_elems as nat == shape_suffix_prod(full_shape@, 0)
                && (forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(full_shape@, d + 1))
                && (forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1 && (origin@[d] as nat) + (sc_shape@[d] as nat) <= (full_shape@[d] as nat))
                && (k < n ==> forall|i: int| 0 <= i < ndim ==> coord@[i] < sc_shape@[i] && coord@[i] as nat == coord_at(k as nat, sc_shape@, i))
                && (forall|j: int| #![trigger raw@[j]] 0 <= j < k ==>
                    le_bytes_to_u64_spec(
                        dst@,
                        dtype,
                        (tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) as int) * (bw as int),
                    ) == (raw@[j] & dtype.width_mask_spec()))
                && (forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * (bw as int))]
                    g < total_elems as nat && !in_tile_box(full_shape@, origin@, sc_shape@, g) ==>
                    le_bytes_to_u64_spec(dst@, dtype, (g as int) * (bw as int))
                        == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * (bw as int)))
            ),
        decreases n - k,
    {
        proof {
            if tv_and_len {
                let c_seq = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                assert(c_seq =~= Seq::new(ndim as nat, |i: int| coord_at(k as nat, sc_shape@, i)));
                lemma_dot_from_add(origin_nat, c_seq, strides_nat, 0);
                assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + c_seq[i])
                    =~= tile_global_coord(origin@, sc_shape@, k as nat));
                assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                assert(cur_off as nat == tile_global_idx(full_shape@, origin@, sc_shape@, k as nat));
                lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, k as nat);
            }
        }
        if cur_off >= total_elems {
            return Err(LpcodecError::InvalidHeader("scatter element out of bounds"));
        }
        proof {
            assert(cur_off * bw + bw <= total_elems * bw) by (nonlinear_arith)
                requires cur_off < total_elems, bw >= 1;
        }
        let ghost prev_dst = dst@;
        write_raw_element(dst.as_mut_slice(), dtype, cur_off, raw[k]);
        proof {
            if tv_and_len {
                let bwi = bw as int;
                let mod_lo = (cur_off as int) * bwi;
                let mod_hi = mod_lo + bwi;
                assert forall|j: int| #![trigger raw@[j]] 0 <= j < k + 1 implies
                    le_bytes_to_u64_spec(
                        dst@,
                        dtype,
                        (tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) as int) * bwi,
                    ) == (raw@[j] & dtype.width_mask_spec())
                by {
                    if j < k {
                        let gj = tile_global_idx(full_shape@, origin@, sc_shape@, j as nat);
                        lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, j as nat);
                        if gj == cur_off as nat {
                            lemma_tile_global_idx_injective(full_shape@, origin@, sc_shape@, j as nat, k as nat);
                            assert(false);
                        }
                        assert((gj as int) * bwi + bwi <= (total_elems as int) * bwi) by (nonlinear_arith)
                            requires gj < total_elems as nat, bwi >= 1;
                        assert((gj as int) * bwi + bwi <= mod_lo || mod_hi <= (gj as int) * bwi) by (nonlinear_arith)
                            requires gj != cur_off as nat, bwi >= 1, mod_lo == (cur_off as int) * bwi, mod_hi == mod_lo + bwi;
                        lemma_le_bytes_frame(prev_dst, dst@, dtype, gj as int, mod_lo, mod_hi);
                    }
                };
                assert forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * bwi)]
                    g < total_elems as nat && !in_tile_box(full_shape@, origin@, sc_shape@, g)
                implies le_bytes_to_u64_spec(dst@, dtype, (g as int) * bwi)
                    == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * bwi)
                by {
                    assert(in_tile_box(full_shape@, origin@, sc_shape@, cur_off as nat));
                    assert(g != cur_off as nat);
                    assert((g as int) * bwi + bwi <= (total_elems as int) * bwi) by (nonlinear_arith)
                        requires g < total_elems as nat, bwi >= 1;
                    assert((g as int) * bwi + bwi <= mod_lo || mod_hi <= (g as int) * bwi) by (nonlinear_arith)
                        requires g != cur_off as nat, bwi >= 1, mod_lo == (cur_off as int) * bwi, mod_hi == mod_lo + bwi;
                    lemma_le_bytes_frame(prev_dst, dst@, dtype, g as int, mod_lo, mod_hi);
                };
            }
        }
        if k + 1 < n {
            step_tile_odometer(
                &mut coord,
                &mut cur_off,
                full_shape,
                full_strides,
                origin,
                sc_shape,
                total_elems,
                Ghost(k as nat),
                Ghost(n as nat),
                Ghost(base_off),
            )?;
        }
        k += 1;
    }
    Ok(())
}

/// **THEOREM (Single-Element Read/Write Byte Identity)**:
pub proof fn lemma_extract_scatter_bytes_identity(
    src: Seq<u8>,
    dst: Seq<u8>,
    dtype: Dtype,
    idx: int,
)
    requires
        0 <= idx,
        idx * dtype.byte_width_spec() + dtype.byte_width_spec() <= src.len(),
        idx * dtype.byte_width_spec() + dtype.byte_width_spec() <= dst.len(),
        le_bytes_to_u64_spec(dst, dtype, idx * dtype.byte_width_spec())
            == (le_bytes_to_u64_spec(src, dtype, idx * dtype.byte_width_spec()) & dtype.width_mask_spec()),
    ensures
        forall|d: int| #![trigger dst[idx * dtype.byte_width_spec() + d]]
            0 <= d < dtype.byte_width_spec() ==>
                dst[idx * dtype.byte_width_spec() + d] == src[idx * dtype.byte_width_spec() + d],
{
    let off = idx * dtype.byte_width_spec();
    match dtype {
        Dtype::I8 | Dtype::U8 => {
            let a0 = src[off];
            let b0 = dst[off];
            assert(b0 == a0) by (bit_vector)
                requires (b0 as u64) == ((a0 as u64) & 0xFFu64);
        }
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            let a0 = src[off];
            let a1 = src[off + 1];
            let b0 = dst[off];
            let b1 = dst[off + 1];
            assert(b0 == a0 && b1 == a1) by (bit_vector)
                requires ((b0 as u64) | ((b1 as u64) << 8u64))
                    == (((a0 as u64) | ((a1 as u64) << 8u64)) & 0xFFFFu64);
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => {
            let a0 = src[off];
            let a1 = src[off + 1];
            let a2 = src[off + 2];
            let a3 = src[off + 3];
            let b0 = dst[off];
            let b1 = dst[off + 1];
            let b2 = dst[off + 2];
            let b3 = dst[off + 3];
            assert(b0 == a0 && b1 == a1 && b2 == a2 && b3 == a3) by (bit_vector)
                requires ((b0 as u64) | ((b1 as u64) << 8u64) | ((b2 as u64) << 16u64) | ((b3 as u64) << 24u64))
                    == (((a0 as u64) | ((a1 as u64) << 8u64) | ((a2 as u64) << 16u64) | ((a3 as u64) << 24u64)) & 0xFFFF_FFFFu64);
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 => {
            let a0 = src[off];
            let a1 = src[off + 1];
            let a2 = src[off + 2];
            let a3 = src[off + 3];
            let a4 = src[off + 4];
            let a5 = src[off + 5];
            let a6 = src[off + 6];
            let a7 = src[off + 7];
            let b0 = dst[off];
            let b1 = dst[off + 1];
            let b2 = dst[off + 2];
            let b3 = dst[off + 3];
            let b4 = dst[off + 4];
            let b5 = dst[off + 5];
            let b6 = dst[off + 6];
            let b7 = dst[off + 7];
            assert(b0 == a0 && b1 == a1 && b2 == a2 && b3 == a3
                && b4 == a4 && b5 == a5 && b6 == a6 && b7 == a7) by (bit_vector)
                requires ((b0 as u64) | ((b1 as u64) << 8u64) | ((b2 as u64) << 16u64) | ((b3 as u64) << 24u64)
                    | ((b4 as u64) << 32u64) | ((b5 as u64) << 40u64) | ((b6 as u64) << 48u64) | ((b7 as u64) << 56u64))
                    == (((a0 as u64) | ((a1 as u64) << 8u64) | ((a2 as u64) << 16u64) | ((a3 as u64) << 24u64)
                    | ((a4 as u64) << 32u64) | ((a5 as u64) << 40u64) | ((a6 as u64) << 48u64) | ((a7 as u64) << 56u64))
                    & 0xFFFF_FFFF_FFFF_FFFFu64);
        }
    }
}

/// Pure spec: origin vector of flat tile index `si` given `(grid, clamped_sc)`.
pub open spec fn grid_tile_origin_spec(grid: Seq<usize>, clamped_sc: Seq<usize>, si: nat) -> Seq<usize> {
    Seq::new(grid.len(), |d: int| (coord_at(si, grid, d) * (clamped_sc[d] as nat)) as usize)
}

/// Pure spec: clipped shape vector of flat tile index `si` given `(full_shape, grid, clamped_sc)`.
pub open spec fn grid_tile_clipped_spec(
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    si: nat,
) -> Seq<usize> {
    Seq::new(full_shape.len(), |d: int| {
        let o = coord_at(si, grid, d) * (clamped_sc[d] as nat);
        let rem = (full_shape[d] as nat - o) as nat;
        (if rem < clamped_sc[d] as nat { rem } else { clamped_sc[d] as nat }) as usize
    })
}

#[verifier::opaque]
pub open spec fn nat_div(a: nat, b: nat) -> nat {
    if b == 0 { 0 } else { a / b }
}

#[verifier::opaque]
pub open spec fn nat_mod(a: nat, b: nat) -> nat {
    if b == 0 { 0 } else { a % b }
}

proof fn lemma_nat_div_mod_axis(f: usize, s: usize, g: usize, cd: nat)
    requires
        f >= 1,
        1 <= s <= f,
        g >= 1,
        g as nat == ((f - 1) as nat) / (s as nat) + 1,
        cd < f as nat,
    ensures
        nat_div(cd, s as nat) < g as nat,
        nat_mod(cd, s as nat) < s as nat,
        nat_div(cd, s as nat) * (s as nat) + nat_mod(cd, s as nat) == cd,
        nat_mod(cd, s as nat) < (f as nat - nat_div(cd, s as nat) * (s as nat)),
{
    reveal(nat_div);
    reveal(nat_mod);
    let sn: nat = s as nat;
    let fnat: nat = f as nat;
    let q: nat = cd / sn;
    let r: nat = cd % sn;
    assert(cd == q * sn + r && r < sn) by (nonlinear_arith)
        requires sn >= 1, q == cd / sn, r == cd % sn;
    assert(q <= ((fnat - 1) as nat) / sn) by (nonlinear_arith)
        requires sn >= 1, fnat >= 1, cd <= fnat - 1, q == cd / sn;
    assert(q < g as nat);
}

proof fn lemma_nat_div_mod_unique(s: usize, q1: nat, r1: nat, q2: nat, r2: nat)
    requires
        s >= 1,
        r1 < s as nat,
        r2 < s as nat,
        q1 * (s as nat) + r1 == q2 * (s as nat) + r2,
    ensures
        q1 == q2 && r1 == r2,
{
    let sn = s as int;
    let v = (q1 * (s as nat) + r1) as int;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(v, sn, q1 as int, r1 as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(v, sn, q2 as int, r2 as int);
}

/// Pure spec: unique owning flat tile ID `0 <= id < prod(grid)` for global element `g`.
#[verifier::opaque]
pub open spec fn elem_tile_id_spec(
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    g: nat,
) -> nat {
    let tc = Seq::new(full_shape.len(), |d: int| nat_div(coord_at(g, full_shape, d), clamped_sc[d] as nat));
    let gstrides = Seq::new(grid.len(), |d: int| shape_suffix_prod(grid, d + 1));
    dot_from(tc, gstrides, 0)
}

pub(crate) proof fn lemma_elem_tile_id_bound(
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    g: nat,
)
    requires
        grid.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        forall|d: int| #![trigger full_shape[d]] 0 <= d < full_shape.len() ==> (
            full_shape[d] >= 1
            && 1 <= clamped_sc[d] <= full_shape[d]
            && grid[d] >= 1
            && grid[d] as nat == nat_div((full_shape[d] - 1) as nat, clamped_sc[d] as nat) + 1
        ),
        g < shape_suffix_prod(full_shape, 0),
    ensures
        elem_tile_id_spec(full_shape, grid, clamped_sc, g) < shape_suffix_prod(grid, 0),
        forall|d: int| 0 <= d < full_shape.len() ==> (
            #[trigger] coord_at(elem_tile_id_spec(full_shape, grid, clamped_sc, g), grid, d)
                == nat_div(coord_at(g, full_shape, d), clamped_sc[d] as nat)
            && nat_div(coord_at(g, full_shape, d), clamped_sc[d] as nat) * (clamped_sc[d] as nat)
                + nat_mod(coord_at(g, full_shape, d), clamped_sc[d] as nat) == coord_at(g, full_shape, d)
            && nat_mod(coord_at(g, full_shape, d), clamped_sc[d] as nat) < clamped_sc[d] as nat
            && nat_mod(coord_at(g, full_shape, d), clamped_sc[d] as nat)
                < (full_shape[d] as nat - nat_div(coord_at(g, full_shape, d), clamped_sc[d] as nat) * (clamped_sc[d] as nat))
        ),
{
    reveal(elem_tile_id_spec);
    let ndim = full_shape.len();
    let tc = Seq::new(ndim, |d: int| nat_div(coord_at(g, full_shape, d), clamped_sc[d] as nat));
    assert forall|d: int| #![trigger grid[d]] #![trigger tc[d]] 0 <= d < grid.len() implies
        grid[d] >= 1 && tc[d] < grid[d]
    by {
        assert(full_shape[d] >= 1 || full_shape[d] == 0);
        lemma_suffix_prod_pos(full_shape, d + 1);
        reveal(nat_div);
        lemma_nat_div_mod_axis(full_shape[d], clamped_sc[d], grid[d], coord_at(g, full_shape, d));
    };
    lemma_mixed_radix_decode(tc, grid, 0);
    let tid = elem_tile_id_spec(full_shape, grid, clamped_sc, g);
    assert forall|d: int| 0 <= d < full_shape.len() implies (
        #[trigger] coord_at(tid, grid, d) == nat_div(coord_at(g, full_shape, d), clamped_sc[d] as nat)
        && nat_div(coord_at(g, full_shape, d), clamped_sc[d] as nat) * (clamped_sc[d] as nat)
            + nat_mod(coord_at(g, full_shape, d), clamped_sc[d] as nat) == coord_at(g, full_shape, d)
        && nat_mod(coord_at(g, full_shape, d), clamped_sc[d] as nat) < clamped_sc[d] as nat
        && nat_mod(coord_at(g, full_shape, d), clamped_sc[d] as nat)
            < (full_shape[d] as nat - nat_div(coord_at(g, full_shape, d), clamped_sc[d] as nat) * (clamped_sc[d] as nat))
    ) by {
        assert(full_shape[d] >= 1 || full_shape[d] == 0);
        lemma_suffix_prod_pos(full_shape, d + 1);
        assert(coord_at(tid, grid, d) == tc[d]);
        reveal(nat_div);
        lemma_nat_div_mod_axis(full_shape[d], clamped_sc[d], grid[d], coord_at(g, full_shape, d));
    };
}

proof fn lemma_tile_origin_clipped_at(
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    si: nat,
    d: int,
)
    requires
        grid.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        forall|k: int| #![trigger grid[k]] 0 <= k < grid.len() ==> grid[k] >= 1,
        0 <= d < full_shape.len(),
        full_shape[d] >= 1,
        1 <= clamped_sc[d] <= full_shape[d],
        ((grid[d] - 1) as nat) * (clamped_sc[d] as nat) < (full_shape[d] as nat),
        si < shape_suffix_prod(grid, 0),
    ensures
        ({
            let o = grid_tile_origin_spec(grid, clamped_sc, si)[d] as nat;
            let cl = grid_tile_clipped_spec(full_shape, grid, clamped_sc, si)[d] as nat;
            let tc_d = coord_at(si, grid, d);
            o == tc_d * (clamped_sc[d] as nat)
                && o < full_shape[d] as nat
                && cl <= clamped_sc[d] as nat
                && cl == (if (full_shape[d] as nat - o) < clamped_sc[d] as nat {
                    (full_shape[d] as nat - o) as nat
                } else {
                    clamped_sc[d] as nat
                })
        }),
{
    lemma_suffix_prod_pos(grid, d + 1);
    let tc_d = coord_at(si, grid, d);
    assert(grid[d] >= 1);
    assert(tc_d < grid[d] as nat);
    let s = clamped_sc[d] as nat;
    assert(tc_d * s <= ((grid[d] - 1) as nat) * s) by (nonlinear_arith)
        requires tc_d <= (grid[d] - 1) as nat, s >= 1;
}

/// **THEOREM (Global-to-Tile Exact Partition)**:
pub proof fn lemma_elem_in_tile_iff_id_eq(
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    g: nat,
    si: nat,
)
    requires
        grid.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        forall|d: int| #![trigger full_shape[d]] 0 <= d < full_shape.len() ==> (
            full_shape[d] >= 1
            && 1 <= clamped_sc[d] <= full_shape[d]
            && grid[d] >= 1
            && grid[d] as nat == ((full_shape[d] - 1) as nat) / (clamped_sc[d] as nat) + 1
            && ((grid[d] - 1) as nat) * (clamped_sc[d] as nat) < (full_shape[d] as nat)
        ),
        g < shape_suffix_prod(full_shape, 0),
        si < shape_suffix_prod(grid, 0),
    ensures
        elem_tile_id_spec(full_shape, grid, clamped_sc, g) < shape_suffix_prod(grid, 0),
        in_tile_box(
            full_shape,
            grid_tile_origin_spec(grid, clamped_sc, si),
            grid_tile_clipped_spec(full_shape, grid, clamped_sc, si),
            g,
        ) <==> (elem_tile_id_spec(full_shape, grid, clamped_sc, g) == si),
{
    reveal(in_tile_box);
    let ndim = full_shape.len();
    assert forall|k: int| #![trigger grid[k]] 0 <= k < grid.len() implies grid[k] >= 1 by {
        assert(full_shape[k] >= 1 || full_shape[k] == 0);
    };
    assert forall|d: int| #![trigger full_shape[d]] 0 <= d < full_shape.len() implies (
        full_shape[d] >= 1
        && 1 <= clamped_sc[d] <= full_shape[d]
        && grid[d] >= 1
        && grid[d] as nat == nat_div((full_shape[d] - 1) as nat, clamped_sc[d] as nat) + 1
    ) by {
        assert(full_shape[d] >= 1 || full_shape[d] == 0);
        reveal(nat_div);
    };
    lemma_elem_tile_id_bound(full_shape, grid, clamped_sc, g);
    let tid = elem_tile_id_spec(full_shape, grid, clamped_sc, g);
    let orig_si = grid_tile_origin_spec(grid, clamped_sc, si);
    let clip_si = grid_tile_clipped_spec(full_shape, grid, clamped_sc, si);

    if tid == si {
        assert forall|d: int| 0 <= d < ndim implies
            (orig_si[d] as nat) <= #[trigger] coord_at(g, full_shape, d)
            && coord_at(g, full_shape, d) < (orig_si[d] as nat) + (clip_si[d] as nat)
        by {
            assert(full_shape[d] >= 1 || full_shape[d] == 0);
            lemma_tile_origin_clipped_at(full_shape, grid, clamped_sc, si, d);
            assert(coord_at(tid, grid, d) == nat_div(coord_at(g, full_shape, d), clamped_sc[d] as nat));
        };
    }

    if in_tile_box(full_shape, orig_si, clip_si, g) {
        let tc = Seq::new(ndim, |d: int| nat_div(coord_at(g, full_shape, d), clamped_sc[d] as nat));
        let tc_si = Seq::new(ndim, |d: int| coord_at(si, grid, d));
        assert forall|d: int| 0 <= d < ndim implies tc[d] == tc_si[d] by {
            assert(full_shape[d] >= 1 || full_shape[d] == 0);
            assert(coord_at(tid, grid, d) == nat_div(coord_at(g, full_shape, d), clamped_sc[d] as nat));
            lemma_tile_origin_clipped_at(full_shape, grid, clamped_sc, si, d);
            assert((orig_si[d] as nat) <= coord_at(g, full_shape, d));
            assert(coord_at(g, full_shape, d) < (orig_si[d] as nat) + (clip_si[d] as nat));
            let r_si = (coord_at(g, full_shape, d) - (orig_si[d] as nat)) as nat;
            assert(coord_at(si, grid, d) * (clamped_sc[d] as nat) + r_si == coord_at(g, full_shape, d));
            assert(r_si < clamped_sc[d] as nat);
            lemma_nat_div_mod_unique(
                clamped_sc[d],
                nat_div(coord_at(g, full_shape, d), clamped_sc[d] as nat),
                nat_mod(coord_at(g, full_shape, d), clamped_sc[d] as nat),
                coord_at(si, grid, d),
                r_si,
            );
        };
        assert(tc =~= tc_si);
        reveal(elem_tile_id_spec);
        lemma_mixed_radix_reconstruct(si, grid, 0);
        vstd::arithmetic::div_mod::lemma_small_mod(si, shape_suffix_prod(grid, 0));
        assert(tid == si);
    }
}

/// **THEOREM (All-Elements Byte Identity)**:
pub proof fn lemma_all_elems_bytes_eq(
    src: Seq<u8>,
    dst: Seq<u8>,
    dtype: Dtype,
    total_elems: usize,
)
    requires
        src.len() == total_elems * dtype.byte_width_spec(),
        dst.len() == total_elems * dtype.byte_width_spec(),
        forall|g: nat| g < total_elems as nat ==>
            #[trigger] le_bytes_to_u64_spec(dst, dtype, (g as int) * (dtype.byte_width_spec() as int))
                == (le_bytes_to_u64_spec(src, dtype, (g as int) * (dtype.byte_width_spec() as int)) & dtype.width_mask_spec()),
    ensures
        dst =~= src,
{
    let bw = dtype.byte_width_spec() as int;
    assert forall|b: int| 0 <= b < dst.len() implies dst[b] == src[b] by {
        assert(bw == 1 || bw == 2 || bw == 4 || bw == 8);
        let g: int = b / bw;
        let d: int = b % bw;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(b, bw);
        assert(0 <= g < total_elems as int && g * bw + bw <= (total_elems as int) * bw) by (nonlinear_arith)
            requires 0 <= b < (total_elems as int) * bw, bw >= 1, g == b / bw;
        let gn: nat = g as nat;
        assert(le_bytes_to_u64_spec(dst, dtype, (gn as int) * bw)
            == (le_bytes_to_u64_spec(src, dtype, (gn as int) * bw) & dtype.width_mask_spec()));
        lemma_extract_scatter_bytes_identity(src, dst, dtype, g);
        assert(b == g * bw + d) by (nonlinear_arith)
            requires b == bw * g + d;
    };
}

/// Pack a slice of decoded `u64` raw elements into compact little-endian bytes (`raw.len() * bw`).
pub(crate) fn pack_u64_to_le_bytes(raw: &[u64], dtype: Dtype) -> (out: Vec<u8>)
    requires
        raw@.len() * dtype.byte_width_spec() <= usize::MAX,
    ensures
        out@.len() == raw@.len() * dtype.byte_width_spec(),
        out@ == u64_elems_to_le_bytes_spec(raw@, dtype),
{
    let n = raw.len();
    let bw = dtype.byte_width();
    let total_bytes = n * bw;
    let mut out = crate::decoder::make_u8_zeros(total_bytes);
    write_contiguous_row(&mut out, dtype, 0, raw, 0, n);
    proof {
        assert forall|g: nat| g < raw@.len() implies
            #[trigger] le_bytes_to_u64_spec(out@, dtype, (g as int) * (dtype.byte_width_spec() as int))
                == (raw@[g as int] & dtype.width_mask_spec())
        by {
            let j: int = g as int;
            assert((0int + j) * (bw as int) == j * (bw as int));
            assert(raw@[0int + j] == raw@[j]);
        };
        lemma_bytes_eq_u64_elems_pack(out@, raw@, dtype);
        assert(out@ =~= u64_elems_to_le_bytes_spec(raw@, dtype));
    }
    out
}

proof fn lemma_le_bytes_eq_from_slice(
    a: Seq<u8>,
    b: Seq<u8>,
    dtype: Dtype,
    off_a: int,
    off_b: int,
)
    requires
        0 <= off_a,
        0 <= off_b,
        off_a + dtype.byte_width_spec() <= a.len(),
        off_b + dtype.byte_width_spec() <= b.len(),
        forall|k: int| 0 <= k < dtype.byte_width_spec() ==> #[trigger] a[off_a + k] == b[off_b + k],
    ensures
        le_bytes_to_u64_spec(a, dtype, off_a) == le_bytes_to_u64_spec(b, dtype, off_b),
{
    match dtype {
        Dtype::I8 | Dtype::U8 => {
            assert(a[off_a + 0] == b[off_b + 0]);
        }
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            assert(a[off_a + 0] == b[off_b + 0] && a[off_a + 1] == b[off_b + 1]);
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => {
            assert(a[off_a + 0] == b[off_b + 0] && a[off_a + 1] == b[off_b + 1]
                && a[off_a + 2] == b[off_b + 2] && a[off_a + 3] == b[off_b + 3]);
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 => {
            assert(a[off_a + 0] == b[off_b + 0] && a[off_a + 1] == b[off_b + 1]
                && a[off_a + 2] == b[off_b + 2] && a[off_a + 3] == b[off_b + 3]
                && a[off_a + 4] == b[off_b + 4] && a[off_a + 5] == b[off_b + 5]
                && a[off_a + 6] == b[off_b + 6] && a[off_a + 7] == b[off_b + 7]);
        }
    }
}

/// Copy `count` packed little-endian elements (`count * bw` bytes) contiguously from `src` to `dst`.
fn copy_contiguous_elems_bytes(
    dst: &mut Vec<u8>,
    dtype: Dtype,
    dst_elem: usize,
    src: &[u8],
    src_elem: usize,
    count: usize,
    Ghost(raw): Ghost<Seq<u64>>,
)
    requires
        src@ =~= u64_elems_to_le_bytes_spec(raw, dtype),
        src_elem + count <= raw.len(),
        ((dst_elem as nat) + (count as nat)) * (dtype.byte_width_spec() as nat) <= old(dst)@.len(),
    ensures
        final(dst)@.len() == old(dst)@.len(),
        forall|j: int| 0 <= j < count ==>
            le_bytes_to_u64_spec(final(dst)@, dtype, (dst_elem as int + j) * (dtype.byte_width_spec() as int))
                == (#[trigger] raw[src_elem as int + j] & dtype.width_mask_spec()),
        forall|b: int| 0 <= b < old(dst)@.len()
            && (b < (dst_elem as int) * (dtype.byte_width_spec() as int)
                || b >= ((dst_elem + count) as int) * (dtype.byte_width_spec() as int)) ==>
            final(dst)@[b] == old(dst)@[b],
{
    let bw = dtype.byte_width();
    let ghost dst_len = dst@.len();
    let dst_len_u = dst.len();
    let slen = src.len();
    proof {
        assert((dst_elem as nat) * (bw as nat) <= dst_len_u
            && (count as nat) * (bw as nat) <= dst_len_u
            && ((dst_elem as nat) + (count as nat)) * (bw as nat) == (dst_elem as nat) * (bw as nat) + (count as nat) * (bw as nat))
            by (nonlinear_arith)
            requires ((dst_elem as nat) + (count as nat)) * (bw as nat) <= dst_len_u, bw >= 1;
        reveal(u64_elems_to_le_bytes_spec);
        assert(((src_elem as nat) + (count as nat)) * (bw as nat) <= slen
            && (src_elem as nat) * (bw as nat) <= slen
            && (count as nat) * (bw as nat) <= slen
            && (src_elem as nat) * (bw as nat) + (count as nat) * (bw as nat) == ((src_elem as nat) + (count as nat)) * (bw as nat))
            by (nonlinear_arith)
            requires src_elem + count <= raw.len(), slen as nat == raw.len() * (bw as nat), bw >= 1;
    }
    let dst_boff: usize = dst_elem * bw;
    let src_boff: usize = src_elem * bw;
    let nbytes: usize = count * bw;
    let src_row = vstd::slice::slice_subrange(src, src_boff, src_boff + nbytes);
    let mut bi: usize = 0;
    while bi < nbytes
        invariant
            0 <= bi <= nbytes,
            bw == dtype.byte_width_spec(),
            dst_len == dst_len_u as int,
            dst@.len() == dst_len,
            dst_boff == dst_elem * bw,
            src_boff == src_elem * bw,
            nbytes == count * bw,
            dst_boff + nbytes <= dst_len_u,
            src_boff + nbytes <= slen,
            slen == src@.len(),
            src_row@.len() == nbytes,
            src_row@ =~= src@.subrange(src_boff as int, (src_boff + nbytes) as int),
            forall|k: int| 0 <= k < bi ==> #[trigger] dst@[dst_boff as int + k] == src@[src_boff as int + k],
            forall|b: int| 0 <= b < dst_len && (b < dst_boff as int || b >= (dst_boff + nbytes) as int) ==>
                dst@[b] == old(dst)@[b],
        decreases nbytes - bi,
    {
        dst.set(dst_boff + bi, src_row[bi]);
        bi += 1;
    }
    proof {
        let bwi = bw as int;
        assert forall|j: int| 0 <= j < count implies
            le_bytes_to_u64_spec(dst@, dtype, (dst_elem as int + j) * bwi)
                == (#[trigger] raw[src_elem as int + j] & dtype.width_mask_spec())
        by {
            let g_src: nat = (src_elem as int + j) as nat;
            lemma_u64_elems_to_le_bytes_at(raw, dtype, g_src);
            let doff = (dst_elem as int + j) * bwi;
            let soff = (src_elem as int + j) * bwi;
            assert(doff == (dst_boff as int) + j * bwi && soff == (src_boff as int) + j * bwi
                && doff + bwi <= dst_len && soff + bwi <= slen as int) by (nonlinear_arith)
                requires 0 <= j < count, dst_boff == dst_elem * bw, src_boff == src_elem * bw,
                         nbytes == count * bw, dst_boff + nbytes <= dst_len, src_boff + nbytes <= slen,
                         bwi == bw as int, bwi >= 1,
                         doff == (dst_elem as int + j) * bwi, soff == (src_elem as int + j) * bwi;
            assert forall|d: int| 0 <= d < bwi implies #[trigger] dst@[doff + d] == src@[soff + d] by {
                let k = j * bwi + d;
                assert(0 <= k < nbytes as int) by (nonlinear_arith)
                    requires 0 <= j < count, 0 <= d < bwi, nbytes == count * bw, bwi == bw as int, k == j * bwi + d;
                assert(dst@[dst_boff as int + k] == src@[src_boff as int + k]);
            };
            lemma_le_bytes_eq_from_slice(dst@, src@, dtype, doff, soff);
        };
    }
}

/// Copy `count` packed little-endian elements from `src` into strided positions `start_elem + j * step` of `dst`.
#[allow(clippy::too_many_arguments)]
fn copy_strided_elems_bytes(
    dst: &mut Vec<u8>,
    dtype: Dtype,
    start_elem: usize,
    step: usize,
    src: &[u8],
    src_elem: usize,
    count: usize,
    total_elems: usize,
    Ghost(raw): Ghost<Seq<u64>>,
)
    requires
        step >= 1,
        count >= 2,
        src@ =~= u64_elems_to_le_bytes_spec(raw, dtype),
        src_elem + count <= raw.len(),
        old(dst)@.len() == total_elems * dtype.byte_width_spec(),
        (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
    ensures
        final(dst)@.len() == old(dst)@.len(),
        forall|j: int| 0 <= j < count ==>
            le_bytes_to_u64_spec(final(dst)@, dtype, (start_elem as int + j * (step as int)) * (dtype.byte_width_spec() as int))
                == (#[trigger] raw[src_elem as int + j] & dtype.width_mask_spec()),
        forall|g: nat| #![trigger le_bytes_to_u64_spec(final(dst)@, dtype, (g as int) * (dtype.byte_width_spec() as int))]
            g < total_elems as nat
            && (forall|q: int| 0 <= q < count ==> g as int != #[trigger] strided_pos_spec(start_elem as int, step as int, q)) ==>
            le_bytes_to_u64_spec(final(dst)@, dtype, (g as int) * (dtype.byte_width_spec() as int))
                == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * (dtype.byte_width_spec() as int)),
{
    let bw = dtype.byte_width();
    let dst_len_u = dst.len();
    let slen = src.len();
    let ghost dst_len = dst@.len();
    proof {
        assert((start_elem as nat) * (bw as nat) <= dst_len_u
            && (step as nat) * (bw as nat) <= dst_len_u) by (nonlinear_arith)
            requires step >= 1, count >= 2, bw >= 1,
                     (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
                     dst_len_u == total_elems * bw;
        reveal(u64_elems_to_le_bytes_spec);
        assert(((src_elem as nat) + (count as nat)) * (bw as nat) <= slen
            && (src_elem as nat) * (bw as nat) <= slen
            && (count as nat) * (bw as nat) <= slen
            && (src_elem as nat) * (bw as nat) + (count as nat) * (bw as nat) == ((src_elem as nat) + (count as nat)) * (bw as nat))
            by (nonlinear_arith)
            requires src_elem + count <= raw.len(), slen as nat == raw.len() * (bw as nat), bw >= 1;
    }
    let byte_step: usize = step * bw;
    let src_boff: usize = src_elem * bw;
    let row_bytes: usize = count * bw;
    let src_row = vstd::slice::slice_subrange(src, src_boff, src_boff + row_bytes);
    match dtype {
        Dtype::I8 | Dtype::U8 => {
            proof {
                assert(bw == 1);
                assert(byte_step == step && dst_len == total_elems as int && src_boff == src_elem && row_bytes == count) by (nonlinear_arith)
                    requires bw == 1, byte_step == step * bw, dst_len == total_elems * bw, src_boff == src_elem * bw, row_bytes == count * bw;
            }
            let mut off: usize = start_elem;
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    matches!(dtype, Dtype::I8 | Dtype::U8),
                    bw == 1,
                    step >= 1,
                    byte_step == step,
                    dst_len == dst_len_u as int,
                    dst_len == total_elems,
                    src_boff == src_elem,
                    src_elem + count <= raw.len(),
                    src_boff + count <= slen,
                    slen == src@.len(),
                    src@ =~= u64_elems_to_le_bytes_spec(raw, dtype),
                    src_row@.len() == count,
                    src_row@ =~= src@.subrange(src_boff as int, (src_boff + count) as int),
                    (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
                    j < count ==> off as nat == (start_elem as nat) + (j as nat) * (step as nat),
                    dst@.len() == dst_len,
                    forall|q: int| 0 <= q < j ==>
                        le_bytes_to_u64_spec(dst@, dtype, start_elem as int + q * (step as int))
                            == (#[trigger] raw[src_elem as int + q] & dtype.width_mask_spec()),
                    forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, g as int)]
                        g < total_elems as nat
                        && (forall|q: int| 0 <= q < j ==> g as int != #[trigger] strided_pos_spec(start_elem as int, step as int, q)) ==>
                        le_bytes_to_u64_spec(dst@, dtype, g as int)
                            == le_bytes_to_u64_spec(old(dst)@, dtype, g as int),
                decreases count - j,
            {
                proof {
                    assert((off as nat) < total_elems as nat) by (nonlinear_arith)
                        requires j < count, step >= 1,
                                 off as nat == (start_elem as nat) + (j as nat) * (step as nat),
                                 (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat;
                }
                let b0 = src_row[j];
                let ghost pre = dst@;
                dst.set(off, b0);
                proof {
                    lemma_u64_elems_to_le_bytes_at(raw, dtype, (src_elem + j) as nat);
                    assert(dst@[off as int] == src@[(src_elem + j) as int]);
                    assert(le_bytes_to_u64_spec(dst@, dtype, off as int)
                        == le_bytes_to_u64_spec(src@, dtype, (src_elem + j) as int));
                    assert(((src_elem + j) as int) * 1int == (src_elem + j) as int);
                    assert forall|q: int| 0 <= q < j + 1 implies
                        le_bytes_to_u64_spec(dst@, dtype, start_elem as int + q * (step as int))
                            == (#[trigger] raw[src_elem as int + q] & dtype.width_mask_spec())
                    by {
                        if q < j {
                            let qi = start_elem as int + q * (step as int);
                            assert(0 <= qi && qi < off as int && qi * 1int + 1 <= dst_len) by (nonlinear_arith)
                                requires 0 <= q < j, step >= 1, qi == start_elem as int + q * (step as int),
                                         off as int == start_elem as int + (j as int) * (step as int),
                                         off < total_elems, dst_len == total_elems;
                            lemma_le_bytes_frame(pre, dst@, dtype, qi, off as int, (off + 1) as int);
                        }
                    };
                    assert forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, g as int)]
                        g < total_elems as nat
                        && (forall|q: int| 0 <= q < j + 1 ==> g as int != #[trigger] strided_pos_spec(start_elem as int, step as int, q))
                    implies le_bytes_to_u64_spec(dst@, dtype, g as int)
                        == le_bytes_to_u64_spec(old(dst)@, dtype, g as int)
                    by {
                        assert(g as int != strided_pos_spec(start_elem as int, step as int, j as int));
                        lemma_le_bytes_frame(pre, dst@, dtype, g as int, off as int, (off + 1) as int);
                    };
                }
                if j + 1 < count {
                    proof {
                        assert((off as nat) + (byte_step as nat) == (start_elem as nat) + ((j + 1) as nat) * (step as nat)
                            && (off as nat) + (byte_step as nat) < total_elems as nat) by (nonlinear_arith)
                            requires j + 1 < count, step >= 1, byte_step == step,
                                     off as nat == (start_elem as nat) + (j as nat) * (step as nat),
                                     (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat;
                    }
                    off += byte_step;
                }
                j += 1;
            }
            proof {
                assert forall|q: int| 0 <= q < count implies
                    le_bytes_to_u64_spec(dst@, dtype, (start_elem as int + q * (step as int)) * (dtype.byte_width_spec() as int))
                        == (#[trigger] raw[src_elem as int + q] & dtype.width_mask_spec())
                by {
                    assert((start_elem as int + q * (step as int)) * 1int == start_elem as int + q * (step as int));
                };
                assert forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * (dtype.byte_width_spec() as int))]
                    g < total_elems as nat
                    && (forall|q: int| 0 <= q < count ==> g as int != #[trigger] strided_pos_spec(start_elem as int, step as int, q))
                implies le_bytes_to_u64_spec(dst@, dtype, (g as int) * (dtype.byte_width_spec() as int))
                    == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * (dtype.byte_width_spec() as int))
                by {
                    assert((g as int) * 1int == g as int);
                };
            }
        }
        _ => {
            let mut off: usize = start_elem * bw;
            let mut j: usize = 0;
            while j < count
                invariant
                    0 <= j <= count,
                    bw == dtype.byte_width_spec(),
                    step >= 1,
                    byte_step == step * bw,
                    dst_len == dst_len_u as int,
                    dst_len == total_elems * bw,
                    src_boff == src_elem * bw,
                    row_bytes == count * bw,
                    src_boff + row_bytes <= slen,
                    slen == src@.len(),
                    src_elem + count <= raw.len(),
                    src@ =~= u64_elems_to_le_bytes_spec(raw, dtype),
                    src_row@.len() == row_bytes,
                    src_row@ =~= src@.subrange(src_boff as int, (src_boff + row_bytes) as int),
                    (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
                    j < count ==> off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * (bw as nat),
                    dst@.len() == dst_len,
                    forall|q: int| 0 <= q < j ==>
                        le_bytes_to_u64_spec(dst@, dtype, (start_elem as int + q * (step as int)) * (bw as int))
                            == (#[trigger] raw[src_elem as int + q] & dtype.width_mask_spec()),
                    forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * (bw as int))]
                        g < total_elems as nat
                        && (forall|q: int| 0 <= q < j ==> g as int != #[trigger] strided_pos_spec(start_elem as int, step as int, q)) ==>
                        le_bytes_to_u64_spec(dst@, dtype, (g as int) * (bw as int))
                            == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * (bw as int)),
                decreases count - j,
            {
                proof {
                    assert((off as nat) + (bw as nat) <= dst_len_u as nat) by (nonlinear_arith)
                        requires j < count, step >= 1, bw >= 1,
                                 off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * (bw as nat),
                                 (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
                                 dst_len_u == total_elems * bw;
                    assert((j as nat) * (bw as nat) + (bw as nat) <= row_bytes as nat) by (nonlinear_arith)
                        requires j < count, bw >= 1, row_bytes == count * bw;
                }
                let ghost pre = dst@;
                let sb: usize = j * bw;
                let mut d: usize = 0;
                while d < bw
                    invariant
                        0 <= d <= bw,
                        bw == dtype.byte_width_spec(),
                        dst_len == dst_len_u as int,
                        dst@.len() == dst_len,
                        off + bw <= dst_len_u,
                        sb == j * bw,
                        sb + bw <= row_bytes,
                        src_boff + row_bytes <= slen,
                        slen == src@.len(),
                        src_row@.len() == row_bytes,
                        src_row@ =~= src@.subrange(src_boff as int, (src_boff + row_bytes) as int),
                        forall|k: int| 0 <= k < d ==> #[trigger] dst@[off as int + k] == src@[src_boff as int + sb as int + k],
                        forall|b: int| 0 <= b < dst_len && (b < off as int || b >= (off + bw) as int) ==>
                            dst@[b] == pre[b],
                    decreases bw - d,
                {
                    dst.set(off + d, src_row[sb + d]);
                    d += 1;
                }
                proof {
                    let bwi = bw as int;
                    lemma_u64_elems_to_le_bytes_at(raw, dtype, (src_elem + j) as nat);
                    assert(src_boff as int + sb as int == (src_elem as int + j as int) * bwi
                        && src_boff as int + sb as int + bwi <= slen as int) by (nonlinear_arith)
                        requires src_boff == src_elem * bw, sb == j * bw, bwi == bw as int,
                                 sb + bw <= row_bytes, src_boff + row_bytes <= slen;
                    lemma_le_bytes_eq_from_slice(dst@, src@, dtype, off as int, src_boff as int + sb as int);
                    assert forall|q: int| 0 <= q < j + 1 implies
                        le_bytes_to_u64_spec(dst@, dtype, (start_elem as int + q * (step as int)) * bwi)
                            == (#[trigger] raw[src_elem as int + q] & dtype.width_mask_spec())
                    by {
                        if q < j {
                            assert(0 <= (start_elem as int + q * (step as int)) * bwi
                                && (start_elem as int + q * (step as int)) * bwi + bwi <= off as int
                                && (start_elem as int + q * (step as int)) * bwi + bwi <= dst_len) by (nonlinear_arith)
                                requires 0 <= q < j, step >= 1, bwi >= 1,
                                         off as int == (start_elem as int + (j as int) * (step as int)) * bwi,
                                         off as int + bwi <= dst_len;
                            lemma_le_bytes_frame(pre, dst@, dtype, start_elem as int + q * (step as int), off as int, (off + bw) as int);
                        }
                    };
                    assert forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * bwi)]
                        g < total_elems as nat
                        && (forall|q: int| 0 <= q < j + 1 ==> g as int != #[trigger] strided_pos_spec(start_elem as int, step as int, q))
                    implies le_bytes_to_u64_spec(dst@, dtype, (g as int) * bwi)
                        == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * bwi)
                    by {
                        assert(g as int != strided_pos_spec(start_elem as int, step as int, j as int));
                        assert((g as int) * bwi + bwi <= dst_len
                            && ((g as int) * bwi + bwi <= off as int || (off + bw) as int <= (g as int) * bwi)) by (nonlinear_arith)
                            requires g < total_elems as nat, dst_len == total_elems * bw,
                                     g as int != start_elem as int + (j as int) * (step as int), bwi >= 1,
                                     off as int == (start_elem as int + (j as int) * (step as int)) * bwi, bw as int == bwi;
                        lemma_le_bytes_frame(pre, dst@, dtype, g as int, off as int, (off + bw) as int);
                    };
                }
                if j + 1 < count {
                    proof {
                        assert((off as nat) + (byte_step as nat) == ((start_elem as nat) + ((j + 1) as nat) * (step as nat)) * (bw as nat)
                            && (off as nat) + (byte_step as nat) < dst_len as nat) by (nonlinear_arith)
                            requires j + 1 < count, step >= 1, bw >= 1, byte_step == step * bw,
                                     off as nat == ((start_elem as nat) + (j as nat) * (step as nat)) * (bw as nat),
                                     (start_elem as nat) + ((count - 1) as nat) * (step as nat) < total_elems as nat,
                                     dst_len == total_elems * bw;
                    }
                    off += byte_step;
                }
                j += 1;
            }
        }
    }
}

/// Verified bounds-safe ND scatter from compact packed little-endian tile bytes into `dst`.
/// Identical postcondition to `scatter_subchunk_raw_verified`, using `memcpy`-vectorizable byte copies.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scatter_subchunk_bytes_verified(
    dst: &mut Vec<u8>,
    dtype: Dtype,
    full_shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
    packed: &[u8],
    n: usize,
    total_elems: usize,
    Ghost(raw): Ghost<Seq<u64>>,
) -> (res: Result<(), LpcodecError>)
    requires
        full_strides@.len() == full_shape@.len(),
        origin@.len() == full_shape@.len(),
        sc_shape@.len() == full_shape@.len(),
        old(dst)@.len() == total_elems * dtype.byte_width_spec(),
        raw.len() == n,
        packed@ =~= u64_elems_to_le_bytes_spec(raw, dtype),
    ensures
        final(dst)@.len() == old(dst)@.len(),
        (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
            && raw.len() as nat == shape_suffix_prod(sc_shape@, 0)) ==> res.is_ok(),
        match res {
            Ok(()) => {
                (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
                    && raw.len() as nat == shape_suffix_prod(sc_shape@, 0)) ==> (
                    (forall|k: int| #![trigger raw[k]] 0 <= k < raw.len() ==>
                        le_bytes_to_u64_spec(
                            final(dst)@,
                            dtype,
                            (tile_global_idx(full_shape@, origin@, sc_shape@, k as nat) as int) * (dtype.byte_width_spec() as int),
                        ) == (raw[k] & dtype.width_mask_spec()))
                    && (forall|g: nat| #![trigger le_bytes_to_u64_spec(final(dst)@, dtype, (g as int) * (dtype.byte_width_spec() as int))]
                        g < total_elems as nat && !in_tile_box(full_shape@, origin@, sc_shape@, g) ==>
                        le_bytes_to_u64_spec(final(dst)@, dtype, (g as int) * (dtype.byte_width_spec() as int))
                            == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * (dtype.byte_width_spec() as int)))
                )
            }
            Err(_) => true,
        },
{
    let ndim = full_shape.len();
    let bw = dtype.byte_width();
    let ghost tv_and_len = tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
        && raw.len() as nat == shape_suffix_prod(sc_shape@, 0);
    proof { reveal(tile_valid_spec); }
    if n == 0 {
        proof {
            if tv_and_len {
                lemma_suffix_prod_pos(sc_shape@, 0);
                assert(false);
            }
        }
        return Ok(());
    }
    let mut coord: Vec<usize> = Vec::with_capacity(ndim);
    let mut ci: usize = 0;
    while ci < ndim
        invariant
            0 <= ci <= ndim,
            coord@.len() == ci,
            forall|i: int| 0 <= i < ci ==> coord@[i] == 0usize,
        decreases ndim - ci,
    {
        coord.push(0);
        ci += 1;
    }

    let mut cur_off = compute_origin_offset(full_shape, full_strides, origin, sc_shape, total_elems)?;
    let ghost strides_nat = Seq::new(ndim as nat, |d: int| full_strides@[d] as nat);
    let ghost origin_nat = Seq::new(ndim as nat, |d: int| origin@[d] as nat);
    let ghost base_off: nat = cur_off as nat;
    proof {
        lemma_dot_from_zeros(ndim as nat, strides_nat, 0);
        assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat) =~= Seq::new(ndim as nat, |_i: int| 0nat));
        if tv_and_len {
            assert forall|i: int| 0 <= i < ndim implies coord_at(0nat, sc_shape@, i) == 0nat by {
                assert(sc_shape@[i] >= 1);
                lemma_suffix_prod_pos(sc_shape@, i + 1);
                assert(0nat / shape_suffix_prod(sc_shape@, i + 1) == 0nat);
            };
        }
    }

    // Fast path 1: contiguous last dimension (`sc_shape[ndim - 1] >= 2 && full_strides[ndim - 1] == 1`).
    if ndim >= 1 && sc_shape[ndim - 1] >= 2 && full_strides[ndim - 1] == 1 && n % sc_shape[ndim - 1] == 0 {
        let last = sc_shape[ndim - 1];
        let row_count = n / last;
        proof {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n as int, last as int);
            assert((row_count as nat) * (last as nat) == n as nat) by (nonlinear_arith)
                requires n as int == (last as int) * (row_count as int) + ((n as int) % (last as int)),
                         n % last == 0;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                (total_elems as int) * (bw as int), bw as int, total_elems as int, 0,
            );
        }
        let mut r: usize = 0;
        let mut row_base: usize = 0;
        while r < row_count
            invariant
                0 <= r <= row_count,
                (row_count as nat) * (last as nat) == n as nat,
                row_base as nat == (r as nat) * (last as nat),
                row_base <= n,
                last >= 2,
                ndim >= 1,
                n == raw.len(),
                packed@ =~= u64_elems_to_le_bytes_spec(raw, dtype),
                ndim == full_shape@.len(),
                origin@.len() == ndim,
                coord@.len() == ndim,
                coord@[ndim - 1] == 0usize,
                full_strides@.len() == ndim,
                sc_shape@.len() == ndim,
                last == sc_shape@[ndim - 1],
                full_strides@[ndim - 1] == 1usize,
                strides_nat =~= Seq::new(ndim as nat, |i: int| full_strides@[i] as nat),
                origin_nat =~= Seq::new(ndim as nat, |i: int| origin@[i] as nat),
                base_off == dot_from(origin_nat, strides_nat, 0),
                cur_off as nat == base_off + dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), strides_nat, 0),
                bw == dtype.byte_width_spec(),
                dst@.len() == old(dst)@.len(),
                dst@.len() == total_elems * bw,
                tv_and_len == (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
                    && raw.len() as nat == shape_suffix_prod(sc_shape@, 0)),
                tv_and_len ==> (
                    n as nat == shape_suffix_prod(sc_shape@, 0)
                    && total_elems as nat == shape_suffix_prod(full_shape@, 0)
                    && (forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(full_shape@, d + 1))
                    && (forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1 && (origin@[d] as nat) + (sc_shape@[d] as nat) <= (full_shape@[d] as nat))
                    && (r < row_count ==> forall|i: int| 0 <= i < ndim ==> coord@[i] < sc_shape@[i] && coord@[i] as nat == coord_at(row_base as nat, sc_shape@, i))
                    && (forall|j: int| #![trigger raw[j]] 0 <= j < row_base ==>
                        le_bytes_to_u64_spec(
                            dst@,
                            dtype,
                            (tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) as int) * (bw as int),
                        ) == (raw[j] & dtype.width_mask_spec()))
                    && (forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * (bw as int))]
                        g < total_elems as nat && !in_tile_box(full_shape@, origin@, sc_shape@, g) ==>
                        le_bytes_to_u64_spec(dst@, dtype, (g as int) * (bw as int))
                            == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * (bw as int)))
                ),
            decreases row_count - r,
        {
            proof {
                assert(((r + 1) as nat) * (last as nat) == (row_base as nat) + (last as nat)
                    && (row_base as nat) + (last as nat) <= (n as nat)
                    && ((r + 1 < row_count) <==> ((row_base as nat) + (last as nat) < (n as nat)))) by (nonlinear_arith)
                    requires r < row_count, (row_count as nat) * (last as nat) == n as nat,
                             row_base as nat == (r as nat) * (last as nat), last >= 2;
            }
            if cur_off > total_elems || last > total_elems - cur_off {
                proof {
                    if tv_and_len {
                        let end_k: nat = (row_base + last - 1) as nat;
                        lemma_coord_at_row_col(sc_shape@, strides_nat, r as nat, (last - 1) as nat);
                        let c0 = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                        assert(c0 =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, sc_shape@, i)));
                        let ce = Seq::new(ndim as nat, |i: int| coord_at(end_k, sc_shape@, i));
                        assert(strides_nat[ndim - 1] == 1nat && ((last - 1) as nat) * 1nat == (last - 1) as nat);
                        lemma_dot_from_add(origin_nat, ce, strides_nat, 0);
                        assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + ce[i])
                            =~= tile_global_coord(origin@, sc_shape@, end_k));
                        assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                        assert((cur_off as nat) + ((last - 1) as nat) == tile_global_idx(full_shape@, origin@, sc_shape@, end_k));
                        lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, end_k);
                        assert(false);
                    }
                }
                return Err(LpcodecError::InvalidHeader("scatter row out of bounds"));
            }
            proof {
                assert(((cur_off as nat) + (last as nat)) * (bw as nat) <= (total_elems as nat) * (bw as nat)) by (nonlinear_arith)
                    requires (cur_off as nat) + (last as nat) <= total_elems as nat, bw >= 1;
            }
            let ghost prev_dst = dst@;
            copy_contiguous_elems_bytes(dst, dtype, cur_off, packed, row_base, last, Ghost(raw));
            proof {
                if tv_and_len {
                    let bwi = bw as int;
                    let mod_lo = (cur_off as int) * bwi;
                    let mod_hi = ((cur_off + last) as int) * bwi;
                    let c0 = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                    assert(c0 =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, sc_shape@, i)));
                    assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                    assert forall|col: nat| col < last as nat implies
                        #[trigger] tile_global_idx(full_shape@, origin@, sc_shape@, (row_base as nat) + col) == (cur_off as nat) + col
                    by {
                        lemma_coord_at_row_col(sc_shape@, strides_nat, r as nat, col);
                        let cj = Seq::new(ndim as nat, |i: int| coord_at((row_base as nat) + col, sc_shape@, i));
                        assert(strides_nat[ndim - 1] == 1nat && col * 1nat == col);
                        lemma_dot_from_add(origin_nat, cj, strides_nat, 0);
                        assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + cj[i])
                            =~= tile_global_coord(origin@, sc_shape@, (row_base as nat) + col));
                    };
                    assert forall|j: int| #![trigger raw[j]] 0 <= j < row_base + last implies
                        le_bytes_to_u64_spec(
                            dst@,
                            dtype,
                            (tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) as int) * bwi,
                        ) == (raw[j] & dtype.width_mask_spec())
                    by {
                        if j < row_base {
                            let gj = tile_global_idx(full_shape@, origin@, sc_shape@, j as nat);
                            lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, j as nat);
                            if (cur_off as nat) <= gj && gj < (cur_off as nat) + (last as nat) {
                                let col: nat = (gj - (cur_off as nat)) as nat;
                                assert(tile_global_idx(full_shape@, origin@, sc_shape@, (row_base as nat) + col) == gj);
                                lemma_tile_global_idx_injective(full_shape@, origin@, sc_shape@, j as nat, (row_base as nat) + col);
                                assert(false);
                            }
                            assert((gj as int) * bwi + bwi <= (total_elems as int) * bwi) by (nonlinear_arith)
                                requires gj < total_elems as nat, bwi >= 1;
                            assert((gj as int) * bwi + bwi <= mod_lo || mod_hi <= (gj as int) * bwi) by (nonlinear_arith)
                                requires !((cur_off as nat) <= gj && gj < (cur_off as nat) + (last as nat)),
                                         bwi >= 1, mod_lo == (cur_off as int) * bwi, mod_hi == ((cur_off + last) as int) * bwi;
                            lemma_le_bytes_frame(prev_dst, dst@, dtype, gj as int, mod_lo, mod_hi);
                        } else {
                            let col: nat = (j - row_base) as nat;
                            assert((row_base as nat) + col == j as nat);
                            assert(tile_global_idx(full_shape@, origin@, sc_shape@, (row_base as nat) + col) == (cur_off as nat) + col);
                            assert(raw[row_base as int + col as int] == raw[j]);
                        }
                    };
                    assert forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * bwi)]
                        g < total_elems as nat && !in_tile_box(full_shape@, origin@, sc_shape@, g)
                    implies le_bytes_to_u64_spec(dst@, dtype, (g as int) * bwi)
                        == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * bwi)
                    by {
                        if (cur_off as nat) <= g && g < (cur_off as nat) + (last as nat) {
                            let col: nat = (g - (cur_off as nat)) as nat;
                            assert(tile_global_idx(full_shape@, origin@, sc_shape@, (row_base as nat) + col) == g);
                            lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, (row_base as nat) + col);
                            assert(false);
                        }
                        assert((g as int) * bwi + bwi <= (total_elems as int) * bwi) by (nonlinear_arith)
                            requires g < total_elems as nat, bwi >= 1;
                        assert((g as int) * bwi + bwi <= mod_lo || mod_hi <= (g as int) * bwi) by (nonlinear_arith)
                            requires !((cur_off as nat) <= g && g < (cur_off as nat) + (last as nat)),
                                     bwi >= 1, mod_lo == (cur_off as int) * bwi, mod_hi == ((cur_off + last) as int) * bwi;
                        lemma_le_bytes_frame(prev_dst, dst@, dtype, g as int, mod_lo, mod_hi);
                    };
                }
            }
            if r + 1 < row_count {
                if ndim < 2 {
                    proof {
                        if tv_and_len {
                            assert(ndim == 1);
                            assert(shape_suffix_prod(sc_shape@, 0) == (sc_shape@[0] as nat) * 1nat);
                            assert(n == last);
                            assert(row_count == 1) by (nonlinear_arith)
                                requires (row_count as nat) * (last as nat) == n as nat, n == last, last >= 2;
                            assert(false);
                        }
                    }
                    return Err(LpcodecError::InvalidHeader("scatter 1d row count mismatch"));
                }
                step_tile_odometer_outer(
                    &mut coord,
                    &mut cur_off,
                    full_shape,
                    full_strides,
                    origin,
                    sc_shape,
                    total_elems,
                    Ghost(r as nat),
                    Ghost(n as nat),
                    Ghost(base_off),
                )?;
            }
            row_base += last;
            r += 1;
        }
        return Ok(());
    }

    // Fast path 2: rightmost dimension `d_act` with `sc_shape[d_act] >= 2` (trailing 1s).
    if ndim >= 1 {
        let mut all_pos = true;
        let mut pi: usize = 0;
        while pi < ndim && all_pos
            invariant
                0 <= pi <= ndim,
                ndim == sc_shape@.len(),
                all_pos ==> forall|d: int| 0 <= d < pi ==> #[trigger] sc_shape@[d] >= 1,
            decreases ndim - pi,
        {
            if sc_shape[pi] == 0 {
                all_pos = false;
            }
            pi += 1;
        }
        if all_pos {
            let mut d_scan: usize = ndim;
            let mut found_act = false;
            let mut d_act: usize = 0;
            while d_scan > 0 && !found_act
                invariant
                    0 <= d_scan <= ndim,
                    ndim == sc_shape@.len(),
                    !found_act ==> forall|d: int| d_scan <= d < ndim ==> #[trigger] sc_shape@[d] == 1usize,
                    found_act ==> (
                        d_act < ndim
                        && sc_shape@[d_act as int] >= 2
                        && forall|d: int| d_act < d < ndim ==> #[trigger] sc_shape@[d] == 1usize
                    ),
                    forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1,
                decreases d_scan,
            {
                d_scan -= 1;
                if sc_shape[d_scan] >= 2 {
                    d_act = d_scan;
                    found_act = true;
                }
            }
            if found_act && full_strides[d_act] >= 1 && n % sc_shape[d_act] == 0 {
                let last = sc_shape[d_act];
                let step = full_strides[d_act];
                let row_count = n / last;
                proof {
                    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n as int, last as int);
                    assert((row_count as nat) * (last as nat) == n as nat) by (nonlinear_arith)
                        requires n as int == (last as int) * (row_count as int) + ((n as int) % (last as int)),
                                 n % last == 0;
                    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                        (total_elems as int) * (bw as int), bw as int, total_elems as int, 0,
                    );
                }
                let mut r: usize = 0;
                let mut row_base: usize = 0;
                while r < row_count
                    invariant
                        0 <= r <= row_count,
                        (row_count as nat) * (last as nat) == n as nat,
                        row_base as nat == (r as nat) * (last as nat),
                        row_base <= n,
                        d_act < ndim,
                        last >= 2,
                        step >= 1,
                        ndim >= 1,
                        n == raw.len(),
                        packed@ =~= u64_elems_to_le_bytes_spec(raw, dtype),
                        ndim == full_shape@.len(),
                        origin@.len() == ndim,
                        coord@.len() == ndim,
                        forall|d: int| d_act <= d < ndim ==> #[trigger] coord@[d] == 0usize,
                        forall|d: int| d_act < d < ndim ==> #[trigger] sc_shape@[d] == 1usize,
                        full_strides@.len() == ndim,
                        sc_shape@.len() == ndim,
                        last == sc_shape@[d_act as int],
                        step == full_strides@[d_act as int],
                        strides_nat =~= Seq::new(ndim as nat, |i: int| full_strides@[i] as nat),
                        origin_nat =~= Seq::new(ndim as nat, |i: int| origin@[i] as nat),
                        base_off == dot_from(origin_nat, strides_nat, 0),
                        cur_off as nat == base_off + dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), strides_nat, 0),
                        bw == dtype.byte_width_spec(),
                        dst@.len() == old(dst)@.len(),
                        dst@.len() == total_elems * bw,
                        tv_and_len == (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
                            && raw.len() as nat == shape_suffix_prod(sc_shape@, 0)),
                        tv_and_len ==> (
                            n as nat == shape_suffix_prod(sc_shape@, 0)
                            && total_elems as nat == shape_suffix_prod(full_shape@, 0)
                            && (forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(full_shape@, d + 1))
                            && (forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1 && (origin@[d] as nat) + (sc_shape@[d] as nat) <= (full_shape@[d] as nat))
                            && (r < row_count ==> forall|i: int| 0 <= i < ndim ==> coord@[i] < sc_shape@[i] && coord@[i] as nat == coord_at(row_base as nat, sc_shape@, i))
                            && (forall|j: int| #![trigger raw[j]] 0 <= j < row_base ==>
                                le_bytes_to_u64_spec(
                                    dst@,
                                    dtype,
                                    (tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) as int) * (bw as int),
                                ) == (raw[j] & dtype.width_mask_spec()))
                            && (forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * (bw as int))]
                                g < total_elems as nat && !in_tile_box(full_shape@, origin@, sc_shape@, g) ==>
                                le_bytes_to_u64_spec(dst@, dtype, (g as int) * (bw as int))
                                    == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * (bw as int)))
                        ),
                    decreases row_count - r,
                {
                    proof {
                        assert(((r + 1) as nat) * (last as nat) == (row_base as nat) + (last as nat)
                            && (row_base as nat) + (last as nat) <= (n as nat)
                            && ((r + 1 < row_count) <==> ((row_base as nat) + (last as nat) < (n as nat)))) by (nonlinear_arith)
                            requires r < row_count, (row_count as nat) * (last as nat) == n as nat,
                                     row_base as nat == (r as nat) * (last as nat), last >= 2;
                    }
                    let span_m1: usize = match (last - 1).checked_mul(step) {
                        Some(v) => v,
                        None => {
                            proof {
                                if tv_and_len {
                                    let end_k: nat = (row_base + last - 1) as nat;
                                    lemma_coord_at_row_col_at(sc_shape@, strides_nat, d_act as int, r as nat, (last - 1) as nat);
                                    let c0 = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                                    assert(c0 =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, sc_shape@, i)));
                                    let ce = Seq::new(ndim as nat, |i: int| coord_at(end_k, sc_shape@, i));
                                    lemma_dot_from_add(origin_nat, ce, strides_nat, 0);
                                    assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + ce[i])
                                        =~= tile_global_coord(origin@, sc_shape@, end_k));
                                    assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                                    assert((cur_off as nat) + ((last - 1) as nat) * (step as nat)
                                        == tile_global_idx(full_shape@, origin@, sc_shape@, end_k));
                                    lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, end_k);
                                    assert(false);
                                }
                            }
                            return Err(LpcodecError::InvalidHeader("scatter strided span overflow"));
                        }
                    };
                    if cur_off >= total_elems || span_m1 >= total_elems - cur_off {
                        proof {
                            if tv_and_len {
                                let end_k: nat = (row_base + last - 1) as nat;
                                lemma_coord_at_row_col_at(sc_shape@, strides_nat, d_act as int, r as nat, (last - 1) as nat);
                                let c0 = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                                assert(c0 =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, sc_shape@, i)));
                                let ce = Seq::new(ndim as nat, |i: int| coord_at(end_k, sc_shape@, i));
                                lemma_dot_from_add(origin_nat, ce, strides_nat, 0);
                                assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + ce[i])
                                    =~= tile_global_coord(origin@, sc_shape@, end_k));
                                assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                                assert((cur_off as nat) + (span_m1 as nat)
                                    == tile_global_idx(full_shape@, origin@, sc_shape@, end_k));
                                lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, end_k);
                                assert(false);
                            }
                        }
                        return Err(LpcodecError::InvalidHeader("scatter strided row out of bounds"));
                    }
                    proof {
                        assert((cur_off as nat) + ((last - 1) as nat) * (step as nat) < total_elems as nat) by (nonlinear_arith)
                            requires (cur_off as nat) + (span_m1 as nat) < total_elems as nat,
                                     span_m1 as nat == ((last - 1) as nat) * (step as nat);
                    }
                    let ghost prev_dst = dst@;
                    if step == 1 {
                        proof {
                            assert(((cur_off as nat) + (last as nat)) * (bw as nat) <= (total_elems as nat) * (bw as nat))
                                by (nonlinear_arith)
                                requires (cur_off as nat) + ((last - 1) as nat) * 1nat < total_elems as nat, last >= 2, bw >= 1;
                        }
                        copy_contiguous_elems_bytes(dst, dtype, cur_off, packed, row_base, last, Ghost(raw));
                    } else {
                        copy_strided_elems_bytes(dst, dtype, cur_off, step, packed, row_base, last, total_elems, Ghost(raw));
                    }
                    proof {
                        if tv_and_len {
                            let bwi = bw as int;
                            let c0 = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                            assert(c0 =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, sc_shape@, i)));
                            assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                            assert forall|col: nat| col < last as nat implies
                                #[trigger] tile_global_idx(full_shape@, origin@, sc_shape@, (row_base as nat) + col)
                                    == (cur_off as nat) + col * (step as nat)
                            by {
                                lemma_coord_at_row_col_at(sc_shape@, strides_nat, d_act as int, r as nat, col);
                                let cj = Seq::new(ndim as nat, |i: int| coord_at((row_base as nat) + col, sc_shape@, i));
                                lemma_dot_from_add(origin_nat, cj, strides_nat, 0);
                                assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + cj[i])
                                    =~= tile_global_coord(origin@, sc_shape@, (row_base as nat) + col));
                            };
                            assert forall|j: int| #![trigger raw[j]] 0 <= j < row_base + last implies
                                le_bytes_to_u64_spec(
                                    dst@,
                                    dtype,
                                    (tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) as int) * bwi,
                                ) == (raw[j] & dtype.width_mask_spec())
                            by {
                                if j < row_base {
                                    let gj = tile_global_idx(full_shape@, origin@, sc_shape@, j as nat);
                                    lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, j as nat);
                                    assert forall|q: int| 0 <= q < last implies gj as int != #[trigger] strided_pos_spec(cur_off as int, step as int, q) by {
                                        if gj as int == strided_pos_spec(cur_off as int, step as int, q) {
                                            assert(tile_global_idx(full_shape@, origin@, sc_shape@, (row_base as nat) + (q as nat)) == gj);
                                            lemma_tile_global_idx_injective(full_shape@, origin@, sc_shape@, j as nat, (row_base as nat) + (q as nat));
                                            assert(false);
                                        }
                                    };
                                    if step == 1 {
                                        let mod_lo = (cur_off as int) * bwi;
                                        let mod_hi = ((cur_off + last) as int) * bwi;
                                        if (cur_off as nat) <= gj && gj < (cur_off as nat) + (last as nat) {
                                            let q = (gj - (cur_off as nat)) as int;
                                            assert(gj as int == strided_pos_spec(cur_off as int, step as int, q));
                                            assert(false);
                                        }
                                        assert((gj as int) * bwi + bwi <= (total_elems as int) * bwi) by (nonlinear_arith)
                                            requires gj < total_elems as nat, bwi >= 1;
                                        assert((gj as int) * bwi + bwi <= mod_lo || mod_hi <= (gj as int) * bwi) by (nonlinear_arith)
                                            requires !((cur_off as nat) <= gj && gj < (cur_off as nat) + (last as nat)),
                                                     bwi >= 1, mod_lo == (cur_off as int) * bwi, mod_hi == ((cur_off + last) as int) * bwi;
                                        lemma_le_bytes_frame(prev_dst, dst@, dtype, gj as int, mod_lo, mod_hi);
                                    }
                                } else {
                                    let col: nat = (j - row_base) as nat;
                                    assert((row_base as nat) + col == j as nat);
                                    assert(tile_global_idx(full_shape@, origin@, sc_shape@, (row_base as nat) + col) == (cur_off as nat) + col * (step as nat));
                                    if step == 1 {
                                        assert(col * 1nat == col) by (nonlinear_arith);
                                    }
                                    assert(raw[row_base as int + col as int] == raw[j]);
                                }
                            };
                            assert forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * bwi)]
                                g < total_elems as nat && !in_tile_box(full_shape@, origin@, sc_shape@, g)
                            implies le_bytes_to_u64_spec(dst@, dtype, (g as int) * bwi)
                                == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * bwi)
                            by {
                                assert forall|q: int| 0 <= q < last implies g as int != #[trigger] strided_pos_spec(cur_off as int, step as int, q) by {
                                    if g as int == strided_pos_spec(cur_off as int, step as int, q) {
                                        assert(tile_global_idx(full_shape@, origin@, sc_shape@, (row_base as nat) + (q as nat)) == g);
                                        lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, (row_base as nat) + (q as nat));
                                        assert(false);
                                    }
                                };
                                if step == 1 {
                                    let mod_lo = (cur_off as int) * bwi;
                                    let mod_hi = ((cur_off + last) as int) * bwi;
                                    if (cur_off as nat) <= g && g < (cur_off as nat) + (last as nat) {
                                        let q = (g - (cur_off as nat)) as int;
                                        assert(g as int == strided_pos_spec(cur_off as int, step as int, q));
                                        assert(false);
                                    }
                                    assert((g as int) * bwi + bwi <= (total_elems as int) * bwi) by (nonlinear_arith)
                                        requires g < total_elems as nat, bwi >= 1;
                                    assert((g as int) * bwi + bwi <= mod_lo || mod_hi <= (g as int) * bwi) by (nonlinear_arith)
                                        requires !((cur_off as nat) <= g && g < (cur_off as nat) + (last as nat)),
                                                 bwi >= 1, mod_lo == (cur_off as int) * bwi, mod_hi == ((cur_off + last) as int) * bwi;
                                    lemma_le_bytes_frame(prev_dst, dst@, dtype, g as int, mod_lo, mod_hi);
                                }
                            };
                        }
                    }
                    if r + 1 < row_count {
                        if d_act == 0 {
                            proof {
                                if tv_and_len {
                                    lemma_suffix_prod_trailing_ones(sc_shape@, 0int, 1int);
                                    assert(shape_suffix_prod(sc_shape@, 0) == (sc_shape@[0] as nat) * 1nat);
                                    assert(n == last);
                                    assert(row_count == 1) by (nonlinear_arith)
                                        requires (row_count as nat) * (last as nat) == n as nat, n == last, last >= 2;
                                    assert(false);
                                }
                            }
                            return Err(LpcodecError::InvalidHeader("scatter active-0 row count mismatch"));
                        }
                        step_tile_odometer_outer_at(
                            &mut coord,
                            &mut cur_off,
                            full_shape,
                            full_strides,
                            origin,
                            sc_shape,
                            total_elems,
                            d_act,
                            Ghost(r as nat),
                            Ghost(n as nat),
                            Ghost(base_off),
                        )?;
                    }
                    row_base += last;
                    r += 1;
                }
                return Ok(());
            }
        }
    }

    // Scalar fallback (1-element tiles).
    let mut k: usize = 0;
    while k < n
        invariant
            0 <= k <= n,
            n == raw.len(),
            packed@ =~= u64_elems_to_le_bytes_spec(raw, dtype),
            ndim == full_shape@.len(),
            origin@.len() == ndim,
            coord@.len() == ndim,
            full_strides@.len() == ndim,
            sc_shape@.len() == ndim,
            strides_nat =~= Seq::new(ndim as nat, |i: int| full_strides@[i] as nat),
            origin_nat =~= Seq::new(ndim as nat, |i: int| origin@[i] as nat),
            base_off == dot_from(origin_nat, strides_nat, 0),
            cur_off as nat == base_off + dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), strides_nat, 0),
            bw == dtype.byte_width_spec(),
            dst@.len() == old(dst)@.len(),
            dst@.len() == total_elems * bw,
            tv_and_len == (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
                && raw.len() as nat == shape_suffix_prod(sc_shape@, 0)),
            tv_and_len ==> (
                n as nat == shape_suffix_prod(sc_shape@, 0)
                && total_elems as nat == shape_suffix_prod(full_shape@, 0)
                && (forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(full_shape@, d + 1))
                && (forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1 && (origin@[d] as nat) + (sc_shape@[d] as nat) <= (full_shape@[d] as nat))
                && (k < n ==> forall|i: int| 0 <= i < ndim ==> coord@[i] < sc_shape@[i] && coord@[i] as nat == coord_at(k as nat, sc_shape@, i))
                && (forall|j: int| #![trigger raw[j]] 0 <= j < k ==>
                    le_bytes_to_u64_spec(
                        dst@,
                        dtype,
                        (tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) as int) * (bw as int),
                    ) == (raw[j] & dtype.width_mask_spec()))
                && (forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * (bw as int))]
                    g < total_elems as nat && !in_tile_box(full_shape@, origin@, sc_shape@, g) ==>
                    le_bytes_to_u64_spec(dst@, dtype, (g as int) * (bw as int))
                        == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * (bw as int)))
            ),
        decreases n - k,
    {
        proof {
            if tv_and_len {
                let c_seq = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                assert(c_seq =~= Seq::new(ndim as nat, |i: int| coord_at(k as nat, sc_shape@, i)));
                lemma_dot_from_add(origin_nat, c_seq, strides_nat, 0);
                assert(Seq::new(ndim as nat, |i: int| origin_nat[i] + c_seq[i])
                    =~= tile_global_coord(origin@, sc_shape@, k as nat));
                assert(strides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)));
                assert(cur_off as nat == tile_global_idx(full_shape@, origin@, sc_shape@, k as nat));
                lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, k as nat);
            }
        }
        if cur_off >= total_elems {
            return Err(LpcodecError::InvalidHeader("scatter element out of bounds"));
        }
        proof {
            assert(((cur_off as nat) + 1nat) * (bw as nat) <= (total_elems as nat) * (bw as nat)) by (nonlinear_arith)
                requires cur_off < total_elems, bw >= 1;
        }
        let ghost prev_dst = dst@;
        copy_contiguous_elems_bytes(dst, dtype, cur_off, packed, k, 1, Ghost(raw));
        proof {
            if tv_and_len {
                let bwi = bw as int;
                let mod_lo = (cur_off as int) * bwi;
                let mod_hi = mod_lo + bwi;
                assert(((cur_off + 1) as int) * bwi == mod_hi) by (nonlinear_arith)
                    requires mod_lo == (cur_off as int) * bwi, mod_hi == mod_lo + bwi;
                assert forall|j: int| #![trigger raw[j]] 0 <= j < k + 1 implies
                    le_bytes_to_u64_spec(
                        dst@,
                        dtype,
                        (tile_global_idx(full_shape@, origin@, sc_shape@, j as nat) as int) * bwi,
                    ) == (raw[j] & dtype.width_mask_spec())
                by {
                    if j < k {
                        let gj = tile_global_idx(full_shape@, origin@, sc_shape@, j as nat);
                        lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, j as nat);
                        if gj == cur_off as nat {
                            lemma_tile_global_idx_injective(full_shape@, origin@, sc_shape@, j as nat, k as nat);
                            assert(false);
                        }
                        assert((gj as int) * bwi + bwi <= (total_elems as int) * bwi) by (nonlinear_arith)
                            requires gj < total_elems as nat, bwi >= 1;
                        assert((gj as int) * bwi + bwi <= mod_lo || mod_hi <= (gj as int) * bwi) by (nonlinear_arith)
                            requires gj != cur_off as nat, bwi >= 1, mod_lo == (cur_off as int) * bwi, mod_hi == mod_lo + bwi;
                        lemma_le_bytes_frame(prev_dst, dst@, dtype, gj as int, mod_lo, mod_hi);
                    } else {
                        assert((cur_off as int + 0int) * bwi == (cur_off as int) * bwi);
                        assert(raw[k as int + 0int] == raw[k as int]);
                    }
                };
                assert forall|g: nat| #![trigger le_bytes_to_u64_spec(dst@, dtype, (g as int) * bwi)]
                    g < total_elems as nat && !in_tile_box(full_shape@, origin@, sc_shape@, g)
                implies le_bytes_to_u64_spec(dst@, dtype, (g as int) * bwi)
                    == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * bwi)
                by {
                    assert(in_tile_box(full_shape@, origin@, sc_shape@, cur_off as nat));
                    assert(g != cur_off as nat);
                    assert((g as int) * bwi + bwi <= (total_elems as int) * bwi) by (nonlinear_arith)
                        requires g < total_elems as nat, bwi >= 1;
                    assert((g as int) * bwi + bwi <= mod_lo || mod_hi <= (g as int) * bwi) by (nonlinear_arith)
                        requires g != cur_off as nat, bwi >= 1, mod_lo == (cur_off as int) * bwi, mod_hi == mod_lo + bwi;
                    lemma_le_bytes_frame(prev_dst, dst@, dtype, g as int, mod_lo, mod_hi);
                };
            }
        }
        if k + 1 < n {
            step_tile_odometer(
                &mut coord,
                &mut cur_off,
                full_shape,
                full_strides,
                origin,
                sc_shape,
                total_elems,
                Ghost(k as nat),
                Ghost(n as nat),
                Ghost(base_off),
            )?;
        }
        k += 1;
    }
    Ok(())
}

/// Pure spec: local flat index `k` (`0 <= k < prod(clipped)`) of a global element `g` inside `[origin, origin + clipped)`.
#[verifier::opaque]
pub open spec fn tile_local_idx_spec(
    full_shape: Seq<usize>,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    g: nat,
) -> nat {
    let lc = Seq::new(full_shape.len(), |d: int| (coord_at(g, full_shape, d) - (origin[d] as nat)) as nat);
    let cstrides = Seq::new(clipped.len(), |d: int| shape_suffix_prod(clipped, d + 1));
    dot_from(lc, cstrides, 0)
}

/// Bijection between `tile_local_idx_spec` and `tile_global_idx` on `in_tile_box` elements!
pub proof fn lemma_tile_local_global_bijection(
    full_shape: Seq<usize>,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    g: nat,
)
    requires
        origin.len() == full_shape.len(),
        clipped.len() == full_shape.len(),
        forall|d: int| 0 <= d < full_shape.len() ==> #[trigger] clipped[d] >= 1
            && (origin[d] as nat) + (clipped[d] as nat) <= (full_shape[d] as nat),
        g < shape_suffix_prod(full_shape, 0),
        in_tile_box(full_shape, origin, clipped, g),
    ensures
        tile_local_idx_spec(full_shape, origin, clipped, g) < shape_suffix_prod(clipped, 0),
        tile_global_idx(full_shape, origin, clipped, tile_local_idx_spec(full_shape, origin, clipped, g)) == g,
{
    reveal(in_tile_box);
    reveal(tile_local_idx_spec);
    let ndim = full_shape.len();
    let lc = Seq::new(ndim, |d: int| (coord_at(g, full_shape, d) - (origin[d] as nat)) as nat);
    assert forall|d: int| 0 <= d < ndim implies clipped[d] >= 1 && lc[d] < clipped[d] as nat by {
        assert(clipped[d] >= 1);
        assert((origin[d] as nat) <= coord_at(g, full_shape, d));
        assert(coord_at(g, full_shape, d) < (origin[d] as nat) + (clipped[d] as nat));
    };
    assert forall|d: int| 0 <= d < ndim implies full_shape[d] >= 1 by {
        assert(clipped[d] >= 1);
    };
    lemma_mixed_radix_decode(lc, clipped, 0);
    let k = tile_local_idx_spec(full_shape, origin, clipped, g);
    let gc = tile_global_coord(origin, clipped, k);
    let oc = Seq::new(ndim, |d: int| coord_at(g, full_shape, d));
    assert forall|d: int| 0 <= d < ndim implies gc[d] == oc[d] by {
        assert(clipped[d] >= 1);
        assert((origin[d] as nat) <= coord_at(g, full_shape, d));
        assert(coord_at(k, clipped, d) == lc[d]);
    };
    assert(gc =~= oc);
    lemma_mixed_radix_reconstruct(g, full_shape, 0);
    vstd::arithmetic::div_mod::lemma_small_mod(g, shape_suffix_prod(full_shape, 0));
}

#[verifier::opaque]
pub open spec fn elem_le_byte_at_spec(elems: Seq<u64>, bw: int, b: int) -> u8 {
    let g = b / bw;
    let d = (b % bw) as u64;
    ((elems[g] >> (8u64 * d)) & 0xFFu64) as u8
}

/// Pure spec: pack `elems` (`Seq<u64>`) into `elems.len() * dtype.byte_width()` little-endian bytes.
#[verifier::opaque]
pub open spec fn u64_elems_to_le_bytes_spec(elems: Seq<u64>, dtype: Dtype) -> Seq<u8> {
    let bw = dtype.byte_width_spec() as int;
    Seq::new(elems.len() * (bw as nat), |b: int| elem_le_byte_at_spec(elems, bw, b))
}

pub proof fn lemma_u64_elems_to_le_bytes_at(elems: Seq<u64>, dtype: Dtype, g: nat)
    requires
        g < elems.len(),
    ensures
        u64_elems_to_le_bytes_spec(elems, dtype).len() == elems.len() * dtype.byte_width_spec(),
        le_bytes_to_u64_spec(
            u64_elems_to_le_bytes_spec(elems, dtype),
            dtype,
            (g as int) * (dtype.byte_width_spec() as int),
        ) == (elems[g as int] & dtype.width_mask_spec()),
{
    reveal(u64_elems_to_le_bytes_spec);
    reveal(elem_le_byte_at_spec);
    let s = u64_elems_to_le_bytes_spec(elems, dtype);
    let bw = dtype.byte_width_spec() as int;
    let off = (g as int) * bw;
    let v = elems[g as int];
    assert(off + bw <= (elems.len() as int) * bw) by (nonlinear_arith)
        requires (g as int) < elems.len() as int, bw >= 1, off == (g as int) * bw;
    match dtype {
        Dtype::I8 | Dtype::U8 => {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off, 1, g as int, 0);
            let b0 = s[off];
            assert(b0 == ((v >> 0u64) & 0xFFu64) as u8);
            assert((b0 as u64) == (v & 0xFFu64)) by (bit_vector)
                requires b0 == ((v >> 0u64) & 0xFFu64) as u8;
        }
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off, 2, g as int, 0);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off + 1, 2, g as int, 1);
            let b0 = s[off];
            let b1 = s[off + 1];
            assert(b0 == ((v >> 0u64) & 0xFFu64) as u8);
            assert(b1 == ((v >> 8u64) & 0xFFu64) as u8);
            assert(((b0 as u64) | ((b1 as u64) << 8u64)) == (v & 0xFFFFu64)) by (bit_vector)
                requires b0 == ((v >> 0u64) & 0xFFu64) as u8, b1 == ((v >> 8u64) & 0xFFu64) as u8;
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off, 4, g as int, 0);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off + 1, 4, g as int, 1);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off + 2, 4, g as int, 2);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off + 3, 4, g as int, 3);
            let b0 = s[off];
            let b1 = s[off + 1];
            let b2 = s[off + 2];
            let b3 = s[off + 3];
            assert(b0 == ((v >> 0u64) & 0xFFu64) as u8);
            assert(b1 == ((v >> 8u64) & 0xFFu64) as u8);
            assert(b2 == ((v >> 16u64) & 0xFFu64) as u8);
            assert(b3 == ((v >> 24u64) & 0xFFu64) as u8);
            assert(((b0 as u64) | ((b1 as u64) << 8u64) | ((b2 as u64) << 16u64) | ((b3 as u64) << 24u64))
                == (v & 0xFFFF_FFFFu64)) by (bit_vector)
                requires b0 == ((v >> 0u64) & 0xFFu64) as u8, b1 == ((v >> 8u64) & 0xFFu64) as u8,
                         b2 == ((v >> 16u64) & 0xFFu64) as u8, b3 == ((v >> 24u64) & 0xFFu64) as u8;
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 => {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off, 8, g as int, 0);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off + 1, 8, g as int, 1);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off + 2, 8, g as int, 2);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off + 3, 8, g as int, 3);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off + 4, 8, g as int, 4);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off + 5, 8, g as int, 5);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off + 6, 8, g as int, 6);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(off + 7, 8, g as int, 7);
            let b0 = s[off];
            let b1 = s[off + 1];
            let b2 = s[off + 2];
            let b3 = s[off + 3];
            let b4 = s[off + 4];
            let b5 = s[off + 5];
            let b6 = s[off + 6];
            let b7 = s[off + 7];
            assert(b0 == ((v >> 0u64) & 0xFFu64) as u8);
            assert(b1 == ((v >> 8u64) & 0xFFu64) as u8);
            assert(b2 == ((v >> 16u64) & 0xFFu64) as u8);
            assert(b3 == ((v >> 24u64) & 0xFFu64) as u8);
            assert(b4 == ((v >> 32u64) & 0xFFu64) as u8);
            assert(b5 == ((v >> 40u64) & 0xFFu64) as u8);
            assert(b6 == ((v >> 48u64) & 0xFFu64) as u8);
            assert(b7 == ((v >> 56u64) & 0xFFu64) as u8);
            assert(((b0 as u64) | ((b1 as u64) << 8u64) | ((b2 as u64) << 16u64) | ((b3 as u64) << 24u64)
                | ((b4 as u64) << 32u64) | ((b5 as u64) << 40u64) | ((b6 as u64) << 48u64) | ((b7 as u64) << 56u64))
                == (v & 0xFFFF_FFFF_FFFF_FFFFu64)) by (bit_vector)
                requires b0 == ((v >> 0u64) & 0xFFu64) as u8, b1 == ((v >> 8u64) & 0xFFu64) as u8,
                         b2 == ((v >> 16u64) & 0xFFu64) as u8, b3 == ((v >> 24u64) & 0xFFu64) as u8,
                         b4 == ((v >> 32u64) & 0xFFu64) as u8, b5 == ((v >> 40u64) & 0xFFu64) as u8,
                         b6 == ((v >> 48u64) & 0xFFu64) as u8, b7 == ((v >> 56u64) & 0xFFu64) as u8;
        }
    }
}

pub proof fn lemma_bytes_eq_u64_elems_pack(
    dst: Seq<u8>,
    elems: Seq<u64>,
    dtype: Dtype,
)
    requires
        dst.len() == elems.len() * dtype.byte_width_spec(),
        forall|g: nat| g < elems.len() ==>
            #[trigger] le_bytes_to_u64_spec(dst, dtype, (g as int) * (dtype.byte_width_spec() as int))
                == (elems[g as int] & dtype.width_mask_spec()),
    ensures
        dst =~= u64_elems_to_le_bytes_spec(elems, dtype),
{
    let packed = u64_elems_to_le_bytes_spec(elems, dtype);
    assert(packed.len() == dst.len()) by { reveal(u64_elems_to_le_bytes_spec); };
    let bwi = dtype.byte_width_spec() as int;
    assert forall|b: int| 0 <= b < dst.len() implies dst[b] == packed[b] by {
        assert(bwi == 1 || bwi == 2 || bwi == 4 || bwi == 8);
        let g: int = b / bwi;
        let d: int = b % bwi;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(b, bwi);
        assert(0 <= g < elems.len() as int && g * bwi + bwi <= (elems.len() as int) * bwi) by (nonlinear_arith)
            requires 0 <= b < (elems.len() as int) * bwi, bwi >= 1, g == b / bwi;
        let gn: nat = g as nat;
        lemma_u64_elems_to_le_bytes_at(elems, dtype, gn);
        assert(((elems[g] & dtype.width_mask_spec()) & dtype.width_mask_spec()) == (elems[g] & dtype.width_mask_spec())) by {
            let wm = dtype.width_mask_spec();
            let eg = elems[g];
            assert(((eg & wm) & wm) == (eg & wm)) by (bit_vector);
        };
        lemma_extract_scatter_bytes_identity(packed, dst, dtype, g);
        assert(b == g * bwi + d) by (nonlinear_arith)
            requires b == bwi * g + d;
    };
}

/// Pure spec: clipped length along a single axis `f >= 1` with clamped step `1 <= s <= f` at tile coord `tc`.
pub open spec fn clipped_1d_spec(f: usize, s: usize, tc: nat) -> nat {
    let o = tc * (s as nat);
    if (f as nat) - o < (s as nat) { ((f as nat) - o) as nat } else { s as nat }
}

pub open spec fn sum_clipped_1d_spec(f: usize, s: usize, k: nat) -> nat
    decreases k,
{
    if k == 0 {
        0nat
    } else {
        sum_clipped_1d_spec(f, s, (k - 1) as nat) + clipped_1d_spec(f, s, (k - 1) as nat)
    }
}

proof fn lemma_sum_clipped_1d_partial(f: usize, s: usize, g: usize, k: nat)
    requires
        f >= 1,
        1 <= s <= f,
        g >= 1,
        g as nat == ((f - 1) as nat) / (s as nat) + 1,
        k < g as nat,
    ensures
        sum_clipped_1d_spec(f, s, k) == k * (s as nat),
    decreases k,
{
    if k == 0 {
        assert(0nat * (s as nat) == 0nat) by (nonlinear_arith);
    } else {
        lemma_sum_clipped_1d_partial(f, s, g, (k - 1) as nat);
        let c = (k - 1) as nat;
        assert((c + 1) <= ((f - 1) as nat) / (s as nat));
        assert(((f - 1) as nat) / (s as nat) * (s as nat) <= (f - 1) as nat) by (nonlinear_arith)
            requires f >= 1, s >= 1;
        assert((c + 1) * (s as nat) <= (f - 1) as nat) by (nonlinear_arith)
            requires (c + 1) <= ((f - 1) as nat) / (s as nat),
                     ((f - 1) as nat) / (s as nat) * (s as nat) <= (f - 1) as nat,
                     s >= 1;
        assert(c * (s as nat) + (s as nat) <= (f - 1) as nat) by (nonlinear_arith)
            requires (c + 1) * (s as nat) <= (f - 1) as nat;
        assert(clipped_1d_spec(f, s, c) == s as nat);
        assert(c * (s as nat) + (s as nat) == k * (s as nat)) by (nonlinear_arith)
            requires c + 1 == k;
    }
}

proof fn lemma_sum_clipped_1d_full(f: usize, s: usize, g: usize)
    requires
        f >= 1,
        1 <= s <= f,
        g >= 1,
        g as nat == ((f - 1) as nat) / (s as nat) + 1,
    ensures
        sum_clipped_1d_spec(f, s, g as nat) == f as nat,
{
    lemma_sum_clipped_1d_partial(f, s, g, (g - 1) as nat);
    let q = ((f - 1) as nat) / (s as nat);
    assert(q == (g - 1) as nat);
    assert(q * (s as nat) <= ((f - 1) as nat) && ((f - 1) as nat) < (q + 1) * (s as nat)) by (nonlinear_arith)
        requires f >= 1, s >= 1, q == ((f - 1) as nat) / (s as nat);
    assert((f as nat) - q * (s as nat) <= s as nat) by (nonlinear_arith)
        requires q * (s as nat) <= ((f - 1) as nat), ((f - 1) as nat) < (q + 1) * (s as nat);
    assert(clipped_1d_spec(f, s, q) == ((f as nat) - q * (s as nat)) as nat);
}

/// Pure spec: product of clipped lengths for dimensions `start..n` of suffix-flat tile index `t`.
pub open spec fn grid_tile_clipped_prod_from(
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    start: int,
    t: nat,
) -> nat
    decreases full_shape.len() - start,
{
    if start < 0 || start >= full_shape.len() {
        1nat
    } else {
        let tail_tiles = shape_suffix_prod(grid, start + 1);
        let c0 = t / tail_tiles;
        let t_tail = t % tail_tiles;
        clipped_1d_spec(full_shape[start], clamped_sc[start], c0)
            * grid_tile_clipped_prod_from(full_shape, grid, clamped_sc, start + 1, t_tail)
    }
}

pub open spec fn tile_elems_sum_from(
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    start: int,
    count: nat,
) -> nat
    decreases count,
{
    if count == 0 {
        0nat
    } else {
        tile_elems_sum_from(full_shape, grid, clamped_sc, start, (count - 1) as nat)
            + grid_tile_clipped_prod_from(full_shape, grid, clamped_sc, start, (count - 1) as nat)
    }
}

proof fn lemma_tile_elems_sum_block(
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    start: int,
    c0: nat,
    m: nat,
)
    requires
        0 <= start < full_shape.len(),
        grid.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        forall|d: int| #![trigger grid[d]] 0 <= d < grid.len() ==> grid[d] >= 1,
        m <= shape_suffix_prod(grid, start + 1),
    ensures
        ({
            let tail_tiles = shape_suffix_prod(grid, start + 1);
            let w0 = clipped_1d_spec(full_shape[start], clamped_sc[start], c0);
            tile_elems_sum_from(full_shape, grid, clamped_sc, start, c0 * tail_tiles + m)
                == tile_elems_sum_from(full_shape, grid, clamped_sc, start, c0 * tail_tiles)
                    + w0 * tile_elems_sum_from(full_shape, grid, clamped_sc, start + 1, m)
        }),
    decreases m,
{
    let tail_tiles = shape_suffix_prod(grid, start + 1);
    let w0 = clipped_1d_spec(full_shape[start], clamped_sc[start], c0);
    lemma_suffix_prod_pos(grid, start + 1);
    if m == 0 {
        assert(c0 * tail_tiles + 0nat == c0 * tail_tiles);
        assert(w0 * 0nat == 0nat) by (nonlinear_arith);
    } else {
        let m1 = (m - 1) as nat;
        lemma_tile_elems_sum_block(full_shape, grid, clamped_sc, start, c0, m1);
        let t = c0 * tail_tiles + m1;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            t as int,
            tail_tiles as int,
            c0 as int,
            m1 as int,
        );
        assert(t / tail_tiles == c0);
        assert(t % tail_tiles == m1);
        let term_tail = grid_tile_clipped_prod_from(full_shape, grid, clamped_sc, start + 1, m1);
        let sum_tail = tile_elems_sum_from(full_shape, grid, clamped_sc, start + 1, m1);
        assert(w0 * (sum_tail + term_tail) == w0 * sum_tail + w0 * term_tail) by (nonlinear_arith);
    }
}

proof fn lemma_tile_elems_sum_by_blocks(
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    start: int,
    k: nat,
)
    requires
        0 <= start < full_shape.len(),
        grid.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        forall|d: int| #![trigger grid[d]] 0 <= d < grid.len() ==> grid[d] >= 1,
        k <= grid[start] as nat,
    ensures
        tile_elems_sum_from(
            full_shape, grid, clamped_sc, start, k * shape_suffix_prod(grid, start + 1),
        ) == sum_clipped_1d_spec(full_shape[start], clamped_sc[start], k)
            * tile_elems_sum_from(
                full_shape, grid, clamped_sc, start + 1, shape_suffix_prod(grid, start + 1),
            ),
    decreases k,
{
    let tail_tiles = shape_suffix_prod(grid, start + 1);
    let tail_sum = tile_elems_sum_from(full_shape, grid, clamped_sc, start + 1, tail_tiles);
    if k == 0 {
        assert(0nat * tail_tiles == 0nat) by (nonlinear_arith);
        assert(0nat * tail_sum == 0nat) by (nonlinear_arith);
    } else {
        let k1 = (k - 1) as nat;
        lemma_tile_elems_sum_by_blocks(full_shape, grid, clamped_sc, start, k1);
        lemma_tile_elems_sum_block(full_shape, grid, clamped_sc, start, k1, tail_tiles);
        assert(k1 * tail_tiles + tail_tiles == k * tail_tiles) by (nonlinear_arith)
            requires k1 + 1 == k;
        let prev_w = sum_clipped_1d_spec(full_shape[start], clamped_sc[start], k1);
        let cur_w = clipped_1d_spec(full_shape[start], clamped_sc[start], k1);
        assert(prev_w * tail_sum + cur_w * tail_sum == (prev_w + cur_w) * tail_sum) by (nonlinear_arith);
    }
}

proof fn lemma_tile_elems_sum_from_eq_suffix_prod(
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    start: int,
)
    requires
        0 <= start <= full_shape.len(),
        grid.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        forall|d: int| #![trigger full_shape[d]] 0 <= d < full_shape.len() ==> (
            full_shape[d] >= 1
            && 1 <= clamped_sc[d] <= full_shape[d]
            && grid[d] >= 1
            && grid[d] as nat == ((full_shape[d] - 1) as nat) / (clamped_sc[d] as nat) + 1
        ),
    ensures
        tile_elems_sum_from(
            full_shape, grid, clamped_sc, start, shape_suffix_prod(grid, start),
        ) == shape_suffix_prod(full_shape, start),
    decreases full_shape.len() - start,
{
    if start == full_shape.len() {
        assert(shape_suffix_prod(grid, start) == 1nat);
        assert(tile_elems_sum_from(full_shape, grid, clamped_sc, start, 0nat) == 0nat);
        assert(grid_tile_clipped_prod_from(full_shape, grid, clamped_sc, start, 0nat) == 1nat);
        assert(tile_elems_sum_from(full_shape, grid, clamped_sc, start, 1nat) == 1nat);
    } else {
        assert(full_shape[start] >= 1 || full_shape[start] == 0);
        lemma_tile_elems_sum_from_eq_suffix_prod(full_shape, grid, clamped_sc, start + 1);
        assert forall|d: int| #![trigger grid[d]] 0 <= d < grid.len() implies grid[d] >= 1 by {
            assert(full_shape[d] >= 1 || full_shape[d] == 0);
        };
        lemma_tile_elems_sum_by_blocks(full_shape, grid, clamped_sc, start, grid[start] as nat);
        lemma_sum_clipped_1d_full(full_shape[start], clamped_sc[start], grid[start]);
    }
}

/// Pure spec: prefix sum of element counts of tiles `0..count`.
pub open spec fn tile_elems_prefix_sum_spec(
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    count: nat,
) -> nat
    decreases count,
{
    if count == 0 {
        0nat
    } else {
        tile_elems_prefix_sum_spec(full_shape, grid, clamped_sc, (count - 1) as nat)
            + shape_suffix_prod(grid_tile_clipped_spec(full_shape, grid, clamped_sc, (count - 1) as nat), 0)
    }
}

proof fn lemma_coord_at_mod_suffix(
    grid: Seq<usize>,
    start: int,
    d: int,
    t: nat,
)
    requires
        0 <= start < d < grid.len(),
        forall|k: int| #![trigger grid[k]] 0 <= k < grid.len() ==> grid[k] >= 1,
    ensures
        coord_at(t % shape_suffix_prod(grid, start + 1), grid, d) == coord_at(t, grid, d),
{
    lemma_suffix_prod_pos(grid, start + 1);
    lemma_suffix_prod_pos(grid, d + 1);
    let tail = shape_suffix_prod(grid, start + 1);
    let sd = shape_suffix_prod(grid, d + 1);
    let gd = grid[d] as nat;
    let div = gd * sd;
    assert(div == shape_suffix_prod(grid, d));
    // Prove tail is a multiple of div by induction on d - (start + 1).
    lemma_suffix_prod_div_by_tail(grid, start + 1, d);
    let mult = tail / div;
    assert(tail == mult * div);
    let q0 = t / tail;
    let r0 = t % tail;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(t as int, tail as int);
    assert(t == q0 * tail + r0) by (nonlinear_arith)
        requires t as int == (tail as int) * (q0 as int) + (r0 as int);
    let q_r = r0 / sd;
    let rem_r = r0 % sd;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(r0 as int, sd as int);
    assert(r0 == q_r * sd + rem_r && rem_r < sd) by (nonlinear_arith)
        requires r0 as int == (sd as int) * (q_r as int) + (rem_r as int), sd >= 1, rem_r == r0 % sd;
    assert(t == (q0 * mult * gd + q_r) * sd + rem_r) by (nonlinear_arith)
        requires t == q0 * tail + r0, tail == mult * div, div == gd * sd, r0 == q_r * sd + rem_r;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        t as int,
        sd as int,
        (q0 * mult * gd + q_r) as int,
        rem_r as int,
    );
    assert(t / sd == q0 * mult * gd + q_r);
    let qq = q_r / gd;
    let qr = q_r % gd;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(q_r as int, gd as int);
    assert(q_r == qq * gd + qr && qr < gd) by (nonlinear_arith)
        requires q_r as int == (gd as int) * (qq as int) + (qr as int), gd >= 1, qr == q_r % gd;
    assert(t / sd == (q0 * mult + qq) * gd + qr) by (nonlinear_arith)
        requires t / sd == q0 * mult * gd + q_r, q_r == qq * gd + qr;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        (t / sd) as int,
        gd as int,
        (q0 * mult + qq) as int,
        qr as int,
    );
    assert((t / sd) % gd == qr);
    assert((r0 / sd) % gd == qr);
}

proof fn lemma_suffix_prod_div_by_tail(grid: Seq<usize>, a: int, k: int)
    requires
        0 <= a <= k < grid.len(),
        forall|i: int| #![trigger grid[i]] 0 <= i < grid.len() ==> grid[i] >= 1,
    ensures
        shape_suffix_prod(grid, k) >= 1,
        shape_suffix_prod(grid, a) == (shape_suffix_prod(grid, a) / shape_suffix_prod(grid, k)) * shape_suffix_prod(grid, k),
    decreases k - a,
{
    lemma_suffix_prod_pos(grid, k);
    let div = shape_suffix_prod(grid, k);
    if a == k {
        assert(div as int == 1int * (div as int) + 0int) by (nonlinear_arith);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(div as int, div as int, 1, 0);
        assert(1nat * div == div) by (nonlinear_arith);
    } else {
        lemma_suffix_prod_div_by_tail(grid, a + 1, k);
        let q = shape_suffix_prod(grid, a + 1) / div;
        let ga = grid[a] as nat;
        assert(shape_suffix_prod(grid, a) == (ga * q) * div) by (nonlinear_arith)
            requires shape_suffix_prod(grid, a) == ga * shape_suffix_prod(grid, a + 1),
                     shape_suffix_prod(grid, a + 1) == q * div;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            shape_suffix_prod(grid, a) as int,
            div as int,
            (ga * q) as int,
            0,
        );
    }
}

proof fn lemma_clipped_prod_from_eq_spec(
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    start: int,
    t: nat,
    si: nat,
)
    requires
        0 <= start <= full_shape.len(),
        grid.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        forall|d: int| #![trigger full_shape[d]] 0 <= d < full_shape.len() ==> (
            full_shape[d] >= 1
            && 1 <= clamped_sc[d] <= full_shape[d]
            && grid[d] >= 1
            && ((grid[d] - 1) as nat) * (clamped_sc[d] as nat) < (full_shape[d] as nat)
        ),
        t < shape_suffix_prod(grid, start),
        si < shape_suffix_prod(grid, 0),
        forall|d: int| start <= d < full_shape.len() ==> #[trigger] coord_at(t, grid, d) == coord_at(si, grid, d),
    ensures
        grid_tile_clipped_prod_from(full_shape, grid, clamped_sc, start, t)
            == shape_suffix_prod(grid_tile_clipped_spec(full_shape, grid, clamped_sc, si), start),
    decreases full_shape.len() - start,
{
    if start < full_shape.len() {
        assert(full_shape[start] >= 1 || full_shape[start] == 0);
        assert forall|k: int| #![trigger grid[k]] 0 <= k < grid.len() implies grid[k] >= 1 by {
            assert(full_shape[k] >= 1 || full_shape[k] == 0);
        };
        lemma_suffix_prod_pos(grid, start + 1);
        let tail_tiles = shape_suffix_prod(grid, start + 1);
        let c0 = t / tail_tiles;
        let t_tail = t % tail_tiles;
        assert(c0 < grid[start] as nat) by (nonlinear_arith)
            requires t < (grid[start] as nat) * tail_tiles, tail_tiles >= 1, c0 == t / tail_tiles;
        vstd::arithmetic::div_mod::lemma_small_mod(c0, grid[start] as nat);
        assert(coord_at(t, grid, start) == c0);
        assert(coord_at(si, grid, start) == c0);
        lemma_tile_origin_clipped_at(full_shape, grid, clamped_sc, si, start);
        assert(grid_tile_clipped_spec(full_shape, grid, clamped_sc, si)[start] as nat
            == clipped_1d_spec(full_shape[start], clamped_sc[start], c0));
        assert forall|d: int| start + 1 <= d < full_shape.len() implies
            #[trigger] coord_at(t_tail, grid, d) == coord_at(si, grid, d)
        by {
            lemma_coord_at_mod_suffix(grid, start, d, t);
            assert(coord_at(t_tail, grid, d) == coord_at(t, grid, d));
        };
        lemma_clipped_prod_from_eq_spec(full_shape, grid, clamped_sc, start + 1, t_tail, si);
    }
}

proof fn lemma_tile_elems_prefix_eq_sum_from(
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    count: nat,
)
    requires
        grid.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        forall|d: int| #![trigger full_shape[d]] 0 <= d < full_shape.len() ==> (
            full_shape[d] >= 1
            && 1 <= clamped_sc[d] <= full_shape[d]
            && grid[d] >= 1
            && ((grid[d] - 1) as nat) * (clamped_sc[d] as nat) < (full_shape[d] as nat)
        ),
        count <= shape_suffix_prod(grid, 0),
    ensures
        tile_elems_prefix_sum_spec(full_shape, grid, clamped_sc, count)
            == tile_elems_sum_from(full_shape, grid, clamped_sc, 0, count),
    decreases count,
{
    if count > 0 {
        lemma_tile_elems_prefix_eq_sum_from(full_shape, grid, clamped_sc, (count - 1) as nat);
        lemma_clipped_prod_from_eq_spec(full_shape, grid, clamped_sc, 0, (count - 1) as nat, (count - 1) as nat);
    }
}

/// **THEOREM (Tile Partition Element Count Sum)**:
/// Summing the clipped element counts across all `prod(grid)` tiles equals `prod(full_shape)`!
pub proof fn lemma_tile_elems_sum_eq_total(
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
)
    requires
        grid.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        forall|d: int| #![trigger full_shape[d]] 0 <= d < full_shape.len() ==> (
            full_shape[d] >= 1
            && 1 <= clamped_sc[d] <= full_shape[d]
            && grid[d] >= 1
            && grid[d] as nat == ((full_shape[d] - 1) as nat) / (clamped_sc[d] as nat) + 1
            && ((grid[d] - 1) as nat) * (clamped_sc[d] as nat) < (full_shape[d] as nat)
        ),
    ensures
        tile_elems_prefix_sum_spec(full_shape, grid, clamped_sc, shape_suffix_prod(grid, 0))
            == shape_suffix_prod(full_shape, 0),
{
    lemma_tile_elems_prefix_eq_sum_from(full_shape, grid, clamped_sc, shape_suffix_prod(grid, 0));
    lemma_tile_elems_sum_from_eq_suffix_prod(full_shape, grid, clamped_sc, 0);
}

/// **THEOREM**: Every non-empty tile grid has `grid_tile_count <= num_elems`.
pub proof fn lemma_grid_tile_count_le_shape_prod(
    full_shape: Seq<usize>,
    sc_shape: Seq<usize>,
    k: int,
)
    requires
        0 <= k <= full_shape.len(),
        sc_shape.len() == full_shape.len(),
        forall|d: int| 0 <= d < k ==> #[trigger] full_shape[d] >= 1,
    ensures
        crate::decoder::grid_tile_count_spec(full_shape, sc_shape, k) <= shape_prod_spec(full_shape, k),
    decreases k,
{
    if k > 0 {
        lemma_grid_tile_count_le_shape_prod(full_shape, sc_shape, k - 1);
        let f = full_shape[k - 1];
        let s0 = sc_shape[k - 1];
        let s1 = if s0 < 1 { 1usize } else { s0 };
        let s = if s1 > f { f } else { s1 };
        let g = ((f - 1) as nat) / (s as nat) + 1;
        assert(g <= f as nat) by (nonlinear_arith)
            requires f >= 1, s >= 1, g == ((f - 1) as nat) / (s as nat) + 1;
        let prev_g = crate::decoder::grid_tile_count_spec(full_shape, sc_shape, k - 1);
        let prev_p = shape_prod_spec(full_shape, k - 1);
        assert(prev_g * g <= prev_p * (f as nat)) by (nonlinear_arith)
            requires prev_g <= prev_p, g <= f as nat;
    }
}

/// Factor `clip_last` out of `dot_from(lc, cstrides, start)` where `cstrides[d] == pstrides[d] * clip_last`
/// for `d < ndim - 1` and `cstrides[ndim - 1] == 1`.
pub proof fn lemma_dot_from_scale_prefix(
    lc: Seq<nat>,
    pstrides: Seq<nat>,
    cstrides: Seq<nat>,
    clip_last: nat,
    start: int,
)
    requires
        lc.len() >= 1,
        cstrides.len() == lc.len(),
        pstrides.len() == lc.len() - 1,
        0 <= start <= lc.len() - 1,
        cstrides[lc.len() - 1] == 1nat,
        forall|d: int| 0 <= d < lc.len() - 1 ==> #[trigger] cstrides[d] == pstrides[d] * clip_last,
    ensures
        dot_from(lc, cstrides, start)
            == dot_from(lc.subrange(0, lc.len() - 1), pstrides, start) * clip_last + lc[lc.len() - 1],
    decreases (lc.len() - 1) - start,
{
    let n = lc.len() as int;
    let pre = lc.subrange(0, n - 1);
    if start == n - 1 {
        assert(dot_from(lc, cstrides, n) == 0nat);
        assert(dot_from(lc, cstrides, n - 1) == lc[n - 1] * 1nat + 0nat);
        assert(lc[n - 1] * 1nat == lc[n - 1]) by (nonlinear_arith);
        assert(dot_from(pre, pstrides, n - 1) == 0nat);
        assert(0nat * clip_last == 0nat) by (nonlinear_arith);
    } else {
        lemma_dot_from_scale_prefix(lc, pstrides, cstrides, clip_last, start + 1);
        let a = lc[start];
        let ps = pstrides[start];
        let cs = cstrides[start];
        let tail_pre = dot_from(pre, pstrides, start + 1);
        assert(pre[start] == a);
        assert(cs == ps * clip_last);
        assert(a * (ps * clip_last) + (tail_pre * clip_last + lc[n - 1])
            == (a * ps + tail_pre) * clip_last + lc[n - 1])
            by (nonlinear_arith);
    }
}

/// Relate `shape_suffix_prod(clip, d)` (`d <= ndim - 1`) to `shape_suffix_prod(clip.subrange(0, ndim - 1), d) * clip[ndim - 1]`.
pub proof fn lemma_suffix_prod_scale_last(clip: Seq<usize>, d: int)
    requires
        clip.len() >= 1,
        0 <= d <= clip.len() - 1,
    ensures
        shape_suffix_prod(clip, d)
            == shape_suffix_prod(clip.subrange(0, clip.len() - 1), d) * (clip[clip.len() - 1] as nat),
    decreases (clip.len() - 1) - d,
{
    let n = clip.len() as int;
    let pre = clip.subrange(0, n - 1);
    let cl = clip[n - 1] as nat;
    if d == n - 1 {
        assert(shape_suffix_prod(clip, n) == 1nat);
        assert(shape_suffix_prod(clip, n - 1) == cl * 1nat);
        assert(shape_suffix_prod(pre, n - 1) == 1nat);
        assert(cl * 1nat == 1nat * cl) by (nonlinear_arith);
    } else {
        lemma_suffix_prod_scale_last(clip, d + 1);
        let cd = clip[d] as nat;
        let sp = shape_suffix_prod(pre, d + 1);
        assert(pre[d] == clip[d]);
        assert(cd * (sp * cl) == (cd * sp) * cl) by (nonlinear_arith);
    }
}

/// Contiguous byte-segment equality between a packed tile `u64_elems_to_le_bytes_spec(src_elems, dtype)`
/// and `u64_elems_to_le_bytes_spec(dst_elems, dtype)` whenever `seg_len` consecutive elements match.
pub proof fn lemma_packed_segment_eq_subrange(
    src_elems: Seq<u64>,
    dst_elems: Seq<u64>,
    dtype: Dtype,
    src_start: nat,
    dst_start: nat,
    seg_len: nat,
)
    requires
        src_start + seg_len <= src_elems.len(),
        dst_start + seg_len <= dst_elems.len(),
        forall|u: nat| u < seg_len ==>
            #[trigger] dst_elems[(dst_start + u) as int] == src_elems[(src_start + u) as int],
    ensures
        ({
            let bw = dtype.byte_width_spec() as nat;
            let src_b = u64_elems_to_le_bytes_spec(src_elems, dtype);
            let dst_b = u64_elems_to_le_bytes_spec(dst_elems, dtype);
            src_b.subrange((src_start * bw) as int, ((src_start + seg_len) * bw) as int)
                == dst_b.subrange((dst_start * bw) as int, ((dst_start + seg_len) * bw) as int)
        }),
{
    reveal(u64_elems_to_le_bytes_spec);
    reveal(elem_le_byte_at_spec);
    let bw = dtype.byte_width_spec() as nat;
    let bwi = bw as int;
    assert(bw >= 1);
    assert((src_start + seg_len) * bw <= src_elems.len() * bw) by (nonlinear_arith)
        requires src_start + seg_len <= src_elems.len(), bw >= 1;
    assert((dst_start + seg_len) * bw <= dst_elems.len() * bw) by (nonlinear_arith)
        requires dst_start + seg_len <= dst_elems.len(), bw >= 1;
    let src_b = u64_elems_to_le_bytes_spec(src_elems, dtype);
    let dst_b = u64_elems_to_le_bytes_spec(dst_elems, dtype);
    let sl = src_b.subrange((src_start * bw) as int, ((src_start + seg_len) * bw) as int);
    let dl = dst_b.subrange((dst_start * bw) as int, ((dst_start + seg_len) * bw) as int);
    assert((src_start + seg_len) * bw - src_start * bw == seg_len * bw) by (nonlinear_arith);
    assert((dst_start + seg_len) * bw - dst_start * bw == seg_len * bw) by (nonlinear_arith);
    assert(sl.len() == seg_len * bw && dl.len() == seg_len * bw);
    assert forall|q: int| 0 <= q < sl.len() implies sl[q] == dl[q] by {
        let u: int = q / bwi;
        let rem: int = q % bwi;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(q, bwi);
        assert(0 <= u < seg_len as int && 0 <= rem < bwi) by (nonlinear_arith)
            requires 0 <= q < (seg_len as int) * bwi, bwi >= 1, q == bwi * u + rem, rem == q % bwi;
        let s_idx: int = (src_start as int) * bwi + q;
        let d_idx: int = (dst_start as int) * bwi + q;
        assert(s_idx == bwi * ((src_start as int) + u) + rem) by (nonlinear_arith)
            requires s_idx == (src_start as int) * bwi + q, q == bwi * u + rem;
        assert(d_idx == bwi * ((dst_start as int) + u) + rem) by (nonlinear_arith)
            requires d_idx == (dst_start as int) * bwi + q, q == bwi * u + rem;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            s_idx, bwi, (src_start as int) + u, rem,
        );
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            d_idx, bwi, (dst_start as int) + u, rem,
        );
        let un: nat = u as nat;
        assert(dst_elems[(dst_start + un) as int] == src_elems[(src_start + un) as int]);
        assert(sl[q] == src_b[s_idx]);
        assert(dl[q] == dst_b[d_idx]);
    };
    assert(sl =~= dl);
}

pub proof fn lemma_u64_elems_to_le_bytes_len(elems: Seq<u64>, dtype: Dtype)
    ensures
        u64_elems_to_le_bytes_spec(elems, dtype).len() == elems.len() * dtype.byte_width_spec(),
{
    reveal(u64_elems_to_le_bytes_spec);
}

#[verifier::opaque]
pub open spec fn tile_clipped_elems_spec(
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    t: nat,
) -> nat {
    shape_suffix_prod(grid_tile_clipped_spec(full_shape, grid, clamped_sc, t), 0)
}

/// Per-tile invariant tying `packed_tiles` (`Vec<Vec<u8>>`) to `tile_raws` (`Seq<Seq<u64>>`),
/// using opaque `tile_clipped_elems_spec` to avoid `Seq::new` lambda duplication.
pub open spec fn packed_tiles_prefix_ok_spec(
    packed_tiles: Seq<Vec<u8>>,
    tile_raws: Seq<Seq<u64>>,
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    dtype: Dtype,
) -> bool {
    tile_raws.len() == packed_tiles.len()
    && (forall|t: int| #![trigger tile_raws[t]] 0 <= t < tile_raws.len() ==>
        tile_raws[t].len() == tile_clipped_elems_spec(full_shape, grid, clamped_sc, t as nat))
    && (forall|t: int| #![trigger packed_tiles[t]] 0 <= t < packed_tiles.len() ==>
        packed_tiles[t]@ == u64_elems_to_le_bytes_spec(tile_raws[t], dtype))
}

pub proof fn lemma_packed_tiles_prefix_empty(
    packed_tiles: Seq<Vec<u8>>,
    tile_raws: Seq<Seq<u64>>,
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    dtype: Dtype,
)
    requires
        packed_tiles.len() == 0,
        tile_raws.len() == 0,
    ensures
        packed_tiles_prefix_ok_spec(packed_tiles, tile_raws, full_shape, grid, clamped_sc, dtype),
{
}

pub proof fn lemma_packed_tiles_prefix_push(
    pre_pt: Seq<Vec<u8>>,
    post_pt: Seq<Vec<u8>>,
    pre_tr: Seq<Seq<u64>>,
    raw_seq: Seq<u64>,
    clipped_k: Seq<usize>,
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    dtype: Dtype,
)
    requires
        packed_tiles_prefix_ok_spec(pre_pt, pre_tr, full_shape, grid, clamped_sc, dtype),
        post_pt.len() == pre_pt.len() + 1,
        forall|t: int| 0 <= t < pre_pt.len() ==> #[trigger] post_pt[t] == pre_pt[t],
        clipped_k =~= grid_tile_clipped_spec(full_shape, grid, clamped_sc, pre_pt.len()),
        raw_seq.len() == shape_suffix_prod(clipped_k, 0),
        post_pt[pre_pt.len() as int]@ == u64_elems_to_le_bytes_spec(raw_seq, dtype),
    ensures
        packed_tiles_prefix_ok_spec(post_pt, pre_tr.push(raw_seq), full_shape, grid, clamped_sc, dtype),
{
    let post_tr = pre_tr.push(raw_seq);
    let n = pre_pt.len() as int;
    assert(post_tr.len() == post_pt.len());
    assert(raw_seq.len() == tile_clipped_elems_spec(full_shape, grid, clamped_sc, pre_pt.len())) by {
        reveal(tile_clipped_elems_spec);
        assert(clipped_k == grid_tile_clipped_spec(full_shape, grid, clamped_sc, pre_pt.len()));
    };
    assert forall|t: int| #![trigger post_tr[t]] 0 <= t < post_tr.len() implies
        post_tr[t].len() == tile_clipped_elems_spec(full_shape, grid, clamped_sc, t as nat)
    by {
        if t < n {
            assert(post_tr[t] == pre_tr[t]);
        } else {
            assert(t == n);
            assert(t as nat == pre_pt.len());
            assert(post_tr[n] == raw_seq);
        }
    };
    assert forall|t: int| #![trigger post_pt[t]] 0 <= t < post_pt.len() implies
        post_pt[t]@ == u64_elems_to_le_bytes_spec(post_tr[t], dtype)
    by {
        if t < n {
            assert(post_pt[t] == pre_pt[t]);
            assert(post_tr[t] == pre_tr[t]);
        } else {
            assert(t == n);
            assert(post_tr[n] == raw_seq);
        }
    };
}

pub proof fn lemma_packed_tiles_at(
    packed_tiles: Seq<Vec<u8>>,
    tile_raws: Seq<Seq<u64>>,
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    dtype: Dtype,
    t: int,
)
    requires
        packed_tiles_prefix_ok_spec(packed_tiles, tile_raws, full_shape, grid, clamped_sc, dtype),
        0 <= t < packed_tiles.len(),
    ensures
        tile_raws.len() == packed_tiles.len(),
        tile_raws[t].len()
            == shape_suffix_prod(grid_tile_clipped_spec(full_shape, grid, clamped_sc, t as nat), 0),
        packed_tiles[t]@ == u64_elems_to_le_bytes_spec(tile_raws[t], dtype),
{
    reveal(tile_clipped_elems_spec);
    assert(0 <= t < tile_raws.len());
    assert(tile_raws[t].len() == tile_clipped_elems_spec(full_shape, grid, clamped_sc, t as nat));
    assert(packed_tiles[t]@ == u64_elems_to_le_bytes_spec(tile_raws[t], dtype));
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments)]
proof fn lemma_row_tile_seg_matches(
    tile_raws: Seq<Seq<u64>>,
    elems: Seq<u64>,
    full_shape: Seq<usize>,
    fstrides_nat: Seq<nat>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    coord: Seq<usize>,
    tc_arr: Seq<usize>,
    lc_pre_seq: Seq<nat>,
    clip_pre_seq: Seq<usize>,
    pstrides_seq: Seq<nat>,
    tile_orig: Seq<usize>,
    tile_clip: Seq<usize>,
    r: nat,
    col_off: nat,
    clip_last: nat,
    c_last: nat,
    tid: nat,
    loc_start: nat,
    num_elems: usize,
)
    requires
        1 <= full_shape.len() <= 15,
        fstrides_nat.len() == full_shape.len(),
        grid.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        tile_orig == grid_tile_origin_spec(grid, clamped_sc, tid),
        tile_clip == grid_tile_clipped_spec(full_shape, grid, clamped_sc, tid),
        clip_pre_seq.len() == full_shape.len() - 1,
        lc_pre_seq.len() == full_shape.len() - 1,
        pstrides_seq.len() == full_shape.len() - 1,
        forall|i: int| 0 <= i < full_shape.len() - 1 ==>
            #[trigger] pstrides_seq[i] == shape_suffix_prod(clip_pre_seq, i + 1),
        tile_clip.subrange(0, full_shape.len() - 1) == clip_pre_seq,
        tile_clip[full_shape.len() - 1] as nat == clip_last,
        tile_orig[full_shape.len() - 1] as nat == col_off,
        forall|i: int| #![trigger full_shape[i]] 0 <= i < full_shape.len() ==> (
            full_shape[i] >= 1
            && 1 <= clamped_sc[i] <= full_shape[i]
            && grid[i] >= 1
            && grid[i] as nat == ((full_shape[i] - 1) as nat) / (clamped_sc[i] as nat) + 1
            && ((grid[i] - 1) as nat) * (clamped_sc[i] as nat) < (full_shape[i] as nat)
        ),
        forall|i: int| 0 <= i < full_shape.len() ==> (
            #[trigger] coord[i] < full_shape[i]
            && coord[i] as nat == coord_at(r * (full_shape[full_shape.len() - 1] as nat), full_shape, i)
        ),
        forall|i: int| 0 <= i < full_shape.len() - 1 ==> (
            #[trigger] tc_arr[i] < grid[i]
            && tc_arr[i] as nat == nat_div(coord[i] as nat, clamped_sc[i] as nat)
            && lc_pre_seq[i] == nat_mod(coord[i] as nat, clamped_sc[i] as nat)
            && coord_at(tid, grid, i) == tc_arr[i] as nat
        ),
        coord_at(tid, grid, full_shape.len() - 1) == c_last,
        tid < shape_suffix_prod(grid, 0),
        tid < tile_raws.len(),
        loc_start == dot_from(lc_pre_seq, pstrides_seq, 0) * clip_last,
        loc_start + clip_last <= tile_raws[tid as int].len(),
        num_elems as nat == shape_suffix_prod(full_shape, 0),
        r * (full_shape[full_shape.len() - 1] as nat) + (full_shape[full_shape.len() - 1] as nat) <= num_elems as nat,
        col_off + clip_last <= full_shape[full_shape.len() - 1] as nat,
        elems == crate::decoder::global_elems_seq_spec(tile_raws, full_shape, grid, clamped_sc, num_elems),
    ensures
        forall|u: nat| u < clip_last ==>
            #[trigger] elems[(r * (full_shape[full_shape.len() - 1] as nat) + col_off + u) as int]
                == tile_raws[tid as int][(loc_start + u) as int],
{
    let ndim = full_shape.len() as int;
    let last = full_shape[ndim - 1] as nat;
    let row_base_nat: nat = r * last;
    let g_start: nat = row_base_nat + col_off;
    assert forall|u: nat| u < clip_last implies
        #[trigger] elems[(g_start + u) as int] == tile_raws[tid as int][(loc_start + u) as int]
    by {
        let j: nat = col_off + u;
        let g: nat = row_base_nat + j;
        assert(g == g_start + u);
        assert(j < last);
        lemma_coord_at_row_col(full_shape, fstrides_nat, r, j);
        assert(in_tile_box(full_shape, tile_orig, tile_clip, g)) by {
            reveal(in_tile_box);
            assert forall|di: int| 0 <= di < ndim implies
                (tile_orig[di] as nat) <= #[trigger] coord_at(g, full_shape, di)
                && coord_at(g, full_shape, di) < (tile_orig[di] as nat) + (tile_clip[di] as nat)
            by {
                if di < ndim - 1 {
                    let _ = tc_arr[di];
                    let _ = coord[di];
                    let _ = full_shape[di];
                    assert(coord_at(g, full_shape, di) == coord[di] as nat);
                    assert(coord_at(tid, grid, di) == tc_arr[di] as nat);
                    reveal(nat_div);
                    reveal(nat_mod);
                    lemma_nat_div_mod_axis(full_shape[di], clamped_sc[di], grid[di], coord[di] as nat);
                } else {
                    assert(coord_at(g, full_shape, ndim - 1) == j);
                    assert(tile_orig[ndim - 1] as nat == col_off);
                    assert(tile_clip[ndim - 1] as nat == clip_last);
                }
            };
        };
        lemma_elem_in_tile_iff_id_eq(full_shape, grid, clamped_sc, g, tid);
        assert(elem_tile_id_spec(full_shape, grid, clamped_sc, g) == tid);
        reveal(tile_local_idx_spec);
        let lc_g = Seq::new(ndim as nat, |di: int| (coord_at(g, full_shape, di) - (tile_orig[di] as nat)) as nat);
        let cstrides_g = Seq::new(ndim as nat, |di: int| shape_suffix_prod(tile_clip, di + 1));
        assert forall|di: int| 0 <= di < ndim - 1 implies lc_g[di] == lc_pre_seq[di] by {
            let _ = tc_arr[di];
            let _ = coord[di];
            let _ = full_shape[di];
            assert(coord_at(g, full_shape, di) == coord[di] as nat);
            assert(coord_at(tid, grid, di) == tc_arr[di] as nat);
            reveal(nat_div);
            reveal(nat_mod);
            lemma_nat_div_mod_axis(full_shape[di], clamped_sc[di], grid[di], coord[di] as nat);
        };
        assert(lc_g.subrange(0, ndim - 1) =~= lc_pre_seq);
        assert(lc_g[ndim - 1] == u);
        assert(cstrides_g[ndim - 1] == 1nat);
        assert forall|di: int| 0 <= di < ndim - 1 implies
            #[trigger] cstrides_g[di] == pstrides_seq[di] * clip_last
        by {
            lemma_suffix_prod_scale_last(tile_clip, di + 1);
            assert(tile_clip.subrange(0, ndim - 1) == clip_pre_seq);
        };
        lemma_dot_from_scale_prefix(lc_g, pstrides_seq, cstrides_g, clip_last, 0);
        assert(tile_local_idx_spec(full_shape, tile_orig, tile_clip, g) == loc_start + u);
        reveal(crate::decoder::global_elem_from_tiles_spec);
        assert(elems[g as int] == tile_raws[tid as int][(loc_start + u) as int]);
    };
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments)]
proof fn lemma_row_seg_tid_and_bounds(
    packed_tiles: Seq<Vec<u8>>,
    tile_raws: Seq<Seq<u64>>,
    dtype: Dtype,
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    gstrides_nat: Seq<nat>,
    tc_arr: Seq<usize>,
    pre_tc_base: Seq<nat>,
    clip_arr: Seq<usize>,
    clip_pre_seq: Seq<usize>,
    tid_base: usize,
    row_in_tile: usize,
    c_last: usize,
    col_off: usize,
    num_elems: usize,
)
    requires
        1 <= full_shape.len() <= 15,
        grid.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        gstrides_nat.len() == full_shape.len(),
        pre_tc_base.len() == full_shape.len(),
        clip_pre_seq.len() == full_shape.len() - 1,
        forall|i: int| 0 <= i < full_shape.len() ==>
            #[trigger] gstrides_nat[i] == shape_suffix_prod(grid, i + 1),
        gstrides_nat[full_shape.len() - 1] == 1nat,
        pre_tc_base[full_shape.len() - 1] == 0nat,
        forall|i: int| 0 <= i < full_shape.len() - 1 ==> (
            #[trigger] pre_tc_base[i] == tc_arr[i] as nat
            && clip_pre_seq[i] == clip_arr[i]
            && tc_arr[i] < grid[i]
            && clip_arr[i] >= 1
            && clip_arr[i] as nat == ({
                let o = (tc_arr[i] as nat) * (clamped_sc[i] as nat);
                let rem = (full_shape[i] as nat - o) as nat;
                if rem < clamped_sc[i] as nat { rem } else { clamped_sc[i] as nat }
            })
        ),
        forall|i: int| #![trigger full_shape[i]] 0 <= i < full_shape.len() ==> (
            full_shape[i] >= 1
            && 1 <= clamped_sc[i] <= full_shape[i]
            && grid[i] >= 1
            && grid[i] as nat == ((full_shape[i] - 1) as nat) / (clamped_sc[i] as nat) + 1
            && ((grid[i] - 1) as nat) * (clamped_sc[i] as nat) < (full_shape[i] as nat)
        ),
        tid_base as nat == dot_from(pre_tc_base, gstrides_nat, 0),
        (row_in_tile as nat) < shape_suffix_prod(clip_pre_seq, 0),
        num_elems as nat == shape_suffix_prod(full_shape, 0),
        c_last < grid[full_shape.len() - 1],
        col_off < full_shape[full_shape.len() - 1],
        col_off as nat == (c_last as nat) * (clamped_sc[full_shape.len() - 1] as nat),
        packed_tiles.len() == shape_suffix_prod(grid, 0),
        packed_tiles_prefix_ok_spec(packed_tiles, tile_raws, full_shape, grid, clamped_sc, dtype),
    ensures
        ({
            let ndim = full_shape.len() as int;
            let last = full_shape[ndim - 1];
            let g_last = grid[ndim - 1];
            let s_last = clamped_sc[ndim - 1];
            let rem_last = (last - col_off) as usize;
            let clip_last: usize = if rem_last < s_last { rem_last } else { s_last };
            let bw_nat = dtype.byte_width_spec() as nat;
            let tid_nat = (tid_base as nat) + (c_last as nat);
            let loc_nat = (row_in_tile as nat) * (clip_last as nat);
            let tile_orig = grid_tile_origin_spec(grid, clamped_sc, tid_nat);
            let tile_clip = grid_tile_clipped_spec(full_shape, grid, clamped_sc, tid_nat);
            tid_nat < packed_tiles.len()
            && tid_nat < tile_raws.len()
            && packed_tiles[tid_nat as int]@ == u64_elems_to_le_bytes_spec(tile_raws[tid_nat as int], dtype)
            && tile_raws[tid_nat as int].len() == shape_suffix_prod(tile_clip, 0)
            && loc_nat + (clip_last as nat) <= tile_raws[tid_nat as int].len()
            && tile_raws[tid_nat as int].len() <= num_elems as nat
            && (loc_nat + (clip_last as nat)) * bw_nat <= packed_tiles[tid_nat as int]@.len()
            && packed_tiles[tid_nat as int]@.len() <= (num_elems as nat) * bw_nat
            && (loc_nat * bw_nat) + ((clip_last as nat) * bw_nat) == (loc_nat + (clip_last as nat)) * bw_nat
            && (col_off as nat) + (clip_last as nat) <= last as nat
            && coord_at(tid_nat, grid, ndim - 1) == c_last as nat
            && (forall|i: int| 0 <= i < ndim - 1 ==> coord_at(tid_nat, grid, i) == tc_arr[i] as nat)
            && tile_orig[ndim - 1] == col_off
            && tile_clip[ndim - 1] == clip_last
            && (forall|i: int| 0 <= i < ndim - 1 ==> tile_clip[i] == clip_pre_seq[i])
            && (c_last + 1 < g_last ==> (
                clip_last == s_last
                && (col_off as nat) + (s_last as nat) == ((c_last as nat) + 1) * (s_last as nat)
                && (col_off as nat) + (s_last as nat) < last as nat
            ))
            && (c_last + 1 == g_last ==> (col_off as nat) + (clip_last as nat) == last as nat)
        }),
{
    let ndim = full_shape.len() as int;
    let last = full_shape[ndim - 1];
    let g_last = grid[ndim - 1];
    let s_last = clamped_sc[ndim - 1];
    let rem_last: usize = (last - col_off) as usize;
    let clip_last: usize = if rem_last < s_last { rem_last } else { s_last };
    let bw_nat = dtype.byte_width_spec() as nat;
    let cur_tc = pre_tc_base.update(ndim - 1, c_last as nat);
    assert(gstrides_nat =~= Seq::new(grid.len(), |d: int| shape_suffix_prod(grid, d + 1)));
    lemma_dot_from_update(pre_tc_base, gstrides_nat, 0, ndim - 1, c_last as nat);
    assert((c_last as nat) * 1nat == c_last as nat && 0nat * 1nat == 0nat) by (nonlinear_arith);
    assert forall|i: int| 0 <= i < ndim implies #[trigger] grid[i] >= 1 && cur_tc[i] < grid[i] by {
        let _ = full_shape[i];
        if i < ndim - 1 {
            let _ = pre_tc_base[i];
        }
    };
    lemma_mixed_radix_decode(cur_tc, grid, 0);
    let tid_nat: nat = (tid_base as nat) + (c_last as nat);
    assert(tid_nat == dot_from(cur_tc, gstrides_nat, 0));
    assert(tid_nat < packed_tiles.len());

    let tile_orig = grid_tile_origin_spec(grid, clamped_sc, tid_nat);
    let tile_clip = grid_tile_clipped_spec(full_shape, grid, clamped_sc, tid_nat);
    lemma_packed_tiles_at(packed_tiles, tile_raws, full_shape, grid, clamped_sc, dtype, tid_nat as int);
    assert forall|i: int| 0 <= i < ndim - 1 implies coord_at(tid_nat, grid, i) == tc_arr[i] as nat by {
        let _ = pre_tc_base[i];
    };
    assert forall|i: int| 0 <= i < ndim - 1 implies tile_clip[i] == clip_pre_seq[i] by {
        let _ = pre_tc_base[i];
    };
    assert(tile_clip.subrange(0, ndim - 1) =~= clip_pre_seq);
    assert(tile_clip[ndim - 1] == clip_last);
    let _ = full_shape[ndim - 1];
    lemma_suffix_prod_scale_last(tile_clip, 0);
    lemma_suffix_prod_mono_pointwise(tile_clip, full_shape, 0);
    assert(tile_raws[tid_nat as int].len() == shape_suffix_prod(clip_pre_seq, 0) * (clip_last as nat));
    assert(tile_raws[tid_nat as int].len() <= num_elems as nat);
    let loc_nat: nat = (row_in_tile as nat) * (clip_last as nat);
    assert(loc_nat + (clip_last as nat) == ((row_in_tile as nat) + 1) * (clip_last as nat)
        && ((row_in_tile as nat) + 1) * (clip_last as nat)
            <= shape_suffix_prod(clip_pre_seq, 0) * (clip_last as nat)
        && (loc_nat * bw_nat) + ((clip_last as nat) * bw_nat) == (loc_nat + (clip_last as nat)) * bw_nat)
        by (nonlinear_arith)
        requires
            loc_nat == (row_in_tile as nat) * (clip_last as nat),
            (row_in_tile as nat) < shape_suffix_prod(clip_pre_seq, 0),
            clip_last >= 1;
    lemma_u64_elems_to_le_bytes_len(tile_raws[tid_nat as int], dtype);
    assert((loc_nat + (clip_last as nat)) * bw_nat <= packed_tiles[tid_nat as int]@.len()
        && packed_tiles[tid_nat as int]@.len() <= (num_elems as nat) * bw_nat)
        by (nonlinear_arith)
        requires
            loc_nat + (clip_last as nat) <= tile_raws[tid_nat as int].len(),
            tile_raws[tid_nat as int].len() <= num_elems as nat,
            packed_tiles[tid_nat as int]@.len() == tile_raws[tid_nat as int].len() * bw_nat,
            bw_nat >= 1;

    if c_last + 1 < g_last {
        assert((c_last as nat + 1) * (s_last as nat) <= ((g_last - 1) as nat) * (s_last as nat))
            by (nonlinear_arith)
            requires c_last + 1 <= g_last - 1;
        assert(((g_last - 1) as nat) * (s_last as nat) < last as nat);
        assert(rem_last >= s_last) by (nonlinear_arith)
            requires
                col_off as nat == (c_last as nat) * (s_last as nat),
                (c_last as nat + 1) * (s_last as nat) < last as nat,
                rem_last == last - col_off;
        assert(clip_last == s_last);
        assert(((c_last as nat) + 1) * (s_last as nat) == (col_off as nat) + (s_last as nat))
            by (nonlinear_arith)
            requires col_off as nat == (c_last as nat) * (s_last as nat);
    } else {
        assert(c_last + 1 == g_last);
        assert((g_last as nat) * (s_last as nat) >= last as nat) by (nonlinear_arith)
            requires
                s_last >= 1,
                last >= 1,
                g_last as nat == ((last - 1) as nat) / (s_last as nat) + 1;
        assert(rem_last <= s_last) by (nonlinear_arith)
            requires
                col_off as nat == ((g_last - 1) as nat) * (s_last as nat),
                (g_last as nat) * (s_last as nat) >= last as nat,
                rem_last == last - col_off;
        assert(clip_last == rem_last);
        assert((col_off as nat) + (clip_last as nat) == last as nat);
    }
    assert(tile_orig[ndim - 1] == col_off);
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments)]
proof fn lemma_row_seg_step(
    packed_tiles: Seq<Vec<u8>>,
    tile_raws: Seq<Seq<u64>>,
    dtype: Dtype,
    full_shape: Seq<usize>,
    fstrides_nat: Seq<nat>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    gstrides_nat: Seq<nat>,
    coord: Seq<usize>,
    tc_arr: Seq<usize>,
    pre_tc_base: Seq<nat>,
    clip_arr: Seq<usize>,
    lc_arr: Seq<usize>,
    clip_pre_seq: Seq<usize>,
    lc_pre_seq: Seq<nat>,
    pstrides_seq: Seq<nat>,
    tid_base: usize,
    row_in_tile: usize,
    r: usize,
    c_last: usize,
    col_off: usize,
    num_elems: usize,
)
    requires
        1 <= full_shape.len() <= 15,
        grid.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        fstrides_nat.len() == full_shape.len(),
        gstrides_nat.len() == full_shape.len(),
        pre_tc_base.len() == full_shape.len(),
        coord.len() >= full_shape.len(),
        tc_arr.len() >= full_shape.len() - 1,
        clip_arr.len() >= full_shape.len() - 1,
        lc_arr.len() >= full_shape.len() - 1,
        clip_pre_seq.len() == full_shape.len() - 1,
        lc_pre_seq.len() == full_shape.len() - 1,
        pstrides_seq.len() == full_shape.len() - 1,
        forall|i: int| 0 <= i < full_shape.len() ==>
            #[trigger] gstrides_nat[i] == shape_suffix_prod(grid, i + 1),
        gstrides_nat[full_shape.len() - 1] == 1nat,
        pre_tc_base[full_shape.len() - 1] == 0nat,
        forall|i: int| 0 <= i < full_shape.len() - 1 ==> (
            #[trigger] pre_tc_base[i] == tc_arr[i] as nat
            && clip_pre_seq[i] == clip_arr[i]
            && lc_pre_seq[i] == lc_arr[i] as nat
        ),
        forall|i: int| 0 <= i < full_shape.len() - 1 ==>
            #[trigger] pstrides_seq[i] == shape_suffix_prod(clip_pre_seq, i + 1),
        forall|i: int| #![trigger full_shape[i]] 0 <= i < full_shape.len() ==> (
            full_shape[i] >= 1
            && 1 <= clamped_sc[i] <= full_shape[i]
            && grid[i] >= 1
            && grid[i] as nat == ((full_shape[i] - 1) as nat) / (clamped_sc[i] as nat) + 1
            && ((grid[i] - 1) as nat) * (clamped_sc[i] as nat) < (full_shape[i] as nat)
        ),
        forall|i: int| 0 <= i < full_shape.len() ==> (
            #[trigger] coord[i] < full_shape[i]
            && coord[i] as nat
                == coord_at((r as nat) * (full_shape[full_shape.len() - 1] as nat), full_shape, i)
        ),
        forall|i: int| 0 <= i < full_shape.len() - 1 ==> (
            #[trigger] tc_arr[i] < grid[i]
            && tc_arr[i] as nat == nat_div(coord[i] as nat, clamped_sc[i] as nat)
            && lc_arr[i] as nat == nat_mod(coord[i] as nat, clamped_sc[i] as nat)
            && clip_arr[i] >= 1
            && lc_arr[i] < clip_arr[i]
            && clip_arr[i] as nat == ({
                let o = (tc_arr[i] as nat) * (clamped_sc[i] as nat);
                let rem = (full_shape[i] as nat - o) as nat;
                if rem < clamped_sc[i] as nat { rem } else { clamped_sc[i] as nat }
            })
        ),
        tid_base as nat == dot_from(pre_tc_base, gstrides_nat, 0),
        row_in_tile as nat == dot_from(lc_pre_seq, pstrides_seq, 0),
        (row_in_tile as nat) < shape_suffix_prod(clip_pre_seq, 0),
        num_elems as nat == shape_suffix_prod(full_shape, 0),
        (num_elems as nat) * (dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        ((r as nat) + 1) * (full_shape[full_shape.len() - 1] as nat) <= num_elems as nat,
        c_last < grid[full_shape.len() - 1],
        col_off < full_shape[full_shape.len() - 1],
        col_off as nat == (c_last as nat) * (clamped_sc[full_shape.len() - 1] as nat),
        packed_tiles.len() == shape_suffix_prod(grid, 0),
        packed_tiles_prefix_ok_spec(packed_tiles, tile_raws, full_shape, grid, clamped_sc, dtype),
    ensures
        ({
            let ndim = full_shape.len() as int;
            let last = full_shape[ndim - 1];
            let g_last = grid[ndim - 1];
            let s_last = clamped_sc[ndim - 1];
            let rem_last = (last - col_off) as usize;
            let clip_last: usize = if rem_last < s_last { rem_last } else { s_last };
            let bw_nat = dtype.byte_width_spec() as nat;
            let tid_nat = (tid_base as nat) + (c_last as nat);
            let loc_nat = (row_in_tile as nat) * (clip_last as nat);
            let row_base_nat = (r as nat) * (last as nat);
            let g_start = row_base_nat + (col_off as nat);
            let elems = crate::decoder::global_elems_seq_spec(
                tile_raws, full_shape, grid, clamped_sc, num_elems,
            );
            let spec_out = u64_elems_to_le_bytes_spec(elems, dtype);
            tid_nat < packed_tiles.len()
            && loc_nat + (clip_last as nat) <= num_elems as nat
            && (loc_nat + (clip_last as nat)) * bw_nat <= packed_tiles[tid_nat as int]@.len()
            && packed_tiles[tid_nat as int]@.len() <= (num_elems as nat) * bw_nat
            && (loc_nat * bw_nat) + ((clip_last as nat) * bw_nat) == (loc_nat + (clip_last as nat)) * bw_nat
            && g_start + (clip_last as nat) <= row_base_nat + (last as nat)
            && packed_tiles[tid_nat as int]@.subrange(
                (loc_nat * bw_nat) as int,
                ((loc_nat + (clip_last as nat)) * bw_nat) as int,
            ) == spec_out.subrange(
                (g_start * bw_nat) as int,
                ((g_start + (clip_last as nat)) * bw_nat) as int,
            )
            && (c_last + 1 < g_last ==> (
                clip_last == s_last
                && (col_off as nat) + (s_last as nat) == ((c_last as nat) + 1) * (s_last as nat)
                && (col_off as nat) + (s_last as nat) < last as nat
            ))
            && (c_last + 1 == g_last ==> (col_off as nat) + (clip_last as nat) == last as nat)
        }),
{
    lemma_row_seg_tid_and_bounds(
        packed_tiles,
        tile_raws,
        dtype,
        full_shape,
        grid,
        clamped_sc,
        gstrides_nat,
        tc_arr,
        pre_tc_base,
        clip_arr,
        clip_pre_seq,
        tid_base,
        row_in_tile,
        c_last,
        col_off,
        num_elems,
    );
    let ndim = full_shape.len() as int;
    let last = full_shape[ndim - 1];
    let s_last = clamped_sc[ndim - 1];
    let rem_last: usize = (last - col_off) as usize;
    let clip_last: usize = if rem_last < s_last { rem_last } else { s_last };
    let tid_nat: nat = (tid_base as nat) + (c_last as nat);
    let loc_nat: nat = (row_in_tile as nat) * (clip_last as nat);
    let tile_orig = grid_tile_origin_spec(grid, clamped_sc, tid_nat);
    let tile_clip = grid_tile_clipped_spec(full_shape, grid, clamped_sc, tid_nat);
    let elems = crate::decoder::global_elems_seq_spec(
        tile_raws, full_shape, grid, clamped_sc, num_elems,
    );
    let row_base_nat: nat = (r as nat) * (last as nat);
    let g_start: nat = row_base_nat + (col_off as nat);
    assert(row_base_nat + (last as nat) <= num_elems as nat) by (nonlinear_arith)
        requires
            row_base_nat == (r as nat) * (last as nat),
            ((r as nat) + 1) * (last as nat) <= num_elems as nat;
    assert(tile_clip.subrange(0, ndim - 1) =~= clip_pre_seq);
    assert forall|i: int| 0 <= i < ndim - 1 implies (
        #[trigger] tc_arr[i] < grid[i]
        && lc_pre_seq[i] == nat_mod(coord[i] as nat, clamped_sc[i] as nat)
        && coord_at(tid_nat, grid, i) == tc_arr[i] as nat
    ) by {
        let _ = pre_tc_base[i];
    };
    lemma_row_tile_seg_matches(
        tile_raws,
        elems,
        full_shape,
        fstrides_nat,
        grid,
        clamped_sc,
        coord,
        tc_arr,
        lc_pre_seq,
        clip_pre_seq,
        pstrides_seq,
        tile_orig,
        tile_clip,
        r as nat,
        col_off as nat,
        clip_last as nat,
        c_last as nat,
        tid_nat,
        loc_nat,
        num_elems,
    );
    lemma_packed_segment_eq_subrange(
        tile_raws[tid_nat as int],
        elems,
        dtype,
        loc_nat,
        g_start,
        clip_last as nat,
    );
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments)]
fn append_row_segments_from_packed(
    buf: &mut Vec<u8>,
    packed_tiles: &[Vec<u8>],
    dtype: Dtype,
    full_shape: &[usize],
    grid: &[usize],
    clamped_sc: &[usize],
    coord: &[usize; 15],
    tc_arr: &[usize; 15],
    lc_arr: &[usize; 15],
    clip_arr: &[usize; 15],
    tid_base: usize,
    row_in_tile: usize,
    r: usize,
    num_elems: usize,
    Ghost(tile_raws): Ghost<Seq<Seq<u64>>>,
    Ghost(fstrides_nat): Ghost<Seq<nat>>,
    Ghost(gstrides_nat): Ghost<Seq<nat>>,
    Ghost(pre_tc_base): Ghost<Seq<nat>>,
    Ghost(clip_pre_seq): Ghost<Seq<usize>>,
    Ghost(lc_pre_seq): Ghost<Seq<nat>>,
    Ghost(pstrides_seq): Ghost<Seq<nat>>,
)
    requires
        1 <= full_shape@.len() <= 15,
        grid@.len() == full_shape@.len(),
        clamped_sc@.len() == full_shape@.len(),
        fstrides_nat.len() == full_shape@.len(),
        gstrides_nat.len() == full_shape@.len(),
        pre_tc_base.len() == full_shape@.len(),
        clip_pre_seq.len() == full_shape@.len() - 1,
        lc_pre_seq.len() == full_shape@.len() - 1,
        pstrides_seq.len() == full_shape@.len() - 1,
        forall|i: int| 0 <= i < full_shape@.len() ==>
            #[trigger] gstrides_nat[i] == shape_suffix_prod(grid@, i + 1),
        pre_tc_base[full_shape@.len() - 1] == 0nat,
        forall|i: int| 0 <= i < full_shape@.len() - 1 ==> (
            #[trigger] pre_tc_base[i] == tc_arr@[i] as nat
            && clip_pre_seq[i] == clip_arr@[i]
            && lc_pre_seq[i] == lc_arr@[i] as nat
            && pstrides_seq[i] == shape_suffix_prod(clip_pre_seq, i + 1)
        ),
        forall|i: int| #![trigger full_shape@[i]] 0 <= i < full_shape@.len() ==> (
            full_shape@[i] >= 1
            && 1 <= clamped_sc@[i] <= full_shape@[i]
            && grid@[i] >= 1
            && grid@[i] as nat == ((full_shape@[i] - 1) as nat) / (clamped_sc@[i] as nat) + 1
            && ((grid@[i] - 1) as nat) * (clamped_sc@[i] as nat) < (full_shape@[i] as nat)
        ),
        num_elems as nat == shape_suffix_prod(full_shape@, 0),
        (num_elems as nat) * (dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        ((r as nat) + 1) * (full_shape@[full_shape@.len() - 1] as nat) <= num_elems as nat,
        forall|i: int| 0 <= i < full_shape@.len() ==> (
            #[trigger] coord@[i] < full_shape@[i]
            && coord@[i] as nat
                == coord_at((r as nat) * (full_shape@[full_shape@.len() - 1] as nat), full_shape@, i)
        ),
        forall|i: int| 0 <= i < full_shape@.len() - 1 ==> (
            #[trigger] tc_arr@[i] < grid@[i]
            && tc_arr@[i] as nat == nat_div(coord@[i] as nat, clamped_sc@[i] as nat)
            && lc_arr@[i] as nat == nat_mod(coord@[i] as nat, clamped_sc@[i] as nat)
            && clip_arr@[i] >= 1
            && lc_arr@[i] < clip_arr@[i]
            && clip_arr@[i] as nat == ({
                let o = (tc_arr@[i] as nat) * (clamped_sc@[i] as nat);
                let rem = (full_shape@[i] as nat - o) as nat;
                if rem < clamped_sc@[i] as nat { rem } else { clamped_sc@[i] as nat }
            })
        ),
        tid_base as nat == dot_from(pre_tc_base, gstrides_nat, 0),
        row_in_tile as nat == dot_from(lc_pre_seq, pstrides_seq, 0),
        (row_in_tile as nat) < shape_suffix_prod(clip_pre_seq, 0),
        packed_tiles@.len() as nat == shape_suffix_prod(grid@, 0),
        packed_tiles_prefix_ok_spec(packed_tiles@, tile_raws, full_shape@, grid@, clamped_sc@, dtype),
    ensures
        ({
            let bw = dtype.byte_width_spec() as nat;
            let last = full_shape@[full_shape@.len() - 1] as nat;
            let elems = crate::decoder::global_elems_seq_spec(
                tile_raws, full_shape@, grid@, clamped_sc@, num_elems,
            );
            let spec_out = u64_elems_to_le_bytes_spec(elems, dtype);
            final(buf)@ =~= old(buf)@
                + spec_out.subrange(((r as nat) * last * bw) as int, (((r as nat) + 1) * last * bw) as int)
        }),
{
    let ndim = full_shape.len();
    let n_tiles_exec = packed_tiles.len();
    let bw = dtype.byte_width();
    let last = full_shape[ndim - 1];
    let g_last = grid[ndim - 1];
    let s_last = clamped_sc[ndim - 1];
    let ghost elems = crate::decoder::global_elems_seq_spec(
        tile_raws, full_shape@, grid@, clamped_sc@, num_elems,
    );
    let ghost spec_out = u64_elems_to_le_bytes_spec(elems, dtype);
    let ghost bw_nat = dtype.byte_width_spec() as nat;
    let ghost row_base_nat: nat = (r as nat) * (last as nat);

    proof {
        lemma_u64_elems_to_le_bytes_len(elems, dtype);
        assert(spec_out.len() == (num_elems as nat) * bw_nat);
        assert(shape_suffix_prod(grid@, ndim as int) == 1nat);
        assert(gstrides_nat[ndim - 1] == 1nat);
        assert forall|i: int| 0 <= i < ndim implies #[trigger] grid@[i] >= 1 by {
            let _ = full_shape@[i];
        };
        lemma_suffix_prod_pos(grid@, 0);
        lemma_packed_tiles_at(packed_tiles@, tile_raws, full_shape@, grid@, clamped_sc@, dtype, 0);
        assert(row_base_nat + (last as nat) == ((r as nat) + 1) * (last as nat))
            by (nonlinear_arith)
            requires row_base_nat == (r as nat) * (last as nat);
        assert(0nat * (s_last as nat) == 0nat) by (nonlinear_arith);
        assert((row_base_nat + 0nat) * bw_nat == row_base_nat * bw_nat
            && row_base_nat * bw_nat <= (num_elems as nat) * bw_nat)
            by (nonlinear_arith)
            requires row_base_nat <= num_elems as nat, bw_nat >= 1;
        assert forall|i: int| 0 <= i < ndim - 1 implies
            #[trigger] pstrides_seq[i] == shape_suffix_prod(clip_pre_seq, i + 1)
        by {
            let _ = pre_tc_base[i];
        };
        let p0_init = (row_base_nat * bw_nat) as int;
        assert(buf@ =~= buf@ + spec_out.subrange(p0_init, p0_init));
    }

    let ghost start_buf = buf@;
    let mut c_last: usize = 0;
    let mut col_off: usize = 0;
    while c_last < g_last
        invariant
            0 <= c_last <= g_last,
            1 <= ndim <= 15,
            ndim == full_shape@.len(),
            grid@.len() == ndim,
            clamped_sc@.len() == ndim,
            fstrides_nat.len() == ndim,
            gstrides_nat.len() == ndim,
            pre_tc_base.len() == ndim,
            clip_pre_seq.len() == ndim - 1,
            lc_pre_seq.len() == ndim - 1,
            pstrides_seq.len() == ndim - 1,
            g_last == grid@[ndim - 1],
            s_last == clamped_sc@[ndim - 1],
            last == full_shape@[ndim - 1],
            bw == dtype.byte_width_spec(),
            bw_nat == bw as nat,
            n_tiles_exec == packed_tiles@.len(),
            n_tiles_exec as nat == shape_suffix_prod(grid@, 0),
            c_last < g_last ==> (col_off as nat == (c_last as nat) * (s_last as nat) && col_off < last),
            c_last == g_last ==> col_off == last,
            col_off <= last,
            row_base_nat == (r as nat) * (last as nat),
            row_base_nat + (last as nat) <= num_elems as nat,
            num_elems as nat == shape_suffix_prod(full_shape@, 0),
            (num_elems as nat) * bw_nat <= isize::MAX as nat,
            ((r as nat) + 1) * (last as nat) <= num_elems as nat,
            spec_out.len() == (num_elems as nat) * bw_nat,
            spec_out == u64_elems_to_le_bytes_spec(
                crate::decoder::global_elems_seq_spec(tile_raws, full_shape@, grid@, clamped_sc@, num_elems),
                dtype,
            ),
            forall|i: int| 0 <= i < ndim ==> #[trigger] gstrides_nat[i] == shape_suffix_prod(grid@, i + 1),
            gstrides_nat[ndim - 1] == 1nat,
            pre_tc_base[ndim - 1] == 0nat,
            forall|i: int| 0 <= i < ndim - 1 ==> (
                #[trigger] pre_tc_base[i] == tc_arr@[i] as nat
                && clip_pre_seq[i] == clip_arr@[i]
                && lc_pre_seq[i] == lc_arr@[i] as nat
            ),
            forall|i: int| 0 <= i < ndim - 1 ==>
                #[trigger] pstrides_seq[i] == shape_suffix_prod(clip_pre_seq, i + 1),
            tid_base as nat == dot_from(pre_tc_base, gstrides_nat, 0),
            row_in_tile as nat == dot_from(lc_pre_seq, pstrides_seq, 0),
            (row_in_tile as nat) < shape_suffix_prod(clip_pre_seq, 0),
            forall|i: int| #![trigger full_shape@[i]] 0 <= i < ndim ==> (
                full_shape@[i] >= 1
                && 1 <= clamped_sc@[i] <= full_shape@[i]
                && grid@[i] >= 1
                && grid@[i] as nat == ((full_shape@[i] - 1) as nat) / (clamped_sc@[i] as nat) + 1
                && ((grid@[i] - 1) as nat) * (clamped_sc@[i] as nat) < (full_shape@[i] as nat)
            ),
            forall|i: int| 0 <= i < ndim ==> (
                #[trigger] coord@[i] < full_shape@[i]
                && coord@[i] as nat == coord_at(row_base_nat, full_shape@, i)
            ),
            forall|i: int| 0 <= i < ndim - 1 ==> (
                #[trigger] tc_arr@[i] < grid@[i]
                && tc_arr@[i] as nat == nat_div(coord@[i] as nat, clamped_sc@[i] as nat)
                && lc_arr@[i] as nat == nat_mod(coord@[i] as nat, clamped_sc@[i] as nat)
                && clip_arr@[i] >= 1
                && lc_arr@[i] < clip_arr@[i]
                && clip_arr@[i] as nat == ({
                    let o = (tc_arr@[i] as nat) * (clamped_sc@[i] as nat);
                    let rem = (full_shape@[i] as nat - o) as nat;
                    if rem < clamped_sc@[i] as nat { rem } else { clamped_sc@[i] as nat }
                })
            ),
            packed_tiles_prefix_ok_spec(packed_tiles@, tile_raws, full_shape@, grid@, clamped_sc@, dtype),
            buf@ =~= start_buf + spec_out.subrange(
                (row_base_nat * bw_nat) as int,
                ((row_base_nat + (col_off as nat)) * bw_nat) as int,
            ),
        decreases g_last - c_last,
    {
        let rem_last = last - col_off;
        let clip_last: usize = if rem_last < s_last { rem_last } else { s_last };
        proof {
            lemma_row_seg_step(
                packed_tiles@,
                tile_raws,
                dtype,
                full_shape@,
                fstrides_nat,
                grid@,
                clamped_sc@,
                gstrides_nat,
                coord@,
                tc_arr@,
                pre_tc_base,
                clip_arr@,
                lc_arr@,
                clip_pre_seq,
                lc_pre_seq,
                pstrides_seq,
                tid_base,
                row_in_tile,
                r,
                c_last,
                col_off,
                num_elems,
            );
            assert((clip_last as nat) * bw_nat <= (num_elems as nat) * bw_nat
                && ((row_in_tile as nat) * (clip_last as nat)) * bw_nat <= (num_elems as nat) * bw_nat)
                by (nonlinear_arith)
                requires
                    (row_in_tile as nat) * (clip_last as nat) + (clip_last as nat) <= num_elems as nat,
                    bw_nat >= 1;
        }
        let tid: usize = tid_base + c_last;
        let loc_start: usize = row_in_tile * clip_last;
        let byte_off: usize = loc_start * bw;
        let byte_len: usize = clip_last * bw;
        let seg = vstd::slice::slice_subrange(
            packed_tiles[tid].as_slice(),
            byte_off,
            byte_off + byte_len,
        );
        buf.extend_from_slice(seg);
        proof {
            let g_start: nat = row_base_nat + (col_off as nat);
            let p0: int = (row_base_nat * bw_nat) as int;
            let p1: int = (g_start * bw_nat) as int;
            let p2: int = ((g_start + (clip_last as nat)) * bw_nat) as int;
            let slen: int = spec_out.len() as int;
            assert(0 <= p0 && p0 <= p1 && p1 <= p2 && p2 <= slen) by (nonlinear_arith)
                requires
                    p0 == (row_base_nat * bw_nat) as int,
                    p1 == (g_start * bw_nat) as int,
                    p2 == ((g_start + (clip_last as nat)) * bw_nat) as int,
                    row_base_nat <= g_start,
                    g_start + (clip_last as nat) <= row_base_nat + (last as nat),
                    row_base_nat + (last as nat) <= num_elems as nat,
                    slen == ((num_elems as nat) * bw_nat) as int,
                    bw_nat >= 1;
            assert(seg@ =~= spec_out.subrange(p1, p2));
            assert(spec_out.subrange(p0, p1) + spec_out.subrange(p1, p2) =~= spec_out.subrange(p0, p2));
            assert((start_buf + spec_out.subrange(p0, p1)) + seg@
                =~= start_buf + (spec_out.subrange(p0, p1) + spec_out.subrange(p1, p2)));
        }
        if c_last + 1 < g_last {
            col_off = col_off + s_last;
        } else {
            col_off = last;
        }
        c_last += 1;
    }
    proof {
        assert((row_base_nat + (last as nat)) * bw_nat == ((r as nat) + 1) * (last as nat) * bw_nat)
            by (nonlinear_arith)
            requires row_base_nat == (r as nat) * (last as nat);
    }
}

/// Append row `r` (`[r * last .. (r + 1) * last)`) from `packed_tiles` onto `buf`.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(90))]
#[allow(clippy::too_many_arguments)]
fn append_row_from_packed_tiles(
    buf: &mut Vec<u8>,
    packed_tiles: &[Vec<u8>],
    dtype: Dtype,
    full_shape: &[usize],
    grid: &[usize],
    clamped_sc: &[usize],
    grid_strides: &[usize],
    coord: &[usize; 15],
    r: usize,
    num_elems: usize,
    Ghost(tile_raws): Ghost<Seq<Seq<u64>>>,
)
    requires
        1 <= full_shape@.len() <= 15,
        grid@.len() == full_shape@.len(),
        clamped_sc@.len() == full_shape@.len(),
        grid_strides@.len() == full_shape@.len(),
        forall|d: int| #![trigger full_shape@[d]] 0 <= d < full_shape@.len() ==> (
            full_shape@[d] >= 1
            && 1 <= clamped_sc@[d] <= full_shape@[d]
            && grid@[d] >= 1
            && grid@[d] as nat == ((full_shape@[d] - 1) as nat) / (clamped_sc@[d] as nat) + 1
            && ((grid@[d] - 1) as nat) * (clamped_sc@[d] as nat) < (full_shape@[d] as nat)
        ),
        forall|d: int| 0 <= d < full_shape@.len() ==>
            #[trigger] grid_strides@[d] as nat == shape_suffix_prod(grid@, d + 1),
        num_elems as nat == shape_suffix_prod(full_shape@, 0),
        (num_elems as nat) * (dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        ((r as nat) + 1) * (full_shape@[full_shape@.len() - 1] as nat) <= num_elems as nat,
        coord@[full_shape@.len() - 1] == 0,
        forall|d: int| 0 <= d < full_shape@.len() ==> (
            #[trigger] coord@[d] < full_shape@[d]
            && coord@[d] as nat
                == coord_at((r as nat) * (full_shape@[full_shape@.len() - 1] as nat), full_shape@, d)
        ),
        packed_tiles@.len() as nat == shape_suffix_prod(grid@, 0),
        packed_tiles_prefix_ok_spec(packed_tiles@, tile_raws, full_shape@, grid@, clamped_sc@, dtype),
    ensures
        ({
            let bw = dtype.byte_width_spec() as nat;
            let last = full_shape@[full_shape@.len() - 1] as nat;
            let elems = crate::decoder::global_elems_seq_spec(
                tile_raws, full_shape@, grid@, clamped_sc@, num_elems,
            );
            let spec_out = u64_elems_to_le_bytes_spec(elems, dtype);
            final(buf)@ =~= old(buf)@
                + spec_out.subrange(((r as nat) * last * bw) as int, (((r as nat) + 1) * last * bw) as int)
        }),
{
    let ndim = full_shape.len();
    let n_tiles_exec = packed_tiles.len();
    let bw = dtype.byte_width();
    let last = full_shape[ndim - 1];
    let g_last = grid[ndim - 1];
    let s_last = clamped_sc[ndim - 1];
    let ghost elems = crate::decoder::global_elems_seq_spec(
        tile_raws, full_shape@, grid@, clamped_sc@, num_elems,
    );
    let ghost spec_out = u64_elems_to_le_bytes_spec(elems, dtype);
    let ghost bw_nat = dtype.byte_width_spec() as nat;
    let ghost row_base_nat: nat = (r as nat) * (last as nat);
    let ghost fstrides_nat = Seq::new(ndim as nat, |d: int| shape_suffix_prod(full_shape@, d + 1));
    let ghost gstrides_nat = Seq::new(ndim as nat, |d: int| shape_suffix_prod(grid@, d + 1));

    proof {
        reveal(u64_elems_to_le_bytes_spec);
        assert(spec_out.len() == (num_elems as nat) * bw_nat);
        assert(((r as nat) + 1) * (last as nat) * bw_nat <= (num_elems as nat) * bw_nat)
            by (nonlinear_arith)
            requires ((r as nat) + 1) * (last as nat) <= num_elems as nat, bw_nat >= 1;
        assert(shape_suffix_prod(grid@, ndim as int) == 1nat);
        assert(grid_strides@[ndim - 1] == 1usize);
        assert forall|i: int| 0 <= i < ndim implies #[trigger] grid@[i] >= 1 by {
            let _ = full_shape@[i];
        };
        lemma_suffix_prod_pos(grid@, 0);
        assert(n_tiles_exec >= 1);
        lemma_dot_from_zeros(ndim as nat, gstrides_nat, 0);
    }

    // 1. Compute outer tile-coordinate prefix `tc_pre`, local-coordinate prefix `lc_pre`,
    //    clipped-shape prefix `clip_pre`, and `tid_base`.
    let mut tc_arr: [usize; 15] = [0usize; 15];
    let mut lc_arr: [usize; 15] = [0usize; 15];
    let mut clip_arr: [usize; 15] = [1usize; 15];
    let mut tid_base: usize = 0;
    let mut d: usize = 0;
    proof {
        assert(Seq::new(ndim as nat, |i: int| if i < 0 { tc_arr@[i] as nat } else { 0nat })
            =~= Seq::new(ndim as nat, |_i: int| 0nat));
    }
    while d < ndim - 1
        invariant
            0 <= d <= ndim - 1,
            1 <= ndim <= 15,
            ndim == full_shape@.len(),
            grid@.len() == ndim,
            clamped_sc@.len() == ndim,
            grid_strides@.len() == ndim,
            n_tiles_exec == packed_tiles@.len(),
            n_tiles_exec as nat == shape_suffix_prod(grid@, 0),
            gstrides_nat == Seq::new(ndim as nat, |i: int| shape_suffix_prod(grid@, i + 1)),
            forall|i: int| #![trigger full_shape@[i]] 0 <= i < ndim ==> (
                full_shape@[i] >= 1
                && 1 <= clamped_sc@[i] <= full_shape@[i]
                && grid@[i] >= 1
                && grid@[i] as nat == ((full_shape@[i] - 1) as nat) / (clamped_sc@[i] as nat) + 1
                && ((grid@[i] - 1) as nat) * (clamped_sc@[i] as nat) < (full_shape@[i] as nat)
            ),
            forall|i: int| 0 <= i < ndim ==> #[trigger] grid@[i] >= 1,
            forall|i: int| 0 <= i < ndim ==> #[trigger] grid_strides@[i] as nat == gstrides_nat[i],
            forall|i: int| 0 <= i < ndim ==> (
                #[trigger] coord@[i] < full_shape@[i]
                && coord@[i] as nat == coord_at(row_base_nat, full_shape@, i)
            ),
            tid_base as nat == dot_from(
                Seq::new(ndim as nat, |i: int| if i < d { tc_arr@[i] as nat } else { 0nat }),
                gstrides_nat,
                0,
            ),
            tid_base < n_tiles_exec,
            forall|i: int| 0 <= i < d ==> (
                #[trigger] tc_arr@[i] < grid@[i]
                && tc_arr@[i] as nat == nat_div(coord@[i] as nat, clamped_sc@[i] as nat)
                && lc_arr@[i] as nat == nat_mod(coord@[i] as nat, clamped_sc@[i] as nat)
                && clip_arr@[i] >= 1
                && clip_arr@[i] <= full_shape@[i]
                && lc_arr@[i] < clip_arr@[i]
                && clip_arr@[i] as nat == ({
                    let o = (tc_arr@[i] as nat) * (clamped_sc@[i] as nat);
                    let rem = (full_shape@[i] as nat - o) as nat;
                    if rem < clamped_sc@[i] as nat { rem } else { clamped_sc@[i] as nat }
                })
            ),
        decreases (ndim - 1) - d,
    {
        let s = clamped_sc[d];
        let f = full_shape[d];
        let xd = coord[d];
        let cd = xd / s;
        let ld = xd % s;
        proof {
            reveal(nat_div);
            reveal(nat_mod);
            lemma_nat_div_mod_axis(f, s, grid@[d as int], xd as nat);
            assert(cd as nat == nat_div(xd as nat, s as nat));
            assert(ld as nat == nat_mod(xd as nat, s as nat));
            assert((cd as nat) * (s as nat) <= xd as nat) by (nonlinear_arith)
                requires (cd as nat) * (s as nat) + (ld as nat) == xd as nat;
        }
        let orig_d = cd * s;
        let rem_d = f - orig_d;
        let clip_d = if rem_d < s { rem_d } else { s };
        let ghost pre_tc = Seq::new(ndim as nat, |i: int| if i < d { tc_arr@[i] as nat } else { 0nat });
        tc_arr[d] = cd;
        lc_arr[d] = ld;
        clip_arr[d] = clip_d;
        let gs = grid_strides[d];
        proof {
            let post_tc = Seq::new(ndim as nat, |i: int| if i < d + 1 { tc_arr@[i] as nat } else { 0nat });
            assert(post_tc =~= pre_tc.update(d as int, cd as nat));
            lemma_dot_from_update(pre_tc, gstrides_nat, 0, d as int, cd as nat);
            assert(pre_tc[d as int] == 0nat);
            assert(0nat * gstrides_nat[d as int] == 0nat) by (nonlinear_arith);
            assert forall|i: int| 0 <= i < ndim implies grid@[i] >= 1 && post_tc[i] < grid@[i] by {
                assert(full_shape@[i] >= 1 || full_shape@[i] == 0);
            };
            lemma_mixed_radix_decode(post_tc, grid@, 0);
            assert(dot_from(post_tc, gstrides_nat, 0) < n_tiles_exec as nat);
            assert((tid_base as nat) + (cd as nat) * (gs as nat) == dot_from(post_tc, gstrides_nat, 0));
            assert((cd as nat) * (gs as nat) < n_tiles_exec as nat
                && (tid_base as nat) + (cd as nat) * (gs as nat) < n_tiles_exec as nat)
                by (nonlinear_arith)
                requires
                    (tid_base as nat) + (cd as nat) * (gs as nat) == dot_from(post_tc, gstrides_nat, 0),
                    dot_from(post_tc, gstrides_nat, 0) < n_tiles_exec as nat;
        }
        let step_tid: usize = cd * gs;
        tid_base = tid_base + step_tid;
        d += 1;
    }

    // 2. Compute `pstrides_arr[0..ndim-1]` (`prod_{j = d+1}^{ndim-2} clip_arr[j]`) and `row_in_tile`.
    let ghost clip_pre_seq = Seq::new((ndim - 1) as nat, |i: int| clip_arr@[i]);
    let mut pstrides_arr: [usize; 15] = [1usize; 15];
    let mut cur_ps: usize = 1;
    let mut pd: usize = ndim - 1;
    proof {
        let clip_full_1 = clip_pre_seq.push(1usize);
        let full_1 = Seq::new(ndim as nat, |i: int| if i < ndim - 1 { full_shape@[i] } else { full_shape@[ndim - 1] });
        assert(full_1 =~= full_shape@);
        assert forall|i: int| 0 <= i < ndim implies clip_full_1[i] <= full_shape@[i] by {
            if i < ndim - 1 {
                let _ = tc_arr@[i];
                assert(clip_arr@[i] <= full_shape@[i]);
            } else {
                assert(full_shape@[ndim - 1] >= 1);
            }
        };
        lemma_suffix_prod_mono_pointwise(clip_full_1, full_shape@, 0);
        lemma_suffix_prod_scale_last(clip_full_1, 0);
        assert(clip_full_1.subrange(0, ndim - 1) =~= clip_pre_seq);
        assert(shape_suffix_prod(clip_pre_seq, 0) * 1nat == shape_suffix_prod(clip_pre_seq, 0)) by (nonlinear_arith);
        assert(shape_suffix_prod(clip_pre_seq, 0) <= num_elems as nat);
        assert forall|i: int| 0 <= i < clip_pre_seq.len() implies #[trigger] clip_pre_seq[i] >= 1 by {
            assert(i < ndim - 1);
            let _ = tc_arr@[i];
            assert(clip_arr@[i] >= 1);
        };
        lemma_suffix_prod_pos(clip_pre_seq, 0);
    }
    while pd > 0
        invariant
            0 <= pd <= ndim - 1,
            1 <= ndim <= 15,
            clip_pre_seq == Seq::new((ndim - 1) as nat, |i: int| clip_arr@[i]),
            forall|i: int| 0 <= i < ndim - 1 ==> #[trigger] clip_pre_seq[i] >= 1 && clip_pre_seq[i] <= full_shape@[i],
            1nat <= shape_suffix_prod(clip_pre_seq, 0) <= num_elems as nat,
            cur_ps as nat == shape_suffix_prod(clip_pre_seq, pd as int),
            cur_ps <= num_elems,
            forall|i: int| pd <= i < ndim - 1 ==>
                #[trigger] pstrides_arr@[i] as nat == shape_suffix_prod(clip_pre_seq, i + 1),
        decreases pd,
    {
        pd -= 1;
        pstrides_arr[pd] = cur_ps;
        let c_pd = clip_arr[pd];
        proof {
            lemma_suffix_prod_div_by_tail(clip_pre_seq, 0, pd as int);
            assert(shape_suffix_prod(clip_pre_seq, pd as int) == (c_pd as nat) * (cur_ps as nat));
            let q = shape_suffix_prod(clip_pre_seq, 0) / shape_suffix_prod(clip_pre_seq, pd as int);
            assert(q >= 1) by (nonlinear_arith)
                requires
                    shape_suffix_prod(clip_pre_seq, 0) == q * shape_suffix_prod(clip_pre_seq, pd as int),
                    shape_suffix_prod(clip_pre_seq, 0) >= 1,
                    shape_suffix_prod(clip_pre_seq, pd as int) >= 1;
            assert((c_pd as nat) * (cur_ps as nat) <= shape_suffix_prod(clip_pre_seq, 0)) by (nonlinear_arith)
                requires
                    shape_suffix_prod(clip_pre_seq, 0) == q * ((c_pd as nat) * (cur_ps as nat)),
                    q >= 1;
        }
        cur_ps = c_pd * cur_ps;
    }

    let ghost pstrides_seq = Seq::new((ndim - 1) as nat, |i: int| pstrides_arr@[i] as nat);
    let ghost lc_pre_seq = Seq::new((ndim - 1) as nat, |i: int| lc_arr@[i] as nat);
    let mut row_in_tile: usize = 0;
    let mut rd: usize = 0;
    proof {
        assert(pstrides_seq =~= Seq::new((ndim - 1) as nat, |i: int| shape_suffix_prod(clip_pre_seq, i + 1)));
        assert forall|i: int| 0 <= i < clip_pre_seq.len() implies
            #[trigger] clip_pre_seq[i] >= 1 && lc_pre_seq[i] < clip_pre_seq[i]
        by {
            assert(i < ndim - 1);
            let _ = tc_arr@[i];
            assert(clip_arr@[i] >= 1 && lc_arr@[i] < clip_arr@[i]);
        };
        lemma_mixed_radix_decode(lc_pre_seq, clip_pre_seq, 0);
        assert(dot_from(lc_pre_seq, pstrides_seq, 0) < shape_suffix_prod(clip_pre_seq, 0));
        lemma_dot_from_zeros((ndim - 1) as nat, pstrides_seq, 0);
        assert(Seq::new((ndim - 1) as nat, |i: int| if i < 0 { lc_pre_seq[i] } else { 0nat })
            =~= Seq::new((ndim - 1) as nat, |_i: int| 0nat));
    }
    while rd < ndim - 1
        invariant
            0 <= rd <= ndim - 1,
            1 <= ndim <= 15,
            clip_pre_seq.len() == ndim - 1,
            lc_pre_seq.len() == ndim - 1,
            pstrides_seq.len() == ndim - 1,
            lc_pre_seq == Seq::new((ndim - 1) as nat, |i: int| lc_arr@[i] as nat),
            pstrides_seq == Seq::new((ndim - 1) as nat, |i: int| pstrides_arr@[i] as nat),
            pstrides_seq == Seq::new((ndim - 1) as nat, |i: int| shape_suffix_prod(clip_pre_seq, i + 1)),
            forall|i: int| 0 <= i < clip_pre_seq.len() ==> #[trigger] clip_pre_seq[i] >= 1 && lc_pre_seq[i] < clip_pre_seq[i],
            shape_suffix_prod(clip_pre_seq, 0) <= num_elems as nat,
            dot_from(lc_pre_seq, pstrides_seq, 0) < shape_suffix_prod(clip_pre_seq, 0),
            row_in_tile as nat == dot_from(
                Seq::new((ndim - 1) as nat, |i: int| if i < rd { lc_pre_seq[i] } else { 0nat }),
                pstrides_seq,
                0,
            ),
            row_in_tile < num_elems,
        decreases (ndim - 1) - rd,
    {
        let ghost pre_l = Seq::new((ndim - 1) as nat, |i: int| if i < rd { lc_pre_seq[i] } else { 0nat });
        let lv = lc_arr[rd];
        let pv = pstrides_arr[rd];
        proof {
            let post_l = Seq::new((ndim - 1) as nat, |i: int| if i < rd + 1 { lc_pre_seq[i] } else { 0nat });
            assert(post_l =~= pre_l.update(rd as int, lv as nat));
            lemma_dot_from_update(pre_l, pstrides_seq, 0, rd as int, lv as nat);
            assert(pre_l[rd as int] == 0nat);
            assert(0nat * pstrides_seq[rd as int] == 0nat) by (nonlinear_arith);
            assert forall|i: int| 0 <= i < clip_pre_seq.len() implies #[trigger] clip_pre_seq[i] >= 1 && post_l[i] < clip_pre_seq[i] by {};
            lemma_mixed_radix_decode(post_l, clip_pre_seq, 0);
            assert((row_in_tile as nat) + (lv as nat) * (pv as nat) == dot_from(post_l, pstrides_seq, 0));
            assert((lv as nat) * (pv as nat) < num_elems as nat
                && (row_in_tile as nat) + (lv as nat) * (pv as nat) < num_elems as nat)
                by (nonlinear_arith)
                requires
                    (row_in_tile as nat) + (lv as nat) * (pv as nat) == dot_from(post_l, pstrides_seq, 0),
                    dot_from(post_l, pstrides_seq, 0) < shape_suffix_prod(clip_pre_seq, 0),
                    shape_suffix_prod(clip_pre_seq, 0) <= num_elems as nat;
        }
        let step_rit: usize = lv * pv;
        row_in_tile = row_in_tile + step_rit;
        rd += 1;
    }
    let ghost pre_tc_base = Seq::new(ndim as nat, |i: int| if i < ndim - 1 { tc_arr@[i] as nat } else { 0nat });
    proof {
        assert(Seq::new((ndim - 1) as nat, |i: int| if i < ndim - 1 { lc_pre_seq[i] } else { 0nat }) =~= lc_pre_seq);
        assert(row_in_tile as nat == dot_from(lc_pre_seq, pstrides_seq, 0));
    }

    append_row_segments_from_packed(
        buf,
        packed_tiles,
        dtype,
        full_shape,
        grid,
        clamped_sc,
        coord,
        &tc_arr,
        &lc_arr,
        &clip_arr,
        tid_base,
        row_in_tile,
        r,
        num_elems,
        Ghost(tile_raws),
        Ghost(fstrides_nat),
        Ghost(gstrides_nat),
        Ghost(pre_tc_base),
        Ghost(clip_pre_seq),
        Ghost(lc_pre_seq),
        Ghost(pstrides_seq),
    );
}

/// Gather a contiguous row range `[r_start .. r_end)` from `packed_tiles` into a newly allocated `Vec<u8>`.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments)]
fn gather_row_range_from_packed(
    packed_tiles: &[Vec<u8>],
    dtype: Dtype,
    full_shape: &[usize],
    full_strides: &[usize],
    grid: &[usize],
    clamped_sc: &[usize],
    grid_strides: &[usize],
    r_start: usize,
    r_end: usize,
    num_rows: usize,
    num_elems: usize,
    reserve_bytes: usize,
    Ghost(tile_raws): Ghost<Seq<Seq<u64>>>,
) -> (buf: Vec<u8>)
    requires
        1 <= full_shape@.len() <= 15,
        full_strides@.len() == full_shape@.len(),
        grid@.len() == full_shape@.len(),
        clamped_sc@.len() == full_shape@.len(),
        grid_strides@.len() == full_shape@.len(),
        forall|d: int| #![trigger full_shape@[d]] 0 <= d < full_shape@.len() ==> (
            full_shape@[d] >= 1
            && 1 <= clamped_sc@[d] <= full_shape@[d]
            && grid@[d] >= 1
            && grid@[d] as nat == ((full_shape@[d] - 1) as nat) / (clamped_sc@[d] as nat) + 1
            && ((grid@[d] - 1) as nat) * (clamped_sc@[d] as nat) < (full_shape@[d] as nat)
        ),
        forall|d: int| 0 <= d < full_shape@.len() ==>
            #[trigger] full_strides@[d] as nat == shape_suffix_prod(full_shape@, d + 1),
        forall|d: int| 0 <= d < full_shape@.len() ==>
            #[trigger] grid_strides@[d] as nat == shape_suffix_prod(grid@, d + 1),
        num_elems as nat == shape_suffix_prod(full_shape@, 0),
        (num_elems as nat) * (dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        (num_rows as nat) * (full_shape@[full_shape@.len() - 1] as nat) == num_elems as nat,
        r_start <= r_end <= num_rows,
        packed_tiles@.len() as nat == shape_suffix_prod(grid@, 0),
        packed_tiles_prefix_ok_spec(packed_tiles@, tile_raws, full_shape@, grid@, clamped_sc@, dtype),
    ensures
        ({
            let bw = dtype.byte_width_spec() as nat;
            let last = full_shape@[full_shape@.len() - 1] as nat;
            let elems = crate::decoder::global_elems_seq_spec(
                tile_raws, full_shape@, grid@, clamped_sc@, num_elems,
            );
            let spec_out = u64_elems_to_le_bytes_spec(elems, dtype);
            buf@ =~= spec_out.subrange(
                ((r_start as nat) * last * bw) as int,
                ((r_end as nat) * last * bw) as int,
            )
        }),
{
    let ndim = full_shape.len();
    let bw = dtype.byte_width();
    let last = full_shape[ndim - 1];
    let ghost elems = crate::decoder::global_elems_seq_spec(
        tile_raws, full_shape@, grid@, clamped_sc@, num_elems,
    );
    let ghost spec_out = u64_elems_to_le_bytes_spec(elems, dtype);
    let ghost bw_nat = dtype.byte_width_spec() as nat;
    let ghost last_nat = last as nat;
    let ghost fstrides_nat = Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1));

    let mut buf: Vec<u8> = Vec::with_capacity(reserve_bytes);
    proof {
        reveal(u64_elems_to_le_bytes_spec);
        assert(spec_out.len() == (num_elems as nat) * bw_nat);
        assert((r_start as nat) * last_nat <= (r_end as nat) * last_nat
            && (r_end as nat) * last_nat <= (num_rows as nat) * last_nat)
            by (nonlinear_arith)
            requires r_start <= r_end <= num_rows;
        assert(((r_end as nat) * last_nat) * bw_nat <= (num_elems as nat) * bw_nat)
            by (nonlinear_arith)
            requires (r_end as nat) * last_nat <= num_elems as nat, bw_nat >= 1;
    }
    if r_start == r_end {
        proof {
            let p = ((r_start as nat) * last_nat * bw_nat) as int;
            assert(buf@ =~= spec_out.subrange(p, p));
        }
        return buf;
    }

    // Initialize outer coordinates `coord[0..ndim]` at `row_base = r_start * last` (`coord[ndim - 1] == 0`).
    let mut coord: [usize; 15] = [0usize; 15];
    proof {
        assert((r_start as nat) * last_nat < num_elems as nat) by (nonlinear_arith)
            requires r_start < r_end, r_end <= num_rows, (num_rows as nat) * last_nat == num_elems as nat, last_nat >= 1;
    }
    let init_base: usize = r_start * last;
    let mut d_init: usize = 0;
    while d_init < ndim - 1
        invariant
            0 <= d_init <= ndim - 1,
            1 <= ndim <= 15,
            ndim == full_shape@.len(),
            full_strides@.len() == ndim,
            init_base as nat == (r_start as nat) * last_nat,
            forall|i: int| 0 <= i < ndim ==> #[trigger] full_shape@[i] >= 1,
            forall|i: int| 0 <= i < ndim ==> #[trigger] full_strides@[i] as nat == shape_suffix_prod(full_shape@, i + 1),
            forall|i: int| 0 <= i < d_init ==> (
                #[trigger] coord@[i] < full_shape@[i]
                && coord@[i] as nat == coord_at(init_base as nat, full_shape@, i)
            ),
            coord@[ndim - 1] == 0,
        decreases (ndim - 1) - d_init,
    {
        let fs = full_strides[d_init];
        let fd = full_shape[d_init];
        proof {
            lemma_suffix_prod_pos(full_shape@, d_init as int + 1);
            assert(fs >= 1);
        }
        coord[d_init] = (init_base / fs) % fd;
        d_init += 1;
    }
    proof {
        lemma_coord_at_row_col(full_shape@, fstrides_nat, r_start as nat, 0nat);
        assert(coord_at(init_base as nat, full_shape@, ndim - 1) == 0nat);
        assert(((r_start as nat) * last_nat * bw_nat) == ((r_start as nat) * last_nat) * bw_nat
            && ((r_start as nat) * last_nat) * bw_nat <= (num_elems as nat) * bw_nat)
            by (nonlinear_arith)
            requires (r_start as nat) * last_nat <= num_elems as nat, bw_nat >= 1;
        let p_init = ((r_start as nat) * last_nat * bw_nat) as int;
        assert(buf@ =~= spec_out.subrange(p_init, p_init));
    }

    let mut r: usize = r_start;
    while r < r_end
        invariant
            r_start <= r <= r_end,
            r_end <= num_rows,
            1 <= ndim <= 15,
            ndim == full_shape@.len(),
            full_strides@.len() == ndim,
            grid@.len() == ndim,
            clamped_sc@.len() == ndim,
            grid_strides@.len() == ndim,
            last == full_shape@[ndim - 1],
            last_nat == last as nat,
            bw_nat == dtype.byte_width_spec() as nat,
            (num_rows as nat) * last_nat == num_elems as nat,
            num_elems as nat == shape_suffix_prod(full_shape@, 0),
            (num_elems as nat) * bw_nat <= isize::MAX as nat,
            fstrides_nat == Seq::new(ndim as nat, |i: int| shape_suffix_prod(full_shape@, i + 1)),
            forall|i: int| #![trigger full_shape@[i]] 0 <= i < ndim ==> (
                full_shape@[i] >= 1
                && 1 <= clamped_sc@[i] <= full_shape@[i]
                && grid@[i] >= 1
                && grid@[i] as nat == ((full_shape@[i] - 1) as nat) / (clamped_sc@[i] as nat) + 1
                && ((grid@[i] - 1) as nat) * (clamped_sc@[i] as nat) < (full_shape@[i] as nat)
            ),
            forall|i: int| 0 <= i < ndim ==> #[trigger] grid_strides@[i] as nat == shape_suffix_prod(grid@, i + 1),
            packed_tiles@.len() as nat == shape_suffix_prod(grid@, 0),
            packed_tiles_prefix_ok_spec(packed_tiles@, tile_raws, full_shape@, grid@, clamped_sc@, dtype),
            elems == crate::decoder::global_elems_seq_spec(tile_raws, full_shape@, grid@, clamped_sc@, num_elems),
            spec_out == u64_elems_to_le_bytes_spec(elems, dtype),
            spec_out.len() == (num_elems as nat) * bw_nat,
            r < r_end ==> (
                coord@[ndim - 1] == 0
                && forall|i: int| 0 <= i < ndim ==> (
                    #[trigger] coord@[i] < full_shape@[i]
                    && coord@[i] as nat == coord_at((r as nat) * last_nat, full_shape@, i)
                )
            ),
            buf@ =~= spec_out.subrange(
                ((r_start as nat) * last_nat * bw_nat) as int,
                ((r as nat) * last_nat * bw_nat) as int,
            ),
        decreases r_end - r,
    {
        proof {
            assert(((r as nat) + 1) * last_nat <= (r_end as nat) * last_nat
                && (r_end as nat) * last_nat <= (num_rows as nat) * last_nat)
                by (nonlinear_arith)
                requires r < r_end, r_end <= num_rows;
        }
        let ghost pre_buf = buf@;
        append_row_from_packed_tiles(
            &mut buf,
            packed_tiles,
            dtype,
            full_shape,
            grid,
            clamped_sc,
            grid_strides,
            &coord,
            r,
            num_elems,
            Ghost(tile_raws),
        );
        proof {
            let p0 = ((r_start as nat) * last_nat * bw_nat) as int;
            let p1 = ((r as nat) * last_nat * bw_nat) as int;
            let p2 = (((r as nat) + 1) * last_nat * bw_nat) as int;
            let slen = spec_out.len() as int;
            assert(0 <= p0 && p0 <= p1 && p1 <= p2 && p2 <= slen) by (nonlinear_arith)
                requires
                    p0 == ((r_start as nat) * last_nat * bw_nat) as int,
                    p1 == ((r as nat) * last_nat * bw_nat) as int,
                    p2 == (((r as nat) + 1) * last_nat * bw_nat) as int,
                    r_start <= r,
                    ((r as nat) + 1) * last_nat <= num_elems as nat,
                    slen == ((num_elems as nat) * bw_nat) as int,
                    bw_nat >= 1;
            assert(pre_buf =~= spec_out.subrange(p0, p1));
            assert(buf@ =~= spec_out.subrange(p0, p1) + spec_out.subrange(p1, p2));
            assert(spec_out.subrange(p0, p1) + spec_out.subrange(p1, p2) =~= spec_out.subrange(p0, p2));
        }

        if r + 1 < r_end {
            // Step outer coordinate odometer `0..ndim-1` (`ndim >= 2` since `r + 1 < r_end <= num_rows` implies `num_rows >= 2`).
            proof {
                if ndim == 1 {
                    assert(shape_suffix_prod(full_shape@, 1) == 1nat);
                    assert(num_elems as nat == last_nat * 1nat);
                    assert(num_rows == 1) by (nonlinear_arith)
                        requires (num_rows as nat) * last_nat == last_nat * 1nat, last_nat >= 1;
                    assert(false);
                }
                assert(ndim >= 2);
                assert(((r as nat) + 1) * last_nat < num_elems as nat) by (nonlinear_arith)
                    requires r + 1 < r_end, r_end <= num_rows, (num_rows as nat) * last_nat == num_elems as nat, last_nat >= 1;
            }
            let ghost prev_c = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
            let mut sd: usize = ndim - 1;
            let mut stepped: bool = false;
            while sd > 0 && !stepped
                invariant
                    0 <= sd <= ndim - 1,
                    2 <= ndim <= 15,
                    ndim == full_shape@.len(),
                    last_nat == full_shape@[ndim - 1] as nat,
                    fstrides_nat.len() == ndim,
                    coord@[ndim - 1] == 0,
                    prev_c.len() == ndim,
                    forall|i: int| #![auto] 0 <= i < ndim ==> full_shape@[i] >= 1 && prev_c[i] < full_shape@[i],
                    forall|i: int| 0 <= i < ndim ==> #[trigger] full_shape@[i] >= 1,
                    forall|i: int| #![auto] 0 <= i < ndim ==> prev_c[i] == coord_at((r as nat) * (full_shape@[ndim - 1] as nat), full_shape@, i),
                    prev_c[ndim - 1] == 0nat,
                    ((r as nat) + 1) * last_nat < shape_suffix_prod(full_shape@, 0),
                    !stepped ==> (
                        (forall|i: int| 0 <= i < sd ==> #[trigger] coord@[i] as nat == prev_c[i])
                        && (forall|i: int| sd <= i < ndim - 1 ==> #[trigger] coord@[i] == 0usize)
                        && (forall|i: int| sd <= i < ndim - 1 ==> #[trigger] prev_c[i] == (full_shape@[i] - 1) as nat)
                    ),
                    stepped ==> (
                        forall|i: int| 0 <= i < ndim ==> (
                            #[trigger] coord@[i] < full_shape@[i]
                            && coord@[i] as nat == coord_at(((r as nat) + 1) * last_nat, full_shape@, i)
                        )
                    ),
                decreases sd + (if stepped { 0usize } else { 1usize }),
            {
                sd -= 1;
                if coord[sd] < full_shape[sd] - 1 {
                    let ghost before_step = coord@;
                    coord[sd] = coord[sd] + 1;
                    stepped = true;
                    proof {
                        lemma_odometer_next_row(prev_c, full_shape@, fstrides_nat, r as nat, sd as int);
                        let next_c = Seq::new(ndim as nat, |i: int|
                            if i < sd as int { prev_c[i] } else if i == sd as int { prev_c[sd as int] + 1 } else { 0nat });
                        assert forall|i: int| 0 <= i < ndim implies
                            #[trigger] coord@[i] < full_shape@[i]
                            && coord@[i] as nat == coord_at(((r as nat) + 1) * last_nat, full_shape@, i)
                        by {
                            if i < sd as int {
                                assert(before_step[i] as nat == prev_c[i]);
                                assert(coord@[i] == before_step[i]);
                            } else if i == sd as int {
                                assert(before_step[sd as int] as nat == prev_c[sd as int]);
                            } else if i < ndim - 1 {
                                assert(before_step[i] == 0usize);
                                assert(coord@[i] == before_step[i]);
                            } else {
                                assert(before_step[ndim - 1] == 0usize);
                                assert(coord@[ndim - 1] == 0usize);
                            }
                            assert(coord@[i] as nat == next_c[i]);
                        };
                    }
                } else {
                    proof {
                        assert(prev_c[sd as int] == (full_shape@[sd as int] - 1) as nat);
                    }
                    coord[sd] = 0;
                }
            }
            if !stepped {
                proof {
                    let end_idx: nat = ((r as nat) * last_nat + last_nat - 1) as nat;
                    let tot_sp: nat = shape_suffix_prod(full_shape@, 0);
                    assert(end_idx < tot_sp) by (nonlinear_arith)
                        requires
                            end_idx == (r as nat) * last_nat + last_nat - 1,
                            last_nat >= 1,
                            ((r as nat) + 1) * last_nat < tot_sp;
                    lemma_coord_at_row_col(full_shape@, fstrides_nat, r as nat, (last - 1) as nat);
                    let end_c = Seq::new(ndim as nat, |i: int| coord_at(end_idx, full_shape@, i));
                    assert forall|i: int| 0 <= i < ndim implies end_c[i] == (full_shape@[i] - 1) as nat by {
                        if i < ndim - 1 {
                            assert(end_c[i] == prev_c[i]);
                        }
                    };
                    lemma_odometer_tail_max(end_c, full_shape@, 0);
                    lemma_mixed_radix_reconstruct(end_idx, full_shape@, 0);
                    vstd::arithmetic::div_mod::lemma_small_mod(end_idx, tot_sp);
                    assert(end_idx + 1 == tot_sp);
                    assert(end_idx + 1 == ((r as nat) + 1) * last_nat) by (nonlinear_arith)
                        requires end_idx == (r as nat) * last_nat + last_nat - 1, last_nat >= 1;
                    assert(false);
                }
            }
        }
        r += 1;
    }
    buf
}

#[inline]
fn sat_mul_usize_tp(a: usize, b: usize) -> usize {
    match a.checked_mul(b) {
        Some(p) => p,
        None => usize::MAX,
    }
}

proof fn lemma_suffix_prod_all_ones(s: Seq<usize>, start: int)
    requires
        0 <= start <= s.len(),
        forall|d: int| start <= d < s.len() ==> #[trigger] s[d] == 1usize,
    ensures
        shape_suffix_prod(s, start) == 1nat,
    decreases s.len() - start,
{
    if start < s.len() {
        lemma_suffix_prod_all_ones(s, start + 1);
        assert(s[start] == 1usize);
        assert(shape_suffix_prod(s, start) == 1nat * 1nat);
    }
}

proof fn lemma_suffix_prod_eq_from(a: Seq<usize>, b: Seq<usize>, start: int)
    requires
        a.len() == b.len(),
        0 <= start <= a.len(),
        forall|d: int| start <= d < a.len() ==> #[trigger] a[d] == b[d],
    ensures
        shape_suffix_prod(a, start) == shape_suffix_prod(b, start),
    decreases a.len() - start,
{
    if start < a.len() {
        lemma_suffix_prod_eq_from(a, b, start + 1);
        assert(a[start] == b[start]);
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments)]
proof fn lemma_axis0_tile_seg_matches(
    tile_raws: Seq<Seq<u64>>,
    elems: Seq<u64>,
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    tile_orig: Seq<usize>,
    tile_clip: Seq<usize>,
    t: nat,
    orig0: nat,
    clip0: nat,
    stride0: nat,
    num_elems: usize,
)
    requires
        1 <= full_shape.len() <= 15,
        grid.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        tile_orig == grid_tile_origin_spec(grid, clamped_sc, t),
        tile_clip == grid_tile_clipped_spec(full_shape, grid, clamped_sc, t),
        forall|d: int| #![trigger full_shape[d]] 0 <= d < full_shape.len() ==> (
            full_shape[d] >= 1
            && 1 <= clamped_sc[d] <= full_shape[d]
            && grid[d] >= 1
            && grid[d] as nat == ((full_shape[d] - 1) as nat) / (clamped_sc[d] as nat) + 1
            && ((grid[d] - 1) as nat) * (clamped_sc[d] as nat) < (full_shape[d] as nat)
        ),
        forall|d: int| 1 <= d < full_shape.len() ==> #[trigger] tile_orig[d] == 0usize,
        forall|d: int| 1 <= d < full_shape.len() ==> #[trigger] tile_clip[d] == full_shape[d],
        tile_orig[0] as nat == orig0,
        tile_clip[0] as nat == clip0,
        clip0 >= 1,
        stride0 >= 1,
        stride0 == shape_suffix_prod(full_shape, 1),
        orig0 + clip0 <= full_shape[0] as nat,
        (orig0 + clip0) * stride0 <= num_elems as nat,
        num_elems as nat == shape_suffix_prod(full_shape, 0),
        shape_suffix_prod(tile_clip, 0) == clip0 * stride0,
        t < shape_suffix_prod(grid, 0),
        t < tile_raws.len(),
        tile_raws[t as int].len() == clip0 * stride0,
        elems == crate::decoder::global_elems_seq_spec(tile_raws, full_shape, grid, clamped_sc, num_elems),
    ensures
        forall|u: nat| u < clip0 * stride0 ==>
            #[trigger] elems[(orig0 * stride0 + u) as int] == tile_raws[t as int][u as int],
{
    let ndim = full_shape.len() as int;
    let f0 = full_shape[0] as nat;
    let g_start = orig0 * stride0;
    let seg_len = clip0 * stride0;
    assert forall|u: nat| u < seg_len implies
        #[trigger] elems[(g_start + u) as int] == tile_raws[t as int][u as int]
    by {
        let g: nat = g_start + u;
        assert(g < num_elems as nat) by (nonlinear_arith)
            requires
                g == g_start + u,
                g_start == orig0 * stride0,
                u < seg_len,
                seg_len == clip0 * stride0,
                (orig0 + clip0) * stride0 <= num_elems as nat;
        let q0: nat = u / stride0;
        let r0: nat = u % stride0;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(u as int, stride0 as int);
        assert(q0 < clip0 && r0 < stride0) by (nonlinear_arith)
            requires
                u < clip0 * stride0,
                stride0 >= 1,
                u as int == (stride0 as int) * (q0 as int) + (r0 as int),
                r0 == u % stride0;
        assert(g as int == (stride0 as int) * ((orig0 as int) + (q0 as int)) + (r0 as int))
            by (nonlinear_arith)
            requires
                g == orig0 * stride0 + u,
                u as int == (stride0 as int) * (q0 as int) + (r0 as int);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            g as int,
            stride0 as int,
            (orig0 as int) + (q0 as int),
            r0 as int,
        );
        assert(g / stride0 == orig0 + q0);
        assert(g % stride0 == r0);
        vstd::arithmetic::div_mod::lemma_small_mod(orig0 + q0, f0);
        assert(coord_at(g, full_shape, 0) == orig0 + q0);
        assert(shape_suffix_prod(tile_clip, 1) == stride0) by {
            lemma_suffix_prod_eq_from(tile_clip, full_shape, 1);
        };
        assert(u / stride0 == q0);
        vstd::arithmetic::div_mod::lemma_small_mod(q0, clip0);
        assert(coord_at(u, tile_clip, 0) == q0);
        assert forall|d: int| 0 <= d < ndim implies #[trigger] full_shape[d] >= 1 && tile_clip[d] >= 1 by {
            if d >= 1 {
                assert(tile_clip[d] == full_shape[d]);
            }
        };
        assert forall|d: int| 1 <= d < ndim implies
            coord_at(g, full_shape, d) == coord_at(u, tile_clip, d)
            && coord_at(u, tile_clip, d) < tile_clip[d] as nat
        by {
            lemma_coord_at_mod_suffix(full_shape, 0, d, g);
            lemma_coord_at_mod_suffix(tile_clip, 0, d, u);
            assert(g % shape_suffix_prod(full_shape, 1) == r0);
            assert(u % shape_suffix_prod(tile_clip, 1) == r0);
            lemma_suffix_prod_eq_from(tile_clip, full_shape, d + 1);
            lemma_suffix_prod_pos(tile_clip, d + 1);
            assert(tile_clip[d] == full_shape[d]);
        };
        assert(in_tile_box(full_shape, tile_orig, tile_clip, g)) by {
            reveal(in_tile_box);
            assert forall|d: int| 0 <= d < ndim implies
                (tile_orig[d] as nat) <= #[trigger] coord_at(g, full_shape, d)
                && coord_at(g, full_shape, d) < (tile_orig[d] as nat) + (tile_clip[d] as nat)
            by {
                if d == 0 {
                    assert(coord_at(g, full_shape, 0) == orig0 + q0);
                } else {
                    assert(tile_orig[d] == 0usize);
                    assert(coord_at(g, full_shape, d) == coord_at(u, tile_clip, d));
                }
            };
        };
        lemma_elem_in_tile_iff_id_eq(full_shape, grid, clamped_sc, g, t);
        reveal(tile_local_idx_spec);
        let lc_g = Seq::new(ndim as nat, |d: int| (coord_at(g, full_shape, d) - (tile_orig[d] as nat)) as nat);
        let u_c = Seq::new(ndim as nat, |d: int| coord_at(u, tile_clip, d));
        assert forall|d: int| 0 <= d < ndim implies lc_g[d] == u_c[d] by {
            if d == 0 {
                assert(coord_at(g, full_shape, 0) == orig0 + q0);
            } else {
                assert(tile_orig[d] == 0usize);
                assert(coord_at(g, full_shape, d) == coord_at(u, tile_clip, d));
            }
        };
        assert(lc_g =~= u_c);
        lemma_mixed_radix_reconstruct(u, tile_clip, 0);
        vstd::arithmetic::div_mod::lemma_small_mod(u, shape_suffix_prod(tile_clip, 0));
        assert(tile_local_idx_spec(full_shape, tile_orig, tile_clip, g) == u);
        reveal(crate::decoder::global_elem_from_tiles_spec);
    };
}

/// Fast whole-tile concatenation when `grid[1..ndim]` are all `1` (`clamped_sc[1..ndim] == full_shape[1..ndim]`):
/// every tile `t in 0..grid[0]` is already a contiguous slice of `out` (`num_tiles` `memcpy`s total,
/// zero row iteration, zero `make_u8_zeros`, zero extra thread spawn).
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments)]
fn concat_axis0_packed_tiles(
    packed_tiles: &[Vec<u8>],
    dtype: Dtype,
    full_shape: &[usize],
    full_strides: &[usize],
    grid: &[usize],
    clamped_sc: &[usize],
    num_elems: usize,
    Ghost(tile_raws): Ghost<Seq<Seq<u64>>>,
) -> (out: Vec<u8>)
    requires
        1 <= full_shape@.len() <= 15,
        full_strides@.len() == full_shape@.len(),
        grid@.len() == full_shape@.len(),
        clamped_sc@.len() == full_shape@.len(),
        forall|d: int| #![trigger full_shape@[d]] 0 <= d < full_shape@.len() ==> (
            full_shape@[d] >= 1
            && 1 <= clamped_sc@[d] <= full_shape@[d]
            && grid@[d] >= 1
            && grid@[d] as nat == ((full_shape@[d] - 1) as nat) / (clamped_sc@[d] as nat) + 1
            && ((grid@[d] - 1) as nat) * (clamped_sc@[d] as nat) < (full_shape@[d] as nat)
        ),
        forall|d: int| 1 <= d < full_shape@.len() ==> #[trigger] grid@[d] == 1usize,
        forall|d: int| 0 <= d < full_shape@.len() ==>
            #[trigger] full_strides@[d] as nat == shape_suffix_prod(full_shape@, d + 1),
        num_elems > 0,
        num_elems as nat == shape_suffix_prod(full_shape@, 0),
        (num_elems as nat) * (dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        packed_tiles@.len() as nat == shape_suffix_prod(grid@, 0),
        packed_tiles_prefix_ok_spec(packed_tiles@, tile_raws, full_shape@, grid@, clamped_sc@, dtype),
    ensures
        out@.len() == num_elems * dtype.byte_width_spec(),
        out@ =~= u64_elems_to_le_bytes_spec(
            crate::decoder::global_elems_seq_spec(
                tile_raws, full_shape@, grid@, clamped_sc@, num_elems,
            ),
            dtype,
        ),
{
    let ndim = full_shape.len();
    let bw = dtype.byte_width();
    let total_bytes = num_elems * bw;
    let g0 = grid[0];
    let s0 = clamped_sc[0];
    let f0 = full_shape[0];
    let stride0 = full_strides[0];
    let ghost elems = crate::decoder::global_elems_seq_spec(
        tile_raws, full_shape@, grid@, clamped_sc@, num_elems,
    );
    let ghost spec_out = u64_elems_to_le_bytes_spec(elems, dtype);
    let ghost bw_nat = dtype.byte_width_spec() as nat;

    proof {
        reveal(u64_elems_to_le_bytes_spec);
        assert(spec_out.len() == (num_elems as nat) * bw_nat);
        lemma_suffix_prod_all_ones(grid@, 1);
        assert(shape_suffix_prod(grid@, 0) == (g0 as nat) * 1nat);
        assert((g0 as nat) * 1nat == g0 as nat) by (nonlinear_arith);
        assert(packed_tiles@.len() == g0);
        assert(0nat * (s0 as nat) * (stride0 as nat) == 0nat) by (nonlinear_arith);
        assert(0nat * bw_nat == 0nat) by (nonlinear_arith);
        assert forall|d: int| 1 <= d < ndim implies #[trigger] clamped_sc@[d] == full_shape@[d] by {
            let fd = full_shape@[d];
            let sd = clamped_sc@[d];
            assert(grid@[d] == 1usize);
            assert(((fd - 1) as nat) / (sd as nat) == 0nat);
            if sd < fd {
                assert((fd - 1) as nat >= sd as nat);
                let qd = ((fd - 1) as nat) / (sd as nat);
                let rd = ((fd - 1) as nat) % (sd as nat);
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod((fd - 1) as int, sd as int);
                assert(qd >= 1) by (nonlinear_arith)
                    requires
                        (fd - 1) as nat >= sd as nat,
                        sd >= 1,
                        (fd - 1) as int == (sd as int) * (qd as int) + (rd as int),
                        rd < sd;
                assert(false);
            }
        };
    }

    let mut out: Vec<u8> = Vec::with_capacity(total_bytes);
    proof {
        assert(out@ =~= spec_out.subrange(0, 0));
    }
    let mut t: usize = 0;
    let mut elem_off: usize = 0;
    while t < g0
        invariant
            0 <= t <= g0,
            g0 == grid@[0],
            g0 == packed_tiles@.len(),
            s0 == clamped_sc@[0],
            f0 == full_shape@[0],
            stride0 as nat == shape_suffix_prod(full_shape@, 1),
            1 <= ndim <= 15,
            ndim == full_shape@.len(),
            grid@.len() == ndim,
            clamped_sc@.len() == ndim,
            bw_nat == dtype.byte_width_spec() as nat,
            num_elems as nat == shape_suffix_prod(full_shape@, 0),
            (num_elems as nat) * bw_nat <= isize::MAX as nat,
            shape_suffix_prod(grid@, 0) == g0 as nat,
            shape_suffix_prod(grid@, 1) == 1nat,
            forall|d: int| #![trigger full_shape@[d]] 0 <= d < ndim ==> (
                full_shape@[d] >= 1
                && 1 <= clamped_sc@[d] <= full_shape@[d]
                && grid@[d] >= 1
                && grid@[d] as nat == ((full_shape@[d] - 1) as nat) / (clamped_sc@[d] as nat) + 1
                && ((grid@[d] - 1) as nat) * (clamped_sc@[d] as nat) < (full_shape@[d] as nat)
            ),
            forall|d: int| 1 <= d < ndim ==> #[trigger] grid@[d] == 1usize && clamped_sc@[d] == full_shape@[d],
            packed_tiles_prefix_ok_spec(packed_tiles@, tile_raws, full_shape@, grid@, clamped_sc@, dtype),
            elems == crate::decoder::global_elems_seq_spec(tile_raws, full_shape@, grid@, clamped_sc@, num_elems),
            spec_out == u64_elems_to_le_bytes_spec(elems, dtype),
            spec_out.len() == (num_elems as nat) * bw_nat,
            t < g0 ==> elem_off as nat == (t as nat) * (s0 as nat) * (stride0 as nat),
            t == g0 ==> elem_off == num_elems,
            elem_off <= num_elems,
            out@ =~= spec_out.subrange(0, ((elem_off as nat) * bw_nat) as int),
        decreases g0 - t,
    {
        proof {
            let _ = full_shape@[0];
            assert((t as nat) * (s0 as nat) <= ((g0 - 1) as nat) * (s0 as nat))
                by (nonlinear_arith)
                requires t < g0, g0 >= 1;
            assert(((g0 - 1) as nat) * (s0 as nat) < f0 as nat);
        }
        let orig0: usize = t * s0;
        let rem0: usize = f0 - orig0;
        let clip0: usize = if rem0 < s0 { rem0 } else { s0 };
        let ghost tile_orig = grid_tile_origin_spec(grid@, clamped_sc@, t as nat);
        let ghost tile_clip = grid_tile_clipped_spec(full_shape@, grid@, clamped_sc@, t as nat);
        proof {
            lemma_packed_tiles_at(packed_tiles@, tile_raws, full_shape@, grid@, clamped_sc@, dtype, t as int);
            assert forall|d: int| 0 <= d < ndim implies #[trigger] grid@[d] >= 1 by {
                let _ = full_shape@[d];
            };
            vstd::arithmetic::div_mod::lemma_small_mod(t as nat, g0 as nat);
            assert((t as nat) / 1nat == t as nat);
            assert(coord_at(t as nat, grid@, 0) == t as nat);
            assert forall|d: int| 1 <= d < ndim implies coord_at(t as nat, grid@, d) == 0nat by {
                lemma_suffix_prod_pos(grid@, d + 1);
                assert(grid@[d] == 1usize);
                assert(((t as nat) / shape_suffix_prod(grid@, d + 1)) % 1nat == 0nat);
            };
            assert(tile_orig[0] == orig0);
            assert(tile_clip[0] == clip0);
            assert forall|d: int| 1 <= d < ndim implies
                tile_orig[d] == 0usize && tile_clip[d] == full_shape@[d]
            by {
                assert(coord_at(t as nat, grid@, d) == 0nat);
                assert(0nat * (clamped_sc@[d] as nat) == 0nat) by (nonlinear_arith);
                assert(clamped_sc@[d] == full_shape@[d]);
            };
            assert(tile_clip.subrange(1, ndim as int) =~= full_shape@.subrange(1, ndim as int));
            lemma_suffix_prod_eq_from(tile_clip, full_shape@, 1);
            assert(shape_suffix_prod(tile_clip, 0) == (clip0 as nat) * (stride0 as nat));
            assert(tile_raws[t as int].len() == (clip0 as nat) * (stride0 as nat));
            assert((orig0 as nat) + (clip0 as nat) <= f0 as nat);
            assert(((orig0 as nat) + (clip0 as nat)) * (stride0 as nat) <= (f0 as nat) * (stride0 as nat))
                by (nonlinear_arith)
                requires (orig0 as nat) + (clip0 as nat) <= f0 as nat;
            assert((elem_off as nat) + (clip0 as nat) * (stride0 as nat)
                == ((orig0 as nat) + (clip0 as nat)) * (stride0 as nat))
                by (nonlinear_arith)
                requires elem_off as nat == (orig0 as nat) * (stride0 as nat);
            assert((f0 as nat) * (stride0 as nat) == num_elems as nat);
        }
        let tile_elems: usize = clip0 * stride0;
        let ghost pre_out = out@;
        out.extend_from_slice(packed_tiles[t].as_slice());
        proof {
            lemma_suffix_prod_pos(full_shape@, 1);
            let g_start: nat = elem_off as nat;
            let seg_len: nat = tile_elems as nat;
            assert(g_start == (orig0 as nat) * (stride0 as nat));
            lemma_axis0_tile_seg_matches(
                tile_raws,
                elems,
                full_shape@,
                grid@,
                clamped_sc@,
                tile_orig,
                tile_clip,
                t as nat,
                orig0 as nat,
                clip0 as nat,
                stride0 as nat,
                num_elems,
            );
            lemma_packed_segment_eq_subrange(
                tile_raws[t as int],
                elems,
                dtype,
                0nat,
                g_start,
                seg_len,
            );
            reveal(u64_elems_to_le_bytes_spec);
            assert(0nat * bw_nat == 0nat) by (nonlinear_arith);
            assert(packed_tiles@[t as int]@.subrange(0, (seg_len * bw_nat) as int) =~= packed_tiles@[t as int]@);
            let p1 = (g_start * bw_nat) as int;
            let p2 = ((g_start + seg_len) * bw_nat) as int;
            let slen = spec_out.len() as int;
            assert(0 <= p1 && p1 <= p2 && p2 <= slen) by (nonlinear_arith)
                requires
                    p1 == (g_start * bw_nat) as int,
                    p2 == ((g_start + seg_len) * bw_nat) as int,
                    g_start + seg_len <= num_elems as nat,
                    slen == ((num_elems as nat) * bw_nat) as int,
                    bw_nat >= 1;
            assert(pre_out =~= spec_out.subrange(0, p1));
            assert(packed_tiles@[t as int]@ =~= spec_out.subrange(p1, p2));
            assert(spec_out.subrange(0, p1) + spec_out.subrange(p1, p2) =~= spec_out.subrange(0, p2));
            if t + 1 < g0 {
                assert(((t as nat) + 1) * (s0 as nat) <= ((g0 - 1) as nat) * (s0 as nat))
                    by (nonlinear_arith)
                    requires t + 1 <= g0 - 1;
                assert(((g0 - 1) as nat) * (s0 as nat) < f0 as nat);
                assert(rem0 >= s0) by (nonlinear_arith)
                    requires orig0 == t * s0, ((t as nat) + 1) * (s0 as nat) < f0 as nat, rem0 == f0 - orig0;
                assert(clip0 == s0);
                assert((elem_off as nat) + (s0 as nat) * (stride0 as nat)
                    == ((t as nat) + 1) * (s0 as nat) * (stride0 as nat))
                    by (nonlinear_arith)
                    requires elem_off as nat == (t as nat) * (s0 as nat) * (stride0 as nat);
            } else {
                assert(t + 1 == g0);
                assert((g0 as nat) * (s0 as nat) >= f0 as nat) by (nonlinear_arith)
                    requires s0 >= 1, f0 >= 1, g0 as nat == ((f0 - 1) as nat) / (s0 as nat) + 1;
                assert(rem0 <= s0) by (nonlinear_arith)
                    requires orig0 == (g0 - 1) * s0, (g0 as nat) * (s0 as nat) >= f0 as nat, rem0 == f0 - orig0;
                assert(clip0 == rem0);
                assert((elem_off as nat) + (rem0 as nat) * (stride0 as nat) == num_elems as nat)
                    by (nonlinear_arith)
                    requires
                        elem_off as nat == (orig0 as nat) * (stride0 as nat),
                        orig0 + rem0 == f0,
                        (f0 as nat) * (stride0 as nat) == num_elems as nat;
            }
        }
        elem_off = elem_off + tile_elems;
        t += 1;
    }
    proof {
        reveal(u64_elems_to_le_bytes_spec);
        assert(spec_out.subrange(0, spec_out.len() as int) =~= spec_out);
    }
    out
}

/// Assemble `out: Vec<u8>` (`num_elems * bw` bytes) from decoded, byte-packed tiles in parallel
/// across `eff_threads` contiguous row-chunks — with **zero upfront `make_u8_zeros(total_bytes)`**
/// and **zero single-thread scatter bottleneck**.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_packed_tiles_parallel(
    packed_tiles: &[Vec<u8>],
    dtype: Dtype,
    full_shape: &[usize],
    full_strides: &[usize],
    grid: &[usize],
    clamped_sc: &[usize],
    num_elems: usize,
    eff_threads: usize,
    Ghost(tile_raws): Ghost<Seq<Seq<u64>>>,
) -> (out: Vec<u8>)
    requires
        1 <= full_shape@.len() <= 15,
        full_strides@.len() == full_shape@.len(),
        grid@.len() == full_shape@.len(),
        clamped_sc@.len() == full_shape@.len(),
        forall|d: int| #![trigger full_shape@[d]] 0 <= d < full_shape@.len() ==> (
            full_shape@[d] >= 1
            && 1 <= clamped_sc@[d] <= full_shape@[d]
            && grid@[d] >= 1
            && grid@[d] as nat == ((full_shape@[d] - 1) as nat) / (clamped_sc@[d] as nat) + 1
            && ((grid@[d] - 1) as nat) * (clamped_sc@[d] as nat) < (full_shape@[d] as nat)
        ),
        forall|d: int| 0 <= d < full_shape@.len() ==>
            #[trigger] full_strides@[d] as nat == shape_suffix_prod(full_shape@, d + 1),
        num_elems > 0,
        num_elems as nat == shape_suffix_prod(full_shape@, 0),
        (num_elems as nat) * (dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        packed_tiles@.len() as nat == shape_suffix_prod(grid@, 0),
        packed_tiles_prefix_ok_spec(packed_tiles@, tile_raws, full_shape@, grid@, clamped_sc@, dtype),
    ensures
        out@.len() == num_elems * dtype.byte_width_spec(),
        out@ =~= u64_elems_to_le_bytes_spec(
            crate::decoder::global_elems_seq_spec(
                tile_raws, full_shape@, grid@, clamped_sc@, num_elems,
            ),
            dtype,
        ),
{
    let ndim = full_shape.len();
    let n_tiles_exec = packed_tiles.len();
    let bw = dtype.byte_width();
    let total_bytes = num_elems * bw;
    let last = full_shape[ndim - 1];
    let ghost elems = crate::decoder::global_elems_seq_spec(
        tile_raws, full_shape@, grid@, clamped_sc@, num_elems,
    );
    let ghost spec_out = u64_elems_to_le_bytes_spec(elems, dtype);
    let ghost bw_nat = dtype.byte_width_spec() as nat;
    let ghost last_nat = last as nat;

    proof {
        reveal(u64_elems_to_le_bytes_spec);
        assert(spec_out.len() == (num_elems as nat) * bw_nat);
        lemma_suffix_prod_scale_last(full_shape@, 0);
        let pre = full_shape@.subrange(0, ndim - 1);
        let nr_nat = shape_suffix_prod(pre, 0);
        assert(num_elems as nat == nr_nat * last_nat);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            num_elems as int,
            last as int,
            nr_nat as int,
            0,
        );
        lemma_suffix_prod_pos(pre, 0);
        assert((num_elems / last) as nat == nr_nat && nr_nat >= 1);
        assert forall|d: int| 0 <= d < ndim implies #[trigger] grid@[d] >= 1 by {
            let _ = full_shape@[d];
        };
        lemma_suffix_prod_pos(grid@, 0);
        assert(n_tiles_exec >= 1);
        assert(shape_suffix_prod(grid@, 0) == n_tiles_exec as nat);
    }
    let num_rows: usize = num_elems / last;

    let mut all_tail_grid_one: bool = true;
    let mut gdi: usize = 1;
    while gdi < ndim
        invariant
            1 <= gdi <= ndim,
            ndim == grid@.len(),
            all_tail_grid_one ==> (forall|d: int| 1 <= d < gdi ==> #[trigger] grid@[d] == 1usize),
        decreases ndim - gdi,
    {
        if grid[gdi] != 1 {
            all_tail_grid_one = false;
        }
        gdi += 1;
    }
    if all_tail_grid_one {
        return concat_axis0_packed_tiles(
            packed_tiles,
            dtype,
            full_shape,
            full_strides,
            grid,
            clamped_sc,
            num_elems,
            Ghost(tile_raws),
        );
    }

    let grid_strides = crate::order::compute_strides_checked(grid).unwrap();
    let num_segs: usize = sat_mul_usize_tp(num_rows, grid[ndim - 1]);
    let want_asm: usize = if num_segs < 131_072 {
        1
    } else {
        num_segs / 32_768
    };
    let asm_threads: usize = if eff_threads == 0 {
        1
    } else if want_asm < eff_threads {
        want_asm
    } else {
        eff_threads
    };
    let n_chunks: usize = if asm_threads < num_rows {
        asm_threads
    } else {
        num_rows
    };

    if n_chunks <= 1 {
        let out = gather_row_range_from_packed(
            packed_tiles,
            dtype,
            full_shape,
            full_strides,
            grid,
            clamped_sc,
            grid_strides.as_slice(),
            0,
            num_rows,
            num_rows,
            num_elems,
            total_bytes,
            Ghost(tile_raws),
        );
        proof {
            assert(0nat * last_nat * bw_nat == 0nat) by (nonlinear_arith);
            assert((num_rows as nat) * last_nat * bw_nat == (num_elems as nat) * bw_nat)
                by (nonlinear_arith)
                requires (num_rows as nat) * last_nat == num_elems as nat;
            assert(spec_out.subrange(0, spec_out.len() as int) =~= spec_out);
        }
        return out;
    }

    let rows_per: usize = (num_rows - 1) / n_chunks + 1;
    proof {
        assert(rows_per >= 1);
        let q: int = ((num_rows - 1) as int) / (n_chunks as int);
        let rem: int = ((num_rows - 1) as int) % (n_chunks as int);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod((num_rows - 1) as int, n_chunks as int);
        assert(0 <= rem < n_chunks as int && q >= 0);
        assert((n_chunks as int) * (rows_per as int) == (n_chunks as int) * q + (n_chunks as int))
            by (nonlinear_arith)
            requires rows_per as int == q + 1;
        assert((n_chunks as nat) * (rows_per as nat) >= num_rows as nat) by (nonlinear_arith)
            requires
                (num_rows - 1) as int == (n_chunks as int) * q + rem,
                0 <= rem < n_chunks as int,
                (n_chunks as int) * (rows_per as int) == (n_chunks as int) * q + (n_chunks as int),
                num_rows >= 1;
        assert(rows_per <= num_rows) by (nonlinear_arith)
            requires
                (num_rows - 1) as int == (n_chunks as int) * q + rem,
                q >= 0,
                rem >= 0,
                n_chunks >= 2,
                rows_per as int == q + 1;
    }

    let gs_ref = grid_strides.as_slice();
    let slots: Vec<Option<Vec<u8>>> = crate::par::run(
        n_chunks,
        eff_threads,
        &|ci: usize| -> (part: Vec<u8>)
            requires
                ci < n_chunks,
            ensures
                ({
                    let rs_nat = if (ci as nat) * (rows_per as nat) <= num_rows as nat {
                        (ci as nat) * (rows_per as nat)
                    } else {
                        num_rows as nat
                    };
                    let re_nat = if rs_nat + (rows_per as nat) <= num_rows as nat {
                        rs_nat + (rows_per as nat)
                    } else {
                        num_rows as nat
                    };
                    part@ =~= spec_out.subrange(
                        (rs_nat * last_nat * bw_nat) as int,
                        (re_nat * last_nat * bw_nat) as int,
                    )
                }),
        {
            let rs: usize = match ci.checked_mul(rows_per) {
                Some(p) if p <= num_rows => p,
                _ => num_rows,
            };
            let re: usize = if num_rows - rs > rows_per {
                rs + rows_per
            } else {
                num_rows
            };
            proof {
                assert(((re - rs) as nat) * last_nat <= num_elems as nat
                    && (((re - rs) as nat) * last_nat) * bw_nat <= (num_elems as nat) * bw_nat)
                    by (nonlinear_arith)
                    requires
                        re >= rs,
                        re <= num_rows,
                        (num_rows as nat) * last_nat == num_elems as nat,
                        bw_nat >= 1;
            }
            let chunk_elems: usize = (re - rs) * last;
            let cap: usize = if ci == 0 {
                total_bytes
            } else {
                chunk_elems * bw
            };
            gather_row_range_from_packed(
                packed_tiles,
                dtype,
                full_shape,
                full_strides,
                grid,
                clamped_sc,
                gs_ref,
                rs,
                re,
                num_rows,
                num_elems,
                cap,
                Ghost(tile_raws),
            )
        },
    );

    let mut rev_slots = crate::decoder::reverse_vec(slots);
    proof {
        assert(n_chunks as int - 1 - (rev_slots@.len() - 1) == 0);
    }
    let slot0 = rev_slots.pop().unwrap();
    let r0_end: usize = if num_rows > rows_per { rows_per } else { num_rows };
    let mut out: Vec<u8> = match slot0 {
        Some(v) => {
            proof {
                assert(0nat * (rows_per as nat) == 0nat) by (nonlinear_arith);
            }
            v
        }
        None => gather_row_range_from_packed(
            packed_tiles,
            dtype,
            full_shape,
            full_strides,
            grid,
            clamped_sc,
            gs_ref,
            0,
            r0_end,
            num_rows,
            num_elems,
            total_bytes,
            Ghost(tile_raws),
        ),
    };
    proof {
        assert(0nat * last_nat * bw_nat == 0nat) by (nonlinear_arith);
    }

    let mut cur_r: usize = r0_end;
    let mut ci: usize = 1;
    while ci < n_chunks
        invariant
            1 <= ci <= n_chunks,
            n_chunks >= 2,
            rev_slots@.len() == n_chunks - ci,
            cur_r <= num_rows,
            cur_r as nat == (if (ci as nat) * (rows_per as nat) <= num_rows as nat {
                (ci as nat) * (rows_per as nat)
            } else {
                num_rows as nat
            }),
            rows_per >= 1,
            (n_chunks as nat) * (rows_per as nat) >= num_rows as nat,
            1 <= ndim <= 15,
            ndim == full_shape@.len(),
            full_strides@.len() == ndim,
            grid@.len() == ndim,
            clamped_sc@.len() == ndim,
            gs_ref@.len() == ndim,
            last == full_shape@[ndim - 1],
            last_nat == last as nat,
            bw == dtype.byte_width_spec(),
            bw_nat == bw as nat,
            (num_rows as nat) * last_nat == num_elems as nat,
            num_elems as nat == shape_suffix_prod(full_shape@, 0),
            (num_elems as nat) * bw_nat <= isize::MAX as nat,
            forall|d: int| #![trigger full_shape@[d]] 0 <= d < ndim ==> (
                full_shape@[d] >= 1
                && 1 <= clamped_sc@[d] <= full_shape@[d]
                && grid@[d] >= 1
                && grid@[d] as nat == ((full_shape@[d] - 1) as nat) / (clamped_sc@[d] as nat) + 1
                && ((grid@[d] - 1) as nat) * (clamped_sc@[d] as nat) < (full_shape@[d] as nat)
            ),
            forall|d: int| 0 <= d < ndim ==>
                #[trigger] full_strides@[d] as nat == shape_suffix_prod(full_shape@, d + 1),
            forall|d: int| 0 <= d < ndim ==>
                #[trigger] gs_ref@[d] as nat == shape_suffix_prod(grid@, d + 1),
            packed_tiles@.len() as nat == shape_suffix_prod(grid@, 0),
            packed_tiles_prefix_ok_spec(packed_tiles@, tile_raws, full_shape@, grid@, clamped_sc@, dtype),
            elems == crate::decoder::global_elems_seq_spec(tile_raws, full_shape@, grid@, clamped_sc@, num_elems),
            spec_out == u64_elems_to_le_bytes_spec(elems, dtype),
            spec_out.len() == (num_elems as nat) * bw_nat,
            forall|j: int| #![trigger rev_slots@[j]] 0 <= j < rev_slots@.len() ==> ({
                let k_ci: nat = (n_chunks as int - 1 - j) as nat;
                let rs_nat = if k_ci * (rows_per as nat) <= num_rows as nat {
                    k_ci * (rows_per as nat)
                } else {
                    num_rows as nat
                };
                let re_nat = if rs_nat + (rows_per as nat) <= num_rows as nat {
                    rs_nat + (rows_per as nat)
                } else {
                    num_rows as nat
                };
                match rev_slots@[j] {
                    Some(v) => v@ =~= spec_out.subrange(
                        (rs_nat * last_nat * bw_nat) as int,
                        (re_nat * last_nat * bw_nat) as int,
                    ),
                    None => true,
                }
            }),
            out@ =~= spec_out.subrange(0, ((cur_r as nat) * last_nat * bw_nat) as int),
        decreases n_chunks - ci,
    {
        proof {
            assert(n_chunks as int - 1 - (rev_slots@.len() - 1) == ci as int);
        }
        let slot = rev_slots.pop().unwrap();
        let next_r: usize = if num_rows - cur_r > rows_per {
            cur_r + rows_per
        } else {
            num_rows
        };
        proof {
            assert(((next_r - cur_r) as nat) * last_nat <= num_elems as nat
                && (((next_r - cur_r) as nat) * last_nat) * bw_nat <= (num_elems as nat) * bw_nat)
                by (nonlinear_arith)
                requires
                    next_r >= cur_r,
                    next_r <= num_rows,
                    (num_rows as nat) * last_nat == num_elems as nat,
                    bw_nat >= 1;
        }
        let part_cap: usize = ((next_r - cur_r) * last) * bw;
        let part: Vec<u8> = match slot {
            Some(v) => v,
            None => gather_row_range_from_packed(
                packed_tiles,
                dtype,
                full_shape,
                full_strides,
                grid,
                clamped_sc,
                gs_ref,
                cur_r,
                next_r,
                num_rows,
                num_elems,
                part_cap,
                Ghost(tile_raws),
            ),
        };
        let ghost pre_out = out@;
        out.extend_from_slice(part.as_slice());
        proof {
            let p1 = ((cur_r as nat) * last_nat * bw_nat) as int;
            let p2 = ((next_r as nat) * last_nat * bw_nat) as int;
            let slen = spec_out.len() as int;
            assert(0 <= p1 && p1 <= p2 && p2 <= slen) by (nonlinear_arith)
                requires
                    p1 == ((cur_r as nat) * last_nat * bw_nat) as int,
                    p2 == ((next_r as nat) * last_nat * bw_nat) as int,
                    cur_r <= next_r,
                    next_r <= num_rows,
                    (num_rows as nat) * last_nat == num_elems as nat,
                    slen == ((num_elems as nat) * bw_nat) as int,
                    bw_nat >= 1;
            assert(pre_out =~= spec_out.subrange(0, p1));
            assert(part@ =~= spec_out.subrange(p1, p2));
            assert(spec_out.subrange(0, p1) + spec_out.subrange(p1, p2) =~= spec_out.subrange(0, p2));
            assert(((ci as nat) + 1) * (rows_per as nat) == (ci as nat) * (rows_per as nat) + (rows_per as nat))
                by (nonlinear_arith);
        }
        cur_r = next_r;
        ci += 1;
    }

    proof {
        assert(cur_r == num_rows);
        assert((num_rows as nat) * last_nat * bw_nat == (num_elems as nat) * bw_nat)
            by (nonlinear_arith)
            requires (num_rows as nat) * last_nat == num_elems as nat;
        assert(spec_out.subrange(0, spec_out.len() as int) =~= spec_out);
    }
    out
}

// =========================================================================
// Verified Axis-Aligned Box Partial-Decode Row Gatherer
// =========================================================================

pub open spec fn box_global_coord_spec(
    box_start: Seq<usize>,
    box_shape: Seq<usize>,
    q: nat,
) -> Seq<usize> {
    Seq::new(box_shape.len(), |d: int|
        ((box_start[d] as nat) + coord_at(q, box_shape, d)) as usize
    )
}

pub open spec fn box_slot_clipped_spec(
    full_shape: Seq<usize>,
    tc_lo: Seq<usize>,
    sub_grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    slot: nat,
) -> Seq<usize> {
    Seq::new(full_shape.len(), |d: int| {
        let tc_d = (tc_lo[d] as nat) + coord_at(slot, sub_grid, d);
        let orig_d = tc_d * (clamped_sc[d] as nat);
        let rem_d = (full_shape[d] as nat - orig_d) as nat;
        let cl_d = if rem_d < clamped_sc[d] as nat { rem_d } else { clamped_sc[d] as nat };
        cl_d as usize
    })
}

#[cfg_attr(verus_only, verifier::opaque)]
pub open spec fn box_slot_elems_spec(
    full_shape: Seq<usize>,
    tc_lo: Seq<usize>,
    sub_grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    slot: nat,
) -> nat {
    shape_suffix_prod(
        box_slot_clipped_spec(full_shape, tc_lo, sub_grid, clamped_sc, slot),
        0,
    )
}

#[cfg_attr(verus_only, verifier::opaque)]
pub open spec fn box_elem_slot_and_loc_spec(
    full_shape: Seq<usize>,
    box_start: Seq<usize>,
    box_shape: Seq<usize>,
    tc_lo: Seq<usize>,
    sub_grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    q: int,
) -> (nat, nat) {
    let qn = q as nat;
    let ndim = box_shape.len();
    let gc = box_global_coord_spec(box_start, box_shape, qn);
    let sub_tc = Seq::new(ndim, |d: int|
        (nat_div(gc[d] as nat, clamped_sc[d] as nat) - (tc_lo[d] as nat)) as nat
    );
    let slot = dot_from(
        sub_tc,
        Seq::new(ndim, |d: int| shape_suffix_prod(sub_grid, d + 1)),
        0,
    );
    let lc = Seq::new(ndim, |d: int| nat_mod(gc[d] as nat, clamped_sc[d] as nat));
    let clip = box_slot_clipped_spec(full_shape, tc_lo, sub_grid, clamped_sc, slot);
    let loc = dot_from(
        lc,
        Seq::new(ndim, |d: int| shape_suffix_prod(clip, d + 1)),
        0,
    );
    (slot, loc)
}

#[cfg_attr(verus_only, verifier::opaque)]
pub open spec fn box_gathered_elems_spec(
    full_shape: Seq<usize>,
    box_start: Seq<usize>,
    box_shape: Seq<usize>,
    tc_lo: Seq<usize>,
    sub_grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    tile_raws: Seq<Seq<u64>>,
    num_elems: usize,
) -> Seq<u64> {
    Seq::new(num_elems as nat, |q: int| {
        let (slot, loc) = box_elem_slot_and_loc_spec(
            full_shape, box_start, box_shape, tc_lo, sub_grid, clamped_sc, q,
        );
        tile_raws[slot as int][loc as int]
    })
}

pub proof fn lemma_box_gathered_elems_len(
    full_shape: Seq<usize>,
    box_start: Seq<usize>,
    box_shape: Seq<usize>,
    tc_lo: Seq<usize>,
    sub_grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    tile_raws: Seq<Seq<u64>>,
    num_elems: usize,
)
    ensures
        box_gathered_elems_spec(
            full_shape, box_start, box_shape, tc_lo, sub_grid, clamped_sc, tile_raws, num_elems,
        ).len() == num_elems as nat,
{
    reveal(box_gathered_elems_spec);
}

#[cfg_attr(verus_only, verifier::opaque)]
pub open spec fn box_packed_tiles_ok_spec(
    packed_tiles: Seq<Vec<u8>>,
    tile_raws: Seq<Seq<u64>>,
    full_shape: Seq<usize>,
    tc_lo: Seq<usize>,
    sub_grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    dtype: Dtype,
) -> bool {
    tile_raws.len() == packed_tiles.len()
        && (forall|s: int| #![trigger tile_raws[s]] 0 <= s < tile_raws.len() ==>
            tile_raws[s].len()
                == box_slot_elems_spec(full_shape, tc_lo, sub_grid, clamped_sc, s as nat))
        && (forall|s: int| #![trigger packed_tiles[s]] 0 <= s < packed_tiles.len() ==>
            packed_tiles[s]@ == u64_elems_to_le_bytes_spec(tile_raws[s], dtype))
}

pub proof fn lemma_box_packed_tiles_empty(
    packed_tiles: Seq<Vec<u8>>,
    tile_raws: Seq<Seq<u64>>,
    full_shape: Seq<usize>,
    tc_lo: Seq<usize>,
    sub_grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    dtype: Dtype,
)
    requires
        packed_tiles.len() == 0,
        tile_raws.len() == 0,
    ensures
        box_packed_tiles_ok_spec(
            packed_tiles, tile_raws, full_shape, tc_lo, sub_grid, clamped_sc, dtype,
        ),
{
    reveal(box_packed_tiles_ok_spec);
}

pub proof fn lemma_box_packed_tiles_push(
    pre_pt: Seq<Vec<u8>>,
    post_pt: Seq<Vec<u8>>,
    pre_tr: Seq<Seq<u64>>,
    raw_seq: Seq<u64>,
    clipped_k: Seq<usize>,
    full_shape: Seq<usize>,
    tc_lo: Seq<usize>,
    sub_grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    dtype: Dtype,
)
    requires
        box_packed_tiles_ok_spec(
            pre_pt, pre_tr, full_shape, tc_lo, sub_grid, clamped_sc, dtype,
        ),
        post_pt.len() == pre_pt.len() + 1,
        forall|t: int| 0 <= t < pre_pt.len() ==> #[trigger] post_pt[t] == pre_pt[t],
        clipped_k =~= box_slot_clipped_spec(full_shape, tc_lo, sub_grid, clamped_sc, pre_pt.len()),
        raw_seq.len() == shape_suffix_prod(clipped_k, 0),
        post_pt[pre_pt.len() as int]@ == u64_elems_to_le_bytes_spec(raw_seq, dtype),
    ensures
        box_packed_tiles_ok_spec(
            post_pt, pre_tr.push(raw_seq), full_shape, tc_lo, sub_grid, clamped_sc, dtype,
        ),
{
    reveal(box_packed_tiles_ok_spec);
    let post_tr = pre_tr.push(raw_seq);
    let n = pre_pt.len() as int;
    assert(raw_seq.len() == box_slot_elems_spec(full_shape, tc_lo, sub_grid, clamped_sc, pre_pt.len())) by {
        reveal(box_slot_elems_spec);
        assert(clipped_k == box_slot_clipped_spec(full_shape, tc_lo, sub_grid, clamped_sc, pre_pt.len()));
    };
    assert forall|s: int| #![trigger post_tr[s]] 0 <= s < post_tr.len() implies
        post_tr[s].len() == box_slot_elems_spec(full_shape, tc_lo, sub_grid, clamped_sc, s as nat)
    by {
        if s < n {
            assert(post_tr[s] == pre_tr[s]);
        } else {
            assert(s == n);
            assert(s as nat == pre_pt.len());
            assert(post_tr[n] == raw_seq);
        }
    };
    assert forall|s: int| #![trigger post_pt[s]] 0 <= s < post_pt.len() implies
        post_pt[s]@ == u64_elems_to_le_bytes_spec(post_tr[s], dtype)
    by {
        if s < n {
            assert(post_pt[s] == pre_pt[s]);
            assert(post_tr[s] == pre_tr[s]);
        } else {
            assert(s == n);
            assert(post_tr[n] == raw_seq);
        }
    };
}

pub proof fn lemma_box_packed_tiles_at(
    packed_tiles: Seq<Vec<u8>>,
    tile_raws: Seq<Seq<u64>>,
    full_shape: Seq<usize>,
    tc_lo: Seq<usize>,
    sub_grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    dtype: Dtype,
    s: int,
)
    requires
        box_packed_tiles_ok_spec(
            packed_tiles, tile_raws, full_shape, tc_lo, sub_grid, clamped_sc, dtype,
        ),
        0 <= s < packed_tiles.len(),
    ensures
        tile_raws.len() == packed_tiles.len(),
        tile_raws[s].len()
            == shape_suffix_prod(
                box_slot_clipped_spec(full_shape, tc_lo, sub_grid, clamped_sc, s as nat),
                0,
            ),
        packed_tiles[s]@ == u64_elems_to_le_bytes_spec(tile_raws[s], dtype),
{
    reveal(box_packed_tiles_ok_spec);
    reveal(box_slot_elems_spec);
    assert(0 <= s < tile_raws.len());
    assert(tile_raws[s].len() == box_slot_elems_spec(full_shape, tc_lo, sub_grid, clamped_sc, s as nat));
    assert(packed_tiles[s]@ == u64_elems_to_le_bytes_spec(tile_raws[s], dtype));
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments)]
proof fn lemma_box_row_tile_seg_matches(
    tile_raws: Seq<Seq<u64>>,
    elems: Seq<u64>,
    full_shape: Seq<usize>,
    box_start: Seq<usize>,
    box_shape: Seq<usize>,
    bstrides_nat: Seq<nat>,
    tc_lo: Seq<usize>,
    sub_grid: Seq<usize>,
    sstrides_nat: Seq<nat>,
    clamped_sc: Seq<usize>,
    bcoord: Seq<usize>,
    sub_tc_arr: Seq<usize>,
    lc_pre_seq: Seq<nat>,
    clip_pre_seq: Seq<usize>,
    pstrides_seq: Seq<nat>,
    slot_clip: Seq<usize>,
    r: nat,
    col_pos: nat,
    loc_col0: nat,
    seg_len: nat,
    clip_last: nat,
    c_sub: nat,
    slot_nat: nat,
    loc_start: nat,
    num_elems: usize,
)
    requires
        1 <= full_shape.len() <= 15,
        box_start.len() == full_shape.len(),
        box_shape.len() == full_shape.len(),
        bstrides_nat.len() == full_shape.len(),
        tc_lo.len() == full_shape.len(),
        sub_grid.len() == full_shape.len(),
        sstrides_nat.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        bcoord.len() >= full_shape.len(),
        sub_tc_arr.len() >= full_shape.len() - 1,
        lc_pre_seq.len() == full_shape.len() - 1,
        clip_pre_seq.len() == full_shape.len() - 1,
        pstrides_seq.len() == full_shape.len() - 1,
        slot_clip == box_slot_clipped_spec(full_shape, tc_lo, sub_grid, clamped_sc, slot_nat),
        slot_clip.subrange(0, full_shape.len() - 1) == clip_pre_seq,
        slot_clip[full_shape.len() - 1] as nat == clip_last,
        forall|i: int| 0 <= i < full_shape.len() ==>
            #[trigger] bstrides_nat[i] == shape_suffix_prod(box_shape, i + 1),
        forall|i: int| 0 <= i < full_shape.len() ==>
            #[trigger] sstrides_nat[i] == shape_suffix_prod(sub_grid, i + 1),
        forall|i: int| 0 <= i < full_shape.len() - 1 ==>
            #[trigger] pstrides_seq[i] == shape_suffix_prod(clip_pre_seq, i + 1),
        forall|d: int| #![trigger full_shape[d]] 0 <= d < full_shape.len() ==> (
            full_shape[d] >= 1
            && 1 <= clamped_sc[d] <= full_shape[d]
            && box_shape[d] >= 1
            && (box_start[d] as nat) + (box_shape[d] as nat) <= full_shape[d] as nat
            && sub_grid[d] >= 1
        ),
        forall|i: int| 0 <= i < full_shape.len() - 1 ==> (
            #[trigger] bcoord[i] < box_shape[i]
            && bcoord[i] as nat
                == coord_at(r * (box_shape[full_shape.len() - 1] as nat), box_shape, i)
        ),
        forall|i: int| 0 <= i < full_shape.len() - 1 ==> (
            #[trigger] sub_tc_arr[i] < sub_grid[i]
            && (tc_lo[i] as nat) + (sub_tc_arr[i] as nat)
                == nat_div((box_start[i] as nat) + (bcoord[i] as nat), clamped_sc[i] as nat)
            && lc_pre_seq[i]
                == nat_mod((box_start[i] as nat) + (bcoord[i] as nat), clamped_sc[i] as nat)
        ),
        c_sub < sub_grid[full_shape.len() - 1] as nat,
        slot_nat == dot_from(
            Seq::new(full_shape.len(), |i: int|
                if i < full_shape.len() - 1 { sub_tc_arr[i] as nat } else { c_sub }
            ),
            sstrides_nat,
            0,
        ),
        slot_nat < shape_suffix_prod(sub_grid, 0),
        slot_nat < tile_raws.len(),
        tile_raws[slot_nat as int].len() == shape_suffix_prod(slot_clip, 0),
        clip_last >= 1,
        clip_last <= clamped_sc[full_shape.len() - 1] as nat,
        seg_len >= 1,
        loc_col0 + seg_len <= clip_last,
        col_pos + seg_len <= box_shape[full_shape.len() - 1] as nat,
        (box_start[full_shape.len() - 1] as nat) + col_pos
            == ((tc_lo[full_shape.len() - 1] as nat) + c_sub)
                * (clamped_sc[full_shape.len() - 1] as nat)
                + loc_col0,
        loc_start == dot_from(lc_pre_seq, pstrides_seq, 0) * clip_last + loc_col0,
        loc_start + seg_len <= tile_raws[slot_nat as int].len(),
        (r + 1) * (box_shape[full_shape.len() - 1] as nat) <= num_elems as nat,
        num_elems as nat == shape_suffix_prod(box_shape, 0),
        elems == box_gathered_elems_spec(
            full_shape, box_start, box_shape, tc_lo, sub_grid, clamped_sc, tile_raws, num_elems,
        ),
    ensures
        forall|u: nat| u < seg_len ==>
            #[trigger] elems[(r * (box_shape[full_shape.len() - 1] as nat) + col_pos + u) as int]
                == tile_raws[slot_nat as int][(loc_start + u) as int],
{
    reveal(box_gathered_elems_spec);
    reveal(box_elem_slot_and_loc_spec);
    let ndim = full_shape.len() as int;
    let b_last = box_shape[ndim - 1] as nat;
    let s_last = clamped_sc[ndim - 1] as nat;
    let tc_last: nat = (tc_lo[ndim - 1] as nat) + c_sub;
    let row_base = r * b_last;
    let q_start = row_base + col_pos;
    let sub_tc_full = Seq::new(full_shape.len(), |i: int|
        if i < ndim - 1 { sub_tc_arr[i] as nat } else { c_sub }
    );
    assert forall|d: int| 0 <= d < ndim implies #[trigger] box_shape[d] >= 1 by {
        let _ = full_shape[d];
    };

    assert forall|u: nat| u < seg_len implies
        #[trigger] elems[(q_start + u) as int]
            == tile_raws[slot_nat as int][(loc_start + u) as int]
    by {
        let q: nat = q_start + u;
        let c: nat = col_pos + u;
        assert(c < b_last) by (nonlinear_arith)
            requires c == col_pos + u, u < seg_len, col_pos + seg_len <= b_last;
        assert(q == row_base + c && q < num_elems as nat) by (nonlinear_arith)
            requires
                q == q_start + u,
                q_start == row_base + col_pos,
                c == col_pos + u,
                c < b_last,
                row_base == r * b_last,
                (r + 1) * b_last <= num_elems as nat;
        lemma_coord_at_row_col(box_shape, bstrides_nat, r, c);
        assert forall|i: int| 0 <= i < ndim - 1 implies
            coord_at(q, box_shape, i) == bcoord[i] as nat
        by {
            let _ = bcoord[i];
        };
        assert(coord_at(q, box_shape, ndim - 1) == c);

        let gc = box_global_coord_spec(box_start, box_shape, q);
        assert forall|i: int| 0 <= i < ndim - 1 implies
            gc[i] as nat == (box_start[i] as nat) + (bcoord[i] as nat)
        by {
            let _ = full_shape[i];
            let _ = bcoord[i];
        };
        let gc_last: nat = (box_start[ndim - 1] as nat) + c;
        let _ = full_shape[ndim - 1];
        assert(gc_last < full_shape[ndim - 1] as nat) by (nonlinear_arith)
            requires
                gc_last == (box_start[ndim - 1] as nat) + c,
                c < b_last,
                (box_start[ndim - 1] as nat) + b_last <= full_shape[ndim - 1] as nat;
        assert(gc[ndim - 1] as nat == gc_last);

        let lc_last: nat = loc_col0 + u;
        assert(lc_last < clip_last && lc_last < s_last) by (nonlinear_arith)
            requires
                lc_last == loc_col0 + u,
                u < seg_len,
                loc_col0 + seg_len <= clip_last,
                clip_last <= s_last;
        assert(gc_last as int == (s_last as int) * (tc_last as int) + (lc_last as int))
            by (nonlinear_arith)
            requires
                gc_last == (box_start[ndim - 1] as nat) + col_pos + u,
                (box_start[ndim - 1] as nat) + col_pos == tc_last * s_last + loc_col0,
                lc_last == loc_col0 + u;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            gc_last as int,
            s_last as int,
            tc_last as int,
            lc_last as int,
        );
        reveal(nat_div);
        reveal(nat_mod);
        assert(nat_div(gc_last, s_last) == tc_last);
        assert(nat_mod(gc_last, s_last) == lc_last);

        let spec_sub_tc = Seq::new(full_shape.len(), |d: int|
            (nat_div(gc[d] as nat, clamped_sc[d] as nat) - (tc_lo[d] as nat)) as nat
        );
        assert forall|i: int| 0 <= i < ndim implies spec_sub_tc[i] == sub_tc_full[i] by {
            if i < ndim - 1 {
                let _ = sub_tc_arr[i];
            } else {
                assert(nat_div(gc[ndim - 1] as nat, s_last) == (tc_lo[ndim - 1] as nat) + c_sub);
            }
        };
        assert(spec_sub_tc =~= sub_tc_full);
        assert(sstrides_nat =~= Seq::new(full_shape.len(), |d: int| shape_suffix_prod(sub_grid, d + 1)));

        let spec_lc = Seq::new(full_shape.len(), |d: int| nat_mod(gc[d] as nat, clamped_sc[d] as nat));
        assert forall|i: int| 0 <= i < ndim - 1 implies spec_lc[i] == lc_pre_seq[i] by {
            let _ = sub_tc_arr[i];
        };
        assert(spec_lc.subrange(0, ndim - 1) =~= lc_pre_seq);
        assert(spec_lc[ndim - 1] == lc_last);

        let full_ps = Seq::new(slot_clip.len(), |d: int| shape_suffix_prod(slot_clip, d + 1));
        assert forall|i: int| 0 <= i < ndim - 1 implies
            full_ps[i] == pstrides_seq[i] * clip_last
        by {
            lemma_suffix_prod_scale_last(slot_clip, i + 1);
            assert(pstrides_seq[i] == shape_suffix_prod(clip_pre_seq, i + 1));
        };
        assert(shape_suffix_prod(slot_clip, ndim) == 1nat);
        assert(full_ps[ndim - 1] == 1nat);
        lemma_dot_from_scale_prefix(spec_lc, pstrides_seq, full_ps, clip_last, 0);
        let (q_slot, q_loc) = box_elem_slot_and_loc_spec(
            full_shape, box_start, box_shape, tc_lo, sub_grid, clamped_sc, q as int,
        );
        assert(q_slot == slot_nat);
        assert(q_loc == loc_start + u);
    };
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments)]
proof fn lemma_box_row_seg_bounds(
    packed_tiles: Seq<Vec<u8>>,
    tile_raws: Seq<Seq<u64>>,
    dtype: Dtype,
    full_shape: Seq<usize>,
    box_start: Seq<usize>,
    box_shape: Seq<usize>,
    tc_lo: Seq<usize>,
    sub_grid: Seq<usize>,
    sstrides_nat: Seq<nat>,
    clamped_sc: Seq<usize>,
    sub_tc_arr: Seq<usize>,
    pre_stc_base: Seq<nat>,
    clip_arr: Seq<usize>,
    clip_pre_seq: Seq<usize>,
    slot_base: usize,
    row_in_tile: usize,
    c_sub: usize,
    col_pos: usize,
    max_tile_elems: usize,
)
    requires
        1 <= full_shape.len() <= 15,
        box_start.len() == full_shape.len(),
        box_shape.len() == full_shape.len(),
        tc_lo.len() == full_shape.len(),
        sub_grid.len() == full_shape.len(),
        sstrides_nat.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        pre_stc_base.len() == full_shape.len(),
        sub_tc_arr.len() >= full_shape.len() - 1,
        clip_arr.len() >= full_shape.len() - 1,
        clip_pre_seq.len() == full_shape.len() - 1,
        forall|i: int| 0 <= i < full_shape.len() ==>
            #[trigger] sstrides_nat[i] == shape_suffix_prod(sub_grid, i + 1),
        sstrides_nat[full_shape.len() - 1] == 1nat,
        pre_stc_base[full_shape.len() - 1] == 0nat,
        forall|i: int| 0 <= i < full_shape.len() - 1 ==> (
            #[trigger] pre_stc_base[i] == sub_tc_arr[i] as nat
            && clip_pre_seq[i] == clip_arr[i]
            && sub_tc_arr[i] < sub_grid[i]
            && clip_arr[i] >= 1
            && clip_arr[i] as nat == ({
                let tc_i = (tc_lo[i] as nat) + (sub_tc_arr[i] as nat);
                let orig_i = tc_i * (clamped_sc[i] as nat);
                let rem_i = (full_shape[i] as nat - orig_i) as nat;
                if rem_i < clamped_sc[i] as nat { rem_i } else { clamped_sc[i] as nat }
            })
        ),
        forall|d: int| #![trigger full_shape[d]] 0 <= d < full_shape.len() ==> (
            full_shape[d] >= 1
            && 1 <= clamped_sc[d] <= full_shape[d]
            && box_shape[d] >= 1
            && (box_start[d] as nat) + (box_shape[d] as nat) <= full_shape[d] as nat
            && tc_lo[d] == box_start[d] / clamped_sc[d]
            && sub_grid[d] >= 1
            && (tc_lo[d] as nat) + (sub_grid[d] as nat) - 1
                == (((box_start[d] as nat) + (box_shape[d] as nat) - 1) as nat) / (clamped_sc[d] as nat)
        ),
        slot_base as nat == dot_from(pre_stc_base, sstrides_nat, 0),
        (row_in_tile as nat) < shape_suffix_prod(clip_pre_seq, 0),
        c_sub < sub_grid[full_shape.len() - 1],
        col_pos < box_shape[full_shape.len() - 1],
        c_sub == 0 ==> col_pos == 0,
        c_sub > 0 ==> (box_start[full_shape.len() - 1] as nat) + (col_pos as nat)
            == ((tc_lo[full_shape.len() - 1] as nat) + (c_sub as nat))
                * (clamped_sc[full_shape.len() - 1] as nat),
        (max_tile_elems as nat) == shape_suffix_prod(full_shape, 0),
        (max_tile_elems as nat) * (dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        packed_tiles.len() == shape_suffix_prod(sub_grid, 0),
        box_packed_tiles_ok_spec(
            packed_tiles, tile_raws, full_shape, tc_lo, sub_grid, clamped_sc, dtype,
        ),
    ensures
        ({
            let ndim = full_shape.len() as int;
            let f_last = full_shape[ndim - 1];
            let s_last = clamped_sc[ndim - 1];
            let b0_last = box_start[ndim - 1];
            let bl_last = box_shape[ndim - 1];
            let sg_last = sub_grid[ndim - 1];
            let tc_last_nat = (tc_lo[ndim - 1] as nat) + (c_sub as nat);
            let orig_last_nat = tc_last_nat * (s_last as nat);
            let gc_cur_nat = (b0_last as nat) + (col_pos as nat);
            let rem_last_nat = (f_last as nat - orig_last_nat) as nat;
            let clip_last_nat: nat = if rem_last_nat < s_last as nat { rem_last_nat } else { s_last as nat };
            let loc_col0_nat: nat = (gc_cur_nat - orig_last_nat) as nat;
            let tile_rem_nat: nat = (clip_last_nat - loc_col0_nat) as nat;
            let box_rem_nat: nat = (bl_last - col_pos) as nat;
            let seg_len_nat: nat = if tile_rem_nat < box_rem_nat { tile_rem_nat } else { box_rem_nat };
            let bw_nat = dtype.byte_width_spec() as nat;
            let slot_nat = (slot_base as nat) + (c_sub as nat);
            let loc_start_nat = (row_in_tile as nat) * clip_last_nat + loc_col0_nat;
            let slot_clip = box_slot_clipped_spec(full_shape, tc_lo, sub_grid, clamped_sc, slot_nat);
            orig_last_nat <= gc_cur_nat
            && gc_cur_nat < f_last as nat
            && clip_last_nat >= 1
            && clip_last_nat <= s_last as nat
            && loc_col0_nat < clip_last_nat
            && seg_len_nat >= 1
            && loc_col0_nat + seg_len_nat <= clip_last_nat
            && (col_pos as nat) + seg_len_nat <= bl_last as nat
            && slot_nat < packed_tiles.len()
            && slot_nat < tile_raws.len()
            && slot_nat == dot_from(
                Seq::new(full_shape.len(), |i: int|
                    if i < ndim - 1 { sub_tc_arr[i] as nat } else { c_sub as nat }
                ),
                sstrides_nat,
                0,
            )
            && slot_clip.subrange(0, ndim - 1) == clip_pre_seq
            && slot_clip[ndim - 1] as nat == clip_last_nat
            && tile_raws[slot_nat as int].len() == shape_suffix_prod(slot_clip, 0)
            && loc_start_nat + seg_len_nat <= tile_raws[slot_nat as int].len()
            && tile_raws[slot_nat as int].len() <= max_tile_elems as nat
            && (loc_start_nat + seg_len_nat) * bw_nat <= packed_tiles[slot_nat as int]@.len()
            && packed_tiles[slot_nat as int]@.len() <= (max_tile_elems as nat) * bw_nat
            && packed_tiles[slot_nat as int]@
                == u64_elems_to_le_bytes_spec(tile_raws[slot_nat as int], dtype)
            && (loc_start_nat * bw_nat) + (seg_len_nat * bw_nat)
                == (loc_start_nat + seg_len_nat) * bw_nat
            && (c_sub + 1 < sg_last ==> (
                (col_pos as nat) + seg_len_nat < bl_last as nat
                && (b0_last as nat) + (col_pos as nat) + seg_len_nat
                    == (tc_last_nat + 1) * (s_last as nat)
            ))
            && (c_sub + 1 == sg_last ==> (col_pos as nat) + seg_len_nat == bl_last as nat)
        }),
{
    let ndim = full_shape.len() as int;
    let _ = full_shape[ndim - 1];
    let f_last = full_shape[ndim - 1];
    let s_last = clamped_sc[ndim - 1];
    let b0_last = box_start[ndim - 1];
    let bl_last = box_shape[ndim - 1];
    let sg_last = sub_grid[ndim - 1];
    let bw_nat = dtype.byte_width_spec() as nat;
    let tc_last_nat: nat = (tc_lo[ndim - 1] as nat) + (c_sub as nat);
    let orig_last_nat: nat = tc_last_nat * (s_last as nat);
    let gc_cur_nat: nat = (b0_last as nat) + (col_pos as nat);
    let box_end_nat: nat = (b0_last as nat) + (bl_last as nat);
    let tc_hi_nat: nat = ((tc_lo[ndim - 1] as nat) + (sg_last as nat) - 1) as nat;

    assert(gc_cur_nat < box_end_nat && box_end_nat <= f_last as nat) by (nonlinear_arith)
        requires
            gc_cur_nat == (b0_last as nat) + (col_pos as nat),
            box_end_nat == (b0_last as nat) + (bl_last as nat),
            col_pos < bl_last,
            (b0_last as nat) + (bl_last as nat) <= f_last as nat;

    if c_sub == 0 {
        assert(col_pos == 0);
        assert(tc_last_nat == (b0_last / s_last) as nat);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(b0_last as int, s_last as int);
        assert(orig_last_nat <= b0_last as nat
            && (b0_last as nat) < orig_last_nat + (s_last as nat))
            by (nonlinear_arith)
            requires
                orig_last_nat == ((b0_last / s_last) as nat) * (s_last as nat),
                b0_last as int == (s_last as int) * ((b0_last / s_last) as int) + ((b0_last % s_last) as int),
                0 <= (b0_last % s_last) < s_last,
                s_last >= 1;
        assert(gc_cur_nat == b0_last as nat);
    } else {
        assert(gc_cur_nat == orig_last_nat);
    }
    assert(orig_last_nat <= gc_cur_nat && gc_cur_nat < orig_last_nat + (s_last as nat))
        by (nonlinear_arith)
        requires
            (c_sub == 0 ==> (orig_last_nat <= gc_cur_nat && gc_cur_nat < orig_last_nat + (s_last as nat))),
            (c_sub > 0 ==> gc_cur_nat == orig_last_nat),
            s_last >= 1;

    let rem_last_nat: nat = (f_last as nat - orig_last_nat) as nat;
    let clip_last_nat: nat = if rem_last_nat < s_last as nat { rem_last_nat } else { s_last as nat };
    let loc_col0_nat: nat = (gc_cur_nat - orig_last_nat) as nat;
    assert(loc_col0_nat < rem_last_nat && loc_col0_nat < s_last as nat) by (nonlinear_arith)
        requires
            orig_last_nat <= gc_cur_nat,
            gc_cur_nat < f_last as nat,
            gc_cur_nat < orig_last_nat + (s_last as nat),
            rem_last_nat == f_last as nat - orig_last_nat,
            loc_col0_nat == gc_cur_nat - orig_last_nat;
    assert(loc_col0_nat < clip_last_nat && clip_last_nat >= 1 && clip_last_nat <= s_last as nat);

    let tile_rem_nat: nat = (clip_last_nat - loc_col0_nat) as nat;
    let box_rem_nat: nat = (bl_last - col_pos) as nat;
    let seg_len_nat: nat = if tile_rem_nat < box_rem_nat { tile_rem_nat } else { box_rem_nat };
    assert(seg_len_nat >= 1
        && loc_col0_nat + seg_len_nat <= clip_last_nat
        && (col_pos as nat) + seg_len_nat <= bl_last as nat)
        by (nonlinear_arith)
        requires
            loc_col0_nat < clip_last_nat,
            tile_rem_nat == clip_last_nat - loc_col0_nat,
            col_pos < bl_last,
            box_rem_nat == (bl_last - col_pos) as nat,
            seg_len_nat == (if tile_rem_nat < box_rem_nat { tile_rem_nat } else { box_rem_nat });

    if c_sub + 1 < sg_last {
        let be1: nat = (box_end_nat - 1) as nat;
        assert(tc_last_nat + 1 <= tc_hi_nat) by (nonlinear_arith)
            requires
                tc_last_nat == (tc_lo[ndim - 1] as nat) + (c_sub as nat),
                tc_hi_nat == (tc_lo[ndim - 1] as nat) + (sg_last as nat) - 1,
                c_sub + 1 < sg_last;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(be1 as int, s_last as int);
        assert((tc_last_nat + 1) * (s_last as nat) <= tc_hi_nat * (s_last as nat)
            && tc_hi_nat * (s_last as nat) <= be1)
            by (nonlinear_arith)
            requires
                tc_last_nat + 1 <= tc_hi_nat,
                tc_hi_nat == be1 / (s_last as nat),
                be1 as int == (s_last as int) * (tc_hi_nat as int) + ((be1 % (s_last as nat)) as int),
                s_last >= 1;
        assert(rem_last_nat >= s_last as nat) by (nonlinear_arith)
            requires
                orig_last_nat == tc_last_nat * (s_last as nat),
                (tc_last_nat + 1) * (s_last as nat) <= be1,
                be1 == box_end_nat - 1,
                box_end_nat <= f_last as nat,
                rem_last_nat == f_last as nat - orig_last_nat;
        assert(clip_last_nat == s_last as nat);
        assert(tile_rem_nat < box_rem_nat
            && (col_pos as nat) + tile_rem_nat < bl_last as nat
            && (b0_last as nat) + (col_pos as nat) + tile_rem_nat == (tc_last_nat + 1) * (s_last as nat))
            by (nonlinear_arith)
            requires
                clip_last_nat == s_last as nat,
                tile_rem_nat == clip_last_nat - loc_col0_nat,
                loc_col0_nat == gc_cur_nat - orig_last_nat,
                orig_last_nat == tc_last_nat * (s_last as nat),
                gc_cur_nat == (b0_last as nat) + (col_pos as nat),
                box_end_nat == (b0_last as nat) + (bl_last as nat),
                box_rem_nat == (bl_last - col_pos) as nat,
                (tc_last_nat + 1) * (s_last as nat) <= be1,
                be1 == box_end_nat - 1;
        assert(seg_len_nat == tile_rem_nat);
    } else {
        let be1: nat = (box_end_nat - 1) as nat;
        assert(c_sub + 1 == sg_last);
        assert(tc_last_nat == tc_hi_nat);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(be1 as int, s_last as int);
        assert((tc_last_nat + 1) * (s_last as nat) >= box_end_nat) by (nonlinear_arith)
            requires
                be1 == box_end_nat - 1,
                tc_last_nat == be1 / (s_last as nat),
                be1 as int == (s_last as int) * (tc_last_nat as int) + ((be1 % (s_last as nat)) as int),
                (be1 % (s_last as nat)) < s_last as nat,
                s_last >= 1;
        assert(orig_last_nat + clip_last_nat >= box_end_nat) by (nonlinear_arith)
            requires
                orig_last_nat == tc_last_nat * (s_last as nat),
                (tc_last_nat + 1) * (s_last as nat) >= box_end_nat,
                box_end_nat <= f_last as nat,
                rem_last_nat == f_last as nat - orig_last_nat,
                clip_last_nat == (if rem_last_nat < s_last as nat { rem_last_nat } else { s_last as nat });
        assert(tile_rem_nat >= box_rem_nat && (col_pos as nat) + box_rem_nat == bl_last as nat)
            by (nonlinear_arith)
            requires
                tile_rem_nat == clip_last_nat - loc_col0_nat,
                loc_col0_nat == gc_cur_nat - orig_last_nat,
                gc_cur_nat == (b0_last as nat) + (col_pos as nat),
                box_end_nat == (b0_last as nat) + (bl_last as nat),
                box_rem_nat == (bl_last - col_pos) as nat,
                col_pos < bl_last,
                orig_last_nat + clip_last_nat >= box_end_nat;
        assert(seg_len_nat == box_rem_nat);
    }

    let cur_stc = pre_stc_base.update(ndim - 1, c_sub as nat);
    assert(sstrides_nat =~= Seq::new(sub_grid.len(), |d: int| shape_suffix_prod(sub_grid, d + 1)));
    lemma_dot_from_update(pre_stc_base, sstrides_nat, 0, ndim - 1, c_sub as nat);
    assert((c_sub as nat) * 1nat == c_sub as nat && 0nat * 1nat == 0nat) by (nonlinear_arith);
    assert forall|i: int| 0 <= i < ndim implies #[trigger] sub_grid[i] >= 1 && cur_stc[i] < sub_grid[i] by {
        let _ = full_shape[i];
        if i < ndim - 1 {
            let _ = pre_stc_base[i];
        }
    };
    lemma_mixed_radix_decode(cur_stc, sub_grid, 0);
    let slot_nat: nat = (slot_base as nat) + (c_sub as nat);
    assert(cur_stc =~= Seq::new(full_shape.len(), |i: int|
        if i < ndim - 1 { sub_tc_arr[i] as nat } else { c_sub as nat }
    )) by {
        assert forall|i: int| 0 <= i < ndim implies cur_stc[i] == (if i < ndim - 1 { sub_tc_arr[i] as nat } else { c_sub as nat }) by {
            if i < ndim - 1 {
                let _ = pre_stc_base[i];
            }
        };
    };
    assert(slot_nat == dot_from(cur_stc, sstrides_nat, 0));
    assert(slot_nat < packed_tiles.len());

    lemma_box_packed_tiles_at(
        packed_tiles, tile_raws, full_shape, tc_lo, sub_grid, clamped_sc, dtype, slot_nat as int,
    );
    let slot_clip = box_slot_clipped_spec(full_shape, tc_lo, sub_grid, clamped_sc, slot_nat);
    assert forall|i: int| 0 <= i < ndim - 1 implies slot_clip[i] == clip_pre_seq[i] by {
        let _ = pre_stc_base[i];
        assert(coord_at(slot_nat, sub_grid, i) == sub_tc_arr[i] as nat);
    };
    assert(slot_clip.subrange(0, ndim - 1) =~= clip_pre_seq);
    assert(coord_at(slot_nat, sub_grid, ndim - 1) == c_sub as nat);
    assert(slot_clip[ndim - 1] as nat == clip_last_nat);
    assert forall|i: int| 0 <= i < ndim implies slot_clip[i] <= full_shape[i] by {
        let _ = full_shape[i];
        if i < ndim - 1 {
            let _ = pre_stc_base[i];
        }
    };
    lemma_suffix_prod_scale_last(slot_clip, 0);
    lemma_suffix_prod_mono_pointwise(slot_clip, full_shape, 0);
    assert(tile_raws[slot_nat as int].len() == shape_suffix_prod(clip_pre_seq, 0) * clip_last_nat);
    assert(tile_raws[slot_nat as int].len() <= max_tile_elems as nat);

    let loc_start_nat: nat = (row_in_tile as nat) * clip_last_nat + loc_col0_nat;
    assert(loc_start_nat + seg_len_nat <= ((row_in_tile as nat) + 1) * clip_last_nat
        && ((row_in_tile as nat) + 1) * clip_last_nat
            <= shape_suffix_prod(clip_pre_seq, 0) * clip_last_nat
        && (loc_start_nat * bw_nat) + (seg_len_nat * bw_nat)
            == (loc_start_nat + seg_len_nat) * bw_nat)
        by (nonlinear_arith)
        requires
            loc_start_nat == (row_in_tile as nat) * clip_last_nat + loc_col0_nat,
            loc_col0_nat + seg_len_nat <= clip_last_nat,
            (row_in_tile as nat) < shape_suffix_prod(clip_pre_seq, 0),
            clip_last_nat >= 1;
    lemma_u64_elems_to_le_bytes_len(tile_raws[slot_nat as int], dtype);
    assert((loc_start_nat + seg_len_nat) * bw_nat <= packed_tiles[slot_nat as int]@.len()
        && packed_tiles[slot_nat as int]@.len() <= (max_tile_elems as nat) * bw_nat)
        by (nonlinear_arith)
        requires
            loc_start_nat + seg_len_nat <= tile_raws[slot_nat as int].len(),
            tile_raws[slot_nat as int].len() <= max_tile_elems as nat,
            packed_tiles[slot_nat as int]@.len() == tile_raws[slot_nat as int].len() * bw_nat,
            bw_nat >= 1;
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments)]
proof fn lemma_box_row_seg_step(
    packed_tiles: Seq<Vec<u8>>,
    tile_raws: Seq<Seq<u64>>,
    dtype: Dtype,
    full_shape: Seq<usize>,
    box_start: Seq<usize>,
    box_shape: Seq<usize>,
    bstrides_nat: Seq<nat>,
    tc_lo: Seq<usize>,
    sub_grid: Seq<usize>,
    sstrides_nat: Seq<nat>,
    clamped_sc: Seq<usize>,
    bcoord: Seq<usize>,
    sub_tc_arr: Seq<usize>,
    pre_stc_base: Seq<nat>,
    clip_arr: Seq<usize>,
    lc_arr: Seq<usize>,
    clip_pre_seq: Seq<usize>,
    lc_pre_seq: Seq<nat>,
    pstrides_seq: Seq<nat>,
    slot_base: usize,
    row_in_tile: usize,
    r: usize,
    c_sub: usize,
    col_pos: usize,
    num_elems: usize,
    max_tile_elems: usize,
)
    requires
        1 <= full_shape.len() <= 15,
        box_start.len() == full_shape.len(),
        box_shape.len() == full_shape.len(),
        bstrides_nat.len() == full_shape.len(),
        tc_lo.len() == full_shape.len(),
        sub_grid.len() == full_shape.len(),
        sstrides_nat.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        pre_stc_base.len() == full_shape.len(),
        bcoord.len() >= full_shape.len(),
        sub_tc_arr.len() >= full_shape.len() - 1,
        clip_arr.len() >= full_shape.len() - 1,
        lc_arr.len() >= full_shape.len() - 1,
        clip_pre_seq.len() == full_shape.len() - 1,
        lc_pre_seq.len() == full_shape.len() - 1,
        pstrides_seq.len() == full_shape.len() - 1,
        forall|i: int| 0 <= i < full_shape.len() ==>
            #[trigger] bstrides_nat[i] == shape_suffix_prod(box_shape, i + 1),
        forall|i: int| 0 <= i < full_shape.len() ==>
            #[trigger] sstrides_nat[i] == shape_suffix_prod(sub_grid, i + 1),
        sstrides_nat[full_shape.len() - 1] == 1nat,
        pre_stc_base[full_shape.len() - 1] == 0nat,
        forall|i: int| 0 <= i < full_shape.len() - 1 ==> (
            #[trigger] pre_stc_base[i] == sub_tc_arr[i] as nat
            && clip_pre_seq[i] == clip_arr[i]
            && lc_pre_seq[i] == lc_arr[i] as nat
        ),
        forall|i: int| 0 <= i < full_shape.len() - 1 ==>
            #[trigger] pstrides_seq[i] == shape_suffix_prod(clip_pre_seq, i + 1),
        forall|d: int| #![trigger full_shape[d]] 0 <= d < full_shape.len() ==> (
            full_shape[d] >= 1
            && 1 <= clamped_sc[d] <= full_shape[d]
            && box_shape[d] >= 1
            && (box_start[d] as nat) + (box_shape[d] as nat) <= full_shape[d] as nat
            && tc_lo[d] == box_start[d] / clamped_sc[d]
            && sub_grid[d] >= 1
            && (tc_lo[d] as nat) + (sub_grid[d] as nat) - 1
                == (((box_start[d] as nat) + (box_shape[d] as nat) - 1) as nat) / (clamped_sc[d] as nat)
        ),
        forall|i: int| 0 <= i < full_shape.len() - 1 ==> (
            #[trigger] bcoord[i] < box_shape[i]
            && bcoord[i] as nat
                == coord_at((r as nat) * (box_shape[full_shape.len() - 1] as nat), box_shape, i)
        ),
        forall|i: int| 0 <= i < full_shape.len() - 1 ==> (
            #[trigger] sub_tc_arr[i] < sub_grid[i]
            && (tc_lo[i] as nat) + (sub_tc_arr[i] as nat)
                == nat_div((box_start[i] as nat) + (bcoord[i] as nat), clamped_sc[i] as nat)
            && lc_arr[i] as nat
                == nat_mod((box_start[i] as nat) + (bcoord[i] as nat), clamped_sc[i] as nat)
            && clip_arr[i] >= 1
            && lc_arr[i] < clip_arr[i]
            && clip_arr[i] as nat == ({
                let tc_i = (tc_lo[i] as nat) + (sub_tc_arr[i] as nat);
                let orig_i = tc_i * (clamped_sc[i] as nat);
                let rem_i = (full_shape[i] as nat - orig_i) as nat;
                if rem_i < clamped_sc[i] as nat { rem_i } else { clamped_sc[i] as nat }
            })
        ),
        slot_base as nat == dot_from(pre_stc_base, sstrides_nat, 0),
        row_in_tile as nat == dot_from(lc_pre_seq, pstrides_seq, 0),
        (row_in_tile as nat) < shape_suffix_prod(clip_pre_seq, 0),
        c_sub < sub_grid[full_shape.len() - 1],
        col_pos < box_shape[full_shape.len() - 1],
        c_sub == 0 ==> col_pos == 0,
        c_sub > 0 ==> (box_start[full_shape.len() - 1] as nat) + (col_pos as nat)
            == ((tc_lo[full_shape.len() - 1] as nat) + (c_sub as nat))
                * (clamped_sc[full_shape.len() - 1] as nat),
        num_elems as nat == shape_suffix_prod(box_shape, 0),
        (num_elems as nat) * (dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        ((r as nat) + 1) * (box_shape[full_shape.len() - 1] as nat) <= num_elems as nat,
        (max_tile_elems as nat) == shape_suffix_prod(full_shape, 0),
        (max_tile_elems as nat) * (dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        packed_tiles.len() == shape_suffix_prod(sub_grid, 0),
        box_packed_tiles_ok_spec(
            packed_tiles, tile_raws, full_shape, tc_lo, sub_grid, clamped_sc, dtype,
        ),
    ensures
        ({
            let ndim = full_shape.len() as int;
            let f_last = full_shape[ndim - 1];
            let s_last = clamped_sc[ndim - 1];
            let b0_last = box_start[ndim - 1];
            let bl_last = box_shape[ndim - 1];
            let sg_last = sub_grid[ndim - 1];
            let tc_last_nat = (tc_lo[ndim - 1] as nat) + (c_sub as nat);
            let orig_last_nat = tc_last_nat * (s_last as nat);
            let gc_cur_nat = (b0_last as nat) + (col_pos as nat);
            let rem_last_nat = (f_last as nat - orig_last_nat) as nat;
            let clip_last_nat: nat = if rem_last_nat < s_last as nat { rem_last_nat } else { s_last as nat };
            let loc_col0_nat: nat = (gc_cur_nat - orig_last_nat) as nat;
            let tile_rem_nat: nat = (clip_last_nat - loc_col0_nat) as nat;
            let box_rem_nat: nat = (bl_last - col_pos) as nat;
            let seg_len_nat: nat = if tile_rem_nat < box_rem_nat { tile_rem_nat } else { box_rem_nat };
            let bw_nat = dtype.byte_width_spec() as nat;
            let slot_nat = (slot_base as nat) + (c_sub as nat);
            let loc_start_nat = (row_in_tile as nat) * clip_last_nat + loc_col0_nat;
            let row_base_nat = (r as nat) * (bl_last as nat);
            let q_start = row_base_nat + (col_pos as nat);
            let elems = box_gathered_elems_spec(
                full_shape, box_start, box_shape, tc_lo, sub_grid, clamped_sc, tile_raws, num_elems,
            );
            let spec_out = u64_elems_to_le_bytes_spec(elems, dtype);
            orig_last_nat <= gc_cur_nat
            && gc_cur_nat < f_last as nat
            && clip_last_nat >= 1
            && clip_last_nat <= s_last as nat
            && loc_col0_nat < clip_last_nat
            && seg_len_nat >= 1
            && loc_col0_nat + seg_len_nat <= clip_last_nat
            && (col_pos as nat) + seg_len_nat <= bl_last as nat
            && slot_nat < packed_tiles.len()
            && loc_start_nat + seg_len_nat <= max_tile_elems as nat
            && (loc_start_nat + seg_len_nat) * bw_nat <= packed_tiles[slot_nat as int]@.len()
            && packed_tiles[slot_nat as int]@.len() <= (max_tile_elems as nat) * bw_nat
            && (loc_start_nat * bw_nat) + (seg_len_nat * bw_nat)
                == (loc_start_nat + seg_len_nat) * bw_nat
            && packed_tiles[slot_nat as int]@.subrange(
                (loc_start_nat * bw_nat) as int,
                ((loc_start_nat + seg_len_nat) * bw_nat) as int,
            ) == spec_out.subrange(
                (q_start * bw_nat) as int,
                ((q_start + seg_len_nat) * bw_nat) as int,
            )
            && (c_sub + 1 < sg_last ==> (
                (col_pos as nat) + seg_len_nat < bl_last as nat
                && (b0_last as nat) + (col_pos as nat) + seg_len_nat
                    == (tc_last_nat + 1) * (s_last as nat)
            ))
            && (c_sub + 1 == sg_last ==> (col_pos as nat) + seg_len_nat == bl_last as nat)
        }),
{
    lemma_box_row_seg_bounds(
        packed_tiles,
        tile_raws,
        dtype,
        full_shape,
        box_start,
        box_shape,
        tc_lo,
        sub_grid,
        sstrides_nat,
        clamped_sc,
        sub_tc_arr,
        pre_stc_base,
        clip_arr,
        clip_pre_seq,
        slot_base,
        row_in_tile,
        c_sub,
        col_pos,
        max_tile_elems,
    );
    let ndim = full_shape.len() as int;
    let f_last = full_shape[ndim - 1];
    let s_last = clamped_sc[ndim - 1];
    let b0_last = box_start[ndim - 1];
    let bl_last = box_shape[ndim - 1];
    let tc_last_nat: nat = (tc_lo[ndim - 1] as nat) + (c_sub as nat);
    let orig_last_nat: nat = tc_last_nat * (s_last as nat);
    let gc_cur_nat: nat = (b0_last as nat) + (col_pos as nat);
    let rem_last_nat: nat = (f_last as nat - orig_last_nat) as nat;
    let clip_last_nat: nat = if rem_last_nat < s_last as nat { rem_last_nat } else { s_last as nat };
    let loc_col0_nat: nat = (gc_cur_nat - orig_last_nat) as nat;
    let tile_rem_nat: nat = (clip_last_nat - loc_col0_nat) as nat;
    let box_rem_nat: nat = (bl_last - col_pos) as nat;
    let seg_len_nat: nat = if tile_rem_nat < box_rem_nat { tile_rem_nat } else { box_rem_nat };
    let slot_nat: nat = (slot_base as nat) + (c_sub as nat);
    let loc_start_nat: nat = (row_in_tile as nat) * clip_last_nat + loc_col0_nat;
    let slot_clip = box_slot_clipped_spec(full_shape, tc_lo, sub_grid, clamped_sc, slot_nat);
    let elems = box_gathered_elems_spec(
        full_shape, box_start, box_shape, tc_lo, sub_grid, clamped_sc, tile_raws, num_elems,
    );
    lemma_box_gathered_elems_len(
        full_shape, box_start, box_shape, tc_lo, sub_grid, clamped_sc, tile_raws, num_elems,
    );
    assert(slot_clip.subrange(0, ndim - 1) =~= clip_pre_seq);
    assert forall|i: int| 0 <= i < ndim - 1 implies (
        #[trigger] sub_tc_arr[i] < sub_grid[i]
        && lc_pre_seq[i] == nat_mod((box_start[i] as nat) + (bcoord[i] as nat), clamped_sc[i] as nat)
    ) by {
        let _ = pre_stc_base[i];
    };
    let row_base_nat: nat = (r as nat) * (bl_last as nat);
    assert(row_base_nat + (col_pos as nat) + seg_len_nat <= num_elems as nat)
        by (nonlinear_arith)
        requires
            row_base_nat == (r as nat) * (bl_last as nat),
            (col_pos as nat) + seg_len_nat <= bl_last as nat,
            ((r as nat) + 1) * (bl_last as nat) <= num_elems as nat;
    lemma_box_row_tile_seg_matches(
        tile_raws,
        elems,
        full_shape,
        box_start,
        box_shape,
        bstrides_nat,
        tc_lo,
        sub_grid,
        sstrides_nat,
        clamped_sc,
        bcoord,
        sub_tc_arr,
        lc_pre_seq,
        clip_pre_seq,
        pstrides_seq,
        slot_clip,
        r as nat,
        col_pos as nat,
        loc_col0_nat,
        seg_len_nat,
        clip_last_nat,
        c_sub as nat,
        slot_nat,
        loc_start_nat,
        num_elems,
    );
    lemma_packed_segment_eq_subrange(
        tile_raws[slot_nat as int],
        elems,
        dtype,
        loc_start_nat,
        row_base_nat + (col_pos as nat),
        seg_len_nat,
    );
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments)]
fn append_box_row_segments_from_packed(
    buf: &mut Vec<u8>,
    packed_tiles: &[Vec<u8>],
    dtype: Dtype,
    full_shape: &[usize],
    box_start: &[usize],
    box_shape: &[usize],
    tc_lo: &[usize],
    sub_grid: &[usize],
    clamped_sc: &[usize],
    bcoord: &[usize; 15],
    sub_tc_arr: &[usize; 15],
    lc_arr: &[usize; 15],
    clip_arr: &[usize; 15],
    slot_base: usize,
    row_in_tile: usize,
    r: usize,
    num_elems: usize,
    max_tile_elems: usize,
    Ghost(tile_raws): Ghost<Seq<Seq<u64>>>,
    Ghost(bstrides_nat): Ghost<Seq<nat>>,
    Ghost(sstrides_nat): Ghost<Seq<nat>>,
    Ghost(pre_stc_base): Ghost<Seq<nat>>,
    Ghost(clip_pre_seq): Ghost<Seq<usize>>,
    Ghost(lc_pre_seq): Ghost<Seq<nat>>,
    Ghost(pstrides_seq): Ghost<Seq<nat>>,
)
    requires
        1 <= full_shape@.len() <= 15,
        box_start@.len() == full_shape@.len(),
        box_shape@.len() == full_shape@.len(),
        bstrides_nat.len() == full_shape@.len(),
        tc_lo@.len() == full_shape@.len(),
        sub_grid@.len() == full_shape@.len(),
        sstrides_nat.len() == full_shape@.len(),
        clamped_sc@.len() == full_shape@.len(),
        pre_stc_base.len() == full_shape@.len(),
        clip_pre_seq.len() == full_shape@.len() - 1,
        lc_pre_seq.len() == full_shape@.len() - 1,
        pstrides_seq.len() == full_shape@.len() - 1,
        forall|i: int| 0 <= i < full_shape@.len() ==>
            #[trigger] bstrides_nat[i] == shape_suffix_prod(box_shape@, i + 1),
        forall|i: int| 0 <= i < full_shape@.len() ==>
            #[trigger] sstrides_nat[i] == shape_suffix_prod(sub_grid@, i + 1),
        sstrides_nat[full_shape@.len() - 1] == 1nat,
        pre_stc_base[full_shape@.len() - 1] == 0nat,
        forall|i: int| 0 <= i < full_shape@.len() - 1 ==> (
            #[trigger] pre_stc_base[i] == sub_tc_arr@[i] as nat
            && clip_pre_seq[i] == clip_arr@[i]
            && lc_pre_seq[i] == lc_arr@[i] as nat
        ),
        forall|i: int| 0 <= i < full_shape@.len() - 1 ==>
            #[trigger] pstrides_seq[i] == shape_suffix_prod(clip_pre_seq, i + 1),
        forall|d: int| #![trigger full_shape@[d]] 0 <= d < full_shape@.len() ==> (
            full_shape@[d] >= 1
            && 1 <= clamped_sc@[d] <= full_shape@[d]
            && box_shape@[d] >= 1
            && (box_start@[d] as nat) + (box_shape@[d] as nat) <= full_shape@[d] as nat
            && tc_lo@[d] == box_start@[d] / clamped_sc@[d]
            && sub_grid@[d] >= 1
            && (tc_lo@[d] as nat) + (sub_grid@[d] as nat) - 1
                == (((box_start@[d] as nat) + (box_shape@[d] as nat) - 1) as nat) / (clamped_sc@[d] as nat)
        ),
        forall|i: int| 0 <= i < full_shape@.len() - 1 ==> (
            #[trigger] bcoord@[i] < box_shape@[i]
            && bcoord@[i] as nat
                == coord_at((r as nat) * (box_shape@[full_shape@.len() - 1] as nat), box_shape@, i)
        ),
        forall|i: int| 0 <= i < full_shape@.len() - 1 ==> (
            #[trigger] sub_tc_arr@[i] < sub_grid@[i]
            && (tc_lo@[i] as nat) + (sub_tc_arr@[i] as nat)
                == nat_div((box_start@[i] as nat) + (bcoord@[i] as nat), clamped_sc@[i] as nat)
            && lc_arr@[i] as nat
                == nat_mod((box_start@[i] as nat) + (bcoord@[i] as nat), clamped_sc@[i] as nat)
            && clip_arr@[i] >= 1
            && lc_arr@[i] < clip_arr@[i]
            && clip_arr@[i] as nat == ({
                let tc_i = (tc_lo@[i] as nat) + (sub_tc_arr@[i] as nat);
                let orig_i = tc_i * (clamped_sc@[i] as nat);
                let rem_i = (full_shape@[i] as nat - orig_i) as nat;
                if rem_i < clamped_sc@[i] as nat { rem_i } else { clamped_sc@[i] as nat }
            })
        ),
        slot_base as nat == dot_from(pre_stc_base, sstrides_nat, 0),
        row_in_tile as nat == dot_from(lc_pre_seq, pstrides_seq, 0),
        (row_in_tile as nat) < shape_suffix_prod(clip_pre_seq, 0),
        num_elems as nat == shape_suffix_prod(box_shape@, 0),
        (num_elems as nat) * (dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        (max_tile_elems as nat) == shape_suffix_prod(full_shape@, 0),
        (max_tile_elems as nat) * (dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        ((r as nat) + 1) * (box_shape@[full_shape@.len() - 1] as nat) <= num_elems as nat,
        packed_tiles@.len() as nat == shape_suffix_prod(sub_grid@, 0),
        box_packed_tiles_ok_spec(
            packed_tiles@, tile_raws, full_shape@, tc_lo@, sub_grid@, clamped_sc@, dtype,
        ),
    ensures
        ({
            let bw = dtype.byte_width_spec() as nat;
            let b_last = box_shape@[full_shape@.len() - 1] as nat;
            let elems = box_gathered_elems_spec(
                full_shape@, box_start@, box_shape@, tc_lo@, sub_grid@, clamped_sc@, tile_raws, num_elems,
            );
            let spec_out = u64_elems_to_le_bytes_spec(elems, dtype);
            final(buf)@ =~= old(buf)@
                + spec_out.subrange(((r as nat) * b_last * bw) as int, (((r as nat) + 1) * b_last * bw) as int)
        }),
{
    let ndim = full_shape.len();
    let n_tiles_exec = packed_tiles.len();
    let bw = dtype.byte_width();
    let f_last = full_shape[ndim - 1];
    let s_last = clamped_sc[ndim - 1];
    let b0_last = box_start[ndim - 1];
    let bl_last = box_shape[ndim - 1];
    let tcl_last = tc_lo[ndim - 1];
    let sg_last = sub_grid[ndim - 1];
    let ghost elems = box_gathered_elems_spec(
        full_shape@, box_start@, box_shape@, tc_lo@, sub_grid@, clamped_sc@, tile_raws, num_elems,
    );
    let ghost spec_out = u64_elems_to_le_bytes_spec(elems, dtype);
    let ghost bw_nat = dtype.byte_width_spec() as nat;
    let ghost row_base_nat: nat = (r as nat) * (bl_last as nat);

    proof {
        lemma_box_gathered_elems_len(
            full_shape@, box_start@, box_shape@, tc_lo@, sub_grid@, clamped_sc@, tile_raws, num_elems,
        );
        lemma_u64_elems_to_le_bytes_len(elems, dtype);
        assert(spec_out.len() == (num_elems as nat) * bw_nat);
        assert(row_base_nat + (bl_last as nat) == ((r as nat) + 1) * (bl_last as nat))
            by (nonlinear_arith)
            requires row_base_nat == (r as nat) * (bl_last as nat);
        assert((row_base_nat + 0nat) * bw_nat == row_base_nat * bw_nat
            && (row_base_nat + (bl_last as nat)) * bw_nat <= (num_elems as nat) * bw_nat)
            by (nonlinear_arith)
            requires row_base_nat + (bl_last as nat) <= num_elems as nat, bw_nat >= 1;
        let p0_init = (row_base_nat * bw_nat) as int;
        assert(buf@ =~= buf@ + spec_out.subrange(p0_init, p0_init));
    }

    let ghost start_buf = buf@;
    let mut c_sub: usize = 0;
    let mut col_pos: usize = 0;
    while c_sub < sg_last
        invariant
            0 <= c_sub <= sg_last,
            1 <= ndim <= 15,
            ndim == full_shape@.len(),
            box_start@.len() == ndim,
            box_shape@.len() == ndim,
            bstrides_nat.len() == ndim,
            tc_lo@.len() == ndim,
            sub_grid@.len() == ndim,
            sstrides_nat.len() == ndim,
            clamped_sc@.len() == ndim,
            pre_stc_base.len() == ndim,
            clip_pre_seq.len() == ndim - 1,
            lc_pre_seq.len() == ndim - 1,
            pstrides_seq.len() == ndim - 1,
            f_last == full_shape@[ndim - 1],
            s_last == clamped_sc@[ndim - 1],
            b0_last == box_start@[ndim - 1],
            bl_last == box_shape@[ndim - 1],
            tcl_last == tc_lo@[ndim - 1],
            sg_last == sub_grid@[ndim - 1],
            bw == dtype.byte_width_spec(),
            bw_nat == bw as nat,
            row_base_nat == (r as nat) * (bl_last as nat),
            ((r as nat) + 1) * (bl_last as nat) <= num_elems as nat,
            row_base_nat + (bl_last as nat) <= num_elems as nat,
            num_elems as nat == shape_suffix_prod(box_shape@, 0),
            (num_elems as nat) * bw_nat <= isize::MAX as nat,
            (max_tile_elems as nat) == shape_suffix_prod(full_shape@, 0),
            (max_tile_elems as nat) * bw_nat <= isize::MAX as nat,
            n_tiles_exec == packed_tiles@.len(),
            packed_tiles@.len() as nat == shape_suffix_prod(sub_grid@, 0),
            elems == box_gathered_elems_spec(
                full_shape@, box_start@, box_shape@, tc_lo@, sub_grid@, clamped_sc@, tile_raws, num_elems,
            ),
            elems.len() == num_elems as nat,
            spec_out == u64_elems_to_le_bytes_spec(elems, dtype),
            spec_out.len() == (num_elems as nat) * bw_nat,
            c_sub < sg_last ==> col_pos < bl_last,
            c_sub == 0 ==> col_pos == 0,
            (0 < c_sub && c_sub < sg_last) ==> (b0_last as nat) + (col_pos as nat)
                == ((tcl_last as nat) + (c_sub as nat)) * (s_last as nat),
            c_sub == sg_last ==> col_pos == bl_last,
            col_pos <= bl_last,
            forall|i: int| 0 <= i < ndim ==> #[trigger] bstrides_nat[i] == shape_suffix_prod(box_shape@, i + 1),
            forall|i: int| 0 <= i < ndim ==> #[trigger] sstrides_nat[i] == shape_suffix_prod(sub_grid@, i + 1),
            sstrides_nat[ndim - 1] == 1nat,
            pre_stc_base[ndim - 1] == 0nat,
            forall|i: int| 0 <= i < ndim - 1 ==> (
                #[trigger] pre_stc_base[i] == sub_tc_arr@[i] as nat
                && clip_pre_seq[i] == clip_arr@[i]
                && lc_pre_seq[i] == lc_arr@[i] as nat
            ),
            forall|i: int| 0 <= i < ndim - 1 ==>
                #[trigger] pstrides_seq[i] == shape_suffix_prod(clip_pre_seq, i + 1),
            forall|d: int| #![trigger full_shape@[d]] 0 <= d < ndim ==> (
                full_shape@[d] >= 1
                && 1 <= clamped_sc@[d] <= full_shape@[d]
                && box_shape@[d] >= 1
                && (box_start@[d] as nat) + (box_shape@[d] as nat) <= full_shape@[d] as nat
                && tc_lo@[d] == box_start@[d] / clamped_sc@[d]
                && sub_grid@[d] >= 1
                && (tc_lo@[d] as nat) + (sub_grid@[d] as nat) - 1
                    == (((box_start@[d] as nat) + (box_shape@[d] as nat) - 1) as nat) / (clamped_sc@[d] as nat)
            ),
            forall|i: int| 0 <= i < ndim - 1 ==> (
                #[trigger] bcoord@[i] < box_shape@[i]
                && bcoord@[i] as nat == coord_at(row_base_nat, box_shape@, i)
            ),
            forall|i: int| 0 <= i < ndim - 1 ==> (
                #[trigger] sub_tc_arr@[i] < sub_grid@[i]
                && (tc_lo@[i] as nat) + (sub_tc_arr@[i] as nat)
                    == nat_div((box_start@[i] as nat) + (bcoord@[i] as nat), clamped_sc@[i] as nat)
                && lc_arr@[i] as nat
                    == nat_mod((box_start@[i] as nat) + (bcoord@[i] as nat), clamped_sc@[i] as nat)
                && clip_arr@[i] >= 1
                && lc_arr@[i] < clip_arr@[i]
                && clip_arr@[i] as nat == ({
                    let tc_i = (tc_lo@[i] as nat) + (sub_tc_arr@[i] as nat);
                    let orig_i = tc_i * (clamped_sc@[i] as nat);
                    let rem_i = (full_shape@[i] as nat - orig_i) as nat;
                    if rem_i < clamped_sc@[i] as nat { rem_i } else { clamped_sc@[i] as nat }
                })
            ),
            slot_base as nat == dot_from(pre_stc_base, sstrides_nat, 0),
            row_in_tile as nat == dot_from(lc_pre_seq, pstrides_seq, 0),
            (row_in_tile as nat) < shape_suffix_prod(clip_pre_seq, 0),
            box_packed_tiles_ok_spec(
                packed_tiles@, tile_raws, full_shape@, tc_lo@, sub_grid@, clamped_sc@, dtype,
            ),
            buf@ =~= start_buf + spec_out.subrange(
                (row_base_nat * bw_nat) as int,
                ((row_base_nat + (col_pos as nat)) * bw_nat) as int,
            ),
        decreases sg_last - c_sub,
    {
        proof {
            lemma_box_row_seg_step(
                packed_tiles@,
                tile_raws,
                dtype,
                full_shape@,
                box_start@,
                box_shape@,
                bstrides_nat,
                tc_lo@,
                sub_grid@,
                sstrides_nat,
                clamped_sc@,
                bcoord@,
                sub_tc_arr@,
                pre_stc_base,
                clip_arr@,
                lc_arr@,
                clip_pre_seq,
                lc_pre_seq,
                pstrides_seq,
                slot_base,
                row_in_tile,
                r,
                c_sub,
                col_pos,
                num_elems,
                max_tile_elems,
            );
        }
        let _ = full_shape[ndim - 1];
        let gc_cur: usize = b0_last + col_pos;
        let tc_last: usize = tcl_last + c_sub;
        let orig_last: usize = tc_last * s_last;
        let rem_last: usize = f_last - orig_last;
        let clip_last: usize = if rem_last < s_last { rem_last } else { s_last };
        let loc_col0: usize = gc_cur - orig_last;
        let tile_rem: usize = clip_last - loc_col0;
        let box_rem: usize = bl_last - col_pos;
        let seg_len: usize = if tile_rem < box_rem { tile_rem } else { box_rem };
        let slot: usize = slot_base + c_sub;
        let loc_start: usize = row_in_tile * clip_last + loc_col0;
        let byte_off: usize = loc_start * bw;
        let byte_len: usize = seg_len * bw;

        let seg = vstd::slice::slice_subrange(
            packed_tiles[slot].as_slice(),
            byte_off,
            byte_off + byte_len,
        );
        buf.extend_from_slice(seg);
        proof {
            let q_start: nat = row_base_nat + (col_pos as nat);
            let p0: int = (row_base_nat * bw_nat) as int;
            let p1: int = (q_start * bw_nat) as int;
            let p2: int = ((q_start + (seg_len as nat)) * bw_nat) as int;
            let slen: int = spec_out.len() as int;
            assert(0 <= p0 && p0 <= p1 && p1 <= p2 && p2 <= slen) by (nonlinear_arith)
                requires
                    p0 == (row_base_nat * bw_nat) as int,
                    p1 == (q_start * bw_nat) as int,
                    p2 == ((q_start + (seg_len as nat)) * bw_nat) as int,
                    row_base_nat <= q_start,
                    q_start + (seg_len as nat) <= row_base_nat + (bl_last as nat),
                    row_base_nat + (bl_last as nat) <= num_elems as nat,
                    slen == ((num_elems as nat) * bw_nat) as int,
                    bw_nat >= 1;
            assert(seg@ =~= spec_out.subrange(p1, p2));
            assert(spec_out.subrange(p0, p1) + spec_out.subrange(p1, p2) =~= spec_out.subrange(p0, p2));
            assert((start_buf + spec_out.subrange(p0, p1)) + seg@
                =~= start_buf + (spec_out.subrange(p0, p1) + spec_out.subrange(p1, p2)));
        }
        col_pos = col_pos + seg_len;
        c_sub += 1;
    }
    proof {
        assert((row_base_nat + (bl_last as nat)) * bw_nat == ((r as nat) + 1) * (bl_last as nat) * bw_nat)
            by (nonlinear_arith)
            requires row_base_nat == (r as nat) * (bl_last as nat);
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(90))]
#[allow(clippy::too_many_arguments)]
fn append_box_row_from_packed(
    buf: &mut Vec<u8>,
    packed_tiles: &[Vec<u8>],
    dtype: Dtype,
    full_shape: &[usize],
    box_start: &[usize],
    box_shape: &[usize],
    tc_lo: &[usize],
    sub_grid: &[usize],
    sub_strides: &[usize],
    clamped_sc: &[usize],
    bcoord: &[usize; 15],
    r: usize,
    num_elems: usize,
    max_tile_elems: usize,
    Ghost(tile_raws): Ghost<Seq<Seq<u64>>>,
)
    requires
        1 <= full_shape@.len() <= 15,
        box_start@.len() == full_shape@.len(),
        box_shape@.len() == full_shape@.len(),
        tc_lo@.len() == full_shape@.len(),
        sub_grid@.len() == full_shape@.len(),
        sub_strides@.len() == full_shape@.len(),
        clamped_sc@.len() == full_shape@.len(),
        forall|d: int| #![trigger full_shape@[d]] 0 <= d < full_shape@.len() ==> (
            full_shape@[d] >= 1
            && 1 <= clamped_sc@[d] <= full_shape@[d]
            && box_shape@[d] >= 1
            && (box_start@[d] as nat) + (box_shape@[d] as nat) <= full_shape@[d] as nat
            && tc_lo@[d] == box_start@[d] / clamped_sc@[d]
            && sub_grid@[d] >= 1
            && (tc_lo@[d] as nat) + (sub_grid@[d] as nat) - 1
                == (((box_start@[d] as nat) + (box_shape@[d] as nat) - 1) as nat) / (clamped_sc@[d] as nat)
        ),
        forall|d: int| 0 <= d < full_shape@.len() ==>
            #[trigger] sub_strides@[d] as nat == shape_suffix_prod(sub_grid@, d + 1),
        num_elems as nat == shape_suffix_prod(box_shape@, 0),
        (num_elems as nat) * (dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        (max_tile_elems as nat) == shape_suffix_prod(full_shape@, 0),
        (max_tile_elems as nat) * (dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        ((r as nat) + 1) * (box_shape@[full_shape@.len() - 1] as nat) <= num_elems as nat,
        forall|d: int| 0 <= d < full_shape@.len() - 1 ==> (
            #[trigger] bcoord@[d] < box_shape@[d]
            && bcoord@[d] as nat
                == coord_at((r as nat) * (box_shape@[full_shape@.len() - 1] as nat), box_shape@, d)
        ),
        packed_tiles@.len() as nat == shape_suffix_prod(sub_grid@, 0),
        box_packed_tiles_ok_spec(
            packed_tiles@, tile_raws, full_shape@, tc_lo@, sub_grid@, clamped_sc@, dtype,
        ),
    ensures
        ({
            let bw = dtype.byte_width_spec() as nat;
            let b_last = box_shape@[full_shape@.len() - 1] as nat;
            let elems = box_gathered_elems_spec(
                full_shape@, box_start@, box_shape@, tc_lo@, sub_grid@, clamped_sc@, tile_raws, num_elems,
            );
            let spec_out = u64_elems_to_le_bytes_spec(elems, dtype);
            final(buf)@ =~= old(buf)@
                + spec_out.subrange(((r as nat) * b_last * bw) as int, (((r as nat) + 1) * b_last * bw) as int)
        }),
{
    let ndim = full_shape.len();
    let n_tiles_exec = packed_tiles.len();
    let ghost bstrides_nat = Seq::new(ndim as nat, |d: int| shape_suffix_prod(box_shape@, d + 1));
    let ghost sstrides_nat = Seq::new(ndim as nat, |d: int| shape_suffix_prod(sub_grid@, d + 1));
    proof {
        assert(shape_suffix_prod(sub_grid@, ndim as int) == 1nat);
        assert(sub_strides@[ndim - 1] == 1usize);
        assert forall|i: int| 0 <= i < ndim implies #[trigger] sub_grid@[i] >= 1 by {
            let _ = full_shape@[i];
        };
        lemma_suffix_prod_pos(sub_grid@, 0);
        assert(n_tiles_exec >= 1);
        lemma_dot_from_zeros(ndim as nat, sstrides_nat, 0);
        assert(Seq::new(ndim as nat, |i: int| if i < 0 { 0nat } else { 0nat })
            =~= Seq::new(ndim as nat, |_i: int| 0nat));
    }

    let mut sub_tc_arr: [usize; 15] = [0usize; 15];
    let mut lc_arr: [usize; 15] = [0usize; 15];
    let mut clip_arr: [usize; 15] = [1usize; 15];
    let mut slot_base: usize = 0;
    proof {
        assert(Seq::new(ndim as nat, |i: int| if i < 0 { sub_tc_arr@[i] as nat } else { 0nat })
            =~= Seq::new(ndim as nat, |_i: int| 0nat));
    }
    let mut d: usize = 0;
    while d < ndim - 1
        invariant
            0 <= d <= ndim - 1,
            1 <= ndim <= 15,
            ndim == full_shape@.len(),
            box_start@.len() == ndim,
            box_shape@.len() == ndim,
            tc_lo@.len() == ndim,
            sub_grid@.len() == ndim,
            sub_strides@.len() == ndim,
            clamped_sc@.len() == ndim,
            n_tiles_exec == packed_tiles@.len(),
            n_tiles_exec as nat == shape_suffix_prod(sub_grid@, 0),
            sstrides_nat == Seq::new(ndim as nat, |i: int| shape_suffix_prod(sub_grid@, i + 1)),
            forall|i: int| #![trigger full_shape@[i]] 0 <= i < ndim ==> (
                full_shape@[i] >= 1
                && 1 <= clamped_sc@[i] <= full_shape@[i]
                && box_shape@[i] >= 1
                && (box_start@[i] as nat) + (box_shape@[i] as nat) <= full_shape@[i] as nat
                && tc_lo@[i] == box_start@[i] / clamped_sc@[i]
                && sub_grid@[i] >= 1
                && (tc_lo@[i] as nat) + (sub_grid@[i] as nat) - 1
                    == (((box_start@[i] as nat) + (box_shape@[i] as nat) - 1) as nat) / (clamped_sc@[i] as nat)
            ),
            forall|i: int| 0 <= i < ndim ==> #[trigger] sub_strides@[i] as nat == shape_suffix_prod(sub_grid@, i + 1),
            forall|i: int| 0 <= i < ndim - 1 ==> #[trigger] bcoord@[i] < box_shape@[i],
            forall|i: int| 0 <= i < d ==> (
                #[trigger] sub_tc_arr@[i] < sub_grid@[i]
                && (tc_lo@[i] as nat) + (sub_tc_arr@[i] as nat)
                    == nat_div((box_start@[i] as nat) + (bcoord@[i] as nat), clamped_sc@[i] as nat)
                && lc_arr@[i] as nat
                    == nat_mod((box_start@[i] as nat) + (bcoord@[i] as nat), clamped_sc@[i] as nat)
                && clip_arr@[i] >= 1
                && clip_arr@[i] <= full_shape@[i]
                && lc_arr@[i] < clip_arr@[i]
                && clip_arr@[i] as nat == ({
                    let tc_i = (tc_lo@[i] as nat) + (sub_tc_arr@[i] as nat);
                    let orig_i = tc_i * (clamped_sc@[i] as nat);
                    let rem_i = (full_shape@[i] as nat - orig_i) as nat;
                    if rem_i < clamped_sc@[i] as nat { rem_i } else { clamped_sc@[i] as nat }
                })
            ),
            slot_base as nat == dot_from(
                Seq::new(ndim as nat, |i: int| if i < d { sub_tc_arr@[i] as nat } else { 0nat }),
                sstrides_nat,
                0,
            ),
            slot_base < n_tiles_exec,
        decreases (ndim - 1) - d,
    {
        let _ = full_shape[d];
        let b0 = box_start[d];
        let bc = bcoord[d];
        let bl = box_shape[d];
        let fd = full_shape[d];
        let sd = clamped_sc[d];
        let lo_d = tc_lo[d];
        let sg_d = sub_grid[d];
        let gc = b0 + bc;
        let tc = gc / sd;
        let lc = gc % sd;
        proof {
            let b_end: usize = ((b0 as nat) + (bl as nat) - 1) as usize;
            let hi_d: usize = b_end / sd;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(b0 as int, sd as int);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(gc as int, sd as int);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(b_end as int, sd as int);
            assert(b0 <= gc && gc <= b_end && b_end < fd) by (nonlinear_arith)
                requires gc == b0 + bc, bc < bl, bl >= 1, b_end == b0 + bl - 1, (b0 as nat) + (bl as nat) <= fd as nat;
            assert(lo_d <= tc && tc <= hi_d) by (nonlinear_arith)
                requires
                    b0 <= gc,
                    gc <= b_end,
                    sd >= 1,
                    b0 as int == (sd as int) * (lo_d as int) + ((b0 % sd) as int),
                    0 <= (b0 % sd) < sd,
                    gc as int == (sd as int) * (tc as int) + (lc as int),
                    0 <= lc < sd,
                    b_end as int == (sd as int) * (hi_d as int) + ((b_end % sd) as int),
                    0 <= (b_end % sd) < sd;
            assert(tc - lo_d < sg_d) by (nonlinear_arith)
                requires lo_d <= tc, tc <= hi_d, (lo_d as nat) + (sg_d as nat) - 1 == hi_d as nat, sg_d >= 1;
            assert((tc as nat) * (sd as nat) <= gc as nat && gc < fd && lc < fd - tc * sd) by (nonlinear_arith)
                requires gc as int == (sd as int) * (tc as int) + (lc as int), lc >= 0, gc < fd;
            reveal(nat_div);
            reveal(nat_mod);
        }
        let stc = tc - lo_d;
        let orig_d = tc * sd;
        let rem_d = fd - orig_d;
        let cl_d = if rem_d < sd { rem_d } else { sd };
        let ghost pre_stc = Seq::new(ndim as nat, |i: int| if i < d { sub_tc_arr@[i] as nat } else { 0nat });
        sub_tc_arr[d] = stc;
        lc_arr[d] = lc;
        clip_arr[d] = cl_d;
        let ss = sub_strides[d];
        proof {
            let post_stc = Seq::new(ndim as nat, |i: int| if i < d + 1 { sub_tc_arr@[i] as nat } else { 0nat });
            assert(post_stc =~= pre_stc.update(d as int, stc as nat));
            lemma_dot_from_update(pre_stc, sstrides_nat, 0, d as int, stc as nat);
            assert(pre_stc[d as int] == 0nat);
            assert(0nat * sstrides_nat[d as int] == 0nat) by (nonlinear_arith);
            assert forall|i: int| 0 <= i < ndim implies #[trigger] sub_grid@[i] >= 1 && post_stc[i] < sub_grid@[i] by {
                let _ = full_shape@[i];
            };
            lemma_mixed_radix_decode(post_stc, sub_grid@, 0);
            assert((slot_base as nat) + (stc as nat) * (ss as nat) == dot_from(post_stc, sstrides_nat, 0));
            assert((stc as nat) * (ss as nat) < n_tiles_exec as nat
                && (slot_base as nat) + (stc as nat) * (ss as nat) < n_tiles_exec as nat)
                by (nonlinear_arith)
                requires
                    (slot_base as nat) + (stc as nat) * (ss as nat) == dot_from(post_stc, sstrides_nat, 0),
                    dot_from(post_stc, sstrides_nat, 0) < n_tiles_exec as nat;
        }
        slot_base = slot_base + stc * ss;
        d += 1;
    }

    let ghost clip_pre_seq = Seq::new((ndim - 1) as nat, |i: int| clip_arr@[i]);
    let mut pstrides_arr: [usize; 15] = [1usize; 15];
    let mut cur_ps: usize = 1;
    let mut pd: usize = ndim - 1;
    proof {
        let clip_full_1 = clip_pre_seq.push(1usize);
        assert forall|i: int| 0 <= i < ndim implies clip_full_1[i] <= full_shape@[i] by {
            if i < ndim - 1 {
                let _ = sub_tc_arr@[i];
            } else {
                let _ = full_shape@[ndim - 1];
            }
        };
        lemma_suffix_prod_mono_pointwise(clip_full_1, full_shape@, 0);
        lemma_suffix_prod_scale_last(clip_full_1, 0);
        assert(clip_full_1.subrange(0, ndim - 1) =~= clip_pre_seq);
        assert(shape_suffix_prod(clip_pre_seq, 0) * 1nat == shape_suffix_prod(clip_pre_seq, 0)) by (nonlinear_arith);
        assert(shape_suffix_prod(clip_pre_seq, 0) <= max_tile_elems as nat);
        assert forall|i: int| 0 <= i < clip_pre_seq.len() implies #[trigger] clip_pre_seq[i] >= 1 by {
            let _ = sub_tc_arr@[i];
        };
        lemma_suffix_prod_pos(clip_pre_seq, 0);
    }
    while pd > 0
        invariant
            0 <= pd <= ndim - 1,
            1 <= ndim <= 15,
            clip_pre_seq == Seq::new((ndim - 1) as nat, |i: int| clip_arr@[i]),
            forall|i: int| 0 <= i < ndim - 1 ==> #[trigger] clip_pre_seq[i] >= 1 && clip_pre_seq[i] <= full_shape@[i],
            1nat <= shape_suffix_prod(clip_pre_seq, 0) <= max_tile_elems as nat,
            cur_ps as nat == shape_suffix_prod(clip_pre_seq, pd as int),
            cur_ps <= max_tile_elems,
            forall|i: int| pd <= i < ndim - 1 ==>
                #[trigger] pstrides_arr@[i] as nat == shape_suffix_prod(clip_pre_seq, i + 1),
        decreases pd,
    {
        pd -= 1;
        pstrides_arr[pd] = cur_ps;
        let c_pd = clip_arr[pd];
        proof {
            lemma_suffix_prod_div_by_tail(clip_pre_seq, 0, pd as int);
            let q = shape_suffix_prod(clip_pre_seq, 0) / shape_suffix_prod(clip_pre_seq, pd as int);
            assert(q >= 1) by (nonlinear_arith)
                requires
                    shape_suffix_prod(clip_pre_seq, 0) == q * shape_suffix_prod(clip_pre_seq, pd as int),
                    shape_suffix_prod(clip_pre_seq, 0) >= 1,
                    shape_suffix_prod(clip_pre_seq, pd as int) >= 1;
            assert((c_pd as nat) * (cur_ps as nat) <= shape_suffix_prod(clip_pre_seq, 0)) by (nonlinear_arith)
                requires
                    shape_suffix_prod(clip_pre_seq, 0) == q * ((c_pd as nat) * (cur_ps as nat)),
                    q >= 1;
        }
        cur_ps = c_pd * cur_ps;
    }

    let ghost pstrides_seq = Seq::new((ndim - 1) as nat, |i: int| pstrides_arr@[i] as nat);
    let ghost lc_pre_seq = Seq::new((ndim - 1) as nat, |i: int| lc_arr@[i] as nat);
    let mut row_in_tile: usize = 0;
    let mut rd: usize = 0;
    proof {
        assert(pstrides_seq =~= Seq::new((ndim - 1) as nat, |i: int| shape_suffix_prod(clip_pre_seq, i + 1)));
        assert forall|i: int| 0 <= i < clip_pre_seq.len() implies
            #[trigger] clip_pre_seq[i] >= 1 && lc_pre_seq[i] < clip_pre_seq[i]
        by {
            let _ = sub_tc_arr@[i];
        };
        lemma_mixed_radix_decode(lc_pre_seq, clip_pre_seq, 0);
        lemma_dot_from_zeros((ndim - 1) as nat, pstrides_seq, 0);
        assert(Seq::new((ndim - 1) as nat, |i: int| if i < 0 { lc_pre_seq[i] } else { 0nat })
            =~= Seq::new((ndim - 1) as nat, |_i: int| 0nat));
    }
    while rd < ndim - 1
        invariant
            0 <= rd <= ndim - 1,
            1 <= ndim <= 15,
            clip_pre_seq.len() == ndim - 1,
            lc_pre_seq.len() == ndim - 1,
            pstrides_seq.len() == ndim - 1,
            lc_pre_seq == Seq::new((ndim - 1) as nat, |i: int| lc_arr@[i] as nat),
            pstrides_seq == Seq::new((ndim - 1) as nat, |i: int| pstrides_arr@[i] as nat),
            pstrides_seq == Seq::new((ndim - 1) as nat, |i: int| shape_suffix_prod(clip_pre_seq, i + 1)),
            forall|i: int| 0 <= i < clip_pre_seq.len() ==> #[trigger] clip_pre_seq[i] >= 1 && lc_pre_seq[i] < clip_pre_seq[i],
            shape_suffix_prod(clip_pre_seq, 0) <= max_tile_elems as nat,
            dot_from(lc_pre_seq, pstrides_seq, 0) < shape_suffix_prod(clip_pre_seq, 0),
            row_in_tile as nat == dot_from(
                Seq::new((ndim - 1) as nat, |i: int| if i < rd { lc_pre_seq[i] } else { 0nat }),
                pstrides_seq,
                0,
            ),
            row_in_tile < max_tile_elems,
        decreases (ndim - 1) - rd,
    {
        let ghost pre_l = Seq::new((ndim - 1) as nat, |i: int| if i < rd { lc_pre_seq[i] } else { 0nat });
        let lv = lc_arr[rd];
        let pv = pstrides_arr[rd];
        proof {
            let post_l = Seq::new((ndim - 1) as nat, |i: int| if i < rd + 1 { lc_pre_seq[i] } else { 0nat });
            assert(post_l =~= pre_l.update(rd as int, lv as nat));
            lemma_dot_from_update(pre_l, pstrides_seq, 0, rd as int, lv as nat);
            assert(pre_l[rd as int] == 0nat);
            assert(0nat * pstrides_seq[rd as int] == 0nat) by (nonlinear_arith);
            assert forall|i: int| 0 <= i < clip_pre_seq.len() implies #[trigger] clip_pre_seq[i] >= 1 && post_l[i] < clip_pre_seq[i] by {};
            lemma_mixed_radix_decode(post_l, clip_pre_seq, 0);
            assert((row_in_tile as nat) + (lv as nat) * (pv as nat) == dot_from(post_l, pstrides_seq, 0));
            assert((lv as nat) * (pv as nat) < max_tile_elems as nat
                && (row_in_tile as nat) + (lv as nat) * (pv as nat) < max_tile_elems as nat)
                by (nonlinear_arith)
                requires
                    (row_in_tile as nat) + (lv as nat) * (pv as nat) == dot_from(post_l, pstrides_seq, 0),
                    dot_from(post_l, pstrides_seq, 0) < shape_suffix_prod(clip_pre_seq, 0),
                    shape_suffix_prod(clip_pre_seq, 0) <= max_tile_elems as nat;
        }
        row_in_tile = row_in_tile + lv * pv;
        rd += 1;
    }

    let ghost pre_stc_base = Seq::new(ndim as nat, |i: int| if i < ndim - 1 { sub_tc_arr@[i] as nat } else { 0nat });
    proof {
        assert(Seq::new((ndim - 1) as nat, |i: int| if i < ndim - 1 { lc_pre_seq[i] } else { 0nat }) =~= lc_pre_seq);
        assert(row_in_tile as nat == dot_from(lc_pre_seq, pstrides_seq, 0));
    }

    append_box_row_segments_from_packed(
        buf,
        packed_tiles,
        dtype,
        full_shape,
        box_start,
        box_shape,
        tc_lo,
        sub_grid,
        clamped_sc,
        bcoord,
        &sub_tc_arr,
        &lc_arr,
        &clip_arr,
        slot_base,
        row_in_tile,
        r,
        num_elems,
        max_tile_elems,
        Ghost(tile_raws),
        Ghost(bstrides_nat),
        Ghost(sstrides_nat),
        Ghost(pre_stc_base),
        Ghost(clip_pre_seq),
        Ghost(lc_pre_seq),
        Ghost(pstrides_seq),
    );
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(45))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_box_rows_from_packed(
    packed_tiles: &[Vec<u8>],
    dtype: Dtype,
    full_shape: &[usize],
    box_start: &[usize],
    box_shape: &[usize],
    tc_lo: &[usize],
    sub_grid: &[usize],
    sub_strides: &[usize],
    clamped_sc: &[usize],
    num_elems: usize,
    max_tile_elems: usize,
    Ghost(tile_raws): Ghost<Seq<Seq<u64>>>,
) -> (out: Vec<u8>)
    requires
        1 <= full_shape@.len() <= 15,
        box_start@.len() == full_shape@.len(),
        box_shape@.len() == full_shape@.len(),
        tc_lo@.len() == full_shape@.len(),
        sub_grid@.len() == full_shape@.len(),
        sub_strides@.len() == full_shape@.len(),
        clamped_sc@.len() == full_shape@.len(),
        forall|d: int| #![trigger full_shape@[d]] 0 <= d < full_shape@.len() ==> (
            full_shape@[d] >= 1
            && 1 <= clamped_sc@[d] <= full_shape@[d]
            && box_shape@[d] >= 1
            && (box_start@[d] as nat) + (box_shape@[d] as nat) <= full_shape@[d] as nat
            && tc_lo@[d] == box_start@[d] / clamped_sc@[d]
            && sub_grid@[d] >= 1
            && (tc_lo@[d] as nat) + (sub_grid@[d] as nat) - 1
                == (((box_start@[d] as nat) + (box_shape@[d] as nat) - 1) as nat) / (clamped_sc@[d] as nat)
        ),
        forall|d: int| 0 <= d < full_shape@.len() ==>
            #[trigger] sub_strides@[d] as nat == shape_suffix_prod(sub_grid@, d + 1),
        num_elems > 0,
        num_elems as nat == shape_suffix_prod(box_shape@, 0),
        (num_elems as nat) * (dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        (max_tile_elems as nat) == shape_suffix_prod(full_shape@, 0),
        (max_tile_elems as nat) * (dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        packed_tiles@.len() as nat == shape_suffix_prod(sub_grid@, 0),
        box_packed_tiles_ok_spec(
            packed_tiles@, tile_raws, full_shape@, tc_lo@, sub_grid@, clamped_sc@, dtype,
        ),
    ensures
        out@.len() == num_elems * dtype.byte_width_spec(),
        out@ =~= u64_elems_to_le_bytes_spec(
            box_gathered_elems_spec(
                full_shape@, box_start@, box_shape@, tc_lo@, sub_grid@, clamped_sc@, tile_raws, num_elems,
            ),
            dtype,
        ),
{
    let ndim = full_shape.len();
    let bw = dtype.byte_width();
    let total_bytes = num_elems * bw;
    let bl_last = box_shape[ndim - 1];
    let ghost bl_last_nat = bl_last as nat;
    let ghost bw_nat = dtype.byte_width_spec() as nat;
    let ghost bstrides_nat = Seq::new(ndim as nat, |d: int| shape_suffix_prod(box_shape@, d + 1));
    let ghost elems = box_gathered_elems_spec(
        full_shape@, box_start@, box_shape@, tc_lo@, sub_grid@, clamped_sc@, tile_raws, num_elems,
    );
    let ghost spec_out = u64_elems_to_le_bytes_spec(elems, dtype);

    proof {
        let _ = full_shape@[ndim - 1];
        lemma_box_gathered_elems_len(
            full_shape@, box_start@, box_shape@, tc_lo@, sub_grid@, clamped_sc@, tile_raws, num_elems,
        );
        lemma_u64_elems_to_le_bytes_len(elems, dtype);
        assert(spec_out.len() == (num_elems as nat) * bw_nat);
        lemma_suffix_prod_scale_last(box_shape@, 0);
        let pre = box_shape@.subrange(0, ndim - 1);
        let nr_nat = shape_suffix_prod(pre, 0);
        assert(num_elems as nat == nr_nat * bl_last_nat);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            num_elems as int,
            bl_last as int,
            nr_nat as int,
            0,
        );
        assert forall|i: int| 0 <= i < pre.len() implies pre[i] >= 1 by {
            let _ = full_shape@[i];
        };
        lemma_suffix_prod_pos(pre, 0);
        assert((num_elems / bl_last) as nat == nr_nat && nr_nat >= 1);
    }
    let num_rows: usize = num_elems / bl_last;
    let mut out: Vec<u8> = Vec::with_capacity(total_bytes);
    let mut bcoord: [usize; 15] = [0usize; 15];
    proof {
        assert(0nat * bl_last_nat == 0nat && 0nat * bw_nat == 0nat) by (nonlinear_arith);
        assert forall|i: int| 0 <= i < ndim implies #[trigger] box_shape@[i] >= 1 by {
            let _ = full_shape@[i];
        };
        lemma_coord_at_row_col(box_shape@, bstrides_nat, 0nat, 0nat);
        assert forall|i: int| 0 <= i < ndim - 1 implies (
            #[trigger] bcoord@[i] < box_shape@[i]
            && bcoord@[i] as nat == coord_at(0nat, box_shape@, i)
        ) by {
            let _ = full_shape@[i];
            assert(coord_at(0nat, box_shape@, i) == 0nat) by {
                lemma_suffix_prod_pos(box_shape@, i + 1);
                assert(0nat / shape_suffix_prod(box_shape@, i + 1) == 0nat);
                assert(0nat % (box_shape@[i] as nat) == 0nat);
            };
        };
        assert(out@ =~= spec_out.subrange(0, 0));
    }

    let mut r: usize = 0;
    while r < num_rows
        invariant
            0 <= r <= num_rows,
            1 <= ndim <= 15,
            ndim == full_shape@.len(),
            box_start@.len() == ndim,
            box_shape@.len() == ndim,
            tc_lo@.len() == ndim,
            sub_grid@.len() == ndim,
            sub_strides@.len() == ndim,
            clamped_sc@.len() == ndim,
            bl_last == box_shape@[ndim - 1],
            bl_last_nat == bl_last as nat,
            bw_nat == dtype.byte_width_spec() as nat,
            (num_rows as nat) * bl_last_nat == num_elems as nat,
            num_elems as nat == shape_suffix_prod(box_shape@, 0),
            (num_elems as nat) * bw_nat <= isize::MAX as nat,
            (max_tile_elems as nat) == shape_suffix_prod(full_shape@, 0),
            (max_tile_elems as nat) * bw_nat <= isize::MAX as nat,
            bstrides_nat == Seq::new(ndim as nat, |i: int| shape_suffix_prod(box_shape@, i + 1)),
            forall|d: int| #![trigger full_shape@[d]] 0 <= d < ndim ==> (
                full_shape@[d] >= 1
                && 1 <= clamped_sc@[d] <= full_shape@[d]
                && box_shape@[d] >= 1
                && (box_start@[d] as nat) + (box_shape@[d] as nat) <= full_shape@[d] as nat
                && tc_lo@[d] == box_start@[d] / clamped_sc@[d]
                && sub_grid@[d] >= 1
                && (tc_lo@[d] as nat) + (sub_grid@[d] as nat) - 1
                    == (((box_start@[d] as nat) + (box_shape@[d] as nat) - 1) as nat) / (clamped_sc@[d] as nat)
            ),
            forall|d: int| 0 <= d < ndim ==>
                #[trigger] sub_strides@[d] as nat == shape_suffix_prod(sub_grid@, d + 1),
            packed_tiles@.len() as nat == shape_suffix_prod(sub_grid@, 0),
            box_packed_tiles_ok_spec(
                packed_tiles@, tile_raws, full_shape@, tc_lo@, sub_grid@, clamped_sc@, dtype,
            ),
            elems == box_gathered_elems_spec(
                full_shape@, box_start@, box_shape@, tc_lo@, sub_grid@, clamped_sc@, tile_raws, num_elems,
            ),
            spec_out == u64_elems_to_le_bytes_spec(elems, dtype),
            spec_out.len() == (num_elems as nat) * bw_nat,
            r < num_rows ==> (
                bcoord@[ndim - 1] == 0
                && forall|i: int| 0 <= i < ndim - 1 ==> (
                    #[trigger] bcoord@[i] < box_shape@[i]
                    && bcoord@[i] as nat == coord_at((r as nat) * bl_last_nat, box_shape@, i)
                )
            ),
            out@ =~= spec_out.subrange(0, ((r as nat) * bl_last_nat * bw_nat) as int),
        decreases num_rows - r,
    {
        proof {
            assert(((r as nat) + 1) * bl_last_nat <= num_elems as nat)
                by (nonlinear_arith)
                requires r < num_rows, (num_rows as nat) * bl_last_nat == num_elems as nat;
        }
        let ghost pre_out = out@;
        append_box_row_from_packed(
            &mut out,
            packed_tiles,
            dtype,
            full_shape,
            box_start,
            box_shape,
            tc_lo,
            sub_grid,
            sub_strides,
            clamped_sc,
            &bcoord,
            r,
            num_elems,
            max_tile_elems,
            Ghost(tile_raws),
        );
        proof {
            let p1 = ((r as nat) * bl_last_nat * bw_nat) as int;
            let p2 = (((r as nat) + 1) * bl_last_nat * bw_nat) as int;
            let slen = spec_out.len() as int;
            assert(0 <= p1 && p1 <= p2 && p2 <= slen) by (nonlinear_arith)
                requires
                    p1 == ((r as nat) * bl_last_nat * bw_nat) as int,
                    p2 == (((r as nat) + 1) * bl_last_nat * bw_nat) as int,
                    ((r as nat) + 1) * bl_last_nat <= num_elems as nat,
                    slen == ((num_elems as nat) * bw_nat) as int,
                    bw_nat >= 1;
            assert(pre_out =~= spec_out.subrange(0, p1));
            assert(out@ =~= spec_out.subrange(0, p1) + spec_out.subrange(p1, p2));
            assert(spec_out.subrange(0, p1) + spec_out.subrange(p1, p2) =~= spec_out.subrange(0, p2));
        }

        if r + 1 < num_rows {
            proof {
                if ndim == 1 {
                    assert(shape_suffix_prod(box_shape@, 1) == 1nat);
                    assert(num_elems as nat == bl_last_nat * 1nat);
                    assert(num_rows == 1) by (nonlinear_arith)
                        requires (num_rows as nat) * bl_last_nat == bl_last_nat * 1nat, bl_last_nat >= 1;
                    assert(false);
                }
                assert(ndim >= 2);
                let _ = full_shape@[ndim - 1];
                assert forall|i: int| 0 <= i < ndim implies #[trigger] box_shape@[i] >= 1 by {
                    let _ = full_shape@[i];
                };
                assert(((r as nat) + 1) * bl_last_nat < num_elems as nat) by (nonlinear_arith)
                    requires r + 1 < num_rows, (num_rows as nat) * bl_last_nat == num_elems as nat, bl_last_nat >= 1;
                lemma_coord_at_row_col(box_shape@, bstrides_nat, r as nat, 0nat);
                assert(coord_at((r as nat) * bl_last_nat, box_shape@, ndim - 1) == 0nat);
            }
            let ghost prev_c = Seq::new(ndim as nat, |i: int| bcoord@[i] as nat);
            proof {
                assert forall|i: int| 0 <= i < ndim implies
                    #[trigger] box_shape@[i] >= 1
                    && prev_c[i] < box_shape@[i]
                    && prev_c[i] == coord_at((r as nat) * bl_last_nat, box_shape@, i)
                by {
                    let _ = full_shape@[i];
                    if i < ndim - 1 {
                        let _ = bcoord@[i];
                    }
                };
            }
            let mut sd: usize = ndim - 1;
            let mut stepped: bool = false;
            while sd > 0 && !stepped
                invariant
                    0 <= sd <= ndim - 1,
                    2 <= ndim <= 15,
                    ndim == box_shape@.len(),
                    bl_last == box_shape@[ndim - 1],
                    bl_last_nat == bl_last as nat,
                    bstrides_nat.len() == ndim,
                    bstrides_nat == Seq::new(ndim as nat, |i: int| shape_suffix_prod(box_shape@, i + 1)),
                    bcoord@[ndim - 1] == 0,
                    prev_c.len() == ndim,
                    forall|i: int| #![auto] 0 <= i < ndim ==> box_shape@[i] >= 1 && prev_c[i] < box_shape@[i],
                    forall|i: int| 0 <= i < ndim ==> #[trigger] box_shape@[i] >= 1,
                    forall|i: int| #![auto] 0 <= i < ndim ==> prev_c[i] == coord_at((r as nat) * (box_shape@[ndim - 1] as nat), box_shape@, i),
                    prev_c[ndim - 1] == 0nat,
                    ((r as nat) + 1) * bl_last_nat < shape_suffix_prod(box_shape@, 0),
                    !stepped ==> (
                        (forall|i: int| 0 <= i < sd ==> #[trigger] bcoord@[i] as nat == prev_c[i])
                        && (forall|i: int| sd <= i < ndim - 1 ==> #[trigger] bcoord@[i] == 0usize)
                        && (forall|i: int| sd <= i < ndim - 1 ==> #[trigger] prev_c[i] == (box_shape@[i] - 1) as nat)
                    ),
                    stepped ==> (
                        forall|i: int| 0 <= i < ndim ==> (
                            #[trigger] bcoord@[i] < box_shape@[i]
                            && bcoord@[i] as nat == coord_at(((r as nat) + 1) * bl_last_nat, box_shape@, i)
                        )
                    ),
                decreases sd + (if stepped { 0usize } else { 1usize }),
            {
                sd -= 1;
                if bcoord[sd] < box_shape[sd] - 1 {
                    let ghost before_step = bcoord@;
                    bcoord[sd] = bcoord[sd] + 1;
                    stepped = true;
                    proof {
                        lemma_odometer_next_row(prev_c, box_shape@, bstrides_nat, r as nat, sd as int);
                        let next_c = Seq::new(ndim as nat, |i: int|
                            if i < sd as int { prev_c[i] } else if i == sd as int { prev_c[sd as int] + 1 } else { 0nat });
                        assert forall|i: int| 0 <= i < ndim implies
                            #[trigger] bcoord@[i] < box_shape@[i]
                            && bcoord@[i] as nat == coord_at(((r as nat) + 1) * bl_last_nat, box_shape@, i)
                        by {
                            if i < sd as int {
                                assert(before_step[i] as nat == prev_c[i]);
                                assert(bcoord@[i] == before_step[i]);
                            } else if i == sd as int {
                                assert(before_step[sd as int] as nat == prev_c[sd as int]);
                            } else if i < ndim - 1 {
                                assert(before_step[i] == 0usize);
                                assert(bcoord@[i] == before_step[i]);
                            } else {
                                assert(before_step[ndim - 1] == 0usize);
                                assert(bcoord@[ndim - 1] == 0usize);
                            }
                            assert(bcoord@[i] as nat == next_c[i]);
                        };
                    }
                } else {
                    proof {
                        assert(prev_c[sd as int] == (box_shape@[sd as int] - 1) as nat);
                    }
                    bcoord[sd] = 0;
                }
            }
            if !stepped {
                proof {
                    let end_idx: nat = ((r as nat) * bl_last_nat + bl_last_nat - 1) as nat;
                    let tot_sp: nat = shape_suffix_prod(box_shape@, 0);
                    assert(end_idx < tot_sp) by (nonlinear_arith)
                        requires
                            end_idx == (r as nat) * bl_last_nat + bl_last_nat - 1,
                            bl_last_nat >= 1,
                            ((r as nat) + 1) * bl_last_nat < tot_sp;
                    lemma_coord_at_row_col(box_shape@, bstrides_nat, r as nat, (bl_last - 1) as nat);
                    let end_c = Seq::new(ndim as nat, |i: int| coord_at(end_idx, box_shape@, i));
                    assert forall|i: int| 0 <= i < ndim implies end_c[i] == (box_shape@[i] - 1) as nat by {
                        if i < ndim - 1 {
                            assert(end_c[i] == prev_c[i]);
                        }
                    };
                    lemma_odometer_tail_max(end_c, box_shape@, 0);
                    lemma_mixed_radix_reconstruct(end_idx, box_shape@, 0);
                    vstd::arithmetic::div_mod::lemma_small_mod(end_idx, tot_sp);
                    assert(end_idx + 1 == tot_sp);
                    assert(end_idx + 1 == ((r as nat) + 1) * bl_last_nat) by (nonlinear_arith)
                        requires end_idx == (r as nat) * bl_last_nat + bl_last_nat - 1, bl_last_nat >= 1;
                    assert(false);
                }
            }
        }
        r += 1;
    }

    proof {
        assert((num_rows as nat) * bl_last_nat * bw_nat == (num_elems as nat) * bw_nat)
            by (nonlinear_arith)
            requires (num_rows as nat) * bl_last_nat == num_elems as nat;
        assert(spec_out.subrange(0, spec_out.len() as int) =~= spec_out);
    }
    out
}

/// Right-aligned NumPy broadcast shape of `map_shape` padded on the left with `1`s to length `ndim`.
pub open spec fn padded_map_shape_spec(map_shape: Seq<usize>, ndim: nat) -> Seq<usize> {
    let pad: int = (ndim as int) - (map_shape.len() as int);
    Seq::new(ndim, |d: int| if d < pad { 1usize } else { map_shape[d - pad] })
}

/// Pure spec: NumPy right-aligned broadcast compatibility of `map_shape` onto `shape`.
pub open spec fn broadcast_shape_compatible_spec(map_shape: Seq<usize>, shape: Seq<usize>) -> bool {
    let ps = padded_map_shape_spec(map_shape, shape.len());
    map_shape.len() <= shape.len()
        && forall|d: int| 0 <= d < shape.len() ==> (#[trigger] ps[d] == shape[d] || ps[d] == 1usize)
}

/// Pure spec: broadcasted ND coordinate in `padded_map_shape_spec(map_shape, shape.len())` for global element `g`.
pub open spec fn broadcast_coord_spec(map_shape: Seq<usize>, shape: Seq<usize>, g: nat) -> Seq<nat> {
    let ps = padded_map_shape_spec(map_shape, shape.len());
    Seq::new(shape.len(), |d: int| if ps[d] == 1usize { 0nat } else { coord_at(g, shape, d) })
}

/// Pure spec: flat C-contiguous element index in `map_shape` corresponding to global element `g` of `shape`.
pub open spec fn broadcast_flat_idx_spec(map_shape: Seq<usize>, shape: Seq<usize>, g: nat) -> nat {
    let ps = padded_map_shape_spec(map_shape, shape.len());
    let pstrides = Seq::new(ps.len(), |d: int| shape_suffix_prod(ps, d + 1));
    dot_from(broadcast_coord_spec(map_shape, shape, g), pstrides, 0)
}

proof fn lemma_padded_suffix_prod_tail(map_shape: Seq<usize>, ndim: nat, d: int)
    requires
        map_shape.len() <= ndim,
        (ndim as int) - (map_shape.len() as int) <= d <= ndim as int,
    ensures
        shape_suffix_prod(padded_map_shape_spec(map_shape, ndim), d)
            == shape_suffix_prod(map_shape, d - ((ndim as int) - (map_shape.len() as int))),
    decreases (ndim as int) - d,
{
    let ps = padded_map_shape_spec(map_shape, ndim);
    let pad: int = (ndim as int) - (map_shape.len() as int);
    if d == ndim as int {
    } else {
        lemma_padded_suffix_prod_tail(map_shape, ndim, d + 1);
        assert(ps[d] == map_shape[d - pad]);
    }
}

proof fn lemma_padded_suffix_prod_ones(map_shape: Seq<usize>, ndim: nat, d: int)
    requires
        map_shape.len() <= ndim,
        0 <= d <= (ndim as int) - (map_shape.len() as int),
    ensures
        shape_suffix_prod(padded_map_shape_spec(map_shape, ndim), d)
            == shape_suffix_prod(map_shape, 0),
    decreases ((ndim as int) - (map_shape.len() as int)) - d,
{
    let ps = padded_map_shape_spec(map_shape, ndim);
    let pad: int = (ndim as int) - (map_shape.len() as int);
    if d == pad {
        lemma_padded_suffix_prod_tail(map_shape, ndim, pad);
    } else {
        lemma_padded_suffix_prod_ones(map_shape, ndim, d + 1);
        assert(ps[d] == 1usize);
        assert(1nat * shape_suffix_prod(ps, d + 1) == shape_suffix_prod(ps, d + 1));
    }
}

pub proof fn lemma_padded_map_shape_prod(map_shape: Seq<usize>, ndim: nat)
    requires
        map_shape.len() <= ndim,
    ensures
        shape_suffix_prod(padded_map_shape_spec(map_shape, ndim), 0)
            == shape_suffix_prod(map_shape, 0),
        shape_prod_spec(padded_map_shape_spec(map_shape, ndim), ndim as int)
            == shape_prod_spec(map_shape, map_shape.len() as int),
{
    let ps = padded_map_shape_spec(map_shape, ndim);
    lemma_padded_suffix_prod_ones(map_shape, ndim, 0);
    lemma_shape_prod_eq_suffix_prod(ps);
    lemma_shape_prod_eq_suffix_prod(map_shape);
}

pub proof fn lemma_broadcast_flat_idx_lt_prod(map_shape: Seq<usize>, shape: Seq<usize>, g: nat)
    requires
        broadcast_shape_compatible_spec(map_shape, shape),
        shape_prod_spec(shape, shape.len() as int) > 0,
        g < shape_prod_spec(shape, shape.len() as int),
    ensures
        shape_prod_spec(map_shape, map_shape.len() as int) > 0,
        broadcast_flat_idx_spec(map_shape, shape, g)
            < shape_prod_spec(map_shape, map_shape.len() as int),
{
    let ndim = shape.len();
    let ps = padded_map_shape_spec(map_shape, ndim);
    crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape, ndim as int);
    lemma_shape_prod_eq_suffix_prod(shape);
    lemma_padded_map_shape_prod(map_shape, ndim);
    assert forall|d: int| 0 <= d < ndim implies #[trigger] ps[d] >= 1 by {
        assert(shape[d] >= 1);
    };
    lemma_suffix_prod_pos(ps, 0);
    let bc = broadcast_coord_spec(map_shape, shape, g);
    let pstrides = Seq::new(ps.len(), |d: int| shape_suffix_prod(ps, d + 1));
    assert forall|k: int| 0 <= k < ps.len() implies (
        #[trigger] ps[k] >= 1
        && bc[k] < ps[k] as nat
        && pstrides[k] == shape_suffix_prod(ps, k + 1)
    ) by {
        assert(shape[k] >= 1);
        if ps[k] == 1usize {
            assert(bc[k] == 0nat);
        } else {
            assert(ps[k] == shape[k]);
            lemma_suffix_prod_pos(shape, k + 1);
            let st = shape_suffix_prod(shape, k + 1);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod((g / st) as int, shape[k] as int);
            assert((g / st) % (shape[k] as nat) < shape[k] as nat);
        }
    };
    lemma_dot_lt_suffix_prod(bc, ps, pstrides, 0);
    lemma_shape_prod_eq_suffix_prod(ps);
    lemma_shape_prod_eq_suffix_prod(map_shape);
    assert(shape_suffix_prod(ps, 0) == shape_prod_spec(map_shape, map_shape.len() as int));
}

proof fn lemma_dot_lt_suffix_prod(bc: Seq<nat>, ps: Seq<usize>, pstrides: Seq<nat>, d: int)
    requires
        bc.len() == ps.len(),
        pstrides.len() == ps.len(),
        0 <= d <= ps.len(),
        forall|k: int| d <= k < ps.len() ==> (
            #[trigger] ps[k] >= 1
            && bc[k] < ps[k] as nat
            && pstrides[k] == shape_suffix_prod(ps, k + 1)
        ),
    ensures
        dot_from(bc, pstrides, d) < shape_suffix_prod(ps, d),
    decreases ps.len() - d,
{
    if d == ps.len() {
        assert(dot_from(bc, pstrides, d) == 0nat);
        assert(shape_suffix_prod(ps, d) == 1nat);
    } else {
        lemma_dot_lt_suffix_prod(bc, ps, pstrides, d + 1);
        let tail = dot_from(bc, pstrides, d + 1);
        let st = shape_suffix_prod(ps, d + 1);
        let pd = ps[d] as nat;
        let cd = bc[d];
        assert(pstrides[d] == st);
        assert(cd * st + tail < pd * st) by (nonlinear_arith)
            requires cd < pd, pd >= 1, tail < st;
    }
}

/// Validate `map_shape` broadcast compatibility against `shape` and byte length `map_f64_le`,
/// returning `(padded_shape, padded_strides, map_elems)`.
pub(crate) fn validate_broadcast_map_shape_verified(
    map_shape: &[usize],
    shape: &[usize],
    map_f64_le: &[u8],
) -> (res: Result<(Vec<usize>, Vec<usize>, usize), LpcodecError>)
    requires
        shape@.len() <= 15,
    ensures
        !broadcast_shape_compatible_spec(map_shape@, shape@) ==> res.is_err(),
        (broadcast_shape_compatible_spec(map_shape@, shape@)
            && shape_prod_spec(map_shape@, map_shape@.len() as int) <= (usize::MAX / 8) as nat
            && map_f64_le@.len() != shape_prod_spec(map_shape@, map_shape@.len() as int) * 8)
            ==> res.is_err(),
        (broadcast_shape_compatible_spec(map_shape@, shape@)
            && shape_prod_spec(map_shape@, map_shape@.len() as int) <= (usize::MAX / 8) as nat
            && (forall|k: int| 0 <= k < map_shape@.len() ==> #[trigger] map_shape@[k] <= u32::MAX as usize)
            && map_f64_le@.len() == shape_prod_spec(map_shape@, map_shape@.len() as int) * 8)
            ==> res.is_ok(),
        match res {
            Ok((ps_vec, pstrides_vec, map_elems)) => {
                broadcast_shape_compatible_spec(map_shape@, shape@)
                && ps_vec@ == padded_map_shape_spec(map_shape@, shape@.len())
                && ps_vec@.len() == shape@.len()
                && pstrides_vec@.len() == shape@.len()
                && map_elems <= (usize::MAX / 8)
                && (map_elems as nat) == shape_prod_spec(map_shape@, map_shape@.len() as int)
                && (map_elems as nat) == shape_suffix_prod(ps_vec@, 0)
                && map_f64_le@.len() == (map_elems as nat) * 8
                && (map_elems > 0 ==> forall|d: int| 0 <= d < ps_vec@.len() ==>
                    #[trigger] pstrides_vec@[d] as nat == shape_suffix_prod(ps_vec@, d + 1))
            }
            Err(_) => true,
        },
{
    let ndim = shape.len();
    if map_shape.len() > ndim {
        return Err(LpcodecError::InvalidConfig(
            "broadcast map_shape has more dimensions than input shape",
        ));
    }
    let mut ki: usize = 0;
    while ki < map_shape.len()
        invariant
            0 <= ki <= map_shape@.len(),
            forall|j: int| 0 <= j < ki ==> #[trigger] map_shape@[j] <= u32::MAX as usize,
        decreases map_shape@.len() - ki,
    {
        if map_shape[ki] > u32::MAX as usize {
            return Err(LpcodecError::InvalidConfig("broadcast map dimension exceeds u32::MAX"));
        }
        ki += 1;
    }
    let pad = ndim - map_shape.len();
    let mut ps_vec: Vec<usize> = Vec::with_capacity(ndim);
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            ndim == shape@.len(),
            map_shape@.len() <= ndim,
            pad == ndim - map_shape@.len(),
            ps_vec@.len() == d,
            forall|j: int| 0 <= j < d ==> (
                ps_vec@[j] == padded_map_shape_spec(map_shape@, ndim as nat)[j]
                && (ps_vec@[j] == shape@[j] || ps_vec@[j] == 1usize)
            ),
        decreases ndim - d,
    {
        let md: usize = if d < pad { 1usize } else { map_shape[d - pad] };
        if md != shape[d] && md != 1usize {
            proof {
                assert(padded_map_shape_spec(map_shape@, ndim as nat)[d as int] == md);
            }
            return Err(LpcodecError::InvalidConfig(
                "map_shape is not broadcast-compatible with input shape",
            ));
        }
        ps_vec.push(md);
        d += 1;
    }
    proof {
        assert(ps_vec@ =~= padded_map_shape_spec(map_shape@, ndim as nat));
        assert(broadcast_shape_compatible_spec(map_shape@, shape@));
        lemma_padded_map_shape_prod(map_shape@, ndim as nat);
    }
    let map_elems = crate::dtype::checked_num_elements(map_shape)?;
    if map_elems > (usize::MAX / 8) {
        return Err(LpcodecError::InvalidConfig("broadcast map exceeds byte capacity"));
    }
    let expected_bytes = map_elems * 8;
    if map_f64_le.len() != expected_bytes {
        return Err(LpcodecError::ShapeMismatch {
            expected: expected_bytes,
            actual: map_f64_le.len(),
        });
    }
    let pstrides_vec: Vec<usize> = if map_elems > 0 {
        proof {
            crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(ps_vec@, ndim as int);
            crate::order::lemma_shape_prod_eq_suffix_prod(ps_vec@);
        }
        crate::order::compute_strides_checked(ps_vec.as_slice()).unwrap()
    } else {
        let mut zs: Vec<usize> = Vec::with_capacity(ndim);
        let mut zi: usize = 0;
        while zi < ndim
            invariant
                0 <= zi <= ndim,
                zs@.len() == zi,
            decreases ndim - zi,
        {
            zs.push(0);
            zi += 1;
        }
        zs
    };
    proof {
        crate::order::lemma_shape_prod_eq_suffix_prod(ps_vec@);
    }
    Ok((ps_vec, pstrides_vec, map_elems))
}

/// Extract one sub-chunk's broadcasted `f64` raw values (`n = prod(sc_shape)` elements) directly
/// from an unexpanded `map_f64_le` (`map_elems * 8` bytes) with zero global expansion.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(60))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_subchunk_broadcast_f64_verified(
    map_f64_le: &[u8],
    map_shape: &[usize],
    ps_slice: &[usize],
    pstrides_slice: &[usize],
    full_shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
    total_elems: usize,
    map_elems: usize,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        full_shape@.len() <= 15,
        full_strides@.len() == full_shape@.len(),
        origin@.len() == full_shape@.len(),
        sc_shape@.len() == full_shape@.len(),
        ps_slice@.len() == full_shape@.len(),
        pstrides_slice@.len() == full_shape@.len(),
        broadcast_shape_compatible_spec(map_shape@, full_shape@),
        ps_slice@ == padded_map_shape_spec(map_shape@, full_shape@.len()),
        map_elems > 0,
        map_elems <= (usize::MAX / 8),
        (map_elems as nat) == shape_suffix_prod(ps_slice@, 0),
        map_f64_le@.len() == (map_elems as nat) * 8,
        forall|d: int| 0 <= d < ps_slice@.len() ==>
            #[trigger] pstrides_slice@[d] as nat == shape_suffix_prod(ps_slice@, d + 1),
    ensures
        tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems) ==> res.is_ok(),
        match res {
            Ok(out) => {
                out@.len() as nat == shape_prod_spec(sc_shape@, sc_shape@.len() as int)
                && (tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems) ==>
                    forall|k: int| #![trigger out@[k]] 0 <= k < out@.len() ==>
                        out@[k] == le_bytes_to_u64_spec(
                            map_f64_le@,
                            Dtype::F64,
                            (broadcast_flat_idx_spec(
                                map_shape@,
                                full_shape@,
                                tile_global_idx(full_shape@, origin@, sc_shape@, k as nat),
                            ) as int) * 8,
                        ))
            }
            Err(_) => true,
        },
{
    let ndim = full_shape.len();
    let ghost tv = tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems);
    let ghost fstrides_nat = Seq::new(ndim as nat, |d: int| full_strides@[d] as nat);
    let ghost origin_nat = Seq::new(ndim as nat, |d: int| origin@[d] as nat);
    let ghost pstrides_nat = Seq::new(ndim as nat, |d: int| pstrides_slice@[d] as nat);
    proof {
        reveal(tile_valid_spec);
        lemma_shape_prod_eq_suffix_prod(sc_shape@);
        lemma_shape_prod_eq_suffix_prod(ps_slice@);
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(ps_slice@, ndim as int);
        if tv {
            assert forall|d: int| 0 <= d < ndim implies #[trigger] sc_shape@[d] <= full_shape@[d] by {
                assert(sc_shape@[d] >= 1);
            };
            lemma_suffix_prod_mono_pointwise(sc_shape@, full_shape@, 0);
        }
    }
    let n = crate::decoder::shape_product_checked(sc_shape)?;
    let mut out: Vec<u64> = Vec::with_capacity(n);
    if n == 0 {
        proof {
            if tv {
                lemma_suffix_prod_pos(sc_shape@, 0);
                assert(false);
            }
        }
        return Ok(out);
    }

    let mut coord: Vec<usize> = Vec::with_capacity(ndim);
    let mut ci: usize = 0;
    while ci < ndim
        invariant
            0 <= ci <= ndim,
            coord@.len() == ci,
            forall|i: int| 0 <= i < ci ==> coord@[i] == 0usize,
        decreases ndim - ci,
    {
        coord.push(0);
        ci += 1;
    }

    let mut cur_full_off = compute_origin_offset(full_shape, full_strides, origin, sc_shape, total_elems)?;
    let ghost base_full_off: nat = cur_full_off as nat;
    proof {
        lemma_dot_from_zeros(ndim as nat, fstrides_nat, 0);
        assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat) =~= Seq::new(ndim as nat, |_i: int| 0nat));
        if tv {
            assert forall|i: int| 0 <= i < ndim implies coord_at(0nat, sc_shape@, i) == 0nat by {
                assert(sc_shape@[i] >= 1);
                lemma_suffix_prod_pos(sc_shape@, i + 1);
                assert(0nat / shape_suffix_prod(sc_shape@, i + 1) == 0nat);
            };
        }
    }

    // Fast path for sub-chunk-constant broadcast maps (e.g. `(1, 128, 1, 1)` on `[1, 1, 64, 64]` sub-chunks):
    // every axis `d` has either `ps_slice[d] == 1` or `sc_shape[d] == 1`, so all `n` elements share one `u64`!
    let mut all_const = true;
    let mut di: usize = 0;
    while di < ndim
        invariant
            0 <= di <= ndim,
            ndim == full_shape@.len(),
            ps_slice@.len() == ndim,
            sc_shape@.len() == ndim,
            all_const ==> forall|j: int| 0 <= j < di ==> (ps_slice@[j] == 1usize || sc_shape@[j] == 1usize),
        decreases ndim - di,
    {
        if ps_slice[di] != 1usize && sc_shape[di] != 1usize {
            all_const = false;
        }
        di += 1;
    }

    if all_const {
        let mut map_off0: usize = 0;
        let mut d0: usize = ndim;
        let ghost mc0_seq = Seq::new(ndim as nat, |i: int| if ps_slice@[i] == 1usize { 0nat } else { origin@[i] as nat });
        while d0 > 0
            invariant
                0 <= d0 <= ndim,
                ndim == full_shape@.len(),
                ps_slice@.len() == ndim,
                pstrides_slice@.len() == ndim,
                origin@.len() == ndim,
                sc_shape@.len() == ndim,
                full_strides@.len() == ndim,
                tv == tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems),
                mc0_seq == Seq::new(ndim as nat, |i: int| if ps_slice@[i] == 1usize { 0nat } else { origin@[i] as nat }),
                pstrides_nat =~= Seq::new(ndim as nat, |i: int| pstrides_slice@[i] as nat),
                forall|i: int| 0 <= i < ndim ==> #[trigger] ps_slice@[i] >= 1
                    && pstrides_slice@[i] as nat == shape_suffix_prod(ps_slice@, i + 1),
                shape_suffix_prod(ps_slice@, 0) == map_elems as nat,
                map_elems <= (usize::MAX / 8),
                map_off0 as nat == dot_from(mc0_seq, pstrides_nat, d0 as int),
                tv ==> (map_off0 as nat) < shape_suffix_prod(ps_slice@, d0 as int),
                tv ==> forall|i: int| 0 <= i < ndim ==> (origin@[i] as nat) < (full_shape@[i] as nat)
                    && (ps_slice@[i] == full_shape@[i] || ps_slice@[i] == 1usize),
            decreases d0,
        {
            d0 -= 1;
            let mc_u: usize = if ps_slice[d0] == 1usize { 0usize } else { origin[d0] };
            let st_u: usize = pstrides_slice[d0];
            if mc_u >= ps_slice[d0] {
                proof {
                    if tv {
                        let _ = ps_slice@[d0 as int];
                        assert(ps_slice@[d0 as int] != 1usize);
                        assert(ps_slice@[d0 as int] == full_shape@[d0 as int]);
                        assert(false);
                    }
                }
                return Err(LpcodecError::InvalidConfig("broadcast origin out of bounds"));
            }
            proof {
                lemma_suffix_prod_mono(ps_slice@, d0 as int);
                let pd = ps_slice@[d0 as int] as nat;
                let st = shape_suffix_prod(ps_slice@, (d0 as int) + 1);
                assert(st_u as nat == st);
                if tv {
                    let rem = map_off0 as nat;
                    assert((mc_u as nat) * st + rem < pd * st) by (nonlinear_arith)
                        requires (mc_u as nat) < pd, pd >= 1, rem < st;
                    assert(pd * st == shape_suffix_prod(ps_slice@, d0 as int));
                    assert((mc_u as nat) * st + rem < map_elems as nat);
                    assert(usize::MAX >= 0xffff_ffffusize);
                    assert((mc_u as nat) * st <= usize::MAX as nat);
                    assert((mc_u as nat) * st + rem <= usize::MAX as nat);
                }
            }
            let prod_u = match mc_u.checked_mul(st_u) {
                Some(v) => v,
                None => {
                    proof { if tv { assert(false); } }
                    return Err(LpcodecError::InvalidConfig("broadcast mul overflow"));
                }
            };
            map_off0 = match prod_u.checked_add(map_off0) {
                Some(v) => v,
                None => {
                    proof { if tv { assert(false); } }
                    return Err(LpcodecError::InvalidConfig("broadcast add overflow"));
                }
            };
            proof {
                assert(mc0_seq[d0 as int] == mc_u as nat);
            }
        }
        if map_off0 >= map_elems {
            proof { if tv { assert(false); } }
            return Err(LpcodecError::InvalidConfig("broadcast offset out of bounds"));
        }
        proof {
            assert((map_off0 as nat) * 8 + 8 <= (map_elems as nat) * 8) by (nonlinear_arith)
                requires map_off0 < map_elems;
        }
        let val0 = read_raw_element(map_f64_le, Dtype::F64, map_off0);
        let mut qi: usize = 0;
        while qi < n
            invariant
                0 <= qi <= n,
                out@.len() == qi,
                forall|j: int| #![trigger out@[j]] 0 <= j < qi ==> out@[j] == val0,
            decreases n - qi,
        {
            out.push(val0);
            qi += 1;
        }
        proof {
            if tv {
                assert forall|k: int| #![trigger out@[k]] 0 <= k < n implies
                    out@[k] == le_bytes_to_u64_spec(
                        map_f64_le@,
                        Dtype::F64,
                        (broadcast_flat_idx_spec(
                            map_shape@,
                            full_shape@,
                            tile_global_idx(full_shape@, origin@, sc_shape@, k as nat),
                        ) as int) * 8,
                    )
                by {
                    lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, k as nat);
                    let gi = tile_global_idx(full_shape@, origin@, sc_shape@, k as nat);
                    let bc = broadcast_coord_spec(map_shape@, full_shape@, gi);
                    assert forall|i: int| 0 <= i < ndim implies bc[i] == mc0_seq[i] by {
                        if ps_slice@[i] == 1usize {
                            assert(bc[i] == 0nat && mc0_seq[i] == 0nat);
                        } else {
                            assert(sc_shape@[i] == 1usize);
                            lemma_suffix_prod_pos(sc_shape@, i + 1);
                            assert(coord_at(k as nat, sc_shape@, i) < 1nat);
                            assert(coord_at(k as nat, sc_shape@, i) == 0nat);
                            assert(coord_at(gi, full_shape@, i) == origin@[i] as nat);
                        }
                    };
                    assert(bc =~= mc0_seq);
                    assert(pstrides_nat =~= Seq::new(ps_slice@.len(), |i: int| shape_suffix_prod(ps_slice@, i + 1)));
                    assert(broadcast_flat_idx_spec(map_shape@, full_shape@, gi) == map_off0 as nat);
                };
            }
        }
        return Ok(out);
    }

    // General mixed-radix broadcast gather across `0..n`
    let mut k: usize = 0;
    while k < n
        invariant
            0 <= k <= n,
            n as nat == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
            n as nat == shape_suffix_prod(sc_shape@, 0),
            ndim == full_shape@.len(),
            ndim <= 15,
            origin@.len() == ndim,
            coord@.len() == ndim,
            full_strides@.len() == ndim,
            sc_shape@.len() == ndim,
            ps_slice@.len() == ndim,
            pstrides_slice@.len() == ndim,
            ps_slice@ == padded_map_shape_spec(map_shape@, ndim as nat),
            broadcast_shape_compatible_spec(map_shape@, full_shape@),
            fstrides_nat =~= Seq::new(ndim as nat, |i: int| full_strides@[i] as nat),
            origin_nat =~= Seq::new(ndim as nat, |i: int| origin@[i] as nat),
            pstrides_nat =~= Seq::new(ndim as nat, |i: int| pstrides_slice@[i] as nat),
            forall|i: int| 0 <= i < ndim ==> #[trigger] ps_slice@[i] >= 1
                && pstrides_slice@[i] as nat == shape_suffix_prod(ps_slice@, i + 1),
            shape_suffix_prod(ps_slice@, 0) == map_elems as nat,
            map_elems <= (usize::MAX / 8),
            map_f64_le@.len() == (map_elems as nat) * 8,
            base_full_off == dot_from(origin_nat, fstrides_nat, 0),
            cur_full_off as nat == base_full_off + dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), fstrides_nat, 0),
            out@.len() == k,
            tv == tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems),
            tv ==> (
                total_elems as nat == shape_suffix_prod(full_shape@, 0)
                && (forall|d: int| 0 <= d < ndim ==> #[trigger] full_strides@[d] as nat == shape_suffix_prod(full_shape@, d + 1))
                && (forall|d: int| 0 <= d < ndim ==> #[trigger] sc_shape@[d] >= 1 && (origin@[d] as nat) + (sc_shape@[d] as nat) <= (full_shape@[d] as nat))
                && (k < n ==> forall|i: int| 0 <= i < ndim ==> coord@[i] < sc_shape@[i] && coord@[i] as nat == coord_at(k as nat, sc_shape@, i))
                && (forall|j: int| #![trigger out@[j]] 0 <= j < k ==>
                    out@[j] == le_bytes_to_u64_spec(
                        map_f64_le@,
                        Dtype::F64,
                        (broadcast_flat_idx_spec(
                            map_shape@,
                            full_shape@,
                            tile_global_idx(full_shape@, origin@, sc_shape@, j as nat),
                        ) as int) * 8,
                    ))
            ),
        decreases n - k,
    {
        let mut map_off: usize = 0;
        let mut d: usize = ndim;
        let ghost mc_seq = Seq::new(ndim as nat, |i: int| {
            if ps_slice@[i] == 1usize { 0nat } else { (origin@[i] as nat) + (coord@[i] as nat) }
        });
        while d > 0
            invariant
                0 <= d <= ndim,
                ndim == full_shape@.len(),
                ps_slice@.len() == ndim,
                pstrides_slice@.len() == ndim,
                origin@.len() == ndim,
                coord@.len() == ndim,
                sc_shape@.len() == ndim,
                full_strides@.len() == ndim,
                tv == tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems),
                ps_slice@ == padded_map_shape_spec(map_shape@, ndim as nat),
                broadcast_shape_compatible_spec(map_shape@, full_shape@),
                mc_seq == Seq::new(ndim as nat, |i: int| {
                    if ps_slice@[i] == 1usize { 0nat } else { (origin@[i] as nat) + (coord@[i] as nat) }
                }),
                pstrides_nat =~= Seq::new(ndim as nat, |i: int| pstrides_slice@[i] as nat),
                forall|i: int| 0 <= i < ndim ==> #[trigger] ps_slice@[i] >= 1
                    && pstrides_slice@[i] as nat == shape_suffix_prod(ps_slice@, i + 1),
                shape_suffix_prod(ps_slice@, 0) == map_elems as nat,
                map_elems <= (usize::MAX / 8),
                map_off as nat == dot_from(mc_seq, pstrides_nat, d as int),
                tv ==> (map_off as nat) < shape_suffix_prod(ps_slice@, d as int),
                tv ==> forall|i: int| 0 <= i < ndim ==> (
                    coord@[i] < sc_shape@[i]
                    && (origin@[i] as nat) + (sc_shape@[i] as nat) <= (full_shape@[i] as nat)
                ),
            decreases d,
        {
            d -= 1;
            let mc_u: usize = if ps_slice[d] == 1usize {
                0usize
            } else {
                match origin[d].checked_add(coord[d]) {
                    Some(v) => v,
                    None => {
                        proof {
                            if tv {
                                let o_n = origin@[d as int] as nat;
                                let c_n = coord@[d as int] as nat;
                                let s_n = sc_shape@[d as int] as nat;
                                let f_n = full_shape@[d as int] as nat;
                                assert(o_n + c_n < o_n + s_n);
                                assert(o_n + s_n <= f_n);
                                assert(f_n <= usize::MAX as nat);
                                assert(false);
                            }
                        }
                        return Err(LpcodecError::InvalidConfig("broadcast coord add overflow"));
                    }
                }
            };
            if mc_u >= ps_slice[d] {
                proof {
                    if tv {
                        let _ = ps_slice@[d as int];
                        assert(ps_slice@[d as int] != 1usize);
                        assert(ps_slice@[d as int] == full_shape@[d as int]);
                        assert(false);
                    }
                }
                return Err(LpcodecError::InvalidConfig("broadcast coord out of bounds"));
            }
            let st_u = pstrides_slice[d];
            proof {
                lemma_suffix_prod_mono(ps_slice@, d as int);
                let pd = ps_slice@[d as int] as nat;
                let st = shape_suffix_prod(ps_slice@, (d as int) + 1);
                assert(st_u as nat == st);
                if tv {
                    let rem = map_off as nat;
                    assert((mc_u as nat) * st + rem < pd * st) by (nonlinear_arith)
                        requires (mc_u as nat) < pd, pd >= 1, rem < st;
                    assert(pd * st == shape_suffix_prod(ps_slice@, d as int));
                    assert((mc_u as nat) * st + rem < map_elems as nat);
                    assert(usize::MAX >= 0xffff_ffffusize);
                    assert((mc_u as nat) * st <= usize::MAX as nat);
                    assert((mc_u as nat) * st + rem <= usize::MAX as nat);
                }
            }
            let prod_u = match mc_u.checked_mul(st_u) {
                Some(v) => v,
                None => {
                    proof { if tv { assert(false); } }
                    return Err(LpcodecError::InvalidConfig("broadcast stride mul overflow"));
                }
            };
            map_off = match prod_u.checked_add(map_off) {
                Some(v) => v,
                None => {
                    proof { if tv { assert(false); } }
                    return Err(LpcodecError::InvalidConfig("broadcast stride add overflow"));
                }
            };
            proof {
                assert(mc_seq[d as int] == mc_u as nat);
            }
        }
        if map_off >= map_elems {
            proof { if tv { assert(false); } }
            return Err(LpcodecError::InvalidConfig("broadcast flat idx out of bounds"));
        }
        proof {
            assert((map_off as nat) * 8 + 8 <= (map_elems as nat) * 8) by (nonlinear_arith)
                requires map_off < map_elems;
            if tv {
                lemma_tile_global_idx_props(full_shape@, origin@, sc_shape@, k as nat);
                let gi = tile_global_idx(full_shape@, origin@, sc_shape@, k as nat);
                let bc = broadcast_coord_spec(map_shape@, full_shape@, gi);
                assert forall|i: int| 0 <= i < ndim implies bc[i] == mc_seq[i] by {
                    if ps_slice@[i] == 1usize {
                    } else {
                        assert(coord@[i] as nat == coord_at(k as nat, sc_shape@, i));
                        assert(coord_at(gi, full_shape@, i) == (origin@[i] as nat) + (coord@[i] as nat));
                    }
                };
                assert(bc =~= mc_seq);
                assert(pstrides_nat =~= Seq::new(ps_slice@.len(), |i: int| shape_suffix_prod(ps_slice@, i + 1)));
                assert(broadcast_flat_idx_spec(map_shape@, full_shape@, gi) == map_off as nat);
            }
        }
        let val = read_raw_element(map_f64_le, Dtype::F64, map_off);
        out.push(val);
        if k + 1 < n {
            step_tile_odometer(
                &mut coord,
                &mut cur_full_off,
                full_shape,
                full_strides,
                origin,
                sc_shape,
                total_elems,
                Ghost(k as nat),
                Ghost(n as nat),
                Ghost(base_full_off),
            )?;
        }
        k += 1;
    }
    Ok(out)
}

proof fn lemma_suffix_prod_mono(s: Seq<usize>, d: int)
    requires
        0 <= d < s.len(),
        forall|k: int| 0 <= k < s.len() ==> #[trigger] s[k] >= 1,
    ensures
        shape_suffix_prod(s, d) <= shape_suffix_prod(s, 0),
    decreases d,
{
    if d == 0 {
    } else {
        lemma_suffix_prod_mono(s, d - 1);
        let prev = shape_suffix_prod(s, d);
        let sd = s[d - 1] as nat;
        assert(prev <= sd * prev) by (nonlinear_arith)
            requires sd >= 1;
    }
}

} // verus!
