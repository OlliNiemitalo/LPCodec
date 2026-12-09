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

proof fn lemma_elem_tile_id_bound(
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

} // verus!
