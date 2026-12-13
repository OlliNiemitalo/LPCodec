//! Formally verified, 100% FPU-free `LPCodec1` core decoder and ND cascade passes.
//!
//! Every function in this module lives inside `verus! { ... }` and is statically proved
//! panic-free, overflow-free, and bounds-safe on arbitrary untrusted `&[u8]` inputs, with
//! zero hardware floating-point operations and zero unverified calls in the decoder call tree.

pub(crate) use crate::cascade_exec::{
    apply_ar2_forward_layer, apply_ar2_inverse_layer, apply_channel_forward_layer,
    apply_channel_inverse_layer, derive_peel_masks, peel_undiff_forward, peel_undiff_inverse,
};
use crate::bitstream::{BitReader, BitWriter};
#[cfg(verus_only)]
use crate::bitstream::{align_zero_padded_spec, bytes_bits, finish_exact_spec, is_bits, lemma_bytes_bits, wbits};
#[cfg(verus_only)]
use crate::cascade_proofs::{
    lemma_ar2_coefs_prefix_roundtrip, read_ar2_coefs_spec, write_ar2_coefs_bits,
};
use crate::dtype::{
    DecodeOutputSpec, Dtype, NodataValue, checked_num_elements, read_raw_element, write_raw_element,
};
#[cfg(verus_only)]
use crate::dtype::{le_bytes_to_u64_spec, shape_prod_spec};
use crate::error::LpcodecError;
use crate::float_map::{FloatTransformMeta, canonical_nan_bits, float_inverse};
use crate::mask::decode_mask;
use crate::order::{DimPlan, compute_strides_checked, unpermute_u64_checked};
#[cfg(verus_only)]
use crate::order::is_valid_perm;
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

pub const MAGIC: [u8; 8] = *b"LPCodec1";
pub const MAX_CHANNEL_SLICES: usize = 16;
pub const MAX_PER_SLICE_K: usize = 256;

pub const SC_MODE_ALL_NODATA: u64 = 0;
pub const SC_MODE_CONSTANT: u64 = 1;
pub const SC_MODE_RAW: u64 = 2;
pub const SC_MODE_LP: u64 = 3;

/// Decoded ND array returned by `decode_array`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedArray {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

/// Parsed `LPCodec1` chunk header and validated byte-aligned sub-chunk directory.
/// Fields are crate-private (exposed via read-only getters) so external callers cannot
/// mutate parsed header/directory invariants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkDirectory {
    pub(crate) dtype: Dtype,
    pub(crate) shape: Vec<usize>,
    pub(crate) sc_shape: Vec<usize>,
    pub(crate) nodata: NodataValue,
    pub(crate) plan: DimPlan,
    pub(crate) num_elems: usize,
    pub(crate) grid_dims: Vec<usize>,
    pub(crate) clamped_sc: Vec<usize>,
    pub(crate) data_offset: usize,
    pub(crate) sc_lens: Vec<usize>,
    pub(crate) sc_prefix_sums: Vec<usize>,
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
pub enum SliceKMode {
    Single,
    LastAxis,
    FirstAxis,
}

/// Proof helper: if any element in `slice[0..k]` is `0`, `shape_prod_spec(slice, k) == 0`.
proof fn lemma_shape_prod_zero_at(slice: Seq<usize>, z: int, k: int)
    requires
        0 <= z < k <= slice.len(),
        slice[z] == 0,
    ensures
        crate::dtype::shape_prod_spec(slice, k) == 0nat,
    decreases k - z,
{
    if k - 1 == z {
        assert(crate::dtype::shape_prod_spec(slice, k)
            == crate::dtype::shape_prod_spec(slice, k - 1) * (slice[k - 1] as nat));
    } else {
        lemma_shape_prod_zero_at(slice, z, k - 1);
    }
}

#[inline]
pub(crate) fn shape_product_checked(slice: &[usize]) -> (res: Result<usize, LpcodecError>)
    ensures
        slice@.len() == 0 ==> res == Ok::<usize, LpcodecError>(1usize),
        match res {
            Ok(p) => p as nat == crate::dtype::shape_prod_spec(slice@, slice@.len() as int),
            Err(_) => crate::dtype::shape_prod_spec(slice@, slice@.len() as int) > usize::MAX as nat,
        },
{
    if slice.len() == 0 {
        return Ok(1);
    }
    checked_num_elements(slice)
}

pub(crate) fn write_ar2_coefs(writer: &mut BitWriter, coefs: Option<Ar2Coefs>)
    requires
        old(writer).wf(),
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + write_ar2_coefs_bits(coefs),
{
    let ghost w0 = writer.bits();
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
                proof {
                    assert(writer.bits() =~= w0 + write_ar2_coefs_bits(coefs));
                }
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
            Ok(c) => {
                c.is_valid_q4()
                && read_ar2_coefs_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int)
                    == Some((c, final(reader).pos() as int))
            }
            Err(_) => {
                read_ar2_coefs_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int).is_none()
            }
        },
{
    let ghost p0 = reader.pos() as int;
    let ghost bb = bytes_bits(reader.data_spec());
    proof {
        reveal(read_ar2_coefs_spec);
        lemma_bytes_bits(reader.data_spec());
    }

    let has_coefs = match reader.read_bit() {
        Ok(b) => b,
        Err(e) => {
            proof { assert(read_ar2_coefs_spec(bb, p0).is_none()); }
            return Err(e);
        }
    };
    if !has_coefs {
        return Ok(Ar2Coefs { c1: 0, c2: 0 });
    }
    let k: u32 = COEF_SHIFT - 1;
    let c1_64 = match read_signed_subexp(reader, k, COEF_SHIFT + 2) {
        Ok(v) => v,
        Err(e) => {
            proof { assert(read_ar2_coefs_spec(bb, p0).is_none()); }
            return Err(e);
        }
    };
    proof {
        crate::bitstream::lemma_read_unary_spec_bound(bb, p0 + 1, ((COEF_SHIFT + 2) - k) as u32);
    }
    let ghost p1 = reader.pos() as int;
    let c2_64 = match read_signed_subexp(reader, k, COEF_SHIFT + 1) {
        Ok(v) => v,
        Err(e) => {
            proof { assert(read_ar2_coefs_spec(bb, p0).is_none()); }
            return Err(e);
        }
    };
    proof {
        crate::bitstream::lemma_read_unary_spec_bound(bb, p1, ((COEF_SHIFT + 1) - k) as u32);
    }
    #[cfg_attr(verus_only, verifier::truncate)]
    let c1 = c1_64 as i32;
    #[cfg_attr(verus_only, verifier::truncate)]
    let c2 = c2_64 as i32;
    Ok(sanitize_ar2(c1, c2))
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
            && (self.total_tiles > 0 ==> (
                self.total_tiles as nat == crate::order::shape_suffix_prod(self.grid@, 0)
                && (forall|d: int|
                    #![trigger self.full_shape@[d]]
                    #![trigger self.sc_shape@[d]]
                    #![trigger self.grid@[d]]
                    #![trigger self.gcoord@[d]]
                    0 <= d < nd ==> (
                        self.full_shape@[d] >= 1
                        && 1 <= self.sc_shape@[d] <= self.full_shape@[d]
                        && self.grid@[d] >= 1
                        && self.grid@[d] as nat == ((self.full_shape@[d] - 1) as nat) / (self.sc_shape@[d] as nat) + 1
                        && self.gcoord@[d] < self.grid@[d]
                        && (self.grid@[d] - 1) * self.sc_shape@[d] < self.full_shape@[d]
                    ))
                && (self.emitted < self.total_tiles ==> forall|d: int| 0 <= d < nd ==>
                    #[trigger] self.gcoord@[d] as nat == crate::order::coord_at(self.emitted as nat, self.grid@, d))
            ))
    }

    pub(crate) fn new(full_shape: &'a [usize], sc_shape: &[usize]) -> (res: Result<Self, LpcodecError>)
        requires
            sc_shape@.len() == full_shape@.len(),
        ensures
            match res {
                Ok(g) => g.wf()
                    && g.full_shape@ == full_shape@
                    && g.emitted == 0
                    && g.total_tiles as nat == grid_tile_count_spec(full_shape@, sc_shape@, full_shape@.len() as int)
                    && (g.total_tiles > 0 ==> (
                        g.sc_shape@ =~= crate::tile_proof::clamped_sc_spec(full_shape@, sc_shape@)
                        && g.grid@ =~= crate::tile_proof::grid_dims_spec(full_shape@, sc_shape@)
                    )),
                Err(_) => (forall|k: int| 0 <= k < full_shape@.len() ==> #[trigger] full_shape@[k] >= 1)
                    ==> grid_tile_count_spec(full_shape@, sc_shape@, full_shape@.len() as int) > usize::MAX as nat,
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
                total_tiles as nat == grid_tile_count_spec(full_shape@, sc_shape@, d as int),
                total_tiles as nat == shape_prod_spec(grid@, d as int),
                forall|k: int| 0 <= k < d ==> #[trigger] full_shape@[k] >= 1,
                forall|k: int| 0 <= k < d ==> 1 <= #[trigger] clamped_sc@[k] && clamped_sc@[k] <= full_shape@[k]
                    && clamped_sc@[k] == crate::tile_proof::clamped_sc_spec(full_shape@, sc_shape@)[k],
                forall|k: int| 0 <= k < d ==> #[trigger] grid@[k] >= 1
                    && grid@[k] as nat == ((full_shape@[k] - 1) as nat) / (clamped_sc@[k] as nat) + 1
                    && grid@[k] == crate::tile_proof::grid_dims_spec(full_shape@, sc_shape@)[k],
                forall|k: int| 0 <= k < d ==> gcoord@[k] == 0,
                forall|k: int| 0 <= k < d ==> (grid@[k] - 1) * clamped_sc@[k] < full_shape@[k],
            decreases ndim - d,
        {
            let f = full_shape[d];
            if f == 0 {
                proof {
                    lemma_grid_tile_count_zero_at(full_shape@, sc_shape@, d as int, ndim as int);
                }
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
                proof {
                    if forall|k: int| 0 <= k < full_shape@.len() ==> #[trigger] full_shape@[k] >= 1 {
                        assert((total_tiles as nat) * (g as nat) > usize::MAX as nat) by (nonlinear_arith)
                            requires g >= 1, total_tiles > usize::MAX / g;
                        assert(grid_tile_count_spec(full_shape@, sc_shape@, (d + 1) as int) == (total_tiles as nat) * (g as nat));
                        lemma_grid_tile_count_monotone(full_shape@, sc_shape@, (d + 1) as int, ndim as int);
                    }
                }
                return Err(LpcodecError::InvalidHeader("subchunk grid overflow"));
            }
            proof {
                assert(total_tiles * g <= usize::MAX && total_tiles * g >= 1 && (total_tiles * g) as nat == (total_tiles as nat) * (g as nat)) by (nonlinear_arith)
                    requires total_tiles >= 1, g >= 1, total_tiles <= usize::MAX / g;
            }
            let ghost prev_grid = grid@;
            total_tiles *= g;
            clamped_sc.push(s);
            grid.push(g);
            gcoord.push(0);
            proof {
                lemma_shape_prod_eq_prefix_local(grid@, prev_grid, d as int);
            }
            d += 1;
        }
        proof {
            crate::order::lemma_shape_prod_eq_suffix_prod(grid@);
            assert forall|k: int| 0 <= k < ndim implies #[trigger] gcoord@[k] as nat == crate::order::coord_at(0nat, grid@, k) by {
                assert(grid@[k] >= 1);
                crate::order::lemma_suffix_prod_pos(grid@, k + 1);
                assert(0nat / crate::order::shape_suffix_prod(grid@, k + 1) == 0nat);
            };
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

    pub(crate) fn grid_dims_clone(&self) -> (out: Vec<usize>)
        ensures
            out@ =~= self.grid@,
    {
        let mut out: Vec<usize> = Vec::with_capacity(self.grid.len());
        let mut i: usize = 0;
        while i < self.grid.len()
            invariant
                0 <= i <= self.grid@.len(),
                out@.len() == i,
                forall|j: int| 0 <= j < i ==> out@[j] == self.grid@[j],
            decreases self.grid@.len() - i,
        {
            out.push(self.grid[i]);
            i += 1;
        }
        out
    }

    pub(crate) fn clamped_sc_clone(&self) -> (out: Vec<usize>)
        ensures
            out@ =~= self.sc_shape@,
    {
        let mut out: Vec<usize> = Vec::with_capacity(self.sc_shape.len());
        let mut i: usize = 0;
        while i < self.sc_shape.len()
            invariant
                0 <= i <= self.sc_shape@.len(),
                out@.len() == i,
                forall|j: int| 0 <= j < i ==> out@[j] == self.sc_shape@[j],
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

    fn advance_gcoord(&mut self)
        requires
            old(self).wf(),
            old(self).emitted + 1 <= old(self).total_tiles,
        ensures
            final(self).wf(),
            final(self).full_shape@ == old(self).full_shape@,
            final(self).sc_shape@ == old(self).sc_shape@,
            final(self).grid@ == old(self).grid@,
            final(self).total_tiles == old(self).total_tiles,
            final(self).emitted == old(self).emitted + 1,
    {
        let ghost si: nat = self.emitted as nat;
        let ndim = self.full_shape.len();
        let ghost orig_gc = Seq::new(ndim as nat, |i: int| self.gcoord@[i] as nat);
        self.emitted += 1;
        if self.emitted < self.total_tiles {
            let mut k: usize = ndim;
            let mut broke = false;
            while k > 0 && !broke
                invariant
                    0 <= k <= ndim,
                    ndim == self.full_shape@.len(),
                    self.sc_shape@.len() == ndim,
                    self.grid@.len() == ndim,
                    self.gcoord@.len() == ndim,
                    orig_gc.len() == ndim,
                    self.total_tiles > 0,
                    self.total_tiles as nat == crate::order::shape_suffix_prod(self.grid@, 0),
                    si + 1 < self.total_tiles as nat,
                    self.emitted as nat == si + 1,
                    forall|i: int|
                        #![trigger self.full_shape@[i]]
                        #![trigger self.sc_shape@[i]]
                        #![trigger self.grid@[i]]
                        #![trigger self.gcoord@[i]]
                        #![trigger orig_gc[i]]
                        0 <= i < ndim ==> (
                            self.full_shape@[i] >= 1
                            && 1 <= self.sc_shape@[i] <= self.full_shape@[i]
                            && self.grid@[i] >= 1
                            && self.grid@[i] as nat == ((self.full_shape@[i] - 1) as nat) / (self.sc_shape@[i] as nat) + 1
                            && self.gcoord@[i] < self.grid@[i]
                            && orig_gc[i] < self.grid@[i]
                            && orig_gc[i] == crate::order::coord_at(si, self.grid@, i)
                            && (self.grid@[i] - 1) * self.sc_shape@[i] < self.full_shape@[i]
                        ),
                    !broke ==> (
                        (forall|i: int| #![auto] 0 <= i < k ==> self.gcoord@[i] as nat == orig_gc[i])
                        && (forall|i: int| #![auto] k <= i < ndim ==> self.gcoord@[i] == 0usize && orig_gc[i] == self.grid@[i] - 1)
                    ),
                    broke ==> forall|i: int| 0 <= i < ndim ==>
                        #[trigger] self.gcoord@[i] as nat == crate::order::coord_at(si + 1, self.grid@, i),
                decreases k,
            {
                k -= 1;
                let cur_c = self.gcoord[k];
                let next_c = cur_c + 1;
                if next_c < self.grid[k] {
                    self.gcoord.set(k, next_c);
                    broke = true;
                    proof {
                        assert(self.full_shape@[k as int] >= 1);
                        let dummy_s = Seq::new(ndim as nat, |_i: int| 1nat);
                        assert forall|i: int| #![auto] 0 <= i < ndim implies self.grid@[i] >= 1 && orig_gc[i] < self.grid@[i] by {
                            assert(self.full_shape@[i] >= 1);
                        };
                        crate::order::lemma_odometer_next(orig_gc, self.grid@, dummy_s, si, k as int);
                        let expected_c = Seq::new(ndim as nat, |i: int|
                            if i < k as int { orig_gc[i] } else if i == k as int { orig_gc[k as int] + 1 } else { 0nat });
                        assert forall|i: int| 0 <= i < ndim implies
                            #[trigger] self.gcoord@[i] as nat == crate::order::coord_at(si + 1, self.grid@, i)
                        by {
                            assert(self.gcoord@[i] as nat == expected_c[i]);
                        };
                    }
                } else {
                    self.gcoord.set(k, 0);
                    proof {
                        assert(self.full_shape@[k as int] >= 1);
                        assert(orig_gc[k as int] == cur_c as nat);
                        assert(cur_c + 1 == self.grid@[k as int]);
                    }
                }
            }
            proof {
                if !broke {
                    assert forall|i: int| 0 <= i < ndim implies self.grid@[i] >= 1 by {
                        assert(self.full_shape@[i] >= 1);
                    };
                    crate::order::lemma_odometer_tail_max(orig_gc, self.grid@, 0);
                    crate::order::lemma_mixed_radix_reconstruct(si, self.grid@, 0);
                    assert(orig_gc =~= Seq::new(ndim as nat, |i: int| crate::order::coord_at(si, self.grid@, i)));
                    vstd::arithmetic::div_mod::lemma_small_mod(si, crate::order::shape_suffix_prod(self.grid@, 0));
                    assert(false);
                }
            }
        }
    }

    pub(crate) fn next_tile(&mut self, origin: &mut Vec<usize>, clipped: &mut Vec<usize>) -> (ok: bool)
        requires
            old(self).wf(),
            old(origin)@.len() == old(self).full_shape@.len(),
            old(clipped)@.len() == old(self).full_shape@.len(),
        ensures
            final(self).wf(),
            final(self).full_shape@ == old(self).full_shape@,
            final(self).sc_shape@ == old(self).sc_shape@,
            final(self).grid@ == old(self).grid@,
            final(self).total_tiles == old(self).total_tiles,
            final(origin)@.len() == old(self).full_shape@.len(),
            final(clipped)@.len() == old(self).full_shape@.len(),
            ok ==> (
                old(self).emitted < old(self).total_tiles
                && final(self).emitted == old(self).emitted + 1
                && final(origin)@ =~= crate::tile_proof::grid_tile_origin_spec(old(self).grid@, old(self).sc_shape@, old(self).emitted as nat)
                && final(clipped)@ =~= crate::tile_proof::grid_tile_clipped_spec(old(self).full_shape@, old(self).grid@, old(self).sc_shape@, old(self).emitted as nat)
                && forall|d: int| #![trigger final(clipped)@[d]] 0 <= d < final(self).full_shape@.len() ==> (
                    final(clipped)@[d] >= 1
                    && final(origin)@[d] + final(clipped)@[d] <= final(self).full_shape@[d]
                )
            ),
            !ok ==> final(self).emitted == old(self).emitted && final(self).emitted == final(self).total_tiles,
    {
        if self.emitted >= self.total_tiles {
            return false;
        }
        let ghost si: nat = self.emitted as nat;
        let ndim = self.full_shape.len();
        let mut d: usize = 0;
        while d < ndim
            invariant
                0 <= d <= ndim,
                self.wf(),
                self.emitted < self.total_tiles,
                si == self.emitted as nat,
                ndim == self.full_shape@.len(),
                origin@.len() == ndim,
                clipped@.len() == ndim,
                forall|k: int|
                    #![trigger origin@[k]]
                    #![trigger clipped@[k]]
                    0 <= k < d ==> (
                        clipped@[k] >= 1
                        && origin@[k] + clipped@[k] <= self.full_shape@[k]
                        && origin@[k] == crate::tile_proof::grid_tile_origin_spec(self.grid@, self.sc_shape@, si)[k]
                        && clipped@[k] == crate::tile_proof::grid_tile_clipped_spec(self.full_shape@, self.grid@, self.sc_shape@, si)[k]
                    ),
            decreases ndim - d,
        {
            let gc = self.gcoord[d];
            let s = self.sc_shape[d];
            let ghost g = self.grid@[d as int];
            proof {
                assert(self.full_shape@[d as int] >= 1);
                assert(gc as nat == crate::order::coord_at(si, self.grid@, d as int));
                assert(gc <= g - 1);
                assert(gc * s <= (g - 1) * s && (gc * s) as nat == (gc as nat) * (s as nat)) by (nonlinear_arith)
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
        self.advance_gcoord();
        true
    }
}

proof fn lemma_shape_prod_eq_prefix_local(a: Seq<usize>, b: Seq<usize>, k: int)
    requires
        0 <= k <= a.len(),
        k <= b.len(),
        forall|i: int| 0 <= i < k ==> a[i] == b[i],
    ensures
        shape_prod_spec(a, k) == shape_prod_spec(b, k),
    decreases k,
{
    if k > 0 {
        lemma_shape_prod_eq_prefix_local(a, b, k - 1);
    }
}

/// Verified bounds-safe scatter of one sub-chunk's raw elements into the C-contiguous output buffer.
#[inline]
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
        (crate::tile_proof::tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
            && raw@.len() as nat == crate::order::shape_suffix_prod(sc_shape@, 0)) ==> res.is_ok(),
        match res {
            Ok(()) => {
                (crate::tile_proof::tile_valid_spec(full_shape@, full_strides@, origin@, sc_shape@, total_elems)
                    && raw@.len() as nat == crate::order::shape_suffix_prod(sc_shape@, 0)) ==> (
                    (forall|k: int| #![trigger raw@[k]] 0 <= k < raw@.len() ==>
                        le_bytes_to_u64_spec(
                            final(dst)@,
                            dtype,
                            (crate::tile_proof::tile_global_idx(full_shape@, origin@, sc_shape@, k as nat) as int) * (dtype.byte_width_spec() as int),
                        ) == (raw@[k] & dtype.width_mask_spec()))
                    && (forall|g: nat| #![trigger le_bytes_to_u64_spec(final(dst)@, dtype, (g as int) * (dtype.byte_width_spec() as int))]
                        g < total_elems as nat && !crate::tile_proof::in_tile_box(full_shape@, origin@, sc_shape@, g) ==>
                        le_bytes_to_u64_spec(final(dst)@, dtype, (g as int) * (dtype.byte_width_spec() as int))
                            == le_bytes_to_u64_spec(old(dst)@, dtype, (g as int) * (dtype.byte_width_spec() as int)))
                )
            }
            Err(_) => true,
        },
{
    crate::tile_proof::scatter_subchunk_raw_verified(
        dst,
        dtype,
        full_shape,
        full_strides,
        origin,
        sc_shape,
        raw,
        total_elems,
    )
}

/// Allocate a `Vec<bool>` of length `n` filled with `val` (uses fast `vec![val; n]` memset).
#[inline]
pub(crate) fn make_bool_vec(n: usize, val: bool) -> (v: Vec<bool>)
    ensures
        v@.len() == n,
        v@ =~= Seq::new(n as nat, |_i: int| val),
{
    let v = vec![val; n];
    proof { assert(v@ =~= Seq::new(n as nat, |_i: int| val)); }
    v
}

/// Allocate a zero-initialized `Vec<i64>` of length `n` (uses fast `calloc`/`memset`).
#[inline]
pub(crate) fn make_i64_zeros(n: usize) -> (v: Vec<i64>)
    ensures
        v@.len() == n,
        v@ =~= Seq::new(n as nat, |_i: int| 0i64),
{
    let v = vec![0i64; n];
    proof { assert(v@ =~= Seq::new(n as nat, |_i: int| 0i64)); }
    v
}

/// Allocate a zero-initialized `Vec<u8>` of length `n` (uses fast `calloc`/`memset`).
#[inline]
pub(crate) fn make_u8_zeros(n: usize) -> (v: Vec<u8>)
    ensures
        v@.len() == n,
        v@ =~= Seq::new(n as nat, |_i: int| 0u8),
{
    let v = vec![0u8; n];
    proof { assert(v@ =~= Seq::new(n as nat, |_i: int| 0u8)); }
    v
}

/// Allocate a `Vec<u64>` of length `n` filled with `val`.
#[inline]
pub(crate) fn make_u64_vec(n: usize, val: u64) -> (v: Vec<u64>)
    ensures
        v@.len() == n,
        v@ =~= Seq::new(n as nat, |_i: int| val),
{
    let v = vec![val; n];
    proof { assert(v@ =~= Seq::new(n as nat, |_i: int| val)); }
    v
}

/// Clone a `&[bool]` slice into a new `Vec<bool>`.
#[inline]
pub(crate) fn clone_bool_slice(src: &[bool]) -> (v: Vec<bool>)
    ensures
        v@.len() == src@.len(),
        v@ == src@,
{
    vstd::slice::slice_to_vec(src)
}

/// Zero-copy reverse of a `Vec<Layer>` (only swaps 3-word Vec headers, never copies element buffers).
pub(crate) fn reverse_layers(mut src: Vec<Layer>) -> (dst: Vec<Layer>)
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

/// Decode one isolated, byte-aligned `LPCodec1` sub-chunk slice into original-order raw element bits.
///
/// Formally verified (with empty `requires` — safe for arbitrary untrusted Rust callers):
/// 1. Validates `plan.validate(clipped.len())` at runtime and derives `default_nodata_bits`
///    deterministically from `(dtype, nodata)`.
/// 2. Bounds-safe, overflow-free, and FPU-free on arbitrary untrusted slices.
/// 3. Sound and complete against `lp_decode::spec_decode_one_subchunk`.
pub fn decode_one_subchunk(
    sc_bytes: &[u8],
    clipped: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
) -> (res: Result<Vec<u64>, LpcodecError>)
    ensures
        match res {
            Ok(out) => {
                plan.wf(clipped@.len())
                && out@.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int)
                && out@.len() <= (isize::MAX as usize) / 8
                && crate::lp_decode::spec_decode_one_subchunk(
                    sc_bytes@,
                    clipped@,
                    *plan,
                    dtype,
                    nodata,
                    crate::lp_encode::default_nodata_bits_spec(dtype, nodata),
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
                !plan.wf(clipped@.len())
                || crate::lp_decode::spec_decode_one_subchunk(
                    sc_bytes@,
                    clipped@,
                    *plan,
                    dtype,
                    nodata,
                    crate::lp_encode::default_nodata_bits_spec(dtype, nodata),
                ).is_none()
            }
        },
{
    plan.validate(clipped.len())?;
    let default_nodata_bits = match nodata {
        NodataValue::Bits(b) => b,
        NodataValue::FloatNaN => canonical_nan_bits(dtype),
        NodataValue::None => 0,
    };
    let res = crate::lp_decode::decode_one_subchunk_verified(
        sc_bytes, clipped, plan, dtype, nodata, default_nodata_bits,
    );
    proof {
        if let Ok(_) = &res {
            reveal(crate::lp_decode::spec_decode_one_subchunk_seq);
        }
    }
    res
}

/// Spec: sequence of `count` packed `width`-bit unsigned words decoded from `bb` starting at `pos`.
pub open spec fn read_packed_nat_seq(bb: Seq<nat>, pos: int, count: nat, width: nat) -> Seq<nat> {
    Seq::new(count, |i: int| wbits(bb, pos + i * (width as int), width))
}

pub open spec fn usize_seq_to_nat(s: Seq<usize>) -> Seq<nat> {
    Seq::new(s.len(), |i: int| s[i] as nat)
}

/// Spec: exact concatenated bit-encoding of `vals` as `width`-bit unsigned words.
pub open spec fn write_packed_usize_bits(vals: Seq<usize>, width: nat) -> Seq<nat>
    decreases vals.len(),
{
    if vals.len() == 0 {
        Seq::empty()
    } else {
        crate::bitstream::bits_of(vals[0] as nat, width)
            + write_packed_usize_bits(vals.subrange(1, vals.len() as int), width)
    }
}

/// Spec: prefix sum of `lens[0..k]`.
pub open spec fn seq_usize_prefix_sum(lens: Seq<usize>, k: int) -> nat
    decreases k,
{
    if k <= 0 {
        0nat
    } else {
        seq_usize_prefix_sum(lens, k - 1) + (lens[k - 1] as nat)
    }
}

/// Spec: `u16` little-endian decode at byte offset `p`.
pub open spec fn dir_entry_len_spec(encoded: Seq<u8>, dir_off: int, si: int, use_u32: bool) -> usize {
    if use_u32 {
        let p = dir_off + si * 4;
        let b0 = encoded[p] as u32;
        let b1 = encoded[p + 1] as u32;
        let b2 = encoded[p + 2] as u32;
        let b3 = encoded[p + 3] as u32;
        ((b0 | (b1 << 8u32) | (b2 << 16u32) | (b3 << 24u32)) as u32) as usize
    } else {
        let p = dir_off + si * 2;
        let b0 = encoded[p] as u16;
        let b1 = encoded[p + 1] as u16;
        ((b0 | (b1 << 8u16)) as u16) as usize
    }
}

/// Pure spec: grid tile count for `(shape, sc_shape)` (`0` if any dim is `0`, `1` for 0D).
pub open spec fn grid_tile_count_spec(shape: Seq<usize>, sc_shape: Seq<usize>, k: int) -> nat
    decreases k,
{
    if k <= 0 {
        1nat
    } else if shape[k - 1] == 0 {
        0nat
    } else {
        let f = shape[k - 1] as nat;
        let s0 = sc_shape[k - 1] as nat;
        let s1 = if s0 < 1 { 1nat } else { s0 };
        let s = if s1 > f { f } else { s1 };
        let g = ((f - 1) as nat) / s + 1;
        grid_tile_count_spec(shape, sc_shape, k - 1) * g
    }
}

/// Pure ghost representation of a parsed `LPCodec1` chunk header & directory.
#[cfg(verus_only)]
pub struct ChunkHeaderSpec {
    pub dtype: Dtype,
    pub shape: Seq<usize>,
    pub sc_shape: Seq<usize>,
    pub nodata: NodataValue,
    pub perm: Seq<usize>,
    pub groups: Seq<usize>,
    pub num_elems: usize,
    pub data_offset: usize,
    pub sc_lens: Seq<usize>,
}

impl ChunkDirectory {
    pub open(crate) spec fn dtype_spec(&self) -> Dtype {
        self.dtype
    }

    pub open(crate) spec fn shape_spec(&self) -> Seq<usize> {
        self.shape@
    }

    pub open(crate) spec fn sc_shape_spec(&self) -> Seq<usize> {
        self.sc_shape@
    }

    pub open(crate) spec fn nodata_spec(&self) -> NodataValue {
        self.nodata
    }

    pub open(crate) spec fn plan_spec(&self) -> DimPlan {
        self.plan
    }

    pub open(crate) spec fn num_elems_spec(&self) -> usize {
        self.num_elems
    }

    pub open(crate) spec fn grid_dims_spec(&self) -> Seq<usize> {
        self.grid_dims@
    }

    pub open(crate) spec fn clamped_sc_spec(&self) -> Seq<usize> {
        self.clamped_sc@
    }

    pub open(crate) spec fn data_offset_spec(&self) -> usize {
        self.data_offset
    }

    pub open(crate) spec fn sc_lens_spec(&self) -> Seq<usize> {
        self.sc_lens@
    }

    pub open(crate) spec fn sc_prefix_sums_spec(&self) -> Seq<usize> {
        self.sc_prefix_sums@
    }

    #[cfg(verus_only)]
    #[verifier::opaque]
    pub open(crate) spec fn sc_prefix_sums_wf_spec(&self) -> bool {
        self.sc_prefix_sums_spec().len() == self.sc_lens_spec().len()
            && forall|t: int| #![trigger self.sc_prefix_sums_spec()[t]]
                0 <= t < self.sc_lens_spec().len() ==>
                    self.sc_prefix_sums_spec()[t] as nat == seq_usize_prefix_sum(self.sc_lens_spec(), t)
    }

    #[cfg(verus_only)]
    pub open spec fn wf_spec(&self) -> bool {
        self.plan_spec().wf(self.shape_spec().len())
            && self.sc_shape_spec().len() == self.shape_spec().len()
            && self.num_elems_spec() as nat == shape_prod_spec(self.shape_spec(), self.shape_spec().len() as int)
            && self.nodata_spec().wf_for_dtype_spec(self.dtype_spec())
            && (self.data_offset_spec() as nat)
                + seq_usize_prefix_sum(self.sc_lens_spec(), self.sc_lens_spec().len() as int)
                <= usize::MAX as nat
            && (self.num_elems_spec() == 0 ==> (
                self.grid_dims_spec().len() == 0
                && self.clamped_sc_spec().len() == 0
                && self.sc_lens_spec().len() == 0
                && self.sc_prefix_sums_spec().len() == 0
            ))
            && (self.num_elems_spec() > 0 ==> (
                (forall|d: int| 0 <= d < self.shape_spec().len() ==> #[trigger] self.shape_spec()[d] >= 1 && self.sc_shape_spec()[d] >= 1)
                && self.grid_dims_spec() == crate::tile_proof::grid_dims_spec(self.shape_spec(), self.sc_shape_spec())
                && self.clamped_sc_spec() == crate::tile_proof::clamped_sc_spec(self.shape_spec(), self.sc_shape_spec())
                && self.sc_lens_spec().len() >= 1
                && self.sc_lens_spec().len() as nat == grid_tile_count_spec(self.shape_spec(), self.sc_shape_spec(), self.shape_spec().len() as int)
                && self.sc_lens_spec().len() as nat == crate::order::shape_suffix_prod(self.grid_dims_spec(), 0)
                && self.sc_prefix_sums_wf_spec()
                && seq_usize_prefix_sum(self.sc_lens_spec(), self.sc_lens_spec().len() as int) <= usize::MAX as nat
                && (self.sc_lens_spec().len() > 1 ==> all_lens_pos_spec(self.sc_lens_spec(), self.sc_lens_spec().len() as int))
            ))
    }

    #[cfg(verus_only)]
    pub open spec fn to_spec(&self) -> ChunkHeaderSpec {
        ChunkHeaderSpec {
            dtype: self.dtype_spec(),
            shape: self.shape_spec(),
            sc_shape: self.sc_shape_spec(),
            nodata: self.nodata_spec(),
            perm: self.plan_spec().perm_spec(),
            groups: self.plan_spec().groups_spec(),
            num_elems: self.num_elems_spec(),
            data_offset: self.data_offset_spec(),
            sc_lens: self.sc_lens_spec(),
        }
    }

    #[inline]
    pub fn dtype(&self) -> (res: Dtype)
        ensures
            res == self.dtype_spec(),
    {
        self.dtype
    }

    #[inline]
    pub fn shape(&self) -> (res: &[usize])
        ensures
            res@ == self.shape_spec(),
    {
        self.shape.as_slice()
    }

    #[inline]
    pub fn sc_shape(&self) -> (res: &[usize])
        ensures
            res@ == self.sc_shape_spec(),
    {
        self.sc_shape.as_slice()
    }

    #[inline]
    pub fn nodata(&self) -> (res: NodataValue)
        ensures
            res == self.nodata_spec(),
    {
        self.nodata
    }

    #[inline]
    pub fn plan(&self) -> (res: &DimPlan)
        ensures
            *res == self.plan_spec(),
    {
        &self.plan
    }

    #[inline]
    pub fn num_elems(&self) -> (res: usize)
        ensures
            res == self.num_elems_spec(),
    {
        self.num_elems
    }

    #[inline]
    pub fn grid_dims(&self) -> (res: &[usize])
        ensures
            res@ == self.grid_dims_spec(),
    {
        self.grid_dims.as_slice()
    }

    #[inline]
    pub fn clamped_sc(&self) -> (res: &[usize])
        ensures
            res@ == self.clamped_sc_spec(),
    {
        self.clamped_sc.as_slice()
    }

    #[inline]
    pub fn data_offset(&self) -> (res: usize)
        ensures
            res == self.data_offset_spec(),
    {
        self.data_offset
    }

    #[inline]
    pub fn sc_lens(&self) -> (res: &[usize])
        ensures
            res@ == self.sc_lens_spec(),
    {
        self.sc_lens.as_slice()
    }

    /// Inspect every sub-chunk payload in `encoded` and return `Some(sc_key)` for each
    /// `SC_TAG_DITHERED` (`0xA6`) sub-chunk (bytes `4..20`), or `None` for non-`0xA6` sub-chunks.
    pub fn subchunk_dither_keys(
        &self,
        encoded: &[u8],
    ) -> (res: Result<Vec<Option<[u32; 4]>>, LpcodecError>)
        ensures
            match res {
                Ok(keys) => keys@.len() == self.sc_lens_spec().len(),
                Err(_) => true,
            },
    {
        if self.data_offset > encoded.len() {
            return Err(LpcodecError::TruncatedInput);
        }
        let n_sc = self.sc_lens.len();
        if n_sc == 0 {
            return Ok(Vec::new());
        }
        if n_sc == 1 && self.sc_lens[0] == 0 {
            if self.data_offset >= encoded.len() {
                return Err(LpcodecError::TruncatedInput);
            }
            let sc_len = encoded.len() - self.data_offset;
            let key_opt = read_sc_dither_key_at(encoded, self.data_offset, sc_len);
            let mut out: Vec<Option<[u32; 4]>> = Vec::with_capacity(1);
            out.push(key_opt);
            return Ok(out);
        }
        let mut out: Vec<Option<[u32; 4]>> = Vec::with_capacity(n_sc);
        let mut cur_off: usize = self.data_offset;
        let mut t: usize = 0;
        while t < n_sc
            invariant
                0 <= t <= n_sc,
                n_sc == self.sc_lens_spec().len(),
                cur_off <= encoded@.len(),
                out@.len() == t,
            decreases n_sc - t,
        {
            let sc_len = self.sc_lens[t];
            if sc_len > encoded.len() - cur_off {
                return Err(LpcodecError::TruncatedInput);
            }
            let key_opt = read_sc_dither_key_at(encoded, cur_off, sc_len);
            out.push(key_opt);
            cur_off = cur_off + sc_len;
            t += 1;
        }
        Ok(out)
    }

    /// Build a zero-degradation per-subchunk dither replay plan for re-encoding `encoded`:
    /// - `SC_TAG_DITHERED` (`0xA6`) sub-chunks replay their exact 128-bit `sc_key` (`SubchunkDither::Key`);
    /// - Non-`0xA6` sub-chunks inside a dithered chunk (such as `< 36 B` edge remainder tiles,
    ///   `ALL_NODATA` tiles, or `FloatRel` `BitRound` fallbacks) or tiny `<= 36 B` chunks use
    ///   `SubchunkDither::LosslessPassthrough` so off-lattice dithered remainder samples never shift;
    /// - Chunks with zero `0xA6` sub-chunks and `> 36 B` uncompressed size (undithered `LPCodec1` or
    ///   muxed `LPCodec-Micro` streams) emit `SubchunkDither::Undithered` across all sub-chunks.
    pub fn extract_subchunk_dither(
        &self,
        encoded: &[u8],
    ) -> (res: Result<Vec<crate::dither::SubchunkDither>, LpcodecError>)
        ensures
            match res {
                Ok(plan) => plan@.len() == self.sc_lens_spec().len(),
                Err(_) => true,
            },
    {
        let raw_keys = self.subchunk_dither_keys(encoded)?;
        let n_sc = raw_keys.len();
        let mut has_any_dither = false;
        let mut i: usize = 0;
        while i < n_sc
            invariant
                0 <= i <= n_sc,
                n_sc == raw_keys@.len(),
            decreases n_sc - i,
        {
            if raw_keys[i].is_some() {
                has_any_dither = true;
            }
            i += 1;
        }
        let bw = self.dtype.byte_width();
        let tiny_chunk = self.num_elems <= crate::dither::DITHER_HEADER_BYTES / bw;
        let non_dither_mode = if has_any_dither || tiny_chunk {
            crate::dither::SubchunkDither::LosslessPassthrough
        } else {
            crate::dither::SubchunkDither::Undithered
        };
        let mut plan: Vec<crate::dither::SubchunkDither> = Vec::with_capacity(n_sc);
        let mut j: usize = 0;
        while j < n_sc
            invariant
                0 <= j <= n_sc,
                n_sc == raw_keys@.len(),
                plan@.len() == j,
            decreases n_sc - j,
        {
            match raw_keys[j] {
                Some(k) => plan.push(crate::dither::SubchunkDither::Key(k)),
                None => plan.push(non_dither_mode),
            }
            j += 1;
        }
        Ok(plan)
    }

    pub(crate) fn has_any_dithered_subchunk(&self, encoded: &[u8]) -> (res: bool) {
        match self.subchunk_dither_keys(encoded) {
            Ok(keys) => {
                let mut i: usize = 0;
                while i < keys.len()
                    invariant
                        0 <= i <= keys@.len(),
                    decreases keys@.len() - i,
                {
                    if keys[i].is_some() {
                        return true;
                    }
                    i += 1;
                }
                false
            }
            Err(_) => false,
        }
    }

    pub(crate) fn subchunk_slice_opt<'a>(
        &self,
        encoded: &'a [u8],
        tile_idx: usize,
    ) -> (res: Option<&'a [u8]>) {
        let n_sc = self.sc_lens.len();
        if tile_idx >= n_sc || self.data_offset > encoded.len() {
            return None;
        }
        if n_sc == 1 && self.sc_lens[0] == 0 {
            return Some(&encoded[self.data_offset..]);
        }
        if tile_idx >= self.sc_prefix_sums.len() {
            return None;
        }
        let ps = self.sc_prefix_sums[tile_idx];
        let sc_len = self.sc_lens[tile_idx];
        if ps > encoded.len() - self.data_offset {
            return None;
        }
        let s0 = self.data_offset + ps;
        if sc_len > encoded.len() - s0 {
            return None;
        }
        Some(&encoded[s0..s0 + sc_len])
    }
}

pub(crate) proof fn lemma_parse_chunk_header_shape_bounds(encoded: Seq<u8>, max_elements: usize)
    requires
        parse_chunk_header_spec(encoded, max_elements).is_some(),
    ensures
        ({
            let hdr = parse_chunk_header_spec(encoded, max_elements).unwrap();
            hdr.shape.len() <= 15
            && hdr.sc_shape.len() == hdr.shape.len()
            && hdr.num_elems <= max_elements
            && hdr.num_elems as nat == shape_prod_spec(hdr.shape, hdr.shape.len() as int)
            && is_valid_perm(hdr.perm, hdr.shape.len())
            && (hdr.shape.len() == 0 ==> hdr.groups.len() == 0)
            && (forall|i: int| 0 <= i < hdr.groups.len() ==> #[trigger] hdr.groups[i] >= 1)
            && crate::order::groups_sum(hdr.groups, 0) == hdr.shape.len()
            && (forall|d: int| 0 <= d < hdr.shape.len() ==> #[trigger] hdr.shape[d] <= u32::MAX as usize)
            && (forall|d: int| 0 <= d < hdr.sc_shape.len() ==> #[trigger] hdr.sc_shape[d] <= u32::MAX as usize)
            && (hdr.num_elems > 0 ==> forall|d: int| 0 <= d < hdr.sc_shape.len() ==> #[trigger] hdr.sc_shape[d] >= 1)
        }),
{
    reveal(parse_chunk_header_spec);
    reveal(parse_chunk_meta_spec);
    let bb = bytes_bits(encoded);
    lemma_bytes_bits(encoded);
    crate::bitstream::lemma_wbits_bound(bb, 68, 4);
    vstd::arithmetic::power2::lemma2_to64();
    let (meta, _p_after) = parse_chunk_meta_spec(encoded, max_elements).unwrap();
    let hdr = parse_chunk_header_spec(encoded, max_elements).unwrap();
    let ndim = wbits(bb, 68, 4);
    let (_nd, p_shape) = parse_nodata_spec(bb, meta.dtype).unwrap();
    let p_sc = p_shape + 32 * (ndim as int);
    lemma_read_packed_usizes_opt_len(bb, p_shape, ndim, 32);
    lemma_read_packed_usizes_opt_len(bb, p_sc, ndim, 32);
    assert(hdr.shape == meta.shape
        && hdr.sc_shape == meta.sc_shape
        && hdr.nodata == meta.nodata
        && hdr.perm == meta.perm
        && hdr.groups == meta.groups
        && hdr.num_elems == meta.num_elems);
    assert(vstd::arithmetic::power2::pow2(32) == 0x1_0000_0000nat);
    assert(u32::MAX as usize >= 0xFFFF_FFFFusize);
    assert forall|d: int| 0 <= d < hdr.shape.len() implies #[trigger] hdr.shape[d] <= u32::MAX as usize by {
        lemma_read_packed_usizes_opt_at(bb, p_shape, ndim, 32, d as nat);
        crate::bitstream::lemma_wbits_bound(bb, p_shape + d * 32, 32);
        assert((hdr.shape[d] as nat) < 0x1_0000_0000nat);
    };
    assert forall|d: int| 0 <= d < hdr.sc_shape.len() implies #[trigger] hdr.sc_shape[d] <= u32::MAX as usize by {
        lemma_read_packed_usizes_opt_at(bb, p_sc, ndim, 32, d as nat);
        crate::bitstream::lemma_wbits_bound(bb, p_sc + d * 32, 32);
        assert((hdr.sc_shape[d] as nat) < 0x1_0000_0000nat);
    };
}

pub(crate) proof fn lemma_spec_decode_array_props(encoded: Seq<u8>, max_elements: usize)
    requires
        spec_decode_array(encoded, max_elements).is_some(),
    ensures
        parse_chunk_header_spec(encoded, max_elements).is_some(),
        ({
            let (dtype, shape_seq, orig_bytes) = spec_decode_array(encoded, max_elements).unwrap();
            let hdr = parse_chunk_header_spec(encoded, max_elements).unwrap();
            hdr.dtype == dtype
            && hdr.shape == shape_seq
            && shape_seq.len() <= 15
            && hdr.sc_shape.len() == shape_seq.len()
            && hdr.num_elems <= max_elements
            && hdr.num_elems as nat == shape_prod_spec(shape_seq, shape_seq.len() as int)
            && orig_bytes.len() == (hdr.num_elems as nat) * (dtype.byte_width_spec() as nat)
            && orig_bytes.len() <= isize::MAX as nat
            && (forall|d: int| 0 <= d < shape_seq.len() ==> #[trigger] shape_seq[d] <= u32::MAX as usize)
            && (forall|d: int| 0 <= d < hdr.sc_shape.len() ==> #[trigger] hdr.sc_shape[d] <= u32::MAX as usize)
            && (hdr.num_elems > 0 ==> forall|d: int| 0 <= d < hdr.sc_shape.len() ==> #[trigger] hdr.sc_shape[d] >= 1)
        }),
{
    reveal(spec_decode_array);
    lemma_parse_chunk_header_shape_bounds(encoded, max_elements);
    let hdr = parse_chunk_header_spec(encoded, max_elements).unwrap();
    reveal(parse_chunk_header_spec);
    reveal(parse_chunk_meta_spec);
    if hdr.num_elems == 0 {
        assert(0nat * (hdr.dtype.byte_width_spec() as nat) == 0nat) by (nonlinear_arith);
    } else {
        let clamped_sc = crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape);
        let grid = crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape);
        let def_nd = crate::lp_encode::default_nodata_bits_spec(hdr.dtype, hdr.nodata);
        let tile_raws = decode_all_subchunks_spec(
            encoded, hdr.data_offset, hdr.sc_lens, hdr.shape, grid, clamped_sc,
            hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, def_nd,
            Seq::empty(), 0,
        ).unwrap();
        let elems = global_elems_seq_spec(tile_raws, hdr.shape, grid, clamped_sc, hdr.num_elems);
        crate::tile_proof::lemma_u64_elems_to_le_bytes_len(elems, hdr.dtype);
    }
}

#[inline]
fn read_u32_le_at(bytes: &[u8], off: usize) -> (res: u32)
    requires
        off <= bytes@.len(),
        bytes@.len() - off >= 4,
{
    let b0 = bytes[off] as u32;
    let b1 = bytes[off + 1] as u32;
    let b2 = bytes[off + 2] as u32;
    let b3 = bytes[off + 3] as u32;
    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

#[inline]
fn read_sc_dither_key_at(encoded: &[u8], off: usize, sc_len: usize) -> (res: Option<[u32; 4]>)
    requires
        off <= encoded@.len(),
        sc_len <= encoded@.len() - off,
{
    if sc_len >= crate::dither::DITHER_HEADER_BYTES
        && encoded[off] == crate::dither::SC_TAG_DITHERED
    {
        let k0 = read_u32_le_at(encoded, off + 4);
        let k1 = read_u32_le_at(encoded, off + 8);
        let k2 = read_u32_le_at(encoded, off + 12);
        let k3 = read_u32_le_at(encoded, off + 16);
        Some([k0, k1, k2, k3])
    } else {
        None
    }
}

/// Pure spec: decode `Dtype` from its 4-bit wire ID.
pub open spec fn dtype_from_id_spec(id: nat) -> Option<Dtype> {
    if id == 0 { Some(Dtype::I8) }
    else if id == 1 { Some(Dtype::U8) }
    else if id == 2 { Some(Dtype::I16) }
    else if id == 3 { Some(Dtype::U16) }
    else if id == 4 { Some(Dtype::I32) }
    else if id == 5 { Some(Dtype::U32) }
    else if id == 6 { Some(Dtype::I64) }
    else if id == 7 { Some(Dtype::U64) }
    else if id == 8 { Some(Dtype::F32) }
    else if id == 9 { Some(Dtype::F64) }
    else if id == 10 { Some(Dtype::F16) }
    else if id == 11 { Some(Dtype::BF16) }
    else { None }
}

/// Pure spec: read `count` packed `width`-bit unsigned `usize` words from `bb` at `pos`
/// (returning `None` if any word exceeds `usize::MAX`).
pub open spec fn read_packed_usizes_opt(bb: Seq<nat>, pos: int, count: nat, width: nat) -> Option<Seq<usize>>
    decreases count,
{
    if count == 0 {
        Some(Seq::empty())
    } else {
        match read_packed_usizes_opt(bb, pos, (count - 1) as nat, width) {
            None => None,
            Some(prefix) => {
                let v = wbits(bb, pos + ((count - 1) as int) * (width as int), width);
                if v > usize::MAX as nat {
                    None
                } else {
                    Some(prefix.push(v as usize))
                }
            }
        }
    }
}

/// Parsed chunk header metadata prior to reading the sub-chunk directory.
struct ChunkMeta {
    dtype: Dtype,
    shape: Vec<usize>,
    sc_shape: Vec<usize>,
    nodata: NodataValue,
    plan: DimPlan,
    num_elems: usize,
}

pub struct ChunkMetaSpec {
    pub dtype: Dtype,
    pub shape: Seq<usize>,
    pub sc_shape: Seq<usize>,
    pub nodata: NodataValue,
    pub perm: Seq<usize>,
    pub groups: Seq<usize>,
    pub num_elems: usize,
}

pub open spec fn parse_nodata_spec(bb: Seq<nat>, dtype: Dtype) -> Option<(NodataValue, int)> {
    let nd_kind = wbits(bb, 72, 2);
    if nd_kind == 0 {
        Some((NodataValue::None, 74int))
    } else if nd_kind == 1 {
        let bw = dtype.bit_width_spec() as nat;
        if 74 + (bw as int) > bb.len() {
            None
        } else {
            Some((NodataValue::Bits(wbits(bb, 74, bw) as u64), 74 + (bw as int)))
        }
    } else if nd_kind == 2 && dtype.is_float_spec() {
        Some((NodataValue::FloatNaN, 74int))
    } else {
        None
    }
}

/// Pure spec: parse chunk metadata fields (magic .. groups) from `encoded`, returning `(meta, p_after_groups)`.
#[verifier::opaque]
pub open spec fn parse_chunk_meta_spec(encoded: Seq<u8>, max_elements: usize) -> Option<(ChunkMetaSpec, int)> {
    if encoded.len() > usize::MAX / 8 || encoded.len() < 8 || !(encoded.subrange(0, 8) =~= MAGIC@) {
        None
    } else {
        let bb = bytes_bits(encoded);
        if 74 > bb.len() {
            None
        } else {
            match dtype_from_id_spec(wbits(bb, 64, 4)) {
                None => None,
                Some(dtype) => {
                    let ndim = wbits(bb, 68, 4);
                    match parse_nodata_spec(bb, dtype) {
                        None => None,
                        Some((nodata, p_shape)) => {
                            let p_sc = p_shape + 32 * (ndim as int);
                            let p_perm = p_sc + 32 * (ndim as int);
                            let p_ng = p_perm + 4 * (ndim as int);
                            if p_ng + 4 > bb.len() {
                                None
                            } else {
                                let ng = wbits(bb, p_ng, 4);
                                let p_groups = p_ng + 4;
                                let p_after = p_groups + 4 * (ng as int);
                                if p_after > bb.len() {
                                    None
                                } else {
                                    match (
                                        read_packed_usizes_opt(bb, p_shape, ndim, 32),
                                        read_packed_usizes_opt(bb, p_sc, ndim, 32),
                                        read_packed_usizes_opt(bb, p_perm, ndim, 4),
                                        read_packed_usizes_opt(bb, p_groups, ng, 4),
                                    ) {
                                        (Some(shape), Some(sc_shape), Some(perm), Some(groups)) => {
                                            let ne = shape_prod_spec(shape, ndim as int);
                                            let valid_sc = ne == 0 || (forall|i: int| 0 <= i < ndim ==> #[trigger] sc_shape[i] > 0);
                                            let valid_plan = is_valid_perm(perm, ndim)
                                                && (ndim == 0 ==> groups.len() == 0)
                                                && (forall|i: int| 0 <= i < groups.len() ==> #[trigger] groups[i] >= 1)
                                                && crate::order::groups_sum(groups, 0) == ndim;
                                            if ne > max_elements as nat || !valid_sc || !valid_plan {
                                                None
                                            } else {
                                                Some((
                                                    ChunkMetaSpec {
                                                        dtype,
                                                        shape,
                                                        sc_shape,
                                                        nodata,
                                                        perm,
                                                        groups,
                                                        num_elems: ne as usize,
                                                    },
                                                    p_after,
                                                ))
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
    }
}

pub open spec fn all_lens_pos_spec(lens: Seq<usize>, k: int) -> bool
    decreases k,
{
    if k <= 0 {
        true
    } else {
        lens[k - 1] >= 1 && all_lens_pos_spec(lens, k - 1)
    }
}

proof fn lemma_all_lens_pos_false_at(lens: Seq<usize>, k: int, bad: int)
    requires
        0 <= bad < k <= lens.len(),
        lens[bad] == 0,
    ensures
        !all_lens_pos_spec(lens, k),
    decreases k - bad,
{
    if bad + 1 < k {
        lemma_all_lens_pos_false_at(lens, k - 1, bad);
    }
}

pub open spec fn parse_subchunk_dir_spec(
    encoded: Seq<u8>,
    p_after: int,
    meta: ChunkMetaSpec,
) -> Option<ChunkHeaderSpec> {
    let bb = bytes_bits(encoded);
    let ndim = meta.shape.len();
    if meta.num_elems == 0 {
        let off = ((p_after as nat) + 7) / 8;
        if !align_zero_padded_spec(bb, p_after) || off != encoded.len() {
            None
        } else {
            Some(ChunkHeaderSpec {
                dtype: meta.dtype,
                shape: meta.shape,
                sc_shape: meta.sc_shape,
                nodata: meta.nodata,
                perm: meta.perm,
                groups: meta.groups,
                num_elems: 0usize,
                data_offset: off as usize,
                sc_lens: Seq::empty(),
            })
        }
    } else {
        let num_sc = grid_tile_count_spec(meta.shape, meta.sc_shape, ndim as int);
        if num_sc == 0 || num_sc > usize::MAX as nat {
            None
        } else if num_sc == 1 {
            let off = ((p_after as nat) + 7) / 8;
            if !align_zero_padded_spec(bb, p_after) || off >= encoded.len() {
                None
            } else {
                Some(ChunkHeaderSpec {
                    dtype: meta.dtype,
                    shape: meta.shape,
                    sc_shape: meta.sc_shape,
                    nodata: meta.nodata,
                    perm: meta.perm,
                    groups: meta.groups,
                    num_elems: meta.num_elems,
                    data_offset: off as usize,
                    sc_lens: Seq::empty().push((encoded.len() - off) as usize),
                })
            }
        } else if p_after + 1 > bb.len() {
            None
        } else {
            let use_u32 = bb[p_after] != 0;
            let entry_w: nat = if use_u32 { 4 } else { 2 };
            let dir_off = ((p_after as nat) + 1 + 7) / 8;
            let dir_bytes = num_sc * entry_w;
            if !align_zero_padded_spec(bb, p_after + 1)
                || dir_off > encoded.len()
                || dir_bytes > (encoded.len() - dir_off) as nat
            {
                None
            } else {
                let lens = Seq::new(num_sc, |si: int| dir_entry_len_spec(encoded, dir_off as int, si, use_u32));
                let dir_end = dir_off + dir_bytes;
                let all_pos = all_lens_pos_spec(lens, num_sc as int);
                let total = seq_usize_prefix_sum(lens, num_sc as int);
                if !all_pos || total != (encoded.len() - dir_end) as nat {
                    None
                } else {
                    Some(ChunkHeaderSpec {
                        dtype: meta.dtype,
                        shape: meta.shape,
                        sc_shape: meta.sc_shape,
                        nodata: meta.nodata,
                        perm: meta.perm,
                        groups: meta.groups,
                        num_elems: meta.num_elems,
                        data_offset: dir_end as usize,
                        sc_lens: lens,
                    })
                }
            }
        }
    }
}

/// Pure spec: deterministic chunk header + sub-chunk directory parser matching `parse_chunk_directory`.
#[verifier::opaque]
pub open spec fn parse_chunk_header_spec(encoded: Seq<u8>, max_elements: usize) -> Option<ChunkHeaderSpec> {
    match parse_chunk_meta_spec(encoded, max_elements) {
        Some((meta, p_after)) => parse_subchunk_dir_spec(encoded, p_after, meta),
        None => None,
    }
}

/// Pure spec: sub-chunk directory prefix parser matching `parse_chunk_directory_prefix`
/// (does not require sub-chunk payload bytes to be present in `prefix`; single-subchunk chunks
/// report `sc_lens == [0]` indicating "from `data_offset` to end of chunk").
pub open spec fn parse_subchunk_dir_prefix_spec(
    prefix: Seq<u8>,
    p_after: int,
    meta: ChunkMetaSpec,
) -> Option<ChunkHeaderSpec> {
    let bb = bytes_bits(prefix);
    let ndim = meta.shape.len();
    if meta.num_elems == 0 {
        let off = ((p_after as nat) + 7) / 8;
        if !align_zero_padded_spec(bb, p_after) || off > prefix.len() {
            None
        } else {
            Some(ChunkHeaderSpec {
                dtype: meta.dtype,
                shape: meta.shape,
                sc_shape: meta.sc_shape,
                nodata: meta.nodata,
                perm: meta.perm,
                groups: meta.groups,
                num_elems: 0usize,
                data_offset: off as usize,
                sc_lens: Seq::empty(),
            })
        }
    } else {
        let num_sc = grid_tile_count_spec(meta.shape, meta.sc_shape, ndim as int);
        if num_sc == 0 || num_sc > usize::MAX as nat {
            None
        } else if num_sc == 1 {
            let off = ((p_after as nat) + 7) / 8;
            if !align_zero_padded_spec(bb, p_after) || off > prefix.len() {
                None
            } else {
                Some(ChunkHeaderSpec {
                    dtype: meta.dtype,
                    shape: meta.shape,
                    sc_shape: meta.sc_shape,
                    nodata: meta.nodata,
                    perm: meta.perm,
                    groups: meta.groups,
                    num_elems: meta.num_elems,
                    data_offset: off as usize,
                    sc_lens: Seq::empty().push(0usize),
                })
            }
        } else if p_after + 1 > bb.len() {
            None
        } else {
            let use_u32 = bb[p_after] != 0;
            let entry_w: nat = if use_u32 { 4 } else { 2 };
            let dir_off = ((p_after as nat) + 1 + 7) / 8;
            let dir_bytes = num_sc * entry_w;
            if !align_zero_padded_spec(bb, p_after + 1)
                || dir_off > prefix.len()
                || dir_bytes > (prefix.len() - dir_off) as nat
            {
                None
            } else {
                let lens = Seq::new(num_sc, |si: int| dir_entry_len_spec(prefix, dir_off as int, si, use_u32));
                let dir_end = dir_off + dir_bytes;
                let all_pos = all_lens_pos_spec(lens, num_sc as int);
                let total = seq_usize_prefix_sum(lens, num_sc as int);
                if !all_pos || total > (usize::MAX - dir_end) as nat {
                    None
                } else {
                    Some(ChunkHeaderSpec {
                        dtype: meta.dtype,
                        shape: meta.shape,
                        sc_shape: meta.sc_shape,
                        nodata: meta.nodata,
                        perm: meta.perm,
                        groups: meta.groups,
                        num_elems: meta.num_elems,
                        data_offset: dir_end as usize,
                        sc_lens: lens,
                    })
                }
            }
        }
    }
}

/// Pure spec: deterministic chunk header + sub-chunk directory prefix parser matching
/// `parse_chunk_directory_prefix`.
#[verifier::opaque]
pub open spec fn parse_chunk_header_prefix_spec(
    prefix: Seq<u8>,
    max_elements: usize,
) -> Option<ChunkHeaderSpec> {
    match parse_chunk_meta_spec(prefix, max_elements) {
        Some((meta, p_after)) => parse_subchunk_dir_prefix_spec(prefix, p_after, meta),
        None => None,
    }
}

/// Pure spec: exact byte slice of tile `tid` inside `encoded` addressed by `hdr`
/// (handles both full-chunk headers and prefix headers with single-subchunk sentinel `sc_lens == [0]`).
pub open spec fn dir_tile_slice_spec(encoded: Seq<u8>, hdr: ChunkHeaderSpec, tid: nat) -> Seq<u8> {
    if hdr.sc_lens.len() == 1 && hdr.sc_lens[0] == 0 {
        encoded.subrange(hdr.data_offset as int, encoded.len() as int)
    } else {
        let start = (hdr.data_offset as int) + (seq_usize_prefix_sum(hdr.sc_lens, tid as int) as int);
        encoded.subrange(start, start + (hdr.sc_lens[tid as int] as int))
    }
}

proof fn lemma_read_packed_usizes_prefix_agree(
    bb_p: Seq<nat>,
    bb_e: Seq<nat>,
    pos: int,
    count: nat,
    width: nat,
)
    requires
        0 <= pos,
        pos + (count as int) * (width as int) <= bb_p.len(),
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
    ensures
        read_packed_usizes_opt(bb_p, pos, count, width) == read_packed_usizes_opt(bb_e, pos, count, width),
    decreases count,
{
    if count > 0 {
        let prev = (count - 1) as nat;
        assert((prev as int) * (width as int) + (width as int) == (count as int) * (width as int)) by (nonlinear_arith)
            requires prev + 1 == count;
        lemma_read_packed_usizes_prefix_agree(bb_p, bb_e, pos, prev, width);
        let p_i = pos + (prev as int) * (width as int);
        assert(bb_p.subrange(p_i, p_i + (width as int)) =~= bb_e.subrange(p_i, p_i + (width as int)));
        crate::bitstream::lemma_wbits_subrange(bb_p, p_i, p_i + (width as int), 0, width);
        crate::bitstream::lemma_wbits_subrange(bb_e, p_i, p_i + (width as int), 0, width);
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(25))]
proof fn lemma_parse_chunk_meta_prefix_agree(
    prefix: Seq<u8>,
    encoded: Seq<u8>,
    max_elements: usize,
)
    requires
        prefix.len() <= encoded.len(),
        encoded.len() <= usize::MAX / 8,
        encoded.subrange(0, prefix.len() as int) =~= prefix,
        parse_chunk_meta_spec(prefix, max_elements).is_some(),
    ensures
        parse_chunk_meta_spec(encoded, max_elements) == parse_chunk_meta_spec(prefix, max_elements),
{
    reveal(parse_chunk_meta_spec);
    let tail = encoded.subrange(prefix.len() as int, encoded.len() as int);
    assert(encoded =~= prefix + tail);
    crate::bitstream::lemma_bytes_bits_concat(prefix, tail);
    let bb_p = bytes_bits(prefix);
    let bb_e = bytes_bits(encoded);
    lemma_bytes_bits(prefix);
    lemma_bytes_bits(encoded);
    assert(bb_e.subrange(0, bb_p.len() as int) =~= bb_p);
    assert(encoded.subrange(0, 8) =~= prefix.subrange(0, 8));
    // dtype_id at 64..68, ndim at 68..72, nodata_kind at 72..74
    assert(bb_e.subrange(64, 68) =~= bb_p.subrange(64, 68));
    crate::bitstream::lemma_wbits_subrange(bb_p, 64, 68, 0, 4);
    crate::bitstream::lemma_wbits_subrange(bb_e, 64, 68, 0, 4);
    assert(bb_e.subrange(68, 72) =~= bb_p.subrange(68, 72));
    crate::bitstream::lemma_wbits_subrange(bb_p, 68, 72, 0, 4);
    crate::bitstream::lemma_wbits_subrange(bb_e, 68, 72, 0, 4);
    assert(bb_e.subrange(72, 74) =~= bb_p.subrange(72, 74));
    crate::bitstream::lemma_wbits_subrange(bb_p, 72, 74, 0, 2);
    crate::bitstream::lemma_wbits_subrange(bb_e, 72, 74, 0, 2);
    let dtype = dtype_from_id_spec(wbits(bb_p, 64, 4)).unwrap();
    let ndim = wbits(bb_p, 68, 4);
    if wbits(bb_p, 72, 2) == 1 {
        let bw = dtype.bit_width_spec() as nat;
        assert(bb_e.subrange(74, 74 + (bw as int)) =~= bb_p.subrange(74, 74 + (bw as int)));
        crate::bitstream::lemma_wbits_subrange(bb_p, 74, 74 + (bw as int), 0, bw);
        crate::bitstream::lemma_wbits_subrange(bb_e, 74, 74 + (bw as int), 0, bw);
    }
    let (_, p_shape) = parse_nodata_spec(bb_p, dtype).unwrap();
    let p_sc = p_shape + 32 * (ndim as int);
    let p_perm = p_sc + 32 * (ndim as int);
    let p_ng = p_perm + 4 * (ndim as int);
    assert(bb_e.subrange(p_ng, p_ng + 4) =~= bb_p.subrange(p_ng, p_ng + 4));
    crate::bitstream::lemma_wbits_subrange(bb_p, p_ng, p_ng + 4, 0, 4);
    crate::bitstream::lemma_wbits_subrange(bb_e, p_ng, p_ng + 4, 0, 4);
    let ng = wbits(bb_p, p_ng, 4);
    let p_groups = p_ng + 4;
    lemma_read_packed_usizes_prefix_agree(bb_p, bb_e, p_shape, ndim, 32);
    lemma_read_packed_usizes_prefix_agree(bb_p, bb_e, p_sc, ndim, 32);
    lemma_read_packed_usizes_prefix_agree(bb_p, bb_e, p_perm, ndim, 4);
    lemma_read_packed_usizes_prefix_agree(bb_p, bb_e, p_groups, ng, 4);
}

/// **THEOREM (Prefix-Directory Agreement with Full Chunk Header)**:
/// For ANY leading byte prefix `prefix` of a valid `LPCodec1` chunk `encoded`:
/// if `parse_chunk_header_prefix_spec(prefix, max_elements) == Some(pdir)` and
/// `parse_chunk_header_spec(encoded, max_elements) == Some(fdir)`, then:
/// 1. Every metadata field (`dtype`, `shape`, `sc_shape`, `nodata`, `perm`, `groups`, `num_elems`,
///    `data_offset`, and tile count `sc_lens.len()`) is identical.
/// 2. For multi-subchunk chunks (`sc_lens.len() > 1`), `pdir.sc_lens == fdir.sc_lens` identically.
/// 3. For single-subchunk chunks (`sc_lens.len() == 1`), `pdir.sc_lens == [0]` ("to end of chunk")
///    and `dir_tile_slice_spec(encoded, pdir, 0) == dir_tile_slice_spec(encoded, fdir, 0)`.
/// 4. In all cases, for every tile `tid < fdir.sc_lens.len()`, `dir_tile_slice_spec(encoded, pdir, tid)`
///    equals the exact sub-chunk byte slice `dir_tile_slice_spec(encoded, fdir, tid)` decoded by
///    `spec_decode_array(encoded, max_elements)`!
#[cfg_attr(verus_only, verifier::rlimit(20))]
pub proof fn lemma_prefix_dir_agrees_with_full_chunk(
    prefix: Seq<u8>,
    encoded: Seq<u8>,
    max_elements: usize,
)
    requires
        prefix.len() <= encoded.len(),
        encoded.subrange(0, prefix.len() as int) =~= prefix,
        parse_chunk_header_prefix_spec(prefix, max_elements).is_some(),
        parse_chunk_header_spec(encoded, max_elements).is_some(),
    ensures
        ({
            let pdir = parse_chunk_header_prefix_spec(prefix, max_elements).unwrap();
            let fdir = parse_chunk_header_spec(encoded, max_elements).unwrap();
            pdir.dtype == fdir.dtype
            && pdir.shape == fdir.shape
            && pdir.sc_shape == fdir.sc_shape
            && pdir.nodata == fdir.nodata
            && pdir.perm == fdir.perm
            && pdir.groups == fdir.groups
            && pdir.num_elems == fdir.num_elems
            && pdir.data_offset == fdir.data_offset
            && pdir.sc_lens.len() == fdir.sc_lens.len()
            && (fdir.sc_lens.len() > 1 ==> pdir.sc_lens =~= fdir.sc_lens)
            && (fdir.sc_lens.len() == 1 ==> pdir.sc_lens =~= seq![0usize] && fdir.data_offset + fdir.sc_lens[0] == encoded.len())
            && forall|tid: nat| tid < fdir.sc_lens.len() ==>
                #[trigger] dir_tile_slice_spec(encoded, pdir, tid)
                    =~= dir_tile_slice_spec(encoded, fdir, tid)
        }),
{
    reveal(parse_chunk_header_prefix_spec);
    reveal(parse_chunk_header_spec);
    assert(encoded.len() <= usize::MAX / 8) by {
        reveal(parse_chunk_meta_spec);
    };
    lemma_parse_chunk_meta_prefix_agree(prefix, encoded, max_elements);
    let (meta, p_after) = parse_chunk_meta_spec(prefix, max_elements).unwrap();
    let pdir = parse_chunk_header_prefix_spec(prefix, max_elements).unwrap();
    let fdir = parse_chunk_header_spec(encoded, max_elements).unwrap();
    let tail = encoded.subrange(prefix.len() as int, encoded.len() as int);
    assert(encoded =~= prefix + tail);
    crate::bitstream::lemma_bytes_bits_concat(prefix, tail);
    let bb_p = bytes_bits(prefix);
    let bb_e = bytes_bits(encoded);
    lemma_bytes_bits(prefix);
    lemma_bytes_bits(encoded);
    assert(bb_e.subrange(0, bb_p.len() as int) =~= bb_p);
    if meta.num_elems > 0 {
        let num_sc = grid_tile_count_spec(meta.shape, meta.sc_shape, meta.shape.len() as int);
        if num_sc == 1 {
            assert(pdir.sc_lens =~= seq![0usize]);
            assert(fdir.sc_lens =~= seq![(encoded.len() - fdir.data_offset) as usize]);
            assert(seq_usize_prefix_sum(fdir.sc_lens, 0) == 0nat);
            assert(dir_tile_slice_spec(encoded, pdir, 0nat) =~= dir_tile_slice_spec(encoded, fdir, 0nat));
        } else {
            assert(bb_e[p_after] == bb_p[p_after]);
            let use_u32 = bb_p[p_after] != 0;
            let entry_w: nat = if use_u32 { 4 } else { 2 };
            let dir_off = ((p_after as nat) + 1 + 7) / 8;
            assert forall|si: int| 0 <= si < num_sc implies
                #[trigger] pdir.sc_lens[si] == fdir.sc_lens[si]
            by {
                let p = (dir_off as int) + si * (entry_w as int);
                assert(p + (entry_w as int) <= (dir_off as int) + (num_sc as int) * (entry_w as int)) by (nonlinear_arith)
                    requires 0 <= si < num_sc, entry_w >= 2, p == (dir_off as int) + si * (entry_w as int);
                assert(encoded[p] == prefix[p] && encoded[p + 1] == prefix[p + 1]);
                if use_u32 {
                    assert(encoded[p + 2] == prefix[p + 2] && encoded[p + 3] == prefix[p + 3]);
                }
            };
            assert(pdir.sc_lens =~= fdir.sc_lens);
        }
    }
}

/// Helper lemma: `read_packed_usizes_opt` agrees with an elementwise-matching `Seq<usize>`.
pub proof fn lemma_read_packed_usizes_opt_eq(
    bb: Seq<nat>,
    pos: int,
    s: Seq<usize>,
    width: nat,
)
    requires
        forall|k: int| 0 <= k < s.len() ==> #[trigger] s[k] as nat == wbits(bb, pos + k * (width as int), width),
    ensures
        read_packed_usizes_opt(bb, pos, s.len(), width) == Some(s),
    decreases s.len(),
{
    if s.len() == 0 {
        assert(s =~= Seq::empty());
    } else {
        let pref = s.subrange(0, s.len() as int - 1);
        lemma_read_packed_usizes_opt_eq(bb, pos, pref, width);
        assert(pref.push(s[s.len() as int - 1]) =~= s);
    }
}

/// Helper lemma: if word `bad < count` exceeds `usize::MAX`, `read_packed_usizes_opt` is `None`.
proof fn lemma_read_packed_usizes_opt_overflow(
    bb: Seq<nat>,
    pos: int,
    count: nat,
    width: nat,
    bad: nat,
)
    requires
        bad < count,
        wbits(bb, pos + (bad as int) * (width as int), width) > usize::MAX as nat,
    ensures
        read_packed_usizes_opt(bb, pos, count, width).is_none(),
    decreases count - bad,
{
    if bad + 1 < count {
        lemma_read_packed_usizes_opt_overflow(bb, pos, (count - 1) as nat, width, bad);
    }
}

proof fn lemma_dtype_from_id_spec(id: u8)
    ensures
        id > 11 ==> dtype_from_id_spec(id as nat).is_none(),
        forall|dt: Dtype| #[trigger] dt.to_id_spec() == id ==> dtype_from_id_spec(id as nat) == Some(dt),
{}

proof fn lemma_grid_tile_count_monotone(shape: Seq<usize>, sc_shape: Seq<usize>, a: int, b: int)
    requires
        0 <= a <= b <= shape.len(),
        sc_shape.len() == shape.len(),
        forall|k: int| 0 <= k < shape.len() ==> #[trigger] shape[k] >= 1,
    ensures
        grid_tile_count_spec(shape, sc_shape, a) <= grid_tile_count_spec(shape, sc_shape, b),
    decreases b - a,
{
    if a < b {
        lemma_grid_tile_count_monotone(shape, sc_shape, a, b - 1);
        let f = shape[b - 1] as nat;
        let s0 = sc_shape[b - 1] as nat;
        let s1 = if s0 < 1 { 1nat } else { s0 };
        let s = if s1 > f { f } else { s1 };
        let g = ((f - 1) as nat) / s + 1;
        let prev = grid_tile_count_spec(shape, sc_shape, b - 1);
        assert(prev <= prev * g) by (nonlinear_arith)
            requires g >= 1;
    }
}

pub proof fn lemma_grid_tile_count_pos_pub(shape: Seq<usize>, sc_shape: Seq<usize>, k: int)
    requires
        0 <= k <= shape.len(),
        sc_shape.len() == shape.len(),
        forall|i: int| 0 <= i < k ==> #[trigger] shape[i] >= 1,
    ensures
        grid_tile_count_spec(shape, sc_shape, k) >= 1,
{
    lemma_grid_tile_count_pos(shape, sc_shape, k);
}

pub proof fn lemma_shape_prod_nonzero_all_pos_pub(shape: Seq<usize>, k: int)
    requires
        0 <= k <= shape.len(),
        shape_prod_spec(shape, k) > 0,
    ensures
        forall|i: int| 0 <= i < k ==> #[trigger] shape[i] >= 1,
{
    lemma_shape_prod_nonzero_all_pos(shape, k);
}

proof fn lemma_grid_tile_count_pos(shape: Seq<usize>, sc_shape: Seq<usize>, k: int)
    requires
        0 <= k <= shape.len(),
        sc_shape.len() == shape.len(),
        forall|i: int| 0 <= i < k ==> #[trigger] shape[i] >= 1,
    ensures
        grid_tile_count_spec(shape, sc_shape, k) >= 1,
    decreases k,
{
    if k > 0 {
        lemma_grid_tile_count_pos(shape, sc_shape, k - 1);
        assert(shape[k - 1] >= 1);
        let f = shape[k - 1] as nat;
        let s0 = sc_shape[k - 1] as nat;
        let s1 = if s0 < 1 { 1nat } else { s0 };
        let s = if s1 > f { f } else { s1 };
        let g = ((f - 1) as nat) / s + 1;
        let prev = grid_tile_count_spec(shape, sc_shape, k - 1);
        assert(prev * g >= 1) by (nonlinear_arith)
            requires prev >= 1, g >= 1;
    }
}

pub proof fn lemma_prefix_sum_monotone_pub(lens: Seq<usize>, a: int, b: int)
    requires
        0 <= a <= b <= lens.len(),
    ensures
        seq_usize_prefix_sum(lens, a) <= seq_usize_prefix_sum(lens, b),
{
    lemma_prefix_sum_monotone(lens, a, b);
}

proof fn lemma_prefix_sum_monotone(lens: Seq<usize>, a: int, b: int)
    requires
        0 <= a <= b <= lens.len(),
    ensures
        seq_usize_prefix_sum(lens, a) <= seq_usize_prefix_sum(lens, b),
    decreases b - a,
{
    if a < b {
        lemma_prefix_sum_monotone(lens, a, b - 1);
    }
}

/// Helper lemma: indexing into a `Some(s)` returned by `read_packed_usizes_opt`.
proof fn lemma_read_packed_usizes_opt_at(
    bb: Seq<nat>,
    pos: int,
    count: nat,
    width: nat,
    idx: nat,
)
    requires
        idx < count,
        read_packed_usizes_opt(bb, pos, count, width).is_some(),
    ensures
        read_packed_usizes_opt(bb, pos, count, width).unwrap().len() == count,
        read_packed_usizes_opt(bb, pos, count, width).unwrap()[idx as int] as nat
            == wbits(bb, pos + (idx as int) * (width as int), width),
    decreases count - idx,
{
    lemma_read_packed_usizes_opt_len(bb, pos, count, width);
    if idx + 1 < count {
        lemma_read_packed_usizes_opt_at(bb, pos, (count - 1) as nat, width, idx);
    }
}

proof fn lemma_read_packed_usizes_opt_len(bb: Seq<nat>, pos: int, count: nat, width: nat)
    requires
        read_packed_usizes_opt(bb, pos, count, width).is_some(),
    ensures
        read_packed_usizes_opt(bb, pos, count, width).unwrap().len() == count,
    decreases count,
{
    if count > 0 {
        lemma_read_packed_usizes_opt_len(bb, pos, (count - 1) as nat, width);
    }
}

proof fn lemma_shape_prod_nonzero_all_pos(shape: Seq<usize>, k: int)
    requires
        0 <= k <= shape.len(),
        shape_prod_spec(shape, k) > 0,
    ensures
        forall|i: int| 0 <= i < k ==> #[trigger] shape[i] >= 1,
    decreases k,
{
    if k > 0 {
        if shape[k - 1] == 0 {
            assert(shape_prod_spec(shape, k - 1) * 0nat == 0nat) by (nonlinear_arith);
            assert(false);
        }
        assert(shape_prod_spec(shape, k - 1) > 0) by (nonlinear_arith)
            requires shape_prod_spec(shape, k) == shape_prod_spec(shape, k - 1) * (shape[k - 1] as nat),
                     shape_prod_spec(shape, k) > 0;
        lemma_shape_prod_nonzero_all_pos(shape, k - 1);
    }
}

/// Parse and validate an `LPCodec1` chunk header and byte-aligned sub-chunk length directory
/// without allocating element output buffers.
///
/// Formally verified 100% panic-free, overflow-free, sound, AND complete against `parse_chunk_header_spec`!
pub fn parse_chunk_directory(
    encoded: &[u8],
    max_elements: usize,
) -> (res: Result<ChunkDirectory, LpcodecError>)
    ensures
        match res {
            Ok(dir) => {
                dir.wf_spec()
                && dir.num_elems_spec() <= max_elements
                && dir.plan_spec().wf(dir.shape_spec().len())
                && dir.sc_shape_spec().len() == dir.shape_spec().len()
                && dir.data_offset_spec() <= encoded@.len()
                && parse_chunk_header_spec(encoded@, max_elements) == Some(dir.to_spec())
            }
            Err(_) => parse_chunk_header_spec(encoded@, max_elements).is_none(),
        },
{
    parse_chunk_directory_inner(encoded, max_elements, true)
}

/// Parse an `LPCodec1` chunk header and sub-chunk directory from a leading prefix slice
/// (without requiring the sub-chunk payload bytes to be present in `prefix`).
///
/// Formally verified 100% panic-free, overflow-free, sound, AND complete against
/// `parse_chunk_header_prefix_spec`, and proved via `lemma_prefix_dir_agrees_with_full_chunk`
/// to agree identically with `parse_chunk_directory` on every full chunk!
/// When `dir.sc_lens().len() == 1`, `dir.sc_lens()[0] == 0` indicates "to end of chunk".
pub fn parse_chunk_directory_prefix(
    prefix: &[u8],
    max_elements: usize,
) -> (res: Result<ChunkDirectory, LpcodecError>)
    ensures
        match res {
            Ok(dir) => {
                dir.wf_spec()
                && dir.num_elems_spec() <= max_elements
                && dir.plan_spec().wf(dir.shape_spec().len())
                && dir.sc_shape_spec().len() == dir.shape_spec().len()
                && dir.data_offset_spec() <= prefix@.len()
                && parse_chunk_header_prefix_spec(prefix@, max_elements) == Some(dir.to_spec())
            }
            Err(_) => parse_chunk_header_prefix_spec(prefix@, max_elements).is_none(),
        },
{
    parse_chunk_directory_inner(prefix, max_elements, false)
}

proof fn lemma_grid_tile_count_zero_at(shape: Seq<usize>, sc_shape: Seq<usize>, z: int, k: int)
    requires
        0 <= z < k <= shape.len(),
        shape[z] == 0,
    ensures
        grid_tile_count_spec(shape, sc_shape, k) == 0nat,
    decreases k - z,
{
    if k - 1 == z {
        assert(shape[k - 1] == 0);
    } else if shape[k - 1] != 0 {
        lemma_grid_tile_count_zero_at(shape, sc_shape, z, k - 1);
        let f = shape[k - 1] as nat;
        let s0 = sc_shape[k - 1] as nat;
        let s1 = if s0 < 1 { 1nat } else { s0 };
        let s = if s1 > f { f } else { s1 };
        let g = ((f - 1) as nat) / s + 1;
        assert(0nat * g == 0nat);
    }
}

fn read_packed_usizes(
    reader: &mut BitReader<'_>,
    count: usize,
    width: u32,
) -> (res: Result<Vec<usize>, LpcodecError>)
    requires
        old(reader).wf(),
        width <= 64,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(out) => {
                out@.len() == count
                && old(reader).pos() + (count as nat) * (width as nat) <= 8 * old(reader).data_spec().len()
                && final(reader).pos() == old(reader).pos() + (count as nat) * (width as nat)
                && read_packed_usizes_opt(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    count as nat,
                    width as nat,
                ) == Some(out@)
            }
            Err(_) => {
                old(reader).pos() + (count as nat) * (width as nat) > 8 * old(reader).data_spec().len()
                || read_packed_usizes_opt(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    count as nat,
                    width as nat,
                ).is_none()
            }
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    let ghost p0 = reader.pos() as int;
    proof { lemma_bytes_bits(reader.data_spec()); }
    let mut out: Vec<usize> = Vec::with_capacity(count);
    let mut i: usize = 0;
    while i < count
        invariant
            0 <= i <= count,
            width <= 64,
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            bb.len() == 8 * old(reader).data_spec().len(),
            p0 == old(reader).pos() as int,
            reader.pos() as int == p0 + (i as int) * (width as int),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> #[trigger] out@[k] as nat == wbits(bb, p0 + k * (width as int), width as nat),
        decreases count - i,
    {
        let v_u64 = match reader.read_bits(width) {
            Ok(v) => v,
            Err(e) => {
                proof {
                    assert((i as int) * (width as int) + (width as int) == (i as int + 1) * (width as int)) by (nonlinear_arith);
                    assert((i as int + 1) * (width as int) <= (count as int) * (width as int)) by (nonlinear_arith)
                        requires 0 <= i < count, width >= 0;
                }
                return Err(e);
            }
        };
        if v_u64 > usize::MAX as u64 {
            proof {
                lemma_read_packed_usizes_opt_overflow(bb, p0, count as nat, width as nat, i as nat);
            }
            return Err(LpcodecError::InvalidHeader("packed word exceeds usize"));
        }
        out.push(v_u64 as usize);
        proof {
            assert((i as int) * (width as int) + (width as int) == (i as int + 1) * (width as int)) by (nonlinear_arith);
        }
        i += 1;
    }
    proof {
        reader.lemma_wf_pos_bound();
        lemma_read_packed_usizes_opt_eq(bb, p0, out@, width as nat);
    }
    Ok(out)
}

fn all_usize_pos(slice: &[usize]) -> (ok: bool)
    ensures
        ok <==> (forall|i: int| 0 <= i < slice@.len() ==> #[trigger] slice@[i] > 0),
{
    let mut i: usize = 0;
    while i < slice.len()
        invariant
            0 <= i <= slice@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] slice@[k] > 0,
        decreases slice@.len() - i,
    {
        if slice[i] == 0 {
            return false;
        }
        i += 1;
    }
    true
}

fn read_nodata_header(
    reader: &mut BitReader<'_>,
    dtype: Dtype,
) -> (res: Result<NodataValue, LpcodecError>)
    requires
        old(reader).wf(),
        old(reader).pos() == 72,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(nd) => {
                old(reader).pos() + 2 <= 8 * old(reader).data_spec().len()
                && nd.wf_for_dtype_spec(dtype)
                && parse_nodata_spec(bytes_bits(old(reader).data_spec()), dtype)
                    == Some((nd, final(reader).pos() as int))
            }
            Err(_) => {
                74 > 8 * old(reader).data_spec().len()
                || parse_nodata_spec(bytes_bits(old(reader).data_spec()), dtype).is_none()
            }
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    proof { lemma_bytes_bits(reader.data_spec()); }
    let nodata_kind = reader.read_bits(2)?;
    match nodata_kind {
        0 => Ok(NodataValue::None),
        1 => {
            let bw = dtype.bit_width();
            let v = reader.read_bits(bw)?;
            proof {
                let wm = dtype.width_mask_spec();
                crate::bitstream::lemma_wbits_bound(bb, 74, bw as nat);
                if bw < 64 {
                    crate::bitstream::lemma_pow2_eq_u64_shift(bw);
                    assert(v < (1u64 << bw));
                    assert((v & wm) == v) by (bit_vector)
                        requires (bw == 8 && wm == 0xFFu64 && v < (1u64 << 8u32))
                              || (bw == 16 && wm == 0xFFFFu64 && v < (1u64 << 16u32))
                              || (bw == 32 && wm == 0xFFFF_FFFFu64 && v < (1u64 << 32u32));
                } else {
                    assert((v & wm) == v) by (bit_vector) requires wm == 0xFFFF_FFFF_FFFF_FFFFu64;
                }
            }
            Ok(NodataValue::Bits(v))
        }
        2 => {
            if !dtype.is_float() {
                Err(LpcodecError::InvalidHeader(
                    "FloatNaN nodata requires float dtype",
                ))
            } else {
                Ok(NodataValue::FloatNaN)
            }
        }
        _ => Err(LpcodecError::InvalidHeader("invalid nodata kind")),
    }
}

fn read_chunk_header_meta<'a>(
    encoded: &'a [u8],
    reader: &mut BitReader<'a>,
    max_elements: usize,
) -> (res: Result<ChunkMeta, LpcodecError>)
    requires
        encoded@.len() <= usize::MAX / 8,
        old(reader).wf(),
        old(reader).data_spec() == encoded@,
        old(reader).pos() == 0,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == encoded@,
        match res {
            Ok(m) => {
                m.num_elems <= max_elements
                && m.num_elems as nat == shape_prod_spec(m.shape@, m.shape@.len() as int)
                && m.plan.wf(m.shape@.len())
                && m.sc_shape@.len() == m.shape@.len()
                && m.nodata.wf_for_dtype_spec(m.dtype)
                && (m.num_elems > 0 ==> forall|d: int| 0 <= d < m.sc_shape@.len() ==> #[trigger] m.sc_shape@[d] >= 1)
                && parse_chunk_meta_spec(encoded@, max_elements) == Some((
                    ChunkMetaSpec {
                        dtype: m.dtype,
                        shape: m.shape@,
                        sc_shape: m.sc_shape@,
                        nodata: m.nodata,
                        perm: m.plan.perm@,
                        groups: m.plan.groups@,
                        num_elems: m.num_elems,
                    },
                    final(reader).pos() as int,
                ))
            }
            Err(_) => parse_chunk_meta_spec(encoded@, max_elements).is_none(),
        },
{
    let ghost bb = bytes_bits(encoded@);
    proof {
        reveal(parse_chunk_meta_spec);
        lemma_bytes_bits(encoded@);
    }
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
        proof {
            if encoded@.subrange(0, 8) =~= MAGIC@ {
                assert forall|k: int| 0 <= k < 8 implies magic@[k] == MAGIC@[k] by {
                    assert(magic@[k] == encoded@.subrange(0, 8)[k]);
                };
                assert(false);
            }
        }
        return Err(LpcodecError::InvalidHeader("bad magic"));
    }
    proof {
        assert(encoded@.subrange(0, 8) =~= MAGIC@);
    }
    let ghost p_dt = reader.pos();
    let dtype_u64 = reader.read_bits(4)?;
    proof {
        crate::bitstream::lemma_wbits_bound(bb, p_dt as int, 4nat);
        crate::bitstream::lemma_pow2_eq_u64_shift(4);
        assert((1u64 << 4u32) == 16u64) by (bit_vector);
    }
    let dtype_id = dtype_u64 as u8;
    let dtype = match Dtype::from_id(dtype_id) {
        Some(dt) => {
            proof { lemma_dtype_from_id_spec(dtype_id); }
            dt
        }
        None => {
            proof {
                if 74 <= bb.len() {
                    lemma_dtype_from_id_spec(dtype_id);
                }
            }
            return Err(LpcodecError::UnsupportedDtype);
        }
    };
    let ghost p_nd = reader.pos();
    let ndim_u64 = reader.read_bits(4)?;
    proof {
        crate::bitstream::lemma_wbits_bound(bb, p_nd as int, 4nat);
        crate::bitstream::lemma_pow2_eq_u64_shift(4);
        assert((1u64 << 4u32) == 16u64) by (bit_vector);
    }
    let ndim = ndim_u64 as usize;
    let nodata = read_nodata_header(reader, dtype)?;
    let ghost p_shape = reader.pos() as int;

    let shape = match read_packed_usizes(reader, ndim, 32) {
        Ok(v) => v,
        Err(e) => {
            proof {
                let p_ng = p_shape + 68 * (ndim as int);
                assert(p_shape + 32 * (ndim as int) <= p_ng + 4) by (nonlinear_arith)
                    requires ndim >= 0, p_ng == p_shape + 68 * (ndim as int);
            }
            return Err(e);
        }
    };
    let sc_shape = match read_packed_usizes(reader, ndim, 32) {
        Ok(v) => v,
        Err(e) => {
            proof {
                let p_ng = p_shape + 68 * (ndim as int);
                assert(p_shape + 64 * (ndim as int) <= p_ng + 4) by (nonlinear_arith)
                    requires ndim >= 0, p_ng == p_shape + 68 * (ndim as int);
            }
            return Err(e);
        }
    };
    let perm = match read_packed_usizes(reader, ndim, 4) {
        Ok(v) => v,
        Err(e) => {
            proof {
                let p_ng = p_shape + 68 * (ndim as int);
                assert(p_shape + 68 * (ndim as int) <= p_ng + 4) by (nonlinear_arith)
                    requires p_ng == p_shape + 68 * (ndim as int);
            }
            return Err(e);
        }
    };
    let ghost p_ng = reader.pos();
    let ng_u64 = reader.read_bits(4)?;
    proof {
        crate::bitstream::lemma_wbits_bound(bb, p_ng as int, 4nat);
        crate::bitstream::lemma_pow2_eq_u64_shift(4);
        assert((1u64 << 4u32) == 16u64) by (bit_vector);
    }
    let num_groups = ng_u64 as usize;
    let groups = read_packed_usizes(reader, num_groups, 4)?;
    proof {
        reader.lemma_wf_pos_bound();
    }

    let num_elems = checked_num_elements(shape.as_slice())?;
    if num_elems > max_elements {
        return Err(LpcodecError::ElementLimitExceeded {
            requested: num_elems,
            limit: max_elements,
        });
    }
    if num_elems > 0 && !all_usize_pos(sc_shape.as_slice()) {
        return Err(LpcodecError::InvalidHeader("zero subchunk dimension"));
    }
    let plan = match DimPlan::new(perm, groups) {
        Ok(p) => p,
        Err(_) => return Err(LpcodecError::InvalidHeader("invalid dim plan")),
    };

    Ok(ChunkMeta {
        dtype,
        shape,
        sc_shape,
        nodata,
        plan,
        num_elems,
    })
}

fn read_subchunk_directory<'a>(
    encoded: &'a [u8],
    reader: &mut BitReader<'a>,
    meta: ChunkMeta,
    max_elements: usize,
    require_full_payload: bool,
) -> (res: Result<ChunkDirectory, LpcodecError>)
    requires
        encoded@.len() <= usize::MAX / 8,
        old(reader).wf(),
        old(reader).data_spec() == encoded@,
        meta.num_elems <= max_elements,
        meta.num_elems as nat == shape_prod_spec(meta.shape@, meta.shape@.len() as int),
        meta.plan.wf(meta.shape@.len()),
        meta.sc_shape@.len() == meta.shape@.len(),
        meta.nodata.wf_for_dtype_spec(meta.dtype),
        meta.num_elems > 0 ==> forall|d: int| 0 <= d < meta.sc_shape@.len() ==> #[trigger] meta.sc_shape@[d] >= 1,
    ensures
        match res {
            Ok(dir) => {
                let mspec = ChunkMetaSpec {
                    dtype: meta.dtype,
                    shape: meta.shape@,
                    sc_shape: meta.sc_shape@,
                    nodata: meta.nodata,
                    perm: meta.plan.perm@,
                    groups: meta.plan.groups@,
                    num_elems: meta.num_elems,
                };
                dir.wf_spec()
                && dir.num_elems <= max_elements
                && dir.plan.wf(dir.shape@.len())
                && dir.sc_shape@.len() == dir.shape@.len()
                && dir.data_offset <= encoded@.len()
                && (require_full_payload ==> parse_subchunk_dir_spec(encoded@, old(reader).pos() as int, mspec) == Some(dir.to_spec()))
                && (!require_full_payload ==> parse_subchunk_dir_prefix_spec(encoded@, old(reader).pos() as int, mspec) == Some(dir.to_spec()))
            }
            Err(_) => {
                let mspec = ChunkMetaSpec {
                    dtype: meta.dtype,
                    shape: meta.shape@,
                    sc_shape: meta.sc_shape@,
                    nodata: meta.nodata,
                    perm: meta.plan.perm@,
                    groups: meta.plan.groups@,
                    num_elems: meta.num_elems,
                };
                (require_full_payload ==> parse_subchunk_dir_spec(encoded@, old(reader).pos() as int, mspec).is_none())
                && (!require_full_payload ==> parse_subchunk_dir_prefix_spec(encoded@, old(reader).pos() as int, mspec).is_none())
            }
        },
{
    let dtype = meta.dtype;
    let shape = meta.shape;
    let sc_shape = meta.sc_shape;
    let nodata = meta.nodata;
    let plan = meta.plan;
    let num_elems = meta.num_elems;

    if num_elems == 0 {
        let off = reader.align_to_byte_offset()?;
        if require_full_payload && off != encoded.len() {
            return Err(LpcodecError::InvalidHeader("trailing bytes after empty chunk header"));
        }
        proof {
            assert(seq_usize_prefix_sum(Seq::<usize>::empty(), 0) == 0nat);
        }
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
            sc_prefix_sums: Vec::new(),
        });
    }

    let ghost p_after = reader.pos() as int;
    let ghost bb = bytes_bits(encoded@);
    proof {
        lemma_bytes_bits(encoded@);
        lemma_shape_prod_nonzero_all_pos(shape@, shape@.len() as int);
    }
    let grid = SubchunkGrid::new(shape.as_slice(), sc_shape.as_slice())?;
    let num_subchunks = grid.total_tiles();
    let grid_dims = grid.grid_dims_clone();
    let clamped_sc = grid.clamped_sc_clone();
    if num_subchunks == 0 {
        return Err(LpcodecError::InvalidHeader("zero subchunk count for non-empty chunk"));
    }
    proof {
        assert(grid_dims@ =~= crate::tile_proof::grid_dims_spec(shape@, sc_shape@));
        assert(clamped_sc@ =~= crate::tile_proof::clamped_sc_spec(shape@, sc_shape@));
    }

    let use_u32_lens = if num_subchunks > 1 {
        reader.read_bit()?
    } else {
        false
    };
    let dir_off = reader.align_to_byte_offset()?;

    let (data_off, sc_lens, sc_prefix_sums): (usize, Vec<usize>, Vec<usize>) = if num_subchunks == 1 {
        let mut single: Vec<usize> = Vec::with_capacity(1);
        let mut single_ps: Vec<usize> = Vec::with_capacity(1);
        single_ps.push(0);
        if require_full_payload {
            if dir_off >= encoded.len() {
                return Err(LpcodecError::TruncatedInput);
            }
            single.push(encoded.len() - dir_off);
        } else {
            single.push(0);
        }
        proof {
            assert(seq_usize_prefix_sum(single@, 0) == 0nat);
            assert(seq_usize_prefix_sum(single@, 1) == single@[0] as nat);
            assert(single_ps@[0] as nat == seq_usize_prefix_sum(single@, 0));
        }
        (dir_off, single, single_ps)
    } else {
        let entry_w: usize = if use_u32_lens { 4 } else { 2 };
        if num_subchunks > usize::MAX / entry_w {
            proof {
                assert((num_subchunks as nat) * (entry_w as nat) > usize::MAX as nat) by (nonlinear_arith)
                    requires entry_w >= 2, num_subchunks > usize::MAX / entry_w;
            }
            return Err(LpcodecError::InvalidHeader("subchunk directory size overflow"));
        }
        proof {
            assert((num_subchunks as nat) * (entry_w as nat) == (num_subchunks * entry_w) as nat
                && num_subchunks * entry_w <= usize::MAX) by (nonlinear_arith)
                requires entry_w >= 2, num_subchunks <= usize::MAX / entry_w;
        }
        let dir_bytes = num_subchunks * entry_w;
        if dir_off > encoded.len() || dir_bytes > encoded.len() - dir_off {
            return Err(LpcodecError::TruncatedInput);
        }
        let dir_end = dir_off + dir_bytes;
        let ghost spec_lens = Seq::new(num_subchunks as nat, |k: int| dir_entry_len_spec(encoded@, dir_off as int, k, use_u32_lens));
        let mut lens: Vec<usize> = Vec::with_capacity(num_subchunks);
        let mut prefix_sums: Vec<usize> = Vec::with_capacity(num_subchunks);
        let mut payload_sum: usize = 0;
        let mut si: usize = 0;
        while si < num_subchunks
            invariant
                0 <= si <= num_subchunks,
                meta.num_elems > 0,
                shape@ == meta.shape@,
                sc_shape@ == meta.sc_shape@,
                bb == bytes_bits(encoded@),
                bb.len() == 8 * encoded@.len(),
                p_after == old(reader).pos() as int,
                p_after + 1 <= bb.len(),
                use_u32_lens == (bb[p_after] != 0),
                num_subchunks as nat == grid_tile_count_spec(shape@, sc_shape@, shape@.len() as int),
                num_subchunks > 1,
                dir_off as nat == ((p_after as nat) + 1 + 7) / 8,
                align_zero_padded_spec(bb, p_after + 1),
                dir_off <= encoded@.len(),
                dir_bytes as nat == (num_subchunks as nat) * (entry_w as nat),
                dir_bytes <= encoded@.len() - dir_off,
                dir_end == dir_off + dir_bytes,
                dir_end <= encoded@.len(),
                payload_sum <= usize::MAX - dir_end,
                entry_w == (if use_u32_lens { 4usize } else { 2usize }),
                spec_lens =~= Seq::new(num_subchunks as nat, |k: int| dir_entry_len_spec(encoded@, dir_off as int, k, use_u32_lens)),
                lens@.len() == si,
                prefix_sums@.len() == si,
                payload_sum as nat == seq_usize_prefix_sum(lens@, si as int),
                all_lens_pos_spec(spec_lens, si as int),
                forall|k: int| #![trigger lens@[k]] 0 <= k < si ==>
                    lens@[k] >= 1 && lens@[k] == spec_lens[k],
                forall|k: int| #![trigger prefix_sums@[k]] 0 <= k < si ==>
                    prefix_sums@[k] as nat == seq_usize_prefix_sum(lens@, k),
            decreases num_subchunks - si,
        {
            proof {
                assert(si * entry_w + entry_w <= num_subchunks * entry_w) by (nonlinear_arith)
                    requires si < num_subchunks, entry_w >= 2;
            }
            let p_dir = dir_off + si * entry_w;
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
                proof {
                    assert(spec_lens[si as int] == 0);
                    lemma_all_lens_pos_false_at(spec_lens, num_subchunks as int, si as int);
                }
                return Err(LpcodecError::InvalidHeader("zero-length subchunk entry"));
            }
            if len > (usize::MAX - dir_end) - payload_sum {
                proof {
                    lemma_prefix_sum_eq(lens@, spec_lens, si as int);
                    assert(seq_usize_prefix_sum(spec_lens, (si + 1) as int)
                        == (payload_sum as nat) + (len as nat));
                    lemma_prefix_sum_monotone(spec_lens, (si + 1) as int, num_subchunks as int);
                    assert((encoded@.len() - dir_end) as nat <= (usize::MAX - dir_end) as nat);
                }
                return Err(LpcodecError::InvalidHeader("subchunk payload length overflow"));
            }
            let ghost prev_lens = lens@;
            let ghost prev_ps = prefix_sums@;
            prefix_sums.push(payload_sum);
            payload_sum += len;
            lens.push(len);
            proof {
                assert(spec_lens[si as int] == len);
                lemma_prefix_sum_push(prev_lens, len);
                assert forall|k: int| #![trigger prefix_sums@[k]] 0 <= k <= si as int implies
                    prefix_sums@[k] as nat == seq_usize_prefix_sum(lens@, k)
                by {
                    lemma_prefix_sum_eq(lens@, prev_lens, k);
                    if k < si as int {
                        assert(prefix_sums@[k] == prev_ps[k]);
                    }
                };
            }
            si += 1;
        }
        proof {
            assert(lens@ =~= spec_lens);
        }
        if require_full_payload {
            if payload_sum > encoded.len() - dir_end {
                return Err(LpcodecError::TruncatedInput);
            }
            if payload_sum != encoded.len() - dir_end {
                return Err(LpcodecError::InvalidHeader("trailing bytes after subchunk payload"));
            }
        }
        (dir_end, lens, prefix_sums)
    };

    let dir_out = ChunkDirectory {
        dtype,
        shape,
        sc_shape,
        nodata,
        plan,
        num_elems,
        grid_dims,
        clamped_sc,
        data_offset: data_off,
        sc_lens,
        sc_prefix_sums,
    };
    proof {
        reveal(ChunkDirectory::sc_prefix_sums_wf_spec);
    }
    Ok(dir_out)
}

fn parse_chunk_directory_inner(
    encoded: &[u8],
    max_elements: usize,
    require_full_payload: bool,
) -> (res: Result<ChunkDirectory, LpcodecError>)
    ensures
        match res {
            Ok(dir) => {
                dir.wf_spec()
                && dir.num_elems <= max_elements
                && dir.plan.wf(dir.shape@.len())
                && dir.sc_shape@.len() == dir.shape@.len()
                && dir.data_offset <= encoded@.len()
                && (require_full_payload ==> parse_chunk_header_spec(encoded@, max_elements) == Some(dir.to_spec()))
                && (!require_full_payload ==> parse_chunk_header_prefix_spec(encoded@, max_elements) == Some(dir.to_spec()))
            }
            Err(_) => {
                (require_full_payload ==> parse_chunk_header_spec(encoded@, max_elements).is_none())
                && (!require_full_payload ==> parse_chunk_header_prefix_spec(encoded@, max_elements).is_none())
            }
        },
{
    proof {
        reveal(parse_chunk_header_spec);
        reveal(parse_chunk_header_prefix_spec);
    }
    if encoded.len() > usize::MAX / 8 {
        proof { reveal(parse_chunk_meta_spec); }
        return Err(LpcodecError::InvalidHeader("chunk exceeds max bit length"));
    }
    let mut reader = BitReader::new(encoded);
    let meta = read_chunk_header_meta(encoded, &mut reader, max_elements)?;
    read_subchunk_directory(encoded, &mut reader, meta, max_elements, require_full_payload)
}

proof fn lemma_prefix_sum_push(s: Seq<usize>, v: usize)
    ensures
        seq_usize_prefix_sum(s.push(v), s.len() as int + 1) == seq_usize_prefix_sum(s, s.len() as int) + (v as nat),
{
    lemma_prefix_sum_eq(s.push(v), s, s.len() as int);
}

proof fn lemma_prefix_sum_eq(a: Seq<usize>, b: Seq<usize>, k: int)
    requires
        0 <= k <= a.len(),
        k <= b.len(),
        forall|i: int| 0 <= i < k ==> a[i] == b[i],
    ensures
        seq_usize_prefix_sum(a, k) == seq_usize_prefix_sum(b, k),
    decreases k,
{
    if k > 0 {
        lemma_prefix_sum_eq(a, b, k - 1);
    }
}

pub(crate) proof fn lemma_parsed_header_nonempty_props(
    encoded: Seq<u8>,
    max_elements: usize,
    hdr: ChunkHeaderSpec,
)
    requires
        parse_chunk_header_spec(encoded, max_elements) == Some(hdr),
        hdr.num_elems > 0,
    ensures
        hdr.shape.len() <= 15,
        hdr.num_elems as nat == shape_prod_spec(hdr.shape, hdr.shape.len() as int),
        forall|d: int| 0 <= d < hdr.shape.len() ==> #[trigger] hdr.shape[d] >= 1,
        1 <= hdr.sc_lens.len() <= usize::MAX as nat,
        hdr.sc_lens.len() == grid_tile_count_spec(hdr.shape, hdr.sc_shape, hdr.shape.len() as int),
        (hdr.data_offset as nat) + seq_usize_prefix_sum(hdr.sc_lens, hdr.sc_lens.len() as int) <= encoded.len(),
{
    reveal(parse_chunk_header_spec);
    reveal(parse_chunk_meta_spec);
    let (meta, p_after) = parse_chunk_meta_spec(encoded, max_elements).unwrap();
    let bb = crate::bitstream::bytes_bits(encoded);
    crate::bitstream::lemma_bytes_bits(encoded);
    let ng = crate::bitstream::wbits(bb, (if wbits(bb, 72, 2) == 1 { 74 + (meta.dtype.bit_width_spec() as int) } else { 74 }) + 68 * (wbits(bb, 68, 4) as int), 4);
    let ndim = crate::bitstream::wbits(bb, 68, 4);
    crate::bitstream::lemma_wbits_bound(bb, 68, 4);
    vstd::arithmetic::power2::lemma2_to64();
    let (_, p_shape) = parse_nodata_spec(bb, meta.dtype).unwrap();
    lemma_read_packed_usizes_opt_len(bb, p_shape, ndim, 32);
    assert(meta.shape.len() == ndim);
    assert(hdr.shape == meta.shape);
    assert(hdr.num_elems == meta.num_elems);
    assert(hdr.num_elems as nat == shape_prod_spec(hdr.shape, hdr.shape.len() as int));
    lemma_shape_prod_nonzero_all_pos(hdr.shape, hdr.shape.len() as int);
    let num_sc = grid_tile_count_spec(meta.shape, meta.sc_shape, meta.shape.len() as int);
    if num_sc == 1 {
        assert(seq_usize_prefix_sum(hdr.sc_lens, 0) == 0nat);
        assert(seq_usize_prefix_sum(hdr.sc_lens, 1) == hdr.sc_lens[0] as nat);
    }
}

#[verifier::opaque]
pub open spec fn decode_all_subchunks_spec(
    encoded: Seq<u8>,
    data_offset: usize,
    sc_lens: Seq<usize>,
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    perm: Seq<usize>,
    groups: Seq<usize>,
    dtype: Dtype,
    nodata: NodataValue,
    default_nodata_bits: u64,
    acc: Seq<Seq<u64>>,
    si: int,
) -> Option<Seq<Seq<u64>>>
    decreases sc_lens.len() - si,
{
    if si < 0 || si >= sc_lens.len() {
        Some(acc)
    } else {
        let sc_off: int = (data_offset as int) + (seq_usize_prefix_sum(sc_lens, si) as int);
        let sc_len: int = sc_lens[si] as int;
        if sc_off < 0 || sc_len < 0 || sc_off + sc_len > encoded.len() {
            None
        } else {
            let sc_slice = encoded.subrange(sc_off, sc_off + sc_len);
            let clipped = crate::tile_proof::grid_tile_clipped_spec(full_shape, grid, clamped_sc, si as nat);
            match crate::lp_decode::spec_decode_one_subchunk_seq(
                sc_slice, clipped, perm, groups, dtype, nodata, default_nodata_bits,
            ) {
                Some(raw_orig) => decode_all_subchunks_spec(
                    encoded, data_offset, sc_lens, full_shape, grid, clamped_sc,
                    perm, groups, dtype, nodata, default_nodata_bits,
                    acc.push(raw_orig), si + 1,
                ),
                None => None,
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn global_elem_from_tiles_spec(
    tile_raws: Seq<Seq<u64>>,
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    g: nat,
) -> u64 {
    let tid = crate::tile_proof::elem_tile_id_spec(full_shape, grid, clamped_sc, g);
    let orig = crate::tile_proof::grid_tile_origin_spec(grid, clamped_sc, tid);
    let clip = crate::tile_proof::grid_tile_clipped_spec(full_shape, grid, clamped_sc, tid);
    let k = crate::tile_proof::tile_local_idx_spec(full_shape, orig, clip, g);
    tile_raws[tid as int][k as int]
}

pub open spec fn global_elems_seq_spec(
    tile_raws: Seq<Seq<u64>>,
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    num_elems: usize,
) -> Seq<u64> {
    Seq::new(num_elems as nat, |g: int| {
        global_elem_from_tiles_spec(tile_raws, full_shape, grid, clamped_sc, g as nat)
    })
}

/// Complete, pure, total, FPU-free mathematical specification of `decode_array`!
#[verifier::opaque]
pub open spec fn spec_decode_array(
    encoded: Seq<u8>,
    max_elements: usize,
) -> Option<(Dtype, Seq<usize>, Seq<u8>)> {
    match parse_chunk_header_spec(encoded, max_elements) {
        None => None,
        Some(hdr) => {
            if hdr.num_elems == 0 {
                Some((hdr.dtype, hdr.shape, Seq::empty()))
            } else {
                let bw = hdr.dtype.byte_width_spec();
                if (hdr.num_elems as nat) * (bw as nat) > isize::MAX as nat {
                    None
                } else {
                    let clamped_sc = crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape);
                    let grid = crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape);
                    let def_nd = crate::lp_encode::default_nodata_bits_spec(hdr.dtype, hdr.nodata);
                    match decode_all_subchunks_spec(
                        encoded, hdr.data_offset, hdr.sc_lens, hdr.shape, grid, clamped_sc,
                        hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, def_nd,
                        Seq::empty(), 0,
                    ) {
                        None => None,
                        Some(tile_raws) => {
                            let elems = global_elems_seq_spec(
                                tile_raws, hdr.shape, grid, clamped_sc, hdr.num_elems,
                            );
                            Some((
                                hdr.dtype,
                                hdr.shape,
                                crate::tile_proof::u64_elems_to_le_bytes_spec(elems, hdr.dtype),
                            ))
                        }
                    }
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn out_matches_tiles_before_spec(
    out: Seq<u8>,
    tile_raws: Seq<Seq<u64>>,
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    dtype: Dtype,
    total_elems: usize,
    si: nat,
) -> bool {
    tile_raws.len() == si
        && out.len() == total_elems * dtype.byte_width_spec()
        && forall|g: nat|
            #![trigger le_bytes_to_u64_spec(out, dtype, (g as int) * (dtype.byte_width_spec() as int))]
            g < total_elems as nat
            && crate::tile_proof::elem_tile_id_spec(full_shape, grid, clamped_sc, g) < si
            ==> le_bytes_to_u64_spec(out, dtype, (g as int) * (dtype.byte_width_spec() as int))
                == (global_elem_from_tiles_spec(tile_raws, full_shape, grid, clamped_sc, g)
                    & dtype.width_mask_spec())
}

#[allow(clippy::too_many_arguments)]
pub(crate) proof fn lemma_out_matches_tiles_step(
    prev_out: Seq<u8>,
    next_out: Seq<u8>,
    tile_raws: Seq<Seq<u64>>,
    raw_si: Seq<u64>,
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    dtype: Dtype,
    total_elems: usize,
    si: nat,
)
    requires
        grid.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        origin == crate::tile_proof::grid_tile_origin_spec(grid, clamped_sc, si),
        clipped == crate::tile_proof::grid_tile_clipped_spec(full_shape, grid, clamped_sc, si),
        total_elems as nat == crate::order::shape_suffix_prod(full_shape, 0),
        si < crate::order::shape_suffix_prod(grid, 0),
        raw_si.len() == crate::order::shape_suffix_prod(clipped, 0),
        forall|d: int| #![trigger full_shape[d]] 0 <= d < full_shape.len() ==> (
            full_shape[d] >= 1
            && 1 <= clamped_sc[d] <= full_shape[d]
            && grid[d] >= 1
            && grid[d] as nat == ((full_shape[d] - 1) as nat) / (clamped_sc[d] as nat) + 1
            && ((grid[d] - 1) as nat) * (clamped_sc[d] as nat) < (full_shape[d] as nat)
        ),
        forall|d: int| #![trigger clipped[d]] 0 <= d < full_shape.len() ==> (
            clipped[d] >= 1 && (origin[d] as nat) + (clipped[d] as nat) <= (full_shape[d] as nat)
        ),
        out_matches_tiles_before_spec(prev_out, tile_raws, full_shape, grid, clamped_sc, dtype, total_elems, si),
        next_out.len() == total_elems * dtype.byte_width_spec(),
        forall|k: int| #![trigger raw_si[k]] 0 <= k < raw_si.len() ==>
            le_bytes_to_u64_spec(
                next_out,
                dtype,
                (crate::tile_proof::tile_global_idx(full_shape, origin, clipped, k as nat) as int)
                    * (dtype.byte_width_spec() as int),
            ) == (raw_si[k] & dtype.width_mask_spec()),
        forall|g: nat| #![trigger le_bytes_to_u64_spec(next_out, dtype, (g as int) * (dtype.byte_width_spec() as int))]
            g < total_elems as nat && !crate::tile_proof::in_tile_box(full_shape, origin, clipped, g) ==>
            le_bytes_to_u64_spec(next_out, dtype, (g as int) * (dtype.byte_width_spec() as int))
                == le_bytes_to_u64_spec(prev_out, dtype, (g as int) * (dtype.byte_width_spec() as int)),
    ensures
        out_matches_tiles_before_spec(
            next_out, tile_raws.push(raw_si), full_shape, grid, clamped_sc, dtype, total_elems, si + 1,
        ),
{
    reveal(out_matches_tiles_before_spec);
    let next_raws = tile_raws.push(raw_si);
    let bwi = dtype.byte_width_spec() as int;
    assert forall|g: nat|
        #![trigger le_bytes_to_u64_spec(next_out, dtype, (g as int) * bwi)]
        g < total_elems as nat && crate::tile_proof::elem_tile_id_spec(full_shape, grid, clamped_sc, g) < si + 1
    implies le_bytes_to_u64_spec(next_out, dtype, (g as int) * bwi)
        == (global_elem_from_tiles_spec(next_raws, full_shape, grid, clamped_sc, g) & dtype.width_mask_spec())
    by {
        reveal(global_elem_from_tiles_spec);
        crate::tile_proof::lemma_elem_in_tile_iff_id_eq(full_shape, grid, clamped_sc, g, si);
        let tid = crate::tile_proof::elem_tile_id_spec(full_shape, grid, clamped_sc, g);
        if tid == si {
            assert(crate::tile_proof::in_tile_box(full_shape, origin, clipped, g));
            crate::tile_proof::lemma_tile_local_global_bijection(full_shape, origin, clipped, g);
            let k = crate::tile_proof::tile_local_idx_spec(full_shape, origin, clipped, g);
            assert(0 <= (k as int) && (k as int) < raw_si.len());
            let r_val = raw_si[k as int];
            assert(r_val == next_raws[si as int][k as int]);
            assert(le_bytes_to_u64_spec(next_out, dtype, (g as int) * bwi) == (r_val & dtype.width_mask_spec()));
        } else {
            assert(tid < si);
            assert(!crate::tile_proof::in_tile_box(full_shape, origin, clipped, g));
            assert(next_raws[tid as int] == tile_raws[tid as int]);
            assert(le_bytes_to_u64_spec(next_out, dtype, (g as int) * bwi)
                == le_bytes_to_u64_spec(prev_out, dtype, (g as int) * bwi));
        }
    };
}

pub(crate) proof fn lemma_out_matches_tiles_finish(
    out: Seq<u8>,
    tile_raws: Seq<Seq<u64>>,
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    dtype: Dtype,
    total_elems: usize,
    total_tiles: nat,
)
    requires
        total_tiles >= 1,
        grid.len() == full_shape.len(),
        clamped_sc.len() == full_shape.len(),
        total_elems as nat == crate::order::shape_suffix_prod(full_shape, 0),
        total_tiles == crate::order::shape_suffix_prod(grid, 0),
        forall|d: int| #![trigger full_shape[d]] 0 <= d < full_shape.len() ==> (
            full_shape[d] >= 1
            && 1 <= clamped_sc[d] <= full_shape[d]
            && grid[d] >= 1
            && grid[d] as nat == ((full_shape[d] - 1) as nat) / (clamped_sc[d] as nat) + 1
            && ((grid[d] - 1) as nat) * (clamped_sc[d] as nat) < (full_shape[d] as nat)
        ),
        out_matches_tiles_before_spec(out, tile_raws, full_shape, grid, clamped_sc, dtype, total_elems, total_tiles),
    ensures
        out =~= crate::tile_proof::u64_elems_to_le_bytes_spec(
            global_elems_seq_spec(tile_raws, full_shape, grid, clamped_sc, total_elems),
            dtype,
        ),
{
    reveal(out_matches_tiles_before_spec);
    let elems = global_elems_seq_spec(tile_raws, full_shape, grid, clamped_sc, total_elems);
    assert forall|g: nat| g < elems.len() implies
        #[trigger] le_bytes_to_u64_spec(out, dtype, (g as int) * (dtype.byte_width_spec() as int))
            == (elems[g as int] & dtype.width_mask_spec())
    by {
        crate::tile_proof::lemma_elem_in_tile_iff_id_eq(full_shape, grid, clamped_sc, g, 0nat);
        assert(elems[g as int] == global_elem_from_tiles_spec(tile_raws, full_shape, grid, clamped_sc, g));
    };
    crate::tile_proof::lemma_bytes_eq_u64_elems_pack(out, elems, dtype);
}

/// Monotonicity of `spec_decode_array` with respect to `max_elements`:
/// if a chunk decodes to `v` under budget `m1`, it decodes to the exact same `v` under any `m2 >= m1`.
pub proof fn lemma_spec_decode_array_max_elems_monotone(
    encoded: Seq<u8>,
    m1: usize,
    m2: usize,
)
    requires
        m1 <= m2,
        spec_decode_array(encoded, m1).is_some(),
    ensures
        spec_decode_array(encoded, m2) == spec_decode_array(encoded, m1),
{
    reveal(spec_decode_array);
    reveal(parse_chunk_header_spec);
    reveal(parse_chunk_meta_spec);
}

/// Decode an `LPCodec1` chunk buffer, enforcing `max_elements` and Rust's `isize::MAX`
/// allocation layout bound before allocating output memory (automatically using multiple
/// threads when `num_subchunks > 1`).
///
/// Formally verified 100% FPU-free, overflow-free, bounds-safe, **sound, AND complete**
/// against `spec_decode_array` (with zero escape-hatch `Err` branches)!
pub fn decode_array(encoded: &[u8], max_elements: usize) -> (res: Result<DecodedArray, LpcodecError>)
    ensures
        match res {
            Ok(arr) => {
                arr.data@.len() <= max_elements * arr.dtype.byte_width_spec()
                && arr.data@.len() <= isize::MAX as usize
                && spec_decode_array(encoded@, max_elements) == Some((arr.dtype, arr.shape@, arr.data@))
            }
            Err(_) => {
                spec_decode_array(encoded@, max_elements).is_none()
            }
        },
{
    decode_array_with_threads(encoded, max_elements, 0)
}

#[derive(Clone, Copy)]
pub(crate) struct TileCoord15 {
    pub origin: [usize; 15],
    pub clipped: [usize; 15],
}

impl TileCoord15 {
    #[verifier::opaque]
    pub(crate) open spec fn orig_seq(&self, ndim: usize) -> Seq<usize> {
        self.origin@.subrange(0, ndim as int)
    }

    #[verifier::opaque]
    pub(crate) open spec fn clip_seq(&self, ndim: usize) -> Seq<usize> {
        self.clipped@.subrange(0, ndim as int)
    }
}

#[inline]
fn copy_to_arr15(src: &[usize]) -> (arr: [usize; 15])
    requires
        src@.len() <= 15,
    ensures
        arr@.subrange(0, src@.len() as int) =~= src@,
{
    let mut arr: [usize; 15] = [0usize; 15];
    let n = src.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == src@.len(),
            n <= 15,
            forall|k: int| 0 <= k < i ==> arr@[k] == src@[k],
        decreases n - i,
    {
        arr[i] = src[i];
        i += 1;
    }
    proof {
        assert(arr@.subrange(0, n as int) =~= src@);
    }
    arr
}

#[inline]
pub(crate) fn make_tile_coord15(origin: &[usize], clipped: &[usize]) -> (tc: TileCoord15)
    requires
        origin@.len() <= 15,
        clipped@.len() == origin@.len(),
    ensures
        tc.orig_seq(origin@.len() as usize) == origin@,
        tc.clip_seq(origin@.len() as usize) == clipped@,
{
    let tc = TileCoord15 {
        origin: copy_to_arr15(origin),
        clipped: copy_to_arr15(clipped),
    };
    proof {
        reveal(TileCoord15::orig_seq);
        reveal(TileCoord15::clip_seq);
    }
    tc
}

#[inline]
pub(crate) fn orig_slice<'a>(tc: &'a TileCoord15, ndim: usize) -> (s: &'a [usize])
    requires
        ndim <= 15,
    ensures
        s@ == tc.orig_seq(ndim),
        s@.len() == ndim,
{
    let full: &'a [usize] = tc.origin.as_slice();
    let s = &full[0..ndim];
    proof {
        reveal(TileCoord15::orig_seq);
        assert(s@ =~= tc.orig_seq(ndim));
    }
    s
}

#[inline]
pub(crate) fn clip_slice<'a>(tc: &'a TileCoord15, ndim: usize) -> (s: &'a [usize])
    requires
        ndim <= 15,
    ensures
        s@ == tc.clip_seq(ndim),
        s@.len() == ndim,
{
    let full: &'a [usize] = tc.clipped.as_slice();
    let s = &full[0..ndim];
    proof {
        reveal(TileCoord15::clip_seq);
        assert(s@ =~= tc.clip_seq(ndim));
    }
    s
}

#[derive(Clone, Copy)]
pub(crate) struct DecodeTileMeta {
    pub tc: TileCoord15,
    pub off: usize,
    pub len: usize,
}

pub(crate) fn reverse_vec<T>(mut v: Vec<T>) -> (out: Vec<T>)
    ensures
        out@.len() == v@.len(),
        forall|i: int| 0 <= i < out@.len() ==> out@[i] == v@[v@.len() - 1 - i],
{
    let ghost orig = v@;
    let n = v.len();
    let mut out: Vec<T> = Vec::with_capacity(n);
    while v.len() > 0
        invariant
            out@.len() + v@.len() == n,
            n == orig.len(),
            forall|i: int| 0 <= i < v@.len() ==> v@[i] == orig[i],
            forall|i: int| 0 <= i < out@.len() ==> out@[i] == orig[n - 1 - i],
        decreases v@.len(),
    {
        let item = v.pop().unwrap();
        out.push(item);
    }
    out
}

/// Maximum live `u64` elements across a parallel decode batch (`2M * 8 = 16 MiB` L3-resident cap).
/// Maximum live packed decoded-tile bytes held across one parallel batch (`16 MiB` total —
/// fits inside L3 cache and keeps up to 16 MiB chunks in a single `par::run` dispatch).
pub(crate) const MAX_PAR_DECODE_BATCH_BYTES: usize = 16_777_216;

#[allow(clippy::too_many_arguments)]
fn decode_subchunks_parallel(
    encoded: &[u8],
    dir: &ChunkDirectory,
    full_strides: &[usize],
    out: &mut Vec<u8>,
    default_nodata_bits: u64,
    eff_threads: usize,
    max_elements: usize,
) -> (res: Result<(), LpcodecError>)
    requires
        dir.wf_spec(),
        dir.num_elems > 0,
        dir.num_elems <= max_elements,
        (dir.num_elems as nat) * (dir.dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        dir.num_elems as nat == crate::order::shape_suffix_prod(dir.shape@, 0),
        dir.plan.wf(dir.shape@.len()),
        parse_chunk_header_spec(encoded@, max_elements) == Some(dir.to_spec()),
        full_strides@.len() == dir.shape@.len(),
        forall|d: int| 0 <= d < dir.shape@.len() ==>
            #[trigger] full_strides@[d] as nat == crate::order::shape_suffix_prod(dir.shape@, d + 1),
        old(out)@.len() == dir.num_elems * dir.dtype.byte_width_spec(),
        default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype, dir.nodata),
        dir.sc_lens@.len() > 1,
        eff_threads > 1,
    ensures
        final(out)@.len() == old(out)@.len(),
        match res {
            Ok(()) => spec_decode_array(encoded@, max_elements) == Some((dir.dtype, dir.shape@, final(out)@)),
            Err(_) => spec_decode_array(encoded@, max_elements).is_none(),
        },
{
    let ghost hdr = dir.to_spec();
    let enc_len = encoded.len();
    let bw = dir.dtype.byte_width();
    proof {
        reveal(spec_decode_array);
        lemma_parsed_header_nonempty_props(encoded@, max_elements, hdr);
    }
    let mut grid = SubchunkGrid::new(dir.shape.as_slice(), dir.sc_shape.as_slice())?;
    let ghost grid_seq = crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape);
    let ghost csc_seq = crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape);
    proof {
        assert(grid.total_tiles == dir.sc_lens@.len() && grid.total_tiles > 1);
        assert(grid.grid@ == grid_seq && grid.sc_shape@ == csc_seq);
    }

    let ndim = dir.shape.len();
    let num_tiles = grid.total_tiles;
    let total_bytes = dir.num_elems * bw;
    let tile_max_elems = match shape_product_checked(grid.sc_shape.as_slice()) {
        Ok(v) => v,
        Err(_) => dir.num_elems,
    };
    let tile_max_bytes = tile_max_elems.saturating_mul(bw);
    let min_batch: usize = if eff_threads < 64 { eff_threads } else { 64 };
    let target_by_mem: usize = if tile_max_bytes == 0 {
        64
    } else {
        MAX_PAR_DECODE_BATCH_BYTES / tile_max_bytes
    };
    let batch_cap: usize = if total_bytes <= MAX_PAR_DECODE_BATCH_BYTES {
        num_tiles
    } else if target_by_mem < min_batch {
        min_batch
    } else if target_by_mem > 1024 {
        1024
    } else {
        target_by_mem
    };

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

    let mut off_m = dir.data_offset;
    let ghost mut tile_raws_acc: Seq<Seq<u64>> = Seq::empty();
    proof { reveal(out_matches_tiles_before_spec); }
    let mut si: usize = 0;

    while si < num_tiles
        invariant
            0 <= si <= num_tiles,
            batch_cap >= 1,
            eff_threads > 1,
            ndim == dir.shape@.len(),
            ndim <= 15,
            num_tiles == dir.sc_lens@.len(),
            num_tiles > 1,
            num_tiles as nat == crate::order::shape_suffix_prod(grid_seq, 0),
            grid.wf(),
            grid.full_shape@ == dir.shape@,
            grid.grid@ == grid_seq,
            grid.sc_shape@ == csc_seq,
            grid.total_tiles == num_tiles,
            grid.emitted == si,
            origin@.len() == ndim,
            clipped@.len() == ndim,
            grid_seq.len() == ndim,
            csc_seq.len() == ndim,
            forall|d: int| #![trigger dir.shape@[d]] 0 <= d < ndim ==> (
                dir.shape@[d] >= 1
                && 1 <= csc_seq[d] <= dir.shape@[d]
                && grid_seq[d] >= 1
                && grid_seq[d] as nat == ((dir.shape@[d] - 1) as nat) / (csc_seq[d] as nat) + 1
                && ((grid_seq[d] - 1) as nat) * (csc_seq[d] as nat) < (dir.shape@[d] as nat)
            ),
            enc_len == encoded@.len(),
            off_m as nat == (dir.data_offset as nat) + seq_usize_prefix_sum(dir.sc_lens@, si as int),
            (dir.data_offset as nat) + seq_usize_prefix_sum(dir.sc_lens@, dir.sc_lens@.len() as int) <= enc_len,
            off_m <= enc_len,
            hdr == dir.to_spec(),
            parse_chunk_header_spec(encoded@, max_elements) == Some(hdr),
            dir.num_elems > 0,
            dir.num_elems <= max_elements,
            (dir.num_elems as nat) * (dir.dtype.byte_width_spec() as nat) <= isize::MAX as nat,
            dir.num_elems as nat == crate::order::shape_suffix_prod(dir.shape@, 0),
            grid_seq == crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape),
            csc_seq == crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape),
            dir.plan.wf(dir.shape@.len()),
            full_strides@.len() == ndim,
            forall|d: int| 0 <= d < ndim ==>
                #[trigger] full_strides@[d] as nat == crate::order::shape_suffix_prod(dir.shape@, d + 1),
            out@.len() == old(out)@.len(),
            out@.len() == dir.num_elems * dir.dtype.byte_width_spec(),
            default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype, dir.nodata),
            out_matches_tiles_before_spec(
                out@, tile_raws_acc, dir.shape@, grid_seq, csc_seq, dir.dtype, dir.num_elems, si as nat,
            ),
            decode_all_subchunks_spec(
                encoded@, hdr.data_offset, hdr.sc_lens, hdr.shape, grid_seq, csc_seq,
                hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, default_nodata_bits,
                Seq::empty(), 0,
            ) == decode_all_subchunks_spec(
                encoded@, hdr.data_offset, hdr.sc_lens, hdr.shape, grid_seq, csc_seq,
                hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, default_nodata_bits,
                tile_raws_acc, si as int,
            ),
        decreases num_tiles - si,
    {
        let si_base: usize = si;
        let rem_tiles: usize = num_tiles - si_base;
        let batch_len: usize = if rem_tiles <= batch_cap { rem_tiles } else { batch_cap };
        let mut batch_meta: Vec<DecodeTileMeta> = Vec::with_capacity(batch_len);
        let mut bi_m: usize = 0;
        while bi_m < batch_len
            invariant
                0 <= bi_m <= batch_len,
                1 <= batch_len <= num_tiles - si_base,
                si_base < num_tiles,
                grid.wf(),
                grid.full_shape@ == dir.shape@,
                grid.grid@ == grid_seq,
                grid.sc_shape@ == csc_seq,
                grid.total_tiles == num_tiles,
                num_tiles == dir.sc_lens@.len(),
                enc_len == encoded@.len(),
                grid.emitted == si_base + bi_m,
                batch_meta@.len() == bi_m,
                origin@.len() == ndim,
                clipped@.len() == ndim,
                ndim == dir.shape@.len(),
                ndim <= 15,
                off_m as nat == (dir.data_offset as nat) + seq_usize_prefix_sum(dir.sc_lens@, (si_base + bi_m) as int),
                (dir.data_offset as nat) + seq_usize_prefix_sum(dir.sc_lens@, dir.sc_lens@.len() as int) <= enc_len,
                off_m <= enc_len,
                forall|b: int| #![trigger batch_meta@[b]] 0 <= b < bi_m ==> ({
                    let k: int = si_base as int + b;
                    batch_meta@[b].tc.orig_seq(ndim) == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, k as nat)
                    && batch_meta@[b].tc.clip_seq(ndim) == crate::tile_proof::grid_tile_clipped_spec(dir.shape@, grid_seq, csc_seq, k as nat)
                    && (forall|d: int| 0 <= d < ndim ==> #[trigger] batch_meta@[b].tc.clip_seq(ndim)[d] >= 1
                        && (batch_meta@[b].tc.orig_seq(ndim)[d] as nat) + (batch_meta@[b].tc.clip_seq(ndim)[d] as nat) <= (dir.shape@[d] as nat))
                    && batch_meta@[b].off as nat == (dir.data_offset as nat) + seq_usize_prefix_sum(dir.sc_lens@, k)
                    && batch_meta@[b].len == dir.sc_lens@[k]
                    && (batch_meta@[b].off as nat) + (batch_meta@[b].len as nat) <= enc_len
                }),
            decreases batch_len - bi_m,
        {
            let has_next = grid.next_tile(&mut origin, &mut clipped);
            if !has_next {
                proof { assert(false); }
                return Err(LpcodecError::InvalidHeader("grid exhausted early"));
            }
            let cur_k: usize = si_base + bi_m;
            proof {
                lemma_prefix_sum_monotone_pub(dir.sc_lens@, (cur_k + 1) as int, dir.sc_lens@.len() as int);
                assert(seq_usize_prefix_sum(dir.sc_lens@, (cur_k + 1) as int)
                    == seq_usize_prefix_sum(dir.sc_lens@, cur_k as int) + (dir.sc_lens@[cur_k as int] as nat));
            }
            let sc_len = dir.sc_lens[cur_k];
            let tc = make_tile_coord15(origin.as_slice(), clipped.as_slice());
            batch_meta.push(DecodeTileMeta {
                tc,
                off: off_m,
                len: sc_len,
            });
            off_m += sc_len;
            bi_m += 1;
        }

        let bm_ref = batch_meta.as_slice();
        let plan_ref = &dir.plan;
        let dtype_v = dir.dtype;
        let nodata_v = dir.nodata;
        let decoded_slots: Vec<Option<Result<(Vec<u8>, usize, Ghost<Seq<u64>>), LpcodecError>>> = crate::par::run(
            batch_len,
            eff_threads,
            &|bi: usize| -> (r: Result<(Vec<u8>, usize, Ghost<Seq<u64>>), LpcodecError>)
                requires
                    bi < batch_len,
                ensures
                    match r {
                        Ok((packed, n_tile, raw_g)) => raw_g@.len() == n_tile
                            && n_tile as nat == shape_prod_spec(bm_ref@[bi as int].tc.clip_seq(ndim), ndim as int)
                            && packed@ =~= crate::tile_proof::u64_elems_to_le_bytes_spec(raw_g@, dtype_v)
                            && crate::lp_decode::spec_decode_one_subchunk_seq(
                                encoded@.subrange(bm_ref@[bi as int].off as int, (bm_ref@[bi as int].off + bm_ref@[bi as int].len) as int),
                                bm_ref@[bi as int].tc.clip_seq(ndim),
                                plan_ref.perm_spec(),
                                plan_ref.groups_spec(),
                                dtype_v,
                                nodata_v,
                                default_nodata_bits,
                            ) == Some(raw_g@),
                        Err(_) => crate::lp_decode::spec_decode_one_subchunk_seq(
                            encoded@.subrange(bm_ref@[bi as int].off as int, (bm_ref@[bi as int].off + bm_ref@[bi as int].len) as int),
                            bm_ref@[bi as int].tc.clip_seq(ndim),
                            plan_ref.perm_spec(),
                            plan_ref.groups_spec(),
                            dtype_v,
                            nodata_v,
                            default_nodata_bits,
                        ).is_none(),
                    },
            {
                let b = &bm_ref[bi];
                let sc_end = b.off + b.len;
                let sc_slice = &encoded[b.off..sc_end];
                let cs = clip_slice(&b.tc, ndim);
                proof {
                    assert(sc_slice@ =~= encoded@.subrange(b.off as int, sc_end as int));
                }
                let raw = crate::lp_decode::decode_one_subchunk_verified(
                    sc_slice,
                    cs,
                    plan_ref,
                    dtype_v,
                    nodata_v,
                    default_nodata_bits,
                )?;
                let n_tile = raw.len();
                proof {
                    crate::order::lemma_shape_prod_eq_suffix_prod(cs@);
                    crate::order::lemma_suffix_prod_mono_pointwise(cs@, dir.shape@, 0);
                    assert(n_tile <= dir.num_elems);
                    assert((n_tile as nat) * (dtype_v.byte_width_spec() as nat) <= (dir.num_elems as nat) * (dtype_v.byte_width_spec() as nat))
                        by (nonlinear_arith)
                        requires n_tile <= dir.num_elems, dtype_v.byte_width_spec() >= 1;
                }
                let packed = crate::tile_proof::pack_u64_to_le_bytes(raw.as_slice(), dtype_v);
                Ok((packed, n_tile, Ghost(raw@)))
            },
        );

        let mut rev_slots = reverse_vec(decoded_slots);
        let mut bi: usize = 0;
        while bi < batch_len
            invariant
                0 <= bi <= batch_len,
                1 <= batch_len <= num_tiles - si_base,
                si == si_base + bi,
                ndim == dir.shape@.len(),
                ndim <= 15,
                num_tiles == dir.sc_lens@.len(),
                num_tiles > 1,
                num_tiles as nat == crate::order::shape_suffix_prod(grid_seq, 0),
                grid_seq.len() == ndim,
                csc_seq.len() == ndim,
                forall|d: int| #![trigger dir.shape@[d]] 0 <= d < ndim ==> (
                    dir.shape@[d] >= 1
                    && 1 <= csc_seq[d] <= dir.shape@[d]
                    && grid_seq[d] >= 1
                    && grid_seq[d] as nat == ((dir.shape@[d] - 1) as nat) / (csc_seq[d] as nat) + 1
                    && ((grid_seq[d] - 1) as nat) * (csc_seq[d] as nat) < (dir.shape@[d] as nat)
                ),
                enc_len == encoded@.len(),
                batch_meta@.len() == batch_len,
                rev_slots@.len() == batch_len - bi,
                hdr == dir.to_spec(),
                parse_chunk_header_spec(encoded@, max_elements) == Some(hdr),
                dir.num_elems > 0,
                dir.num_elems <= max_elements,
                (dir.num_elems as nat) * (dir.dtype.byte_width_spec() as nat) <= isize::MAX as nat,
                dir.num_elems as nat == crate::order::shape_suffix_prod(dir.shape@, 0),
                grid_seq == crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape),
                csc_seq == crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape),
                dir.plan.wf(dir.shape@.len()),
                full_strides@.len() == ndim,
                forall|d: int| 0 <= d < ndim ==>
                    #[trigger] full_strides@[d] as nat == crate::order::shape_suffix_prod(dir.shape@, d + 1),
                out@.len() == old(out)@.len(),
                out@.len() == dir.num_elems * dir.dtype.byte_width_spec(),
                default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype, dir.nodata),
                forall|b: int| #![trigger batch_meta@[b]] 0 <= b < batch_len ==> ({
                    let k: int = si_base as int + b;
                    batch_meta@[b].tc.orig_seq(ndim) == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, k as nat)
                    && batch_meta@[b].tc.clip_seq(ndim) == crate::tile_proof::grid_tile_clipped_spec(dir.shape@, grid_seq, csc_seq, k as nat)
                    && (forall|d: int| 0 <= d < ndim ==> #[trigger] batch_meta@[b].tc.clip_seq(ndim)[d] >= 1
                        && (batch_meta@[b].tc.orig_seq(ndim)[d] as nat) + (batch_meta@[b].tc.clip_seq(ndim)[d] as nat) <= (dir.shape@[d] as nat))
                    && batch_meta@[b].off as nat == (dir.data_offset as nat) + seq_usize_prefix_sum(dir.sc_lens@, k)
                    && batch_meta@[b].len == dir.sc_lens@[k]
                    && (batch_meta@[b].off as nat) + (batch_meta@[b].len as nat) <= enc_len
                }),
                forall|j: int| #![trigger rev_slots@[j]] 0 <= j < rev_slots@.len() ==> ({
                    let b_idx: int = batch_len as int - 1 - j;
                    match rev_slots@[j] {
                        Some(Ok((packed, n_tile, raw_g))) => raw_g@.len() == n_tile
                            && n_tile as nat == shape_prod_spec(batch_meta@[b_idx].tc.clip_seq(ndim), ndim as int)
                            && packed@ =~= crate::tile_proof::u64_elems_to_le_bytes_spec(raw_g@, dir.dtype)
                            && crate::lp_decode::spec_decode_one_subchunk_seq(
                                encoded@.subrange(batch_meta@[b_idx].off as int, (batch_meta@[b_idx].off + batch_meta@[b_idx].len) as int),
                                batch_meta@[b_idx].tc.clip_seq(ndim),
                                dir.plan.perm_spec(),
                                dir.plan.groups_spec(),
                                dir.dtype,
                                dir.nodata,
                                default_nodata_bits,
                            ) == Some(raw_g@),
                        Some(Err(_)) => crate::lp_decode::spec_decode_one_subchunk_seq(
                            encoded@.subrange(batch_meta@[b_idx].off as int, (batch_meta@[b_idx].off + batch_meta@[b_idx].len) as int),
                            batch_meta@[b_idx].tc.clip_seq(ndim),
                            dir.plan.perm_spec(),
                            dir.plan.groups_spec(),
                            dir.dtype,
                            dir.nodata,
                            default_nodata_bits,
                        ).is_none(),
                        None => true,
                    }
                }),
                out_matches_tiles_before_spec(
                    out@, tile_raws_acc, dir.shape@, grid_seq, csc_seq, dir.dtype, dir.num_elems, si as nat,
                ),
                decode_all_subchunks_spec(
                    encoded@, hdr.data_offset, hdr.sc_lens, hdr.shape, grid_seq, csc_seq,
                    hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, default_nodata_bits,
                    Seq::empty(), 0,
                ) == decode_all_subchunks_spec(
                    encoded@, hdr.data_offset, hdr.sc_lens, hdr.shape, grid_seq, csc_seq,
                    hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, default_nodata_bits,
                    tile_raws_acc, si as int,
                ),
            decreases batch_len - bi,
        {
            proof {
                reveal(spec_decode_array);
                reveal(decode_all_subchunks_spec);
                assert(batch_len as int - 1 - (rev_slots@.len() - 1) == bi as int);
            }
            let b = &batch_meta[bi];
            let os = orig_slice(&b.tc, ndim);
            let cs = clip_slice(&b.tc, ndim);
            let slot = rev_slots.pop().unwrap();
            let ghost prev_out = out@;
            let ghost raw_seq: Seq<u64>;
            match slot {
                Some(r) => {
                    let (packed, n_tile, raw_g) = r?;
                    proof {
                        raw_seq = raw_g@;
                        crate::order::lemma_shape_prod_eq_suffix_prod(cs@);
                        crate::tile_proof::lemma_establish_tile_valid(
                            dir.shape@, full_strides@, os@, cs@, dir.num_elems,
                        );
                    }
                    crate::tile_proof::scatter_subchunk_bytes_verified(
                        out,
                        dir.dtype,
                        dir.shape.as_slice(),
                        full_strides,
                        os,
                        cs,
                        packed.as_slice(),
                        n_tile,
                        dir.num_elems,
                        raw_g,
                    )?;
                }
                None => {
                    let sc_end = b.off + b.len;
                    let sc_slice = &encoded[b.off..sc_end];
                    proof { assert(sc_slice@ =~= encoded@.subrange(b.off as int, sc_end as int)); }
                    let raw_orig = crate::lp_decode::decode_one_subchunk_verified(
                        sc_slice,
                        cs,
                        &dir.plan,
                        dir.dtype,
                        dir.nodata,
                        default_nodata_bits,
                    )?;
                    proof {
                        raw_seq = raw_orig@;
                        crate::order::lemma_shape_prod_eq_suffix_prod(cs@);
                        crate::tile_proof::lemma_establish_tile_valid(
                            dir.shape@, full_strides@, os@, cs@, dir.num_elems,
                        );
                    }
                    scatter_subchunk_raw(
                        out,
                        dir.dtype,
                        dir.shape.as_slice(),
                        full_strides,
                        os,
                        cs,
                        raw_orig.as_slice(),
                        dir.num_elems,
                    )?;
                }
            };
            proof {
                lemma_out_matches_tiles_step(
                    prev_out, out@, tile_raws_acc, raw_seq,
                    dir.shape@, grid_seq, csc_seq, os@, cs@,
                    dir.dtype, dir.num_elems, si as nat,
                );
                tile_raws_acc = tile_raws_acc.push(raw_seq);
            }
            bi += 1;
            si += 1;
        }
    }
    proof {
        reveal(spec_decode_array);
        reveal(decode_all_subchunks_spec);
        lemma_out_matches_tiles_finish(
            out@, tile_raws_acc, dir.shape@, grid_seq, csc_seq,
            dir.dtype, dir.num_elems, num_tiles as nat,
        );
    }
    Ok(())
}

/// Fast single-batch parallel decode (`total_bytes <= MAX_PAR_DECODE_BATCH_BYTES`):
/// decodes and byte-packs all `num_tiles` sub-chunks in parallel via `par::run`, then
/// assembles contiguous row-chunks of `out` in parallel via `assemble_packed_tiles_parallel`
/// with **zero upfront `make_u8_zeros(total_bytes)`** and **zero single-thread scatter**.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
fn decode_subchunks_parallel_direct_assemble(
    encoded: &[u8],
    dir: &ChunkDirectory,
    full_strides: &[usize],
    default_nodata_bits: u64,
    eff_threads: usize,
    max_elements: usize,
) -> (res: Result<Vec<u8>, LpcodecError>)
    requires
        dir.wf_spec(),
        dir.num_elems > 0,
        dir.num_elems <= max_elements,
        (dir.num_elems as nat) * (dir.dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        dir.num_elems as nat == crate::order::shape_suffix_prod(dir.shape@, 0),
        dir.plan.wf(dir.shape@.len()),
        parse_chunk_header_spec(encoded@, max_elements) == Some(dir.to_spec()),
        full_strides@.len() == dir.shape@.len(),
        forall|d: int| 0 <= d < dir.shape@.len() ==>
            #[trigger] full_strides@[d] as nat == crate::order::shape_suffix_prod(dir.shape@, d + 1),
        default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype, dir.nodata),
        dir.sc_lens@.len() > 1,
        eff_threads > 1,
    ensures
        match res {
            Ok(out) => {
                out@.len() == dir.num_elems * dir.dtype.byte_width_spec()
                && spec_decode_array(encoded@, max_elements) == Some((dir.dtype, dir.shape@, out@))
            }
            Err(_) => spec_decode_array(encoded@, max_elements).is_none(),
        },
{
    let ghost hdr = dir.to_spec();
    let enc_len = encoded.len();
    proof {
        reveal(spec_decode_array);
        lemma_parsed_header_nonempty_props(encoded@, max_elements, hdr);
    }
    let mut grid = SubchunkGrid::new(dir.shape.as_slice(), dir.sc_shape.as_slice())?;
    let ghost grid_seq = crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape);
    let ghost csc_seq = crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape);
    proof {
        assert(grid.total_tiles == dir.sc_lens@.len() && grid.total_tiles > 1);
        assert(grid.grid@ == grid_seq && grid.sc_shape@ == csc_seq);
    }

    let ndim = dir.shape.len();
    if ndim == 0 {
        proof {
            assert(grid_seq.len() == 0);
            assert(crate::order::shape_suffix_prod(grid_seq, 0) == 1nat);
            assert(false);
        }
        return Err(LpcodecError::InvalidHeader("0D chunk cannot have >1 subchunk"));
    }
    let num_tiles = grid.total_tiles;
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

    let mut tile_meta: Vec<DecodeTileMeta> = Vec::with_capacity(num_tiles);
    let mut off_m = dir.data_offset;
    let mut mi: usize = 0;
    while mi < num_tiles
        invariant
            0 <= mi <= num_tiles,
            num_tiles == dir.sc_lens@.len(),
            num_tiles > 1,
            grid.wf(),
            grid.full_shape@ == dir.shape@,
            grid.grid@ == grid_seq,
            grid.sc_shape@ == csc_seq,
            grid.total_tiles == num_tiles,
            grid.emitted == mi,
            origin@.len() == ndim,
            clipped@.len() == ndim,
            1 <= ndim <= 15,
            ndim == dir.shape@.len(),
            enc_len == encoded@.len(),
            off_m as nat == (dir.data_offset as nat) + seq_usize_prefix_sum(dir.sc_lens@, mi as int),
            (dir.data_offset as nat) + seq_usize_prefix_sum(dir.sc_lens@, dir.sc_lens@.len() as int) <= enc_len,
            off_m <= enc_len,
            tile_meta@.len() == mi,
            forall|b: int| #![trigger tile_meta@[b]] 0 <= b < mi ==> (
                tile_meta@[b].tc.orig_seq(ndim) == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, b as nat)
                && tile_meta@[b].tc.clip_seq(ndim) == crate::tile_proof::grid_tile_clipped_spec(dir.shape@, grid_seq, csc_seq, b as nat)
                && (forall|d: int| 0 <= d < ndim ==> #[trigger] tile_meta@[b].tc.clip_seq(ndim)[d] >= 1
                    && (tile_meta@[b].tc.orig_seq(ndim)[d] as nat) + (tile_meta@[b].tc.clip_seq(ndim)[d] as nat) <= (dir.shape@[d] as nat))
                && tile_meta@[b].off as nat == (dir.data_offset as nat) + seq_usize_prefix_sum(dir.sc_lens@, b)
                && tile_meta@[b].len == dir.sc_lens@[b]
                && (tile_meta@[b].off as nat) + (tile_meta@[b].len as nat) <= enc_len
            ),
        decreases num_tiles - mi,
    {
        let has_next = grid.next_tile(&mut origin, &mut clipped);
        if !has_next {
            proof { assert(false); }
            return Err(LpcodecError::InvalidHeader("grid exhausted early"));
        }
        proof {
            lemma_prefix_sum_monotone_pub(dir.sc_lens@, (mi + 1) as int, dir.sc_lens@.len() as int);
            assert(seq_usize_prefix_sum(dir.sc_lens@, (mi + 1) as int)
                == seq_usize_prefix_sum(dir.sc_lens@, mi as int) + (dir.sc_lens@[mi as int] as nat));
        }
        let sc_len = dir.sc_lens[mi];
        let tc = make_tile_coord15(origin.as_slice(), clipped.as_slice());
        tile_meta.push(DecodeTileMeta {
            tc,
            off: off_m,
            len: sc_len,
        });
        off_m += sc_len;
        mi += 1;
    }

    let tm_ref = tile_meta.as_slice();
    let plan_ref = &dir.plan;
    let dtype_v = dir.dtype;
    let nodata_v = dir.nodata;
    let decoded_slots: Vec<Option<Result<(Vec<u8>, Ghost<Seq<u64>>), LpcodecError>>> = crate::par::run(
        num_tiles,
        eff_threads,
        &|bi: usize| -> (r: Result<(Vec<u8>, Ghost<Seq<u64>>), LpcodecError>)
            requires
                bi < num_tiles,
            ensures
                match r {
                    Ok((packed, raw_g)) => {
                        raw_g@.len()
                            == crate::order::shape_suffix_prod(tm_ref@[bi as int].tc.clip_seq(ndim), 0)
                        && packed@ == crate::tile_proof::u64_elems_to_le_bytes_spec(raw_g@, dtype_v)
                        && crate::lp_decode::spec_decode_one_subchunk_seq(
                            encoded@.subrange(tm_ref@[bi as int].off as int, (tm_ref@[bi as int].off + tm_ref@[bi as int].len) as int),
                            tm_ref@[bi as int].tc.clip_seq(ndim),
                            plan_ref.perm_spec(),
                            plan_ref.groups_spec(),
                            dtype_v,
                            nodata_v,
                            default_nodata_bits,
                        ) == Some(raw_g@)
                    }
                    Err(_) => crate::lp_decode::spec_decode_one_subchunk_seq(
                        encoded@.subrange(tm_ref@[bi as int].off as int, (tm_ref@[bi as int].off + tm_ref@[bi as int].len) as int),
                        tm_ref@[bi as int].tc.clip_seq(ndim),
                        plan_ref.perm_spec(),
                        plan_ref.groups_spec(),
                        dtype_v,
                        nodata_v,
                        default_nodata_bits,
                    ).is_none(),
                },
        {
            let b = &tm_ref[bi];
            let sc_end = b.off + b.len;
            let sc_slice = &encoded[b.off..sc_end];
            let cs = clip_slice(&b.tc, ndim);
            proof {
                assert(sc_slice@ =~= encoded@.subrange(b.off as int, sc_end as int));
            }
            let raw = crate::lp_decode::decode_one_subchunk_verified(
                sc_slice,
                cs,
                plan_ref,
                dtype_v,
                nodata_v,
                default_nodata_bits,
            )?;
            let n_tile = raw.len();
            proof {
                crate::order::lemma_shape_prod_eq_suffix_prod(cs@);
                crate::order::lemma_suffix_prod_mono_pointwise(cs@, dir.shape@, 0);
                assert(n_tile <= dir.num_elems);
                assert((n_tile as nat) * (dtype_v.byte_width_spec() as nat) <= (dir.num_elems as nat) * (dtype_v.byte_width_spec() as nat))
                    by (nonlinear_arith)
                    requires n_tile <= dir.num_elems, dtype_v.byte_width_spec() >= 1;
            }
            let packed = crate::tile_proof::pack_u64_to_le_bytes(raw.as_slice(), dtype_v);
            Ok((packed, Ghost(raw@)))
        },
    );

    let mut rev_slots = reverse_vec(decoded_slots);
    let mut packed_tiles: Vec<Vec<u8>> = Vec::with_capacity(num_tiles);
    let ghost mut tile_raws_acc: Seq<Seq<u64>> = Seq::empty();
    proof {
        crate::tile_proof::lemma_packed_tiles_prefix_empty(
            packed_tiles@, tile_raws_acc, dir.shape@, grid_seq, csc_seq, dir.dtype,
        );
    }
    let mut si: usize = 0;
    while si < num_tiles
        invariant
            0 <= si <= num_tiles,
            1 <= ndim <= 15,
            ndim == dir.shape@.len(),
            num_tiles == dir.sc_lens@.len(),
            num_tiles > 1,
            num_tiles as nat == crate::order::shape_suffix_prod(grid_seq, 0),
            grid_seq.len() == ndim,
            csc_seq.len() == ndim,
            forall|d: int| #![trigger dir.shape@[d]] 0 <= d < ndim ==> (
                dir.shape@[d] >= 1
                && 1 <= csc_seq[d] <= dir.shape@[d]
                && grid_seq[d] >= 1
                && grid_seq[d] as nat == ((dir.shape@[d] - 1) as nat) / (csc_seq[d] as nat) + 1
                && ((grid_seq[d] - 1) as nat) * (csc_seq[d] as nat) < (dir.shape@[d] as nat)
            ),
            enc_len == encoded@.len(),
            tile_meta@.len() == num_tiles,
            rev_slots@.len() == num_tiles - si,
            packed_tiles@.len() == si,
            tile_raws_acc.len() == si,
            hdr == dir.to_spec(),
            parse_chunk_header_spec(encoded@, max_elements) == Some(hdr),
            dir.num_elems > 0,
            dir.num_elems <= max_elements,
            (dir.num_elems as nat) * (dir.dtype.byte_width_spec() as nat) <= isize::MAX as nat,
            dir.num_elems as nat == crate::order::shape_suffix_prod(dir.shape@, 0),
            grid_seq == crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape),
            csc_seq == crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape),
            dir.plan.wf(dir.shape@.len()),
            default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype, dir.nodata),
            forall|b: int| #![trigger tile_meta@[b]] 0 <= b < num_tiles ==> (
                tile_meta@[b].tc.orig_seq(ndim) == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, b as nat)
                && tile_meta@[b].tc.clip_seq(ndim) == crate::tile_proof::grid_tile_clipped_spec(dir.shape@, grid_seq, csc_seq, b as nat)
                && (forall|d: int| 0 <= d < ndim ==> #[trigger] tile_meta@[b].tc.clip_seq(ndim)[d] >= 1
                    && (tile_meta@[b].tc.orig_seq(ndim)[d] as nat) + (tile_meta@[b].tc.clip_seq(ndim)[d] as nat) <= (dir.shape@[d] as nat))
                && tile_meta@[b].off as nat == (dir.data_offset as nat) + seq_usize_prefix_sum(dir.sc_lens@, b)
                && tile_meta@[b].len == dir.sc_lens@[b]
                && (tile_meta@[b].off as nat) + (tile_meta@[b].len as nat) <= enc_len
            ),
            forall|j: int| #![trigger rev_slots@[j]] 0 <= j < rev_slots@.len() ==> ({
                let b_idx: int = num_tiles as int - 1 - j;
                match rev_slots@[j] {
                    Some(Ok((packed, raw_g))) => {
                        raw_g@.len()
                            == crate::order::shape_suffix_prod(tile_meta@[b_idx].tc.clip_seq(ndim), 0)
                        && packed@ == crate::tile_proof::u64_elems_to_le_bytes_spec(raw_g@, dir.dtype)
                        && crate::lp_decode::spec_decode_one_subchunk_seq(
                            encoded@.subrange(tile_meta@[b_idx].off as int, (tile_meta@[b_idx].off + tile_meta@[b_idx].len) as int),
                            tile_meta@[b_idx].tc.clip_seq(ndim),
                            dir.plan.perm_spec(),
                            dir.plan.groups_spec(),
                            dir.dtype,
                            dir.nodata,
                            default_nodata_bits,
                        ) == Some(raw_g@)
                    }
                    Some(Err(_)) => crate::lp_decode::spec_decode_one_subchunk_seq(
                        encoded@.subrange(tile_meta@[b_idx].off as int, (tile_meta@[b_idx].off + tile_meta@[b_idx].len) as int),
                        tile_meta@[b_idx].tc.clip_seq(ndim),
                        dir.plan.perm_spec(),
                        dir.plan.groups_spec(),
                        dir.dtype,
                        dir.nodata,
                        default_nodata_bits,
                    ).is_none(),
                    None => true,
                }
            }),
            crate::tile_proof::packed_tiles_prefix_ok_spec(
                packed_tiles@, tile_raws_acc, dir.shape@, grid_seq, csc_seq, dir.dtype,
            ),
            decode_all_subchunks_spec(
                encoded@, hdr.data_offset, hdr.sc_lens, hdr.shape, grid_seq, csc_seq,
                hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, default_nodata_bits,
                Seq::empty(), 0,
            ) == decode_all_subchunks_spec(
                encoded@, hdr.data_offset, hdr.sc_lens, hdr.shape, grid_seq, csc_seq,
                hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, default_nodata_bits,
                tile_raws_acc, si as int,
            ),
        decreases num_tiles - si,
    {
        proof {
            reveal(spec_decode_array);
            reveal(decode_all_subchunks_spec);
            assert(num_tiles as int - 1 - (rev_slots@.len() - 1) == si as int);
        }
        let b = &tile_meta[si];
        let cs = clip_slice(&b.tc, ndim);
        let slot = rev_slots.pop().unwrap();
        let (packed, Ghost(raw_seq)) = match slot {
            Some(r) => r?,
            None => {
                let sc_end = b.off + b.len;
                let sc_slice = &encoded[b.off..sc_end];
                proof { assert(sc_slice@ =~= encoded@.subrange(b.off as int, sc_end as int)); }
                let raw_orig = crate::lp_decode::decode_one_subchunk_verified(
                    sc_slice,
                    cs,
                    &dir.plan,
                    dir.dtype,
                    dir.nodata,
                    default_nodata_bits,
                )?;
                let n_tile = raw_orig.len();
                proof {
                    crate::order::lemma_shape_prod_eq_suffix_prod(cs@);
                    crate::order::lemma_suffix_prod_mono_pointwise(cs@, dir.shape@, 0);
                    assert(n_tile <= dir.num_elems);
                    assert((n_tile as nat) * (dir.dtype.byte_width_spec() as nat) <= (dir.num_elems as nat) * (dir.dtype.byte_width_spec() as nat))
                        by (nonlinear_arith)
                        requires n_tile <= dir.num_elems, dir.dtype.byte_width_spec() >= 1;
                }
                let p = crate::tile_proof::pack_u64_to_le_bytes(raw_orig.as_slice(), dir.dtype);
                (p, Ghost(raw_orig@))
            }
        };
        let ghost pre_pt = packed_tiles@;
        let ghost pre_tr = tile_raws_acc;
        let ghost cur_si = si as int;
        let ghost packed_seq = packed@;
        packed_tiles.push(packed);
        proof {
            let _ = tile_meta@[cur_si];
            assert(packed_tiles@[cur_si]@ == packed_seq);
            crate::tile_proof::lemma_packed_tiles_prefix_push(
                pre_pt, packed_tiles@, pre_tr, raw_seq, cs@, dir.shape@, grid_seq, csc_seq, dir.dtype,
            );
            tile_raws_acc = pre_tr.push(raw_seq);
        }
        si += 1;
    }

    proof {
        reveal(spec_decode_array);
        reveal(decode_all_subchunks_spec);
    }
    let out = crate::tile_proof::assemble_packed_tiles_parallel(
        packed_tiles.as_slice(),
        dir.dtype,
        dir.shape.as_slice(),
        full_strides,
        grid.grid.as_slice(),
        grid.sc_shape.as_slice(),
        dir.num_elems,
        eff_threads,
        Ghost(tile_raws_acc),
    );
    Ok(out)
}

/// Decode an `LPCodec1` chunk buffer with explicit thread-count control (`0` = automatic
/// `std::thread::available_parallelism()`, `1` = single-threaded, `N >= 2` = up to `N` threads).
///
/// Output is 100% bit-for-bit identical across all thread counts and verified **sound AND
/// complete** against `spec_decode_array` (zero `requires`, zero `unsafe`).
pub fn decode_array_with_threads(
    encoded: &[u8],
    max_elements: usize,
    num_threads: usize,
) -> (res: Result<DecodedArray, LpcodecError>)
    ensures
        match res {
            Ok(arr) => {
                arr.data@.len() <= max_elements * arr.dtype.byte_width_spec()
                && arr.data@.len() <= isize::MAX as usize
                && spec_decode_array(encoded@, max_elements) == Some((arr.dtype, arr.shape@, arr.data@))
            }
            Err(_) => {
                spec_decode_array(encoded@, max_elements).is_none()
            }
        },
{
    proof { reveal(spec_decode_array); }
    let dir = parse_chunk_directory(encoded, max_elements)?;
    let ghost hdr = dir.to_spec();
    if dir.num_elems == 0 {
        let empty_out: Vec<u8> = Vec::new();
        proof { assert(empty_out@ =~= Seq::empty()); }
        return Ok(DecodedArray {
            dtype: dir.dtype,
            shape: dir.shape,
            data: empty_out,
        });
    }

    let bw = dir.dtype.byte_width();
    if dir.num_elems > (isize::MAX as usize) / bw {
        proof {
            assert((dir.num_elems as nat) * (bw as nat) > isize::MAX as nat) by (nonlinear_arith)
                requires bw >= 1, dir.num_elems > (isize::MAX as usize) / bw;
        }
        return Err(LpcodecError::InvalidHeader("output byte count exceeds layout limit"));
    }
    proof {
        lemma_parsed_header_nonempty_props(encoded@, max_elements, hdr);
        crate::order::lemma_shape_prod_eq_suffix_prod(dir.shape@);
        assert(dir.num_elems * bw <= isize::MAX as usize) by (nonlinear_arith)
            requires bw >= 1, dir.num_elems <= (isize::MAX as usize) / bw;
        assert(dir.num_elems * bw <= max_elements * bw) by (nonlinear_arith)
            requires dir.num_elems <= max_elements, bw >= 1;
    }
    let total_bytes = dir.num_elems * bw;

    let full_strides = match compute_strides_checked(dir.shape.as_slice()) {
        Some(s) => s,
        None => {
            proof { assert(false); }
            return Err(LpcodecError::InvalidHeader("full shape stride overflow"));
        }
    };

    let default_nodata_bits = match dir.nodata {
        NodataValue::Bits(b) => b,
        NodataValue::FloatNaN => canonical_nan_bits(dir.dtype),
        NodataValue::None => 0,
    };

    let eff_threads = crate::par::effective_threads(num_threads, dir.num_elems);
    if eff_threads > 1 && dir.sc_lens.len() > 1 {
        if total_bytes <= MAX_PAR_DECODE_BATCH_BYTES {
            let out = decode_subchunks_parallel_direct_assemble(
                encoded,
                &dir,
                full_strides.as_slice(),
                default_nodata_bits,
                eff_threads,
                max_elements,
            )?;
            return Ok(DecodedArray {
                dtype: dir.dtype,
                shape: dir.shape,
                data: out,
            });
        }
        let mut out = make_u8_zeros(total_bytes);
        decode_subchunks_parallel(
            encoded,
            &dir,
            full_strides.as_slice(),
            &mut out,
            default_nodata_bits,
            eff_threads,
            max_elements,
        )?;
        return Ok(DecodedArray {
            dtype: dir.dtype,
            shape: dir.shape,
            data: out,
        });
    }

    let mut out = make_u8_zeros(total_bytes);

    let mut grid = SubchunkGrid::new(dir.shape.as_slice(), dir.sc_shape.as_slice())?;
    let ghost grid_seq = crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape);
    let ghost csc_seq = crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape);
    proof {
        assert(grid.total_tiles == dir.sc_lens@.len() && grid.total_tiles >= 1);
        assert(grid.grid@ == grid_seq && grid.sc_shape@ == csc_seq);
    }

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
    let ghost mut tile_raws_acc: Seq<Seq<u64>> = Seq::empty();
    proof {
        reveal(out_matches_tiles_before_spec);
    }
    while grid.next_tile(&mut origin, &mut clipped)
        invariant
            grid.wf(),
            grid.full_shape@ == dir.shape@,
            grid.grid@ == grid_seq,
            grid.sc_shape@ == csc_seq,
            grid_seq == crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape),
            csc_seq == crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape),
            hdr == dir.to_spec(),
            parse_chunk_header_spec(encoded@, max_elements) == Some(hdr),
            dir.num_elems > 0,
            dir.num_elems <= max_elements,
            (dir.num_elems as nat) * (dir.dtype.byte_width_spec() as nat) <= isize::MAX as nat,
            dir.num_elems as nat == crate::order::shape_suffix_prod(dir.shape@, 0),
            grid.total_tiles == dir.sc_lens@.len(),
            grid.total_tiles >= 1,
            si == grid.emitted,
            dir.plan.wf(dir.shape@.len()),
            full_strides@.len() == dir.shape@.len(),
            forall|d: int| 0 <= d < dir.shape@.len() ==>
                #[trigger] full_strides@[d] as nat == crate::order::shape_suffix_prod(dir.shape@, d + 1),
            origin@.len() == dir.shape@.len(),
            clipped@.len() == dir.shape@.len(),
            out@.len() == dir.num_elems * dir.dtype.byte_width_spec(),
            off as nat == (dir.data_offset as nat) + seq_usize_prefix_sum(dir.sc_lens@, si as int),
            (dir.data_offset as nat) + seq_usize_prefix_sum(dir.sc_lens@, dir.sc_lens@.len() as int) <= encoded@.len(),
            off <= encoded@.len(),
            si <= dir.sc_lens@.len(),
            default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype, dir.nodata),
            out_matches_tiles_before_spec(
                out@, tile_raws_acc, dir.shape@, grid_seq, csc_seq, dir.dtype, dir.num_elems, si as nat,
            ),
            decode_all_subchunks_spec(
                encoded@, hdr.data_offset, hdr.sc_lens, hdr.shape, grid_seq, csc_seq,
                hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, default_nodata_bits,
                Seq::empty(), 0,
            ) == decode_all_subchunks_spec(
                encoded@, hdr.data_offset, hdr.sc_lens, hdr.shape, grid_seq, csc_seq,
                hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, default_nodata_bits,
                tile_raws_acc, si as int,
            ),
        decreases grid.total_tiles - grid.emitted,
    {
        proof {
            reveal(spec_decode_array);
            reveal(decode_all_subchunks_spec);
            lemma_prefix_sum_monotone_pub(dir.sc_lens@, (si + 1) as int, dir.sc_lens@.len() as int);
            assert(seq_usize_prefix_sum(dir.sc_lens@, (si + 1) as int)
                == seq_usize_prefix_sum(dir.sc_lens@, si as int) + (dir.sc_lens@[si as int] as nat));
        }
        if si >= dir.sc_lens.len() {
            proof { assert(false); }
            return Err(LpcodecError::InvalidHeader("subchunk directory count mismatch"));
        }
        let sc_len = dir.sc_lens[si];
        if sc_len > encoded.len() - off {
            proof { assert(false); }
            return Err(LpcodecError::TruncatedInput);
        }
        let pre_si = si;
        let sc_slice = &encoded[off..off + sc_len];
        proof {
            assert(sc_slice@ =~= encoded@.subrange(off as int, (off + sc_len) as int));
            assert(origin@ == crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, pre_si as nat));
            assert(clipped@ == crate::tile_proof::grid_tile_clipped_spec(dir.shape@, grid_seq, csc_seq, pre_si as nat));
        }
        off += sc_len;
        si += 1;
        let raw_orig = crate::lp_decode::decode_one_subchunk_verified(
            sc_slice,
            clipped.as_slice(),
            &dir.plan,
            dir.dtype,
            dir.nodata,
            default_nodata_bits,
        )?;
        let ghost prev_out = out@;
        proof {
            crate::order::lemma_shape_prod_eq_suffix_prod(clipped@);
            crate::tile_proof::lemma_establish_tile_valid(
                dir.shape@, full_strides@, origin@, clipped@, dir.num_elems,
            );
        }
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
        proof {
            lemma_out_matches_tiles_step(
                prev_out, out@, tile_raws_acc, raw_orig@,
                dir.shape@, grid_seq, csc_seq, origin@, clipped@,
                dir.dtype, dir.num_elems, pre_si as nat,
            );
            tile_raws_acc = tile_raws_acc.push(raw_orig@);
        }
    }

    proof {
        reveal(spec_decode_array);
        reveal(decode_all_subchunks_spec);
        lemma_out_matches_tiles_finish(
            out@, tile_raws_acc, dir.shape@, grid_seq, csc_seq,
            dir.dtype, dir.num_elems, grid.total_tiles as nat,
        );
    }
    Ok(DecodedArray {
        dtype: dir.dtype,
        shape: dir.shape,
        data: out,
    })
}

// =========================================================================
// Verified Sub-Chunk Partial Decode Planning & Gathering
// =========================================================================

/// Verified partial-decode execution plan mapping requested ND coordinates to the deduplicated
/// set of intersecting sub-chunks, their byte ranges, clipped shapes, and local flat offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartialDecodePlan {
    pub(crate) num_reqs: usize,
    pub(crate) tile_ids: Vec<usize>,
    pub(crate) tile_byte_ranges: Vec<(u64, Option<u64>)>,
    pub(crate) tile_clipped_shapes: Vec<Vec<usize>>,
    pub(crate) req_tile_slots: Vec<usize>,
    pub(crate) req_local_flats: Vec<usize>,
}

impl PartialDecodePlan {
    pub open(crate) spec fn num_reqs_spec(&self) -> usize {
        self.num_reqs
    }

    pub open(crate) spec fn tile_ids_spec(&self) -> Seq<usize> {
        self.tile_ids@
    }

    pub open(crate) spec fn tile_byte_ranges_spec(&self) -> Seq<(u64, Option<u64>)> {
        self.tile_byte_ranges@
    }

    pub open(crate) spec fn tile_clipped_shapes_spec(&self) -> Seq<Seq<usize>> {
        Seq::new(self.tile_clipped_shapes@.len(), |i: int| self.tile_clipped_shapes@[i]@)
    }

    pub open(crate) spec fn req_tile_slots_spec(&self) -> Seq<usize> {
        self.req_tile_slots@
    }

    pub open(crate) spec fn req_local_flats_spec(&self) -> Seq<usize> {
        self.req_local_flats@
    }

    #[inline]
    pub fn num_reqs(&self) -> (res: usize)
        ensures
            res == self.num_reqs_spec(),
    {
        self.num_reqs
    }

    #[inline]
    pub fn tile_ids(&self) -> (res: &[usize])
        ensures
            res@ == self.tile_ids_spec(),
    {
        self.tile_ids.as_slice()
    }

    /// Byte ranges `(start_offset, Option<byte_len>)` for each unique intersecting sub-chunk.
    /// `None` length occurs only for single-subchunk prefix directories and means "to end of chunk".
    #[inline]
    pub fn tile_byte_ranges(&self) -> (res: &[(u64, Option<u64>)])
        ensures
            res@ == self.tile_byte_ranges_spec(),
    {
        self.tile_byte_ranges.as_slice()
    }

    /// Total compressed payload bytes across all unique intersecting sub-chunks in this plan,
    /// or `None` if any range has an open-ended `None` length (single-subchunk prefix directory)
    /// or the sum overflows `u64`.
    pub fn total_bytes(&self) -> (res: Option<u64>)
        ensures
            match (res, opt_range_total_bytes_spec(self.tile_byte_ranges_spec())) {
                (Some(tot), Some(spec_tot)) => spec_tot <= u64::MAX as nat && (tot as nat) == spec_tot,
                (None, None) => true,
                (None, Some(spec_tot)) => spec_tot > u64::MAX as nat,
                (Some(_), None) => false,
            },
    {
        sum_opt_byte_ranges_exec(self.tile_byte_ranges.as_slice())
    }
}

/// Pure spec: exact total byte length across `(offset, Option<len>)` pairs (`None` if any length is `None`).
pub open spec fn opt_range_total_bytes_spec(ranges: Seq<(u64, Option<u64>)>) -> Option<nat>
    decreases ranges.len(),
{
    if ranges.len() == 0 {
        Some(0nat)
    } else {
        let prefix = opt_range_total_bytes_spec(ranges.drop_last());
        let (_, opt_len) = ranges[ranges.len() - 1];
        match (prefix, opt_len) {
            (Some(acc), Some(ln)) => Some(acc + (ln as nat)),
            _ => None,
        }
    }
}

fn sum_opt_byte_ranges_exec(ranges: &[(u64, Option<u64>)]) -> (res: Option<u64>)
    ensures
        match (res, opt_range_total_bytes_spec(ranges@)) {
            (Some(tot), Some(spec_tot)) => spec_tot <= u64::MAX as nat && (tot as nat) == spec_tot,
            (None, None) => true,
            (None, Some(spec_tot)) => spec_tot > u64::MAX as nat,
            (Some(_), None) => false,
        },
{
    let n = ranges.len();
    let mut acc: u64 = 0;
    let mut i: usize = 0;
    proof {
        assert(ranges@.subrange(0, 0) =~= Seq::<(u64, Option<u64>)>::empty());
    }
    while i < n
        invariant
            0 <= i <= n,
            n == ranges@.len(),
            opt_range_total_bytes_spec(ranges@.subrange(0, i as int)) == Some(acc as nat),
        decreases n - i,
    {
        let (_, opt_len) = ranges[i];
        let ghost sub_next = ranges@.subrange(0, (i + 1) as int);
        proof {
            assert(sub_next.drop_last() =~= ranges@.subrange(0, i as int));
            assert(sub_next[sub_next.len() - 1] == ranges@[i as int]);
        }
        match opt_len {
            None => {
                proof {
                    lemma_opt_range_none_propagates(ranges@, (i + 1) as int);
                }
                return None;
            }
            Some(ln) => match acc.checked_add(ln) {
                None => {
                    proof {
                        assert((acc as nat) + (ln as nat) > u64::MAX as nat);
                        lemma_opt_range_overflow_propagates(ranges@, (i + 1) as int);
                    }
                    return None;
                }
                Some(next_acc) => {
                    acc = next_acc;
                }
            },
        }
        i += 1;
    }
    proof {
        assert(ranges@.subrange(0, n as int) =~= ranges@);
    }
    Some(acc)
}

proof fn lemma_opt_range_none_propagates(ranges: Seq<(u64, Option<u64>)>, k: int)
    requires
        0 <= k <= ranges.len(),
        opt_range_total_bytes_spec(ranges.subrange(0, k)).is_none(),
    ensures
        opt_range_total_bytes_spec(ranges).is_none(),
    decreases ranges.len() - k,
{
    if k == ranges.len() {
        assert(ranges.subrange(0, k) =~= ranges);
    } else {
        let sub_k1 = ranges.subrange(0, k + 1);
        assert(sub_k1.drop_last() =~= ranges.subrange(0, k));
        lemma_opt_range_none_propagates(ranges, k + 1);
    }
}

proof fn lemma_opt_range_overflow_propagates(ranges: Seq<(u64, Option<u64>)>, k: int)
    requires
        0 <= k <= ranges.len(),
        match opt_range_total_bytes_spec(ranges.subrange(0, k)) {
            Some(v) => v > u64::MAX as nat,
            None => true,
        },
    ensures
        match opt_range_total_bytes_spec(ranges) {
            Some(v) => v > u64::MAX as nat,
            None => true,
        },
    decreases ranges.len() - k,
{
    if k == ranges.len() {
        assert(ranges.subrange(0, k) =~= ranges);
    } else {
        let sub_k1 = ranges.subrange(0, k + 1);
        assert(sub_k1.drop_last() =~= ranges.subrange(0, k));
        lemma_opt_range_overflow_propagates(ranges, k + 1);
    }
}

/// Pure spec: global C-contiguous flat index of ND coordinate `coord` inside `shape`.
pub open spec fn coord_to_flat_spec(coord: Seq<usize>, shape: Seq<usize>) -> nat {
    crate::order::dot_from(
        Seq::new(coord.len(), |d: int| coord[d] as nat),
        Seq::new(shape.len(), |d: int| crate::order::shape_suffix_prod(shape, d + 1)),
        0,
    )
}

/// Pure spec: expected byte range `(start_offset, Option<len>)` of tile `tid` from header `hdr`.
pub open spec fn dir_tile_byte_range_spec(hdr: ChunkHeaderSpec, tid: nat) -> (u64, Option<u64>) {
    if hdr.sc_lens.len() == 1 && hdr.sc_lens[0] == 0 {
        (hdr.data_offset as u64, None)
    } else {
        let start = (hdr.data_offset as nat) + seq_usize_prefix_sum(hdr.sc_lens, tid as int);
        (start as u64, Some(hdr.sc_lens[tid as int] as u64))
    }
}

/// Pure spec: `plan` is a verified partial-decode plan for `dir` and the `num_reqs` ND coordinates
/// stored row-major in `coords_flat`.
#[cfg(verus_only)]
pub open spec fn partial_plan_matches_spec(
    plan: PartialDecodePlan,
    dir: ChunkDirectory,
    num_reqs: usize,
    coords_flat: Seq<usize>,
) -> bool {
    let shape = dir.shape_spec();
    let grid = dir.grid_dims_spec();
    let csc = dir.clamped_sc_spec();
    let ndim = shape.len();
    plan.num_reqs_spec() == num_reqs
        && coords_flat.len() == (num_reqs as nat) * ndim
        && plan.tile_byte_ranges_spec().len() == plan.tile_ids_spec().len()
        && plan.tile_clipped_shapes_spec().len() == plan.tile_ids_spec().len()
        && plan.req_tile_slots_spec().len() == num_reqs
        && plan.req_local_flats_spec().len() == num_reqs
        && (forall|slot: int| #![trigger plan.tile_ids_spec()[slot]] 0 <= slot < plan.tile_ids_spec().len() ==> (
            plan.tile_ids_spec()[slot] < dir.sc_lens_spec().len()
            && plan.tile_byte_ranges_spec()[slot] == dir_tile_byte_range_spec(dir.to_spec(), plan.tile_ids_spec()[slot] as nat)
            && plan.tile_clipped_shapes_spec()[slot] =~= crate::tile_proof::grid_tile_clipped_spec(shape, grid, csc, plan.tile_ids_spec()[slot] as nat)
        ))
        && (forall|r: int| #![trigger plan.req_tile_slots_spec()[r]] 0 <= r < num_reqs ==> ({
            let coord_r = coords_flat.subrange(r * (ndim as int), (r + 1) * (ndim as int));
            let g_r = coord_to_flat_spec(coord_r, shape);
            let slot = plan.req_tile_slots_spec()[r] as int;
            let tid = plan.tile_ids_spec()[slot] as nat;
            let orig = crate::tile_proof::grid_tile_origin_spec(grid, csc, tid);
            let clip = crate::tile_proof::grid_tile_clipped_spec(shape, grid, csc, tid);
            (forall|d: int| 0 <= d < ndim ==> coord_r[d] < shape[d])
            && g_r < dir.num_elems_spec() as nat
            && 0 <= slot < plan.tile_ids_spec().len()
            && tid == crate::tile_proof::elem_tile_id_spec(shape, grid, csc, g_r)
            && (plan.req_local_flats_spec()[r] as nat) == crate::tile_proof::tile_local_idx_spec(shape, orig, clip, g_r)
            && (plan.req_local_flats_spec()[r] as nat) < crate::order::shape_suffix_prod(clip, 0)
        }))
}

/// Maximum number of elements per partial-decode request so every per-request `Vec<usize>` (8B)
/// and per-unique-tile `Vec<(u64, Option<u64>)>` / `Vec<Vec<usize>>` (24B) strictly satisfies
/// Rust's `cap * size_of::<T>() <= isize::MAX` layout invariant on both 32-bit and 64-bit targets.
pub const MAX_PARTIAL_DECODE_REQS: usize = (isize::MAX as usize) / 24;

#[cfg_attr(verus_only, verifier::rlimit(30))]
fn merge_into_range(
    keys: &[usize],
    order: &mut Vec<usize>,
    scratch: &mut Vec<usize>,
    lo: usize,
    mid: usize,
    hi: usize,
) -> (res: Ghost<Seq<int>>)
    requires
        keys@.len() == old(order)@.len(),
        old(scratch)@.len() == old(order)@.len(),
        0 <= lo < mid < hi <= old(order)@.len(),
        forall|i: int| 0 <= i < old(order)@.len() ==> #[trigger] old(order)@[i] < keys@.len(),
        forall|a: int, b: int| #![trigger old(order)@[a], old(order)@[b]]
            lo <= a <= b < mid ==> keys@[old(order)@[a] as int] <= keys@[old(order)@[b] as int],
        forall|a: int, b: int| #![trigger old(order)@[a], old(order)@[b]]
            mid <= a <= b < hi ==> keys@[old(order)@[a] as int] <= keys@[old(order)@[b] as int],
    ensures
        final(order)@.len() == old(order)@.len(),
        final(scratch)@.len() == old(scratch)@.len(),
        forall|i: int| 0 <= i < final(order)@.len() ==> #[trigger] final(order)@[i] < keys@.len(),
        forall|i: int| (0 <= i < lo || hi <= i < final(order)@.len()) ==>
            #[trigger] final(order)@[i] == old(order)@[i],
        forall|a: int, b: int| #![trigger final(order)@[a], final(order)@[b]]
            lo <= a <= b < hi ==> keys@[final(order)@[a] as int] <= keys@[final(order)@[b] as int],
        res@.len() == (hi - lo) as nat,
        forall|k: int| 0 <= k < (hi - lo) as int ==>
            lo <= #[trigger] res@[k] < hi && final(order)@[res@[k]] == old(order)@[(lo as int) + k],
{
    let n = order.len();
    let mut p: usize = lo;
    let mut q: usize = mid;
    let mut out: usize = lo;
    let ghost mut map_seg: Seq<int> = Seq::new((hi - lo) as nat, |_k: int| lo as int);

    while p < mid && q < hi
        invariant
            n == keys@.len(),
            n == old(order)@.len(),
            order@.len() == n,
            order@ == old(order)@,
            scratch@.len() == n,
            0 <= lo < mid < hi <= n,
            lo <= p <= mid,
            mid <= q <= hi,
            out == lo + (p - lo) + (q - mid),
            lo <= out <= hi,
            map_seg.len() == (hi - lo) as nat,
            forall|i: int| 0 <= i < n ==> #[trigger] order@[i] < n,
            forall|a: int, b: int| #![trigger order@[a], order@[b]]
                lo <= a <= b < mid ==> keys@[order@[a] as int] <= keys@[order@[b] as int],
            forall|a: int, b: int| #![trigger order@[a], order@[b]]
                mid <= a <= b < hi ==> keys@[order@[a] as int] <= keys@[order@[b] as int],
            forall|t: int| lo <= t < out ==> #[trigger] scratch@[t] < n,
            forall|a: int, b: int| #![trigger scratch@[a], scratch@[b]]
                lo <= a <= b < out ==> keys@[scratch@[a] as int] <= keys@[scratch@[b] as int],
            p < mid ==> forall|a: int| lo <= a < out ==>
                keys@[#[trigger] scratch@[a] as int] <= keys@[order@[p as int] as int],
            q < hi ==> forall|a: int| lo <= a < out ==>
                keys@[#[trigger] scratch@[a] as int] <= keys@[order@[q as int] as int],
            forall|k: int| 0 <= k < (p - lo) as int ==>
                lo <= #[trigger] map_seg[k] < out && scratch@[map_seg[k]] == order@[(lo as int) + k],
            forall|k: int| (mid - lo) as int <= k < (q - lo) as int ==>
                lo <= #[trigger] map_seg[k] < out && scratch@[map_seg[k]] == order@[(lo as int) + k],
        decreases (mid - p) + (hi - q),
    {
        let idx_l = order[p];
        let idx_r = order[q];
        let kl = keys[idx_l];
        let kr = keys[idx_r];
        let ghost pre_s = scratch@;
        let ghost pre_map = map_seg;
        if kl <= kr {
            scratch.set(out, idx_l);
            proof {
                map_seg = pre_map.update((p - lo) as int, out as int);
                if p + 1 < mid {
                    let _ = order@[p as int];
                    let _ = order@[(p + 1) as int];
                }
                assert forall|a: int, b: int| #![trigger scratch@[a], scratch@[b]]
                    lo <= a <= b < (out + 1) as int
                implies keys@[scratch@[a] as int] <= keys@[scratch@[b] as int] by {
                    if b < out as int {
                        assert(scratch@[a] == pre_s[a] && scratch@[b] == pre_s[b]);
                    } else if a < out as int {
                        assert(scratch@[a] == pre_s[a]);
                        assert(scratch@[b] == idx_l);
                    }
                };
                assert forall|k: int| 0 <= k < ((p + 1) - lo) as int implies
                    lo <= #[trigger] map_seg[k] < (out + 1) as int
                    && scratch@[map_seg[k]] == order@[(lo as int) + k]
                by {
                    if k < (p - lo) as int {
                        assert(map_seg[k] == pre_map[k]);
                        assert(scratch@[map_seg[k]] == pre_s[pre_map[k]]);
                    }
                };
                assert forall|k: int| (mid - lo) as int <= k < (q - lo) as int implies
                    lo <= #[trigger] map_seg[k] < (out + 1) as int
                    && scratch@[map_seg[k]] == order@[(lo as int) + k]
                by {
                    assert(map_seg[k] == pre_map[k]);
                    assert(scratch@[map_seg[k]] == pre_s[pre_map[k]]);
                };
            }
            p += 1;
            out += 1;
        } else {
            scratch.set(out, idx_r);
            proof {
                map_seg = pre_map.update((q - lo) as int, out as int);
                if q + 1 < hi {
                    let _ = order@[q as int];
                    let _ = order@[(q + 1) as int];
                }
                assert forall|a: int, b: int| #![trigger scratch@[a], scratch@[b]]
                    lo <= a <= b < (out + 1) as int
                implies keys@[scratch@[a] as int] <= keys@[scratch@[b] as int] by {
                    if b < out as int {
                        assert(scratch@[a] == pre_s[a] && scratch@[b] == pre_s[b]);
                    } else if a < out as int {
                        assert(scratch@[a] == pre_s[a]);
                        assert(scratch@[b] == idx_r);
                    }
                };
                assert forall|k: int| 0 <= k < (p - lo) as int implies
                    lo <= #[trigger] map_seg[k] < (out + 1) as int
                    && scratch@[map_seg[k]] == order@[(lo as int) + k]
                by {
                    assert(map_seg[k] == pre_map[k]);
                    assert(scratch@[map_seg[k]] == pre_s[pre_map[k]]);
                };
                assert forall|k: int| (mid - lo) as int <= k < ((q + 1) - lo) as int implies
                    lo <= #[trigger] map_seg[k] < (out + 1) as int
                    && scratch@[map_seg[k]] == order@[(lo as int) + k]
                by {
                    if k < (q - lo) as int {
                        assert(map_seg[k] == pre_map[k]);
                        assert(scratch@[map_seg[k]] == pre_s[pre_map[k]]);
                    }
                };
            }
            q += 1;
            out += 1;
        }
    }

    while p < mid
        invariant
            n == keys@.len(),
            n == old(order)@.len(),
            order@.len() == n,
            order@ == old(order)@,
            scratch@.len() == n,
            0 <= lo < mid < hi <= n,
            lo <= p <= mid,
            mid <= q <= hi,
            p < mid ==> q == hi,
            out == lo + (p - lo) + (q - mid),
            lo <= out <= hi,
            map_seg.len() == (hi - lo) as nat,
            forall|i: int| 0 <= i < n ==> #[trigger] order@[i] < n,
            forall|a: int, b: int| #![trigger order@[a], order@[b]]
                lo <= a <= b < mid ==> keys@[order@[a] as int] <= keys@[order@[b] as int],
            forall|a: int, b: int| #![trigger order@[a], order@[b]]
                mid <= a <= b < hi ==> keys@[order@[a] as int] <= keys@[order@[b] as int],
            forall|t: int| lo <= t < out ==> #[trigger] scratch@[t] < n,
            forall|a: int, b: int| #![trigger scratch@[a], scratch@[b]]
                lo <= a <= b < out ==> keys@[scratch@[a] as int] <= keys@[scratch@[b] as int],
            p < mid ==> forall|a: int| lo <= a < out ==>
                keys@[#[trigger] scratch@[a] as int] <= keys@[order@[p as int] as int],
            q < hi ==> forall|a: int| lo <= a < out ==>
                keys@[#[trigger] scratch@[a] as int] <= keys@[order@[q as int] as int],
            forall|k: int| 0 <= k < (p - lo) as int ==>
                lo <= #[trigger] map_seg[k] < out && scratch@[map_seg[k]] == order@[(lo as int) + k],
            forall|k: int| (mid - lo) as int <= k < (q - lo) as int ==>
                lo <= #[trigger] map_seg[k] < out && scratch@[map_seg[k]] == order@[(lo as int) + k],
        decreases mid - p,
    {
        let idx_l = order[p];
        let ghost pre_s = scratch@;
        let ghost pre_map = map_seg;
        scratch.set(out, idx_l);
        proof {
            map_seg = pre_map.update((p - lo) as int, out as int);
            if p + 1 < mid {
                let _ = order@[p as int];
                let _ = order@[(p + 1) as int];
            }
            assert forall|a: int, b: int| #![trigger scratch@[a], scratch@[b]]
                lo <= a <= b < (out + 1) as int
            implies keys@[scratch@[a] as int] <= keys@[scratch@[b] as int] by {
                if b < out as int {
                    assert(scratch@[a] == pre_s[a] && scratch@[b] == pre_s[b]);
                } else if a < out as int {
                    assert(scratch@[a] == pre_s[a]);
                    assert(scratch@[b] == idx_l);
                }
            };
            assert forall|k: int| 0 <= k < ((p + 1) - lo) as int implies
                lo <= #[trigger] map_seg[k] < (out + 1) as int
                && scratch@[map_seg[k]] == order@[(lo as int) + k]
            by {
                if k < (p - lo) as int {
                    assert(map_seg[k] == pre_map[k]);
                    assert(scratch@[map_seg[k]] == pre_s[pre_map[k]]);
                }
            };
            assert forall|k: int| (mid - lo) as int <= k < (q - lo) as int implies
                lo <= #[trigger] map_seg[k] < (out + 1) as int
                && scratch@[map_seg[k]] == order@[(lo as int) + k]
            by {
                assert(map_seg[k] == pre_map[k]);
                assert(scratch@[map_seg[k]] == pre_s[pre_map[k]]);
            };
        }
        p += 1;
        out += 1;
    }

    while q < hi
        invariant
            n == keys@.len(),
            n == old(order)@.len(),
            order@.len() == n,
            order@ == old(order)@,
            scratch@.len() == n,
            0 <= lo < mid < hi <= n,
            p == mid,
            mid <= q <= hi,
            out == lo + (mid - lo) + (q - mid),
            lo <= out <= hi,
            map_seg.len() == (hi - lo) as nat,
            forall|i: int| 0 <= i < n ==> #[trigger] order@[i] < n,
            forall|a: int, b: int| #![trigger order@[a], order@[b]]
                mid <= a <= b < hi ==> keys@[order@[a] as int] <= keys@[order@[b] as int],
            forall|t: int| lo <= t < out ==> #[trigger] scratch@[t] < n,
            forall|a: int, b: int| #![trigger scratch@[a], scratch@[b]]
                lo <= a <= b < out ==> keys@[scratch@[a] as int] <= keys@[scratch@[b] as int],
            q < hi ==> forall|a: int| lo <= a < out ==>
                keys@[#[trigger] scratch@[a] as int] <= keys@[order@[q as int] as int],
            forall|k: int| 0 <= k < (mid - lo) as int ==>
                lo <= #[trigger] map_seg[k] < out && scratch@[map_seg[k]] == order@[(lo as int) + k],
            forall|k: int| (mid - lo) as int <= k < (q - lo) as int ==>
                lo <= #[trigger] map_seg[k] < out && scratch@[map_seg[k]] == order@[(lo as int) + k],
        decreases hi - q,
    {
        let idx_r = order[q];
        let ghost pre_s = scratch@;
        let ghost pre_map = map_seg;
        scratch.set(out, idx_r);
        proof {
            map_seg = pre_map.update((q - lo) as int, out as int);
            if q + 1 < hi {
                let _ = order@[q as int];
                let _ = order@[(q + 1) as int];
            }
            assert forall|a: int, b: int| #![trigger scratch@[a], scratch@[b]]
                lo <= a <= b < (out + 1) as int
            implies keys@[scratch@[a] as int] <= keys@[scratch@[b] as int] by {
                if b < out as int {
                    assert(scratch@[a] == pre_s[a] && scratch@[b] == pre_s[b]);
                } else if a < out as int {
                    assert(scratch@[a] == pre_s[a]);
                    assert(scratch@[b] == idx_r);
                }
            };
            assert forall|k: int| 0 <= k < (mid - lo) as int implies
                lo <= #[trigger] map_seg[k] < (out + 1) as int
                && scratch@[map_seg[k]] == order@[(lo as int) + k]
            by {
                assert(map_seg[k] == pre_map[k]);
                assert(scratch@[map_seg[k]] == pre_s[pre_map[k]]);
            };
            assert forall|k: int| (mid - lo) as int <= k < ((q + 1) - lo) as int implies
                lo <= #[trigger] map_seg[k] < (out + 1) as int
                && scratch@[map_seg[k]] == order@[(lo as int) + k]
            by {
                if k < (q - lo) as int {
                    assert(map_seg[k] == pre_map[k]);
                    assert(scratch@[map_seg[k]] == pre_s[pre_map[k]]);
                }
            };
        }
        q += 1;
        out += 1;
    }

    let mut c: usize = lo;
    while c < hi
        invariant
            n == keys@.len(),
            n == old(order)@.len(),
            order@.len() == n,
            scratch@.len() == n,
            0 <= lo <= c <= hi <= n,
            map_seg.len() == (hi - lo) as nat,
            forall|i: int| 0 <= i < lo || hi <= i < n ==>
                #[trigger] order@[i] == old(order)@[i] && order@[i] < n,
            forall|i: int| lo <= i < c ==>
                #[trigger] order@[i] == scratch@[i] && order@[i] < n,
            forall|i: int| c <= i < n ==>
                #[trigger] order@[i] == old(order)@[i] && order@[i] < n,
            forall|t: int| lo <= t < hi ==> #[trigger] scratch@[t] < n,
            forall|a: int, b: int| #![trigger scratch@[a], scratch@[b]]
                lo <= a <= b < hi ==> keys@[scratch@[a] as int] <= keys@[scratch@[b] as int],
            forall|k: int| 0 <= k < (hi - lo) as int ==>
                lo <= #[trigger] map_seg[k] < hi && scratch@[map_seg[k]] == old(order)@[(lo as int) + k],
        decreases hi - c,
    {
        order.set(c, scratch[c]);
        c += 1;
    }

    proof {
        assert forall|a: int, b: int| #![trigger order@[a], order@[b]]
            lo <= a <= b < hi
        implies keys@[order@[a] as int] <= keys@[order@[b] as int] by {
            assert(order@[a] == scratch@[a] && order@[b] == scratch@[b]);
        };
        assert forall|k: int| 0 <= k < (hi - lo) as int implies
            lo <= #[trigger] map_seg[k] < hi && order@[map_seg[k]] == old(order)@[(lo as int) + k]
        by {
            let pos = map_seg[k];
            assert(order@[pos] == scratch@[pos]);
        };
    }

    Ghost(map_seg)
}

#[cfg_attr(verus_only, verifier::rlimit(25))]
fn merge_sort_range(
    keys: &[usize],
    order: &mut Vec<usize>,
    scratch: &mut Vec<usize>,
    lo: usize,
    hi: usize,
) -> (res: Ghost<Seq<int>>)
    requires
        keys@.len() == old(order)@.len(),
        old(scratch)@.len() == old(order)@.len(),
        0 <= lo <= hi <= old(order)@.len(),
        forall|i: int| 0 <= i < old(order)@.len() ==> #[trigger] old(order)@[i] < keys@.len(),
    ensures
        final(order)@.len() == old(order)@.len(),
        final(scratch)@.len() == old(scratch)@.len(),
        forall|i: int| 0 <= i < final(order)@.len() ==> #[trigger] final(order)@[i] < keys@.len(),
        forall|i: int| (0 <= i < lo || hi <= i < final(order)@.len()) ==>
            #[trigger] final(order)@[i] == old(order)@[i],
        forall|a: int, b: int| #![trigger final(order)@[a], final(order)@[b]]
            lo <= a <= b < hi ==> keys@[final(order)@[a] as int] <= keys@[final(order)@[b] as int],
        res@.len() == (hi - lo) as nat,
        forall|k: int| 0 <= k < (hi - lo) as int ==>
            lo <= #[trigger] res@[k] < hi && final(order)@[res@[k]] == old(order)@[(lo as int) + k],
    decreases hi - lo,
{
    if hi - lo <= 1 {
        return Ghost(Seq::new((hi - lo) as nat, |k: int| (lo as int) + k));
    }
    let mid: usize = lo + (hi - lo) / 2;
    let ghost pre = order@;
    let Ghost(map_l) = merge_sort_range(keys, order, scratch, lo, mid);
    let ghost mid_ord = order@;
    let Ghost(map_r) = merge_sort_range(keys, order, scratch, mid, hi);
    let ghost pre_merge = order@;
    proof {
        assert forall|a: int, b: int| #![trigger order@[a], order@[b]]
            lo <= a <= b < mid
        implies keys@[order@[a] as int] <= keys@[order@[b] as int] by {
            assert(order@[a] == mid_ord[a] && order@[b] == mid_ord[b]);
        };
    }
    let Ghost(map_m) = merge_into_range(keys, order, scratch, lo, mid, hi);
    let ghost comp = Seq::new((hi - lo) as nat, |k: int| {
        if k < (mid - lo) as int {
            map_m[map_l[k] - (lo as int)]
        } else {
            map_m[map_r[k - ((mid - lo) as int)] - (lo as int)]
        }
    });
    proof {
        assert forall|k: int| 0 <= k < (hi - lo) as int implies
            lo <= #[trigger] comp[k] < hi && order@[comp[k]] == pre[(lo as int) + k]
        by {
            if k < (mid - lo) as int {
                let u = map_l[k];
                assert(lo <= u < mid);
                assert(pre_merge[u] == mid_ord[u]);
                assert(mid_ord[u] == pre[(lo as int) + k]);
                let v = map_m[u - (lo as int)];
                assert(order@[v] == pre_merge[u]);
            } else {
                let kr = k - ((mid - lo) as int);
                let u = map_r[kr];
                assert(mid <= u < hi);
                assert(pre_merge[u] == mid_ord[(mid as int) + kr]);
                assert(mid_ord[(mid as int) + kr] == pre[(mid as int) + kr]);
                let v = map_m[u - (lo as int)];
                assert(order@[v] == pre_merge[u]);
            }
        };
    }
    Ghost(comp)
}

/// Sort request indices `0..keys.len()` by `keys[r]` in guaranteed `O(N log N)` time and `O(N)`
/// scratch memory, returning `(order, Ghost(pos_of))` witnessing surjectivity onto `0..keys.len()`.
fn sort_indices_by_key(keys: &[usize]) -> (res: (Vec<usize>, Ghost<Seq<int>>))
    requires
        keys@.len() <= MAX_PARTIAL_DECODE_REQS,
    ensures
        res.0@.len() == keys@.len(),
        res.1@.len() == keys@.len(),
        forall|i: int| 0 <= i < keys@.len() ==> #[trigger] res.0@[i] < keys@.len(),
        forall|a: int, b: int| #![trigger res.0@[a], res.0@[b]]
            0 <= a <= b < keys@.len() ==> keys@[res.0@[a] as int] <= keys@[res.0@[b] as int],
        forall|r: int| 0 <= r < keys@.len() ==>
            0 <= #[trigger] res.1@[r] < keys@.len() && res.0@[res.1@[r]] == r,
{
    let n = keys.len();
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut scratch: Vec<usize> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            order@.len() == i,
            scratch@.len() == i,
            forall|k: int| 0 <= k < i ==> #[trigger] order@[k] == k && order@[k] < n,
        decreases n - i,
    {
        order.push(i);
        scratch.push(0);
        i += 1;
    }
    let Ghost(pos_of) = merge_sort_range(keys, &mut order, &mut scratch, 0, n);
    (order, Ghost(pos_of))
}

fn compute_tile_clipped_shape(
    dir: &ChunkDirectory,
    grid_strides: &[usize],
    tid: usize,
) -> (res: Result<Vec<usize>, LpcodecError>)
    requires
        dir.sc_shape@.len() == dir.shape@.len(),
        dir.grid_dims@.len() == dir.shape@.len(),
        dir.clamped_sc@.len() == dir.shape@.len(),
        grid_strides@.len() == dir.shape@.len(),
        tid < dir.sc_lens@.len(),
        forall|k: int| #![trigger dir.shape@[k]] 0 <= k < dir.shape@.len() ==> (
            dir.shape@[k] >= 1
            && 1 <= dir.clamped_sc@[k] <= dir.shape@[k]
            && dir.grid_dims@[k] >= 1
            && grid_strides@[k] as nat == crate::order::shape_suffix_prod(dir.grid_dims@, k + 1)
        ),
    ensures
        dir.wf_spec() ==> res.is_ok(),
        match res {
            Ok(clip_vec) => {
                clip_vec@.len() == dir.shape@.len()
                && (dir.wf_spec() ==> clip_vec@ =~= crate::tile_proof::grid_tile_clipped_spec(
                    dir.shape@, dir.grid_dims@, dir.clamped_sc@, tid as nat,
                ))
            }
            Err(_) => !dir.wf_spec(),
        },
{
    let ndim = dir.shape.len();
    let mut clip_vec: Vec<usize> = Vec::with_capacity(ndim);
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            ndim == dir.shape@.len(),
            dir.grid_dims@.len() == ndim,
            dir.clamped_sc@.len() == ndim,
            grid_strides@.len() == ndim,
            tid < dir.sc_lens@.len(),
            clip_vec@.len() == d,
            forall|k: int| #![trigger dir.shape@[k]] 0 <= k < ndim ==> (
                dir.shape@[k] >= 1
                && 1 <= dir.clamped_sc@[k] <= dir.shape@[k]
                && dir.grid_dims@[k] >= 1
                && grid_strides@[k] as nat == crate::order::shape_suffix_prod(dir.grid_dims@, k + 1)
            ),
            dir.wf_spec() ==> forall|k: int| 0 <= k < d ==>
                #[trigger] clip_vec@[k] == crate::tile_proof::grid_tile_clipped_spec(
                    dir.shape@, dir.grid_dims@, dir.clamped_sc@, tid as nat,
                )[k],
        decreases ndim - d,
    {
        proof {
            assert forall|k: int| 0 <= k < ndim implies dir.grid_dims@[k] >= 1 by {
                let _ = dir.shape@[k];
            };
            crate::order::lemma_suffix_prod_pos(dir.grid_dims@, (d + 1) as int);
        }
        let gs = grid_strides[d];
        let gd = dir.grid_dims[d];
        let f = dir.shape[d];
        let s = dir.clamped_sc[d];
        let tc = (tid / gs) % gd;
        if tc > (f - 1) / s {
            proof {
                if dir.wf_spec() {
                    let _ = dir.shape@[d as int];
                    assert(dir.num_elems > 0);
                    assert(gd as nat == ((f - 1) as nat) / (s as nat) + 1);
                    assert(tc < gd);
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidHeader("tile origin exceeds shape"));
        }
        proof {
            assert((tc as nat) * (s as nat) <= (f - 1) as nat) by (nonlinear_arith)
                requires (tc as nat) <= ((f - 1) as nat) / (s as nat), s >= 1, f >= 1;
        }
        let orig_d = tc * s;
        let rem_d = f - orig_d;
        let cl_d = if rem_d < s { rem_d } else { s };
        let ghost pre_clip = clip_vec@;
        clip_vec.push(cl_d);
        proof {
            if dir.wf_spec() {
                assert(tc as nat == crate::order::coord_at(tid as nat, dir.grid_dims@, d as int));
                assert forall|k: int| 0 <= k < (d + 1) as int implies
                    #[trigger] clip_vec@[k] == crate::tile_proof::grid_tile_clipped_spec(
                        dir.shape@, dir.grid_dims@, dir.clamped_sc@, tid as nat,
                    )[k]
                by {
                    if k < d as int {
                        assert(clip_vec@[k] == pre_clip[k]);
                    }
                };
            }
        }
        d += 1;
    }
    Ok(clip_vec)
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(60))]
proof fn lemma_tile_coord_div_mod_matches_spec(
    shape: Seq<usize>,
    grid: Seq<usize>,
    csc: Seq<usize>,
    coord_r: Seq<usize>,
    tc: Seq<usize>,
    lc: Seq<usize>,
    clip: Seq<usize>,
    g_r: nat,
    tid: nat,
)
    requires
        shape.len() == grid.len(),
        shape.len() == csc.len(),
        coord_r.len() == shape.len(),
        tc.len() == shape.len(),
        lc.len() == shape.len(),
        clip.len() == shape.len(),
        forall|d: int| #![trigger shape[d]] 0 <= d < shape.len() ==> (
            shape[d] >= 1
            && 1 <= csc[d] <= shape[d]
            && grid[d] >= 1
            && grid[d] as nat == ((shape[d] - 1) as nat) / (csc[d] as nat) + 1
            && ((grid[d] - 1) as nat) * (csc[d] as nat) < (shape[d] as nat)
            && coord_r[d] < shape[d]
            && tc[d] == coord_r[d] / csc[d]
            && lc[d] == coord_r[d] % csc[d]
            && (clip[d] as int) == (if (shape[d] - tc[d] * csc[d]) < (csc[d] as int) { shape[d] - tc[d] * csc[d] } else { csc[d] as int })
        ),
        g_r == coord_to_flat_spec(coord_r, shape),
        tid == crate::order::dot_from(
            Seq::new(tc.len(), |d: int| tc[d] as nat),
            Seq::new(grid.len(), |d: int| crate::order::shape_suffix_prod(grid, d + 1)),
            0,
        ),
    ensures
        g_r < crate::order::shape_suffix_prod(shape, 0),
        tid < crate::order::shape_suffix_prod(grid, 0),
        tid == crate::tile_proof::elem_tile_id_spec(shape, grid, csc, g_r),
        clip =~= crate::tile_proof::grid_tile_clipped_spec(shape, grid, csc, tid),
        crate::order::dot_from(
            Seq::new(lc.len(), |d: int| lc[d] as nat),
            Seq::new(clip.len(), |d: int| crate::order::shape_suffix_prod(clip, d + 1)),
            0,
        ) == crate::tile_proof::tile_local_idx_spec(
            shape,
            crate::tile_proof::grid_tile_origin_spec(grid, csc, tid),
            clip,
            g_r,
        ),
        crate::tile_proof::tile_local_idx_spec(
            shape,
            crate::tile_proof::grid_tile_origin_spec(grid, csc, tid),
            clip,
            g_r,
        ) < crate::order::shape_suffix_prod(clip, 0),
{
    let ndim = shape.len();
    let cn = Seq::new(ndim, |d: int| coord_r[d] as nat);
    let tcn = Seq::new(ndim, |d: int| tc[d] as nat);
    let lcn = Seq::new(ndim, |d: int| lc[d] as nat);
    assert forall|d: int| 0 <= d < ndim implies shape[d] >= 1 && cn[d] < shape[d] as nat by {
        assert(shape[d] >= 1);
    };
    crate::order::lemma_mixed_radix_decode(cn, shape, 0);
    assert(g_r < crate::order::shape_suffix_prod(shape, 0));
    assert forall|d: int| 0 <= d < ndim implies
        crate::order::coord_at(g_r, shape, d) == coord_r[d] as nat
        && tc[d] < grid[d]
    by {
        let fd = shape[d] as nat;
        let sd = csc[d] as nat;
        let cd = coord_r[d] as nat;
        assert(cn[d] == cd);
        assert(crate::order::coord_at(g_r, shape, d) == cn[d]);
        assert(cd / sd <= ((fd - 1) as nat) / sd) by (nonlinear_arith)
            requires cd < fd, fd >= 1, sd >= 1;
        assert(grid[d] as nat == ((fd - 1) as nat) / sd + 1);
    };
    assert forall|d: int| 0 <= d < ndim implies grid[d] >= 1 && tcn[d] < grid[d] by {
        assert(shape[d] >= 1);
        assert(tcn[d] == tc[d] as nat);
    };
    crate::order::lemma_mixed_radix_decode(tcn, grid, 0);
    assert(tid < crate::order::shape_suffix_prod(grid, 0));
    reveal(crate::tile_proof::elem_tile_id_spec);
    reveal(crate::tile_proof::nat_div);
    let spec_tc = Seq::new(ndim, |d: int| crate::tile_proof::nat_div(crate::order::coord_at(g_r, shape, d), csc[d] as nat));
    assert(spec_tc =~= tcn);
    assert(tid == crate::tile_proof::elem_tile_id_spec(shape, grid, csc, g_r));
    let orig = crate::tile_proof::grid_tile_origin_spec(grid, csc, tid);
    let spec_clip = crate::tile_proof::grid_tile_clipped_spec(shape, grid, csc, tid);
    assert forall|d: int| 0 <= d < ndim implies
        orig[d] == (tc[d] as nat) * (csc[d] as nat)
        && clip[d] == spec_clip[d]
        && clip[d] >= 1
        && lcn[d] < clip[d] as nat
        && (coord_r[d] as nat) == (orig[d] as nat) + lcn[d]
    by {
        assert(shape[d] >= 1);
        assert(crate::order::coord_at(tid, grid, d) == tcn[d]);
        let fd = shape[d] as nat;
        let sd = csc[d] as nat;
        let cd = coord_r[d] as nat;
        let tcd = tc[d] as nat;
        let lcd = lc[d] as nat;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(cd as int, sd as int);
        assert(cd == tcd * sd + lcd && lcd < sd && tcd * sd <= cd) by (nonlinear_arith)
            requires cd as int == (sd as int) * (tcd as int) + (lcd as int), sd >= 1, lcd == cd % sd, tcd == cd / sd;
        assert(orig[d] == tcd * sd);
        assert(fd - tcd * sd >= 1);
        assert(lcd < fd - tcd * sd);
    };
    assert(clip =~= spec_clip);
    crate::order::lemma_mixed_radix_decode(lcn, clip, 0);
    reveal(crate::tile_proof::tile_local_idx_spec);
    let spec_lc = Seq::new(ndim, |d: int| (crate::order::coord_at(g_r, shape, d) - (orig[d] as nat)) as nat);
    assert(spec_lc =~= lcn);
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(60))]
fn map_one_coord_to_tile(
    dir: &ChunkDirectory,
    coord: &[usize],
    grid_strides: &[usize],
    num_tiles: usize,
) -> (res: Result<(usize, usize), LpcodecError>)
    requires
        coord@.len() == dir.shape@.len(),
        dir.sc_shape@.len() == dir.shape@.len(),
        dir.grid_dims@.len() == dir.shape@.len(),
        dir.clamped_sc@.len() == dir.shape@.len(),
        grid_strides@.len() == dir.shape@.len(),
        num_tiles == dir.sc_lens@.len(),
        num_tiles >= 1,
        forall|k: int| #![trigger dir.shape@[k]] 0 <= k < dir.shape@.len() ==> (
            dir.shape@[k] >= 1
            && 1 <= dir.clamped_sc@[k] <= dir.shape@[k]
            && dir.grid_dims@[k] >= 1
            && grid_strides@[k] as nat == crate::order::shape_suffix_prod(dir.grid_dims@, k + 1)
        ),
    ensures
        (dir.wf_spec() && (forall|d: int| 0 <= d < dir.shape@.len() ==> coord@[d] < dir.shape@[d]))
            ==> res.is_ok(),
        match res {
            Ok((tile_flat, local_flat)) => {
                let ndim = dir.shape@.len();
                tile_flat < num_tiles
                && (forall|d: int| 0 <= d < ndim ==> coord@[d] < dir.shape@[d])
                && (dir.wf_spec() ==> ({
                    let g_r = coord_to_flat_spec(coord@, dir.shape@);
                    let tid = tile_flat as nat;
                    let orig = crate::tile_proof::grid_tile_origin_spec(dir.grid_dims@, dir.clamped_sc@, tid);
                    let clip = crate::tile_proof::grid_tile_clipped_spec(dir.shape@, dir.grid_dims@, dir.clamped_sc@, tid);
                    g_r < dir.num_elems as nat
                    && tid == crate::tile_proof::elem_tile_id_spec(dir.shape@, dir.grid_dims@, dir.clamped_sc@, g_r)
                    && (local_flat as nat) == crate::tile_proof::tile_local_idx_spec(dir.shape@, orig, clip, g_r)
                    && (local_flat as nat) < crate::order::shape_suffix_prod(clip, 0)
                }))
            }
            Err(_) => {
                !dir.wf_spec()
                || (exists|d: int| 0 <= d < dir.shape@.len() && #[trigger] coord@[d] >= dir.shape@[d])
            }
        },
{
    let ndim = dir.shape.len();
    let mut tc_vec: Vec<usize> = Vec::with_capacity(ndim);
    let mut lc_vec: Vec<usize> = Vec::with_capacity(ndim);
    let mut clip_vec: Vec<usize> = Vec::with_capacity(ndim);
    let mut tile_flat: usize = 0;
    let ghost gstrides_nat = Seq::new(ndim as nat, |d: int| grid_strides@[d] as nat);
    proof {
        crate::order::lemma_dot_from_zeros(ndim as nat, gstrides_nat, 0);
        assert(Seq::new(ndim as nat, |i: int| if i < 0int { tc_vec@[i] as nat } else { 0nat })
            =~= Seq::new(ndim as nat, |_i: int| 0nat));
    }

    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            ndim == dir.shape@.len(),
            coord@.len() == ndim,
            dir.grid_dims@.len() == ndim,
            dir.clamped_sc@.len() == ndim,
            grid_strides@.len() == ndim,
            num_tiles == dir.sc_lens@.len(),
            num_tiles >= 1,
            gstrides_nat =~= Seq::new(ndim as nat, |k: int| grid_strides@[k] as nat),
            tc_vec@.len() == d,
            lc_vec@.len() == d,
            clip_vec@.len() == d,
            forall|k: int| #![trigger dir.shape@[k]] 0 <= k < ndim ==> (
                dir.shape@[k] >= 1
                && 1 <= dir.clamped_sc@[k] <= dir.shape@[k]
                && dir.grid_dims@[k] >= 1
                && grid_strides@[k] as nat == crate::order::shape_suffix_prod(dir.grid_dims@, k + 1)
            ),
            forall|k: int| #![trigger coord@[k]] 0 <= k < d ==>
                coord@[k] < dir.shape@[k],
            forall|k: int| #![trigger tc_vec@[k]] 0 <= k < d ==> (
                tc_vec@[k] == coord@[k] / dir.clamped_sc@[k]
                && lc_vec@[k] == coord@[k] % dir.clamped_sc@[k]
                && tc_vec@[k] * dir.clamped_sc@[k] < dir.shape@[k]
                && (clip_vec@[k] as int) == (if (dir.shape@[k] - tc_vec@[k] * dir.clamped_sc@[k]) < (dir.clamped_sc@[k] as int) {
                    dir.shape@[k] - tc_vec@[k] * dir.clamped_sc@[k]
                } else {
                    dir.clamped_sc@[k] as int
                })
                && clip_vec@[k] >= 1
                && lc_vec@[k] < clip_vec@[k]
            ),
            tile_flat as nat == crate::order::dot_from(
                Seq::new(ndim as nat, |i: int| if i < d as int { tc_vec@[i] as nat } else { 0nat }),
                gstrides_nat,
                0,
            ),
        decreases ndim - d,
    {
        proof {
            assert(dir.shape@[d as int] >= 1);
        }
        let c = coord[d];
        let f = dir.shape[d];
        if c >= f {
            proof {
                assert(0 <= d < dir.shape@.len() && coord@[d as int] >= dir.shape@[d as int]);
            }
            return Err(LpcodecError::InvalidConfig("partial decode coordinate out of bounds"));
        }
        let s = dir.clamped_sc[d];
        let tc = c / s;
        let lc = c % s;
        proof {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(c as int, s as int);
            assert(tc * s + lc == c && lc < s) by (nonlinear_arith)
                requires c as int == (s as int) * (tc as int) + (lc as int), s >= 1, lc == c % s;
        }
        let orig_d = tc * s;
        let rem_d = f - orig_d;
        let cl_d = if rem_d < s { rem_d } else { s };
        let gs = grid_strides[d];
        let ghost prev_tc = Seq::new(ndim as nat, |i: int| if i < d as int { tc_vec@[i] as nat } else { 0nat });
        let ghost next_tc = prev_tc.update(d as int, tc as nat);
        proof {
            crate::order::lemma_dot_from_update(prev_tc, gstrides_nat, 0, d as int, tc as nat);
            assert(prev_tc[d as int] == 0nat);
            assert(0nat * gstrides_nat[d as int] == 0nat) by (nonlinear_arith);
            assert(gstrides_nat[d as int] == gs as nat);
            if dir.wf_spec() {
                assert(dir.num_elems > 0);
                assert forall|i: int| 0 <= i < ndim implies
                    dir.grid_dims@[i] >= 1 && next_tc[i] < dir.grid_dims@[i]
                by {
                    let _ = dir.shape@[i];
                    let fi = dir.shape@[i] as nat;
                    let si = dir.clamped_sc@[i] as nat;
                    let gi = dir.grid_dims@[i] as nat;
                    assert(gi == ((fi - 1) as nat) / si + 1);
                    if i < d as int {
                        let _ = tc_vec@[i];
                        let ci = coord@[i] as nat;
                        assert(ci / si <= ((fi - 1) as nat) / si) by (nonlinear_arith)
                            requires ci < fi, fi >= 1, si >= 1;
                    } else if i == d as int {
                        let cd = c as nat;
                        assert(cd / si <= ((fi - 1) as nat) / si) by (nonlinear_arith)
                            requires cd < fi, fi >= 1, si >= 1;
                    }
                };
                assert(gstrides_nat =~= Seq::new(dir.grid_dims@.len(), |k: int| crate::order::shape_suffix_prod(dir.grid_dims@, k + 1))) by {
                    assert forall|k: int| 0 <= k < ndim implies
                        gstrides_nat[k] == crate::order::shape_suffix_prod(dir.grid_dims@, k + 1)
                    by {
                        let _ = dir.shape@[k];
                    };
                };
                crate::order::lemma_mixed_radix_decode(next_tc, dir.grid_dims@, 0);
                assert(crate::order::dot_from(next_tc, gstrides_nat, 0) < num_tiles as nat);
                assert((tile_flat as nat) + (tc as nat) * (gs as nat) < num_tiles as nat);
            }
        }
        if gs > 0 && tc > usize::MAX / gs {
            proof {
                if dir.wf_spec() {
                    assert((tc as nat) * (gs as nat) > usize::MAX as nat) by (nonlinear_arith)
                        requires gs >= 1, tc > usize::MAX / gs;
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidHeader("tile index overflow"));
        }
        proof {
            if gs > 0 {
                assert(tc * gs <= usize::MAX) by (nonlinear_arith)
                    requires gs >= 1, tc <= usize::MAX / gs;
            }
        }
        let term = tc * gs;
        if term > usize::MAX - tile_flat {
            proof {
                assert(!dir.wf_spec());
            }
            return Err(LpcodecError::InvalidHeader("tile index overflow"));
        }
        let ghost pre_tc_v = tc_vec@;
        let ghost pre_lc_v = lc_vec@;
        let ghost pre_cl_v = clip_vec@;
        tile_flat += term;
        tc_vec.push(tc);
        lc_vec.push(lc);
        clip_vec.push(cl_d);
        proof {
            assert(next_tc =~= Seq::new(ndim as nat, |i: int| if i < (d + 1) as int { tc_vec@[i] as nat } else { 0nat })) by {
                assert forall|i: int| 0 <= i < ndim implies next_tc[i] == (if i < (d + 1) as int { tc_vec@[i] as nat } else { 0nat }) by {
                    if i < d as int {
                        assert(tc_vec@[i] == pre_tc_v[i]);
                    }
                };
            };
            assert(tile_flat as nat == crate::order::dot_from(next_tc, gstrides_nat, 0));
        }
        d += 1;
        proof {
            assert forall|k: int| #![trigger coord@[k]] 0 <= k < d implies coord@[k] < dir.shape@[k] by {};
            assert forall|k: int| #![trigger tc_vec@[k]] 0 <= k < d implies (
                tc_vec@[k] == coord@[k] / dir.clamped_sc@[k]
                && lc_vec@[k] == coord@[k] % dir.clamped_sc@[k]
                && tc_vec@[k] * dir.clamped_sc@[k] < dir.shape@[k]
                && (clip_vec@[k] as int) == (if (dir.shape@[k] - tc_vec@[k] * dir.clamped_sc@[k]) < (dir.clamped_sc@[k] as int) {
                    dir.shape@[k] - tc_vec@[k] * dir.clamped_sc@[k]
                } else {
                    dir.clamped_sc@[k] as int
                })
                && clip_vec@[k] >= 1
                && lc_vec@[k] < clip_vec@[k]
            ) by {
                if k < (d as int) - 1 {
                    let _ = pre_tc_v[k];
                    assert(tc_vec@[k] == pre_tc_v[k]);
                    assert(lc_vec@[k] == pre_lc_v[k]);
                    assert(clip_vec@[k] == pre_cl_v[k]);
                } else {
                    let dd = (d as int) - 1;
                    assert(dir.shape@[dd] == f);
                    assert(coord@[dd] == c);
                    assert(tc * s <= c && tc * s < f);
                    assert(lc < rem_d);
                    assert(cl_d >= 1 && lc < cl_d);
                }
            };
        }
    }
    if tile_flat >= num_tiles {
        proof {
            if dir.wf_spec() {
                assert(dir.num_elems > 0);
                let tcn = Seq::new(ndim as nat, |i: int| tc_vec@[i] as nat);
                assert(Seq::new(ndim as nat, |i: int| if i < ndim as int { tc_vec@[i] as nat } else { 0nat }) =~= tcn);
                assert forall|i: int| 0 <= i < ndim implies
                    dir.grid_dims@[i] >= 1 && tcn[i] < dir.grid_dims@[i]
                by {
                    let _ = dir.shape@[i];
                    let _ = tc_vec@[i];
                    let fi = dir.shape@[i] as nat;
                    let si = dir.clamped_sc@[i] as nat;
                    let ci = coord@[i] as nat;
                    assert(ci / si <= ((fi - 1) as nat) / si) by (nonlinear_arith)
                        requires ci < fi, fi >= 1, si >= 1;
                };
                assert(gstrides_nat =~= Seq::new(dir.grid_dims@.len(), |k: int| crate::order::shape_suffix_prod(dir.grid_dims@, k + 1))) by {
                    assert forall|k: int| 0 <= k < ndim implies
                        gstrides_nat[k] == crate::order::shape_suffix_prod(dir.grid_dims@, k + 1)
                    by {
                        let _ = dir.shape@[k];
                    };
                };
                crate::order::lemma_mixed_radix_decode(tcn, dir.grid_dims@, 0);
                assert(false);
            }
        }
        return Err(LpcodecError::InvalidHeader("tile index out of directory bounds"));
    }

    proof {
        assert forall|k: int| 0 <= k < ndim implies
            #[trigger] clip_vec@[k] >= 1 && lc_vec@[k] < clip_vec@[k]
        by {
            let _ = tc_vec@[k];
        };
        if dir.wf_spec() {
            assert forall|k: int| 0 <= k < ndim implies #[trigger] clip_vec@[k] <= dir.shape@[k] by {
                let _ = tc_vec@[k];
                let _ = dir.shape@[k];
            };
            crate::order::lemma_suffix_prod_mono_pointwise(clip_vec@, dir.shape@, 0);
            crate::order::lemma_shape_prod_eq_suffix_prod(dir.shape@);
            assert(crate::order::shape_suffix_prod(clip_vec@, 0) <= dir.num_elems as nat);
        }
    }
    let clip_strides = match compute_strides_checked(clip_vec.as_slice()) {
        Some(s) => s,
        None => {
            proof {
                assert(!dir.wf_spec());
            }
            return Err(LpcodecError::InvalidHeader("clipped tile strides overflow"));
        }
    };
    let ghost cstrides_nat = Seq::new(ndim as nat, |k: int| clip_strides@[k] as nat);
    proof {
        crate::order::lemma_dot_from_zeros(ndim as nat, cstrides_nat, 0);
        assert(Seq::new(ndim as nat, |i: int| if i < 0int { lc_vec@[i] as nat } else { 0nat })
            =~= Seq::new(ndim as nat, |_i: int| 0nat));
    }
    let mut local_flat: usize = 0;
    let mut ld: usize = 0;
    while ld < ndim
        invariant
            0 <= ld <= ndim,
            ndim == clip_vec@.len(),
            lc_vec@.len() == ndim,
            tc_vec@.len() == ndim,
            clip_strides@.len() == ndim,
            cstrides_nat =~= Seq::new(ndim as nat, |k: int| clip_strides@[k] as nat),
            forall|k: int| 0 <= k < ndim ==> #[trigger] clip_vec@[k] >= 1 && lc_vec@[k] < clip_vec@[k],
            forall|k: int| 0 <= k < ndim ==> #[trigger] clip_strides@[k] as nat == crate::order::shape_suffix_prod(clip_vec@, k + 1),
            dir.wf_spec() ==> crate::order::shape_suffix_prod(clip_vec@, 0) <= dir.num_elems as nat,
            local_flat as nat == crate::order::dot_from(
                Seq::new(ndim as nat, |i: int| if i < ld as int { lc_vec@[i] as nat } else { 0nat }),
                cstrides_nat,
                0,
            ),
        decreases ndim - ld,
    {
        let lc = lc_vec[ld];
        let cs = clip_strides[ld];
        let ghost prev_lc = Seq::new(ndim as nat, |i: int| if i < ld as int { lc_vec@[i] as nat } else { 0nat });
        let ghost next_lc = prev_lc.update(ld as int, lc as nat);
        proof {
            crate::order::lemma_dot_from_update(prev_lc, cstrides_nat, 0, ld as int, lc as nat);
            assert(prev_lc[ld as int] == 0nat);
            assert(0nat * cstrides_nat[ld as int] == 0nat) by (nonlinear_arith);
            assert(cstrides_nat[ld as int] == cs as nat);
            if dir.wf_spec() {
                assert forall|i: int| 0 <= i < ndim implies
                    clip_vec@[i] >= 1 && next_lc[i] < clip_vec@[i]
                by {
                    let _ = clip_vec@[i];
                };
                assert(cstrides_nat =~= Seq::new(clip_vec@.len(), |k: int| crate::order::shape_suffix_prod(clip_vec@, k + 1))) by {
                    assert forall|k: int| 0 <= k < ndim implies
                        cstrides_nat[k] == crate::order::shape_suffix_prod(clip_vec@, k + 1)
                    by {
                        let _ = clip_strides@[k];
                    };
                };
                crate::order::lemma_mixed_radix_decode(next_lc, clip_vec@, 0);
                assert((local_flat as nat) + (lc as nat) * (cs as nat) < crate::order::shape_suffix_prod(clip_vec@, 0));
            }
        }
        if cs > 0 && lc > usize::MAX / cs {
            proof {
                if dir.wf_spec() {
                    assert((lc as nat) * (cs as nat) > usize::MAX as nat) by (nonlinear_arith)
                        requires cs >= 1, lc > usize::MAX / cs;
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidHeader("local tile offset overflow"));
        }
        proof {
            if cs > 0 {
                assert(lc * cs <= usize::MAX) by (nonlinear_arith)
                    requires cs >= 1, lc <= usize::MAX / cs;
            } else {
                assert(lc * cs == 0) by (nonlinear_arith) requires cs == 0;
            }
        }
        let term = lc * cs;
        if term > usize::MAX - local_flat {
            proof {
                assert(!dir.wf_spec());
            }
            return Err(LpcodecError::InvalidHeader("local tile offset overflow"));
        }
        local_flat += term;
        proof {
            assert(next_lc =~= Seq::new(ndim as nat, |i: int| if i < (ld + 1) as int { lc_vec@[i] as nat } else { 0nat }));
        }
        ld += 1;
    }

    proof {
        if dir.wf_spec() {
            crate::order::lemma_shape_prod_eq_suffix_prod(dir.shape@);
            assert forall|k: int| #![trigger dir.shape@[k]] 0 <= k < ndim implies (
                dir.grid_dims@[k] as nat == ((dir.shape@[k] - 1) as nat) / (dir.clamped_sc@[k] as nat) + 1
                && ((dir.grid_dims@[k] - 1) as nat) * (dir.clamped_sc@[k] as nat) < (dir.shape@[k] as nat)
                && coord@[k] < dir.shape@[k]
                && tc_vec@[k] == coord@[k] / dir.clamped_sc@[k]
                && lc_vec@[k] == coord@[k] % dir.clamped_sc@[k]
                && (clip_vec@[k] as int) == (if (dir.shape@[k] - tc_vec@[k] * dir.clamped_sc@[k]) < (dir.clamped_sc@[k] as int) {
                    dir.shape@[k] - tc_vec@[k] * dir.clamped_sc@[k]
                } else {
                    dir.clamped_sc@[k] as int
                })
            ) by {
                let f = dir.shape@[k];
                let s = dir.clamped_sc@[k];
                let _ = coord@[k];
                let _ = tc_vec@[k];
                assert(((f - 1) / (s as int)) * (s as int) <= f - 1) by (nonlinear_arith)
                    requires f >= 1, s >= 1;
            };
            assert(gstrides_nat =~= Seq::new(dir.grid_dims@.len(), |k: int| crate::order::shape_suffix_prod(dir.grid_dims@, k + 1))) by {
                assert forall|k: int| 0 <= k < ndim implies
                    gstrides_nat[k] == crate::order::shape_suffix_prod(dir.grid_dims@, k + 1)
                by {
                    let _ = dir.shape@[k];
                };
            };
            assert(cstrides_nat =~= Seq::new(clip_vec@.len(), |k: int| crate::order::shape_suffix_prod(clip_vec@, k + 1)));
            assert(Seq::new(ndim as nat, |i: int| if i < ndim as int { tc_vec@[i] as nat } else { 0nat })
                =~= Seq::new(ndim as nat, |i: int| tc_vec@[i] as nat));
            assert(Seq::new(ndim as nat, |i: int| if i < ndim as int { lc_vec@[i] as nat } else { 0nat })
                =~= Seq::new(ndim as nat, |i: int| lc_vec@[i] as nat));
            lemma_tile_coord_div_mod_matches_spec(
                dir.shape@,
                dir.grid_dims@,
                dir.clamped_sc@,
                coord@,
                tc_vec@,
                lc_vec@,
                clip_vec@,
                coord_to_flat_spec(coord@, dir.shape@),
                tile_flat as nat,
            );
        }
    }

    Ok((tile_flat, local_flat))
}

/// Plan a verified sub-chunk partial decode for `num_reqs` ND coordinates stored row-major in
/// `coords_flat` (length `num_reqs * dir.shape().len()`).
///
/// Formally verified with empty `requires`: panic-free, overflow-free, bounds-safe, `isize::MAX`
/// layout-safe before reservation (including 0D scalar requests), `O(num_reqs log num_reqs)`
/// sort-and-group tile deduplication without quadratic fallback, and proved both **sound** AND
/// **complete** (`Ok(plan)`) for all in-bounds, layout-valid requests on well-formed directories!
#[cfg_attr(verus_only, verifier::rlimit(35))]
pub fn plan_partial_decode(
    dir: &ChunkDirectory,
    num_reqs: usize,
    coords_flat: &[usize],
) -> (res: Result<PartialDecodePlan, LpcodecError>)
    ensures
        match res {
            Ok(plan) => {
                plan.num_reqs_spec() == num_reqs
                && plan.num_reqs_spec() <= MAX_PARTIAL_DECODE_REQS
                && plan.tile_ids_spec().len() <= MAX_PARTIAL_DECODE_REQS
                && plan.tile_byte_ranges_spec().len() == plan.tile_ids_spec().len()
                && plan.tile_clipped_shapes_spec().len() == plan.tile_ids_spec().len()
                && plan.req_tile_slots_spec().len() == num_reqs
                && plan.req_local_flats_spec().len() == num_reqs
                && (forall|slot: int| #![trigger plan.tile_ids_spec()[slot]] 0 <= slot < plan.tile_ids_spec().len() ==> (
                    plan.tile_ids_spec()[slot] < dir.sc_lens_spec().len()
                    && plan.tile_clipped_shapes_spec()[slot].len() == dir.shape_spec().len()
                ))
                && (forall|a: int, b: int| #![trigger plan.tile_ids_spec()[a], plan.tile_ids_spec()[b]]
                    0 <= a < b < plan.tile_ids_spec().len() ==>
                        plan.tile_ids_spec()[a] < plan.tile_ids_spec()[b])
                && (forall|r: int| #![trigger plan.req_tile_slots_spec()[r]] 0 <= r < num_reqs ==>
                    plan.req_tile_slots_spec()[r] < plan.tile_ids_spec().len())
                && (dir.wf_spec() ==> partial_plan_matches_spec(plan, *dir, num_reqs, coords_flat@))
            }
            Err(_) => {
                !dir.wf_spec()
                || num_reqs > MAX_PARTIAL_DECODE_REQS
                || coords_flat@.len() != (num_reqs as nat) * dir.shape_spec().len()
                || (num_reqs > 0 && dir.num_elems_spec() == 0)
                || (exists|r: int, d: int|
                    0 <= r < num_reqs
                    && 0 <= d < dir.shape_spec().len()
                    && #[trigger] coords_flat@[r * (dir.shape_spec().len() as int) + d] >= dir.shape_spec()[d])
            }
        },
{
    let ndim = dir.shape.len();
    let coords_len = coords_flat.len();
    if dir.sc_shape.len() != ndim {
        return Err(LpcodecError::InvalidHeader("chunk directory shape mismatch"));
    }
    if num_reqs > MAX_PARTIAL_DECODE_REQS {
        return Err(LpcodecError::InvalidConfig(
            "partial decode request count exceeds layout limit",
        ));
    }
    if ndim > 0 && num_reqs > usize::MAX / ndim {
        proof {
            assert((num_reqs as nat) * (ndim as nat) > usize::MAX as nat) by (nonlinear_arith)
                requires ndim >= 1, num_reqs > usize::MAX / ndim;
            assert(coords_flat@.len() == coords_len as nat);
        }
        return Err(LpcodecError::InvalidConfig("coordinate buffer length overflow"));
    }
    proof {
        if ndim > 0 {
            assert((num_reqs as nat) * (ndim as nat) == (num_reqs * ndim) as nat
                && num_reqs * ndim <= usize::MAX) by (nonlinear_arith)
                requires ndim >= 1, num_reqs <= usize::MAX / ndim;
        }
    }
    let expected_coords_len = if ndim == 0 { 0usize } else { num_reqs * ndim };
    if coords_len != expected_coords_len {
        return Err(LpcodecError::ShapeMismatch {
            expected: expected_coords_len,
            actual: coords_len,
        });
    }
    if num_reqs == 0 {
        return Ok(PartialDecodePlan {
            num_reqs: 0,
            tile_ids: Vec::new(),
            tile_byte_ranges: Vec::new(),
            tile_clipped_shapes: Vec::new(),
            req_tile_slots: Vec::new(),
            req_local_flats: Vec::new(),
        });
    }
    if dir.num_elems == 0 || dir.sc_lens.len() == 0 {
        return Err(LpcodecError::InvalidConfig("cannot index empty chunk"));
    }
    if dir.grid_dims.len() != ndim
        || dir.clamped_sc.len() != ndim
        || dir.sc_prefix_sums.len() != dir.sc_lens.len()
    {
        proof {
            reveal(ChunkDirectory::sc_prefix_sums_wf_spec);
        }
        return Err(LpcodecError::InvalidHeader("chunk directory grid mismatch"));
    }
    let num_tiles = dir.sc_lens.len();
    let mut di: usize = 0;
    while di < ndim
        invariant
            0 <= di <= ndim,
            ndim == dir.shape@.len(),
            dir.grid_dims@.len() == ndim,
            dir.clamped_sc@.len() == ndim,
            forall|d: int| 0 <= d < di ==> (
                dir.shape@[d] >= 1
                && 1 <= dir.clamped_sc@[d] <= dir.shape@[d]
                && dir.grid_dims@[d] >= 1
            ),
        decreases ndim - di,
    {
        if dir.shape[di] == 0
            || dir.clamped_sc[di] == 0
            || dir.clamped_sc[di] > dir.shape[di]
            || dir.grid_dims[di] == 0
        {
            proof {
                if dir.wf_spec() {
                    let _ = dir.shape@[di as int];
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidHeader("invalid chunk directory axis"));
        }
        di += 1;
    }
    let grid_strides = match compute_strides_checked(dir.grid_dims.as_slice()) {
        Some(s) => s,
        None => {
            proof {
                assert(!dir.wf_spec());
            }
            return Err(LpcodecError::InvalidHeader("grid strides overflow"));
        }
    };

    // Pass 1: Map each request coordinate to `(tile_flat, local_flat)` in `O(num_reqs * ndim)`.
    let mut req_tids: Vec<usize> = Vec::with_capacity(num_reqs);
    let mut req_local_flats: Vec<usize> = Vec::with_capacity(num_reqs);
    let mut r: usize = 0;
    while r < num_reqs
        invariant
            0 <= r <= num_reqs,
            num_reqs <= MAX_PARTIAL_DECODE_REQS,
            ndim == dir.shape@.len(),
            dir.sc_shape@.len() == ndim,
            dir.grid_dims@.len() == ndim,
            dir.clamped_sc@.len() == ndim,
            grid_strides@.len() == ndim,
            num_tiles == dir.sc_lens@.len(),
            num_tiles >= 1,
            coords_len == coords_flat@.len(),
            coords_flat@.len() == (num_reqs as nat) * ndim,
            forall|d: int| #![trigger dir.shape@[d]] 0 <= d < ndim ==> (
                dir.shape@[d] >= 1
                && 1 <= dir.clamped_sc@[d] <= dir.shape@[d]
                && dir.grid_dims@[d] >= 1
                && grid_strides@[d] as nat == crate::order::shape_suffix_prod(dir.grid_dims@, d + 1)
            ),
            req_tids@.len() == r,
            req_local_flats@.len() == r,
            forall|k: int| #![trigger req_tids@[k]] 0 <= k < r ==> (
                req_tids@[k] < num_tiles
                && (dir.wf_spec() ==> ({
                    let coord_k = coords_flat@.subrange(k * (ndim as int), (k + 1) * (ndim as int));
                    let g_k = coord_to_flat_spec(coord_k, dir.shape@);
                    let tid = req_tids@[k] as nat;
                    let orig = crate::tile_proof::grid_tile_origin_spec(dir.grid_dims@, dir.clamped_sc@, tid);
                    let clip = crate::tile_proof::grid_tile_clipped_spec(dir.shape@, dir.grid_dims@, dir.clamped_sc@, tid);
                    (forall|d: int| 0 <= d < ndim ==> coord_k[d] < dir.shape@[d])
                    && g_k < dir.num_elems as nat
                    && tid == crate::tile_proof::elem_tile_id_spec(dir.shape@, dir.grid_dims@, dir.clamped_sc@, g_k)
                    && (req_local_flats@[k] as nat) == crate::tile_proof::tile_local_idx_spec(dir.shape@, orig, clip, g_k)
                    && (req_local_flats@[k] as nat) < crate::order::shape_suffix_prod(clip, 0)
                }))
            ),
        decreases num_reqs - r,
    {
        proof {
            assert((r as int) * (ndim as int) + (ndim as int) == ((r as int) + 1) * (ndim as int)) by (nonlinear_arith);
            if ndim > 0 {
                assert((r as nat) * (ndim as nat) + (ndim as nat) <= (num_reqs as nat) * (ndim as nat)) by (nonlinear_arith)
                    requires r < num_reqs, ndim >= 1;
                assert((r as int) * (ndim as int) + (ndim as int) <= coords_len as int);
            }
        }
        let base_c: usize = if ndim == 0 { 0 } else { r * ndim };
        proof {
            assert(base_c as int == (r as int) * (ndim as int)
                && (base_c as int) + (ndim as int) == ((r as int) + 1) * (ndim as int)) by (nonlinear_arith)
                requires base_c as int == (if ndim == 0 { 0int } else { (r as int) * (ndim as int) });
        }
        let coord_slice: &[usize] = &coords_flat[base_c..base_c + ndim];
        let (tile_flat, local_flat) = match map_one_coord_to_tile(
            dir,
            coord_slice,
            grid_strides.as_slice(),
            num_tiles,
        ) {
            Ok(pair) => pair,
            Err(e) => {
                proof {
                    if dir.wf_spec() {
                        let bad_d = choose|d: int| 0 <= d < ndim && #[trigger] coord_slice@[d] >= dir.shape@[d];
                        assert(coord_slice@[bad_d] == coords_flat@[(r as int) * (ndim as int) + bad_d]);
                        assert(0 <= (r as int) < num_reqs && 0 <= bad_d < dir.shape_spec().len()
                            && coords_flat@[(r as int) * (dir.shape_spec().len() as int) + bad_d] >= dir.shape_spec()[bad_d]);
                    }
                }
                return Err(e);
            }
        };
        let ghost pre_tids = req_tids@;
        let ghost pre_locals = req_local_flats@;
        req_tids.push(tile_flat);
        req_local_flats.push(local_flat);
        r += 1;
        proof {
            assert forall|k: int| #![trigger req_tids@[k]] 0 <= k < r implies (
                req_tids@[k] < num_tiles
                && (dir.wf_spec() ==> ({
                    let coord_k = coords_flat@.subrange(k * (ndim as int), (k + 1) * (ndim as int));
                    let g_k = coord_to_flat_spec(coord_k, dir.shape@);
                    let tid = req_tids@[k] as nat;
                    let orig = crate::tile_proof::grid_tile_origin_spec(dir.grid_dims@, dir.clamped_sc@, tid);
                    let clip = crate::tile_proof::grid_tile_clipped_spec(dir.shape@, dir.grid_dims@, dir.clamped_sc@, tid);
                    (forall|d: int| 0 <= d < ndim ==> coord_k[d] < dir.shape@[d])
                    && g_k < dir.num_elems as nat
                    && tid == crate::tile_proof::elem_tile_id_spec(dir.shape@, dir.grid_dims@, dir.clamped_sc@, g_k)
                    && (req_local_flats@[k] as nat) == crate::tile_proof::tile_local_idx_spec(dir.shape@, orig, clip, g_k)
                    && (req_local_flats@[k] as nat) < crate::order::shape_suffix_prod(clip, 0)
                }))
            ) by {
                if k < (r as int) - 1 {
                    let _ = pre_tids[k];
                    assert(req_tids@[k] == pre_tids[k]);
                    assert(req_local_flats@[k] == pre_locals[k]);
                } else {
                    assert(k == (r as int) - 1);
                    assert(coord_slice@ =~= coords_flat@.subrange(k * (ndim as int), (k + 1) * (ndim as int)));
                    assert(req_tids@[k] == tile_flat);
                    assert(req_local_flats@[k] == local_flat);
                }
            };
        }
    }

    // Pass 2: Sort request indices `0..num_reqs` by `req_tids[r]` in guaranteed `O(num_reqs log num_reqs)`.
    let (order, Ghost(pos_of)) = sort_indices_by_key(req_tids.as_slice());

    // Count exact number of unique tiles in `O(num_reqs)` so per-tile `Vec` capacities fit `isize::MAX`.
    let mut unique_tiles: usize = 0;
    let mut ci: usize = 0;
    while ci < num_reqs
        invariant
            0 <= ci <= num_reqs,
            unique_tiles <= ci,
            order@.len() == num_reqs,
            req_tids@.len() == num_reqs,
            forall|k: int| 0 <= k < num_reqs ==> #[trigger] order@[k] < num_reqs,
        decreases num_reqs - ci,
    {
        let r_idx = order[ci];
        let tid = req_tids[r_idx];
        if ci == 0 || req_tids[order[ci - 1]] != tid {
            unique_tiles += 1;
        }
        ci += 1;
    }

    // Pass 3: Single linear scan over sorted `order` to emit strictly sorted unique `tile_ids`,
    // `O(1)` byte ranges from `dir.sc_prefix_sums`, per-tile clipped shapes, and `req_tile_slots`.
    let mut tile_ids: Vec<usize> = Vec::with_capacity(unique_tiles);
    let mut tile_byte_ranges: Vec<(u64, Option<u64>)> = Vec::with_capacity(unique_tiles);
    let mut tile_clipped_shapes: Vec<Vec<usize>> = Vec::with_capacity(unique_tiles);
    let mut req_tile_slots: Vec<usize> = Vec::with_capacity(num_reqs);
    let mut z: usize = 0;
    while z < num_reqs
        invariant
            0 <= z <= num_reqs,
            req_tile_slots@.len() == z,
        decreases num_reqs - z,
    {
        req_tile_slots.push(0);
        z += 1;
    }

    let single_sentinel = num_tiles == 1 && dir.sc_lens[0] == 0;
    let mut si: usize = 0;
    while si < num_reqs
        invariant
            0 <= si <= num_reqs,
            num_reqs >= 1,
            num_reqs <= MAX_PARTIAL_DECODE_REQS,
            ndim == dir.shape@.len(),
            dir.sc_shape@.len() == ndim,
            dir.grid_dims@.len() == ndim,
            dir.clamped_sc@.len() == ndim,
            grid_strides@.len() == ndim,
            num_tiles == dir.sc_lens@.len(),
            dir.sc_prefix_sums@.len() == num_tiles,
            num_tiles >= 1,
            single_sentinel == (num_tiles == 1 && dir.sc_lens@[0] == 0),
            req_tids@.len() == num_reqs,
            order@.len() == num_reqs,
            req_tile_slots@.len() == num_reqs,
            tile_ids@.len() <= si,
            tile_byte_ranges@.len() == tile_ids@.len(),
            tile_clipped_shapes@.len() == tile_ids@.len(),
            forall|d: int| #![trigger dir.shape@[d]] 0 <= d < ndim ==> (
                dir.shape@[d] >= 1
                && 1 <= dir.clamped_sc@[d] <= dir.shape@[d]
                && dir.grid_dims@[d] >= 1
                && grid_strides@[d] as nat == crate::order::shape_suffix_prod(dir.grid_dims@, d + 1)
            ),
            forall|k: int| #![trigger req_tids@[k]] 0 <= k < num_reqs ==> req_tids@[k] < num_tiles,
            forall|k: int| 0 <= k < num_reqs ==> #[trigger] order@[k] < num_reqs,
            forall|a: int, b: int| #![trigger order@[a], order@[b]]
                0 <= a <= b < num_reqs ==> req_tids@[order@[a] as int] <= req_tids@[order@[b] as int],
            si > 0 ==> (tile_ids@.len() >= 1 && tile_ids@[tile_ids@.len() as int - 1] == req_tids@[order@[si as int - 1] as int]),
            forall|a: int, b: int| #![trigger tile_ids@[a], tile_ids@[b]]
                0 <= a < b < tile_ids@.len() ==> tile_ids@[a] < tile_ids@[b],
            forall|slot: int| #![trigger tile_ids@[slot]] 0 <= slot < tile_ids@.len() ==> (
                tile_ids@[slot] < num_tiles
                && tile_clipped_shapes@[slot]@.len() == ndim
                && (dir.wf_spec() ==> (
                    tile_byte_ranges@[slot] == dir_tile_byte_range_spec(dir.to_spec(), tile_ids@[slot] as nat)
                    && tile_clipped_shapes@[slot]@ =~= crate::tile_proof::grid_tile_clipped_spec(
                        dir.shape@, dir.grid_dims@, dir.clamped_sc@, tile_ids@[slot] as nat,
                    )
                ))
            ),
            forall|k: int| 0 <= k < si ==> (
                req_tile_slots@[#[trigger] order@[k] as int] < tile_ids@.len()
                && tile_ids@[req_tile_slots@[order@[k] as int] as int] == req_tids@[order@[k] as int]
            ),
        decreases num_reqs - si,
    {
        let r_idx = order[si];
        let tid = req_tids[r_idx];
        let is_new = if tile_ids.len() == 0 {
            true
        } else {
            tile_ids[tile_ids.len() - 1] != tid
        };
        if is_new {
            let ghost pre_ids = tile_ids@;
            let ghost pre_brs = tile_byte_ranges@;
            let ghost pre_clips = tile_clipped_shapes@;
            proof {
                if pre_ids.len() > 0 {
                    assert(si > 0);
                    let _ = order@[si as int - 1];
                    let _ = order@[si as int];
                    assert(pre_ids[pre_ids.len() as int - 1] == req_tids@[order@[si as int - 1] as int]);
                    assert(req_tids@[order@[si as int - 1] as int] <= tid);
                    assert(pre_ids[pre_ids.len() as int - 1] < tid);
                }
            }
            let ps = dir.sc_prefix_sums[tid];
            if !single_sentinel && ps > usize::MAX - dir.data_offset {
                proof {
                    reveal(ChunkDirectory::sc_prefix_sums_wf_spec);
                    if dir.wf_spec() {
                        let _ = dir.sc_prefix_sums_spec()[tid as int];
                        lemma_prefix_sum_monotone(dir.sc_lens@, tid as int, num_tiles as int);
                        assert(false);
                    }
                }
                return Err(LpcodecError::InvalidHeader("subchunk byte offset overflow"));
            }
            let br = if single_sentinel {
                (dir.data_offset as u64, None)
            } else {
                let start_usize: usize = dir.data_offset + ps;
                (start_usize as u64, Some(dir.sc_lens[tid] as u64))
            };
            let clip_vec = compute_tile_clipped_shape(dir, grid_strides.as_slice(), tid)?;
            tile_ids.push(tid);
            tile_byte_ranges.push(br);
            tile_clipped_shapes.push(clip_vec);
            proof {
                if dir.wf_spec() && !single_sentinel {
                    reveal(ChunkDirectory::sc_prefix_sums_wf_spec);
                    let _ = dir.sc_prefix_sums_spec()[tid as int];
                    assert(((dir.data_offset + ps) as u64)
                        == (((dir.data_offset as nat) + seq_usize_prefix_sum(dir.sc_lens@, tid as int)) as u64));
                }
                assert forall|a: int, b: int| #![trigger tile_ids@[a], tile_ids@[b]]
                    0 <= a < b < tile_ids@.len()
                implies tile_ids@[a] < tile_ids@[b] by {
                    if b < pre_ids.len() {
                        assert(tile_ids@[a] == pre_ids[a] && tile_ids@[b] == pre_ids[b]);
                    } else if a < pre_ids.len() - 1 {
                        let last = pre_ids.len() - 1;
                        assert(tile_ids@[a] == pre_ids[a] && pre_ids[a] < pre_ids[last]);
                    } else {
                        assert(tile_ids@[a] == pre_ids[a]);
                    }
                };
                assert forall|sl: int| #![trigger tile_ids@[sl]] 0 <= sl < tile_ids@.len() implies (
                    tile_ids@[sl] < num_tiles
                    && tile_clipped_shapes@[sl]@.len() == ndim
                    && (dir.wf_spec() ==> (
                        tile_byte_ranges@[sl] == dir_tile_byte_range_spec(dir.to_spec(), tile_ids@[sl] as nat)
                        && tile_clipped_shapes@[sl]@ =~= crate::tile_proof::grid_tile_clipped_spec(
                            dir.shape@, dir.grid_dims@, dir.clamped_sc@, tile_ids@[sl] as nat,
                        )
                    ))
                ) by {
                    if sl < pre_ids.len() {
                        assert(tile_ids@[sl] == pre_ids[sl]);
                        assert(tile_byte_ranges@[sl] == pre_brs[sl]);
                        assert(tile_clipped_shapes@[sl] == pre_clips[sl]);
                    }
                };
                assert forall|k: int| 0 <= k < si implies (
                    req_tile_slots@[#[trigger] order@[k] as int] < tile_ids@.len()
                    && tile_ids@[req_tile_slots@[order@[k] as int] as int] == req_tids@[order@[k] as int]
                ) by {
                    let old_sl = req_tile_slots@[order@[k] as int] as int;
                    assert(tile_ids@[old_sl] == pre_ids[old_sl]);
                };
            }
        }
        let slot: usize = tile_ids.len() - 1;
        let ghost pre_slots = req_tile_slots@;
        req_tile_slots.set(r_idx, slot);
        proof {
            assert(tile_ids@[slot as int] == tid);
            assert forall|k: int| 0 <= k < (si + 1) as int implies (
                req_tile_slots@[#[trigger] order@[k] as int] < tile_ids@.len()
                && tile_ids@[req_tile_slots@[order@[k] as int] as int] == req_tids@[order@[k] as int]
            ) by {
                if k < si as int {
                    let ok = order@[k] as int;
                    if ok != r_idx as int {
                        assert(req_tile_slots@[ok] == pre_slots[ok]);
                    } else {
                        assert(req_tile_slots@[ok] == slot);
                    }
                }
            };
        }
        si += 1;
    }

    proof {
        assert forall|r: int| #![trigger req_tile_slots@[r]] 0 <= r < num_reqs implies (
            req_tile_slots@[r] < tile_ids@.len()
            && tile_ids@[req_tile_slots@[r] as int] == req_tids@[r]
        ) by {
            let k = pos_of[r];
            assert(0 <= k < num_reqs && order@[k] == r);
        };
        if dir.wf_spec() {
            assert forall|r: int| #![trigger req_tile_slots@[r]] 0 <= r < num_reqs implies ({
                let coord_r = coords_flat@.subrange(r * (ndim as int), (r + 1) * (ndim as int));
                let g_r = coord_to_flat_spec(coord_r, dir.shape@);
                let sl = req_tile_slots@[r] as int;
                let tid = tile_ids@[sl] as nat;
                let orig = crate::tile_proof::grid_tile_origin_spec(dir.grid_dims@, dir.clamped_sc@, tid);
                let clip = crate::tile_proof::grid_tile_clipped_spec(dir.shape@, dir.grid_dims@, dir.clamped_sc@, tid);
                (forall|d: int| 0 <= d < ndim ==> coord_r[d] < dir.shape@[d])
                && g_r < dir.num_elems as nat
                && 0 <= sl < tile_ids@.len()
                && tid == crate::tile_proof::elem_tile_id_spec(dir.shape@, dir.grid_dims@, dir.clamped_sc@, g_r)
                && (req_local_flats@[r] as nat) == crate::tile_proof::tile_local_idx_spec(dir.shape@, orig, clip, g_r)
                && (req_local_flats@[r] as nat) < crate::order::shape_suffix_prod(clip, 0)
            }) by {
                let _ = req_tids@[r];
            };
        }
    }

    Ok(PartialDecodePlan {
        num_reqs,
        tile_ids,
        tile_byte_ranges,
        tile_clipped_shapes,
        req_tile_slots,
        req_local_flats,
    })
}

#[inline]
pub(crate) fn sat_add_usize_dec(a: usize, b: usize) -> usize {
    if a <= usize::MAX - b { a + b } else { usize::MAX }
}

#[inline]
pub(crate) fn sat_mul_usize_dec(a: usize, b: usize) -> usize {
    match a.checked_mul(b) {
        Some(p) => p,
        None => usize::MAX,
    }
}

/// Decode ONLY the fetched intersecting sub-chunk byte slices referenced by `plan` and gather
/// the requested elements in little-endian byte order, with explicit thread-count control
/// (`0` = automatic grain-scaled parallelism using the real clipped-tile element total,
/// `1` = single-threaded, `N >= 2` = up to `N` threads).
///
/// Formally verified with empty `requires`: panic-free, overflow-free, bounds-safe, FPU-free,
/// sound against `spec_decode_one_subchunk_seq`, and proved via
/// `lemma_partial_decode_matches_full_decode` to produce **byte-identical** elements to indexing
/// `spec_decode_array(encoded, max_elements)` at every requested coordinate!
#[cfg_attr(verus_only, verifier::rlimit(30))]
pub fn gather_partial_decode_with_threads(
    dir: &ChunkDirectory,
    plan: &PartialDecodePlan,
    fetched_tiles: &[&[u8]],
    num_threads: usize,
) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        match res {
            Ok(out) => {
                let bw = dir.dtype_spec().byte_width_spec() as int;
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                out@.len() == plan.num_reqs_spec() * dir.dtype_spec().byte_width_spec()
                && fetched_tiles@.len() == plan.tile_ids_spec().len()
                && (forall|slot: int| #![trigger fetched_tiles@[slot]] 0 <= slot < fetched_tiles@.len() ==>
                    crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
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
                        fetched_tiles@[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).unwrap();
                    0 <= slot < fetched_tiles@.len()
                    && 0 <= loc < tile_raw.len()
                    && le_bytes_to_u64_spec(out@, dir.dtype_spec(), r * bw)
                        == (tile_raw[loc] & dir.dtype_spec().width_mask_spec())
                }))
            }
            Err(_) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                let bw = dir.dtype_spec().byte_width_spec();
                !dir.plan_spec().wf(dir.shape_spec().len())
                || plan.num_reqs_spec() > (isize::MAX as usize) / bw
                || fetched_tiles@.len() != plan.tile_ids_spec().len()
                || plan.tile_clipped_shapes_spec().len() != plan.tile_ids_spec().len()
                || plan.req_tile_slots_spec().len() != plan.num_reqs_spec()
                || plan.req_local_flats_spec().len() != plan.num_reqs_spec()
                || (exists|slot: int| #![trigger fetched_tiles@[slot]] 0 <= slot < fetched_tiles@.len()
                    && (plan.tile_clipped_shapes_spec()[slot].len() != dir.shape_spec().len()
                        || crate::lp_decode::spec_decode_one_subchunk_seq(
                            fetched_tiles@[slot]@,
                            plan.tile_clipped_shapes_spec()[slot],
                            dir.plan_spec().perm_spec(),
                            dir.plan_spec().groups_spec(),
                            dir.dtype_spec(),
                            dir.nodata_spec(),
                            def_nd,
                        ).is_none()))
                || (exists|r: int| #![trigger plan.req_tile_slots_spec()[r]] 0 <= r < plan.num_reqs_spec() && ({
                    let slot = plan.req_tile_slots_spec()[r] as int;
                    slot >= fetched_tiles@.len()
                    || match crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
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
{
    let ndim = dir.shape.len();
    dir.plan.validate(ndim)?;
    let num_tiles = plan.tile_ids.len();
    if fetched_tiles.len() != num_tiles
        || plan.tile_clipped_shapes.len() != num_tiles
        || plan.req_tile_slots.len() != plan.num_reqs
        || plan.req_local_flats.len() != plan.num_reqs
    {
        return Err(LpcodecError::InvalidConfig("partial decode plan/tile count mismatch"));
    }
    let bw = dir.dtype.byte_width();
    if plan.num_reqs > (isize::MAX as usize) / bw {
        return Err(LpcodecError::InvalidConfig("partial decode output exceeds layout limit"));
    }
    proof {
        assert(plan.num_reqs * bw <= isize::MAX as usize) by (nonlinear_arith)
            requires bw >= 1, plan.num_reqs <= (isize::MAX as usize) / bw;
    }
    let total_bytes = plan.num_reqs * bw;
    let mut out = make_u8_zeros(total_bytes);
    if plan.num_reqs == 0 && num_tiles == 0 {
        return Ok(out);
    }

    let default_nodata_bits = match dir.nodata {
        NodataValue::Bits(b) => b,
        NodataValue::FloatNaN => canonical_nan_bits(dir.dtype),
        NodataValue::None => 0,
    };

    let mut decoded_tiles: Vec<Vec<u64>> = if num_tiles <= MAX_PARTIAL_DECODE_REQS {
        Vec::with_capacity(num_tiles)
    } else {
        Vec::new()
    };
    let mut total_tile_elems: usize = 0;
    let mut ci_chk: usize = 0;
    while ci_chk < num_tiles
        invariant
            0 <= ci_chk <= num_tiles,
            num_tiles == plan.tile_clipped_shapes@.len(),
            num_tiles == fetched_tiles@.len(),
            ndim == dir.shape@.len(),
            forall|s: int| #![trigger plan.tile_clipped_shapes@[s]] 0 <= s < ci_chk ==>
                plan.tile_clipped_shapes@[s]@.len() == ndim,
        decreases num_tiles - ci_chk,
    {
        let cs = plan.tile_clipped_shapes[ci_chk].as_slice();
        if cs.len() != ndim {
            proof {
                let _ = fetched_tiles@[ci_chk as int];
                assert(0 <= ci_chk < fetched_tiles@.len()
                    && plan.tile_clipped_shapes_spec()[ci_chk as int].len() != dir.shape_spec().len());
            }
            return Err(LpcodecError::InvalidConfig("clipped tile shape dimensionality mismatch"));
        }
        let mut t_elems: usize = 1;
        let mut d_i: usize = 0;
        while d_i < ndim
            invariant
                0 <= d_i <= ndim,
                cs@.len() == ndim,
            decreases ndim - d_i,
        {
            t_elems = sat_mul_usize_dec(t_elems, cs[d_i]);
            d_i += 1;
        }
        total_tile_elems = sat_add_usize_dec(total_tile_elems, t_elems);
        ci_chk += 1;
    }

    let eff_threads = crate::par::effective_threads(num_threads, total_tile_elems);
    if eff_threads > 1 && num_tiles > 1 {
        let plan_ref = &dir.plan;
        let dtype_v = dir.dtype;
        let nodata_v = dir.nodata;
        let clipped_ref = plan.tile_clipped_shapes.as_slice();
        let par_slots: Vec<Option<Result<Vec<u64>, LpcodecError>>> = crate::par::run(
            num_tiles,
            eff_threads,
            &|ti: usize| -> (r: Result<Vec<u64>, LpcodecError>)
                requires
                    ti < num_tiles,
                ensures
                    match r {
                        Ok(v) => crate::lp_decode::spec_decode_one_subchunk_seq(
                            fetched_tiles@[ti as int]@,
                            clipped_ref@[ti as int]@,
                            plan_ref.perm_spec(),
                            plan_ref.groups_spec(),
                            dtype_v,
                            nodata_v,
                            default_nodata_bits,
                        ) == Some(v@),
                        Err(_) => crate::lp_decode::spec_decode_one_subchunk_seq(
                            fetched_tiles@[ti as int]@,
                            clipped_ref@[ti as int]@,
                            plan_ref.perm_spec(),
                            plan_ref.groups_spec(),
                            dtype_v,
                            nodata_v,
                            default_nodata_bits,
                        ).is_none(),
                    },
            {
                crate::lp_decode::decode_one_subchunk_verified(
                    fetched_tiles[ti],
                    clipped_ref[ti].as_slice(),
                    plan_ref,
                    dtype_v,
                    nodata_v,
                    default_nodata_bits,
                )
            },
        );
        let mut rev_slots = reverse_vec(par_slots);
        let mut ti: usize = 0;
        while ti < num_tiles
            invariant
                0 <= ti <= num_tiles,
                num_tiles == plan.tile_ids@.len(),
                num_tiles == fetched_tiles@.len(),
                num_tiles == plan.tile_clipped_shapes@.len(),
                ndim == dir.shape@.len(),
                dir.plan.wf(ndim as nat),
                default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype, dir.nodata),
                decoded_tiles@.len() == ti,
                rev_slots@.len() == num_tiles - ti,
                forall|s: int| #![trigger plan.tile_clipped_shapes@[s]] 0 <= s < num_tiles ==>
                    plan.tile_clipped_shapes@[s]@.len() == ndim,
                forall|j: int| #![trigger rev_slots@[j]] 0 <= j < rev_slots@.len() ==> ({
                    let t_idx: int = num_tiles as int - 1 - j;
                    match rev_slots@[j] {
                        Some(Ok(v)) => crate::lp_decode::spec_decode_one_subchunk_seq(
                            fetched_tiles@[t_idx]@,
                            plan.tile_clipped_shapes@[t_idx]@,
                            dir.plan.perm_spec(),
                            dir.plan.groups_spec(),
                            dir.dtype,
                            dir.nodata,
                            default_nodata_bits,
                        ) == Some(v@),
                        Some(Err(_)) => crate::lp_decode::spec_decode_one_subchunk_seq(
                            fetched_tiles@[t_idx]@,
                            plan.tile_clipped_shapes@[t_idx]@,
                            dir.plan.perm_spec(),
                            dir.plan.groups_spec(),
                            dir.dtype,
                            dir.nodata,
                            default_nodata_bits,
                        ).is_none(),
                        None => true,
                    }
                }),
                forall|s: int| #![trigger decoded_tiles@[s]] 0 <= s < ti ==>
                    crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[s]@,
                        plan.tile_clipped_shapes@[s]@,
                        dir.plan.perm_spec(),
                        dir.plan.groups_spec(),
                        dir.dtype,
                        dir.nodata,
                        default_nodata_bits,
                    ) == Some(decoded_tiles@[s]@),
            decreases num_tiles - ti,
        {
            proof {
                assert(num_tiles as int - 1 - (rev_slots@.len() - 1) == ti as int);
            }
            let slot = rev_slots.pop().unwrap();
            let tile_raw = match slot {
                Some(Ok(v)) => v,
                Some(Err(e)) => {
                    proof {
                        let _ = fetched_tiles@[ti as int];
                        assert(0 <= ti < fetched_tiles@.len()
                            && crate::lp_decode::spec_decode_one_subchunk_seq(
                                fetched_tiles@[ti as int]@,
                                plan.tile_clipped_shapes_spec()[ti as int],
                                dir.plan_spec().perm_spec(),
                                dir.plan_spec().groups_spec(),
                                dir.dtype_spec(),
                                dir.nodata_spec(),
                                default_nodata_bits,
                            ).is_none());
                    }
                    return Err(e);
                }
                None => match crate::lp_decode::decode_one_subchunk_verified(
                    fetched_tiles[ti],
                    plan.tile_clipped_shapes[ti].as_slice(),
                    &dir.plan,
                    dir.dtype,
                    dir.nodata,
                    default_nodata_bits,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        proof {
                            let _ = fetched_tiles@[ti as int];
                            assert(0 <= ti < fetched_tiles@.len()
                                && crate::lp_decode::spec_decode_one_subchunk_seq(
                                    fetched_tiles@[ti as int]@,
                                    plan.tile_clipped_shapes_spec()[ti as int],
                                    dir.plan_spec().perm_spec(),
                                    dir.plan_spec().groups_spec(),
                                    dir.dtype_spec(),
                                    dir.nodata_spec(),
                                    default_nodata_bits,
                                ).is_none());
                        }
                        return Err(e);
                    }
                },
            };
            let ghost pre_dt = decoded_tiles@;
            let ghost raw_seq = tile_raw@;
            let ghost cur_ti = ti as int;
            decoded_tiles.push(tile_raw);
            ti += 1;
            proof {
                assert(plan.tile_clipped_shapes_spec()[cur_ti] =~= plan.tile_clipped_shapes@[cur_ti]@);
                assert(decoded_tiles@[cur_ti]@ =~= raw_seq);
                assert forall|s: int| #![trigger decoded_tiles@[s]] 0 <= s < ti implies
                    crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[s]@,
                        plan.tile_clipped_shapes@[s]@,
                        dir.plan.perm_spec(),
                        dir.plan.groups_spec(),
                        dir.dtype,
                        dir.nodata,
                        default_nodata_bits,
                    ) == Some(decoded_tiles@[s]@)
                by {
                    if s < cur_ti {
                        let _ = pre_dt[s];
                        assert(decoded_tiles@[s] == pre_dt[s]);
                    } else {
                        assert(s == cur_ti);
                    }
                };
            }
        }
    } else {
        let mut ti: usize = 0;
        while ti < num_tiles
            invariant
                0 <= ti <= num_tiles,
                num_tiles == plan.tile_ids@.len(),
                num_tiles == fetched_tiles@.len(),
                num_tiles == plan.tile_clipped_shapes@.len(),
                ndim == dir.shape@.len(),
                dir.plan.wf(ndim as nat),
                default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype, dir.nodata),
                decoded_tiles@.len() == ti,
                forall|s: int| #![trigger plan.tile_clipped_shapes@[s]] 0 <= s < num_tiles ==>
                    plan.tile_clipped_shapes@[s]@.len() == ndim,
                forall|s: int| #![trigger decoded_tiles@[s]] 0 <= s < ti ==>
                    crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[s]@,
                        plan.tile_clipped_shapes@[s]@,
                        dir.plan.perm_spec(),
                        dir.plan.groups_spec(),
                        dir.dtype,
                        dir.nodata,
                        default_nodata_bits,
                    ) == Some(decoded_tiles@[s]@),
            decreases num_tiles - ti,
        {
            let clipped = &plan.tile_clipped_shapes[ti];
            let tile_raw = match crate::lp_decode::decode_one_subchunk_verified(
                fetched_tiles[ti],
                clipped.as_slice(),
                &dir.plan,
                dir.dtype,
                dir.nodata,
                default_nodata_bits,
            ) {
                Ok(v) => v,
                Err(e) => {
                    proof {
                        let _ = fetched_tiles@[ti as int];
                        assert(0 <= ti < fetched_tiles@.len()
                            && crate::lp_decode::spec_decode_one_subchunk_seq(
                                fetched_tiles@[ti as int]@,
                                plan.tile_clipped_shapes_spec()[ti as int],
                                dir.plan_spec().perm_spec(),
                                dir.plan_spec().groups_spec(),
                                dir.dtype_spec(),
                                dir.nodata_spec(),
                                default_nodata_bits,
                            ).is_none());
                    }
                    return Err(e);
                }
            };
            let ghost pre_dt = decoded_tiles@;
            let ghost raw_seq = tile_raw@;
            let ghost cur_ti = ti as int;
            decoded_tiles.push(tile_raw);
            ti += 1;
            proof {
                assert(clipped@ =~= plan.tile_clipped_shapes@[cur_ti]@);
                assert(plan.tile_clipped_shapes_spec()[cur_ti] =~= plan.tile_clipped_shapes@[cur_ti]@);
                assert(decoded_tiles@[cur_ti]@ =~= raw_seq);
                assert(crate::lp_decode::spec_decode_one_subchunk_seq(
                    fetched_tiles@[cur_ti]@,
                    plan.tile_clipped_shapes@[cur_ti]@,
                    dir.plan.perm_spec(),
                    dir.plan.groups_spec(),
                    dir.dtype,
                    dir.nodata,
                    default_nodata_bits,
                ) == Some(raw_seq));
                assert forall|s: int| #![trigger decoded_tiles@[s]] 0 <= s < ti implies
                    crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[s]@,
                        plan.tile_clipped_shapes@[s]@,
                        dir.plan.perm_spec(),
                        dir.plan.groups_spec(),
                        dir.dtype,
                        dir.nodata,
                        default_nodata_bits,
                    ) == Some(decoded_tiles@[s]@)
                by {
                    if s < cur_ti {
                        let _ = pre_dt[s];
                        assert(decoded_tiles@[s] == pre_dt[s]);
                    } else {
                        assert(s == cur_ti);
                    }
                };
            }
        }
    }

    let mut r: usize = 0;
    while r < plan.num_reqs
        invariant
            0 <= r <= plan.num_reqs,
            bw == dir.dtype.byte_width_spec(),
            out@.len() == plan.num_reqs * bw,
            num_tiles == fetched_tiles@.len(),
            plan.tile_clipped_shapes@.len() == num_tiles,
            decoded_tiles@.len() == num_tiles,
            plan.req_tile_slots@.len() == plan.num_reqs,
            plan.req_local_flats@.len() == plan.num_reqs,
            default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype, dir.nodata),
            forall|s: int| #![trigger decoded_tiles@[s]] 0 <= s < num_tiles ==> (
                crate::lp_decode::spec_decode_one_subchunk_seq(
                    fetched_tiles@[s]@,
                    plan.tile_clipped_shapes@[s]@,
                    dir.plan.perm_spec(),
                    dir.plan.groups_spec(),
                    dir.dtype,
                    dir.nodata,
                    default_nodata_bits,
                ) == Some(decoded_tiles@[s]@)
            ),
            forall|k: int| #![trigger plan.req_tile_slots@[k]] 0 <= k < r ==> ({
                let slot = plan.req_tile_slots@[k] as int;
                let loc = plan.req_local_flats@[k] as int;
                0 <= slot < num_tiles
                && 0 <= loc < decoded_tiles@[slot]@.len()
                && le_bytes_to_u64_spec(out@, dir.dtype, k * (bw as int))
                    == (decoded_tiles@[slot]@[loc] & dir.dtype.width_mask_spec())
            }),
        decreases plan.num_reqs - r,
    {
        let slot = plan.req_tile_slots[r];
        if slot >= num_tiles {
            proof {
                let _ = plan.req_tile_slots_spec()[r as int];
                assert(0 <= r < plan.num_reqs_spec() && (plan.req_tile_slots_spec()[r as int] as int) >= fetched_tiles@.len());
            }
            return Err(LpcodecError::InvalidConfig("partial decode tile slot out of bounds"));
        }
        let loc = plan.req_local_flats[r];
        if loc >= decoded_tiles[slot].len() {
            proof {
                let _ = plan.req_tile_slots_spec()[r as int];
                let _ = decoded_tiles@[slot as int];
                assert(plan.tile_clipped_shapes_spec()[slot as int] =~= plan.tile_clipped_shapes@[slot as int]@);
                assert(0 <= r < plan.num_reqs_spec());
            }
            return Err(LpcodecError::InvalidConfig("partial decode local offset out of bounds"));
        }
        let v = decoded_tiles[slot][loc];
        let ghost pre_out = out@;
        proof {
            assert(r * bw + bw <= plan.num_reqs * bw) by (nonlinear_arith)
                requires r < plan.num_reqs, bw >= 1;
        }
        write_raw_element(&mut out, dir.dtype, r, v);
        proof {
            assert forall|k: int| #![trigger plan.req_tile_slots@[k]] 0 <= k < r implies ({
                let sk = plan.req_tile_slots@[k] as int;
                let lk = plan.req_local_flats@[k] as int;
                0 <= sk < num_tiles
                && 0 <= lk < decoded_tiles@[sk]@.len()
                && le_bytes_to_u64_spec(out@, dir.dtype, k * (bw as int))
                    == (decoded_tiles@[sk]@[lk] & dir.dtype.width_mask_spec())
            }) by {
                assert(k * (bw as int) + (bw as int) <= (r as int) * (bw as int)) by (nonlinear_arith)
                    requires 0 <= k < r, bw >= 1;
                let off_k = k * (bw as int);
                assert forall|b: int| off_k <= b < off_k + (bw as int) implies out@[b] == pre_out[b] by {};
            };
        }
        r += 1;
    }

    proof {
        assert forall|slot: int| #![trigger fetched_tiles@[slot]] 0 <= slot < fetched_tiles@.len() implies
            crate::lp_decode::spec_decode_one_subchunk_seq(
                fetched_tiles@[slot]@,
                plan.tile_clipped_shapes_spec()[slot],
                dir.plan_spec().perm_spec(),
                dir.plan_spec().groups_spec(),
                dir.dtype_spec(),
                dir.nodata_spec(),
                default_nodata_bits,
            ) == Some(decoded_tiles@[slot]@)
        by {
            let _ = decoded_tiles@[slot];
            assert(plan.tile_clipped_shapes_spec()[slot] =~= plan.tile_clipped_shapes@[slot]@);
        };
        assert forall|k: int| #![trigger plan.req_tile_slots_spec()[k]] 0 <= k < plan.num_reqs_spec() implies ({
            let slot = plan.req_tile_slots_spec()[k] as int;
            let loc = plan.req_local_flats_spec()[k] as int;
            let tile_raw = crate::lp_decode::spec_decode_one_subchunk_seq(
                fetched_tiles@[slot]@,
                plan.tile_clipped_shapes_spec()[slot],
                dir.plan_spec().perm_spec(),
                dir.plan_spec().groups_spec(),
                dir.dtype_spec(),
                dir.nodata_spec(),
                default_nodata_bits,
            ).unwrap();
            0 <= slot < fetched_tiles@.len()
            && 0 <= loc < tile_raw.len()
            && le_bytes_to_u64_spec(out@, dir.dtype_spec(), k * (bw as int))
                == (tile_raw[loc] & dir.dtype_spec().width_mask_spec())
        }) by {
            let slot = plan.req_tile_slots@[k] as int;
            let _ = fetched_tiles@[slot];
        };
    }

    Ok(out)
}

/// Decode ONLY the fetched intersecting sub-chunk byte slices referenced by `plan` and gather
/// the requested elements in little-endian byte order (using automatic grain-scaled parallelism).
///
/// Delegates to [`gather_partial_decode_with_threads`] with `num_threads = 0`.
pub fn gather_partial_decode(
    dir: &ChunkDirectory,
    plan: &PartialDecodePlan,
    fetched_tiles: &[&[u8]],
) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        match res {
            Ok(out) => {
                let bw = dir.dtype_spec().byte_width_spec() as int;
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                out@.len() == plan.num_reqs_spec() * dir.dtype_spec().byte_width_spec()
                && fetched_tiles@.len() == plan.tile_ids_spec().len()
                && (forall|slot: int| #![trigger fetched_tiles@[slot]] 0 <= slot < fetched_tiles@.len() ==>
                    crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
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
                        fetched_tiles@[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).unwrap();
                    0 <= slot < fetched_tiles@.len()
                    && 0 <= loc < tile_raw.len()
                    && le_bytes_to_u64_spec(out@, dir.dtype_spec(), r * bw)
                        == (tile_raw[loc] & dir.dtype_spec().width_mask_spec())
                }))
            }
            Err(_) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                let bw = dir.dtype_spec().byte_width_spec();
                !dir.plan_spec().wf(dir.shape_spec().len())
                || plan.num_reqs_spec() > (isize::MAX as usize) / bw
                || fetched_tiles@.len() != plan.tile_ids_spec().len()
                || plan.tile_clipped_shapes_spec().len() != plan.tile_ids_spec().len()
                || plan.req_tile_slots_spec().len() != plan.num_reqs_spec()
                || plan.req_local_flats_spec().len() != plan.num_reqs_spec()
                || (exists|slot: int| #![trigger fetched_tiles@[slot]] 0 <= slot < fetched_tiles@.len()
                    && (plan.tile_clipped_shapes_spec()[slot].len() != dir.shape_spec().len()
                        || crate::lp_decode::spec_decode_one_subchunk_seq(
                            fetched_tiles@[slot]@,
                            plan.tile_clipped_shapes_spec()[slot],
                            dir.plan_spec().perm_spec(),
                            dir.plan_spec().groups_spec(),
                            dir.dtype_spec(),
                            dir.nodata_spec(),
                            def_nd,
                        ).is_none()))
                || (exists|r: int| #![trigger plan.req_tile_slots_spec()[r]] 0 <= r < plan.num_reqs_spec() && ({
                    let slot = plan.req_tile_slots_spec()[r] as int;
                    slot >= fetched_tiles@.len()
                    || match crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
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
{
    gather_partial_decode_with_threads(dir, plan, fetched_tiles, 0)
}

pub(crate) proof fn lemma_decode_all_subchunks_at(
    encoded: Seq<u8>,
    data_offset: usize,
    sc_lens: Seq<usize>,
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    perm: Seq<usize>,
    groups: Seq<usize>,
    dtype: Dtype,
    nodata: NodataValue,
    default_nodata_bits: u64,
    acc: Seq<Seq<u64>>,
    si: int,
    tile_raws: Seq<Seq<u64>>,
    tid: int,
)
    requires
        0 <= si <= sc_lens.len(),
        acc.len() == si,
        si <= tid < sc_lens.len(),
        decode_all_subchunks_spec(
            encoded, data_offset, sc_lens, full_shape, grid, clamped_sc,
            perm, groups, dtype, nodata, default_nodata_bits, acc, si,
        ) == Some(tile_raws),
    ensures
        tile_raws.len() == sc_lens.len(),
        ({
            let off = (data_offset as nat) + seq_usize_prefix_sum(sc_lens, tid);
            let sc_len = sc_lens[tid];
            off + (sc_len as nat) <= encoded.len()
            && crate::lp_decode::spec_decode_one_subchunk_seq(
                encoded.subrange(off as int, (off + (sc_len as nat)) as int),
                crate::tile_proof::grid_tile_clipped_spec(full_shape, grid, clamped_sc, tid as nat),
                perm,
                groups,
                dtype,
                nodata,
                default_nodata_bits,
            ) == Some(tile_raws[tid])
        }),
    decreases sc_lens.len() - si,
{
    reveal(decode_all_subchunks_spec);
    let off_si = (data_offset as nat) + seq_usize_prefix_sum(sc_lens, si);
    let len_si = sc_lens[si];
    let sc_slice = encoded.subrange(off_si as int, (off_si + (len_si as nat)) as int);
    let clipped = crate::tile_proof::grid_tile_clipped_spec(full_shape, grid, clamped_sc, si as nat);
    let raw_si = crate::lp_decode::spec_decode_one_subchunk_seq(
        sc_slice, clipped, perm, groups, dtype, nodata, default_nodata_bits,
    ).unwrap();
    if si == tid {
        lemma_decode_all_subchunks_prefix_preserve(
            encoded, data_offset, sc_lens, full_shape, grid, clamped_sc,
            perm, groups, dtype, nodata, default_nodata_bits, acc.push(raw_si), si + 1, tile_raws,
        );
        assert(tile_raws[tid] == acc.push(raw_si)[tid]);
    } else {
        lemma_decode_all_subchunks_at(
            encoded, data_offset, sc_lens, full_shape, grid, clamped_sc,
            perm, groups, dtype, nodata, default_nodata_bits, acc.push(raw_si), si + 1, tile_raws, tid,
        );
    }
}

proof fn lemma_decode_all_subchunks_prefix_preserve(
    encoded: Seq<u8>,
    data_offset: usize,
    sc_lens: Seq<usize>,
    full_shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    perm: Seq<usize>,
    groups: Seq<usize>,
    dtype: Dtype,
    nodata: NodataValue,
    default_nodata_bits: u64,
    acc: Seq<Seq<u64>>,
    si: int,
    tile_raws: Seq<Seq<u64>>,
)
    requires
        0 <= si <= sc_lens.len(),
        acc.len() == si,
        decode_all_subchunks_spec(
            encoded, data_offset, sc_lens, full_shape, grid, clamped_sc,
            perm, groups, dtype, nodata, default_nodata_bits, acc, si,
        ) == Some(tile_raws),
    ensures
        tile_raws.len() == sc_lens.len(),
        forall|k: int| 0 <= k < si ==> tile_raws[k] == acc[k],
    decreases sc_lens.len() - si,
{
    reveal(decode_all_subchunks_spec);
    if si < sc_lens.len() {
        let off_si = (data_offset as nat) + seq_usize_prefix_sum(sc_lens, si);
        let len_si = sc_lens[si];
        let sc_slice = encoded.subrange(off_si as int, (off_si + (len_si as nat)) as int);
        let clipped = crate::tile_proof::grid_tile_clipped_spec(full_shape, grid, clamped_sc, si as nat);
        let raw_si = crate::lp_decode::spec_decode_one_subchunk_seq(
            sc_slice, clipped, perm, groups, dtype, nodata, default_nodata_bits,
        ).unwrap();
        lemma_decode_all_subchunks_prefix_preserve(
            encoded, data_offset, sc_lens, full_shape, grid, clamped_sc,
            perm, groups, dtype, nodata, default_nodata_bits, acc.push(raw_si), si + 1, tile_raws,
        );
    }
}

/// **PUBLIC END-TO-END PARTIAL-DECODE EQUIVALENCE THEOREM**:
/// For ANY valid `LPCodec1` chunk `encoded` decoding via `spec_decode_array(encoded, max_elements)`
/// to `(dtype, shape, full_bytes)`, ANY leading prefix `prefix` parsed via
/// `parse_chunk_directory_prefix` into `dir`, ANY planned subset `plan` from
/// `plan_partial_decode(&dir, num_reqs, coords_flat)`, and `fetched_tiles` containing ONLY the
/// byte slices for `plan.tile_byte_ranges()` (`dir_tile_slice_spec`):
/// 1. `gather_partial_decode(&dir, &plan, fetched_tiles)` MUST succeed (`Ok(out)`).
/// 2. Every gathered element `r in 0..num_reqs` is **bit-for-bit identical** to indexing
///    `full_bytes` at the global flat index `coord_to_flat_spec(coord_r, shape)`!
#[allow(clippy::too_many_arguments)]
pub proof fn lemma_partial_decode_matches_full_decode(
    prefix: Seq<u8>,
    encoded: Seq<u8>,
    max_elements: usize,
    dir: ChunkDirectory,
    plan: PartialDecodePlan,
    num_reqs: usize,
    coords_flat: Seq<usize>,
    fetched_tiles: Seq<Seq<u8>>,
    gather_res: Result<Vec<u8>, LpcodecError>,
    dtype: Dtype,
    shape: Seq<usize>,
    full_bytes: Seq<u8>,
)
    requires
        prefix.len() <= encoded.len(),
        encoded.subrange(0, prefix.len() as int) =~= prefix,
        spec_decode_array(encoded, max_elements) == Some((dtype, shape, full_bytes)),
        dir.wf_spec(),
        parse_chunk_header_prefix_spec(prefix, max_elements) == Some(dir.to_spec()),
        partial_plan_matches_spec(plan, dir, num_reqs, coords_flat),
        num_reqs <= (isize::MAX as usize) / dtype.byte_width_spec(),
        fetched_tiles.len() == plan.tile_ids_spec().len(),
        forall|slot: int| #![trigger fetched_tiles[slot]] 0 <= slot < fetched_tiles.len() ==>
            fetched_tiles[slot] =~= dir_tile_slice_spec(encoded, dir.to_spec(), plan.tile_ids_spec()[slot] as nat),
        match gather_res {
            Ok(out) => {
                let bw = dir.dtype_spec().byte_width_spec() as int;
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                out@.len() == plan.num_reqs_spec() * dir.dtype_spec().byte_width_spec()
                && (forall|r: int| #![trigger plan.req_tile_slots_spec()[r]] 0 <= r < plan.num_reqs_spec() ==> ({
                    let slot = plan.req_tile_slots_spec()[r] as int;
                    let loc = plan.req_local_flats_spec()[r] as int;
                    let tile_raw = crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles[slot],
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).unwrap();
                    0 <= slot < fetched_tiles.len()
                    && 0 <= loc < tile_raw.len()
                    && le_bytes_to_u64_spec(out@, dir.dtype_spec(), r * bw)
                        == (tile_raw[loc] & dir.dtype_spec().width_mask_spec())
                }))
            }
            Err(_) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                let bw = dir.dtype_spec().byte_width_spec();
                !dir.plan_spec().wf(dir.shape_spec().len())
                || plan.num_reqs_spec() > (isize::MAX as usize) / bw
                || fetched_tiles.len() != plan.tile_ids_spec().len()
                || plan.tile_clipped_shapes_spec().len() != plan.tile_ids_spec().len()
                || plan.req_tile_slots_spec().len() != plan.num_reqs_spec()
                || plan.req_local_flats_spec().len() != plan.num_reqs_spec()
                || (exists|slot: int| #![trigger fetched_tiles[slot]] 0 <= slot < fetched_tiles.len()
                    && (plan.tile_clipped_shapes_spec()[slot].len() != dir.shape_spec().len()
                        || crate::lp_decode::spec_decode_one_subchunk_seq(
                            fetched_tiles[slot],
                            plan.tile_clipped_shapes_spec()[slot],
                            dir.plan_spec().perm_spec(),
                            dir.plan_spec().groups_spec(),
                            dir.dtype_spec(),
                            dir.nodata_spec(),
                            def_nd,
                        ).is_none()))
                || (exists|r: int| #![trigger plan.req_tile_slots_spec()[r]] 0 <= r < plan.num_reqs_spec() && ({
                    let slot = plan.req_tile_slots_spec()[r] as int;
                    slot >= fetched_tiles.len()
                    || match crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles[slot],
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
        full_bytes.len() == (dir.num_elems_spec() as nat) * (dtype.byte_width_spec() as nat),
        ({
            let out = gather_res.unwrap()@;
            let bw = dtype.byte_width_spec() as int;
            let ndim = shape.len() as int;
            out.len() == num_reqs * dtype.byte_width_spec()
            && forall|r: int| #![trigger le_bytes_to_u64_spec(out, dtype, r * bw)] 0 <= r < num_reqs ==> ({
                let coord_r = coords_flat.subrange(r * ndim, (r + 1) * ndim);
                let g_r = coord_to_flat_spec(coord_r, shape);
                le_bytes_to_u64_spec(out, dtype, r * bw)
                    == le_bytes_to_u64_spec(full_bytes, dtype, (g_r as int) * bw)
            })
        }),
{
    reveal(spec_decode_array);
    let fdir = parse_chunk_header_spec(encoded, max_elements).unwrap();
    lemma_prefix_dir_agrees_with_full_chunk(prefix, encoded, max_elements);
    let pdir = dir.to_spec();
    assert(pdir.dtype == dtype && pdir.shape == shape);
    if fdir.num_elems == 0 {
        assert(0nat * (dtype.byte_width_spec() as nat) == 0nat) by (nonlinear_arith);
        assert(num_reqs == 0) by {
            if num_reqs > 0 {
                let _ = plan.req_tile_slots_spec()[0];
                assert(false);
            }
        };
        assert(plan.tile_ids_spec().len() == 0) by {
            if plan.tile_ids_spec().len() > 0 {
                let _ = plan.tile_ids_spec()[0];
                assert(false);
            }
        };
        assert(gather_res.is_ok());
        return;
    }
    let clamped_sc = crate::tile_proof::clamped_sc_spec(fdir.shape, fdir.sc_shape);
    let grid = crate::tile_proof::grid_dims_spec(fdir.shape, fdir.sc_shape);
    let def_nd = crate::lp_encode::default_nodata_bits_spec(fdir.dtype, fdir.nodata);
    let tile_raws = decode_all_subchunks_spec(
        encoded, fdir.data_offset, fdir.sc_lens, fdir.shape, grid, clamped_sc,
        fdir.perm, fdir.groups, fdir.dtype, fdir.nodata, def_nd,
        Seq::empty(), 0,
    ).unwrap();
    assert forall|slot: int| #![trigger fetched_tiles[slot]] 0 <= slot < fetched_tiles.len() implies (
        plan.tile_clipped_shapes_spec()[slot].len() == dir.shape_spec().len()
        && crate::lp_decode::spec_decode_one_subchunk_seq(
            fetched_tiles[slot],
            plan.tile_clipped_shapes_spec()[slot],
            dir.plan_spec().perm_spec(),
            dir.plan_spec().groups_spec(),
            dir.dtype_spec(),
            dir.nodata_spec(),
            def_nd,
        ) == Some(tile_raws[plan.tile_ids_spec()[slot] as int])
    ) by {
        let tid = plan.tile_ids_spec()[slot] as nat;
        assert(tid < fdir.sc_lens.len());
        assert(plan.tile_clipped_shapes_spec()[slot] =~= crate::tile_proof::grid_tile_clipped_spec(
            fdir.shape, grid, clamped_sc, tid,
        ));
        let off = (fdir.data_offset as nat) + seq_usize_prefix_sum(fdir.sc_lens, tid as int);
        let sc_len = fdir.sc_lens[tid as int];
        if fdir.sc_lens.len() == 1 {
            assert(tid == 0);
            assert(off == fdir.data_offset as nat);
            assert(fdir.data_offset + sc_len == encoded.len());
            assert(fetched_tiles[slot] =~= encoded.subrange(off as int, (off + (sc_len as nat)) as int));
        } else {
            assert(pdir.sc_lens =~= fdir.sc_lens);
            assert(fetched_tiles[slot] =~= encoded.subrange(off as int, (off + (sc_len as nat)) as int));
        }
        lemma_decode_all_subchunks_at(
            encoded, fdir.data_offset, fdir.sc_lens, fdir.shape, grid, clamped_sc,
            fdir.perm, fdir.groups, fdir.dtype, fdir.nodata, def_nd,
            Seq::empty(), 0, tile_raws, tid as int,
        );
    };
    assert forall|r: int| #![trigger plan.req_tile_slots_spec()[r]] 0 <= r < num_reqs implies ({
        let slot = plan.req_tile_slots_spec()[r] as int;
        let tid = plan.tile_ids_spec()[slot] as int;
        0 <= slot < fetched_tiles.len()
        && (plan.req_local_flats_spec()[r] as int) < tile_raws[tid].len()
    }) by {
        let slot = plan.req_tile_slots_spec()[r] as int;
        let tid = plan.tile_ids_spec()[slot] as nat;
        let clip = crate::tile_proof::grid_tile_clipped_spec(shape, grid, clamped_sc, tid);
        let _ = fetched_tiles[slot];
        let tr = tile_raws[tid as int];
        reveal(crate::lp_decode::spec_decode_one_subchunk_seq);
        crate::order::lemma_shape_prod_eq_suffix_prod(clip);
        assert(tr.len() as nat == crate::order::shape_suffix_prod(clip, 0)) by {
            assert(crate::lp_decode::spec_decode_one_subchunk_seq(
                fetched_tiles[slot],
                clip,
                dir.plan_spec().perm_spec(),
                dir.plan_spec().groups_spec(),
                dir.dtype_spec(),
                dir.nodata_spec(),
                def_nd,
            ) == Some(tr));
            lemma_spec_decode_one_subchunk_len(
                fetched_tiles[slot], clip, dir.plan_spec().perm_spec(), dir.plan_spec().groups_spec(),
                dir.dtype_spec(), dir.nodata_spec(), def_nd, tr,
            );
        };
    };
    assert(gather_res.is_ok());
    let out = gather_res.unwrap()@;
    let elems = global_elems_seq_spec(tile_raws, fdir.shape, grid, clamped_sc, fdir.num_elems);
    reveal(crate::tile_proof::u64_elems_to_le_bytes_spec);
    assert(full_bytes.len() == (fdir.num_elems as nat) * (dtype.byte_width_spec() as nat));
    let bw = dtype.byte_width_spec() as int;
    let ndim = shape.len() as int;
    assert forall|r: int| #![trigger le_bytes_to_u64_spec(out, dtype, r * bw)] 0 <= r < num_reqs implies ({
        let coord_r = coords_flat.subrange(r * ndim, (r + 1) * ndim);
        let g_r = coord_to_flat_spec(coord_r, shape);
        le_bytes_to_u64_spec(out, dtype, r * bw)
            == le_bytes_to_u64_spec(full_bytes, dtype, (g_r as int) * bw)
    }) by {
        let slot = plan.req_tile_slots_spec()[r] as int;
        let loc = plan.req_local_flats_spec()[r] as int;
        let coord_r = coords_flat.subrange(r * ndim, (r + 1) * ndim);
        let g_r = coord_to_flat_spec(coord_r, shape);
        let _ = fetched_tiles[slot];
        reveal(global_elem_from_tiles_spec);
        crate::tile_proof::lemma_u64_elems_to_le_bytes_at(elems, dtype, g_r);
    };
}

pub(crate) proof fn lemma_prefix_sum_elem_le_total(s: Seq<usize>, k: int)
    requires
        0 <= k < s.len(),
    ensures
        seq_usize_prefix_sum(s, k) + (s[k] as nat) <= seq_usize_prefix_sum(s, s.len() as int),
{
    lemma_prefix_sum_monotone(s, k + 1, s.len() as int);
}

pub(crate) proof fn lemma_full_dir_total_le_encoded(encoded: Seq<u8>, max_elements: usize)
    requires
        parse_chunk_header_spec(encoded, max_elements).is_some(),
    ensures
        ({
            let fdir = parse_chunk_header_spec(encoded, max_elements).unwrap();
            (fdir.data_offset as nat) + seq_usize_prefix_sum(fdir.sc_lens, fdir.sc_lens.len() as int) == encoded.len()
        }),
{
    reveal(parse_chunk_header_spec);
    reveal(parse_chunk_meta_spec);
    let fdir = parse_chunk_header_spec(encoded, max_elements).unwrap();
    assert(encoded.len() <= usize::MAX / 8);
    if fdir.sc_lens.len() == 0 {
        assert(seq_usize_prefix_sum(fdir.sc_lens, 0) == 0nat);
    } else if fdir.sc_lens.len() == 1 {
        assert(seq_usize_prefix_sum(fdir.sc_lens, 0) == 0nat);
        assert(seq_usize_prefix_sum(fdir.sc_lens, 1) == fdir.sc_lens[0] as nat);
    }
}

pub(crate) proof fn lemma_spec_decode_core_subchunk_len(
    sc_bytes: Seq<u8>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    groups: Seq<usize>,
    dtype: Dtype,
    nodata: NodataValue,
    default_nodata_bits: u64,
    out: Seq<u64>,
)
    requires
        crate::lp_decode::spec_decode_core_subchunk_seq(
            sc_bytes, clipped, perm, groups, dtype, nodata, default_nodata_bits,
        ) == Some(out),
    ensures
        out.len() == shape_prod_spec(clipped, clipped.len() as int),
{
    reveal(crate::lp_decode::spec_decode_subchunk_lp_body);
    let n_prod = shape_prod_spec(clipped, clipped.len() as int);
    let n = n_prod as usize;
    let bb = bytes_bits(sc_bytes);
    let sc_mode = wbits(bb, 0, 2);
    if sc_mode == SC_MODE_ALL_NODATA as nat {
        if matches!(nodata, NodataValue::FloatNaN) && dtype.is_float_spec() && bb[2] == 0 {
            let (perm_raw, _) = crate::lp_decode::read_n_words_into_spec(bb, 3, Seq::empty(), n as nat, dtype.bit_width_spec()).unwrap();
            lemma_read_n_words_spec_len(bb, 3, Seq::empty(), n as nat, dtype.bit_width_spec(), perm_raw);
        }
    } else if sc_mode == SC_MODE_CONSTANT as nat {
        let eff_shape = crate::order::effective_shape_from_seqs_spec(perm, groups, clipped).unwrap();
        let has_nodata = bb[2] != 0;
        let (valid, p1) = if has_nodata {
            crate::mask::decode_mask_spec(bb, 3, n as nat, eff_shape).unwrap()
        } else {
            (Seq::new(n as nat, |_i: int| true), 3)
        };
        if has_nodata {
            crate::mask::lemma_decode_mask_spec_len(bb, 3, n as nat, eff_shape);
        }
        let w = dtype.bit_width_spec();
        let (all_canon, nan_payloads, p2) =
            if dtype.is_float_spec() && has_nodata && matches!(nodata, NodataValue::FloatNaN) {
                if bb[p1] != 0 {
                    (true, Seq::empty(), p1 + 1)
                } else {
                    let n_inv = crate::lp_decode::count_false_from_spec(valid, 0);
                    let (payloads, p2) = crate::lp_decode::read_n_words_into_spec(bb, p1 + 1, Seq::empty(), n_inv, w).unwrap();
                    (false, payloads, p2)
                }
            } else {
                (true, Seq::empty(), p1)
            };
        let val_raw = wbits(bb, p2, w as nat) as u64;
        let perm_raw = crate::lp_decode::merge_constant_into_spec(
            Seq::empty(), valid, val_raw, all_canon, nan_payloads, default_nodata_bits, 0nat, 0int,
        ).unwrap();
        lemma_merge_constant_spec_len(
            Seq::empty(), valid, val_raw, all_canon, nan_payloads, default_nodata_bits, 0nat, 0int, perm_raw,
        );
    } else if sc_mode == SC_MODE_LP as nat {
        let eff_shape = crate::order::effective_shape_from_seqs_spec(perm, groups, clipped).unwrap();
        let (pre, p1) = crate::lp_decode::decode_lp_preamble_spec(bb, 2, eff_shape, n, dtype, nodata).unwrap();
        lemma_decode_lp_preamble_valid_len(bb, 2, eff_shape, n, dtype, nodata, pre, p1);
        let k_hdr_bits = crate::subexp::k_header_bits_spec(pre.eff_width, 0);
        let (headers, saved_valids, empty_layers, cur_uv, p2) = crate::lp_decode::decode_pass_headers_loop_spec(
            bb, p1, eff_shape, Some(pre.valid), Seq::empty(), Seq::empty(), Seq::empty(), 0,
        ).unwrap();
        let (undiff, diff_layers, _) = crate::lp_decode::decode_lp_corner_and_layers_spec(
            bb, p2, cur_uv, empty_layers, eff_shape, pre.eff_width, k_hdr_bits,
        ).unwrap();
        let (rec_opt, _) = crate::lp_decode::invert_cascade_from_spec(
            headers, saved_valids, undiff, diff_layers, eff_shape, pre.eff_width, eff_shape.len() as int,
        ).unwrap();
        let rec = rec_opt.unwrap();
        let perm_raw = crate::lp_decode::reconstruct_lp_elements_spec(pre, rec.vals, dtype, nodata).unwrap();
        lemma_reconstruct_lp_spec_len(pre, rec.vals, dtype, nodata, perm_raw, n);
    }
}

pub(crate) proof fn lemma_spec_decode_one_subchunk_len(
    sc_bytes: Seq<u8>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    groups: Seq<usize>,
    dtype: Dtype,
    nodata: NodataValue,
    default_nodata_bits: u64,
    out: Seq<u64>,
)
    requires
        crate::lp_decode::spec_decode_one_subchunk_seq(
            sc_bytes, clipped, perm, groups, dtype, nodata, default_nodata_bits,
        ) == Some(out),
    ensures
        out.len() == shape_prod_spec(clipped, clipped.len() as int),
{
    reveal(crate::lp_decode::spec_decode_one_subchunk_seq);
    let bb = bytes_bits(sc_bytes);
    if wbits(bb, 0, 2) == (SC_MODE_RAW as nat)
        && sc_bytes.len() >= 1
        && sc_bytes[0] == crate::dither::SC_TAG_DITHERED
    {
        crate::dither::lemma_spec_decode_dithered_subchunk_len(
            sc_bytes, clipped, perm, groups, dtype, nodata, default_nodata_bits, out,
        );
    } else {
        lemma_spec_decode_core_subchunk_len(
            sc_bytes, clipped, perm, groups, dtype, nodata, default_nodata_bits, out,
        );
    }
}

proof fn lemma_decode_lp_preamble_valid_len(
    bb: Seq<nat>,
    pos: int,
    eff_shape: Seq<usize>,
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
    pre: crate::lp_decode::LpPreambleSpec,
    p_end: int,
)
    requires
        crate::lp_decode::decode_lp_preamble_spec(bb, pos, eff_shape, n, dtype, nodata) == Some((pre, p_end)),
    ensures
        pre.nodata_valid.len() == n,
        pre.valid.len() == n,
{
    reveal(crate::lp_decode::decode_lp_preamble_spec);
    let has_nodata = bb[pos] != 0;
    let (nodata_valid, p1) = if has_nodata {
        crate::mask::lemma_decode_mask_spec_len(bb, pos + 1, n as nat, eff_shape);
        crate::mask::decode_mask_spec(bb, pos + 1, n as nat, eff_shape).unwrap()
    } else {
        (Seq::new(n as nat, |_i: int| true), pos + 1)
    };
    let has_bg = bb[p1] != 0;
    if has_bg {
        let w = dtype.bit_width_spec();
        crate::mask::lemma_decode_mask_spec_len(bb, p1 + 1 + (w as int), n as nat, eff_shape);
    }
}

proof fn lemma_read_n_words_spec_len(bb: Seq<nat>, pos: int, acc: Seq<u64>, rem: nat, w: u32, res: Seq<u64>)
    requires
        match crate::lp_decode::read_n_words_into_spec(bb, pos, acc, rem, w) {
            Some((out, _)) => out == res,
            None => false,
        },
    ensures
        res.len() == acc.len() + rem,
    decreases rem,
{
    reveal(crate::lp_decode::read_n_words_into_spec);
    if rem > 0 {
        assert(pos >= 0 && pos + (w as int) <= bb.len());
        let v = wbits(bb, pos, w as nat) as u64;
        lemma_read_n_words_spec_len(bb, pos + (w as int), acc.push(v), (rem - 1) as nat, w, res);
    }
}

proof fn lemma_merge_constant_spec_len(
    acc: Seq<u64>,
    valid: Seq<bool>,
    val_raw: u64,
    all_canon: bool,
    nan_payloads: Seq<u64>,
    default_nodata_bits: u64,
    ni: nat,
    i: int,
    res: Seq<u64>,
)
    requires
        0 <= i <= valid.len(),
        crate::lp_decode::merge_constant_into_spec(
            acc, valid, val_raw, all_canon, nan_payloads, default_nodata_bits, ni, i,
        ) == Some(res),
    ensures
        res.len() == acc.len() + (valid.len() - i),
    decreases valid.len() - i,
{
    reveal(crate::lp_decode::merge_constant_into_spec);
    if i < valid.len() {
        if valid[i] {
            lemma_merge_constant_spec_len(
                acc.push(val_raw), valid, val_raw, all_canon, nan_payloads, default_nodata_bits, ni, i + 1, res,
            );
        } else if !all_canon {
            lemma_merge_constant_spec_len(
                acc.push(nan_payloads[ni as int]), valid, val_raw, all_canon, nan_payloads, default_nodata_bits, ni + 1, i + 1, res,
            );
        } else {
            lemma_merge_constant_spec_len(
                acc.push(default_nodata_bits), valid, val_raw, all_canon, nan_payloads, default_nodata_bits, ni, i + 1, res,
            );
        }
    }
}

proof fn lemma_reconstruct_lp_spec_len(
    pre: crate::lp_decode::LpPreambleSpec,
    rec_vals: Seq<i64>,
    dtype: Dtype,
    nodata: NodataValue,
    out: Seq<u64>,
    n: usize,
)
    requires
        pre.nodata_valid.len() == n,
        pre.valid.len() == n,
        crate::lp_decode::reconstruct_lp_elements_spec(pre, rec_vals, dtype, nodata) == Some(out),
    ensures
        out.len() == n,
{
    reveal(crate::lp_decode::reconstruct_lp_elements_spec);
    match pre.float_meta {
        Some(fmeta) => {
            match pre.bg_raw {
                Some(bg) => {
                    let fg_vals = crate::lp_decode::collect_float_inverse_spec(
                        rec_vals,
                        pre.valid,
                        dtype,
                        NodataValue::None,
                        fmeta,
                        Seq::empty(),
                        pre.ulp_errs,
                        pre.float_signs,
                        0,
                    ).unwrap();
                    let def_nd = crate::lp_encode::default_nodata_bits_spec(dtype, nodata);
                    let use_pay = matches!(nodata, NodataValue::FloatNaN) && !fmeta.all_nans_canonical;
                    lemma_merge_float_bg_spec_len(
                        Seq::empty(), pre.nodata_valid, pre.valid, fg_vals, pre.nan_payloads, use_pay, def_nd, bg, 0nat, 0int, out,
                    );
                }
                None => {
                    lemma_collect_float_inv_spec_len(
                        rec_vals,
                        pre.valid,
                        dtype,
                        nodata,
                        fmeta,
                        pre.nan_payloads,
                        pre.ulp_errs,
                        pre.float_signs,
                        0,
                        out,
                    );
                }
            }
        }
        None => {}
    }
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_collect_float_inv_spec_len(
    vals: Seq<i64>,
    valid: Seq<bool>,
    dtype: Dtype,
    nodata: NodataValue,
    meta: FloatTransformMeta,
    nan_payloads: Seq<u64>,
    ulp_errs: Seq<i64>,
    float_signs: Seq<bool>,
    i: int,
    res: Seq<u64>,
)
    requires
        0 <= i <= vals.len(),
        crate::lp_decode::collect_float_inverse_spec(
            vals, valid, dtype, nodata, meta, nan_payloads, ulp_errs, float_signs, i,
        ) == Some(res),
    ensures
        res.len() == vals.len() - i,
    decreases vals.len() - i,
{
    if i < vals.len() {
        let rest = crate::lp_decode::collect_float_inverse_spec(
            vals, valid, dtype, nodata, meta, nan_payloads, ulp_errs, float_signs, i + 1,
        ).unwrap();
        lemma_collect_float_inv_spec_len(
            vals, valid, dtype, nodata, meta, nan_payloads, ulp_errs, float_signs, i + 1, rest,
        );
    }
}

proof fn lemma_merge_float_bg_spec_len(
    acc: Seq<u64>,
    nodata_valid: Seq<bool>,
    valid: Seq<bool>,
    fg_vals: Seq<u64>,
    nan_payloads: Seq<u64>,
    use_pay: bool,
    def_nd: u64,
    bg: u64,
    ni: nat,
    i: int,
    res: Seq<u64>,
)
    requires
        0 <= i <= nodata_valid.len(),
        crate::lp_decode::merge_float_bg_into_spec(
            acc, nodata_valid, valid, fg_vals, nan_payloads, use_pay, def_nd, bg, ni, i,
        ) == Some(res),
    ensures
        res.len() == acc.len() + (nodata_valid.len() - i),
    decreases nodata_valid.len() - i,
{
    reveal(crate::lp_decode::merge_float_bg_into_spec);
    if i < nodata_valid.len() {
        if !nodata_valid[i] {
            if use_pay {
                lemma_merge_float_bg_spec_len(
                    acc.push(nan_payloads[ni as int]), nodata_valid, valid, fg_vals, nan_payloads, use_pay, def_nd, bg, ni + 1, i + 1, res,
                );
            } else {
                lemma_merge_float_bg_spec_len(
                    acc.push(def_nd), nodata_valid, valid, fg_vals, nan_payloads, use_pay, def_nd, bg, ni, i + 1, res,
                );
            }
        } else if !valid[i] {
            lemma_merge_float_bg_spec_len(
                acc.push(bg), nodata_valid, valid, fg_vals, nan_payloads, use_pay, def_nd, bg, ni, i + 1, res,
            );
        } else {
            lemma_merge_float_bg_spec_len(
                acc.push(fg_vals[i]), nodata_valid, valid, fg_vals, nan_payloads, use_pay, def_nd, bg, ni, i + 1, res,
            );
        }
    }
}

// =========================================================================
// Verified Axis-Aligned Box (`ArraySubset`) Partial Decode
// =========================================================================

/// Verified axis-aligned box (`ArraySubset`) partial-decode plan mapping a contiguous ND slice
/// `[box_start[d] .. box_start[d] + box_shape[d])` to its intersecting sub-chunk sub-grid in
/// `O(num_intersecting_tiles * ndim)` time and memory (zero per-element coordinate allocation or sorting).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoxPartialDecodePlan {
    pub(crate) num_elems: usize,
    pub(crate) box_start: Vec<usize>,
    pub(crate) box_shape: Vec<usize>,
    pub(crate) tc_lo: Vec<usize>,
    pub(crate) sub_grid: Vec<usize>,
    pub(crate) tile_ids: Vec<usize>,
    pub(crate) tile_byte_ranges: Vec<(u64, Option<u64>)>,
    pub(crate) tile_clipped_shapes: Vec<Vec<usize>>,
}

impl BoxPartialDecodePlan {
    pub open(crate) spec fn num_elems_spec(&self) -> usize {
        self.num_elems
    }

    pub open(crate) spec fn box_start_spec(&self) -> Seq<usize> {
        self.box_start@
    }

    pub open(crate) spec fn box_shape_spec(&self) -> Seq<usize> {
        self.box_shape@
    }

    pub open(crate) spec fn tc_lo_spec(&self) -> Seq<usize> {
        self.tc_lo@
    }

    pub open(crate) spec fn sub_grid_spec(&self) -> Seq<usize> {
        self.sub_grid@
    }

    pub open(crate) spec fn tile_ids_spec(&self) -> Seq<usize> {
        self.tile_ids@
    }

    pub open(crate) spec fn tile_byte_ranges_spec(&self) -> Seq<(u64, Option<u64>)> {
        self.tile_byte_ranges@
    }

    pub open(crate) spec fn tile_clipped_shapes_spec(&self) -> Seq<Seq<usize>> {
        Seq::new(self.tile_clipped_shapes@.len(), |i: int| self.tile_clipped_shapes@[i]@)
    }

    #[inline]
    pub fn num_elems(&self) -> (res: usize)
        ensures
            res == self.num_elems_spec(),
    {
        self.num_elems
    }

    #[inline]
    pub fn box_start(&self) -> (res: &[usize])
        ensures
            res@ == self.box_start_spec(),
    {
        self.box_start.as_slice()
    }

    #[inline]
    pub fn box_shape(&self) -> (res: &[usize])
        ensures
            res@ == self.box_shape_spec(),
    {
        self.box_shape.as_slice()
    }

    #[inline]
    pub fn tile_ids(&self) -> (res: &[usize])
        ensures
            res@ == self.tile_ids_spec(),
    {
        self.tile_ids.as_slice()
    }

    /// Byte ranges `(start_offset, Option<byte_len>)` for each intersecting sub-chunk in sub-grid order.
    #[inline]
    pub fn tile_byte_ranges(&self) -> (res: &[(u64, Option<u64>)])
        ensures
            res@ == self.tile_byte_ranges_spec(),
    {
        self.tile_byte_ranges.as_slice()
    }

    /// Total compressed payload bytes across all intersecting sub-chunks in this box plan,
    /// or `None` if any range has an open-ended `None` length (single-subchunk prefix directory)
    /// or the sum overflows `u64`.
    pub fn total_bytes(&self) -> (res: Option<u64>)
        ensures
            match (res, opt_range_total_bytes_spec(self.tile_byte_ranges_spec())) {
                (Some(tot), Some(spec_tot)) => spec_tot <= u64::MAX as nat && (tot as nat) == spec_tot,
                (None, None) => true,
                (None, Some(spec_tot)) => spec_tot > u64::MAX as nat,
                (Some(_), None) => false,
            },
    {
        sum_opt_byte_ranges_exec(self.tile_byte_ranges.as_slice())
    }
}

/// Pure spec: unpack the `idx`-th little-endian element of `dtype` from `bytes`.
/// Serves as a clean first-order quantifier trigger (`idx` appears directly without `idx * bw`).
pub open spec fn elem_u64_at_spec(bytes: Seq<u8>, dtype: Dtype, idx: int) -> u64 {
    le_bytes_to_u64_spec(bytes, dtype, idx * (dtype.byte_width_spec() as int))
}

/// Pure spec: geometric well-formedness of a `BoxPartialDecodePlan` relative to `dir`.
#[cfg_attr(verus_only, verifier::opaque)]
pub open spec fn box_plan_geom_wf_spec(plan: BoxPartialDecodePlan, dir: ChunkDirectory) -> bool {
    let shape = dir.shape_spec();
    let csc = dir.clamped_sc_spec();
    let ndim = shape.len();
    let bw = dir.dtype_spec().byte_width_spec();
    dir.plan_spec().wf(ndim)
        && plan.num_elems_spec() <= (isize::MAX as usize) / bw
        && plan.tile_ids_spec().len() <= MAX_PARTIAL_DECODE_REQS
        && plan.box_start_spec().len() == ndim
        && plan.box_shape_spec().len() == ndim
        && plan.tile_clipped_shapes_spec().len() == plan.tile_ids_spec().len()
        && if plan.num_elems_spec() == 0 {
            plan.tile_ids_spec().len() == 0
        } else if ndim == 0 {
            plan.num_elems_spec() == 1
                && plan.tc_lo_spec().len() == 0
                && plan.sub_grid_spec().len() == 0
                && plan.tile_ids_spec().len() == 1
                && plan.tile_clipped_shapes_spec()[0].len() == 0
        } else {
            1 <= ndim <= 15
                && csc.len() == ndim
                && plan.tc_lo_spec().len() == ndim
                && plan.sub_grid_spec().len() == ndim
                && (plan.num_elems_spec() as nat)
                    == crate::order::shape_suffix_prod(plan.box_shape_spec(), 0)
                && crate::order::shape_suffix_prod(shape, 0) * (bw as nat) <= isize::MAX as nat
                && (forall|d: int| #![trigger shape[d]] 0 <= d < ndim ==> (
                    shape[d] >= 1
                    && 1 <= csc[d] <= shape[d]
                    && plan.box_shape_spec()[d] >= 1
                    && (plan.box_start_spec()[d] as nat) + (plan.box_shape_spec()[d] as nat)
                        <= shape[d] as nat
                    && plan.tc_lo_spec()[d] == plan.box_start_spec()[d] / csc[d]
                    && plan.sub_grid_spec()[d] >= 1
                    && (plan.tc_lo_spec()[d] as nat) + (plan.sub_grid_spec()[d] as nat) - 1
                        == (((plan.box_start_spec()[d] as nat)
                            + (plan.box_shape_spec()[d] as nat)
                            - 1) as nat)
                            / (csc[d] as nat)
                ))
                && (plan.tile_ids_spec().len() as nat)
                    == crate::order::shape_suffix_prod(plan.sub_grid_spec(), 0)
                && (forall|slot: int| #![trigger plan.tile_clipped_shapes_spec()[slot]]
                    0 <= slot < plan.tile_ids_spec().len() ==>
                        plan.tile_clipped_shapes_spec()[slot]
                            =~= crate::tile_proof::box_slot_clipped_spec(
                                shape,
                                plan.tc_lo_spec(),
                                plan.sub_grid_spec(),
                                csc,
                                slot as nat,
                            ))
        }
}

/// Pure spec: `plan` is a verified axis-aligned box partial-decode plan for `dir` and `[box_start..+box_shape)`.
#[cfg(verus_only)]
pub open spec fn box_plan_matches_spec(
    plan: BoxPartialDecodePlan,
    dir: ChunkDirectory,
    box_start: Seq<usize>,
    box_shape: Seq<usize>,
) -> bool {
    let shape = dir.shape_spec();
    let grid = dir.grid_dims_spec();
    let csc = dir.clamped_sc_spec();
    let ndim = shape.len();
    plan.box_start_spec() == box_start
        && plan.box_shape_spec() == box_shape
        && (plan.num_elems_spec() as nat) == crate::order::shape_suffix_prod(box_shape, 0)
        && plan.tile_byte_ranges_spec().len() == plan.tile_ids_spec().len()
        && (forall|d: int| 0 <= d < ndim ==>
            (#[trigger] box_start[d] as nat) + (box_shape[d] as nat) <= shape[d] as nat)
        && (plan.num_elems_spec() > 0 ==> dir.num_elems_spec() > 0)
        && box_plan_geom_wf_spec(plan, dir)
        && (forall|slot: int| #![trigger plan.tile_ids_spec()[slot]]
            0 <= slot < plan.tile_ids_spec().len() ==> (
                plan.tile_ids_spec()[slot] < dir.sc_lens_spec().len()
                && plan.tile_byte_ranges_spec()[slot]
                    == dir_tile_byte_range_spec(dir.to_spec(), plan.tile_ids_spec()[slot] as nat)
                && plan.tile_clipped_shapes_spec()[slot]
                    =~= crate::tile_proof::grid_tile_clipped_spec(
                        shape, grid, csc, plan.tile_ids_spec()[slot] as nat,
                    )
                && (ndim >= 1 ==>
                    plan.tile_ids_spec()[slot] as nat == crate::order::dot_from(
                        Seq::new(ndim, |d: int|
                            (plan.tc_lo_spec()[d] as nat)
                                + crate::order::coord_at(slot as nat, plan.sub_grid_spec(), d)
                        ),
                        Seq::new(ndim, |d: int| crate::order::shape_suffix_prod(grid, d + 1)),
                        0,
                    ))
            ))
}

fn clone_usize_slice_dec(s: &[usize]) -> (v: Vec<usize>)
    ensures
        v@ == s@,
{
    let n = s.len();
    let mut v: Vec<usize> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == s@.len(),
            v@ =~= s@.subrange(0, i as int),
        decreases n - i,
    {
        v.push(s[i]);
        i += 1;
    }
    proof {
        assert(s@.subrange(0, n as int) =~= s@);
    }
    v
}

proof fn lemma_box_sub_grid_bounds(b0: nat, bl: nat, s: nat, f: nat)
    requires
        bl >= 1,
        s >= 1,
        b0 + bl <= f,
    ensures
        ({
            let lo = b0 / s;
            let be1 = (b0 + bl - 1) as nat;
            let hi = be1 / s;
            lo <= hi
            && hi <= ((f - 1) as nat) / s
            && hi - lo + 1 <= bl
        }),
{
    let lo = b0 / s;
    let r0 = b0 % s;
    let be1 = (b0 + bl - 1) as nat;
    let hi = be1 / s;
    let r1 = be1 % s;
    let fm1 = (f - 1) as nat;
    let gmax = fm1 / s;
    let rf = fm1 % s;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(b0 as int, s as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(be1 as int, s as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(fm1 as int, s as int);
    assert(lo <= hi && hi <= gmax) by (nonlinear_arith)
        requires
            b0 <= be1,
            be1 <= fm1,
            s >= 1,
            b0 as int == (s as int) * (lo as int) + (r0 as int),
            0 <= r0 < s,
            be1 as int == (s as int) * (hi as int) + (r1 as int),
            0 <= r1 < s,
            fm1 as int == (s as int) * (gmax as int) + (rf as int),
            0 <= rf < s;
    assert(((bl - 1) as int) * ((s - 1) as int) >= 0) by (nonlinear_arith)
        requires bl >= 1, s >= 1;
    assert(be1 < s * (lo + bl)) by (nonlinear_arith)
        requires
            be1 == b0 + bl - 1,
            b0 as int == (s as int) * (lo as int) + (r0 as int),
            0 <= r0 < s,
            ((bl - 1) as int) * ((s - 1) as int) >= 0;
    assert(hi < lo + bl) by (nonlinear_arith)
        requires
            be1 < s * (lo + bl),
            be1 as int == (s as int) * (hi as int) + (r1 as int),
            r1 >= 0,
            s >= 1;
}

/// Plan a verified sub-chunk partial decode for an axis-aligned box `[box_start[d] .. box_start[d] + box_shape[d])`
/// in `O(num_intersecting_tiles * ndim)` time and memory (zero per-element coordinate allocation or sorting).
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(60))]
pub fn plan_box_partial_decode(
    dir: &ChunkDirectory,
    box_start: &[usize],
    box_shape: &[usize],
) -> (res: Result<BoxPartialDecodePlan, LpcodecError>)
    ensures
        match res {
            Ok(plan) => {
                plan.num_elems_spec() <= MAX_PARTIAL_DECODE_REQS
                && plan.tile_ids_spec().len() <= MAX_PARTIAL_DECODE_REQS
                && plan.tile_byte_ranges_spec().len() == plan.tile_ids_spec().len()
                && plan.tile_clipped_shapes_spec().len() == plan.tile_ids_spec().len()
                && plan.box_start_spec() == box_start@
                && plan.box_shape_spec() == box_shape@
                && (forall|slot: int| #![trigger plan.tile_ids_spec()[slot]]
                    0 <= slot < plan.tile_ids_spec().len() ==> (
                        plan.tile_ids_spec()[slot] < dir.sc_lens_spec().len()
                        && plan.tile_clipped_shapes_spec()[slot].len() == dir.shape_spec().len()
                    ))
                && box_plan_geom_wf_spec(plan, *dir)
                && ((dir.wf_spec()
                    && dir.shape_spec().len() <= 15
                    && (dir.num_elems_spec() as nat) * (dir.dtype_spec().byte_width_spec() as nat)
                        <= isize::MAX as nat)
                    ==> box_plan_matches_spec(plan, *dir, box_start@, box_shape@))
            }
            Err(_) => {
                !dir.wf_spec()
                || dir.shape_spec().len() > 15
                || (dir.num_elems_spec() as nat) * (dir.dtype_spec().byte_width_spec() as nat)
                    > isize::MAX as nat
                || box_start@.len() != dir.shape_spec().len()
                || box_shape@.len() != dir.shape_spec().len()
                || crate::order::shape_suffix_prod(box_shape@, 0) > MAX_PARTIAL_DECODE_REQS as nat
                || (crate::order::shape_suffix_prod(box_shape@, 0) > 0 && dir.num_elems_spec() == 0)
                || (exists|d: int|
                    0 <= d < dir.shape_spec().len()
                    && (#[trigger] box_start@[d] as nat) + (box_shape@[d] as nat)
                        > dir.shape_spec()[d] as nat)
            }
        },
{
    proof { reveal(box_plan_geom_wf_spec); }
    let ndim = dir.shape.len();
    let bw = dir.dtype.byte_width();
    if ndim > 15 || dir.sc_shape.len() != ndim {
        return Err(LpcodecError::InvalidHeader("chunk directory shape invalid"));
    }
    dir.plan.validate(ndim)?;
    if box_start.len() != ndim {
        return Err(LpcodecError::ShapeMismatch {
            expected: ndim,
            actual: box_start.len(),
        });
    }
    if box_shape.len() != ndim {
        return Err(LpcodecError::ShapeMismatch {
            expected: ndim,
            actual: box_shape.len(),
        });
    }

    let mut bd: usize = 0;
    while bd < ndim
        invariant
            0 <= bd <= ndim,
            ndim == dir.shape@.len(),
            box_start@.len() == ndim,
            box_shape@.len() == ndim,
            forall|d: int| 0 <= d < bd ==>
                (#[trigger] box_start@[d] as nat) + (box_shape@[d] as nat)
                    <= dir.shape@[d] as nat,
        decreases ndim - bd,
    {
        let fd = dir.shape[bd];
        let b0 = box_start[bd];
        let bl = box_shape[bd];
        if bl > fd || b0 > fd - bl {
            proof {
                assert(0 <= bd < dir.shape_spec().len()
                    && (box_start@[bd as int] as nat) + (box_shape@[bd as int] as nat)
                        > dir.shape_spec()[bd as int] as nat);
            }
            return Err(LpcodecError::InvalidConfig("box slice exceeds chunk shape"));
        }
        bd += 1;
    }

    let num_elems = match shape_product_checked(box_shape) {
        Ok(n) => {
            proof {
                crate::order::lemma_shape_prod_eq_suffix_prod(box_shape@);
            }
            n
        }
        Err(e) => {
            proof {
                crate::order::lemma_shape_prod_eq_suffix_prod(box_shape@);
                assert(MAX_PARTIAL_DECODE_REQS <= usize::MAX);
            }
            return Err(e);
        }
    };
    if num_elems > MAX_PARTIAL_DECODE_REQS {
        return Err(LpcodecError::InvalidConfig(
            "box partial decode element count exceeds layout limit",
        ));
    }
    proof {
        assert(MAX_PARTIAL_DECODE_REQS <= (isize::MAX as usize) / bw) by (nonlinear_arith)
            requires MAX_PARTIAL_DECODE_REQS == (isize::MAX as usize) / 24, 1 <= bw <= 8;
    }

    if num_elems == 0 {
        let bs_v = clone_usize_slice_dec(box_start);
        let bsh_v = clone_usize_slice_dec(box_shape);
        return Ok(BoxPartialDecodePlan {
            num_elems: 0,
            box_start: bs_v,
            box_shape: bsh_v,
            tc_lo: Vec::new(),
            sub_grid: Vec::new(),
            tile_ids: Vec::new(),
            tile_byte_ranges: Vec::new(),
            tile_clipped_shapes: Vec::new(),
        });
    }

    if dir.num_elems == 0 || dir.sc_lens.len() == 0 {
        return Err(LpcodecError::InvalidConfig("cannot slice empty chunk"));
    }
    if dir.num_elems > (isize::MAX as usize) / bw {
        proof {
            assert((dir.num_elems as nat) * (bw as nat) > isize::MAX as nat) by (nonlinear_arith)
                requires 1 <= bw <= 8, dir.num_elems > (isize::MAX as usize) / bw;
        }
        return Err(LpcodecError::InvalidHeader("chunk exceeds isize::MAX bytes"));
    }
    if dir.grid_dims.len() != ndim
        || dir.clamped_sc.len() != ndim
        || dir.sc_prefix_sums.len() != dir.sc_lens.len()
    {
        proof {
            reveal(ChunkDirectory::sc_prefix_sums_wf_spec);
        }
        return Err(LpcodecError::InvalidHeader("chunk directory grid mismatch"));
    }
    let full_prod = match shape_product_checked(dir.shape.as_slice()) {
        Ok(p) => p,
        Err(_) => {
            return Err(LpcodecError::InvalidHeader("chunk shape product overflow"));
        }
    };
    if full_prod != dir.num_elems {
        return Err(LpcodecError::InvalidHeader("chunk num_elems mismatch"));
    }
    proof {
        crate::order::lemma_shape_prod_eq_suffix_prod(dir.shape@);
        assert(crate::order::shape_suffix_prod(dir.shape@, 0) * (bw as nat) <= isize::MAX as nat)
            by (nonlinear_arith)
            requires
                crate::order::shape_suffix_prod(dir.shape@, 0) == dir.num_elems as nat,
                dir.num_elems <= (isize::MAX as usize) / bw,
                1 <= bw <= 8;
    }

    let num_tiles = dir.sc_lens.len();
    if ndim == 0 {
        if num_tiles != 1 {
            proof {
                if dir.wf_spec() {
                    assert(grid_tile_count_spec(dir.shape@, dir.sc_shape@, 0) == 1nat);
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidHeader("0D chunk must have 1 subchunk"));
        }
        let single_sentinel = dir.sc_lens[0] == 0;
        if !single_sentinel && dir.sc_prefix_sums[0] > usize::MAX - dir.data_offset {
            proof {
                reveal(ChunkDirectory::sc_prefix_sums_wf_spec);
                if dir.wf_spec() {
                    let _ = dir.sc_prefix_sums_spec()[0];
                    lemma_prefix_sum_monotone(dir.sc_lens@, 0, 1);
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidHeader("subchunk byte offset overflow"));
        }
        let br0 = if single_sentinel {
            (dir.data_offset as u64, None)
        } else {
            let s0: usize = dir.data_offset + dir.sc_prefix_sums[0];
            (s0 as u64, Some(dir.sc_lens[0] as u64))
        };
        let mut tids: Vec<usize> = Vec::with_capacity(1);
        tids.push(0usize);
        let mut tbrs: Vec<(u64, Option<u64>)> = Vec::with_capacity(1);
        tbrs.push(br0);
        let mut tclips: Vec<Vec<usize>> = Vec::with_capacity(1);
        tclips.push(Vec::new());
        proof {
            if dir.wf_spec() && !single_sentinel {
                reveal(ChunkDirectory::sc_prefix_sums_wf_spec);
                let _ = dir.sc_prefix_sums_spec()[0];
                assert(seq_usize_prefix_sum(dir.sc_lens@, 0) == 0nat);
            }
            assert(tids@[0] == 0usize);
            assert(tclips@[0]@.len() == 0);
            if dir.wf_spec() {
                assert(tbrs@[0] == dir_tile_byte_range_spec(dir.to_spec(), 0nat));
                assert(tclips@[0]@ =~= crate::tile_proof::grid_tile_clipped_spec(
                    dir.shape@, dir.grid_dims@, dir.clamped_sc@, 0nat,
                ));
            }
        }
        let plan = BoxPartialDecodePlan {
            num_elems: 1,
            box_start: Vec::new(),
            box_shape: Vec::new(),
            tc_lo: Vec::new(),
            sub_grid: Vec::new(),
            tile_ids: tids,
            tile_byte_ranges: tbrs,
            tile_clipped_shapes: tclips,
        };
        proof {
            assert(MAX_PARTIAL_DECODE_REQS >= 1);
            assert(plan.box_start@ =~= box_start@);
            assert(plan.box_shape@ =~= box_shape@);
            assert(plan.tile_clipped_shapes_spec()[0] =~= plan.tile_clipped_shapes@[0]@);
            assert forall|slot: int| #![trigger plan.tile_ids_spec()[slot]]
                0 <= slot < plan.tile_ids_spec().len()
            implies (
                plan.tile_ids_spec()[slot] < dir.sc_lens_spec().len()
                && plan.tile_clipped_shapes_spec()[slot].len() == dir.shape_spec().len()
                && (dir.wf_spec() ==> (
                    plan.tile_byte_ranges_spec()[slot]
                        == dir_tile_byte_range_spec(dir.to_spec(), plan.tile_ids_spec()[slot] as nat)
                    && plan.tile_clipped_shapes_spec()[slot]
                        =~= crate::tile_proof::grid_tile_clipped_spec(
                            dir.shape_spec(),
                            dir.grid_dims_spec(),
                            dir.clamped_sc_spec(),
                            plan.tile_ids_spec()[slot] as nat,
                        )
                ))
            ) by {
                assert(slot == 0);
            };
        }
        return Ok(plan);
    }

    proof {
        lemma_shape_prod_nonzero_all_pos(box_shape@, ndim as int);
    }
    let mut tc_lo: Vec<usize> = Vec::with_capacity(ndim);
    let mut sub_grid: Vec<usize> = Vec::with_capacity(ndim);
    let mut di: usize = 0;
    while di < ndim
        invariant
            0 <= di <= ndim,
            1 <= ndim <= 15,
            ndim == dir.shape@.len(),
            dir.grid_dims@.len() == ndim,
            dir.clamped_sc@.len() == ndim,
            box_start@.len() == ndim,
            box_shape@.len() == ndim,
            tc_lo@.len() == di,
            sub_grid@.len() == di,
            forall|d: int| 0 <= d < ndim ==> #[trigger] box_shape@[d] >= 1,
            forall|d: int| 0 <= d < ndim ==>
                (#[trigger] box_start@[d] as nat) + (box_shape@[d] as nat) <= dir.shape@[d] as nat,
            forall|d: int| #![trigger dir.shape@[d]] 0 <= d < di ==> (
                dir.shape@[d] >= 1
                && 1 <= dir.clamped_sc@[d] <= dir.shape@[d]
                && dir.grid_dims@[d] >= 1
                && tc_lo@[d] == box_start@[d] / dir.clamped_sc@[d]
                && 1 <= sub_grid@[d] <= box_shape@[d]
                && (tc_lo@[d] as nat) + (sub_grid@[d] as nat) <= dir.grid_dims@[d] as nat
                && (tc_lo@[d] as nat) + (sub_grid@[d] as nat) - 1
                    == (((box_start@[d] as nat) + (box_shape@[d] as nat) - 1) as nat)
                        / (dir.clamped_sc@[d] as nat)
            ),
        decreases ndim - di,
    {
        let fd = dir.shape[di];
        let sd = dir.clamped_sc[di];
        let gd = dir.grid_dims[di];
        let b0 = box_start[di];
        let bl = box_shape[di];
        if fd == 0 || sd == 0 || sd > fd || gd == 0 {
            proof {
                if dir.wf_spec() {
                    let _ = dir.shape@[di as int];
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidHeader("invalid chunk directory axis"));
        }
        proof {
            assert(bl >= 1);
            assert((b0 as nat) + (bl as nat) <= fd as nat);
            lemma_box_sub_grid_bounds(b0 as nat, bl as nat, sd as nat, fd as nat);
        }
        let be1: usize = b0 + (bl - 1);
        let lo_d: usize = b0 / sd;
        let hi_d: usize = be1 / sd;
        if hi_d >= gd {
            proof {
                if dir.wf_spec() {
                    let _ = dir.shape@[di as int];
                    assert(gd as nat == ((fd - 1) as nat) / (sd as nat) + 1);
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidHeader("box tile index exceeds grid_dims"));
        }
        let sg_d: usize = hi_d - lo_d + 1;
        let ghost pre_lo = tc_lo@;
        let ghost pre_sg = sub_grid@;
        tc_lo.push(lo_d);
        sub_grid.push(sg_d);
        di += 1;
        proof {
            assert forall|d: int| #![trigger dir.shape@[d]] 0 <= d < di implies (
                dir.shape@[d] >= 1
                && 1 <= dir.clamped_sc@[d] <= dir.shape@[d]
                && dir.grid_dims@[d] >= 1
                && tc_lo@[d] == box_start@[d] / dir.clamped_sc@[d]
                && 1 <= sub_grid@[d] <= box_shape@[d]
                && (tc_lo@[d] as nat) + (sub_grid@[d] as nat) <= dir.grid_dims@[d] as nat
                && (tc_lo@[d] as nat) + (sub_grid@[d] as nat) - 1
                    == (((box_start@[d] as nat) + (box_shape@[d] as nat) - 1) as nat)
                        / (dir.clamped_sc@[d] as nat)
            ) by {
                if d < (di as int) - 1 {
                    let _ = dir.shape@[d];
                    assert(tc_lo@[d] == pre_lo[d] && sub_grid@[d] == pre_sg[d]);
                }
            };
        }
    }

    let grid_strides = match compute_strides_checked(dir.grid_dims.as_slice()) {
        Some(s) => s,
        None => {
            proof {
                assert(!dir.wf_spec());
            }
            return Err(LpcodecError::InvalidHeader("grid strides overflow"));
        }
    };
    proof {
        assert forall|d: int| 0 <= d < ndim implies sub_grid@[d] <= box_shape@[d] by {
            let _ = dir.shape@[d];
        };
        crate::order::lemma_suffix_prod_mono_pointwise(sub_grid@, box_shape@, 0);
        crate::order::lemma_shape_prod_eq_suffix_prod(sub_grid@);
        assert forall|d: int| 0 <= d < ndim implies #[trigger] sub_grid@[d] >= 1 by {
            let _ = dir.shape@[d];
        };
        crate::order::lemma_suffix_prod_pos(sub_grid@, 0);
    }
    let num_sub_tiles = shape_product_checked(sub_grid.as_slice()).unwrap();
    let sub_strides = compute_strides_checked(sub_grid.as_slice()).unwrap();

    let mut tile_ids: Vec<usize> = Vec::with_capacity(num_sub_tiles);
    let mut tile_byte_ranges: Vec<(u64, Option<u64>)> = Vec::with_capacity(num_sub_tiles);
    let mut tile_clipped_shapes: Vec<Vec<usize>> = Vec::with_capacity(num_sub_tiles);
    let single_sentinel = num_tiles == 1 && dir.sc_lens[0] == 0;
    let ghost gstrides_nat = Seq::new(ndim as nat, |d: int| grid_strides@[d] as nat);

    let mut slot: usize = 0;
    while slot < num_sub_tiles
        invariant
            0 <= slot <= num_sub_tiles,
            1 <= num_sub_tiles <= num_elems,
            num_elems <= MAX_PARTIAL_DECODE_REQS,
            1 <= ndim <= 15,
            ndim == dir.shape@.len(),
            dir.num_elems > 0,
            dir.sc_shape@.len() == ndim,
            dir.grid_dims@.len() == ndim,
            dir.clamped_sc@.len() == ndim,
            box_start@.len() == ndim,
            box_shape@.len() == ndim,
            tc_lo@.len() == ndim,
            sub_grid@.len() == ndim,
            sub_strides@.len() == ndim,
            grid_strides@.len() == ndim,
            num_tiles == dir.sc_lens@.len(),
            dir.sc_prefix_sums@.len() == num_tiles,
            num_tiles >= 1,
            single_sentinel == (num_tiles == 1 && dir.sc_lens@[0] == 0),
            num_sub_tiles as nat == crate::order::shape_suffix_prod(sub_grid@, 0),
            gstrides_nat == Seq::new(ndim as nat, |d: int| grid_strides@[d] as nat),
            tile_ids@.len() == slot,
            tile_byte_ranges@.len() == slot,
            tile_clipped_shapes@.len() == slot,
            forall|d: int| #![trigger dir.shape@[d]] 0 <= d < ndim ==> (
                dir.shape@[d] >= 1
                && 1 <= dir.clamped_sc@[d] <= dir.shape@[d]
                && dir.grid_dims@[d] >= 1
                && box_shape@[d] >= 1
                && (box_start@[d] as nat) + (box_shape@[d] as nat) <= dir.shape@[d] as nat
                && tc_lo@[d] == box_start@[d] / dir.clamped_sc@[d]
                && 1 <= sub_grid@[d] <= box_shape@[d]
                && (tc_lo@[d] as nat) + (sub_grid@[d] as nat) <= dir.grid_dims@[d] as nat
                && (tc_lo@[d] as nat) + (sub_grid@[d] as nat) - 1
                    == (((box_start@[d] as nat) + (box_shape@[d] as nat) - 1) as nat)
                        / (dir.clamped_sc@[d] as nat)
            ),
            forall|d: int| 0 <= d < ndim ==>
                #[trigger] sub_strides@[d] as nat == crate::order::shape_suffix_prod(sub_grid@, d + 1),
            forall|d: int| 0 <= d < ndim ==>
                #[trigger] grid_strides@[d] as nat == crate::order::shape_suffix_prod(dir.grid_dims@, d + 1),
            forall|s: int| #![trigger tile_ids@[s]] 0 <= s < slot ==> (
                tile_ids@[s] < num_tiles
                && tile_clipped_shapes@[s]@.len() == ndim
                && tile_clipped_shapes@[s]@ =~= crate::tile_proof::box_slot_clipped_spec(
                    dir.shape@, tc_lo@, sub_grid@, dir.clamped_sc@, s as nat,
                )
                && tile_ids@[s] as nat == crate::order::dot_from(
                    Seq::new(ndim as nat, |d: int|
                        (tc_lo@[d] as nat) + crate::order::coord_at(s as nat, sub_grid@, d)
                    ),
                    Seq::new(ndim as nat, |d: int| crate::order::shape_suffix_prod(dir.grid_dims@, d + 1)),
                    0,
                )
                && (dir.wf_spec() ==> (
                    tile_byte_ranges@[s] == dir_tile_byte_range_spec(dir.to_spec(), tile_ids@[s] as nat)
                    && tile_clipped_shapes@[s]@ =~= crate::tile_proof::grid_tile_clipped_spec(
                        dir.shape@, dir.grid_dims@, dir.clamped_sc@, tile_ids@[s] as nat,
                    )
                ))
            ),
        decreases num_sub_tiles - slot,
    {
        let mut tid: usize = 0;
        let mut clip_vec: Vec<usize> = Vec::with_capacity(ndim);
        proof {
            crate::order::lemma_dot_from_zeros(ndim as nat, gstrides_nat, 0);
            assert(Seq::new(ndim as nat, |i: int|
                if i < 0 { (tc_lo@[i] as nat) + crate::order::coord_at(slot as nat, sub_grid@, i) } else { 0nat }
            ) =~= Seq::new(ndim as nat, |_i: int| 0nat));
        }
        let mut d: usize = 0;
        while d < ndim
            invariant
                0 <= d <= ndim,
                1 <= ndim <= 15,
                ndim == dir.shape@.len(),
                dir.num_elems > 0,
                num_tiles == dir.sc_lens@.len(),
                dir.grid_dims@.len() == ndim,
                dir.clamped_sc@.len() == ndim,
                box_start@.len() == ndim,
                box_shape@.len() == ndim,
                tc_lo@.len() == ndim,
                sub_grid@.len() == ndim,
                sub_strides@.len() == ndim,
                grid_strides@.len() == ndim,
                gstrides_nat == Seq::new(ndim as nat, |i: int| grid_strides@[i] as nat),
                clip_vec@.len() == d,
                forall|i: int| #![trigger dir.shape@[i]] 0 <= i < ndim ==> (
                    dir.shape@[i] >= 1
                    && 1 <= dir.clamped_sc@[i] <= dir.shape@[i]
                    && dir.grid_dims@[i] >= 1
                    && 1 <= sub_grid@[i]
                    && (tc_lo@[i] as nat) + (sub_grid@[i] as nat) <= dir.grid_dims@[i] as nat
                    && (tc_lo@[i] as nat) + (sub_grid@[i] as nat) - 1
                        == (((box_start@[i] as nat) + (box_shape@[i] as nat) - 1) as nat)
                            / (dir.clamped_sc@[i] as nat)
                    && (box_start@[i] as nat) + (box_shape@[i] as nat) <= dir.shape@[i] as nat
                    && box_shape@[i] >= 1
                ),
                forall|i: int| 0 <= i < ndim ==>
                    #[trigger] sub_strides@[i] as nat == crate::order::shape_suffix_prod(sub_grid@, i + 1),
                forall|i: int| 0 <= i < ndim ==>
                    #[trigger] grid_strides@[i] as nat == crate::order::shape_suffix_prod(dir.grid_dims@, i + 1),
                tid as nat == crate::order::dot_from(
                    Seq::new(ndim as nat, |i: int|
                        if i < d {
                            (tc_lo@[i] as nat) + crate::order::coord_at(slot as nat, sub_grid@, i)
                        } else {
                            0nat
                        }
                    ),
                    gstrides_nat,
                    0,
                ),
                forall|i: int| 0 <= i < d ==>
                    #[trigger] clip_vec@[i] == crate::tile_proof::box_slot_clipped_spec(
                        dir.shape@, tc_lo@, sub_grid@, dir.clamped_sc@, slot as nat,
                    )[i],
            decreases ndim - d,
        {
            let _ = dir.shape[d];
            let ss = sub_strides[d];
            let sg = sub_grid[d];
            let lo_d = tc_lo[d];
            let fd = dir.shape[d];
            let sd = dir.clamped_sc[d];
            let gs = grid_strides[d];
            proof {
                assert forall|i: int| 0 <= i < ndim implies #[trigger] sub_grid@[i] >= 1 by {
                    let _ = dir.shape@[i];
                };
                crate::order::lemma_suffix_prod_pos(sub_grid@, (d + 1) as int);
                assert(ss >= 1);
            }
            let sub_c: usize = (slot / ss) % sg;
            let tc_d: usize = lo_d + sub_c;
            proof {
                let be1: nat = ((box_start@[d as int] as nat) + (box_shape@[d as int] as nat) - 1) as nat;
                let hi_d: nat = be1 / (sd as nat);
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(be1 as int, sd as int);
                assert(sub_c as nat == crate::order::coord_at(slot as nat, sub_grid@, d as int));
                assert((tc_d as nat) <= hi_d
                    && (tc_d as nat) * (sd as nat) <= hi_d * (sd as nat)
                    && hi_d * (sd as nat) <= be1
                    && be1 < fd as nat)
                    by (nonlinear_arith)
                    requires
                        tc_d == lo_d + sub_c,
                        sub_c < sg,
                        (lo_d as nat) + (sg as nat) - 1 == hi_d,
                        be1 as int == (sd as int) * (hi_d as int) + ((be1 % (sd as nat)) as int),
                        0 <= (be1 % (sd as nat)) < sd as nat,
                        be1 == (box_start@[d as int] as nat) + (box_shape@[d as int] as nat) - 1,
                        (box_start@[d as int] as nat) + (box_shape@[d as int] as nat) <= fd as nat,
                        box_shape@[d as int] >= 1,
                        sd >= 1;
            }
            let orig_d: usize = tc_d * sd;
            let rem_d: usize = fd - orig_d;
            let cl_d: usize = if rem_d < sd { rem_d } else { sd };

            let ghost pre_tc = Seq::new(ndim as nat, |i: int|
                if i < d {
                    (tc_lo@[i] as nat) + crate::order::coord_at(slot as nat, sub_grid@, i)
                } else {
                    0nat
                }
            );
            let ghost post_tc = Seq::new(ndim as nat, |i: int|
                if i < d + 1 {
                    (tc_lo@[i] as nat) + crate::order::coord_at(slot as nat, sub_grid@, i)
                } else {
                    0nat
                }
            );
            proof {
                assert(post_tc =~= pre_tc.update(d as int, tc_d as nat));
                crate::order::lemma_dot_from_update(pre_tc, gstrides_nat, 0, d as int, tc_d as nat);
                assert(pre_tc[d as int] == 0nat);
                assert(0nat * gstrides_nat[d as int] == 0nat) by (nonlinear_arith);
                if dir.wf_spec() {
                    assert forall|i: int| 0 <= i < ndim implies
                        #[trigger] dir.grid_dims@[i] >= 1 && post_tc[i] < dir.grid_dims@[i]
                    by {
                        let _ = dir.shape@[i];
                        if i < d + 1 {
                            assert(crate::order::coord_at(slot as nat, sub_grid@, i) < sub_grid@[i] as nat) by {
                                crate::order::lemma_suffix_prod_pos(sub_grid@, i + 1);
                            };
                        }
                    };
                    assert(gstrides_nat =~= Seq::new(dir.grid_dims@.len(), |i: int| crate::order::shape_suffix_prod(dir.grid_dims@, i + 1)));
                    crate::order::lemma_mixed_radix_decode(post_tc, dir.grid_dims@, 0);
                    assert((tid as nat) + (tc_d as nat) * (gs as nat) < num_tiles as nat);
                }
            }
            if gs > 0 && tc_d > usize::MAX / gs {
                proof {
                    if dir.wf_spec() {
                        assert((tc_d as nat) * (gs as nat) > usize::MAX as nat)
                            by (nonlinear_arith)
                            requires gs >= 1, tc_d > usize::MAX / gs;
                        assert(false);
                    }
                }
                return Err(LpcodecError::InvalidHeader("tile index overflow"));
            }
            proof {
                if gs > 0 {
                    assert(tc_d * gs <= usize::MAX) by (nonlinear_arith)
                        requires gs >= 1, tc_d <= usize::MAX / gs;
                }
            }
            let term: usize = tc_d * gs;
            if term > usize::MAX - tid {
                proof {
                    assert(!dir.wf_spec());
                }
                return Err(LpcodecError::InvalidHeader("tile index overflow"));
            }
            tid = tid + term;
            let ghost pre_clip = clip_vec@;
            clip_vec.push(cl_d);
            d += 1;
            proof {
                assert forall|i: int| 0 <= i < d implies
                    #[trigger] clip_vec@[i] == crate::tile_proof::box_slot_clipped_spec(
                        dir.shape@, tc_lo@, sub_grid@, dir.clamped_sc@, slot as nat,
                    )[i]
                by {
                    if i < (d as int) - 1 {
                        assert(clip_vec@[i] == pre_clip[i]);
                    }
                };
            }
        }

        let ghost full_tc = Seq::new(ndim as nat, |i: int|
            (tc_lo@[i] as nat) + crate::order::coord_at(slot as nat, sub_grid@, i)
        );
        proof {
            assert(Seq::new(ndim as nat, |i: int|
                if i < ndim { (tc_lo@[i] as nat) + crate::order::coord_at(slot as nat, sub_grid@, i) } else { 0nat }
            ) =~= full_tc);
            assert(gstrides_nat =~= Seq::new(ndim as nat, |i: int| crate::order::shape_suffix_prod(dir.grid_dims@, i + 1)));
            assert forall|k: int| 0 <= k < ndim implies #[trigger] sub_grid@[k] >= 1 by {
                let _ = dir.shape@[k];
            };
            assert forall|i: int| 0 <= i < ndim implies
                #[trigger] dir.grid_dims@[i] >= 1 && full_tc[i] < dir.grid_dims@[i]
            by {
                let _ = dir.shape@[i];
                crate::order::lemma_suffix_prod_pos(sub_grid@, i + 1);
            };
            crate::order::lemma_mixed_radix_decode(full_tc, dir.grid_dims@, 0);
        }
        if tid >= num_tiles {
            proof {
                assert(!dir.wf_spec());
            }
            return Err(LpcodecError::InvalidHeader("tile index out of directory bounds"));
        }

        let ps = dir.sc_prefix_sums[tid];
        if !single_sentinel && ps > usize::MAX - dir.data_offset {
            proof {
                reveal(ChunkDirectory::sc_prefix_sums_wf_spec);
                if dir.wf_spec() {
                    let _ = dir.sc_prefix_sums_spec()[tid as int];
                    lemma_prefix_sum_monotone(dir.sc_lens@, tid as int, num_tiles as int);
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidHeader("subchunk byte offset overflow"));
        }
        let br = if single_sentinel {
            (dir.data_offset as u64, None)
        } else {
            let start_usize: usize = dir.data_offset + ps;
            (start_usize as u64, Some(dir.sc_lens[tid] as u64))
        };

        let ghost pre_ids = tile_ids@;
        let ghost pre_brs = tile_byte_ranges@;
        let ghost pre_clips = tile_clipped_shapes@;
        let ghost cur_slot = slot as int;
        tile_ids.push(tid);
        tile_byte_ranges.push(br);
        tile_clipped_shapes.push(clip_vec);
        slot += 1;
        proof {
            if dir.wf_spec() && !single_sentinel {
                reveal(ChunkDirectory::sc_prefix_sums_wf_spec);
                let _ = dir.sc_prefix_sums_spec()[tid as int];
                assert(((dir.data_offset + ps) as u64)
                    == (((dir.data_offset as nat) + seq_usize_prefix_sum(dir.sc_lens@, tid as int)) as u64));
            }
            if dir.wf_spec() {
                assert forall|i: int| 0 <= i < ndim implies
                    crate::order::coord_at(tid as nat, dir.grid_dims@, i) == full_tc[i]
                by {};
                assert(tile_clipped_shapes@[cur_slot]@ =~= crate::tile_proof::grid_tile_clipped_spec(
                    dir.shape@, dir.grid_dims@, dir.clamped_sc@, tid as nat,
                ));
            }
            assert forall|s: int| #![trigger tile_ids@[s]] 0 <= s < slot implies (
                tile_ids@[s] < num_tiles
                && tile_clipped_shapes@[s]@.len() == ndim
                && tile_clipped_shapes@[s]@ =~= crate::tile_proof::box_slot_clipped_spec(
                    dir.shape@, tc_lo@, sub_grid@, dir.clamped_sc@, s as nat,
                )
                && tile_ids@[s] as nat == crate::order::dot_from(
                    Seq::new(ndim as nat, |d: int|
                        (tc_lo@[d] as nat) + crate::order::coord_at(s as nat, sub_grid@, d)
                    ),
                    Seq::new(ndim as nat, |d: int| crate::order::shape_suffix_prod(dir.grid_dims@, d + 1)),
                    0,
                )
                && (dir.wf_spec() ==> (
                    tile_byte_ranges@[s] == dir_tile_byte_range_spec(dir.to_spec(), tile_ids@[s] as nat)
                    && tile_clipped_shapes@[s]@ =~= crate::tile_proof::grid_tile_clipped_spec(
                        dir.shape@, dir.grid_dims@, dir.clamped_sc@, tile_ids@[s] as nat,
                    )
                ))
            ) by {
                if s < cur_slot {
                    let _ = pre_ids[s];
                    assert(tile_ids@[s] == pre_ids[s]);
                    assert(tile_byte_ranges@[s] == pre_brs[s]);
                    assert(tile_clipped_shapes@[s] == pre_clips[s]);
                }
            };
        }
    }

    let bs_v = clone_usize_slice_dec(box_start);
    let bsh_v = clone_usize_slice_dec(box_shape);
    let plan = BoxPartialDecodePlan {
        num_elems,
        box_start: bs_v,
        box_shape: bsh_v,
        tc_lo,
        sub_grid,
        tile_ids,
        tile_byte_ranges,
        tile_clipped_shapes,
    };
    proof {
        assert forall|slot: int| #![trigger plan.tile_clipped_shapes_spec()[slot]]
            0 <= slot < plan.tile_ids_spec().len()
        implies plan.tile_clipped_shapes_spec()[slot] =~= crate::tile_proof::box_slot_clipped_spec(
            dir.shape_spec(), plan.tc_lo_spec(), plan.sub_grid_spec(), dir.clamped_sc_spec(), slot as nat,
        ) by {
            let _ = plan.tile_ids@[slot];
            assert(plan.tile_clipped_shapes_spec()[slot] =~= plan.tile_clipped_shapes@[slot]@);
        };
        assert forall|slot: int| #![trigger plan.tile_ids_spec()[slot]]
            0 <= slot < plan.tile_ids_spec().len()
        implies (
            plan.tile_ids_spec()[slot] < dir.sc_lens_spec().len()
            && plan.tile_clipped_shapes_spec()[slot].len() == dir.shape_spec().len()
        ) by {
            let _ = plan.tile_ids@[slot];
        };
        if dir.wf_spec() {
            assert forall|slot: int| #![trigger plan.tile_ids_spec()[slot]]
                0 <= slot < plan.tile_ids_spec().len()
            implies (
                plan.tile_ids_spec()[slot] < dir.sc_lens_spec().len()
                && plan.tile_byte_ranges_spec()[slot]
                    == dir_tile_byte_range_spec(dir.to_spec(), plan.tile_ids_spec()[slot] as nat)
                && plan.tile_clipped_shapes_spec()[slot]
                    =~= crate::tile_proof::grid_tile_clipped_spec(
                        dir.shape_spec(),
                        dir.grid_dims_spec(),
                        dir.clamped_sc_spec(),
                        plan.tile_ids_spec()[slot] as nat,
                    )
                && plan.tile_ids_spec()[slot] as nat == crate::order::dot_from(
                    Seq::new(dir.shape_spec().len(), |d: int|
                        (plan.tc_lo_spec()[d] as nat)
                            + crate::order::coord_at(slot as nat, plan.sub_grid_spec(), d)
                    ),
                    Seq::new(dir.shape_spec().len(), |d: int|
                        crate::order::shape_suffix_prod(dir.grid_dims_spec(), d + 1)
                    ),
                    0,
                )
            ) by {
                let _ = plan.tile_ids@[slot];
                assert(plan.tile_clipped_shapes_spec()[slot] =~= plan.tile_clipped_shapes@[slot]@);
            };
        }
    }
    Ok(plan)
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(50))]
pub(crate) fn validate_box_plan_against_dir(
    dir: &ChunkDirectory,
    plan: &BoxPartialDecodePlan,
) -> (res: Result<Option<(Vec<usize>, usize)>, LpcodecError>)
    ensures
        match res {
            Ok(opt) => {
                box_plan_geom_wf_spec(*plan, *dir)
                && ((plan.num_elems_spec() > 0 && dir.shape_spec().len() >= 1) ==> ({
                    opt.is_some()
                    && opt.unwrap().0@.len() == dir.shape_spec().len()
                    && (forall|d: int| 0 <= d < dir.shape_spec().len() ==>
                        #[trigger] opt.unwrap().0@[d] as nat
                            == crate::order::shape_suffix_prod(plan.sub_grid_spec(), d + 1))
                    && opt.unwrap().1 as nat == crate::order::shape_suffix_prod(dir.shape_spec(), 0)
                }))
            }
            Err(_) => !box_plan_geom_wf_spec(*plan, *dir),
        },
{
    proof { reveal(box_plan_geom_wf_spec); }
    let ndim = dir.shape.len();
    let bw = dir.dtype.byte_width();
    dir.plan.validate(ndim)?;
    if plan.num_elems > (isize::MAX as usize) / bw
        || plan.tile_ids.len() > MAX_PARTIAL_DECODE_REQS
    {
        return Err(LpcodecError::InvalidConfig("box partial decode output exceeds layout limit"));
    }
    if plan.box_start.len() != ndim || plan.box_shape.len() != ndim {
        return Err(LpcodecError::InvalidConfig("box plan dimensionality mismatch"));
    }
    if plan.tile_clipped_shapes.len() != plan.tile_ids.len() {
        return Err(LpcodecError::InvalidConfig("box plan tile metadata length mismatch"));
    }

    if plan.num_elems == 0 {
        if plan.tile_ids.len() != 0 {
            return Err(LpcodecError::InvalidConfig("empty box plan must have zero tiles"));
        }
        return Ok(None);
    }

    if ndim == 0 {
        if plan.num_elems != 1
            || plan.tc_lo.len() != 0
            || plan.sub_grid.len() != 0
            || plan.tile_ids.len() != 1
            || plan.tile_clipped_shapes[0].len() != 0
        {
            proof {
                if plan.tile_ids@.len() == 1 {
                    assert(plan.tile_clipped_shapes_spec()[0] =~= plan.tile_clipped_shapes@[0]@);
                }
            }
            return Err(LpcodecError::InvalidConfig("invalid 0D box plan"));
        }
        proof {
            assert(plan.tile_clipped_shapes_spec()[0] =~= plan.tile_clipped_shapes@[0]@);
        }
        return Ok(None);
    }

    if ndim > 15
        || dir.clamped_sc.len() != ndim
        || plan.tc_lo.len() != ndim
        || plan.sub_grid.len() != ndim
    {
        return Err(LpcodecError::InvalidConfig("box plan axis metadata mismatch"));
    }

    let box_prod = match shape_product_checked(plan.box_shape.as_slice()) {
        Ok(p) => {
            proof {
                crate::order::lemma_shape_prod_eq_suffix_prod(plan.box_shape@);
            }
            p
        }
        Err(e) => {
            proof {
                crate::order::lemma_shape_prod_eq_suffix_prod(plan.box_shape@);
            }
            return Err(e);
        }
    };
    if box_prod != plan.num_elems {
        return Err(LpcodecError::InvalidConfig("box plan num_elems mismatch"));
    }

    let full_prod = match shape_product_checked(dir.shape.as_slice()) {
        Ok(p) => {
            proof {
                crate::order::lemma_shape_prod_eq_suffix_prod(dir.shape@);
            }
            p
        }
        Err(e) => {
            proof {
                crate::order::lemma_shape_prod_eq_suffix_prod(dir.shape@);
                assert(crate::order::shape_suffix_prod(dir.shape@, 0) * (bw as nat) > isize::MAX as nat)
                    by (nonlinear_arith)
                    requires
                        crate::order::shape_suffix_prod(dir.shape@, 0) > usize::MAX as nat,
                        isize::MAX as nat <= usize::MAX as nat,
                        bw >= 1;
            }
            return Err(e);
        }
    };
    if full_prod > (isize::MAX as usize) / bw {
        proof {
            assert((full_prod as nat) * (bw as nat) > isize::MAX as nat) by (nonlinear_arith)
                requires 1 <= bw <= 8, full_prod > (isize::MAX as usize) / bw;
        }
        return Err(LpcodecError::InvalidConfig("chunk shape exceeds isize::MAX bytes"));
    }
    proof {
        assert((full_prod as nat) * (bw as nat) <= isize::MAX as nat) by (nonlinear_arith)
            requires 1 <= bw <= 8, full_prod <= (isize::MAX as usize) / bw;
    }

    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            1 <= ndim <= 15,
            plan.num_elems > 0,
            ndim == dir.shape@.len(),
            dir.clamped_sc@.len() == ndim,
            plan.box_start@.len() == ndim,
            plan.box_shape@.len() == ndim,
            plan.tc_lo@.len() == ndim,
            plan.sub_grid@.len() == ndim,
            forall|i: int| #![trigger dir.shape@[i]] 0 <= i < d ==> (
                dir.shape@[i] >= 1
                && 1 <= dir.clamped_sc@[i] <= dir.shape@[i]
                && plan.box_shape@[i] >= 1
                && (plan.box_start@[i] as nat) + (plan.box_shape@[i] as nat) <= dir.shape@[i] as nat
                && plan.tc_lo@[i] == plan.box_start@[i] / dir.clamped_sc@[i]
                && plan.sub_grid@[i] >= 1
                && (plan.tc_lo@[i] as nat) + (plan.sub_grid@[i] as nat) - 1
                    == (((plan.box_start@[i] as nat) + (plan.box_shape@[i] as nat) - 1) as nat)
                        / (dir.clamped_sc@[i] as nat)
            ),
        decreases ndim - d,
    {
        let fd = dir.shape[d];
        let sd = dir.clamped_sc[d];
        let b0 = plan.box_start[d];
        let bl = plan.box_shape[d];
        let lo_d = plan.tc_lo[d];
        let sg_d = plan.sub_grid[d];
        if fd == 0 || sd == 0 || sd > fd || bl == 0 || bl > fd || b0 > fd - bl || sg_d == 0 {
            proof {
                reveal(box_plan_geom_wf_spec);
                if box_plan_geom_wf_spec(*plan, *dir) {
                    let _ = dir.shape_spec()[d as int];
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidConfig("invalid box plan axis bounds"));
        }
        let exp_lo: usize = b0 / sd;
        let be1: usize = b0 + (bl - 1);
        let exp_hi: usize = be1 / sd;
        if lo_d != exp_lo || exp_hi < lo_d || sg_d - 1 != exp_hi - lo_d {
            proof {
                reveal(box_plan_geom_wf_spec);
                if box_plan_geom_wf_spec(*plan, *dir) {
                    let _ = dir.shape_spec()[d as int];
                    assert(be1 as nat == ((b0 as nat) + (bl as nat) - 1) as nat);
                    assert(exp_hi as nat == (be1 as nat) / (sd as nat));
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidConfig("box plan tile sub-grid mismatch"));
        }
        d += 1;
    }

    let sg_prod = match shape_product_checked(plan.sub_grid.as_slice()) {
        Ok(p) => {
            proof {
                crate::order::lemma_shape_prod_eq_suffix_prod(plan.sub_grid@);
            }
            p
        }
        Err(e) => {
            proof {
                crate::order::lemma_shape_prod_eq_suffix_prod(plan.sub_grid@);
            }
            return Err(e);
        }
    };
    if sg_prod != plan.tile_ids.len() {
        return Err(LpcodecError::InvalidConfig("box plan tile count mismatch"));
    }
    proof {
        assert forall|i: int| 0 <= i < ndim implies #[trigger] plan.sub_grid@[i] >= 1 by {
            let _ = dir.shape@[i];
        };
    }
    let sub_strides = compute_strides_checked(plan.sub_grid.as_slice()).unwrap();

    let num_tiles = plan.tile_ids.len();
    let mut slot: usize = 0;
    while slot < num_tiles
        invariant
            0 <= slot <= num_tiles,
            1 <= ndim <= 15,
            plan.num_elems > 0,
            ndim == dir.shape@.len(),
            dir.clamped_sc@.len() == ndim,
            plan.box_start@.len() == ndim,
            plan.box_shape@.len() == ndim,
            plan.tc_lo@.len() == ndim,
            plan.sub_grid@.len() == ndim,
            sub_strides@.len() == ndim,
            num_tiles == plan.tile_ids@.len(),
            plan.tile_clipped_shapes@.len() == num_tiles,
            forall|i: int| #![trigger dir.shape@[i]] 0 <= i < ndim ==> (
                dir.shape@[i] >= 1
                && 1 <= dir.clamped_sc@[i] <= dir.shape@[i]
                && plan.box_shape@[i] >= 1
                && (plan.box_start@[i] as nat) + (plan.box_shape@[i] as nat) <= dir.shape@[i] as nat
                && plan.tc_lo@[i] == plan.box_start@[i] / dir.clamped_sc@[i]
                && plan.sub_grid@[i] >= 1
                && (plan.tc_lo@[i] as nat) + (plan.sub_grid@[i] as nat) - 1
                    == (((plan.box_start@[i] as nat) + (plan.box_shape@[i] as nat) - 1) as nat)
                        / (dir.clamped_sc@[i] as nat)
            ),
            forall|i: int| 0 <= i < ndim ==>
                #[trigger] sub_strides@[i] as nat == crate::order::shape_suffix_prod(plan.sub_grid@, i + 1),
            forall|s: int| #![trigger plan.tile_clipped_shapes_spec()[s]] 0 <= s < slot ==>
                plan.tile_clipped_shapes_spec()[s] =~= crate::tile_proof::box_slot_clipped_spec(
                    dir.shape@, plan.tc_lo@, plan.sub_grid@, dir.clamped_sc@, s as nat,
                ),
        decreases num_tiles - slot,
    {
        let cs = plan.tile_clipped_shapes[slot].as_slice();
        if cs.len() != ndim {
            proof {
                reveal(box_plan_geom_wf_spec);
                if box_plan_geom_wf_spec(*plan, *dir) {
                    let _ = plan.tile_clipped_shapes_spec()[slot as int];
                    assert(plan.tile_clipped_shapes_spec()[slot as int] =~= cs@);
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidConfig("box plan clipped shape length mismatch"));
        }
        let mut kd: usize = 0;
        while kd < ndim
            invariant
                0 <= kd <= ndim,
                1 <= ndim <= 15,
                plan.num_elems > 0,
                ndim == dir.shape@.len(),
                slot < num_tiles,
                num_tiles == plan.tile_ids@.len(),
                plan.tile_clipped_shapes@.len() == num_tiles,
                cs@ == plan.tile_clipped_shapes@[slot as int]@,
                cs@.len() == ndim,
                dir.clamped_sc@.len() == ndim,
                plan.box_start@.len() == ndim,
                plan.box_shape@.len() == ndim,
                plan.tc_lo@.len() == ndim,
                plan.sub_grid@.len() == ndim,
                sub_strides@.len() == ndim,
                forall|i: int| #![trigger dir.shape@[i]] 0 <= i < ndim ==> (
                    dir.shape@[i] >= 1
                    && 1 <= dir.clamped_sc@[i] <= dir.shape@[i]
                    && plan.box_shape@[i] >= 1
                    && (plan.box_start@[i] as nat) + (plan.box_shape@[i] as nat) <= dir.shape@[i] as nat
                    && plan.tc_lo@[i] == plan.box_start@[i] / dir.clamped_sc@[i]
                    && plan.sub_grid@[i] >= 1
                    && (plan.tc_lo@[i] as nat) + (plan.sub_grid@[i] as nat) - 1
                        == (((plan.box_start@[i] as nat) + (plan.box_shape@[i] as nat) - 1) as nat)
                            / (dir.clamped_sc@[i] as nat)
                ),
                forall|i: int| 0 <= i < ndim ==>
                    #[trigger] sub_strides@[i] as nat == crate::order::shape_suffix_prod(plan.sub_grid@, i + 1),
                forall|i: int| 0 <= i < kd ==>
                    #[trigger] cs@[i] == crate::tile_proof::box_slot_clipped_spec(
                        dir.shape@, plan.tc_lo@, plan.sub_grid@, dir.clamped_sc@, slot as nat,
                    )[i],
            decreases ndim - kd,
        {
            let _ = dir.shape[kd];
            let ss = sub_strides[kd];
            let sg = plan.sub_grid[kd];
            let lo_d = plan.tc_lo[kd];
            let fd = dir.shape[kd];
            let sd = dir.clamped_sc[kd];
            proof {
                assert forall|i: int| 0 <= i < ndim implies #[trigger] plan.sub_grid@[i] >= 1 by {
                    let _ = dir.shape@[i];
                };
                crate::order::lemma_suffix_prod_pos(plan.sub_grid@, (kd + 1) as int);
                assert(ss >= 1);
            }
            let sub_c: usize = (slot / ss) % sg;
            let tc_d: usize = lo_d + sub_c;
            proof {
                let be1: nat = ((plan.box_start@[kd as int] as nat) + (plan.box_shape@[kd as int] as nat) - 1) as nat;
                let hi_d: nat = be1 / (sd as nat);
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(be1 as int, sd as int);
                assert(sub_c as nat == crate::order::coord_at(slot as nat, plan.sub_grid@, kd as int));
                assert((tc_d as nat) <= hi_d
                    && (tc_d as nat) * (sd as nat) <= hi_d * (sd as nat)
                    && hi_d * (sd as nat) <= be1
                    && be1 < fd as nat)
                    by (nonlinear_arith)
                    requires
                        tc_d == lo_d + sub_c,
                        sub_c < sg,
                        (lo_d as nat) + (sg as nat) - 1 == hi_d,
                        be1 as int == (sd as int) * (hi_d as int) + ((be1 % (sd as nat)) as int),
                        0 <= (be1 % (sd as nat)) < sd as nat,
                        be1 == (plan.box_start@[kd as int] as nat) + (plan.box_shape@[kd as int] as nat) - 1,
                        (plan.box_start@[kd as int] as nat) + (plan.box_shape@[kd as int] as nat) <= fd as nat,
                        plan.box_shape@[kd as int] >= 1,
                        sd >= 1;
            }
            let orig_d: usize = tc_d * sd;
            let rem_d: usize = fd - orig_d;
            let cl_d: usize = if rem_d < sd { rem_d } else { sd };
            if cs[kd] != cl_d {
                proof {
                    reveal(box_plan_geom_wf_spec);
                    if box_plan_geom_wf_spec(*plan, *dir) {
                        let _ = plan.tile_clipped_shapes_spec()[slot as int];
                        assert(plan.tile_clipped_shapes_spec()[slot as int] =~= cs@);
                        assert(plan.tile_clipped_shapes_spec()[slot as int][kd as int] != cl_d);
                        assert(false);
                    }
                }
                return Err(LpcodecError::InvalidConfig("box plan clipped shape value mismatch"));
            }
            kd += 1;
        }
        proof {
            assert(plan.tile_clipped_shapes_spec()[slot as int] =~= cs@);
            assert(cs@ =~= crate::tile_proof::box_slot_clipped_spec(
                dir.shape@, plan.tc_lo@, plan.sub_grid@, dir.clamped_sc@, slot as nat,
            ));
        }
        slot += 1;
    }

    Ok(Some((sub_strides, full_prod)))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(25))]
pub(crate) proof fn lemma_box_axis_div_mod_props(
    b0: nat,
    bl: nat,
    bc: nat,
    sd: nat,
    fd: nat,
    lo_d: nat,
    sg_d: nat,
)
    requires
        fd >= 1,
        1 <= sd <= fd,
        bl >= 1,
        bc < bl,
        b0 + bl <= fd,
        lo_d == b0 / sd,
        sg_d >= 1,
        lo_d + sg_d - 1 == ((b0 + bl - 1) as nat) / sd,
    ensures
        ({
            let gcd = b0 + bc;
            let tc_d = crate::tile_proof::nat_div(gcd, sd);
            let lc_d = crate::tile_proof::nat_mod(gcd, sd);
            let orig_d = tc_d * sd;
            let rem_d = (fd - orig_d) as nat;
            let cl_d = if rem_d < sd { rem_d } else { sd };
            gcd < fd
            && tc_d == gcd / sd
            && lc_d == gcd % sd
            && lo_d <= tc_d
            && tc_d - lo_d < sg_d
            && orig_d <= gcd
            && cl_d >= 1
            && lc_d < cl_d
        }),
{
    reveal(crate::tile_proof::nat_div);
    reveal(crate::tile_proof::nat_mod);
    let gcd: nat = b0 + bc;
    assert(gcd < fd) by (nonlinear_arith)
        requires gcd == b0 + bc, bc < bl, b0 + bl <= fd;
    let be1: nat = (b0 + bl - 1) as nat;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(b0 as int, sd as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(gcd as int, sd as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(be1 as int, sd as int);
    let tc_d = gcd / sd;
    let lc_d = gcd % sd;
    let hi_d = be1 / sd;
    assert(lo_d <= tc_d && tc_d <= hi_d && tc_d - lo_d < sg_d) by (nonlinear_arith)
        requires
            b0 <= gcd,
            gcd <= be1,
            sd >= 1,
            b0 as int == (sd as int) * (lo_d as int) + ((b0 % sd) as int),
            0 <= (b0 % sd) < sd,
            gcd as int == (sd as int) * (tc_d as int) + (lc_d as int),
            0 <= lc_d < sd,
            be1 as int == (sd as int) * (hi_d as int) + ((be1 % sd) as int),
            0 <= (be1 % sd) < sd,
            lo_d + sg_d - 1 == hi_d,
            sg_d >= 1;
    assert(tc_d * sd <= gcd && lc_d < sd && lc_d < fd - tc_d * sd) by (nonlinear_arith)
        requires
            gcd as int == (sd as int) * (tc_d as int) + (lc_d as int),
            0 <= lc_d < sd,
            gcd < fd;
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(45))]
#[allow(clippy::too_many_arguments)]
proof fn lemma_gather_box_elem_at(
    dir: ChunkDirectory,
    plan: BoxPartialDecodePlan,
    fetched_tiles: Seq<&[u8]>,
    tile_raws: Seq<Seq<u64>>,
    elems: Seq<u64>,
    out_bytes: Seq<u8>,
    default_nodata_bits: u64,
    q: int,
)
    requires
        1 <= dir.shape_spec().len() <= 15,
        box_plan_geom_wf_spec(plan, dir),
        fetched_tiles.len() == plan.tile_ids_spec().len(),
        tile_raws.len() == plan.tile_ids_spec().len(),
        forall|slot: int| #![trigger fetched_tiles[slot]] 0 <= slot < fetched_tiles.len() ==> (
            tile_raws[slot].len() as nat
                == shape_prod_spec(
                    plan.tile_clipped_shapes_spec()[slot],
                    plan.tile_clipped_shapes_spec()[slot].len() as int,
                )
            && crate::lp_decode::spec_decode_one_subchunk_seq(
                fetched_tiles[slot]@,
                plan.tile_clipped_shapes_spec()[slot],
                dir.plan_spec().perm_spec(),
                dir.plan_spec().groups_spec(),
                dir.dtype_spec(),
                dir.nodata_spec(),
                default_nodata_bits,
            ) == Some(tile_raws[slot])
        ),
        elems == crate::tile_proof::box_gathered_elems_spec(
            dir.shape_spec(),
            plan.box_start_spec(),
            plan.box_shape_spec(),
            plan.tc_lo_spec(),
            plan.sub_grid_spec(),
            dir.clamped_sc_spec(),
            tile_raws,
            plan.num_elems_spec(),
        ),
        out_bytes == crate::tile_proof::u64_elems_to_le_bytes_spec(elems, dir.dtype_spec()),
        0 <= q < plan.num_elems_spec(),
    ensures
        ({
            let (slot, loc) = crate::tile_proof::box_elem_slot_and_loc_spec(
                dir.shape_spec(),
                plan.box_start_spec(),
                plan.box_shape_spec(),
                plan.tc_lo_spec(),
                plan.sub_grid_spec(),
                dir.clamped_sc_spec(),
                q,
            );
            (slot as int) < fetched_tiles.len()
            && ({
                let tile_raw = crate::lp_decode::spec_decode_one_subchunk_seq(
                    fetched_tiles[slot as int]@,
                    plan.tile_clipped_shapes_spec()[slot as int],
                    dir.plan_spec().perm_spec(),
                    dir.plan_spec().groups_spec(),
                    dir.dtype_spec(),
                    dir.nodata_spec(),
                    default_nodata_bits,
                ).unwrap();
                (loc as int) < tile_raw.len()
                && elem_u64_at_spec(out_bytes, dir.dtype_spec(), q)
                    == (tile_raw[loc as int] & dir.dtype_spec().width_mask_spec())
            })
        }),
{
    reveal(box_plan_geom_wf_spec);
    reveal(crate::tile_proof::box_gathered_elems_spec);
    reveal(crate::tile_proof::box_elem_slot_and_loc_spec);
    let shape = dir.shape_spec();
    let csc = dir.clamped_sc_spec();
    let b_start = plan.box_start_spec();
    let b_shape = plan.box_shape_spec();
    let tc_lo = plan.tc_lo_spec();
    let sub_grid = plan.sub_grid_spec();
    let ndim = shape.len();
    let qn = q as nat;
    let gc = crate::tile_proof::box_global_coord_spec(b_start, b_shape, qn);
    let sub_tc = Seq::new(ndim, |d: int|
        (crate::tile_proof::nat_div(gc[d] as nat, csc[d] as nat) - (tc_lo[d] as nat)) as nat
    );
    assert forall|d: int| 0 <= d < ndim implies #[trigger] b_shape[d] >= 1 by {
        let _ = shape[d];
    };
    assert forall|d: int| 0 <= d < ndim implies
        #[trigger] sub_grid[d] >= 1 && sub_tc[d] < sub_grid[d]
    by {
        let _ = shape[d];
        crate::order::lemma_suffix_prod_pos(b_shape, d + 1);
        let bc = crate::order::coord_at(qn, b_shape, d);
        lemma_box_axis_div_mod_props(
            b_start[d] as nat, b_shape[d] as nat, bc, csc[d] as nat,
            shape[d] as nat, tc_lo[d] as nat, sub_grid[d] as nat,
        );
    };
    crate::order::lemma_mixed_radix_decode(sub_tc, sub_grid, 0);
    let (slot, loc) = crate::tile_proof::box_elem_slot_and_loc_spec(
        shape, b_start, b_shape, tc_lo, sub_grid, csc, q,
    );
    assert(slot < fetched_tiles.len());
    let slot_clip = crate::tile_proof::box_slot_clipped_spec(shape, tc_lo, sub_grid, csc, slot);
    let lc = Seq::new(ndim, |d: int| crate::tile_proof::nat_mod(gc[d] as nat, csc[d] as nat));
    assert forall|d: int| 0 <= d < ndim implies
        #[trigger] slot_clip[d] >= 1 && lc[d] < slot_clip[d] as nat
    by {
        let _ = shape[d];
        crate::order::lemma_suffix_prod_pos(b_shape, d + 1);
        let bc = crate::order::coord_at(qn, b_shape, d);
        lemma_box_axis_div_mod_props(
            b_start[d] as nat, b_shape[d] as nat, bc, csc[d] as nat,
            shape[d] as nat, tc_lo[d] as nat, sub_grid[d] as nat,
        );
        assert(crate::order::coord_at(slot, sub_grid, d) == sub_tc[d]);
    };
    crate::order::lemma_mixed_radix_decode(lc, slot_clip, 0);
    let _ = fetched_tiles[slot as int];
    let _ = plan.tile_clipped_shapes_spec()[slot as int];
    assert(plan.tile_clipped_shapes_spec()[slot as int] =~= slot_clip);
    crate::order::lemma_shape_prod_eq_suffix_prod(plan.tile_clipped_shapes_spec()[slot as int]);
    assert(loc < tile_raws[slot as int].len());
    crate::tile_proof::lemma_u64_elems_to_le_bytes_at(elems, dir.dtype_spec(), qn);
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(50))]
fn decode_box_tiles_packed(
    dir: &ChunkDirectory,
    plan: &BoxPartialDecodePlan,
    fetched_tiles: &[&[u8]],
    num_threads: usize,
    default_nodata_bits: u64,
) -> (res: Result<(Vec<Vec<u8>>, Ghost<Seq<Seq<u64>>>), LpcodecError>)
    requires
        box_plan_geom_wf_spec(*plan, *dir),
        plan.num_elems_spec() > 0,
        fetched_tiles@.len() == plan.tile_ids_spec().len(),
        default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec()),
    ensures
        match res {
            Ok((packed_tiles, tile_raws_g)) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                packed_tiles@.len() == fetched_tiles@.len()
                && tile_raws_g@.len() == fetched_tiles@.len()
                && (forall|slot: int| #![trigger tile_raws_g@[slot]] 0 <= slot < fetched_tiles@.len() ==> (
                    tile_raws_g@[slot].len() as nat
                        == shape_prod_spec(
                            plan.tile_clipped_shapes_spec()[slot],
                            plan.tile_clipped_shapes_spec()[slot].len() as int,
                        )
                    && crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ) == Some(tile_raws_g@[slot])
                ))
                && (forall|slot: int| #![trigger packed_tiles@[slot]] 0 <= slot < packed_tiles@.len() ==>
                    packed_tiles@[slot]@ == crate::tile_proof::u64_elems_to_le_bytes_spec(tile_raws_g@[slot], dir.dtype_spec()))
            }
            Err(_) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                exists|slot: int| #![trigger fetched_tiles@[slot]]
                    0 <= slot < fetched_tiles@.len()
                    && slot < plan.tile_clipped_shapes_spec().len()
                    && crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).is_none()
            }
        },
{
    proof { reveal(box_plan_geom_wf_spec); }
    let ndim = dir.shape.len();
    let num_tiles = plan.tile_ids.len();

    // Compute exact total elements across intersecting tiles for thread grain sizing.
    let mut total_tile_elems: usize = 0;
    let mut ci_chk: usize = 0;
    while ci_chk < num_tiles
        invariant
            0 <= ci_chk <= num_tiles,
            num_tiles == plan.tile_clipped_shapes@.len(),
        decreases num_tiles - ci_chk,
    {
        let cs = plan.tile_clipped_shapes[ci_chk].as_slice();
        let mut t_elems: usize = 1;
        let mut d_i: usize = 0;
        while d_i < cs.len()
            invariant
                0 <= d_i <= cs@.len(),
            decreases cs@.len() - d_i,
        {
            t_elems = sat_mul_usize_dec(t_elems, cs[d_i]);
            d_i += 1;
        }
        total_tile_elems = sat_add_usize_dec(total_tile_elems, t_elems);
        ci_chk += 1;
    }

    let mut packed_tiles: Vec<Vec<u8>> = Vec::with_capacity(num_tiles);
    let ghost mut tile_raws: Seq<Seq<u64>> = Seq::empty();
    let eff_threads = crate::par::effective_threads(num_threads, total_tile_elems);
    proof {
        assert forall|s: int| 0 <= s < num_tiles implies #[trigger] plan.tile_clipped_shapes@[s]@.len() == ndim by {
            let _ = plan.tile_clipped_shapes_spec()[s];
            assert(plan.tile_clipped_shapes_spec()[s] =~= plan.tile_clipped_shapes@[s]@);
        };
    }

    if eff_threads > 1 && num_tiles > 1 {
        let plan_ref = &dir.plan;
        let dtype_v = dir.dtype;
        let nodata_v = dir.nodata;
        let clipped_ref = plan.tile_clipped_shapes.as_slice();
        proof {
            assert forall|s: int| 0 <= s < num_tiles implies #[trigger] clipped_ref@[s]@.len() == ndim by {
                let _ = plan.tile_clipped_shapes_spec()[s];
                assert(plan.tile_clipped_shapes_spec()[s] =~= clipped_ref@[s]@);
            };
        }
        let par_slots: Vec<Option<Result<(Vec<u8>, Ghost<Seq<u64>>), LpcodecError>>> = crate::par::run(
            num_tiles,
            eff_threads,
            &|ti: usize| -> (r: Result<(Vec<u8>, Ghost<Seq<u64>>), LpcodecError>)
                requires
                    ti < num_tiles,
                ensures
                    match r {
                        Ok((pk, raw_g)) => {
                            raw_g@.len() as nat
                                == shape_prod_spec(clipped_ref@[ti as int]@, clipped_ref@[ti as int]@.len() as int)
                            && pk@ == crate::tile_proof::u64_elems_to_le_bytes_spec(raw_g@, dtype_v)
                            && crate::lp_decode::spec_decode_one_subchunk_seq(
                                fetched_tiles@[ti as int]@,
                                clipped_ref@[ti as int]@,
                                plan_ref.perm_spec(),
                                plan_ref.groups_spec(),
                                dtype_v,
                                nodata_v,
                                default_nodata_bits,
                            ) == Some(raw_g@)
                        }
                        Err(_) => crate::lp_decode::spec_decode_one_subchunk_seq(
                            fetched_tiles@[ti as int]@,
                            clipped_ref@[ti as int]@,
                            plan_ref.perm_spec(),
                            plan_ref.groups_spec(),
                            dtype_v,
                            nodata_v,
                            default_nodata_bits,
                        ).is_none(),
                    },
            {
                let raw = crate::lp_decode::decode_one_subchunk_verified(
                    fetched_tiles[ti],
                    clipped_ref[ti].as_slice(),
                    plan_ref,
                    dtype_v,
                    nodata_v,
                    default_nodata_bits,
                )?;
                proof {
                    assert(raw@.len() * dtype_v.byte_width_spec() <= usize::MAX) by (nonlinear_arith)
                        requires
                            raw@.len() <= (isize::MAX as usize) / 8,
                            1 <= dtype_v.byte_width_spec() <= 8,
                            isize::MAX as usize <= usize::MAX;
                }
                let pk = crate::tile_proof::pack_u64_to_le_bytes(raw.as_slice(), dtype_v);
                Ok((pk, Ghost(raw@)))
            },
        );
        let mut rev_slots = reverse_vec(par_slots);
        let mut ti: usize = 0;
        while ti < num_tiles
            invariant
                0 <= ti <= num_tiles,
                num_tiles == plan.tile_ids@.len(),
                num_tiles == fetched_tiles@.len(),
                num_tiles == plan.tile_clipped_shapes@.len(),
                ndim == dir.shape@.len(),
                dir.plan.wf(ndim as nat),
                forall|s: int| 0 <= s < num_tiles ==> #[trigger] plan.tile_clipped_shapes@[s]@.len() == ndim,
                box_plan_geom_wf_spec(*plan, *dir),
                default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype, dir.nodata),
                packed_tiles@.len() == ti,
                tile_raws.len() == ti,
                rev_slots@.len() == num_tiles - ti,
                forall|j: int| #![trigger rev_slots@[j]] 0 <= j < rev_slots@.len() ==> ({
                    let t_idx: int = num_tiles as int - 1 - j;
                    match rev_slots@[j] {
                        Some(Ok((pk, rg))) => (
                            rg@.len() as nat
                                == shape_prod_spec(
                                    plan.tile_clipped_shapes@[t_idx]@,
                                    plan.tile_clipped_shapes@[t_idx]@.len() as int,
                                )
                            && pk@ == crate::tile_proof::u64_elems_to_le_bytes_spec(rg@, dir.dtype)
                            && crate::lp_decode::spec_decode_one_subchunk_seq(
                                fetched_tiles@[t_idx]@,
                                plan.tile_clipped_shapes@[t_idx]@,
                                dir.plan.perm_spec(),
                                dir.plan.groups_spec(),
                                dir.dtype,
                                dir.nodata,
                                default_nodata_bits,
                            ) == Some(rg@)
                        ),
                        Some(Err(_)) => crate::lp_decode::spec_decode_one_subchunk_seq(
                            fetched_tiles@[t_idx]@,
                            plan.tile_clipped_shapes@[t_idx]@,
                            dir.plan.perm_spec(),
                            dir.plan.groups_spec(),
                            dir.dtype,
                            dir.nodata,
                            default_nodata_bits,
                        ).is_none(),
                        None => true,
                    }
                }),
                forall|s: int| #![trigger tile_raws[s]] 0 <= s < ti ==> (
                    tile_raws[s].len() as nat
                        == shape_prod_spec(
                            plan.tile_clipped_shapes@[s]@,
                            plan.tile_clipped_shapes@[s]@.len() as int,
                        )
                    && crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[s]@,
                        plan.tile_clipped_shapes@[s]@,
                        dir.plan.perm_spec(),
                        dir.plan.groups_spec(),
                        dir.dtype,
                        dir.nodata,
                        default_nodata_bits,
                    ) == Some(tile_raws[s])
                ),
                forall|s: int| #![trigger packed_tiles@[s]] 0 <= s < ti ==>
                    packed_tiles@[s]@ == crate::tile_proof::u64_elems_to_le_bytes_spec(tile_raws[s], dir.dtype),
            decreases num_tiles - ti,
        {
            proof {
                assert(num_tiles as int - 1 - (rev_slots@.len() - 1) == ti as int);
                let _ = plan.tile_clipped_shapes_spec()[ti as int];
                assert(plan.tile_clipped_shapes_spec()[ti as int] =~= plan.tile_clipped_shapes@[ti as int]@);
            }
            let slot = rev_slots.pop().unwrap();
            let (pk, Ghost(raw_seq)) = match slot {
                Some(Ok(pair)) => pair,
                Some(Err(e)) => {
                    proof {
                        let _ = fetched_tiles@[ti as int];
                        assert(0 <= ti < fetched_tiles@.len()
                            && crate::lp_decode::spec_decode_one_subchunk_seq(
                                fetched_tiles@[ti as int]@,
                                plan.tile_clipped_shapes_spec()[ti as int],
                                dir.plan_spec().perm_spec(),
                                dir.plan_spec().groups_spec(),
                                dir.dtype_spec(),
                                dir.nodata_spec(),
                                default_nodata_bits,
                            ).is_none());
                    }
                    return Err(e);
                }
                None => {
                    let raw = match crate::lp_decode::decode_one_subchunk_verified(
                        fetched_tiles[ti],
                        plan.tile_clipped_shapes[ti].as_slice(),
                        &dir.plan,
                        dir.dtype,
                        dir.nodata,
                        default_nodata_bits,
                    ) {
                        Ok(v) => v,
                        Err(e) => {
                            proof {
                                let _ = fetched_tiles@[ti as int];
                                assert(0 <= ti < fetched_tiles@.len()
                                    && crate::lp_decode::spec_decode_one_subchunk_seq(
                                        fetched_tiles@[ti as int]@,
                                        plan.tile_clipped_shapes_spec()[ti as int],
                                        dir.plan_spec().perm_spec(),
                                        dir.plan_spec().groups_spec(),
                                        dir.dtype_spec(),
                                        dir.nodata_spec(),
                                        default_nodata_bits,
                                    ).is_none());
                            }
                            return Err(e);
                        }
                    };
                    proof {
                        assert(raw@.len() * dir.dtype.byte_width_spec() <= usize::MAX) by (nonlinear_arith)
                            requires
                                raw@.len() <= (isize::MAX as usize) / 8,
                                1 <= dir.dtype.byte_width_spec() <= 8,
                                isize::MAX as usize <= usize::MAX;
                    }
                    let p = crate::tile_proof::pack_u64_to_le_bytes(raw.as_slice(), dir.dtype);
                    (p, Ghost(raw@))
                }
            };
            let ghost pre_pt = packed_tiles@;
            let ghost pre_tr = tile_raws;
            let ghost cur_ti = ti as int;
            packed_tiles.push(pk);
            proof {
                tile_raws = tile_raws.push(raw_seq);
            }
            ti += 1;
            proof {
                assert forall|s: int| #![trigger tile_raws[s]] 0 <= s < ti implies (
                    tile_raws[s].len() as nat
                        == shape_prod_spec(
                            plan.tile_clipped_shapes@[s]@,
                            plan.tile_clipped_shapes@[s]@.len() as int,
                        )
                    && crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[s]@,
                        plan.tile_clipped_shapes@[s]@,
                        dir.plan.perm_spec(),
                        dir.plan.groups_spec(),
                        dir.dtype,
                        dir.nodata,
                        default_nodata_bits,
                    ) == Some(tile_raws[s])
                ) by {
                    if s < cur_ti {
                        let _ = pre_tr[s];
                        assert(tile_raws[s] == pre_tr[s]);
                    }
                };
                assert forall|s: int| #![trigger packed_tiles@[s]] 0 <= s < ti implies
                    packed_tiles@[s]@ == crate::tile_proof::u64_elems_to_le_bytes_spec(tile_raws[s], dir.dtype)
                by {
                    if s < cur_ti {
                        let _ = pre_pt[s];
                        assert(packed_tiles@[s] == pre_pt[s]);
                        assert(tile_raws[s] == pre_tr[s]);
                    }
                };
            }
        }
    } else {
        let mut ti: usize = 0;
        while ti < num_tiles
            invariant
                0 <= ti <= num_tiles,
                num_tiles == plan.tile_ids@.len(),
                num_tiles == fetched_tiles@.len(),
                num_tiles == plan.tile_clipped_shapes@.len(),
                ndim == dir.shape@.len(),
                dir.plan.wf(ndim as nat),
                forall|s: int| 0 <= s < num_tiles ==> #[trigger] plan.tile_clipped_shapes@[s]@.len() == ndim,
                box_plan_geom_wf_spec(*plan, *dir),
                default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype, dir.nodata),
                packed_tiles@.len() == ti,
                tile_raws.len() == ti,
                forall|s: int| #![trigger tile_raws[s]] 0 <= s < ti ==> (
                    tile_raws[s].len() as nat
                        == shape_prod_spec(
                            plan.tile_clipped_shapes@[s]@,
                            plan.tile_clipped_shapes@[s]@.len() as int,
                        )
                    && crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[s]@,
                        plan.tile_clipped_shapes@[s]@,
                        dir.plan.perm_spec(),
                        dir.plan.groups_spec(),
                        dir.dtype,
                        dir.nodata,
                        default_nodata_bits,
                    ) == Some(tile_raws[s])
                ),
                forall|s: int| #![trigger packed_tiles@[s]] 0 <= s < ti ==>
                    packed_tiles@[s]@ == crate::tile_proof::u64_elems_to_le_bytes_spec(tile_raws[s], dir.dtype),
            decreases num_tiles - ti,
        {
            proof {
                let _ = plan.tile_clipped_shapes_spec()[ti as int];
                assert(plan.tile_clipped_shapes_spec()[ti as int] =~= plan.tile_clipped_shapes@[ti as int]@);
            }
            let raw = match crate::lp_decode::decode_one_subchunk_verified(
                fetched_tiles[ti],
                plan.tile_clipped_shapes[ti].as_slice(),
                &dir.plan,
                dir.dtype,
                dir.nodata,
                default_nodata_bits,
            ) {
                Ok(v) => v,
                Err(e) => {
                    proof {
                        let _ = fetched_tiles@[ti as int];
                        assert(0 <= ti < fetched_tiles@.len()
                            && crate::lp_decode::spec_decode_one_subchunk_seq(
                                fetched_tiles@[ti as int]@,
                                plan.tile_clipped_shapes_spec()[ti as int],
                                dir.plan_spec().perm_spec(),
                                dir.plan_spec().groups_spec(),
                                dir.dtype_spec(),
                                dir.nodata_spec(),
                                default_nodata_bits,
                            ).is_none());
                    }
                    return Err(e);
                }
            };
            proof {
                assert(raw@.len() * dir.dtype.byte_width_spec() <= usize::MAX) by (nonlinear_arith)
                    requires
                        raw@.len() <= (isize::MAX as usize) / 8,
                        1 <= dir.dtype.byte_width_spec() <= 8,
                        isize::MAX as usize <= usize::MAX;
            }
            let pk = crate::tile_proof::pack_u64_to_le_bytes(raw.as_slice(), dir.dtype);
            let ghost pre_pt = packed_tiles@;
            let ghost pre_tr = tile_raws;
            let ghost raw_seq = raw@;
            let ghost cur_ti = ti as int;
            packed_tiles.push(pk);
            proof {
                tile_raws = tile_raws.push(raw_seq);
            }
            ti += 1;
            proof {
                assert forall|s: int| #![trigger tile_raws[s]] 0 <= s < ti implies (
                    tile_raws[s].len() as nat
                        == shape_prod_spec(
                            plan.tile_clipped_shapes@[s]@,
                            plan.tile_clipped_shapes@[s]@.len() as int,
                        )
                    && crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[s]@,
                        plan.tile_clipped_shapes@[s]@,
                        dir.plan.perm_spec(),
                        dir.plan.groups_spec(),
                        dir.dtype,
                        dir.nodata,
                        default_nodata_bits,
                    ) == Some(tile_raws[s])
                ) by {
                    if s < cur_ti {
                        let _ = pre_tr[s];
                        assert(tile_raws[s] == pre_tr[s]);
                    }
                };
                assert forall|s: int| #![trigger packed_tiles@[s]] 0 <= s < ti implies
                    packed_tiles@[s]@ == crate::tile_proof::u64_elems_to_le_bytes_spec(tile_raws[s], dir.dtype)
                by {
                    if s < cur_ti {
                        let _ = pre_pt[s];
                        assert(packed_tiles@[s] == pre_pt[s]);
                        assert(tile_raws[s] == pre_tr[s]);
                    }
                };
            }
        }
    }

    proof {
        assert forall|slot: int| #![trigger tile_raws[slot]] 0 <= slot < fetched_tiles@.len() implies (
            tile_raws[slot].len() as nat
                == shape_prod_spec(
                    plan.tile_clipped_shapes_spec()[slot],
                    plan.tile_clipped_shapes_spec()[slot].len() as int,
                )
            && crate::lp_decode::spec_decode_one_subchunk_seq(
                fetched_tiles@[slot]@,
                plan.tile_clipped_shapes_spec()[slot],
                dir.plan_spec().perm_spec(),
                dir.plan_spec().groups_spec(),
                dir.dtype_spec(),
                dir.nodata_spec(),
                default_nodata_bits,
            ) == Some(tile_raws[slot])
        ) by {
            assert(plan.tile_clipped_shapes_spec()[slot] =~= plan.tile_clipped_shapes@[slot]@);
        };
    }

    Ok((packed_tiles, Ghost(tile_raws)))
}

pub(crate) proof fn lemma_box_plan_geom_wf_gather_props(plan: BoxPartialDecodePlan, dir: ChunkDirectory)
    requires
        box_plan_geom_wf_spec(plan, dir),
    ensures
        plan.num_elems_spec() <= (isize::MAX as usize) / dir.dtype_spec().byte_width_spec(),
        plan.tile_clipped_shapes_spec().len() == plan.tile_ids_spec().len(),
        plan.box_start_spec().len() == dir.shape_spec().len(),
        plan.box_shape_spec().len() == dir.shape_spec().len(),
        plan.num_elems_spec() == 0 ==> plan.tile_ids_spec().len() == 0,
        (plan.num_elems_spec() > 0 && dir.shape_spec().len() == 0) ==> (
            plan.num_elems_spec() == 1
            && plan.tc_lo_spec().len() == 0
            && plan.sub_grid_spec().len() == 0
            && plan.tile_ids_spec().len() == 1
            && plan.tile_clipped_shapes_spec()[0].len() == 0
        ),
        (plan.num_elems_spec() > 0 && dir.shape_spec().len() >= 1) ==> (
            1 <= dir.shape_spec().len() <= 15
            && dir.clamped_sc_spec().len() == dir.shape_spec().len()
            && plan.tc_lo_spec().len() == dir.shape_spec().len()
            && plan.sub_grid_spec().len() == dir.shape_spec().len()
            && (plan.num_elems_spec() as nat)
                == crate::order::shape_suffix_prod(plan.box_shape_spec(), 0)
            && crate::order::shape_suffix_prod(dir.shape_spec(), 0)
                * (dir.dtype_spec().byte_width_spec() as nat)
                <= isize::MAX as nat
            && (plan.tile_ids_spec().len() as nat)
                == crate::order::shape_suffix_prod(plan.sub_grid_spec(), 0)
            && (forall|d: int| #![trigger dir.shape_spec()[d]] 0 <= d < dir.shape_spec().len() ==> (
                dir.shape_spec()[d] >= 1
                && 1 <= dir.clamped_sc_spec()[d] <= dir.shape_spec()[d]
                && plan.box_shape_spec()[d] >= 1
                && (plan.box_start_spec()[d] as nat) + (plan.box_shape_spec()[d] as nat)
                    <= dir.shape_spec()[d] as nat
                && plan.tc_lo_spec()[d] == plan.box_start_spec()[d] / dir.clamped_sc_spec()[d]
                && plan.sub_grid_spec()[d] >= 1
                && (plan.tc_lo_spec()[d] as nat) + (plan.sub_grid_spec()[d] as nat) - 1
                    == (((plan.box_start_spec()[d] as nat)
                        + (plan.box_shape_spec()[d] as nat)
                        - 1) as nat)
                        / (dir.clamped_sc_spec()[d] as nat)
            ))
            && (forall|s: int| #![trigger plan.tile_clipped_shapes_spec()[s]]
                0 <= s < plan.tile_ids_spec().len() ==>
                    plan.tile_clipped_shapes_spec()[s]
                        =~= crate::tile_proof::box_slot_clipped_spec(
                            dir.shape_spec(),
                            plan.tc_lo_spec(),
                            plan.sub_grid_spec(),
                            dir.clamped_sc_spec(),
                            s as nat,
                        ))
        ),
{
    reveal(box_plan_geom_wf_spec);
}

/// Decode ONLY the fetched intersecting sub-chunk byte slices referenced by `plan` (using up to
/// `num_threads` worker threads; `0` = automatic grain-scaled parallelism, `1` = serial) and
/// gather the contiguous box `[box_start..+box_shape)` in row-major little-endian byte order.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(45))]
pub fn gather_box_partial_decode_with_threads(
    dir: &ChunkDirectory,
    plan: &BoxPartialDecodePlan,
    fetched_tiles: &[&[u8]],
    num_threads: usize,
) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        match res {
            Ok(out) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                box_plan_geom_wf_spec(*plan, *dir)
                && out@.len() == plan.num_elems_spec() * dir.dtype_spec().byte_width_spec()
                && fetched_tiles@.len() == plan.tile_ids_spec().len()
                && plan.tile_clipped_shapes_spec().len() == plan.tile_ids_spec().len()
                && (forall|slot: int| #![trigger fetched_tiles@[slot]] 0 <= slot < fetched_tiles@.len() ==>
                    crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).is_some())
                && (forall|q: int|
                    #![trigger elem_u64_at_spec(out@, dir.dtype_spec(), q)]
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
                        (slot as int) < fetched_tiles@.len()
                        && ({
                            let tile_raw = crate::lp_decode::spec_decode_one_subchunk_seq(
                                fetched_tiles@[slot as int]@,
                                plan.tile_clipped_shapes_spec()[slot as int],
                                dir.plan_spec().perm_spec(),
                                dir.plan_spec().groups_spec(),
                                dir.dtype_spec(),
                                dir.nodata_spec(),
                                def_nd,
                            ).unwrap();
                            (loc as int) < tile_raw.len()
                            && elem_u64_at_spec(out@, dir.dtype_spec(), q)
                                == (tile_raw[loc as int] & dir.dtype_spec().width_mask_spec())
                        })
                    }))
            }
            Err(_) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                !box_plan_geom_wf_spec(*plan, *dir)
                || fetched_tiles@.len() != plan.tile_ids_spec().len()
                || plan.tile_clipped_shapes_spec().len() != plan.tile_ids_spec().len()
                || (exists|slot: int| #![trigger fetched_tiles@[slot]]
                    0 <= slot < fetched_tiles@.len()
                    && slot < plan.tile_clipped_shapes_spec().len()
                    && crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).is_none())
            }
        },
{
    let opt_meta = validate_box_plan_against_dir(dir, plan)?;
    proof { lemma_box_plan_geom_wf_gather_props(*plan, *dir); }
    let num_tiles = plan.tile_ids.len();
    if fetched_tiles.len() != num_tiles {
        return Err(LpcodecError::ShapeMismatch {
            expected: num_tiles,
            actual: fetched_tiles.len(),
        });
    }
    if plan.num_elems == 0 {
        let empty: Vec<u8> = Vec::new();
        proof {
            let bw_i = dir.dtype_spec().byte_width_spec() as int;
            assert(0int * bw_i == 0int) by (nonlinear_arith);
            assert(empty@.len() == plan.num_elems_spec() * dir.dtype_spec().byte_width_spec());
        }
        return Ok(empty);
    }

    let ndim = dir.shape.len();
    let bw = dir.dtype.byte_width();
    let default_nodata_bits = match dir.nodata {
        NodataValue::Bits(b) => b,
        NodataValue::FloatNaN => canonical_nan_bits(dir.dtype),
        NodataValue::None => 0,
    };

    let (mut packed_tiles, Ghost(tile_raws)) = decode_box_tiles_packed(
        dir, plan, fetched_tiles, num_threads, default_nodata_bits,
    )?;
    proof {
        assert forall|slot: int| #![trigger fetched_tiles@[slot]] 0 <= slot < fetched_tiles@.len() implies
            crate::lp_decode::spec_decode_one_subchunk_seq(
                fetched_tiles@[slot]@,
                plan.tile_clipped_shapes_spec()[slot],
                dir.plan_spec().perm_spec(),
                dir.plan_spec().groups_spec(),
                dir.dtype_spec(),
                dir.nodata_spec(),
                default_nodata_bits,
            ) == Some(tile_raws[slot])
        by {
            let _ = tile_raws[slot];
        };
    }

    if ndim == 0 {
        let ghost pt0 = packed_tiles@[0];
        let out = packed_tiles.pop().unwrap();
        proof {
            assert(out == pt0);
            let _ = tile_raws[0];
            assert(shape_prod_spec(plan.tile_clipped_shapes_spec()[0], 0) == 1nat);
            assert(tile_raws[0].len() == 1);
            crate::tile_proof::lemma_u64_elems_to_le_bytes_len(tile_raws[0], dir.dtype);
            crate::tile_proof::lemma_u64_elems_to_le_bytes_at(tile_raws[0], dir.dtype, 0);
            let bwi = dir.dtype_spec().byte_width_spec() as int;
            assert(1int * bwi == bwi) by (nonlinear_arith);
            assert(out@.len() == plan.num_elems_spec() * dir.dtype_spec().byte_width_spec());
            let def_nd_s = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
            assert forall|q: int|
                #![trigger elem_u64_at_spec(out@, dir.dtype_spec(), q)]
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
                (slot as int) < fetched_tiles@.len()
                && ({
                    let tile_raw = crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot as int]@,
                        plan.tile_clipped_shapes_spec()[slot as int],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd_s,
                    ).unwrap();
                    (loc as int) < tile_raw.len()
                    && elem_u64_at_spec(out@, dir.dtype_spec(), q)
                        == (tile_raw[loc as int] & dir.dtype_spec().width_mask_spec())
                })
            }) by {
                reveal(crate::tile_proof::box_elem_slot_and_loc_spec);
                assert(q == 0);
                assert(0int * bwi == 0int) by (nonlinear_arith);
                let _ = fetched_tiles@[0];
            };
        }
        return Ok(out);
    }

    let (sub_strides, max_tile_elems) = opt_meta.unwrap();
    proof {
        reveal(crate::tile_proof::box_packed_tiles_ok_spec);
        reveal(crate::tile_proof::box_slot_elems_spec);
        assert forall|s: int| #![trigger tile_raws[s]] 0 <= s < tile_raws.len() implies
            tile_raws[s].len()
                == crate::tile_proof::box_slot_elems_spec(
                    dir.shape@, plan.tc_lo@, plan.sub_grid@, dir.clamped_sc@, s as nat,
                )
        by {
            let _ = plan.tile_clipped_shapes_spec()[s];
            crate::order::lemma_shape_prod_eq_suffix_prod(plan.tile_clipped_shapes_spec()[s]);
        };
        assert((plan.num_elems as nat) * (bw as nat) <= isize::MAX as nat) by (nonlinear_arith)
            requires plan.num_elems <= (isize::MAX as usize) / bw, 1 <= bw <= 8;
    }

    let out = crate::tile_proof::gather_box_rows_from_packed(
        packed_tiles.as_slice(),
        dir.dtype,
        dir.shape.as_slice(),
        plan.box_start.as_slice(),
        plan.box_shape.as_slice(),
        plan.tc_lo.as_slice(),
        plan.sub_grid.as_slice(),
        sub_strides.as_slice(),
        dir.clamped_sc.as_slice(),
        plan.num_elems,
        max_tile_elems,
        Ghost(tile_raws),
    );

    proof {
        let elems = crate::tile_proof::box_gathered_elems_spec(
            dir.shape@,
            plan.box_start@,
            plan.box_shape@,
            plan.tc_lo@,
            plan.sub_grid@,
            dir.clamped_sc@,
            tile_raws,
            plan.num_elems,
        );
        let def_nd_s = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
        assert forall|q: int|
            #![trigger elem_u64_at_spec(out@, dir.dtype_spec(), q)]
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
            (slot as int) < fetched_tiles@.len()
            && ({
                let tile_raw = crate::lp_decode::spec_decode_one_subchunk_seq(
                    fetched_tiles@[slot as int]@,
                    plan.tile_clipped_shapes_spec()[slot as int],
                    dir.plan_spec().perm_spec(),
                    dir.plan_spec().groups_spec(),
                    dir.dtype_spec(),
                    dir.nodata_spec(),
                    def_nd_s,
                ).unwrap();
                (loc as int) < tile_raw.len()
                && elem_u64_at_spec(out@, dir.dtype_spec(), q)
                    == (tile_raw[loc as int] & dir.dtype_spec().width_mask_spec())
            })
        }) by {
            lemma_gather_box_elem_at(
                *dir, *plan, fetched_tiles@, tile_raws, elems, out@, default_nodata_bits, q,
            );
        };
    }

    Ok(out)
}

/// Decode ONLY the fetched intersecting sub-chunk byte slices referenced by `plan` and gather
/// the contiguous box `[box_start..+box_shape)` in row-major little-endian byte order
/// (using automatic grain-scaled parallelism).
pub fn gather_box_partial_decode(
    dir: &ChunkDirectory,
    plan: &BoxPartialDecodePlan,
    fetched_tiles: &[&[u8]],
) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        match res {
            Ok(out) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                box_plan_geom_wf_spec(*plan, *dir)
                && out@.len() == plan.num_elems_spec() * dir.dtype_spec().byte_width_spec()
                && fetched_tiles@.len() == plan.tile_ids_spec().len()
                && plan.tile_clipped_shapes_spec().len() == plan.tile_ids_spec().len()
                && (forall|slot: int| #![trigger fetched_tiles@[slot]] 0 <= slot < fetched_tiles@.len() ==>
                    crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).is_some())
                && (forall|q: int|
                    #![trigger elem_u64_at_spec(out@, dir.dtype_spec(), q)]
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
                        (slot as int) < fetched_tiles@.len()
                        && ({
                            let tile_raw = crate::lp_decode::spec_decode_one_subchunk_seq(
                                fetched_tiles@[slot as int]@,
                                plan.tile_clipped_shapes_spec()[slot as int],
                                dir.plan_spec().perm_spec(),
                                dir.plan_spec().groups_spec(),
                                dir.dtype_spec(),
                                dir.nodata_spec(),
                                def_nd,
                            ).unwrap();
                            (loc as int) < tile_raw.len()
                            && elem_u64_at_spec(out@, dir.dtype_spec(), q)
                                == (tile_raw[loc as int] & dir.dtype_spec().width_mask_spec())
                        })
                    }))
            }
            Err(_) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                !box_plan_geom_wf_spec(*plan, *dir)
                || fetched_tiles@.len() != plan.tile_ids_spec().len()
                || plan.tile_clipped_shapes_spec().len() != plan.tile_ids_spec().len()
                || (exists|slot: int| #![trigger fetched_tiles@[slot]]
                    0 <= slot < fetched_tiles@.len()
                    && slot < plan.tile_clipped_shapes_spec().len()
                    && crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).is_none())
            }
        },
{
    gather_box_partial_decode_with_threads(dir, plan, fetched_tiles, 0)
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(60))]
#[allow(clippy::too_many_arguments)]
pub(crate) proof fn lemma_box_slot_matches_global_tile(
    shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    box_start: Seq<usize>,
    box_shape: Seq<usize>,
    tc_lo: Seq<usize>,
    sub_grid: Seq<usize>,
    qn: nat,
    slot: nat,
    loc: nat,
    tid: nat,
    g_q: nat,
)
    requires
        1 <= shape.len() <= 15,
        grid.len() == shape.len(),
        clamped_sc.len() == shape.len(),
        box_start.len() == shape.len(),
        box_shape.len() == shape.len(),
        tc_lo.len() == shape.len(),
        sub_grid.len() == shape.len(),
        forall|d: int| #![trigger shape[d]] 0 <= d < shape.len() ==> (
            shape[d] >= 1
            && 1 <= clamped_sc[d] <= shape[d]
            && grid[d] >= 1
            && grid[d] as nat == ((shape[d] - 1) as nat) / (clamped_sc[d] as nat) + 1
            && box_shape[d] >= 1
            && (box_start[d] as nat) + (box_shape[d] as nat) <= shape[d] as nat
            && tc_lo[d] == box_start[d] / clamped_sc[d]
            && sub_grid[d] >= 1
            && (tc_lo[d] as nat) + (sub_grid[d] as nat) - 1
                == (((box_start[d] as nat) + (box_shape[d] as nat) - 1) as nat)
                    / (clamped_sc[d] as nat)
        ),
        qn < crate::order::shape_suffix_prod(box_shape, 0),
        (slot, loc) == crate::tile_proof::box_elem_slot_and_loc_spec(
            shape, box_start, box_shape, tc_lo, sub_grid, clamped_sc, qn as int,
        ),
        tid == crate::order::dot_from(
            Seq::new(shape.len(), |d: int|
                (tc_lo[d] as nat) + crate::order::coord_at(slot, sub_grid, d)
            ),
            Seq::new(shape.len(), |d: int| crate::order::shape_suffix_prod(grid, d + 1)),
            0,
        ),
        g_q == coord_to_flat_spec(
            crate::tile_proof::box_global_coord_spec(box_start, box_shape, qn),
            shape,
        ),
    ensures
        slot < crate::order::shape_suffix_prod(sub_grid, 0),
        g_q < crate::order::shape_suffix_prod(shape, 0),
        tid == crate::tile_proof::elem_tile_id_spec(shape, grid, clamped_sc, g_q),
        loc == crate::tile_proof::tile_local_idx_spec(
            shape,
            crate::tile_proof::grid_tile_origin_spec(grid, clamped_sc, tid),
            crate::tile_proof::grid_tile_clipped_spec(shape, grid, clamped_sc, tid),
            g_q,
        ),
{
    reveal(crate::tile_proof::box_elem_slot_and_loc_spec);
    let ndim = shape.len();
    let coord_q = crate::tile_proof::box_global_coord_spec(box_start, box_shape, qn);
    assert(coord_q.len() == ndim);
    let sub_tc = Seq::new(ndim, |d: int|
        (crate::tile_proof::nat_div(coord_q[d] as nat, clamped_sc[d] as nat)
            - (tc_lo[d] as nat)) as nat
    );
    assert forall|d: int| 0 <= d < ndim implies #[trigger] box_shape[d] >= 1 by {
        let _ = shape[d];
    };
    assert forall|d: int| 0 <= d < ndim implies (
        #[trigger] sub_grid[d] >= 1
        && sub_tc[d] < sub_grid[d]
        && coord_q[d] < shape[d]
    ) by {
        let _ = shape[d];
        crate::order::lemma_suffix_prod_pos(box_shape, d + 1);
        let bc = crate::order::coord_at(qn, box_shape, d);
        lemma_box_axis_div_mod_props(
            box_start[d] as nat, box_shape[d] as nat, bc, clamped_sc[d] as nat,
            shape[d] as nat, tc_lo[d] as nat, sub_grid[d] as nat,
        );
        assert(coord_q[d] as nat == (box_start[d] as nat) + bc);
    };
    crate::order::lemma_mixed_radix_decode(sub_tc, sub_grid, 0);

    let cn = Seq::new(ndim, |d: int| coord_q[d] as nat);
    assert forall|d: int| 0 <= d < ndim implies shape[d] >= 1 && cn[d] < shape[d] as nat by {
        let _ = sub_grid[d];
    };
    crate::order::lemma_mixed_radix_decode(cn, shape, 0);
    assert(g_q < crate::order::shape_suffix_prod(shape, 0));

    let tcn = Seq::new(ndim, |d: int| crate::tile_proof::nat_div(coord_q[d] as nat, clamped_sc[d] as nat));
    let lcn = Seq::new(ndim, |d: int| crate::tile_proof::nat_mod(coord_q[d] as nat, clamped_sc[d] as nat));
    let slot_tc = Seq::new(ndim, |d: int|
        (tc_lo[d] as nat) + crate::order::coord_at(slot, sub_grid, d)
    );
    assert forall|d: int| 0 <= d < ndim implies (
        #[trigger] grid[d] >= 1
        && tcn[d] < grid[d] as nat
        && slot_tc[d] == tcn[d]
        && crate::order::coord_at(g_q, shape, d) == coord_q[d] as nat
    ) by {
        reveal(crate::tile_proof::nat_div);
        let _ = shape[d];
        let _ = sub_grid[d];
        crate::order::lemma_suffix_prod_pos(box_shape, d + 1);
        let bc = crate::order::coord_at(qn, box_shape, d);
        lemma_box_axis_div_mod_props(
            box_start[d] as nat, box_shape[d] as nat, bc, clamped_sc[d] as nat,
            shape[d] as nat, tc_lo[d] as nat, sub_grid[d] as nat,
        );
        let fd = shape[d] as nat;
        let sd = clamped_sc[d] as nat;
        let cd = coord_q[d] as nat;
        assert(cn[d] == cd);
        assert(crate::order::coord_at(g_q, shape, d) == cn[d]);
        assert(cd / sd <= ((fd - 1) as nat) / sd) by (nonlinear_arith)
            requires cd < fd, fd >= 1, sd >= 1;
        assert(crate::order::coord_at(slot, sub_grid, d) == sub_tc[d]);
        assert((tc_lo[d] as nat) + sub_tc[d] == tcn[d]) by (nonlinear_arith)
            requires
                tc_lo[d] as nat <= tcn[d],
                sub_tc[d] == (tcn[d] - (tc_lo[d] as nat)) as nat;
    };
    assert(slot_tc =~= tcn);
    crate::order::lemma_mixed_radix_decode(tcn, grid, 0);
    reveal(crate::tile_proof::elem_tile_id_spec);
    let spec_tc = Seq::new(ndim, |d: int|
        crate::tile_proof::nat_div(crate::order::coord_at(g_q, shape, d), clamped_sc[d] as nat)
    );
    assert forall|d: int| 0 <= d < ndim implies spec_tc[d] == tcn[d] by {
        let _ = grid[d];
    };
    assert(spec_tc =~= tcn);
    assert(tid == crate::tile_proof::elem_tile_id_spec(shape, grid, clamped_sc, g_q));

    let orig = crate::tile_proof::grid_tile_origin_spec(grid, clamped_sc, tid);
    let spec_clip = crate::tile_proof::grid_tile_clipped_spec(shape, grid, clamped_sc, tid);
    let slot_clip = crate::tile_proof::box_slot_clipped_spec(shape, tc_lo, sub_grid, clamped_sc, slot);
    assert forall|d: int| 0 <= d < ndim implies (
        #[trigger] spec_clip[d] >= 1
        && slot_clip[d] == spec_clip[d]
        && lcn[d] < spec_clip[d] as nat
        && (coord_q[d] as nat) == (orig[d] as nat) + lcn[d]
    ) by {
        reveal(crate::tile_proof::nat_div);
        reveal(crate::tile_proof::nat_mod);
        let _ = shape[d];
        let _ = grid[d];
        let _ = sub_grid[d];
        crate::order::lemma_suffix_prod_pos(box_shape, d + 1);
        let bc = crate::order::coord_at(qn, box_shape, d);
        lemma_box_axis_div_mod_props(
            box_start[d] as nat, box_shape[d] as nat, bc, clamped_sc[d] as nat,
            shape[d] as nat, tc_lo[d] as nat, sub_grid[d] as nat,
        );
        assert(crate::order::coord_at(tid, grid, d) == tcn[d]);
        let fd = shape[d] as nat;
        let sd = clamped_sc[d] as nat;
        let cd = coord_q[d] as nat;
        let tcd = tcn[d];
        let lcd = lcn[d];
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(cd as int, sd as int);
        assert(cd == tcd * sd + lcd && tcd * sd <= cd && lcd < fd - tcd * sd) by (nonlinear_arith)
            requires
                cd as int == (sd as int) * (tcd as int) + (lcd as int),
                tcd == cd / sd,
                lcd == cd % sd,
                0 <= lcd < sd,
                cd < fd;
        assert(orig[d] as nat == tcd * sd);
    };
    assert(slot_clip =~= spec_clip);
    crate::order::lemma_mixed_radix_decode(lcn, spec_clip, 0);
    reveal(crate::tile_proof::tile_local_idx_spec);
    let spec_lc = Seq::new(ndim, |d: int|
        (crate::order::coord_at(g_q, shape, d) - (orig[d] as nat)) as nat
    );
    assert forall|d: int| 0 <= d < ndim implies spec_lc[d] == lcn[d] by {
        let _ = grid[d];
        let _ = spec_clip[d];
    };
    assert(spec_lc =~= lcn);
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments)]
proof fn lemma_box_elem_matches_full_at(
    dir: ChunkDirectory,
    plan: BoxPartialDecodePlan,
    box_start: Seq<usize>,
    box_shape: Seq<usize>,
    fetched_tiles: Seq<Seq<u8>>,
    tile_raws: Seq<Seq<u64>>,
    elems: Seq<u64>,
    out: Seq<u8>,
    full_bytes: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    num_elems_full: usize,
    def_nd: u64,
    q: int,
)
    requires
        1 <= shape.len() <= 15,
        dir.wf_spec(),
        dir.num_elems_spec() == num_elems_full,
        num_elems_full > 0,
        dir.dtype_spec() == dtype,
        dir.shape_spec() == shape,
        dir.grid_dims_spec() == grid,
        dir.clamped_sc_spec() == clamped_sc,
        box_plan_matches_spec(plan, dir, box_start, box_shape),
        fetched_tiles.len() == plan.tile_ids_spec().len(),
        forall|slot: int| #![trigger fetched_tiles[slot]] 0 <= slot < fetched_tiles.len() ==>
            crate::lp_decode::spec_decode_one_subchunk_seq(
                fetched_tiles[slot],
                plan.tile_clipped_shapes_spec()[slot],
                dir.plan_spec().perm_spec(),
                dir.plan_spec().groups_spec(),
                dir.dtype_spec(),
                dir.nodata_spec(),
                def_nd,
            ) == Some(tile_raws[plan.tile_ids_spec()[slot] as int]),
        elems == global_elems_seq_spec(tile_raws, shape, grid, clamped_sc, num_elems_full),
        full_bytes == crate::tile_proof::u64_elems_to_le_bytes_spec(elems, dtype),
        0 <= q < plan.num_elems_spec(),
        ({
            let bw = dtype.byte_width_spec() as int;
            let (slot, loc) = crate::tile_proof::box_elem_slot_and_loc_spec(
                shape, box_start, box_shape, plan.tc_lo_spec(), plan.sub_grid_spec(), clamped_sc, q,
            );
            (slot as int) < fetched_tiles.len()
            && ({
                let tile_raw = crate::lp_decode::spec_decode_one_subchunk_seq(
                    fetched_tiles[slot as int],
                    plan.tile_clipped_shapes_spec()[slot as int],
                    dir.plan_spec().perm_spec(),
                    dir.plan_spec().groups_spec(),
                    dir.dtype_spec(),
                    dir.nodata_spec(),
                    def_nd,
                ).unwrap();
                (loc as int) < tile_raw.len()
                && elem_u64_at_spec(out, dtype, q) == (tile_raw[loc as int] & dtype.width_mask_spec())
            })
        }),
    ensures
        ({
            let coord_q = crate::tile_proof::box_global_coord_spec(box_start, box_shape, q as nat);
            let g_q = coord_to_flat_spec(coord_q, shape);
            elem_u64_at_spec(out, dtype, q)
                == elem_u64_at_spec(full_bytes, dtype, g_q as int)
        }),
{
    reveal(box_plan_geom_wf_spec);
    let qn = q as nat;
    let coord_q = crate::tile_proof::box_global_coord_spec(box_start, box_shape, qn);
    let g_q = coord_to_flat_spec(coord_q, shape);
    let (slot, loc) = crate::tile_proof::box_elem_slot_and_loc_spec(
        shape, box_start, box_shape, plan.tc_lo_spec(), plan.sub_grid_spec(), clamped_sc, q,
    );
    let _ = fetched_tiles[slot as int];
    let _ = plan.tile_ids_spec()[slot as int];
    let tid = plan.tile_ids_spec()[slot as int] as nat;
    lemma_box_slot_matches_global_tile(
        shape,
        grid,
        clamped_sc,
        box_start,
        box_shape,
        plan.tc_lo_spec(),
        plan.sub_grid_spec(),
        qn,
        slot,
        loc,
        tid,
        g_q,
    );
    crate::order::lemma_shape_prod_eq_suffix_prod(shape);
    assert(g_q < num_elems_full as nat);
    reveal(global_elem_from_tiles_spec);
    crate::tile_proof::lemma_u64_elems_to_le_bytes_at(elems, dtype, g_q);
}

/// **PUBLIC END-TO-END BOX PARTIAL-DECODE EQUIVALENCE THEOREM**:
/// For ANY valid `LPCodec1` chunk `encoded` decoding via `spec_decode_array(encoded, max_elements)`
/// to `(dtype, shape, full_bytes)`, ANY leading prefix `prefix` parsed via
/// `parse_chunk_directory_prefix` into `dir`, ANY planned box `plan` satisfying `box_plan_matches_spec`
/// (from `plan_box_partial_decode(&dir, box_start, box_shape)`), and `fetched_tiles` containing ONLY
/// the byte slices for `plan.tile_byte_ranges()` (`dir_tile_slice_spec`):
/// 1. `gather_box_partial_decode_with_threads(&dir, &plan, fetched_tiles, num_threads)` MUST succeed (`Ok(out)`).
/// 2. Every gathered element `q in 0..plan.num_elems()` is **bit-for-bit identical** to indexing
///    `full_bytes` at global flat index `coord_to_flat_spec(box_global_coord_spec(box_start, box_shape, q), shape)`!
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(60))]
#[allow(clippy::too_many_arguments)]
pub proof fn lemma_box_partial_decode_matches_full_decode(
    prefix: Seq<u8>,
    encoded: Seq<u8>,
    max_elements: usize,
    dir: ChunkDirectory,
    plan: BoxPartialDecodePlan,
    box_start: Seq<usize>,
    box_shape: Seq<usize>,
    fetched_tiles: Seq<Seq<u8>>,
    gather_res: Result<Vec<u8>, LpcodecError>,
    dtype: Dtype,
    shape: Seq<usize>,
    full_bytes: Seq<u8>,
)
    requires
        prefix.len() <= encoded.len(),
        encoded.subrange(0, prefix.len() as int) =~= prefix,
        spec_decode_array(encoded, max_elements) == Some((dtype, shape, full_bytes)),
        dir.wf_spec(),
        parse_chunk_header_prefix_spec(prefix, max_elements) == Some(dir.to_spec()),
        box_plan_matches_spec(plan, dir, box_start, box_shape),
        fetched_tiles.len() == plan.tile_ids_spec().len(),
        forall|slot: int| #![trigger fetched_tiles[slot]] 0 <= slot < fetched_tiles.len() ==>
            fetched_tiles[slot] =~= dir_tile_slice_spec(encoded, dir.to_spec(), plan.tile_ids_spec()[slot] as nat),
        match gather_res {
            Ok(out) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                out@.len() == plan.num_elems_spec() * dir.dtype_spec().byte_width_spec()
                && plan.tile_clipped_shapes_spec().len() == plan.tile_ids_spec().len()
                && (forall|q: int|
                    #![trigger elem_u64_at_spec(out@, dir.dtype_spec(), q)]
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
                        (slot as int) < fetched_tiles.len()
                        && ({
                            let tile_raw = crate::lp_decode::spec_decode_one_subchunk_seq(
                                fetched_tiles[slot as int],
                                plan.tile_clipped_shapes_spec()[slot as int],
                                dir.plan_spec().perm_spec(),
                                dir.plan_spec().groups_spec(),
                                dir.dtype_spec(),
                                dir.nodata_spec(),
                                def_nd,
                            ).unwrap();
                            (loc as int) < tile_raw.len()
                            && elem_u64_at_spec(out@, dir.dtype_spec(), q)
                                == (tile_raw[loc as int] & dir.dtype_spec().width_mask_spec())
                        })
                    }))
            }
            Err(_) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                !box_plan_geom_wf_spec(plan, dir)
                || fetched_tiles.len() != plan.tile_ids_spec().len()
                || plan.tile_clipped_shapes_spec().len() != plan.tile_ids_spec().len()
                || (exists|slot: int| #![trigger fetched_tiles[slot]]
                    0 <= slot < fetched_tiles.len()
                    && slot < plan.tile_clipped_shapes_spec().len()
                    && crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles[slot],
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
        full_bytes.len() == (dir.num_elems_spec() as nat) * (dtype.byte_width_spec() as nat),
        ({
            let out = gather_res.unwrap()@;
            out.len() == plan.num_elems_spec() * dtype.byte_width_spec()
            && forall|q: int| #![trigger elem_u64_at_spec(out, dtype, q)]
                0 <= q < plan.num_elems_spec() ==> ({
                    let coord_q = crate::tile_proof::box_global_coord_spec(box_start, box_shape, q as nat);
                    let g_q = coord_to_flat_spec(coord_q, shape);
                    elem_u64_at_spec(out, dtype, q)
                        == elem_u64_at_spec(full_bytes, dtype, g_q as int)
                })
        }),
{
    reveal(box_plan_geom_wf_spec);
    reveal(spec_decode_array);
    let fdir = parse_chunk_header_spec(encoded, max_elements).unwrap();
    lemma_prefix_dir_agrees_with_full_chunk(prefix, encoded, max_elements);
    let pdir = dir.to_spec();
    assert(pdir.dtype == dtype && pdir.shape == shape);
    if fdir.num_elems == 0 {
        assert(0nat * (dtype.byte_width_spec() as nat) == 0nat) by (nonlinear_arith);
        assert(plan.num_elems_spec() == 0);
        assert(plan.tile_ids_spec().len() == 0);
        assert(gather_res.is_ok());
        return;
    }

    let clamped_sc = crate::tile_proof::clamped_sc_spec(fdir.shape, fdir.sc_shape);
    let grid = crate::tile_proof::grid_dims_spec(fdir.shape, fdir.sc_shape);
    let def_nd = crate::lp_encode::default_nodata_bits_spec(fdir.dtype, fdir.nodata);
    let tile_raws = decode_all_subchunks_spec(
        encoded, fdir.data_offset, fdir.sc_lens, fdir.shape, grid, clamped_sc,
        fdir.perm, fdir.groups, fdir.dtype, fdir.nodata, def_nd,
        Seq::empty(), 0,
    ).unwrap();
    assert forall|slot: int| #![trigger fetched_tiles[slot]] 0 <= slot < fetched_tiles.len() implies
        crate::lp_decode::spec_decode_one_subchunk_seq(
            fetched_tiles[slot],
            plan.tile_clipped_shapes_spec()[slot],
            dir.plan_spec().perm_spec(),
            dir.plan_spec().groups_spec(),
            dir.dtype_spec(),
            dir.nodata_spec(),
            def_nd,
        ) == Some(tile_raws[plan.tile_ids_spec()[slot] as int])
    by {
        let tid = plan.tile_ids_spec()[slot] as nat;
        let _ = plan.tile_ids_spec()[slot];
        assert(tid < fdir.sc_lens.len());
        assert(plan.tile_clipped_shapes_spec()[slot] =~= crate::tile_proof::grid_tile_clipped_spec(
            fdir.shape, grid, clamped_sc, tid,
        ));
        let off = (fdir.data_offset as nat) + seq_usize_prefix_sum(fdir.sc_lens, tid as int);
        let sc_len = fdir.sc_lens[tid as int];
        if fdir.sc_lens.len() == 1 {
            assert(tid == 0);
            assert(off == fdir.data_offset as nat);
            assert(fdir.data_offset + sc_len == encoded.len());
            assert(fetched_tiles[slot] =~= encoded.subrange(off as int, (off + (sc_len as nat)) as int));
        } else {
            assert(pdir.sc_lens =~= fdir.sc_lens);
            assert(fetched_tiles[slot] =~= encoded.subrange(off as int, (off + (sc_len as nat)) as int));
        }
        lemma_decode_all_subchunks_at(
            encoded, fdir.data_offset, fdir.sc_lens, fdir.shape, grid, clamped_sc,
            fdir.perm, fdir.groups, fdir.dtype, fdir.nodata, def_nd,
            Seq::empty(), 0, tile_raws, tid as int,
        );
    };
    assert(gather_res.is_ok());
    let out = gather_res.unwrap()@;
    let elems = global_elems_seq_spec(tile_raws, fdir.shape, grid, clamped_sc, fdir.num_elems);
    crate::tile_proof::lemma_u64_elems_to_le_bytes_len(elems, dtype);
    assert(full_bytes.len() == (fdir.num_elems as nat) * (dtype.byte_width_spec() as nat));

    if plan.num_elems_spec() == 0 {
        return;
    }

    let bw = dtype.byte_width_spec() as int;
    let ndim = shape.len();
    if ndim == 0 {
        assert(plan.num_elems_spec() == 1);
        let _ = plan.tile_ids_spec()[0];
        let _ = fetched_tiles[0];
        assert(fdir.sc_lens.len() == 1);
        assert(plan.tile_ids_spec()[0] == 0);
        let coord_0 = crate::tile_proof::box_global_coord_spec(box_start, box_shape, 0nat);
        assert(coord_0.len() == 0);
        assert(coord_to_flat_spec(coord_0, shape) == 0nat);
        reveal(crate::tile_proof::box_elem_slot_and_loc_spec);
        let (slot0, loc0) = crate::tile_proof::box_elem_slot_and_loc_spec(
            dir.shape_spec(),
            plan.box_start_spec(),
            plan.box_shape_spec(),
            plan.tc_lo_spec(),
            plan.sub_grid_spec(),
            dir.clamped_sc_spec(),
            0int,
        );
        assert(slot0 == 0nat && loc0 == 0nat);
        reveal(global_elem_from_tiles_spec);
        reveal(crate::tile_proof::tile_local_idx_spec);
        reveal(crate::tile_proof::elem_tile_id_spec);
        assert(crate::tile_proof::elem_tile_id_spec(shape, grid, clamped_sc, 0nat) == 0nat);
        assert(crate::tile_proof::tile_local_idx_spec(
            shape,
            crate::tile_proof::grid_tile_origin_spec(grid, clamped_sc, 0nat),
            crate::tile_proof::grid_tile_clipped_spec(shape, grid, clamped_sc, 0nat),
            0nat,
        ) == 0nat);
        crate::tile_proof::lemma_u64_elems_to_le_bytes_at(elems, dtype, 0nat);
        assert forall|q: int| #![trigger elem_u64_at_spec(out, dtype, q)]
            0 <= q < plan.num_elems_spec()
        implies ({
            let coord_q = crate::tile_proof::box_global_coord_spec(box_start, box_shape, q as nat);
            let g_q = coord_to_flat_spec(coord_q, shape);
            elem_u64_at_spec(out, dtype, q)
                == elem_u64_at_spec(full_bytes, dtype, g_q as int)
        }) by {
            reveal(crate::tile_proof::box_elem_slot_and_loc_spec);
            assert(q == 0);
            let _ = elem_u64_at_spec(out, dir.dtype_spec(), 0);
            assert(0int * bw == 0int) by (nonlinear_arith);
        };
        return;
    }

    assert forall|q: int| #![trigger elem_u64_at_spec(out, dtype, q)]
        0 <= q < plan.num_elems_spec()
    implies ({
        let coord_q = crate::tile_proof::box_global_coord_spec(box_start, box_shape, q as nat);
        let g_q = coord_to_flat_spec(coord_q, shape);
        elem_u64_at_spec(out, dtype, q)
            == elem_u64_at_spec(full_bytes, dtype, g_q as int)
    }) by {
        let _ = elem_u64_at_spec(out, dir.dtype_spec(), q);
        lemma_box_elem_matches_full_at(
            dir,
            plan,
            box_start,
            box_shape,
            fetched_tiles,
            tile_raws,
            elems,
            out,
            full_bytes,
            dtype,
            shape,
            grid,
            clamped_sc,
            fdir.num_elems,
            def_nd,
            q,
        );
    };
}

// =========================================================================
// Reader-Side `out_dtype` Rounding & Single-Tile Streaming Helpers
// =========================================================================

#[cfg(verus_only)]
pub use crate::decode_as::{
    lemma_box_partial_decode_as_matches_full_decode_as,
    lemma_partial_decode_as_matches_full_decode_as,
    lemma_spec_decode_array_as_identity,
    spec_decode_array_as,
};

/// Coordinates and byte location of a single ND sub-chunk inside a `ChunkDirectory`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubchunkTileMeta {
    pub tile_index: usize,
    pub origin: Vec<usize>,
    pub shape: Vec<usize>,
    pub byte_offset: usize,
    /// Compressed byte length (`0` when `dir` was parsed via `parse_chunk_directory_prefix`
    /// on a single-subchunk chunk whose payload extends to end-of-chunk).
    pub byte_len: usize,
}

/// Overlap geometry for one intersecting sub-chunk slot in a `BoxPartialDecodePlan`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoxTileOverlap {
    pub slot: usize,
    pub tile_index: usize,
    pub tile_origin: Vec<usize>,
    pub tile_shape: Vec<usize>,
    pub box_local_origin: Vec<usize>,
    pub tile_local_origin: Vec<usize>,
    pub overlap_shape: Vec<usize>,
}

/// Decode an `LPCodec1` chunk directly into `out_spec.out_dtype` sub-chunk by sub-chunk inside
/// L1/L3 scratch (`O(threads * sc_bytes)`), never allocating a full-chunk intermediate buffer in
/// the stored wire `dtype`.
pub fn decode_array_as(
    encoded: &[u8],
    max_elements: usize,
    out_spec: DecodeOutputSpec,
) -> (res: Result<DecodedArray, LpcodecError>)
    ensures
        match res {
            Ok(arr) => {
                arr.dtype == out_spec.out_dtype
                && arr.data@.len() <= max_elements * out_spec.out_dtype.byte_width_spec()
                && arr.data@.len() <= isize::MAX as usize
                && crate::decode_as::spec_decode_array_as(encoded@, max_elements, out_spec)
                    == Some((arr.dtype, arr.shape@, arr.data@))
            }
            Err(_) => {
                crate::decode_as::spec_decode_array_as(encoded@, max_elements, out_spec).is_none()
            }
        },
{
    crate::decode_as::decode_array_as_exec(encoded, max_elements, 0, out_spec)
}

/// Decode an `LPCodec1` chunk directly into `out_spec.out_dtype` with explicit thread-count control
/// (`0` = automatic `available_parallelism()`, `1` = single-threaded, `N >= 2` = up to `N` threads).
/// Output is 100% byte-for-bit identical across all thread counts, including `RoundingMode::Stochastic`.
pub fn decode_array_as_with_threads(
    encoded: &[u8],
    max_elements: usize,
    num_threads: usize,
    out_spec: DecodeOutputSpec,
) -> (res: Result<DecodedArray, LpcodecError>)
    ensures
        match res {
            Ok(arr) => {
                arr.dtype == out_spec.out_dtype
                && arr.data@.len() <= max_elements * out_spec.out_dtype.byte_width_spec()
                && arr.data@.len() <= isize::MAX as usize
                && crate::decode_as::spec_decode_array_as(encoded@, max_elements, out_spec)
                    == Some((arr.dtype, arr.shape@, arr.data@))
            }
            Err(_) => {
                crate::decode_as::spec_decode_array_as(encoded@, max_elements, out_spec).is_none()
            }
        },
{
    crate::decode_as::decode_array_as_exec(encoded, max_elements, num_threads, out_spec)
}

/// Gather point coordinates directly into `out_spec.out_dtype` using automatic parallelism.
pub fn gather_partial_decode_as(
    dir: &ChunkDirectory,
    plan: &PartialDecodePlan,
    fetched_tiles: &[&[u8]],
    out_spec: DecodeOutputSpec,
) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        match res {
            Ok(out) => {
                let out_dtype = out_spec.out_dtype;
                let out_bw = out_dtype.byte_width_spec() as int;
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                out_spec.is_supported_from_spec(dir.dtype_spec())
                && out@.len() == plan.num_reqs_spec() * out_dtype.byte_width_spec()
                && fetched_tiles@.len() == plan.tile_ids_spec().len()
                && (forall|slot: int| #![trigger fetched_tiles@[slot]] 0 <= slot < fetched_tiles@.len() ==>
                    crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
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
                    let tid = plan.tile_ids_spec()[slot] as u64;
                    let tile_raw = crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).unwrap();
                    0 <= slot < fetched_tiles@.len()
                    && 0 <= loc < tile_raw.len()
                    && le_bytes_to_u64_spec(out@, out_dtype, r * out_bw)
                        == crate::cast::spec_cast_elem(
                            dir.dtype_spec(),
                            out_spec,
                            dir.nodata_spec(),
                            tile_raw[loc],
                            crate::cast::rounding_rand_u64_spec(out_spec.rounding, tid, loc as nat),
                        )
                }))
            }
            Err(_) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                let out_bw = out_spec.out_dtype.byte_width_spec();
                !out_spec.is_supported_from_spec(dir.dtype_spec())
                || !dir.plan_spec().wf(dir.shape_spec().len())
                || plan.num_reqs_spec() > (isize::MAX as usize) / out_bw
                || fetched_tiles@.len() != plan.tile_ids_spec().len()
                || plan.tile_clipped_shapes_spec().len() != plan.tile_ids_spec().len()
                || plan.req_tile_slots_spec().len() != plan.num_reqs_spec()
                || plan.req_local_flats_spec().len() != plan.num_reqs_spec()
                || (exists|slot: int| #![trigger fetched_tiles@[slot]] 0 <= slot < fetched_tiles@.len()
                    && (plan.tile_clipped_shapes_spec()[slot].len() != dir.shape_spec().len()
                        || crate::lp_decode::spec_decode_one_subchunk_seq(
                            fetched_tiles@[slot]@,
                            plan.tile_clipped_shapes_spec()[slot],
                            dir.plan_spec().perm_spec(),
                            dir.plan_spec().groups_spec(),
                            dir.dtype_spec(),
                            dir.nodata_spec(),
                            def_nd,
                        ).is_none()))
                || (exists|r: int| #![trigger plan.req_tile_slots_spec()[r]] 0 <= r < plan.num_reqs_spec() && ({
                    let slot = plan.req_tile_slots_spec()[r] as int;
                    slot >= fetched_tiles@.len()
                    || match crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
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
{
    crate::decode_as::gather_partial_decode_as_exec(dir, plan, fetched_tiles, 0, out_spec)
}

/// Gather point coordinates directly into `out_spec.out_dtype` with explicit thread-count control.
pub fn gather_partial_decode_as_with_threads(
    dir: &ChunkDirectory,
    plan: &PartialDecodePlan,
    fetched_tiles: &[&[u8]],
    num_threads: usize,
    out_spec: DecodeOutputSpec,
) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        match res {
            Ok(out) => {
                let out_dtype = out_spec.out_dtype;
                let out_bw = out_dtype.byte_width_spec() as int;
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                out_spec.is_supported_from_spec(dir.dtype_spec())
                && out@.len() == plan.num_reqs_spec() * out_dtype.byte_width_spec()
                && fetched_tiles@.len() == plan.tile_ids_spec().len()
                && (forall|slot: int| #![trigger fetched_tiles@[slot]] 0 <= slot < fetched_tiles@.len() ==>
                    crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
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
                    let tid = plan.tile_ids_spec()[slot] as u64;
                    let tile_raw = crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).unwrap();
                    0 <= slot < fetched_tiles@.len()
                    && 0 <= loc < tile_raw.len()
                    && le_bytes_to_u64_spec(out@, out_dtype, r * out_bw)
                        == crate::cast::spec_cast_elem(
                            dir.dtype_spec(),
                            out_spec,
                            dir.nodata_spec(),
                            tile_raw[loc],
                            crate::cast::rounding_rand_u64_spec(out_spec.rounding, tid, loc as nat),
                        )
                }))
            }
            Err(_) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                let out_bw = out_spec.out_dtype.byte_width_spec();
                !out_spec.is_supported_from_spec(dir.dtype_spec())
                || !dir.plan_spec().wf(dir.shape_spec().len())
                || plan.num_reqs_spec() > (isize::MAX as usize) / out_bw
                || fetched_tiles@.len() != plan.tile_ids_spec().len()
                || plan.tile_clipped_shapes_spec().len() != plan.tile_ids_spec().len()
                || plan.req_tile_slots_spec().len() != plan.num_reqs_spec()
                || plan.req_local_flats_spec().len() != plan.num_reqs_spec()
                || (exists|slot: int| #![trigger fetched_tiles@[slot]] 0 <= slot < fetched_tiles@.len()
                    && (plan.tile_clipped_shapes_spec()[slot].len() != dir.shape_spec().len()
                        || crate::lp_decode::spec_decode_one_subchunk_seq(
                            fetched_tiles@[slot]@,
                            plan.tile_clipped_shapes_spec()[slot],
                            dir.plan_spec().perm_spec(),
                            dir.plan_spec().groups_spec(),
                            dir.dtype_spec(),
                            dir.nodata_spec(),
                            def_nd,
                        ).is_none()))
                || (exists|r: int| #![trigger plan.req_tile_slots_spec()[r]] 0 <= r < plan.num_reqs_spec() && ({
                    let slot = plan.req_tile_slots_spec()[r] as int;
                    slot >= fetched_tiles@.len()
                    || match crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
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
{
    crate::decode_as::gather_partial_decode_as_exec(dir, plan, fetched_tiles, num_threads, out_spec)
}

/// Gather an axis-aligned box directly into `out_spec.out_dtype` using automatic parallelism.
pub fn gather_box_partial_decode_as(
    dir: &ChunkDirectory,
    plan: &BoxPartialDecodePlan,
    fetched_tiles: &[&[u8]],
    out_spec: DecodeOutputSpec,
) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        match res {
            Ok(out) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                let out_dtype = out_spec.out_dtype;
                out_spec.is_supported_from_spec(dir.dtype_spec())
                && box_plan_geom_wf_spec(*plan, *dir)
                && out@.len() == plan.num_elems_spec() * out_dtype.byte_width_spec()
                && fetched_tiles@.len() == plan.tile_ids_spec().len()
                && plan.tile_clipped_shapes_spec().len() == plan.tile_ids_spec().len()
                && (forall|slot: int| #![trigger fetched_tiles@[slot]] 0 <= slot < fetched_tiles@.len() ==>
                    crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).is_some())
                && (forall|q: int|
                    #![trigger elem_u64_at_spec(out@, out_dtype, q)]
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
                        (slot as int) < fetched_tiles@.len()
                        && ({
                            let tid = plan.tile_ids_spec()[slot as int] as u64;
                            let tile_raw = crate::lp_decode::spec_decode_one_subchunk_seq(
                                fetched_tiles@[slot as int]@,
                                plan.tile_clipped_shapes_spec()[slot as int],
                                dir.plan_spec().perm_spec(),
                                dir.plan_spec().groups_spec(),
                                dir.dtype_spec(),
                                dir.nodata_spec(),
                                def_nd,
                            ).unwrap();
                            (loc as int) < tile_raw.len()
                            && elem_u64_at_spec(out@, out_dtype, q)
                                == crate::cast::spec_cast_elem(
                                    dir.dtype_spec(),
                                    out_spec,
                                    dir.nodata_spec(),
                                    tile_raw[loc as int],
                                    crate::cast::rounding_rand_u64_spec(out_spec.rounding, tid, loc),
                                )
                        })
                    }))
            }
            Err(_) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                let out_bw = out_spec.out_dtype.byte_width_spec();
                !out_spec.is_supported_from_spec(dir.dtype_spec())
                || !box_plan_geom_wf_spec(*plan, *dir)
                || plan.num_elems_spec() > (isize::MAX as usize) / out_bw
                || (plan.num_elems_spec() > 0
                    && dir.shape_spec().len() >= 1
                    && crate::order::shape_suffix_prod(dir.shape_spec(), 0) * (out_bw as nat) > isize::MAX as nat)
                || fetched_tiles@.len() != plan.tile_ids_spec().len()
                || plan.tile_clipped_shapes_spec().len() != plan.tile_ids_spec().len()
                || (exists|slot: int| #![trigger fetched_tiles@[slot]]
                    0 <= slot < fetched_tiles@.len()
                    && slot < plan.tile_clipped_shapes_spec().len()
                    && crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).is_none())
            }
        },
{
    crate::decode_as::gather_box_partial_decode_as_exec(dir, plan, fetched_tiles, 0, out_spec)
}

/// Gather an axis-aligned box directly into `out_spec.out_dtype` with explicit thread-count control.
pub fn gather_box_partial_decode_as_with_threads(
    dir: &ChunkDirectory,
    plan: &BoxPartialDecodePlan,
    fetched_tiles: &[&[u8]],
    num_threads: usize,
    out_spec: DecodeOutputSpec,
) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        match res {
            Ok(out) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                let out_dtype = out_spec.out_dtype;
                out_spec.is_supported_from_spec(dir.dtype_spec())
                && box_plan_geom_wf_spec(*plan, *dir)
                && out@.len() == plan.num_elems_spec() * out_dtype.byte_width_spec()
                && fetched_tiles@.len() == plan.tile_ids_spec().len()
                && plan.tile_clipped_shapes_spec().len() == plan.tile_ids_spec().len()
                && (forall|slot: int| #![trigger fetched_tiles@[slot]] 0 <= slot < fetched_tiles@.len() ==>
                    crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).is_some())
                && (forall|q: int|
                    #![trigger elem_u64_at_spec(out@, out_dtype, q)]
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
                        (slot as int) < fetched_tiles@.len()
                        && ({
                            let tid = plan.tile_ids_spec()[slot as int] as u64;
                            let tile_raw = crate::lp_decode::spec_decode_one_subchunk_seq(
                                fetched_tiles@[slot as int]@,
                                plan.tile_clipped_shapes_spec()[slot as int],
                                dir.plan_spec().perm_spec(),
                                dir.plan_spec().groups_spec(),
                                dir.dtype_spec(),
                                dir.nodata_spec(),
                                def_nd,
                            ).unwrap();
                            (loc as int) < tile_raw.len()
                            && elem_u64_at_spec(out@, out_dtype, q)
                                == crate::cast::spec_cast_elem(
                                    dir.dtype_spec(),
                                    out_spec,
                                    dir.nodata_spec(),
                                    tile_raw[loc as int],
                                    crate::cast::rounding_rand_u64_spec(out_spec.rounding, tid, loc),
                                )
                        })
                    }))
            }
            Err(_) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                let out_bw = out_spec.out_dtype.byte_width_spec();
                !out_spec.is_supported_from_spec(dir.dtype_spec())
                || !box_plan_geom_wf_spec(*plan, *dir)
                || plan.num_elems_spec() > (isize::MAX as usize) / out_bw
                || (plan.num_elems_spec() > 0
                    && dir.shape_spec().len() >= 1
                    && crate::order::shape_suffix_prod(dir.shape_spec(), 0) * (out_bw as nat) > isize::MAX as nat)
                || fetched_tiles@.len() != plan.tile_ids_spec().len()
                || plan.tile_clipped_shapes_spec().len() != plan.tile_ids_spec().len()
                || (exists|slot: int| #![trigger fetched_tiles@[slot]]
                    0 <= slot < fetched_tiles@.len()
                    && slot < plan.tile_clipped_shapes_spec().len()
                    && crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).is_none())
            }
        },
{
    crate::decode_as::gather_box_partial_decode_as_exec(dir, plan, fetched_tiles, num_threads, out_spec)
}

impl ChunkDirectory {
    /// Compute origin, clipped shape, and byte range metadata for `tile_index` in `O(ndim)`.
    pub fn tile_meta(&self, tile_index: usize) -> (res: Result<SubchunkTileMeta, LpcodecError>)
        ensures
            match res {
                Ok(meta) => {
                    meta.tile_index == tile_index
                    && tile_index < self.sc_lens_spec().len()
                    && meta.origin@.len() == self.shape_spec().len()
                    && meta.shape@.len() == self.shape_spec().len()
                    && meta.byte_len == self.sc_lens_spec()[tile_index as int]
                    && (forall|d: int| 0 <= d < meta.shape@.len() ==>
                        #[trigger] meta.shape@[d] >= 1
                        && (meta.origin@[d] as nat) + (meta.shape@[d] as nat) <= self.shape_spec()[d] as nat)
                    && ((self.wf_spec() && self.shape_spec().len() <= 15) ==> (
                        meta.origin@ =~= crate::tile_proof::grid_tile_origin_spec(
                            self.grid_dims_spec(), self.clamped_sc_spec(), tile_index as nat,
                        )
                        && meta.shape@ =~= crate::tile_proof::grid_tile_clipped_spec(
                            self.shape_spec(), self.grid_dims_spec(), self.clamped_sc_spec(), tile_index as nat,
                        )
                        && meta.byte_offset as nat == (self.data_offset_spec() as nat)
                            + (if self.sc_lens_spec().len() == 1 && self.sc_lens_spec()[0] == 0 {
                                0nat
                            } else {
                                seq_usize_prefix_sum(self.sc_lens_spec(), tile_index as int)
                            })
                    ))
                }
                Err(_) => {
                    !self.wf_spec()
                    || self.shape_spec().len() > 15
                    || tile_index >= self.sc_lens_spec().len()
                }
            },
    {
        crate::decode_as::dir_tile_meta_exec(self, tile_index)
    }

    /// Decode a single sub-chunk `tile_index` from its compressed `tile_bytes` slice into
    /// C-contiguous little-endian bytes of shape `self.tile_meta(tile_index)?.shape`.
    pub fn decode_tile_le(
        &self,
        tile_bytes: &[u8],
        tile_index: usize,
    ) -> (res: Result<Vec<u8>, LpcodecError>)
        ensures
            match res {
                Ok(bytes) => {
                    let def_nd = crate::lp_encode::default_nodata_bits_spec(self.dtype_spec(), self.nodata_spec());
                    tile_index < self.sc_lens_spec().len()
                    && ((self.wf_spec() && self.shape_spec().len() <= 15) ==> ({
                        let clip = crate::tile_proof::grid_tile_clipped_spec(
                            self.shape_spec(), self.grid_dims_spec(), self.clamped_sc_spec(), tile_index as nat,
                        );
                        match crate::lp_decode::spec_decode_one_subchunk_seq(
                            tile_bytes@, clip,
                            self.plan_spec().perm_spec(), self.plan_spec().groups_spec(),
                            self.dtype_spec(), self.nodata_spec(), def_nd,
                        ) {
                            Some(raw) => {
                                let cast_seq = crate::cast::spec_cast_tile_elems(
                                    self.dtype_spec(),
                                    DecodeOutputSpec {
                                        out_dtype: self.dtype_spec(),
                                        rounding: crate::dtype::RoundingMode::NearestEven,
                                        saturate_overflow: false,
                                        nodata_to_nan: false,
                                    },
                                    self.nodata_spec(),
                                    tile_index as u64,
                                    raw,
                                );
                                bytes@ == crate::tile_proof::u64_elems_to_le_bytes_spec(cast_seq, self.dtype_spec())
                            }
                            None => false,
                        }
                    }))
                }
                Err(_) => {
                    let def_nd = crate::lp_encode::default_nodata_bits_spec(self.dtype_spec(), self.nodata_spec());
                    !self.wf_spec()
                    || self.shape_spec().len() > 15
                    || tile_index >= self.sc_lens_spec().len()
                    || crate::lp_decode::spec_decode_one_subchunk_seq(
                        tile_bytes@,
                        crate::tile_proof::grid_tile_clipped_spec(
                            self.shape_spec(), self.grid_dims_spec(), self.clamped_sc_spec(), tile_index as nat,
                        ),
                        self.plan_spec().perm_spec(),
                        self.plan_spec().groups_spec(),
                        self.dtype_spec(),
                        self.nodata_spec(),
                        def_nd,
                    ).is_none()
                }
            },
    {
        crate::decode_as::dir_decode_tile_as_le_exec(
            self,
            tile_bytes,
            tile_index,
            DecodeOutputSpec::new(self.dtype),
        )
    }

    /// Decode a single sub-chunk `tile_index` directly into `out_spec.out_dtype` C-contiguous
    /// little-endian bytes of shape `self.tile_meta(tile_index)?.shape`.
    pub fn decode_tile_as_le(
        &self,
        tile_bytes: &[u8],
        tile_index: usize,
        out_spec: DecodeOutputSpec,
    ) -> (res: Result<Vec<u8>, LpcodecError>)
        ensures
            match res {
                Ok(bytes) => {
                    let def_nd = crate::lp_encode::default_nodata_bits_spec(self.dtype_spec(), self.nodata_spec());
                    out_spec.is_supported_from_spec(self.dtype_spec())
                    && tile_index < self.sc_lens_spec().len()
                    && ((self.wf_spec() && self.shape_spec().len() <= 15) ==> ({
                        let clip = crate::tile_proof::grid_tile_clipped_spec(
                            self.shape_spec(), self.grid_dims_spec(), self.clamped_sc_spec(), tile_index as nat,
                        );
                        match crate::lp_decode::spec_decode_one_subchunk_seq(
                            tile_bytes@, clip,
                            self.plan_spec().perm_spec(), self.plan_spec().groups_spec(),
                            self.dtype_spec(), self.nodata_spec(), def_nd,
                        ) {
                            Some(raw) => {
                                let cast_seq = crate::cast::spec_cast_tile_elems(
                                    self.dtype_spec(), out_spec, self.nodata_spec(), tile_index as u64, raw,
                                );
                                bytes@ == crate::tile_proof::u64_elems_to_le_bytes_spec(cast_seq, out_spec.out_dtype)
                            }
                            None => false,
                        }
                    }))
                }
                Err(_) => {
                    let def_nd = crate::lp_encode::default_nodata_bits_spec(self.dtype_spec(), self.nodata_spec());
                    !out_spec.is_supported_from_spec(self.dtype_spec())
                    || !self.wf_spec()
                    || self.shape_spec().len() > 15
                    || tile_index >= self.sc_lens_spec().len()
                    || crate::lp_decode::spec_decode_one_subchunk_seq(
                        tile_bytes@,
                        crate::tile_proof::grid_tile_clipped_spec(
                            self.shape_spec(), self.grid_dims_spec(), self.clamped_sc_spec(), tile_index as nat,
                        ),
                        self.plan_spec().perm_spec(),
                        self.plan_spec().groups_spec(),
                        self.dtype_spec(),
                        self.nodata_spec(),
                        def_nd,
                    ).is_none()
                }
            },
    {
        crate::decode_as::dir_decode_tile_as_le_exec(self, tile_bytes, tile_index, out_spec)
    }

    /// Decode intersecting slot `slot` of `plan` directly into `out_spec.out_dtype` and crop to
    /// its box intersection `overlap_shape` (returning C-contiguous little-endian bytes).
    pub fn decode_box_slot_overlap_as_le(
        &self,
        plan: &BoxPartialDecodePlan,
        slot: usize,
        tile_bytes: &[u8],
        out_spec: DecodeOutputSpec,
    ) -> (res: Result<(BoxTileOverlap, Vec<u8>), LpcodecError>)
        ensures
            match res {
                Ok((ov, bytes)) => {
                    ov.slot == slot
                    && slot < plan.tile_ids_spec().len()
                    && ov.tile_index == plan.tile_ids_spec()[slot as int]
                    && bytes@.len() as nat
                        == shape_prod_spec(ov.overlap_shape@, ov.overlap_shape@.len() as int)
                            * (out_spec.out_dtype.byte_width_spec() as nat)
                }
                Err(_) => true,
            },
    {
        crate::decode_as::dir_decode_box_slot_overlap_as_le_exec(
            self, plan, slot, tile_bytes, out_spec,
        )
    }
}

impl BoxPartialDecodePlan {
    /// Clipped shapes of each intersecting sub-chunk in sub-grid slot order.
    #[inline]
    pub fn tile_clipped_shapes(&self) -> (res: &[Vec<usize>])
        ensures
            res@.len() == self.tile_clipped_shapes_spec().len(),
    {
        self.tile_clipped_shapes.as_slice()
    }

    /// Compute intersection geometry `(tile_origin, tile_shape, box_local_origin, tile_local_origin, overlap_shape)`
    /// for intersecting sub-chunk slot `slot` (`0..self.tile_ids().len()`).
    pub fn tile_overlap(
        &self,
        dir: &ChunkDirectory,
        slot: usize,
    ) -> (res: Result<BoxTileOverlap, LpcodecError>)
        ensures
            match res {
                Ok(ov) => {
                    ov.slot == slot
                    && slot < self.tile_ids_spec().len()
                    && ov.tile_index == self.tile_ids_spec()[slot as int]
                    && ov.tile_origin@.len() == dir.shape_spec().len()
                    && ov.tile_shape@.len() == dir.shape_spec().len()
                    && ov.box_local_origin@.len() == dir.shape_spec().len()
                    && ov.tile_local_origin@.len() == dir.shape_spec().len()
                    && ov.overlap_shape@.len() == dir.shape_spec().len()
                }
                Err(_) => true,
            },
    {
        crate::decode_as::box_plan_tile_overlap_exec(self, dir, slot)
    }
}

} // verus!
