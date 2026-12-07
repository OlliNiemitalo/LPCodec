//! Formally verified, 100% FPU-free `LPCodecD` (draft) core decoder and ND cascade passes.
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
use crate::bitstream::{bytes_bits, is_bits, lemma_bytes_bits, wbits};
#[cfg(verus_only)]
use crate::cascade_proofs::{
    lemma_ar2_coefs_prefix_roundtrip, read_ar2_coefs_spec, write_ar2_coefs_bits,
};
use crate::dtype::{
    Dtype, NodataValue, checked_num_elements, read_raw_element, write_raw_element,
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

pub const MAGIC: [u8; 8] = *b"LPCodecD";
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

/// Decode one isolated, byte-aligned `LPCodecD` sub-chunk slice into original-order raw element bits.
///
/// Formally verified:
/// 1. 100% panic-free, overflow-free, and FPU-free on arbitrary untrusted slices.
/// 2. Sound and complete against `lp_decode::spec_decode_one_subchunk`.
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
            Ok(out) => {
                out@.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int)
                && crate::lp_decode::spec_decode_one_subchunk(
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
                crate::lp_decode::spec_decode_one_subchunk(
                    sc_bytes@, clipped@, *plan, dtype, nodata, default_nodata_bits,
                ).is_none()
            }
        },
{
    crate::lp_decode::decode_one_subchunk_verified(
        sc_bytes, clipped, plan, dtype, nodata, default_nodata_bits,
    )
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

/// Pure ghost representation of a parsed `LPCodecD` chunk header & directory.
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
    #[cfg(verus_only)]
    pub open spec fn to_spec(&self) -> ChunkHeaderSpec {
        ChunkHeaderSpec {
            dtype: self.dtype,
            shape: self.shape@,
            sc_shape: self.sc_shape@,
            nodata: self.nodata,
            perm: self.plan.perm@,
            groups: self.plan.groups@,
            num_elems: self.num_elems,
            data_offset: self.data_offset,
            sc_lens: self.sc_lens@,
        }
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
        if off > encoded.len() {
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
            if off >= encoded.len() {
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
            if dir_off > encoded.len() || dir_bytes > (encoded.len() - dir_off) as nat {
                None
            } else {
                let lens = Seq::new(num_sc, |si: int| dir_entry_len_spec(encoded, dir_off as int, si, use_u32));
                let dir_end = dir_off + dir_bytes;
                let all_pos = all_lens_pos_spec(lens, num_sc as int);
                let total = seq_usize_prefix_sum(lens, num_sc as int);
                if !all_pos || total > (encoded.len() - dir_end) as nat {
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

/// Parse and validate an `LPCodecD` chunk header and byte-aligned sub-chunk length directory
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
                dir.num_elems <= max_elements
                && dir.plan.wf(dir.shape@.len())
                && dir.sc_shape@.len() == dir.shape@.len()
                && dir.data_offset <= encoded@.len()
                && parse_chunk_header_spec(encoded@, max_elements) == Some(dir.to_spec())
            }
            Err(_) => parse_chunk_header_spec(encoded@, max_elements).is_none(),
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
        1 => Ok(NodataValue::Bits(reader.read_bits(dtype.bit_width())?)),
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
                dir.num_elems <= max_elements
                && dir.plan.wf(dir.shape@.len())
                && dir.sc_shape@.len() == dir.shape@.len()
                && dir.data_offset <= encoded@.len()
                && (require_full_payload ==> parse_subchunk_dir_spec(encoded@, old(reader).pos() as int, mspec) == Some(dir.to_spec()))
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
                require_full_payload ==> parse_subchunk_dir_spec(encoded@, old(reader).pos() as int, mspec).is_none()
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

    let use_u32_lens = if num_subchunks > 1 {
        reader.read_bit()?
    } else {
        false
    };
    let dir_off = reader.align_to_byte_offset()?;

    let (data_off, sc_lens): (usize, Vec<usize>) = if num_subchunks == 1 {
        let mut single: Vec<usize> = Vec::with_capacity(1);
        if require_full_payload {
            if dir_off >= encoded.len() {
                return Err(LpcodecError::TruncatedInput);
            }
            single.push(encoded.len() - dir_off);
        } else {
            single.push(0);
        }
        (dir_off, single)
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
                dir_off <= encoded@.len(),
                dir_bytes as nat == (num_subchunks as nat) * (entry_w as nat),
                dir_bytes <= encoded@.len() - dir_off,
                dir_end == dir_off + dir_bytes,
                dir_end <= encoded@.len(),
                entry_w == (if use_u32_lens { 4usize } else { 2usize }),
                spec_lens =~= Seq::new(num_subchunks as nat, |k: int| dir_entry_len_spec(encoded@, dir_off as int, k, use_u32_lens)),
                lens@.len() == si,
                payload_sum as nat == seq_usize_prefix_sum(lens@, si as int),
                all_lens_pos_spec(spec_lens, si as int),
                forall|k: int| #![trigger lens@[k]] 0 <= k < si ==>
                    lens@[k] >= 1 && lens@[k] == spec_lens[k],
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
            if payload_sum > usize::MAX - len {
                proof {
                    lemma_prefix_sum_eq(lens@, spec_lens, si as int);
                    assert(seq_usize_prefix_sum(spec_lens, (si + 1) as int)
                        == (payload_sum as nat) + (len as nat));
                    lemma_prefix_sum_monotone(spec_lens, (si + 1) as int, num_subchunks as int);
                    assert((encoded@.len() - dir_end) as nat <= usize::MAX as nat);
                }
                return Err(LpcodecError::InvalidHeader("subchunk payload length overflow"));
            }
            let ghost prev_lens = lens@;
            payload_sum += len;
            lens.push(len);
            proof {
                assert(spec_lens[si as int] == len);
                lemma_prefix_sum_push(prev_lens, len);
            }
            si += 1;
        }
        proof {
            assert(lens@ =~= spec_lens);
        }
        if require_full_payload && payload_sum > encoded.len() - dir_end {
            return Err(LpcodecError::TruncatedInput);
        }
        (dir_end, lens)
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
        data_offset: data_off,
        sc_lens,
    })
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
                && (require_full_payload ==> parse_chunk_header_spec(encoded@, max_elements) == Some(dir.to_spec()))
            }
            Err(_) => require_full_payload ==> parse_chunk_header_spec(encoded@, max_elements).is_none(),
        },
{
    proof { reveal(parse_chunk_header_spec); }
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

proof fn lemma_parsed_header_nonempty_props(
    encoded: Seq<u8>,
    max_elements: usize,
    hdr: ChunkHeaderSpec,
)
    requires
        parse_chunk_header_spec(encoded, max_elements) == Some(hdr),
        hdr.num_elems > 0,
    ensures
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
    let ng = crate::bitstream::wbits(bb, (if wbits(bb, 72, 2) == 1 { 74 + (meta.dtype.bit_width_spec() as int) } else { 74 }) + 68 * (wbits(bb, 68, 4) as int), 4);
    let ndim = crate::bitstream::wbits(bb, 68, 4);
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
                if (hdr.num_elems as nat) * (bw as nat) > usize::MAX as nat {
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
proof fn lemma_out_matches_tiles_step(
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

proof fn lemma_out_matches_tiles_finish(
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

/// Decode an `LPCodecD` (draft) chunk buffer, enforcing `max_elements` before allocating output memory.
///
/// Formally verified 100% FPU-free, overflow-free, bounds-safe, panic-free, **sound, AND complete**
/// against the pure mathematical decompressor specification `spec_decode_array`!
pub fn decode_array(encoded: &[u8], max_elements: usize) -> (res: Result<DecodedArray, LpcodecError>)
    ensures
        match res {
            Ok(arr) => {
                arr.data@.len() <= max_elements * arr.dtype.byte_width_spec()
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
    if dir.num_elems > usize::MAX / bw {
        proof {
            assert((dir.num_elems as nat) * (bw as nat) > usize::MAX as nat) by (nonlinear_arith)
                requires bw >= 1, dir.num_elems > usize::MAX / bw;
        }
        return Err(LpcodecError::InvalidHeader("output byte count overflow"));
    }
    proof {
        lemma_parsed_header_nonempty_props(encoded@, max_elements, hdr);
        crate::order::lemma_shape_prod_eq_suffix_prod(dir.shape@);
        assert(dir.num_elems * bw <= usize::MAX) by (nonlinear_arith)
            requires bw >= 1, dir.num_elems <= usize::MAX / bw;
        assert(dir.num_elems * bw <= max_elements * bw) by (nonlinear_arith)
            requires dir.num_elems <= max_elements, bw >= 1;
    }
    let total_bytes = dir.num_elems * bw;
    let mut out = make_u8_zeros(total_bytes);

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
            (dir.num_elems as nat) * (dir.dtype.byte_width_spec() as nat) <= usize::MAX as nat,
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
        let raw_orig = decode_one_subchunk(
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

} // verus!
