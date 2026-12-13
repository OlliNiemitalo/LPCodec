//! Formally verified strip-mined sub-chunk `out_dtype` decoding, partial decoding, and
//! single-tile inspection/decode helpers (`LPCodec1`).
//!
//! Peak transient memory for `decode_array_as_with_threads` is bounded to
//! `num_elems * out_dtype.byte_width() + O(threads * tile_bytes)` — never allocating a
//! full-chunk intermediate buffer in the stored wire `dtype`.

use crate::cast::{cast_elem, cast_tile_elems_in_place, rounding_rand_u64};
#[cfg(verus_only)]
use crate::cast::{rounding_rand_u64_spec, spec_cast_elem, spec_cast_tile_elems};
use crate::decoder::{
    BoxPartialDecodePlan, BoxTileOverlap, ChunkDirectory, DecodeTileMeta, DecodedArray,
    MAX_PAR_DECODE_BATCH_BYTES, MAX_PARTIAL_DECODE_REQS, PartialDecodePlan, SubchunkGrid,
    SubchunkTileMeta, clip_slice, decode_array_with_threads, gather_box_partial_decode_with_threads,
    gather_partial_decode_with_threads, make_tile_coord15, make_u8_zeros, orig_slice,
    parse_chunk_directory, reverse_vec, sat_add_usize_dec, sat_mul_usize_dec, scatter_subchunk_raw,
    shape_product_checked, validate_box_plan_against_dir,
};
#[cfg(verus_only)]
use crate::decoder::{
    box_plan_geom_wf_spec, box_plan_matches_spec, coord_to_flat_spec, decode_all_subchunks_spec,
    dir_tile_slice_spec, elem_u64_at_spec, global_elem_from_tiles_spec, global_elems_seq_spec,
    lemma_box_axis_div_mod_props, lemma_box_plan_geom_wf_gather_props,
    lemma_box_slot_matches_global_tile, lemma_decode_all_subchunks_at,
    lemma_out_matches_tiles_finish, lemma_out_matches_tiles_step,
    lemma_parsed_header_nonempty_props, lemma_prefix_dir_agrees_with_full_chunk,
    lemma_prefix_sum_monotone_pub, lemma_spec_decode_one_subchunk_len,
    out_matches_tiles_before_spec, parse_chunk_header_prefix_spec, parse_chunk_header_spec,
    partial_plan_matches_spec, seq_usize_prefix_sum, spec_decode_array,
};
use crate::dtype::{DecodeOutputSpec, Dtype, NodataValue, write_raw_element};
#[cfg(verus_only)]
use crate::dtype::{le_bytes_to_u64_spec, shape_prod_spec};
use crate::error::LpcodecError;
use crate::float_map::canonical_nan_bits;
use crate::order::compute_strides_checked;
use vstd::prelude::*;

verus! {

/// Complete, pure, total, FPU-free mathematical specification of `decode_array_as`!
#[verifier::opaque]
pub open spec fn spec_decode_array_as(
    encoded: Seq<u8>,
    max_elements: usize,
    out_spec: DecodeOutputSpec,
) -> Option<(Dtype, Seq<usize>, Seq<u8>)> {
    match parse_chunk_header_spec(encoded, max_elements) {
        None => None,
        Some(hdr) => {
            if !out_spec.is_supported_from_spec(hdr.dtype) {
                None
            } else if hdr.num_elems == 0 {
                Some((out_spec.out_dtype, hdr.shape, Seq::empty()))
            } else {
                let out_bw = out_spec.out_dtype.byte_width_spec();
                if (hdr.num_elems as nat) * (out_bw as nat) > isize::MAX as nat {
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
                            let cast_tiles = Seq::new(tile_raws.len(), |si: int| {
                                spec_cast_tile_elems(
                                    hdr.dtype, out_spec, hdr.nodata, si as u64, tile_raws[si],
                                )
                            });
                            let elems = global_elems_seq_spec(
                                cast_tiles, hdr.shape, grid, clamped_sc, hdr.num_elems,
                            );
                            Some((
                                out_spec.out_dtype,
                                hdr.shape,
                                crate::tile_proof::u64_elems_to_le_bytes_spec(elems, out_spec.out_dtype),
                            ))
                        }
                    }
                }
            }
        }
    }
}

/// **THEOREM (Identity Equivalence)**:
/// When `out_spec.out_dtype == hdr.dtype` and `!out_spec.nodata_to_nan || !out_spec.out_dtype.is_float_spec()`,
/// `spec_decode_array_as(encoded, max_elements, out_spec)` is 100% identical to `spec_decode_array(encoded, max_elements)`.
pub proof fn lemma_spec_decode_array_as_identity(
    encoded: Seq<u8>,
    max_elements: usize,
    out_spec: DecodeOutputSpec,
    dir: ChunkDirectory,
)
    requires
        dir.wf_spec(),
        parse_chunk_header_spec(encoded, max_elements) == Some(dir.to_spec()),
        out_spec.out_dtype == dir.dtype_spec(),
        !out_spec.nodata_to_nan || !out_spec.out_dtype.is_float_spec(),
    ensures
        spec_decode_array_as(encoded, max_elements, out_spec)
            == spec_decode_array(encoded, max_elements),
{
    reveal(spec_decode_array_as);
    reveal(spec_decode_array);
    reveal(spec_cast_tile_elems);
    let hdr = dir.to_spec();
    if hdr.num_elems > 0
        && (hdr.num_elems as nat) * (hdr.dtype.byte_width_spec() as nat) <= isize::MAX as nat
    {
        let clamped_sc = crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape);
        let grid = crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape);
        let def_nd = crate::lp_encode::default_nodata_bits_spec(hdr.dtype, hdr.nodata);
        if let Some(tile_raws) = decode_all_subchunks_spec(
            encoded, hdr.data_offset, hdr.sc_lens, hdr.shape, grid, clamped_sc,
            hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, def_nd,
            Seq::empty(), 0,
        ) {
            lemma_parsed_header_nonempty_props(encoded, max_elements, hdr);
            crate::order::lemma_shape_prod_eq_suffix_prod(hdr.shape);
            lemma_decode_all_subchunks_at(
                encoded, hdr.data_offset, hdr.sc_lens, hdr.shape, grid, clamped_sc,
                hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, def_nd,
                Seq::empty(), 0, tile_raws, 0,
            );
            assert forall|d: int| #![trigger hdr.shape[d]] 0 <= d < hdr.shape.len() implies (
                hdr.shape[d] >= 1
                && 1 <= clamped_sc[d] <= hdr.shape[d]
                && grid[d] >= 1
                && grid[d] as nat == ((hdr.shape[d] - 1) as nat) / (clamped_sc[d] as nat) + 1
                && grid[d] as nat == crate::tile_proof::nat_div((hdr.shape[d] - 1) as nat, clamped_sc[d] as nat) + 1
                && ((grid[d] - 1) as nat) * (clamped_sc[d] as nat) < (hdr.shape[d] as nat)
            ) by {
                reveal(crate::tile_proof::nat_div);
                let _ = dir.shape_spec()[d];
                let fm1: nat = (hdr.shape[d] - 1) as nat;
                let sdn: nat = clamped_sc[d] as nat;
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(fm1 as int, sdn as int);
                let q: nat = fm1 / sdn;
                assert(q * sdn <= fm1 && fm1 < hdr.shape[d] as nat) by (nonlinear_arith)
                    requires
                        fm1 as int == (sdn as int) * (q as int) + ((fm1 % sdn) as int),
                        0 <= (fm1 % sdn) < sdn,
                        fm1 == (hdr.shape[d] - 1) as nat,
                        hdr.shape[d] >= 1,
                        sdn >= 1;
            };
            let cast_tiles = Seq::new(tile_raws.len(), |si: int| {
                spec_cast_tile_elems(
                    hdr.dtype, out_spec, hdr.nodata, si as u64, tile_raws[si],
                )
            });
            let e_cast = global_elems_seq_spec(cast_tiles, hdr.shape, grid, clamped_sc, hdr.num_elems);
            let e_orig = global_elems_seq_spec(tile_raws, hdr.shape, grid, clamped_sc, hdr.num_elems);
            let b_cast = crate::tile_proof::u64_elems_to_le_bytes_spec(e_cast, hdr.dtype);
            crate::tile_proof::lemma_u64_elems_to_le_bytes_len(e_cast, hdr.dtype);
            assert forall|g: nat| g < e_orig.len() implies
                #[trigger] le_bytes_to_u64_spec(b_cast, hdr.dtype, (g as int) * (hdr.dtype.byte_width_spec() as int))
                    == (e_orig[g as int] & hdr.dtype.width_mask_spec())
            by {
                reveal(global_elem_from_tiles_spec);
                crate::tile_proof::lemma_u64_elems_to_le_bytes_at(e_cast, hdr.dtype, g);
                crate::tile_proof::lemma_elem_tile_id_bound(hdr.shape, grid, clamped_sc, g);
                let tid = crate::tile_proof::elem_tile_id_spec(hdr.shape, grid, clamped_sc, g);
                let orig_c = crate::tile_proof::grid_tile_origin_spec(grid, clamped_sc, tid);
                let clip_c = crate::tile_proof::grid_tile_clipped_spec(hdr.shape, grid, clamped_sc, tid);
                let k = crate::tile_proof::tile_local_idx_spec(hdr.shape, orig_c, clip_c, g);
                crate::tile_proof::lemma_elem_in_tile_iff_id_eq(hdr.shape, grid, clamped_sc, g, tid);
                crate::tile_proof::lemma_tile_local_global_bijection(hdr.shape, orig_c, clip_c, g);
                lemma_decode_all_subchunks_at(
                    encoded, hdr.data_offset, hdr.sc_lens, hdr.shape, grid, clamped_sc,
                    hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, def_nd,
                    Seq::empty(), 0, tile_raws, tid as int,
                );
                let tr = tile_raws[tid as int];
                lemma_spec_decode_one_subchunk_len(
                    encoded.subrange(
                        ((hdr.data_offset as nat) + seq_usize_prefix_sum(hdr.sc_lens, tid as int)) as int,
                        ((hdr.data_offset as nat) + seq_usize_prefix_sum(hdr.sc_lens, tid as int) + (hdr.sc_lens[tid as int] as nat)) as int,
                    ),
                    clip_c, hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, def_nd, tr,
                );
                crate::order::lemma_shape_prod_eq_suffix_prod(clip_c);
                assert((k as int) < tr.len());
                crate::cast::lemma_cast_elem_width_and_identity(
                    hdr.dtype, out_spec, hdr.nodata, tr[k as int],
                    rounding_rand_u64_spec(out_spec.rounding, tid as u64, k),
                );
            };
            crate::tile_proof::lemma_bytes_eq_u64_elems_pack(b_cast, e_orig, hdr.dtype);
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(40))]
#[allow(clippy::too_many_arguments)]
fn decode_subchunks_as_parallel(
    encoded: &[u8],
    dir: &ChunkDirectory,
    full_strides: &[usize],
    out: &mut Vec<u8>,
    default_nodata_bits: u64,
    eff_threads: usize,
    max_elements: usize,
    out_spec: DecodeOutputSpec,
) -> (res: Result<(), LpcodecError>)
    requires
        dir.wf_spec(),
        dir.num_elems > 0,
        dir.num_elems <= max_elements,
        out_spec.is_supported_from_spec(dir.dtype),
        (dir.num_elems as nat) * (out_spec.out_dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        dir.num_elems as nat == crate::order::shape_suffix_prod(dir.shape@, 0),
        dir.plan.wf(dir.shape@.len()),
        parse_chunk_header_spec(encoded@, max_elements) == Some(dir.to_spec()),
        full_strides@.len() == dir.shape@.len(),
        forall|d: int| 0 <= d < dir.shape@.len() ==>
            #[trigger] full_strides@[d] as nat == crate::order::shape_suffix_prod(dir.shape@, d + 1),
        old(out)@.len() == dir.num_elems * out_spec.out_dtype.byte_width_spec(),
        default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype, dir.nodata),
        dir.sc_lens@.len() > 1,
        eff_threads > 1,
    ensures
        final(out)@.len() == old(out)@.len(),
        match res {
            Ok(()) => spec_decode_array_as(encoded@, max_elements, out_spec)
                == Some((out_spec.out_dtype, dir.shape@, final(out)@)),
            Err(_) => spec_decode_array_as(encoded@, max_elements, out_spec).is_none(),
        },
{
    let ghost hdr = dir.to_spec();
    let enc_len = encoded.len();
    let out_dtype = out_spec.out_dtype;
    let out_bw = out_dtype.byte_width();
    proof {
        reveal(spec_decode_array_as);
        reveal(spec_cast_tile_elems);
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
    let total_bytes = dir.num_elems * out_bw;
    let tile_max_elems = match shape_product_checked(grid.sc_shape.as_slice()) {
        Ok(v) => v,
        Err(_) => dir.num_elems,
    };
    let tile_max_bytes = tile_max_elems.saturating_mul(out_bw);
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
    let ghost mut cast_tiles_acc: Seq<Seq<u64>> = Seq::empty();
    proof { reveal(out_matches_tiles_before_spec); }
    let mut si: usize = 0;

    while si < num_tiles
        invariant
            0 <= si <= num_tiles,
            batch_cap >= 1,
            eff_threads > 1,
            out_dtype == out_spec.out_dtype,
            out_spec.is_supported_from_spec(dir.dtype),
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
            (dir.num_elems as nat) * (out_dtype.byte_width_spec() as nat) <= isize::MAX as nat,
            dir.num_elems as nat == crate::order::shape_suffix_prod(dir.shape@, 0),
            grid_seq == crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape),
            csc_seq == crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape),
            dir.plan.wf(dir.shape@.len()),
            full_strides@.len() == ndim,
            forall|d: int| 0 <= d < ndim ==>
                #[trigger] full_strides@[d] as nat == crate::order::shape_suffix_prod(dir.shape@, d + 1),
            out@.len() == old(out)@.len(),
            out@.len() == dir.num_elems * out_dtype.byte_width_spec(),
            default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype, dir.nodata),
            tile_raws_acc.len() == si,
            cast_tiles_acc.len() == si,
            forall|t: int| #![trigger cast_tiles_acc[t]] 0 <= t < si ==>
                cast_tiles_acc[t] == spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, t as u64, tile_raws_acc[t]),
            out_matches_tiles_before_spec(
                out@, cast_tiles_acc, dir.shape@, grid_seq, csc_seq, out_dtype, dir.num_elems, si as nat,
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
            batch_meta.push(DecodeTileMeta { tc, off: off_m, len: sc_len });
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
                        Ok((packed, n_tile, raw_g)) => {
                            let tid_u64 = (si_base + bi) as u64;
                            let cast_seq = spec_cast_tile_elems(dtype_v, out_spec, nodata_v, tid_u64, raw_g@);
                            raw_g@.len() == n_tile
                            && cast_seq.len() == n_tile
                            && n_tile as nat == shape_prod_spec(bm_ref@[bi as int].tc.clip_seq(ndim), ndim as int)
                            && packed@ =~= crate::tile_proof::u64_elems_to_le_bytes_spec(cast_seq, out_dtype)
                            && crate::lp_decode::spec_decode_one_subchunk_seq(
                                encoded@.subrange(bm_ref@[bi as int].off as int, (bm_ref@[bi as int].off + bm_ref@[bi as int].len) as int),
                                bm_ref@[bi as int].tc.clip_seq(ndim),
                                plan_ref.perm_spec(),
                                plan_ref.groups_spec(),
                                dtype_v,
                                nodata_v,
                                default_nodata_bits,
                            ) == Some(raw_g@)
                        }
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
                let mut raw = crate::lp_decode::decode_one_subchunk_verified(
                    sc_slice, cs, plan_ref, dtype_v, nodata_v, default_nodata_bits,
                )?;
                let ghost raw_orig = raw@;
                let n_tile = raw.len();
                let tid_u64 = (si_base + bi) as u64;
                cast_tile_elems_in_place(dtype_v, out_spec, nodata_v, tid_u64, &mut raw);
                proof {
                    assert(raw@.len() * out_dtype.byte_width_spec() <= usize::MAX) by (nonlinear_arith)
                        requires raw@.len() <= (isize::MAX as usize) / 8, 1 <= out_dtype.byte_width_spec() <= 8, isize::MAX as usize <= usize::MAX;
                }
                let packed = crate::tile_proof::pack_u64_to_le_bytes(raw.as_slice(), out_dtype);
                Ok((packed, n_tile, Ghost(raw_orig)))
            },
        );

        let mut rev_slots = reverse_vec(decoded_slots);
        let mut bi: usize = 0;
        while bi < batch_len
            invariant
                0 <= bi <= batch_len,
                1 <= batch_len <= num_tiles - si_base,
                si == si_base + bi,
                out_dtype == out_spec.out_dtype,
                out_spec.is_supported_from_spec(dir.dtype),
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
                (dir.num_elems as nat) * (out_dtype.byte_width_spec() as nat) <= isize::MAX as nat,
                dir.num_elems as nat == crate::order::shape_suffix_prod(dir.shape@, 0),
                grid_seq == crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape),
                csc_seq == crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape),
                dir.plan.wf(dir.shape@.len()),
                full_strides@.len() == ndim,
                forall|d: int| 0 <= d < ndim ==>
                    #[trigger] full_strides@[d] as nat == crate::order::shape_suffix_prod(dir.shape@, d + 1),
                out@.len() == old(out)@.len(),
                out@.len() == dir.num_elems * out_dtype.byte_width_spec(),
                default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype, dir.nodata),
                tile_raws_acc.len() == si,
                cast_tiles_acc.len() == si,
                forall|t: int| #![trigger cast_tiles_acc[t]] 0 <= t < si ==>
                    cast_tiles_acc[t] == spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, t as u64, tile_raws_acc[t]),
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
                    let tid_u64: u64 = ((si_base as int) + b_idx) as u64;
                    match rev_slots@[j] {
                        Some(Ok((packed, n_tile, raw_g))) => {
                            let cast_seq = spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, tid_u64, raw_g@);
                            raw_g@.len() == n_tile
                            && n_tile as nat == shape_prod_spec(batch_meta@[b_idx].tc.clip_seq(ndim), ndim as int)
                            && packed@ =~= crate::tile_proof::u64_elems_to_le_bytes_spec(cast_seq, out_dtype)
                            && crate::lp_decode::spec_decode_one_subchunk_seq(
                                encoded@.subrange(batch_meta@[b_idx].off as int, (batch_meta@[b_idx].off + batch_meta@[b_idx].len) as int),
                                batch_meta@[b_idx].tc.clip_seq(ndim),
                                dir.plan.perm_spec(),
                                dir.plan.groups_spec(),
                                dir.dtype,
                                dir.nodata,
                                default_nodata_bits,
                            ) == Some(raw_g@)
                        }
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
                    out@, cast_tiles_acc, dir.shape@, grid_seq, csc_seq, out_dtype, dir.num_elems, si as nat,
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
                reveal(spec_decode_array_as);
                reveal(decode_all_subchunks_spec);
                assert(batch_len as int - 1 - (rev_slots@.len() - 1) == bi as int);
                assert(((si_base as int) + (bi as int)) == si as int);
            }
            let b = &batch_meta[bi];
            let os = orig_slice(&b.tc, ndim);
            let cs = clip_slice(&b.tc, ndim);
            let slot = rev_slots.pop().unwrap();
            let ghost prev_out = out@;
            let ghost raw_seq: Seq<u64>;
            let ghost cast_seq: Seq<u64>;
            match slot {
                Some(r) => {
                    let (packed, n_tile, raw_g) = r?;
                    proof {
                        raw_seq = raw_g@;
                        cast_seq = spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, si as u64, raw_seq);
                        crate::cast::lemma_spec_cast_tile_elems_len(dir.dtype, out_spec, dir.nodata, si as u64, raw_seq);
                        crate::order::lemma_shape_prod_eq_suffix_prod(cs@);
                        crate::tile_proof::lemma_establish_tile_valid(
                            dir.shape@, full_strides@, os@, cs@, dir.num_elems,
                        );
                    }
                    crate::tile_proof::scatter_subchunk_bytes_verified(
                        out,
                        out_dtype,
                        dir.shape.as_slice(),
                        full_strides,
                        os,
                        cs,
                        packed.as_slice(),
                        n_tile,
                        dir.num_elems,
                        Ghost(cast_seq),
                    )?;
                }
                None => {
                    let sc_end = b.off + b.len;
                    let sc_slice = &encoded[b.off..sc_end];
                    proof { assert(sc_slice@ =~= encoded@.subrange(b.off as int, sc_end as int)); }
                    let mut raw_orig = crate::lp_decode::decode_one_subchunk_verified(
                        sc_slice, cs, &dir.plan, dir.dtype, dir.nodata, default_nodata_bits,
                    )?;
                    proof { raw_seq = raw_orig@; }
                    cast_tile_elems_in_place(dir.dtype, out_spec, dir.nodata, si as u64, &mut raw_orig);
                    proof {
                        cast_seq = raw_orig@;
                        crate::order::lemma_shape_prod_eq_suffix_prod(cs@);
                        crate::tile_proof::lemma_establish_tile_valid(
                            dir.shape@, full_strides@, os@, cs@, dir.num_elems,
                        );
                    }
                    scatter_subchunk_raw(
                        out,
                        out_dtype,
                        dir.shape.as_slice(),
                        full_strides,
                        os,
                        cs,
                        raw_orig.as_slice(),
                        dir.num_elems,
                    )?;
                }
            };
            let ghost pre_raws = tile_raws_acc;
            let ghost pre_casts = cast_tiles_acc;
            let ghost cur_si = si as int;
            proof {
                lemma_out_matches_tiles_step(
                    prev_out, out@, cast_tiles_acc, cast_seq,
                    dir.shape@, grid_seq, csc_seq, os@, cs@,
                    out_dtype, dir.num_elems, si as nat,
                );
                tile_raws_acc = pre_raws.push(raw_seq);
                cast_tiles_acc = pre_casts.push(cast_seq);
            }
            bi += 1;
            si += 1;
            proof {
                assert forall|t: int| #![trigger cast_tiles_acc[t]] 0 <= t < si implies
                    cast_tiles_acc[t] == spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, t as u64, tile_raws_acc[t])
                by {
                    if t < cur_si {
                        assert(cast_tiles_acc[t] == pre_casts[t] && tile_raws_acc[t] == pre_raws[t]);
                    }
                };
            }
        }
    }
    proof {
        reveal(spec_decode_array_as);
        reveal(decode_all_subchunks_spec);
        let spec_casts = Seq::new(tile_raws_acc.len(), |t: int| {
            spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, t as u64, tile_raws_acc[t])
        });
        assert(cast_tiles_acc =~= spec_casts);
        lemma_out_matches_tiles_finish(
            out@, spec_casts, dir.shape@, grid_seq, csc_seq,
            out_dtype, dir.num_elems, num_tiles as nat,
        );
    }
    Ok(())
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(40))]
fn decode_subchunks_as_parallel_direct_assemble(
    encoded: &[u8],
    dir: &ChunkDirectory,
    full_strides: &[usize],
    default_nodata_bits: u64,
    eff_threads: usize,
    max_elements: usize,
    out_spec: DecodeOutputSpec,
) -> (res: Result<Vec<u8>, LpcodecError>)
    requires
        dir.wf_spec(),
        dir.num_elems > 0,
        dir.num_elems <= max_elements,
        out_spec.is_supported_from_spec(dir.dtype),
        (dir.num_elems as nat) * (out_spec.out_dtype.byte_width_spec() as nat) <= isize::MAX as nat,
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
            Ok(out) => spec_decode_array_as(encoded@, max_elements, out_spec)
                == Some((out_spec.out_dtype, dir.shape@, out@)),
            Err(_) => spec_decode_array_as(encoded@, max_elements, out_spec).is_none(),
        },
{
    let ghost hdr = dir.to_spec();
    let enc_len = encoded.len();
    let out_dtype = out_spec.out_dtype;
    proof {
        reveal(spec_decode_array_as);
        reveal(spec_cast_tile_elems);
        lemma_parsed_header_nonempty_props(encoded@, max_elements, hdr);
    }
    let mut grid = SubchunkGrid::new(dir.shape.as_slice(), dir.sc_shape.as_slice())?;
    let ghost grid_seq = crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape);
    let ghost csc_seq = crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape);
    let ndim = dir.shape.len();
    let num_tiles = grid.total_tiles;
    proof {
        assert(grid.total_tiles == dir.sc_lens@.len() && grid.total_tiles > 1);
        assert(grid.grid@ == grid_seq && grid.sc_shape@ == csc_seq);
        if ndim == 0 {
            assert(grid_seq.len() == 0);
            assert(crate::order::shape_suffix_prod(grid_seq, 0) == 1nat);
            assert(false);
        }
    }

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
        tile_meta.push(DecodeTileMeta { tc, off: off_m, len: sc_len });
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
                        let cast_seq = spec_cast_tile_elems(dtype_v, out_spec, nodata_v, bi as u64, raw_g@);
                        raw_g@.len() == crate::order::shape_suffix_prod(tm_ref@[bi as int].tc.clip_seq(ndim), 0)
                        && packed@ == crate::tile_proof::u64_elems_to_le_bytes_spec(cast_seq, out_dtype)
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
            proof { assert(sc_slice@ =~= encoded@.subrange(b.off as int, sc_end as int)); }
            let mut raw = crate::lp_decode::decode_one_subchunk_verified(
                sc_slice, cs, plan_ref, dtype_v, nodata_v, default_nodata_bits,
            )?;
            let ghost raw_orig = raw@;
            cast_tile_elems_in_place(dtype_v, out_spec, nodata_v, bi as u64, &mut raw);
            proof {
                crate::order::lemma_shape_prod_eq_suffix_prod(cs@);
                assert(raw@.len() * out_dtype.byte_width_spec() <= usize::MAX) by (nonlinear_arith)
                    requires raw@.len() <= (isize::MAX as usize) / 8, 1 <= out_dtype.byte_width_spec() <= 8, isize::MAX as usize <= usize::MAX;
            }
            let packed = crate::tile_proof::pack_u64_to_le_bytes(raw.as_slice(), out_dtype);
            Ok((packed, Ghost(raw_orig)))
        },
    );

    let mut rev_slots = reverse_vec(decoded_slots);
    let mut packed_tiles: Vec<Vec<u8>> = Vec::with_capacity(num_tiles);
    let ghost mut tile_raws_acc: Seq<Seq<u64>> = Seq::empty();
    let ghost mut cast_tiles_acc: Seq<Seq<u64>> = Seq::empty();
    proof {
        crate::tile_proof::lemma_packed_tiles_prefix_empty(
            packed_tiles@, cast_tiles_acc, dir.shape@, grid_seq, csc_seq, out_dtype,
        );
    }
    let mut si: usize = 0;
    while si < num_tiles
        invariant
            0 <= si <= num_tiles,
            1 <= ndim <= 15,
            out_dtype == out_spec.out_dtype,
            out_spec.is_supported_from_spec(dir.dtype),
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
            cast_tiles_acc.len() == si,
            forall|t: int| #![trigger cast_tiles_acc[t]] 0 <= t < si ==>
                cast_tiles_acc[t] == spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, t as u64, tile_raws_acc[t]),
            hdr == dir.to_spec(),
            parse_chunk_header_spec(encoded@, max_elements) == Some(hdr),
            dir.num_elems > 0,
            dir.num_elems <= max_elements,
            (dir.num_elems as nat) * (out_dtype.byte_width_spec() as nat) <= isize::MAX as nat,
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
                        let cast_seq = spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, b_idx as u64, raw_g@);
                        raw_g@.len() == crate::order::shape_suffix_prod(tile_meta@[b_idx].tc.clip_seq(ndim), 0)
                        && packed@ == crate::tile_proof::u64_elems_to_le_bytes_spec(cast_seq, out_dtype)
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
                packed_tiles@, cast_tiles_acc, dir.shape@, grid_seq, csc_seq, out_dtype,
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
            reveal(spec_decode_array_as);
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
                let mut raw_orig = crate::lp_decode::decode_one_subchunk_verified(
                    sc_slice, cs, &dir.plan, dir.dtype, dir.nodata, default_nodata_bits,
                )?;
                let ghost r0 = raw_orig@;
                cast_tile_elems_in_place(dir.dtype, out_spec, dir.nodata, si as u64, &mut raw_orig);
                proof {
                    crate::order::lemma_shape_prod_eq_suffix_prod(cs@);
                    assert(raw_orig@.len() * out_dtype.byte_width_spec() <= usize::MAX) by (nonlinear_arith)
                        requires raw_orig@.len() <= (isize::MAX as usize) / 8, 1 <= out_dtype.byte_width_spec() <= 8, isize::MAX as usize <= usize::MAX;
                }
                let p = crate::tile_proof::pack_u64_to_le_bytes(raw_orig.as_slice(), out_dtype);
                (p, Ghost(r0))
            }
        };
        let ghost cast_seq = spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, si as u64, raw_seq);
        let ghost pre_pt = packed_tiles@;
        let ghost pre_tr = tile_raws_acc;
        let ghost pre_ct = cast_tiles_acc;
        let ghost cur_si = si as int;
        let ghost packed_seq = packed@;
        packed_tiles.push(packed);
        proof {
            let _ = tile_meta@[cur_si];
            assert(packed_tiles@[cur_si]@ == packed_seq);
            crate::cast::lemma_spec_cast_tile_elems_len(dir.dtype, out_spec, dir.nodata, si as u64, raw_seq);
            crate::tile_proof::lemma_packed_tiles_prefix_push(
                pre_pt, packed_tiles@, pre_ct, cast_seq, cs@, dir.shape@, grid_seq, csc_seq, out_dtype,
            );
            tile_raws_acc = pre_tr.push(raw_seq);
            cast_tiles_acc = pre_ct.push(cast_seq);
        }
        si += 1;
        proof {
            assert forall|t: int| #![trigger cast_tiles_acc[t]] 0 <= t < si implies
                cast_tiles_acc[t] == spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, t as u64, tile_raws_acc[t])
            by {
                if t < cur_si {
                    assert(cast_tiles_acc[t] == pre_ct[t] && tile_raws_acc[t] == pre_tr[t]);
                }
            };
        }
    }

    proof {
        reveal(spec_decode_array_as);
        reveal(decode_all_subchunks_spec);
        let spec_casts = Seq::new(tile_raws_acc.len(), |t: int| {
            spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, t as u64, tile_raws_acc[t])
        });
        assert(cast_tiles_acc =~= spec_casts);
    }
    let out = crate::tile_proof::assemble_packed_tiles_parallel(
        packed_tiles.as_slice(),
        out_dtype,
        dir.shape.as_slice(),
        full_strides,
        grid.grid.as_slice(),
        grid.sc_shape.as_slice(),
        dir.num_elems,
        eff_threads,
        Ghost(cast_tiles_acc),
    );
    Ok(out)
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(40))]
pub(crate) fn decode_array_as_exec(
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
                && spec_decode_array_as(encoded@, max_elements, out_spec)
                    == Some((arr.dtype, arr.shape@, arr.data@))
            }
            Err(_) => {
                spec_decode_array_as(encoded@, max_elements, out_spec).is_none()
            }
        },
{
    proof {
        reveal(spec_decode_array_as);
        reveal(spec_cast_tile_elems);
    }
    let dir = parse_chunk_directory(encoded, max_elements)?;
    let ghost hdr = dir.to_spec();
    if !out_spec.is_supported_from(dir.dtype) {
        return Err(LpcodecError::UnsupportedDtype);
    }
    // Zero-overhead identity passthrough when target dtype matches stored dtype without nodata->NaN remap.
    if dir.dtype.eq_dtype(out_spec.out_dtype) && (!out_spec.nodata_to_nan || !out_spec.out_dtype.is_float()) {
        proof { lemma_spec_decode_array_as_identity(encoded@, max_elements, out_spec, dir); }
        return decode_array_with_threads(encoded, max_elements, num_threads);
    }

    let out_dtype = out_spec.out_dtype;
    if dir.num_elems == 0 {
        let empty_out: Vec<u8> = Vec::new();
        proof { assert(empty_out@ =~= Seq::empty()); }
        return Ok(DecodedArray {
            dtype: out_dtype,
            shape: dir.shape,
            data: empty_out,
        });
    }

    let out_bw = out_dtype.byte_width();
    if dir.num_elems > (isize::MAX as usize) / out_bw {
        proof {
            assert((dir.num_elems as nat) * (out_bw as nat) > isize::MAX as nat) by (nonlinear_arith)
                requires out_bw >= 1, dir.num_elems > (isize::MAX as usize) / out_bw;
        }
        return Err(LpcodecError::InvalidHeader("output byte count exceeds layout limit"));
    }
    proof {
        lemma_parsed_header_nonempty_props(encoded@, max_elements, hdr);
        crate::order::lemma_shape_prod_eq_suffix_prod(dir.shape@);
        assert(dir.num_elems * out_bw <= isize::MAX as usize) by (nonlinear_arith)
            requires out_bw >= 1, dir.num_elems <= (isize::MAX as usize) / out_bw;
        assert(dir.num_elems * out_bw <= max_elements * out_bw) by (nonlinear_arith)
            requires dir.num_elems <= max_elements, out_bw >= 1;
    }
    let total_bytes = dir.num_elems * out_bw;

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
            let out = decode_subchunks_as_parallel_direct_assemble(
                encoded,
                &dir,
                full_strides.as_slice(),
                default_nodata_bits,
                eff_threads,
                max_elements,
                out_spec,
            )?;
            proof {
                reveal(spec_decode_array_as);
                crate::tile_proof::lemma_u64_elems_to_le_bytes_len(
                    global_elems_seq_spec(
                        Seq::new(
                            decode_all_subchunks_spec(
                                encoded@, hdr.data_offset, hdr.sc_lens, hdr.shape,
                                crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape),
                                crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape),
                                hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, default_nodata_bits,
                                Seq::empty(), 0,
                            ).unwrap().len(),
                            |t: int| spec_cast_tile_elems(
                                hdr.dtype, out_spec, hdr.nodata, t as u64,
                                decode_all_subchunks_spec(
                                    encoded@, hdr.data_offset, hdr.sc_lens, hdr.shape,
                                    crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape),
                                    crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape),
                                    hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, default_nodata_bits,
                                    Seq::empty(), 0,
                                ).unwrap()[t],
                            ),
                        ),
                        hdr.shape,
                        crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape),
                        crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape),
                        hdr.num_elems,
                    ),
                    out_dtype,
                );
            }
            return Ok(DecodedArray {
                dtype: out_dtype,
                shape: dir.shape,
                data: out,
            });
        }
        let mut out = make_u8_zeros(total_bytes);
        decode_subchunks_as_parallel(
            encoded,
            &dir,
            full_strides.as_slice(),
            &mut out,
            default_nodata_bits,
            eff_threads,
            max_elements,
            out_spec,
        )?;
        return Ok(DecodedArray {
            dtype: out_dtype,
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
    let ghost mut cast_tiles_acc: Seq<Seq<u64>> = Seq::empty();
    proof { reveal(out_matches_tiles_before_spec); }
    while grid.next_tile(&mut origin, &mut clipped)
        invariant
            grid.wf(),
            out_dtype == out_spec.out_dtype,
            out_spec.is_supported_from_spec(dir.dtype),
            grid.full_shape@ == dir.shape@,
            grid.grid@ == grid_seq,
            grid.sc_shape@ == csc_seq,
            grid_seq == crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape),
            csc_seq == crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape),
            hdr == dir.to_spec(),
            parse_chunk_header_spec(encoded@, max_elements) == Some(hdr),
            dir.num_elems > 0,
            dir.num_elems <= max_elements,
            (dir.num_elems as nat) * (out_dtype.byte_width_spec() as nat) <= isize::MAX as nat,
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
            out@.len() == dir.num_elems * out_dtype.byte_width_spec(),
            off as nat == (dir.data_offset as nat) + seq_usize_prefix_sum(dir.sc_lens@, si as int),
            (dir.data_offset as nat) + seq_usize_prefix_sum(dir.sc_lens@, dir.sc_lens@.len() as int) <= encoded@.len(),
            off <= encoded@.len(),
            si <= dir.sc_lens@.len(),
            default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype, dir.nodata),
            tile_raws_acc.len() == si,
            cast_tiles_acc.len() == si,
            forall|t: int| #![trigger cast_tiles_acc[t]] 0 <= t < si ==>
                cast_tiles_acc[t] == spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, t as u64, tile_raws_acc[t]),
            out_matches_tiles_before_spec(
                out@, cast_tiles_acc, dir.shape@, grid_seq, csc_seq, out_dtype, dir.num_elems, si as nat,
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
            reveal(spec_decode_array_as);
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
        let sc_end = off + sc_len;
        let sc_slice = &encoded[off..sc_end];
        proof { assert(sc_slice@ =~= encoded@.subrange(off as int, sc_end as int)); }
        let mut raw_orig = crate::lp_decode::decode_one_subchunk_verified(
            sc_slice, clipped.as_slice(), &dir.plan, dir.dtype, dir.nodata, default_nodata_bits,
        )?;
        let ghost raw_seq = raw_orig@;
        cast_tile_elems_in_place(dir.dtype, out_spec, dir.nodata, si as u64, &mut raw_orig);
        let ghost cast_seq = raw_orig@;
        let ghost prev_out = out@;
        proof {
            crate::order::lemma_shape_prod_eq_suffix_prod(clipped@);
            crate::tile_proof::lemma_establish_tile_valid(
                dir.shape@, full_strides@, origin@, clipped@, dir.num_elems,
            );
        }
        scatter_subchunk_raw(
            &mut out,
            out_dtype,
            dir.shape.as_slice(),
            full_strides.as_slice(),
            origin.as_slice(),
            clipped.as_slice(),
            raw_orig.as_slice(),
            dir.num_elems,
        )?;
        let ghost pre_raws = tile_raws_acc;
        let ghost pre_casts = cast_tiles_acc;
        let ghost cur_si = si as int;
        proof {
            lemma_out_matches_tiles_step(
                prev_out, out@, cast_tiles_acc, cast_seq,
                dir.shape@, grid_seq, csc_seq, origin@, clipped@,
                out_dtype, dir.num_elems, si as nat,
            );
            tile_raws_acc = pre_raws.push(raw_seq);
            cast_tiles_acc = pre_casts.push(cast_seq);
        }
        off = sc_end;
        si += 1;
        proof {
            assert forall|t: int| #![trigger cast_tiles_acc[t]] 0 <= t < si implies
                cast_tiles_acc[t] == spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, t as u64, tile_raws_acc[t])
            by {
                if t < cur_si {
                    assert(cast_tiles_acc[t] == pre_casts[t] && tile_raws_acc[t] == pre_raws[t]);
                }
            };
        }
    }
    proof {
        reveal(spec_decode_array_as);
        reveal(decode_all_subchunks_spec);
        let spec_casts = Seq::new(tile_raws_acc.len(), |t: int| {
            spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, t as u64, tile_raws_acc[t])
        });
        assert(cast_tiles_acc =~= spec_casts);
        lemma_out_matches_tiles_finish(
            out@, spec_casts, dir.shape@, grid_seq, csc_seq,
            out_dtype, dir.num_elems, grid.total_tiles as nat,
        );
    }
    Ok(DecodedArray {
        dtype: out_dtype,
        shape: dir.shape,
        data: out,
    })
}

// =========================================================================
// Point Partial Decode with `DecodeOutputSpec`
// =========================================================================

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(35))]
pub(crate) fn gather_partial_decode_as_exec(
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
                        == spec_cast_elem(
                            dir.dtype_spec(),
                            out_spec,
                            dir.nodata_spec(),
                            tile_raw[loc],
                            rounding_rand_u64_spec(out_spec.rounding, tid, loc as nat),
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
    if !out_spec.is_supported_from(dir.dtype) {
        return Err(LpcodecError::UnsupportedDtype);
    }
    if dir.dtype.eq_dtype(out_spec.out_dtype) && (!out_spec.nodata_to_nan || !out_spec.out_dtype.is_float()) {
        let res = gather_partial_decode_with_threads(dir, plan, fetched_tiles, num_threads);
        proof {
            if let Ok(ref out) = res {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                assert forall|r: int| #![trigger plan.req_tile_slots_spec()[r]] 0 <= r < plan.num_reqs_spec()
                implies ({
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
                    le_bytes_to_u64_spec(out@, out_spec.out_dtype, r * (out_spec.out_dtype.byte_width_spec() as int))
                        == spec_cast_elem(
                            dir.dtype_spec(),
                            out_spec,
                            dir.nodata_spec(),
                            tile_raw[loc],
                            rounding_rand_u64_spec(out_spec.rounding, tid, loc as nat),
                        )
                }) by {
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
                    crate::cast::lemma_cast_elem_width_and_identity(
                        dir.dtype_spec(),
                        out_spec,
                        dir.nodata_spec(),
                        tile_raw[loc],
                        rounding_rand_u64_spec(out_spec.rounding, tid, loc as nat),
                    );
                };
            }
        }
        return res;
    }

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
    let out_dtype = out_spec.out_dtype;
    let out_bw = out_dtype.byte_width();
    if plan.num_reqs > (isize::MAX as usize) / out_bw {
        return Err(LpcodecError::InvalidConfig("partial decode output exceeds layout limit"));
    }
    proof {
        assert(plan.num_reqs * out_bw <= isize::MAX as usize) by (nonlinear_arith)
            requires out_bw >= 1, plan.num_reqs <= (isize::MAX as usize) / out_bw;
    }
    let total_bytes = plan.num_reqs * out_bw;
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
            proof { assert(num_tiles as int - 1 - (rev_slots@.len() - 1) == ti as int); }
            let slot = rev_slots.pop().unwrap();
            let tile_raw = match slot {
                Some(Ok(v)) => v,
                Some(Err(e)) => {
                    proof {
                        let _ = fetched_tiles@[ti as int];
                        assert(plan.tile_clipped_shapes_spec()[ti as int] =~= plan.tile_clipped_shapes@[ti as int]@);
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
                            assert(plan.tile_clipped_shapes_spec()[ti as int] =~= plan.tile_clipped_shapes@[ti as int]@);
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
            let tile_raw = match crate::lp_decode::decode_one_subchunk_verified(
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
                        assert(plan.tile_clipped_shapes_spec()[ti as int] =~= plan.tile_clipped_shapes@[ti as int]@);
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
                    }
                };
            }
        }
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
    }

    let mut r: usize = 0;
    while r < plan.num_reqs
        invariant
            0 <= r <= plan.num_reqs,
            out_dtype == out_spec.out_dtype,
            out_bw == out_dtype.byte_width_spec(),
            out_spec.is_supported_from_spec(dir.dtype),
            out@.len() == plan.num_reqs * out_bw,
            num_tiles == fetched_tiles@.len(),
            num_tiles == plan.tile_ids@.len(),
            plan.tile_clipped_shapes@.len() == num_tiles,
            decoded_tiles@.len() == num_tiles,
            plan.req_tile_slots@.len() == plan.num_reqs,
            plan.req_local_flats@.len() == plan.num_reqs,
            default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype, dir.nodata),
            forall|s: int| #![trigger fetched_tiles@[s]] 0 <= s < num_tiles ==>
                crate::lp_decode::spec_decode_one_subchunk_seq(
                    fetched_tiles@[s]@,
                    plan.tile_clipped_shapes_spec()[s],
                    dir.plan_spec().perm_spec(),
                    dir.plan_spec().groups_spec(),
                    dir.dtype_spec(),
                    dir.nodata_spec(),
                    default_nodata_bits,
                ) == Some(decoded_tiles@[s]@),
            forall|q: int| #![trigger plan.req_tile_slots_spec()[q]] 0 <= q < r ==> ({
                let slot = plan.req_tile_slots_spec()[q] as int;
                let loc = plan.req_local_flats_spec()[q] as int;
                let tid = plan.tile_ids_spec()[slot] as u64;
                0 <= slot < num_tiles
                && 0 <= loc < decoded_tiles@[slot]@.len()
                && le_bytes_to_u64_spec(out@, out_dtype, q * (out_bw as int))
                    == spec_cast_elem(
                        dir.dtype_spec(),
                        out_spec,
                        dir.nodata_spec(),
                        decoded_tiles@[slot]@[loc],
                        rounding_rand_u64_spec(out_spec.rounding, tid, loc as nat),
                    )
            }),
        decreases plan.num_reqs - r,
    {
        let slot = plan.req_tile_slots[r];
        let loc = plan.req_local_flats[r];
        if slot >= num_tiles || loc >= decoded_tiles[slot].len() {
            proof {
                let _ = plan.req_tile_slots_spec()[r as int];
                if slot < num_tiles {
                    let _ = fetched_tiles@[slot as int];
                }
            }
            return Err(LpcodecError::InvalidConfig("partial decode request index out of bounds"));
        }
        let tid = plan.tile_ids[slot] as u64;
        let raw_v = decoded_tiles[slot][loc];
        let ru = rounding_rand_u64(out_spec.rounding, tid, loc);
        let cast_v = cast_elem(dir.dtype, out_spec, dir.nodata, raw_v, ru);
        let ghost prev_out = out@;
        proof {
            assert(r * out_bw + out_bw <= plan.num_reqs * out_bw) by (nonlinear_arith)
                requires r < plan.num_reqs, out_bw >= 1;
        }
        write_raw_element(out.as_mut_slice(), out_dtype, r, cast_v);
        r += 1;
        proof {
            let bwi = out_bw as int;
            let mod_lo = ((r - 1) as int) * bwi;
            let mod_hi = mod_lo + bwi;
            assert forall|q: int| #![trigger plan.req_tile_slots_spec()[q]] 0 <= q < r implies ({
                let sl = plan.req_tile_slots_spec()[q] as int;
                let lc = plan.req_local_flats_spec()[q] as int;
                let td = plan.tile_ids_spec()[sl] as u64;
                0 <= sl < num_tiles
                && 0 <= lc < decoded_tiles@[sl]@.len()
                && le_bytes_to_u64_spec(out@, out_dtype, q * bwi)
                    == spec_cast_elem(
                        dir.dtype_spec(),
                        out_spec,
                        dir.nodata_spec(),
                        decoded_tiles@[sl]@[lc],
                        rounding_rand_u64_spec(out_spec.rounding, td, lc as nat),
                    )
            }) by {
                if q < (r - 1) as int {
                    let _ = plan.req_tile_slots_spec()[q];
                    assert(q * bwi + bwi <= mod_lo) by (nonlinear_arith)
                        requires 0 <= q < (r - 1) as int, bwi >= 1, mod_lo == ((r - 1) as int) * bwi;
                    crate::framing_proof::lemma_le_bytes_frame(
                        prev_out, out@, out_dtype, q, mod_lo, mod_hi,
                    );
                }
            };
        }
    }
    Ok(out)
}

// =========================================================================
// Axis-Aligned Box Partial Decode with `DecodeOutputSpec`
// =========================================================================

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(55))]
fn decode_box_tiles_packed_as(
    dir: &ChunkDirectory,
    plan: &BoxPartialDecodePlan,
    fetched_tiles: &[&[u8]],
    num_threads: usize,
    default_nodata_bits: u64,
    out_spec: DecodeOutputSpec,
) -> (res: Result<(Vec<Vec<u8>>, Ghost<Seq<Seq<u64>>>, Ghost<Seq<Seq<u64>>>), LpcodecError>)
    requires
        box_plan_geom_wf_spec(*plan, *dir),
        plan.num_elems_spec() > 0,
        out_spec.is_supported_from_spec(dir.dtype_spec()),
        fetched_tiles@.len() == plan.tile_ids_spec().len(),
        default_nodata_bits == crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec()),
    ensures
        match res {
            Ok((packed_tiles, tile_raws_g, cast_raws_g)) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                let out_dtype = out_spec.out_dtype;
                packed_tiles@.len() == fetched_tiles@.len()
                && tile_raws_g@.len() == fetched_tiles@.len()
                && cast_raws_g@.len() == fetched_tiles@.len()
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
                    && cast_raws_g@[slot] == spec_cast_tile_elems(
                        dir.dtype_spec(),
                        out_spec,
                        dir.nodata_spec(),
                        plan.tile_ids_spec()[slot] as u64,
                        tile_raws_g@[slot],
                    )
                ))
                && (forall|slot: int| #![trigger packed_tiles@[slot]] 0 <= slot < packed_tiles@.len() ==>
                    packed_tiles@[slot]@ == crate::tile_proof::u64_elems_to_le_bytes_spec(cast_raws_g@[slot], out_dtype))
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
    proof {
        reveal(box_plan_geom_wf_spec);
        reveal(spec_cast_tile_elems);
    }
    let ndim = dir.shape.len();
    let num_tiles = plan.tile_ids.len();
    let out_dtype = out_spec.out_dtype;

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
    let ghost mut cast_raws: Seq<Seq<u64>> = Seq::empty();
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
        let tids_ref = plan.tile_ids.as_slice();
        let par_slots: Vec<Option<Result<(Vec<u8>, Ghost<Seq<u64>>), LpcodecError>>> = crate::par::run(
            num_tiles,
            eff_threads,
            &|ti: usize| -> (r: Result<(Vec<u8>, Ghost<Seq<u64>>), LpcodecError>)
                requires
                    ti < num_tiles,
                ensures
                    match r {
                        Ok((pk, raw_g)) => {
                            let cast_s = spec_cast_tile_elems(dtype_v, out_spec, nodata_v, tids_ref@[ti as int] as u64, raw_g@);
                            raw_g@.len() as nat
                                == shape_prod_spec(clipped_ref@[ti as int]@, clipped_ref@[ti as int]@.len() as int)
                            && pk@ == crate::tile_proof::u64_elems_to_le_bytes_spec(cast_s, out_dtype)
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
                let mut raw = crate::lp_decode::decode_one_subchunk_verified(
                    fetched_tiles[ti],
                    clipped_ref[ti].as_slice(),
                    plan_ref,
                    dtype_v,
                    nodata_v,
                    default_nodata_bits,
                )?;
                let ghost r0 = raw@;
                cast_tile_elems_in_place(dtype_v, out_spec, nodata_v, tids_ref[ti] as u64, &mut raw);
                proof {
                    assert(raw@.len() * out_dtype.byte_width_spec() <= usize::MAX) by (nonlinear_arith)
                        requires raw@.len() <= (isize::MAX as usize) / 8, 1 <= out_dtype.byte_width_spec() <= 8, isize::MAX as usize <= usize::MAX;
                }
                let pk = crate::tile_proof::pack_u64_to_le_bytes(raw.as_slice(), out_dtype);
                Ok((pk, Ghost(r0)))
            },
        );
        let mut rev_slots = reverse_vec(par_slots);
        let mut ti: usize = 0;
        while ti < num_tiles
            invariant
                0 <= ti <= num_tiles,
                out_dtype == out_spec.out_dtype,
                out_spec.is_supported_from_spec(dir.dtype),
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
                cast_raws.len() == ti,
                rev_slots@.len() == num_tiles - ti,
                forall|j: int| #![trigger rev_slots@[j]] 0 <= j < rev_slots@.len() ==> ({
                    let t_idx: int = num_tiles as int - 1 - j;
                    match rev_slots@[j] {
                        Some(Ok((pk, rg))) => {
                            let cs_g = spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, plan.tile_ids@[t_idx] as u64, rg@);
                            rg@.len() as nat
                                == shape_prod_spec(
                                    plan.tile_clipped_shapes@[t_idx]@,
                                    plan.tile_clipped_shapes@[t_idx]@.len() as int,
                                )
                            && pk@ == crate::tile_proof::u64_elems_to_le_bytes_spec(cs_g, out_dtype)
                            && crate::lp_decode::spec_decode_one_subchunk_seq(
                                fetched_tiles@[t_idx]@,
                                plan.tile_clipped_shapes@[t_idx]@,
                                dir.plan.perm_spec(),
                                dir.plan.groups_spec(),
                                dir.dtype,
                                dir.nodata,
                                default_nodata_bits,
                            ) == Some(rg@)
                        }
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
                    && cast_raws[s] == spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, plan.tile_ids@[s] as u64, tile_raws[s])
                ),
                forall|s: int| #![trigger packed_tiles@[s]] 0 <= s < ti ==>
                    packed_tiles@[s]@ == crate::tile_proof::u64_elems_to_le_bytes_spec(cast_raws[s], out_dtype),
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
                    let mut raw = match crate::lp_decode::decode_one_subchunk_verified(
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
                    let ghost r0 = raw@;
                    cast_tile_elems_in_place(dir.dtype, out_spec, dir.nodata, plan.tile_ids[ti] as u64, &mut raw);
                    proof {
                        assert(raw@.len() * out_dtype.byte_width_spec() <= usize::MAX) by (nonlinear_arith)
                            requires raw@.len() <= (isize::MAX as usize) / 8, 1 <= out_dtype.byte_width_spec() <= 8, isize::MAX as usize <= usize::MAX;
                    }
                    let p = crate::tile_proof::pack_u64_to_le_bytes(raw.as_slice(), out_dtype);
                    (p, Ghost(r0))
                }
            };
            let ghost cast_seq = spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, plan.tile_ids@[ti as int] as u64, raw_seq);
            let ghost pre_pt = packed_tiles@;
            let ghost pre_tr = tile_raws;
            let ghost pre_cr = cast_raws;
            let ghost cur_ti = ti as int;
            packed_tiles.push(pk);
            proof {
                tile_raws = tile_raws.push(raw_seq);
                cast_raws = cast_raws.push(cast_seq);
            }
            ti += 1;
            proof {
                assert forall|s: int| #![trigger tile_raws[s]] 0 <= s < ti implies (
                    tile_raws[s].len() as nat
                        == shape_prod_spec(plan.tile_clipped_shapes@[s]@, plan.tile_clipped_shapes@[s]@.len() as int)
                    && crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[s]@, plan.tile_clipped_shapes@[s]@,
                        dir.plan.perm_spec(), dir.plan.groups_spec(), dir.dtype, dir.nodata, default_nodata_bits,
                    ) == Some(tile_raws[s])
                    && cast_raws[s] == spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, plan.tile_ids@[s] as u64, tile_raws[s])
                ) by {
                    if s < cur_ti {
                        let _ = pre_tr[s];
                        assert(tile_raws[s] == pre_tr[s] && cast_raws[s] == pre_cr[s]);
                    }
                };
                assert forall|s: int| #![trigger packed_tiles@[s]] 0 <= s < ti implies
                    packed_tiles@[s]@ == crate::tile_proof::u64_elems_to_le_bytes_spec(cast_raws[s], out_dtype)
                by {
                    if s < cur_ti {
                        let _ = pre_pt[s];
                        assert(packed_tiles@[s] == pre_pt[s] && cast_raws[s] == pre_cr[s]);
                    }
                };
            }
        }
    } else {
        let mut ti: usize = 0;
        while ti < num_tiles
            invariant
                0 <= ti <= num_tiles,
                out_dtype == out_spec.out_dtype,
                out_spec.is_supported_from_spec(dir.dtype),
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
                cast_raws.len() == ti,
                forall|s: int| #![trigger tile_raws[s]] 0 <= s < ti ==> (
                    tile_raws[s].len() as nat
                        == shape_prod_spec(plan.tile_clipped_shapes@[s]@, plan.tile_clipped_shapes@[s]@.len() as int)
                    && crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[s]@, plan.tile_clipped_shapes@[s]@,
                        dir.plan.perm_spec(), dir.plan.groups_spec(), dir.dtype, dir.nodata, default_nodata_bits,
                    ) == Some(tile_raws[s])
                    && cast_raws[s] == spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, plan.tile_ids@[s] as u64, tile_raws[s])
                ),
                forall|s: int| #![trigger packed_tiles@[s]] 0 <= s < ti ==>
                    packed_tiles@[s]@ == crate::tile_proof::u64_elems_to_le_bytes_spec(cast_raws[s], out_dtype),
            decreases num_tiles - ti,
        {
            proof {
                let _ = plan.tile_clipped_shapes_spec()[ti as int];
                assert(plan.tile_clipped_shapes_spec()[ti as int] =~= plan.tile_clipped_shapes@[ti as int]@);
            }
            let mut raw = match crate::lp_decode::decode_one_subchunk_verified(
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
            let ghost r0 = raw@;
            cast_tile_elems_in_place(dir.dtype, out_spec, dir.nodata, plan.tile_ids[ti] as u64, &mut raw);
            proof {
                assert(raw@.len() * out_dtype.byte_width_spec() <= usize::MAX) by (nonlinear_arith)
                    requires raw@.len() <= (isize::MAX as usize) / 8, 1 <= out_dtype.byte_width_spec() <= 8, isize::MAX as usize <= usize::MAX;
            }
            let pk = crate::tile_proof::pack_u64_to_le_bytes(raw.as_slice(), out_dtype);
            let ghost cast_seq = raw@;
            let ghost pre_pt = packed_tiles@;
            let ghost pre_tr = tile_raws;
            let ghost pre_cr = cast_raws;
            let ghost cur_ti = ti as int;
            packed_tiles.push(pk);
            proof {
                tile_raws = tile_raws.push(r0);
                cast_raws = cast_raws.push(cast_seq);
            }
            ti += 1;
            proof {
                assert forall|s: int| #![trigger tile_raws[s]] 0 <= s < ti implies (
                    tile_raws[s].len() as nat
                        == shape_prod_spec(plan.tile_clipped_shapes@[s]@, plan.tile_clipped_shapes@[s]@.len() as int)
                    && crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_tiles@[s]@, plan.tile_clipped_shapes@[s]@,
                        dir.plan.perm_spec(), dir.plan.groups_spec(), dir.dtype, dir.nodata, default_nodata_bits,
                    ) == Some(tile_raws[s])
                    && cast_raws[s] == spec_cast_tile_elems(dir.dtype, out_spec, dir.nodata, plan.tile_ids@[s] as u64, tile_raws[s])
                ) by {
                    if s < cur_ti {
                        let _ = pre_tr[s];
                        assert(tile_raws[s] == pre_tr[s] && cast_raws[s] == pre_cr[s]);
                    }
                };
                assert forall|s: int| #![trigger packed_tiles@[s]] 0 <= s < ti implies
                    packed_tiles@[s]@ == crate::tile_proof::u64_elems_to_le_bytes_spec(cast_raws[s], out_dtype)
                by {
                    if s < cur_ti {
                        let _ = pre_pt[s];
                        assert(packed_tiles@[s] == pre_pt[s] && cast_raws[s] == pre_cr[s]);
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

    Ok((packed_tiles, Ghost(tile_raws), Ghost(cast_raws)))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(45))]
#[allow(clippy::too_many_arguments)]
proof fn lemma_gather_box_as_elem_at(
    dir: ChunkDirectory,
    plan: BoxPartialDecodePlan,
    fetched_tiles: Seq<&[u8]>,
    tile_raws: Seq<Seq<u64>>,
    cast_raws: Seq<Seq<u64>>,
    elems: Seq<u64>,
    out_bytes: Seq<u8>,
    default_nodata_bits: u64,
    out_spec: DecodeOutputSpec,
    q: int,
)
    requires
        1 <= dir.shape_spec().len() <= 15,
        box_plan_geom_wf_spec(plan, dir),
        out_spec.is_supported_from_spec(dir.dtype_spec()),
        fetched_tiles.len() == plan.tile_ids_spec().len(),
        tile_raws.len() == plan.tile_ids_spec().len(),
        cast_raws.len() == plan.tile_ids_spec().len(),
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
            && cast_raws[slot] == spec_cast_tile_elems(
                dir.dtype_spec(),
                out_spec,
                dir.nodata_spec(),
                plan.tile_ids_spec()[slot] as u64,
                tile_raws[slot],
            )
        ),
        elems == crate::tile_proof::box_gathered_elems_spec(
            dir.shape_spec(),
            plan.box_start_spec(),
            plan.box_shape_spec(),
            plan.tc_lo_spec(),
            plan.sub_grid_spec(),
            dir.clamped_sc_spec(),
            cast_raws,
            plan.num_elems_spec(),
        ),
        out_bytes == crate::tile_proof::u64_elems_to_le_bytes_spec(elems, out_spec.out_dtype),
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
                let tid = plan.tile_ids_spec()[slot as int] as u64;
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
                && elem_u64_at_spec(out_bytes, out_spec.out_dtype, q)
                    == spec_cast_elem(
                        dir.dtype_spec(),
                        out_spec,
                        dir.nodata_spec(),
                        tile_raw[loc as int],
                        rounding_rand_u64_spec(out_spec.rounding, tid, loc),
                    )
            })
        }),
{
    reveal(box_plan_geom_wf_spec);
    reveal(spec_cast_tile_elems);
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
    let tid = plan.tile_ids_spec()[slot as int] as u64;
    crate::cast::lemma_cast_elem_width_and_identity(
        dir.dtype_spec(),
        out_spec,
        dir.nodata_spec(),
        tile_raws[slot as int][loc as int],
        rounding_rand_u64_spec(out_spec.rounding, tid, loc),
    );
    crate::tile_proof::lemma_u64_elems_to_le_bytes_at(elems, out_spec.out_dtype, qn);
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(50))]
pub(crate) fn gather_box_partial_decode_as_exec(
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
                                == spec_cast_elem(
                                    dir.dtype_spec(),
                                    out_spec,
                                    dir.nodata_spec(),
                                    tile_raw[loc as int],
                                    rounding_rand_u64_spec(out_spec.rounding, tid, loc),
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
    if !out_spec.is_supported_from(dir.dtype) {
        return Err(LpcodecError::UnsupportedDtype);
    }
    if dir.dtype.eq_dtype(out_spec.out_dtype) && (!out_spec.nodata_to_nan || !out_spec.out_dtype.is_float()) {
        let res = gather_box_partial_decode_with_threads(dir, plan, fetched_tiles, num_threads);
        proof {
            if let Ok(ref out) = res {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                assert forall|q: int|
                    #![trigger elem_u64_at_spec(out@, out_spec.out_dtype, q)]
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
                    elem_u64_at_spec(out@, out_spec.out_dtype, q)
                        == spec_cast_elem(
                            dir.dtype_spec(),
                            out_spec,
                            dir.nodata_spec(),
                            tile_raw[loc as int],
                            rounding_rand_u64_spec(out_spec.rounding, tid, loc),
                        )
                }) by {
                    let (slot, loc) = crate::tile_proof::box_elem_slot_and_loc_spec(
                        dir.shape_spec(),
                        plan.box_start_spec(),
                        plan.box_shape_spec(),
                        plan.tc_lo_spec(),
                        plan.sub_grid_spec(),
                        dir.clamped_sc_spec(),
                        q,
                    );
                    let _ = elem_u64_at_spec(out@, dir.dtype_spec(), q);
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
                    crate::cast::lemma_cast_elem_width_and_identity(
                        dir.dtype_spec(),
                        out_spec,
                        dir.nodata_spec(),
                        tile_raw[loc as int],
                        rounding_rand_u64_spec(out_spec.rounding, tid, loc),
                    );
                };
            }
        }
        return res;
    }

    let opt_meta = validate_box_plan_against_dir(dir, plan)?;
    proof {
        reveal(spec_cast_tile_elems);
        lemma_box_plan_geom_wf_gather_props(*plan, *dir);
    }
    let out_dtype = out_spec.out_dtype;
    let out_bw = out_dtype.byte_width();
    if plan.num_elems > (isize::MAX as usize) / out_bw {
        return Err(LpcodecError::InvalidConfig("box partial decode output exceeds layout limit"));
    }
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
            let bw_i = out_dtype.byte_width_spec() as int;
            assert(0int * bw_i == 0int) by (nonlinear_arith);
            assert(empty@.len() == plan.num_elems_spec() * out_dtype.byte_width_spec());
        }
        return Ok(empty);
    }

    let ndim = dir.shape.len();
    let default_nodata_bits = match dir.nodata {
        NodataValue::Bits(b) => b,
        NodataValue::FloatNaN => canonical_nan_bits(dir.dtype),
        NodataValue::None => 0,
    };

    if ndim >= 1 {
        let (_sub_strides_chk, max_tile_elems_chk) = opt_meta.as_ref().unwrap();
        if *max_tile_elems_chk > (isize::MAX as usize) / out_bw {
            proof {
                assert((*max_tile_elems_chk as nat) * (out_bw as nat) > isize::MAX as nat)
                    by (nonlinear_arith)
                    requires 1 <= out_bw <= 8, *max_tile_elems_chk > (isize::MAX as usize) / out_bw;
            }
            return Err(LpcodecError::InvalidConfig("box cast chunk shape exceeds layout limit"));
        }
    }

    let (mut packed_tiles, Ghost(tile_raws), Ghost(cast_raws)) = decode_box_tiles_packed_as(
        dir, plan, fetched_tiles, num_threads, default_nodata_bits, out_spec,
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
            assert(tile_raws[0].len() == 1 && cast_raws[0].len() == 1);
            crate::tile_proof::lemma_u64_elems_to_le_bytes_len(cast_raws[0], out_dtype);
            crate::tile_proof::lemma_u64_elems_to_le_bytes_at(cast_raws[0], out_dtype, 0);
            let bwi = out_dtype.byte_width_spec() as int;
            assert(1int * bwi == bwi) by (nonlinear_arith);
            assert(out@.len() == plan.num_elems_spec() * out_dtype.byte_width_spec());
            let tid0 = plan.tile_ids_spec()[0] as u64;
            crate::cast::lemma_cast_elem_width_and_identity(
                dir.dtype_spec(),
                out_spec,
                dir.nodata_spec(),
                tile_raws[0][0],
                rounding_rand_u64_spec(out_spec.rounding, tid0, 0nat),
            );
            let def_nd_s = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
            assert forall|q: int|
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
                    let tid = plan.tile_ids_spec()[slot as int] as u64;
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
                    && elem_u64_at_spec(out@, out_dtype, q)
                        == spec_cast_elem(
                            dir.dtype_spec(),
                            out_spec,
                            dir.nodata_spec(),
                            tile_raw[loc as int],
                            rounding_rand_u64_spec(out_spec.rounding, tid, loc),
                        )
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
        assert forall|s: int| #![trigger cast_raws[s]] 0 <= s < cast_raws.len() implies
            cast_raws[s].len()
                == crate::tile_proof::box_slot_elems_spec(
                    dir.shape@, plan.tc_lo@, plan.sub_grid@, dir.clamped_sc@, s as nat,
                )
        by {
            let _ = tile_raws[s];
            let _ = plan.tile_clipped_shapes_spec()[s];
            crate::order::lemma_shape_prod_eq_suffix_prod(plan.tile_clipped_shapes_spec()[s]);
        };
        assert forall|s: int| #![trigger packed_tiles@[s]] 0 <= s < packed_tiles@.len() implies
            packed_tiles@[s]@ == crate::tile_proof::u64_elems_to_le_bytes_spec(cast_raws[s], out_dtype)
        by {
            let _ = packed_tiles@[s];
        };
        assert((plan.num_elems as nat) * (out_bw as nat) <= isize::MAX as nat) by (nonlinear_arith)
            requires plan.num_elems <= (isize::MAX as usize) / out_bw, 1 <= out_bw <= 8;
        assert((max_tile_elems as nat) * (out_bw as nat) <= isize::MAX as nat) by (nonlinear_arith)
            requires max_tile_elems <= (isize::MAX as usize) / out_bw, 1 <= out_bw <= 8;
    }

    let out = crate::tile_proof::gather_box_rows_from_packed(
        packed_tiles.as_slice(),
        out_dtype,
        dir.shape.as_slice(),
        plan.box_start.as_slice(),
        plan.box_shape.as_slice(),
        plan.tc_lo.as_slice(),
        plan.sub_grid.as_slice(),
        sub_strides.as_slice(),
        dir.clamped_sc.as_slice(),
        plan.num_elems,
        max_tile_elems,
        Ghost(cast_raws),
    );

    proof {
        let elems = crate::tile_proof::box_gathered_elems_spec(
            dir.shape@,
            plan.box_start@,
            plan.box_shape@,
            plan.tc_lo@,
            plan.sub_grid@,
            dir.clamped_sc@,
            cast_raws,
            plan.num_elems,
        );
        let def_nd_s = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
        assert forall|q: int|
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
                let tid = plan.tile_ids_spec()[slot as int] as u64;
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
                && elem_u64_at_spec(out@, out_dtype, q)
                    == spec_cast_elem(
                        dir.dtype_spec(),
                        out_spec,
                        dir.nodata_spec(),
                        tile_raw[loc as int],
                        rounding_rand_u64_spec(out_spec.rounding, tid, loc),
                    )
            })
        }) by {
            lemma_gather_box_as_elem_at(
                *dir, *plan, fetched_tiles@, tile_raws, cast_raws, elems, out@,
                default_nodata_bits, out_spec, q,
            );
        };
    }

    Ok(out)
}

// =========================================================================
// Single-Tile Metadata & "Bring-Your-Own-Code" Sub-Chunk Decode Helpers
// =========================================================================

pub(crate) fn dir_tile_meta_exec(
    dir: &ChunkDirectory,
    tile_index: usize,
) -> (res: Result<SubchunkTileMeta, LpcodecError>)
    ensures
        match res {
            Ok(meta) => {
                meta.tile_index == tile_index
                && tile_index < dir.sc_lens_spec().len()
                && meta.origin@.len() == dir.shape_spec().len()
                && meta.shape@.len() == dir.shape_spec().len()
                && meta.byte_len == dir.sc_lens_spec()[tile_index as int]
                && (forall|d: int| 0 <= d < meta.shape@.len() ==>
                    #[trigger] meta.shape@[d] >= 1
                    && (meta.origin@[d] as nat) + (meta.shape@[d] as nat) <= dir.shape_spec()[d] as nat)
                && ((dir.wf_spec() && dir.shape_spec().len() <= 15) ==> (
                    meta.origin@ =~= crate::tile_proof::grid_tile_origin_spec(
                        dir.grid_dims_spec(), dir.clamped_sc_spec(), tile_index as nat,
                    )
                    && meta.shape@ =~= crate::tile_proof::grid_tile_clipped_spec(
                        dir.shape_spec(), dir.grid_dims_spec(), dir.clamped_sc_spec(), tile_index as nat,
                    )
                    && meta.byte_offset as nat == (dir.data_offset_spec() as nat)
                        + (if dir.sc_lens_spec().len() == 1 && dir.sc_lens_spec()[0] == 0 {
                            0nat
                        } else {
                            seq_usize_prefix_sum(dir.sc_lens_spec(), tile_index as int)
                        })
                ))
            }
            Err(_) => {
                !dir.wf_spec()
                || dir.shape_spec().len() > 15
                || tile_index >= dir.sc_lens_spec().len()
            }
        },
{
    let n_sc = dir.sc_lens.len();
    if tile_index >= n_sc || dir.num_elems == 0 {
        proof {
            if dir.wf_spec() && dir.num_elems == 0 {
                assert(dir.sc_lens_spec().len() == 0);
            }
        }
        return Err(LpcodecError::InvalidConfig("tile_index out of bounds"));
    }
    let ndim = dir.shape.len();
    if ndim > 15
        || dir.sc_shape.len() != ndim
        || dir.grid_dims.len() != ndim
        || dir.clamped_sc.len() != ndim
        || dir.sc_prefix_sums.len() != n_sc
    {
        proof {
            reveal(ChunkDirectory::sc_prefix_sums_wf_spec);
        }
        return Err(LpcodecError::InvalidHeader("chunk directory grid mismatch"));
    }

    let single_sentinel = n_sc == 1 && dir.sc_lens[0] == 0;
    let (byte_offset, byte_len) = if single_sentinel {
        (dir.data_offset, 0usize)
    } else {
        let ps = dir.sc_prefix_sums[tile_index];
        proof {
            if dir.wf_spec() {
                reveal(ChunkDirectory::sc_prefix_sums_wf_spec);
                let _ = dir.sc_prefix_sums_spec()[tile_index as int];
            }
        }
        if ps > usize::MAX - dir.data_offset {
            proof {
                if dir.wf_spec() {
                    lemma_prefix_sum_monotone_pub(dir.sc_lens@, tile_index as int, n_sc as int);
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidHeader("subchunk byte offset overflow"));
        }
        (dir.data_offset + ps, dir.sc_lens[tile_index])
    };

    if ndim == 0 {
        proof {
            if dir.wf_spec() {
                assert(crate::tile_proof::grid_tile_origin_spec(
                    dir.grid_dims_spec(), dir.clamped_sc_spec(), tile_index as nat,
                ).len() == 0);
                assert(crate::tile_proof::grid_tile_clipped_spec(
                    dir.shape_spec(), dir.grid_dims_spec(), dir.clamped_sc_spec(), tile_index as nat,
                ).len() == 0);
            }
        }
        return Ok(SubchunkTileMeta {
            tile_index,
            origin: Vec::new(),
            shape: Vec::new(),
            byte_offset,
            byte_len,
        });
    }

    let mut di: usize = 0;
    while di < ndim
        invariant
            0 <= di <= ndim,
            1 <= ndim <= 15,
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
            proof { assert(!dir.wf_spec()); }
            return Err(LpcodecError::InvalidHeader("grid strides overflow"));
        }
    };

    let mut origin: Vec<usize> = Vec::with_capacity(ndim);
    let mut shape: Vec<usize> = Vec::with_capacity(ndim);
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            1 <= ndim <= 15,
            ndim == dir.shape@.len(),
            dir.grid_dims@.len() == ndim,
            dir.clamped_sc@.len() == ndim,
            grid_strides@.len() == ndim,
            origin@.len() == d,
            shape@.len() == d,
            forall|i: int| 0 <= i < ndim ==> (
                dir.shape@[i] >= 1
                && 1 <= dir.clamped_sc@[i] <= dir.shape@[i]
                && dir.grid_dims@[i] >= 1
                && #[trigger] grid_strides@[i] as nat == crate::order::shape_suffix_prod(dir.grid_dims@, i + 1)
            ),
            forall|i: int| 0 <= i < d ==> (
                #[trigger] shape@[i] >= 1
                && (origin@[i] as nat) + (shape@[i] as nat) <= dir.shape@[i] as nat
                && (dir.wf_spec() ==> (
                    origin@[i] == crate::tile_proof::grid_tile_origin_spec(
                        dir.grid_dims_spec(), dir.clamped_sc_spec(), tile_index as nat,
                    )[i]
                    && shape@[i] == crate::tile_proof::grid_tile_clipped_spec(
                        dir.shape_spec(), dir.grid_dims_spec(), dir.clamped_sc_spec(), tile_index as nat,
                    )[i]
                ))
            ),
        decreases ndim - d,
    {
        let fd = dir.shape[d];
        let sd = dir.clamped_sc[d];
        let gd = dir.grid_dims[d];
        let gs = grid_strides[d];
        proof {
            assert forall|i: int| 0 <= i < ndim implies #[trigger] dir.grid_dims@[i] >= 1 by {
                let _ = grid_strides@[i];
            };
            crate::order::lemma_suffix_prod_pos(dir.grid_dims@, (d + 1) as int);
            assert(gs >= 1);
        }
        let tc_d: usize = (tile_index / gs) % gd;
        let max_tc: usize = (fd - 1) / sd;
        if tc_d > max_tc {
            proof {
                if dir.wf_spec() {
                    let _ = dir.shape@[d as int];
                    assert(gd as nat == ((fd - 1) as nat) / (sd as nat) + 1);
                    assert(tc_d < gd);
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidHeader("tile coordinate exceeds axis bound"));
        }
        proof {
            let fm1: nat = (fd - 1) as nat;
            let sdn: nat = sd as nat;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(fm1 as int, sdn as int);
            assert((tc_d as nat) * sdn <= (max_tc as nat) * sdn
                && (max_tc as nat) * sdn <= fm1
                && (tc_d as nat) * sdn < fd as nat)
                by (nonlinear_arith)
                requires
                    tc_d <= max_tc,
                    max_tc as nat == fm1 / sdn,
                    fm1 as int == (sdn as int) * (max_tc as int) + ((fm1 % sdn) as int),
                    0 <= (fm1 % sdn) < sdn,
                    fm1 == (fd - 1) as nat,
                    sdn == sd as nat,
                    fd >= 1,
                    sd >= 1;
        }
        let orig_d: usize = tc_d * sd;
        let rem_d: usize = fd - orig_d;
        let sh_d: usize = if rem_d < sd { rem_d } else { sd };
        let ghost pre_o = origin@;
        let ghost pre_s = shape@;
        origin.push(orig_d);
        shape.push(sh_d);
        d += 1;
        proof {
            assert forall|i: int| 0 <= i < d implies (
                #[trigger] shape@[i] >= 1
                && (origin@[i] as nat) + (shape@[i] as nat) <= dir.shape@[i] as nat
                && (dir.wf_spec() ==> (
                    origin@[i] == crate::tile_proof::grid_tile_origin_spec(
                        dir.grid_dims_spec(), dir.clamped_sc_spec(), tile_index as nat,
                    )[i]
                    && shape@[i] == crate::tile_proof::grid_tile_clipped_spec(
                        dir.shape_spec(), dir.grid_dims_spec(), dir.clamped_sc_spec(), tile_index as nat,
                    )[i]
                ))
            ) by {
                if i < (d - 1) as int {
                    let _ = pre_s[i];
                    assert(origin@[i] == pre_o[i] && shape@[i] == pre_s[i]);
                } else {
                    assert(tc_d as nat == crate::order::coord_at(tile_index as nat, dir.grid_dims@, i));
                }
            };
        }
    }

    proof {
        if dir.wf_spec() {
            assert forall|i: int| 0 <= i < ndim implies
                origin@[i] == crate::tile_proof::grid_tile_origin_spec(
                    dir.grid_dims_spec(), dir.clamped_sc_spec(), tile_index as nat,
                )[i]
                && shape@[i] == crate::tile_proof::grid_tile_clipped_spec(
                    dir.shape_spec(), dir.grid_dims_spec(), dir.clamped_sc_spec(), tile_index as nat,
                )[i]
            by {
                let _ = shape@[i];
            };
        }
    }

    Ok(SubchunkTileMeta {
        tile_index,
        origin,
        shape,
        byte_offset,
        byte_len,
    })
}

pub(crate) fn dir_decode_tile_as_le_exec(
    dir: &ChunkDirectory,
    tile_bytes: &[u8],
    tile_index: usize,
    out_spec: DecodeOutputSpec,
) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        match res {
            Ok(bytes) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                out_spec.is_supported_from_spec(dir.dtype_spec())
                && tile_index < dir.sc_lens_spec().len()
                && ((dir.wf_spec() && dir.shape_spec().len() <= 15) ==> ({
                    let clip = crate::tile_proof::grid_tile_clipped_spec(
                        dir.shape_spec(), dir.grid_dims_spec(), dir.clamped_sc_spec(), tile_index as nat,
                    );
                    match crate::lp_decode::spec_decode_one_subchunk_seq(
                        tile_bytes@,
                        clip,
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ) {
                        Some(raw) => {
                            let cast_seq = spec_cast_tile_elems(
                                dir.dtype_spec(), out_spec, dir.nodata_spec(), tile_index as u64, raw,
                            );
                            bytes@ == crate::tile_proof::u64_elems_to_le_bytes_spec(cast_seq, out_spec.out_dtype)
                        }
                        None => false,
                    }
                }))
            }
            Err(_) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                !out_spec.is_supported_from_spec(dir.dtype_spec())
                || !dir.wf_spec()
                || dir.shape_spec().len() > 15
                || tile_index >= dir.sc_lens_spec().len()
                || crate::lp_decode::spec_decode_one_subchunk_seq(
                    tile_bytes@,
                    crate::tile_proof::grid_tile_clipped_spec(
                        dir.shape_spec(), dir.grid_dims_spec(), dir.clamped_sc_spec(), tile_index as nat,
                    ),
                    dir.plan_spec().perm_spec(),
                    dir.plan_spec().groups_spec(),
                    dir.dtype_spec(),
                    dir.nodata_spec(),
                    def_nd,
                ).is_none()
            }
        },
{
    if !out_spec.is_supported_from(dir.dtype) {
        return Err(LpcodecError::UnsupportedDtype);
    }
    let meta = dir_tile_meta_exec(dir, tile_index)?;
    let ndim = dir.shape.len();
    dir.plan.validate(ndim)?;
    let default_nodata_bits = match dir.nodata {
        NodataValue::Bits(b) => b,
        NodataValue::FloatNaN => canonical_nan_bits(dir.dtype),
        NodataValue::None => 0,
    };
    let mut raw = crate::lp_decode::decode_one_subchunk_verified(
        tile_bytes,
        meta.shape.as_slice(),
        &dir.plan,
        dir.dtype,
        dir.nodata,
        default_nodata_bits,
    )?;
    let ghost raw_orig = raw@;
    let out_dtype = out_spec.out_dtype;
    cast_tile_elems_in_place(dir.dtype, out_spec, dir.nodata, tile_index as u64, &mut raw);
    proof {
        reveal(spec_cast_tile_elems);
        assert(raw@.len() * out_dtype.byte_width_spec() <= usize::MAX) by (nonlinear_arith)
            requires raw@.len() <= (isize::MAX as usize) / 8, 1 <= out_dtype.byte_width_spec() <= 8, isize::MAX as usize <= usize::MAX;
        if dir.wf_spec() && dir.shape_spec().len() <= 15 {
            let clip = crate::tile_proof::grid_tile_clipped_spec(
                dir.shape_spec(), dir.grid_dims_spec(), dir.clamped_sc_spec(), tile_index as nat,
            );
            assert(meta.shape@ =~= clip);
        }
    }
    let packed = crate::tile_proof::pack_u64_to_le_bytes(raw.as_slice(), out_dtype);
    Ok(packed)
}

pub(crate) fn box_plan_tile_overlap_exec(
    plan: &BoxPartialDecodePlan,
    dir: &ChunkDirectory,
    slot: usize,
) -> (res: Result<BoxTileOverlap, LpcodecError>)
    ensures
        match res {
            Ok(ov) => {
                ov.slot == slot
                && slot < plan.tile_ids_spec().len()
                && ov.tile_index == plan.tile_ids_spec()[slot as int]
                && ov.tile_origin@.len() == dir.shape_spec().len()
                && ov.tile_shape@.len() == dir.shape_spec().len()
                && ov.box_local_origin@.len() == dir.shape_spec().len()
                && ov.tile_local_origin@.len() == dir.shape_spec().len()
                && ov.overlap_shape@.len() == dir.shape_spec().len()
                && forall|d: int| 0 <= d < ov.overlap_shape@.len() ==> (
                    #[trigger] ov.overlap_shape@[d] >= 1
                    && (ov.tile_local_origin@[d] as nat) + (ov.overlap_shape@[d] as nat)
                        <= ov.tile_shape@[d] as nat
                    && (ov.box_local_origin@[d] as nat) + (ov.overlap_shape@[d] as nat)
                        <= plan.box_shape_spec()[d] as nat
                    && (ov.tile_origin@[d] as nat) + (ov.tile_local_origin@[d] as nat)
                        == (plan.box_start_spec()[d] as nat) + (ov.box_local_origin@[d] as nat)
                )
            }
            Err(_) => true,
        },
{
    if slot >= plan.tile_ids.len() || slot >= plan.tile_clipped_shapes.len() {
        return Err(LpcodecError::InvalidConfig("box slot out of bounds"));
    }
    let tile_index = plan.tile_ids[slot];
    let meta = dir_tile_meta_exec(dir, tile_index)?;
    let ndim = dir.shape.len();
    if plan.box_start.len() != ndim
        || plan.box_shape.len() != ndim
        || meta.origin.len() != ndim
        || meta.shape.len() != ndim
    {
        return Err(LpcodecError::InvalidConfig("box plan dimensionality mismatch"));
    }

    let mut box_local_origin: Vec<usize> = Vec::with_capacity(ndim);
    let mut tile_local_origin: Vec<usize> = Vec::with_capacity(ndim);
    let mut overlap_shape: Vec<usize> = Vec::with_capacity(ndim);
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            ndim == dir.shape@.len(),
            meta.origin@.len() == ndim,
            meta.shape@.len() == ndim,
            plan.box_start@.len() == ndim,
            plan.box_shape@.len() == ndim,
            box_local_origin@.len() == d,
            tile_local_origin@.len() == d,
            overlap_shape@.len() == d,
            forall|i: int| 0 <= i < d ==> (
                #[trigger] overlap_shape@[i] >= 1
                && (tile_local_origin@[i] as nat) + (overlap_shape@[i] as nat)
                    <= meta.shape@[i] as nat
                && (box_local_origin@[i] as nat) + (overlap_shape@[i] as nat)
                    <= plan.box_shape@[i] as nat
                && (meta.origin@[i] as nat) + (tile_local_origin@[i] as nat)
                    == (plan.box_start@[i] as nat) + (box_local_origin@[i] as nat)
            ),
        decreases ndim - d,
    {
        let fd = dir.shape[d];
        let t_orig = meta.origin[d];
        let t_sh = meta.shape[d];
        let b_orig = plan.box_start[d];
        let b_sh = plan.box_shape[d];
        if t_sh == 0 || b_sh == 0 || t_sh > fd || t_orig > fd - t_sh || b_sh > fd || b_orig > fd - b_sh {
            return Err(LpcodecError::InvalidConfig("box/tile axis bounds invalid"));
        }
        let t_end = t_orig + t_sh;
        let b_end = b_orig + b_sh;
        let ov_lo = if t_orig >= b_orig { t_orig } else { b_orig };
        let ov_hi = if t_end <= b_end { t_end } else { b_end };
        if ov_lo >= ov_hi {
            return Err(LpcodecError::InvalidConfig("box slot does not overlap box"));
        }
        let blo = ov_lo - b_orig;
        let tlo = ov_lo - t_orig;
        let osh = ov_hi - ov_lo;
        let ghost pre_blo = box_local_origin@;
        let ghost pre_tlo = tile_local_origin@;
        let ghost pre_osh = overlap_shape@;
        box_local_origin.push(blo);
        tile_local_origin.push(tlo);
        overlap_shape.push(osh);
        d += 1;
        proof {
            assert forall|i: int| 0 <= i < d implies (
                #[trigger] overlap_shape@[i] >= 1
                && (tile_local_origin@[i] as nat) + (overlap_shape@[i] as nat) <= meta.shape@[i] as nat
                && (box_local_origin@[i] as nat) + (overlap_shape@[i] as nat) <= plan.box_shape@[i] as nat
                && (meta.origin@[i] as nat) + (tile_local_origin@[i] as nat)
                    == (plan.box_start@[i] as nat) + (box_local_origin@[i] as nat)
            ) by {
                if i < (d - 1) as int {
                    let _ = pre_osh[i];
                    assert(overlap_shape@[i] == pre_osh[i]
                        && tile_local_origin@[i] == pre_tlo[i]
                        && box_local_origin@[i] == pre_blo[i]);
                }
            };
        }
    }

    Ok(BoxTileOverlap {
        slot,
        tile_index,
        tile_origin: meta.origin,
        tile_shape: meta.shape,
        box_local_origin,
        tile_local_origin,
        overlap_shape,
    })
}

pub(crate) fn dir_decode_box_slot_overlap_as_le_exec(
    dir: &ChunkDirectory,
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
    let ov = box_plan_tile_overlap_exec(plan, dir, slot)?;
    let tile_packed = dir_decode_tile_as_le_exec(dir, tile_bytes, ov.tile_index, out_spec)?;
    let ndim = ov.overlap_shape.len();
    let out_dtype = out_spec.out_dtype;
    let out_bw = out_dtype.byte_width();

    // Check if this subchunk lies completely inside the requested box (zero-copy fast path).
    let mut full_tile = true;
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            ov.tile_local_origin@.len() == ndim,
            ov.overlap_shape@.len() == ndim,
            ov.tile_shape@.len() == ndim,
            full_tile ==> (
                (forall|i: int| 0 <= i < d ==> #[trigger] ov.tile_local_origin@[i] == 0usize)
                && (forall|i: int| 0 <= i < d ==> #[trigger] ov.overlap_shape@[i] == ov.tile_shape@[i])
            ),
        decreases ndim - d,
    {
        if ov.tile_local_origin[d] != 0 || ov.overlap_shape[d] != ov.tile_shape[d] {
            full_tile = false;
        }
        d += 1;
    }

    let tile_elems = shape_product_checked(ov.tile_shape.as_slice())?;
    if tile_packed.len() != tile_elems.saturating_mul(out_bw) || tile_elems > usize::MAX / out_bw {
        return Err(LpcodecError::InvalidHeader("decoded tile byte length mismatch"));
    }
    proof {
        assert(tile_packed@.len() == tile_elems * out_bw) by (nonlinear_arith)
            requires tile_elems <= usize::MAX / out_bw, out_bw >= 1, tile_packed@.len() == tile_elems.saturating_mul(out_bw);
    }

    if full_tile {
        proof {
            assert(ov.overlap_shape@ =~= ov.tile_shape@);
        }
        return Ok((ov, tile_packed));
    }

    let tile_strides = match compute_strides_checked(ov.tile_shape.as_slice()) {
        Some(s) => s,
        None => return Err(LpcodecError::InvalidHeader("tile stride overflow")),
    };
    let cropped_u64 = crate::tile_proof::extract_subchunk_raw_verified(
        tile_packed.as_slice(),
        out_dtype,
        ov.tile_shape.as_slice(),
        tile_strides.as_slice(),
        ov.tile_local_origin.as_slice(),
        ov.overlap_shape.as_slice(),
        tile_elems,
    )?;
    if cropped_u64.len() > (isize::MAX as usize) / out_bw {
        return Err(LpcodecError::InvalidConfig("cropped tile exceeds layout limit"));
    }
    proof {
        assert(cropped_u64@.len() * out_bw <= usize::MAX) by (nonlinear_arith)
            requires cropped_u64@.len() <= (isize::MAX as usize) / out_bw, 1 <= out_bw <= 8, isize::MAX as usize <= usize::MAX;
    }
    let cropped_bytes = crate::tile_proof::pack_u64_to_le_bytes(cropped_u64.as_slice(), out_dtype);
    Ok((ov, cropped_bytes))
}

/// **PUBLIC END-TO-END PARTIAL-DECODE `out_dtype` EQUIVALENCE THEOREM**:
/// Gathering points with `gather_partial_decode_as_with_threads(&dir, &plan, fetched_tiles, num_threads, out_spec)`
/// recovers elements **100% bit-for-bit identical** (even under `RoundingMode::Stochastic`) to indexing
/// `spec_decode_array_as(encoded, max_elements, out_spec)` at every requested coordinate!
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(45))]
#[allow(clippy::too_many_arguments)]
pub proof fn lemma_partial_decode_as_matches_full_decode_as(
    prefix: Seq<u8>,
    encoded: Seq<u8>,
    max_elements: usize,
    dir: ChunkDirectory,
    plan: PartialDecodePlan,
    num_reqs: usize,
    coords_flat: Seq<usize>,
    fetched_tiles: Seq<Seq<u8>>,
    out_spec: DecodeOutputSpec,
    gather_res: Result<Vec<u8>, LpcodecError>,
    out_dtype: Dtype,
    shape: Seq<usize>,
    full_bytes: Seq<u8>,
)
    requires
        prefix.len() <= encoded.len(),
        encoded.subrange(0, prefix.len() as int) =~= prefix,
        spec_decode_array_as(encoded, max_elements, out_spec) == Some((out_dtype, shape, full_bytes)),
        dir.wf_spec(),
        parse_chunk_header_prefix_spec(prefix, max_elements) == Some(dir.to_spec()),
        partial_plan_matches_spec(plan, dir, num_reqs, coords_flat),
        num_reqs <= (isize::MAX as usize) / out_spec.out_dtype.byte_width_spec(),
        fetched_tiles.len() == plan.tile_ids_spec().len(),
        forall|slot: int| #![trigger fetched_tiles[slot]] 0 <= slot < fetched_tiles.len() ==>
            fetched_tiles[slot] =~= dir_tile_slice_spec(encoded, dir.to_spec(), plan.tile_ids_spec()[slot] as nat),
        match gather_res {
            Ok(out) => {
                let bw = out_spec.out_dtype.byte_width_spec() as int;
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                out@.len() == plan.num_reqs_spec() * out_spec.out_dtype.byte_width_spec()
                && (forall|r: int| #![trigger plan.req_tile_slots_spec()[r]] 0 <= r < plan.num_reqs_spec() ==> ({
                    let slot = plan.req_tile_slots_spec()[r] as int;
                    let loc = plan.req_local_flats_spec()[r] as int;
                    let tid = plan.tile_ids_spec()[slot] as u64;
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
                    && le_bytes_to_u64_spec(out@, out_spec.out_dtype, r * bw)
                        == spec_cast_elem(
                            dir.dtype_spec(),
                            out_spec,
                            dir.nodata_spec(),
                            tile_raw[loc],
                            rounding_rand_u64_spec(out_spec.rounding, tid, loc as nat),
                        )
                }))
            }
            Err(_) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                let bw = out_spec.out_dtype.byte_width_spec();
                !out_spec.is_supported_from_spec(dir.dtype_spec())
                || !dir.plan_spec().wf(dir.shape_spec().len())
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
        out_dtype == out_spec.out_dtype,
        full_bytes.len() == (dir.num_elems_spec() as nat) * (out_dtype.byte_width_spec() as nat),
        ({
            let out = gather_res.unwrap()@;
            let bw = out_dtype.byte_width_spec() as int;
            let ndim = shape.len() as int;
            out.len() == num_reqs * out_dtype.byte_width_spec()
            && forall|r: int| #![trigger le_bytes_to_u64_spec(out, out_dtype, r * bw)] 0 <= r < num_reqs ==> ({
                let coord_r = coords_flat.subrange(r * ndim, (r + 1) * ndim);
                let g_r = coord_to_flat_spec(coord_r, shape);
                le_bytes_to_u64_spec(out, out_dtype, r * bw)
                    == le_bytes_to_u64_spec(full_bytes, out_dtype, (g_r as int) * bw)
            })
        }),
{
    reveal(spec_decode_array_as);
    reveal(spec_cast_tile_elems);
    let fdir = parse_chunk_header_spec(encoded, max_elements).unwrap();
    lemma_prefix_dir_agrees_with_full_chunk(prefix, encoded, max_elements);
    let pdir = dir.to_spec();
    assert(pdir.dtype == fdir.dtype && pdir.shape == shape && out_dtype == out_spec.out_dtype);
    if fdir.num_elems == 0 {
        assert(0nat * (out_dtype.byte_width_spec() as nat) == 0nat) by (nonlinear_arith);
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
            assert(tid == 0 && off == fdir.data_offset as nat && fdir.data_offset + sc_len == encoded.len());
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
        crate::order::lemma_shape_prod_eq_suffix_prod(clip);
        lemma_spec_decode_one_subchunk_len(
            fetched_tiles[slot], clip, dir.plan_spec().perm_spec(), dir.plan_spec().groups_spec(),
            dir.dtype_spec(), dir.nodata_spec(), def_nd, tr,
        );
    };
    assert(gather_res.is_ok());
    let out = gather_res.unwrap()@;
    lemma_decode_all_subchunks_at(
        encoded, fdir.data_offset, fdir.sc_lens, fdir.shape, grid, clamped_sc,
        fdir.perm, fdir.groups, fdir.dtype, fdir.nodata, def_nd,
        Seq::empty(), 0, tile_raws, 0,
    );
    let cast_tiles = Seq::new(tile_raws.len(), |si: int| {
        spec_cast_tile_elems(fdir.dtype, out_spec, fdir.nodata, si as u64, tile_raws[si])
    });
    let elems = global_elems_seq_spec(cast_tiles, fdir.shape, grid, clamped_sc, fdir.num_elems);
    crate::tile_proof::lemma_u64_elems_to_le_bytes_len(elems, out_dtype);
    let bw = out_dtype.byte_width_spec() as int;
    let ndim = shape.len() as int;
    assert forall|r: int| #![trigger le_bytes_to_u64_spec(out, out_dtype, r * bw)] 0 <= r < num_reqs implies ({
        let coord_r = coords_flat.subrange(r * ndim, (r + 1) * ndim);
        let g_r = coord_to_flat_spec(coord_r, shape);
        le_bytes_to_u64_spec(out, out_dtype, r * bw)
            == le_bytes_to_u64_spec(full_bytes, out_dtype, (g_r as int) * bw)
    }) by {
        let slot = plan.req_tile_slots_spec()[r] as int;
        let loc = plan.req_local_flats_spec()[r] as int;
        let tid = plan.tile_ids_spec()[slot] as nat;
        let _ = plan.tile_ids_spec()[slot];
        assert(tid < tile_raws.len());
        let coord_r = coords_flat.subrange(r * ndim, (r + 1) * ndim);
        let g_r = coord_to_flat_spec(coord_r, shape);
        let _ = fetched_tiles[slot];
        assert(loc < tile_raws[tid as int].len());
        reveal(global_elem_from_tiles_spec);
        assert(elems[g_r as int] == cast_tiles[tid as int][loc]);
        assert(cast_tiles[tid as int][loc] == spec_cast_elem(
            fdir.dtype, out_spec, fdir.nodata, tile_raws[tid as int][loc],
            rounding_rand_u64_spec(out_spec.rounding, tid as u64, loc as nat),
        ));
        crate::cast::lemma_cast_elem_width_and_identity(
            fdir.dtype, out_spec, fdir.nodata, tile_raws[tid as int][loc],
            rounding_rand_u64_spec(out_spec.rounding, tid as u64, loc as nat),
        );
        crate::tile_proof::lemma_u64_elems_to_le_bytes_at(elems, out_dtype, g_r);
    };
}

/// **PUBLIC END-TO-END BOX PARTIAL-DECODE `out_dtype` EQUIVALENCE THEOREM**:
/// Gathering an axis-aligned box with `gather_box_partial_decode_as_with_threads(&dir, &plan, fetched_tiles, num_threads, out_spec)`
/// recovers elements **100% bit-for-bit identical** (even under `RoundingMode::Stochastic`) to slicing
/// `spec_decode_array_as(encoded, max_elements, out_spec)` across `[box_start..+box_shape)`!
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(60))]
#[allow(clippy::too_many_arguments)]
pub proof fn lemma_box_partial_decode_as_matches_full_decode_as(
    prefix: Seq<u8>,
    encoded: Seq<u8>,
    max_elements: usize,
    dir: ChunkDirectory,
    plan: BoxPartialDecodePlan,
    box_start: Seq<usize>,
    box_shape: Seq<usize>,
    fetched_tiles: Seq<Seq<u8>>,
    out_spec: DecodeOutputSpec,
    gather_res: Result<Vec<u8>, LpcodecError>,
    out_dtype: Dtype,
    shape: Seq<usize>,
    full_bytes: Seq<u8>,
)
    requires
        prefix.len() <= encoded.len(),
        encoded.subrange(0, prefix.len() as int) =~= prefix,
        spec_decode_array_as(encoded, max_elements, out_spec) == Some((out_dtype, shape, full_bytes)),
        dir.wf_spec(),
        parse_chunk_header_prefix_spec(prefix, max_elements) == Some(dir.to_spec()),
        box_plan_matches_spec(plan, dir, box_start, box_shape),
        fetched_tiles.len() == plan.tile_ids_spec().len(),
        forall|slot: int| #![trigger fetched_tiles[slot]] 0 <= slot < fetched_tiles.len() ==>
            fetched_tiles[slot] =~= dir_tile_slice_spec(encoded, dir.to_spec(), plan.tile_ids_spec()[slot] as nat),
        match gather_res {
            Ok(out) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                out@.len() == plan.num_elems_spec() * out_spec.out_dtype.byte_width_spec()
                && plan.tile_clipped_shapes_spec().len() == plan.tile_ids_spec().len()
                && (forall|q: int|
                    #![trigger elem_u64_at_spec(out@, out_spec.out_dtype, q)]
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
                            let tid = plan.tile_ids_spec()[slot as int] as u64;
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
                            && elem_u64_at_spec(out@, out_spec.out_dtype, q)
                                == spec_cast_elem(
                                    dir.dtype_spec(),
                                    out_spec,
                                    dir.nodata_spec(),
                                    tile_raw[loc as int],
                                    rounding_rand_u64_spec(out_spec.rounding, tid, loc),
                                )
                        })
                    }))
            }
            Err(_) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                let out_bw = out_spec.out_dtype.byte_width_spec();
                !out_spec.is_supported_from_spec(dir.dtype_spec())
                || !box_plan_geom_wf_spec(plan, dir)
                || plan.num_elems_spec() > (isize::MAX as usize) / out_bw
                || (plan.num_elems_spec() > 0
                    && dir.shape_spec().len() >= 1
                    && crate::order::shape_suffix_prod(dir.shape_spec(), 0) * (out_bw as nat) > isize::MAX as nat)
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
        out_dtype == out_spec.out_dtype,
        full_bytes.len() == (dir.num_elems_spec() as nat) * (out_dtype.byte_width_spec() as nat),
        ({
            let out = gather_res.unwrap()@;
            out.len() == plan.num_elems_spec() * out_dtype.byte_width_spec()
            && forall|q: int| #![trigger elem_u64_at_spec(out, out_dtype, q)]
                0 <= q < plan.num_elems_spec() ==> ({
                    let coord_q = crate::tile_proof::box_global_coord_spec(box_start, box_shape, q as nat);
                    let g_q = coord_to_flat_spec(coord_q, shape);
                    elem_u64_at_spec(out, out_dtype, q)
                        == elem_u64_at_spec(full_bytes, out_dtype, g_q as int)
                })
        }),
{
    reveal(spec_decode_array_as);
    reveal(spec_cast_tile_elems);
    reveal(box_plan_geom_wf_spec);
    let fdir = parse_chunk_header_spec(encoded, max_elements).unwrap();
    lemma_prefix_dir_agrees_with_full_chunk(prefix, encoded, max_elements);
    let pdir = dir.to_spec();
    assert(pdir.dtype == fdir.dtype && pdir.shape == shape && out_dtype == out_spec.out_dtype);
    let out_bw = out_dtype.byte_width_spec();
    if fdir.num_elems == 0 {
        assert(0nat * (out_bw as nat) == 0nat) by (nonlinear_arith);
        assert(plan.num_elems_spec() == 0);
        assert(plan.tile_ids_spec().len() == 0);
        assert(gather_res.is_ok());
        return;
    }

    crate::order::lemma_shape_prod_eq_suffix_prod(shape);
    assert(crate::order::shape_suffix_prod(shape, 0) * (out_bw as nat) <= isize::MAX as nat);
    if plan.num_elems_spec() > 0 && shape.len() >= 1 {
        assert forall|d: int| 0 <= d < shape.len() implies box_shape[d] <= shape[d] by {
            let _ = box_start[d];
        };
        crate::order::lemma_suffix_prod_mono_pointwise(box_shape, shape, 0);
        assert(plan.num_elems_spec() <= fdir.num_elems);
    }
    assert(plan.num_elems_spec() <= (isize::MAX as usize) / out_bw) by {
        if plan.num_elems_spec() == 0 {
            assert(0usize <= (isize::MAX as usize) / out_bw);
        } else {
            assert(fdir.num_elems <= (isize::MAX as usize) / out_bw) by (nonlinear_arith)
                requires (fdir.num_elems as nat) * (out_bw as nat) <= isize::MAX as nat, 1 <= out_bw <= 8;
            if shape.len() == 0 {
                assert(plan.num_elems_spec() == 1 && fdir.num_elems == 1);
            }
        }
    };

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
            assert(tid == 0 && off == fdir.data_offset as nat && fdir.data_offset + sc_len == encoded.len());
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
    lemma_decode_all_subchunks_at(
        encoded, fdir.data_offset, fdir.sc_lens, fdir.shape, grid, clamped_sc,
        fdir.perm, fdir.groups, fdir.dtype, fdir.nodata, def_nd,
        Seq::empty(), 0, tile_raws, 0,
    );
    let cast_tiles = Seq::new(tile_raws.len(), |si: int| {
        spec_cast_tile_elems(fdir.dtype, out_spec, fdir.nodata, si as u64, tile_raws[si])
    });
    let elems = global_elems_seq_spec(cast_tiles, fdir.shape, grid, clamped_sc, fdir.num_elems);
    crate::tile_proof::lemma_u64_elems_to_le_bytes_len(elems, out_dtype);

    if plan.num_elems_spec() == 0 {
        return;
    }

    let bwi = out_bw as int;
    let ndim = shape.len();
    if ndim == 0 {
        assert(plan.num_elems_spec() == 1);
        let _ = plan.tile_ids_spec()[0];
        let _ = fetched_tiles[0];
        assert(fdir.sc_lens.len() == 1 && plan.tile_ids_spec()[0] == 0);
        assert(tile_raws.len() == 1);
        lemma_spec_decode_one_subchunk_len(
            fetched_tiles[0], plan.tile_clipped_shapes_spec()[0],
            dir.plan_spec().perm_spec(), dir.plan_spec().groups_spec(),
            dir.dtype_spec(), dir.nodata_spec(), def_nd, tile_raws[0],
        );
        assert(shape_prod_spec(plan.tile_clipped_shapes_spec()[0], 0) == 1nat);
        assert(tile_raws[0].len() == 1);
        let coord_0 = crate::tile_proof::box_global_coord_spec(box_start, box_shape, 0nat);
        assert(coord_0.len() == 0 && coord_to_flat_spec(coord_0, shape) == 0nat);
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
        crate::cast::lemma_cast_elem_width_and_identity(
            fdir.dtype, out_spec, fdir.nodata, tile_raws[0][0],
            rounding_rand_u64_spec(out_spec.rounding, 0u64, 0nat),
        );
        crate::tile_proof::lemma_u64_elems_to_le_bytes_at(elems, out_dtype, 0nat);
        assert forall|q: int| #![trigger elem_u64_at_spec(out, out_dtype, q)]
            0 <= q < plan.num_elems_spec()
        implies ({
            let coord_q = crate::tile_proof::box_global_coord_spec(box_start, box_shape, q as nat);
            let g_q = coord_to_flat_spec(coord_q, shape);
            elem_u64_at_spec(out, out_dtype, q)
                == elem_u64_at_spec(full_bytes, out_dtype, g_q as int)
        }) by {
            reveal(crate::tile_proof::box_elem_slot_and_loc_spec);
            assert(q == 0);
            let _ = elem_u64_at_spec(out, out_dtype, 0);
            assert(0int * bwi == 0int) by (nonlinear_arith);
        };
        return;
    }

    assert forall|q: int| #![trigger elem_u64_at_spec(out, out_dtype, q)]
        0 <= q < plan.num_elems_spec()
    implies ({
        let coord_q = crate::tile_proof::box_global_coord_spec(box_start, box_shape, q as nat);
        let g_q = coord_to_flat_spec(coord_q, shape);
        elem_u64_at_spec(out, out_dtype, q)
            == elem_u64_at_spec(full_bytes, out_dtype, g_q as int)
    }) by {
        let _ = elem_u64_at_spec(out, out_dtype, q);
        let qn = q as nat;
        let coord_q = crate::tile_proof::box_global_coord_spec(box_start, box_shape, qn);
        let g_q = coord_to_flat_spec(coord_q, shape);
        let (slot, loc) = crate::tile_proof::box_elem_slot_and_loc_spec(
            shape, box_start, box_shape, plan.tc_lo_spec(), plan.sub_grid_spec(), clamped_sc, q,
        );
        let _ = fetched_tiles[slot as int];
        let _ = plan.tile_ids_spec()[slot as int];
        let tid = plan.tile_ids_spec()[slot as int] as nat;
        assert(tid < tile_raws.len());
        lemma_box_slot_matches_global_tile(
            shape, grid, clamped_sc, box_start, box_shape,
            plan.tc_lo_spec(), plan.sub_grid_spec(), qn, slot, loc, tid, g_q,
        );
        assert(g_q < fdir.num_elems as nat);
        assert((loc as int) < tile_raws[tid as int].len());
        reveal(global_elem_from_tiles_spec);
        assert(elems[g_q as int] == cast_tiles[tid as int][loc as int]);
        crate::cast::lemma_cast_elem_width_and_identity(
            fdir.dtype, out_spec, fdir.nodata, tile_raws[tid as int][loc as int],
            rounding_rand_u64_spec(out_spec.rounding, tid as u64, loc),
        );
        crate::tile_proof::lemma_u64_elems_to_le_bytes_at(elems, out_dtype, g_q);
    };
}

} // verus!
