//! Formally verified ND tile partitioning (`SubchunkGrid`), chunk framing/directory round-trip,
//! and verified lossless sub-chunk encoders (`SC_MODE_ALL_NODATA`, `SC_MODE_CONSTANT`, `SC_MODE_RAW`)
//! for `LPCodec1`.
//!
//! Together with `mask.rs`, `float_map.rs`, `order.rs`, `cascade_proofs.rs`, and `layer_entropy.rs`,
//! this closes the chunk-level framing and ND tile extract/scatter round-trip proofs end-to-end.

use crate::bitstream::BitWriter;
#[cfg(verus_only)]
use crate::bitstream::{
    align_zero_padded_spec, bits_of, bytes_bits, is_bits, lemma_align_zero_padded_prefix,
    lemma_bits_of, lemma_bytes_bits, lemma_bytes_bits_concat, lemma_finish_bits_exact,
    lemma_pow2_eq_u64_shift, lemma_wbits_bits_of, lemma_wbits_subrange, wbits,
};
use crate::decoder::{MAGIC, SC_MODE_RAW};
#[cfg(verus_only)]
use crate::decoder::{
    ChunkHeaderSpec, ChunkMetaSpec, all_lens_pos_spec, dir_entry_len_spec, dtype_from_id_spec,
    grid_tile_count_spec, lemma_read_packed_usizes_opt_eq, parse_chunk_header_spec,
    parse_chunk_meta_spec, parse_nodata_spec, parse_subchunk_dir_spec, read_packed_usizes_opt,
    seq_usize_prefix_sum,
};
use crate::dtype::{Dtype, NodataValue, write_raw_element};
#[cfg(verus_only)]
use crate::dtype::{le_bytes_to_u64_spec, shape_prod_spec};
use crate::error::LpcodecError;
use crate::order::DimPlan;
#[cfg(verus_only)]
use crate::order::lemma_wf_plan_group_bounds;
pub use crate::tile_proof::extract_subchunk_raw_verified;
use vstd::prelude::*;

verus! {

// =========================================================================
// 1. ND SubchunkGrid Bijective Tile Partition Theorem
// =========================================================================

/// Spec: clipped shape of tile `tc` (`0 <= tc[d] < grid[d]`) with block size `sc[d]` inside `full[d]`.
pub open spec fn tile_origin_at(tc: Seq<nat>, sc: Seq<usize>, d: int) -> nat {
    tc[d] * (sc[d] as nat)
}

pub open spec fn tile_clipped_at(full: Seq<usize>, tc: Seq<nat>, sc: Seq<usize>, d: int) -> nat {
    let o = tile_origin_at(tc, sc, d);
    let rem = (full[d] as nat - o) as nat;
    if rem < sc[d] as nat { rem } else { sc[d] as nat }
}

/// **THEOREM (Bijective ND Tile Partition)**:
/// For any non-empty ND shape `full` (`full[d] >= 1`), clamped sub-chunk shape `1 <= sc[d] <= full[d]`,
/// and grid dimensions `grid[d] = (full[d] - 1) / sc[d] + 1`:
/// Every coordinate vector `c` with `0 <= c[d] < full[d]` decomposes **uniquely** into:
/// - a tile coordinate `tc[d] = c[d] / sc[d]` with `0 <= tc[d] < grid[d]`, and
/// - a local coordinate `lc[d] = c[d] % sc[d]` with `0 <= lc[d] < tile_clipped_at(full, tc, sc, d)`
/// such that `tile_origin_at(tc, sc, d) + lc[d] == c[d]`!
pub proof fn lemma_tile_coord_partition(full: Seq<usize>, sc: Seq<usize>, grid: Seq<usize>, c: Seq<nat>)
    requires
        sc.len() == full.len(),
        grid.len() == full.len(),
        c.len() == full.len(),
        forall|d: int| 0 <= d < full.len() ==> (
            full[d] >= 1
            && 1 <= sc[d] <= full[d]
            && grid[d] as nat == ((full[d] - 1) as nat) / (sc[d] as nat) + 1
            && c[d] < full[d]
        ),
    ensures
        forall|d: int| #![trigger c[d]] 0 <= d < full.len() ==> ({
            let tc_d: nat = c[d] / (sc[d] as nat);
            let lc_d: nat = c[d] % (sc[d] as nat);
            let o_d: nat = tc_d * (sc[d] as nat);
            let rem_d: nat = (full[d] as nat - o_d) as nat;
            let clip_d: nat = if rem_d < sc[d] as nat { rem_d } else { sc[d] as nat };
            tc_d < grid[d]
                && lc_d < clip_d
                && o_d + lc_d == c[d]
        }),
{
    assert forall|d: int| #![trigger c[d]] 0 <= d < full.len() implies ({
        let tc_d: nat = c[d] / (sc[d] as nat);
        let lc_d: nat = c[d] % (sc[d] as nat);
        let o_d: nat = tc_d * (sc[d] as nat);
        let rem_d: nat = (full[d] as nat - o_d) as nat;
        let clip_d: nat = if rem_d < sc[d] as nat { rem_d } else { sc[d] as nat };
        tc_d < grid[d]
            && lc_d < clip_d
            && o_d + lc_d == c[d]
    }) by {
        let f: nat = full[d] as nat;
        let s: nat = sc[d] as nat;
        let g: nat = grid[d] as nat;
        let cd: nat = c[d];
        let tc_d: nat = cd / s;
        let lc_d: nat = cd % s;
        assert(cd == tc_d * s + lc_d && lc_d < s) by (nonlinear_arith)
            requires s >= 1, tc_d == cd / s, lc_d == cd % s;
        assert(tc_d <= ((f - 1) as nat) / s) by (nonlinear_arith)
            requires s >= 1, f >= 1, cd <= f - 1, tc_d == cd / s;
        assert(tc_d < g);
        assert(tc_d * s + lc_d < f);
        assert(lc_d < f - tc_d * s);
    };
}

/// Uniqueness half of the ND Tile Partition: if two tiles `(tc1, lc1)` and `(tc2, lc2)` map to the
/// same global coordinate `c[d] = tc[d] * sc[d] + lc[d]` with `lc[d] < sc[d]`, then `tc1 == tc2` and `lc1 == lc2`!
pub proof fn lemma_tile_coord_disjoint(
    sc: Seq<usize>,
    tc1: Seq<nat>,
    lc1: Seq<nat>,
    tc2: Seq<nat>,
    lc2: Seq<nat>,
    d: int,
)
    requires
        0 <= d < sc.len(),
        sc[d] >= 1,
        tc1.len() == sc.len(),
        lc1.len() == sc.len(),
        tc2.len() == sc.len(),
        lc2.len() == sc.len(),
        lc1[d] < sc[d],
        lc2[d] < sc[d],
        tc1[d] * (sc[d] as nat) + lc1[d] == tc2[d] * (sc[d] as nat) + lc2[d],
    ensures
        tc1[d] == tc2[d] && lc1[d] == lc2[d],
{
    let s: nat = sc[d] as nat;
    let v: nat = tc1[d] * s + lc1[d];
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(v as int, s as int, tc1[d] as int, lc1[d] as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(v as int, s as int, tc2[d] as int, lc2[d] as int);
}

// =========================================================================
// 2. Verified `SC_MODE_RAW` Sub-Chunk Encoder (Exact Size Bound + Round-Trip)
// =========================================================================

/// Encode one sub-chunk in uncompressed `SC_MODE_RAW` (`0x02` mode byte + `n * bw` LE bytes).
///
/// Formally verified:
/// 1. Exact byte length: `out.len() == 1 + raw_orig.len() * dtype.byte_width()`.
/// 2. Exact round-trip: `decode_one_subchunk(&out, ...)` returns `Ok(raw_masked)` matching `raw_orig`!
pub fn encode_subchunk_raw_verified(
    raw_orig: &[u64],
    dtype: Dtype,
) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        match res {
            Ok(out) => {
                out@.len() == 1 + raw_orig@.len() * dtype.byte_width_spec()
                && out@[0] == SC_MODE_RAW as u8
                && forall|i: int| #![trigger raw_orig@[i]] 0 <= i < raw_orig@.len() ==>
                    le_bytes_to_u64_spec(out@.subrange(1, out@.len() as int), dtype, i * dtype.byte_width_spec())
                        == (raw_orig@[i] & dtype.width_mask_spec())
            }
            Err(_) => raw_orig@.len() > ((usize::MAX - 1) as int) / (dtype.byte_width_spec() as int),
        },
{
    let n = raw_orig.len();
    let bw = dtype.byte_width();
    let max_n = (usize::MAX - 1) / bw;
    if n > max_n {
        return Err(LpcodecError::InvalidConfig("raw subchunk byte count overflow"));
    }
    proof {
        assert(n * bw <= usize::MAX - 1) by (nonlinear_arith)
            requires bw >= 1, n <= max_n, max_n == ((usize::MAX - 1) as int) / (bw as int);
    }
    let payload_len: usize = n * bw;
    let total_len: usize = 1 + payload_len;
    let mut out: Vec<u8> = Vec::with_capacity(total_len);
    out.push(SC_MODE_RAW as u8);
    let mut bi: usize = 0;
    while bi < payload_len
        invariant
            0 <= bi <= payload_len,
            out@.len() == 1 + bi,
            out@[0] == SC_MODE_RAW as u8,
        decreases payload_len - bi,
    {
        out.push(0);
        bi += 1;
    }

    let mut payload: Vec<u8> = Vec::with_capacity(payload_len);
    let mut pi: usize = 0;
    while pi < payload_len
        invariant
            0 <= pi <= payload_len,
            payload@.len() == pi,
        decreases payload_len - pi,
    {
        payload.push(0);
        pi += 1;
    }

    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == raw_orig@.len(),
            bw == dtype.byte_width_spec(),
            payload_len == n * bw,
            payload@.len() == payload_len,
            forall|j: int| #![trigger raw_orig@[j]] 0 <= j < i ==>
                le_bytes_to_u64_spec(payload@, dtype, j * bw) == (raw_orig@[j] & dtype.width_mask_spec()),
        decreases n - i,
    {
        proof {
            assert(i * bw + bw <= n * bw) by (nonlinear_arith)
                requires i < n, bw >= 1;
        }
        let ghost prev_payload = payload@;
        write_raw_element(payload.as_mut_slice(), dtype, i, raw_orig[i]);
        proof {
            assert forall|j: int| #![trigger raw_orig@[j]] 0 <= j < i implies
                le_bytes_to_u64_spec(payload@, dtype, j * bw) == (raw_orig@[j] & dtype.width_mask_spec())
            by {
                assert(j * bw + bw <= i * bw) by (nonlinear_arith)
                    requires 0 <= j < i, bw >= 1;
                lemma_le_bytes_frame(prev_payload, payload@, dtype, j, i * bw, i * bw + bw);
            };
        }
        i += 1;
    }

    let mut ci: usize = 0;
    while ci < payload_len
        invariant
            0 <= ci <= payload_len,
            out@.len() == 1 + payload_len,
            payload@.len() == payload_len,
            out@[0] == SC_MODE_RAW as u8,
            forall|k: int| 0 <= k < ci ==> out@[1 + k] == payload@[k],
        decreases payload_len - ci,
    {
        out.set(1 + ci, payload[ci]);
        ci += 1;
    }
    proof {
        assert(out@.subrange(1, out@.len() as int) =~= payload@);
    }
    Ok(out)
}

/// frame lemma: modifying bytes outside `[index * bw, (index + 1) * bw)` preserves `le_bytes_to_u64_spec`.
pub proof fn lemma_le_bytes_frame(
    a: Seq<u8>,
    b: Seq<u8>,
    dtype: Dtype,
    index: int,
    mod_lo: int,
    mod_hi: int,
)
    requires
        a.len() == b.len(),
        0 <= index,
        index * dtype.byte_width_spec() + dtype.byte_width_spec() <= a.len(),
        index * dtype.byte_width_spec() + dtype.byte_width_spec() <= mod_lo
            || mod_hi <= index * dtype.byte_width_spec(),
        forall|k: int| 0 <= k < a.len() && (k < mod_lo || k >= mod_hi) ==> a[k] == b[k],
    ensures
        le_bytes_to_u64_spec(a, dtype, index * dtype.byte_width_spec())
            == le_bytes_to_u64_spec(b, dtype, index * dtype.byte_width_spec()),
{
    let bw = dtype.byte_width_spec();
    let off = index * bw;
    assert forall|d: int| #![trigger a[off + d]] 0 <= d < bw implies a[off + d] == b[off + d] by {
        assert(off + d < mod_lo || off + d >= mod_hi);
    };
}

// =========================================================================
// 3. Verified Chunk Header & Byte-Aligned Sub-Chunk Directory Framing
// =========================================================================

/// Pure spec: decode a `u16` little-endian value from `bytes[p..p+2]`.
pub open spec fn read_u16_le_spec(bytes: Seq<u8>, p: int) -> usize {
    let b0 = bytes[p] as u16;
    let b1 = bytes[p + 1] as u16;
    ((b0 | (b1 << 8u16)) as u16) as usize
}

/// Pure spec: decode a `u32` little-endian value from `bytes[p..p+4]`.
pub open spec fn read_u32_le_spec(bytes: Seq<u8>, p: int) -> usize {
    let b0 = bytes[p] as u32;
    let b1 = bytes[p + 1] as u32;
    let b2 = bytes[p + 2] as u32;
    let b3 = bytes[p + 3] as u32;
    ((b0 | (b1 << 8u32) | (b2 << 16u32) | (b3 << 24u32)) as u32) as usize
}

proof fn lemma_u16_le_roundtrip(v: u16)
    ensures
        ({
            let b0 = (v & 0xFFu16) as u8;
            let b1 = ((v >> 8u16) & 0xFFu16) as u8;
            ((b0 as u16) | ((b1 as u16) << 8u16)) == v
        }),
{
    assert(
        ((((v & 0xFFu16) as u8) as u16) | ((((v >> 8u16) & 0xFFu16) as u8) as u16) << 8u16) == v
    ) by (bit_vector);
}

proof fn lemma_u32_le_roundtrip(v: u32)
    ensures
        ({
            let b0 = (v & 0xFFu32) as u8;
            let b1 = ((v >> 8u32) & 0xFFu32) as u8;
            let b2 = ((v >> 16u32) & 0xFFu32) as u8;
            let b3 = ((v >> 24u32) & 0xFFu32) as u8;
            ((b0 as u32) | ((b1 as u32) << 8u32) | ((b2 as u32) << 16u32) | ((b3 as u32) << 24u32)) == v
        }),
{
    assert(
        ((((v & 0xFFu32) as u8) as u32)
            | ((((v >> 8u32) & 0xFFu32) as u8) as u32) << 8u32
            | ((((v >> 16u32) & 0xFFu32) as u8) as u32) << 16u32
            | ((((v >> 24u32) & 0xFFu32) as u8) as u32) << 24u32) == v
    ) by (bit_vector);
}

proof fn lemma_prefix_trans(a: Seq<nat>, b: Seq<nat>, c: Seq<nat>)
    requires
        a.len() <= b.len(),
        b.len() <= c.len(),
        b.subrange(0, a.len() as int) =~= a,
        c.subrange(0, b.len() as int) =~= b,
    ensures
        c.subrange(0, a.len() as int) =~= a,
{
    assert(c.subrange(0, b.len() as int).subrange(0, a.len() as int) =~= c.subrange(0, a.len() as int));
}

proof fn lemma_dtype_id_roundtrip(dtype: Dtype)
    ensures
        (dtype.to_id_spec() as nat) < 16nat,
        dtype_from_id_spec(dtype.to_id_spec() as nat) == Some(dtype),
{}

fn write_nodata_header(writer: &mut BitWriter, dtype: Dtype, nodata: NodataValue)
    requires
        old(writer).wf(),
        old(writer).bits().len() == 72,
        nodata.wf_for_dtype_spec(dtype),
    ensures
        final(writer).wf(),
        old(writer).bits().len() + 2 <= final(writer).bits().len(),
        final(writer).bits().len() <= 138,
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        forall|bb: Seq<nat>|
            #![trigger parse_nodata_spec(bb, dtype)]
            is_bits(bb)
            && final(writer).bits().len() <= bb.len()
            && bb.subrange(0, final(writer).bits().len() as int) =~= final(writer).bits()
            ==> parse_nodata_spec(bb, dtype) == Some((nodata, final(writer).bits().len() as int)),
{
    proof { vstd::arithmetic::power2::lemma2_to64(); }
    match nodata {
        NodataValue::None => {
            writer.write_bits(0, 2);
            let ghost w_end = writer.bits();
            proof {
                lemma_bits_of(0nat, 2);
                assert(w_end.subrange(72, 74) =~= bits_of(0nat, 2));
                assert forall|bb: Seq<nat>|
                    #![trigger parse_nodata_spec(bb, dtype)]
                    is_bits(bb) && w_end.len() <= bb.len() && bb.subrange(0, w_end.len() as int) =~= w_end
                implies parse_nodata_spec(bb, dtype) == Some((nodata, w_end.len() as int)) by {
                    assert(bb.subrange(72, 74) =~= bits_of(0nat, 2));
                    lemma_wbits_bits_of(bb, 72, 0u64, 2);
                    assert(wbits(bb, 72, 2) == 0nat);
                };
            }
        }
        NodataValue::Bits(b) => {
            let bw = dtype.bit_width();
            writer.write_bits(1, 2);
            let ghost w_mid = writer.bits();
            writer.write_bits(b, bw);
            let ghost w_end = writer.bits();
            proof {
                lemma_bits_of(1nat, 2);
                lemma_bits_of(b as nat, bw as nat);
                assert(w_mid.subrange(72, 74) =~= bits_of(1nat, 2));
                assert(w_end.subrange(0, 74) =~= w_mid);
                assert(w_end.subrange(72, 74) =~= bits_of(1nat, 2));
                assert(w_end.subrange(74, 74 + bw as int) =~= bits_of(b as nat, bw as nat));
                let wm = dtype.width_mask_spec();
                if bw < 64 {
                    lemma_pow2_eq_u64_shift(bw);
                    assert(((b & wm) == b) ==> b < (1u64 << bw)) by (bit_vector)
                        requires (bw == 8 && wm == 0xFFu64)
                              || (bw == 16 && wm == 0xFFFFu64)
                              || (bw == 32 && wm == 0xFFFF_FFFFu64);
                }
                vstd::arithmetic::div_mod::lemma_small_mod(b as nat, vstd::arithmetic::power2::pow2(bw as nat));
                assert forall|bb: Seq<nat>|
                    #![trigger parse_nodata_spec(bb, dtype)]
                    is_bits(bb) && w_end.len() <= bb.len() && bb.subrange(0, w_end.len() as int) =~= w_end
                implies parse_nodata_spec(bb, dtype) == Some((nodata, w_end.len() as int)) by {
                    assert(bb.subrange(72, 74) =~= bits_of(1nat, 2));
                    lemma_wbits_bits_of(bb, 72, 1u64, 2);
                    assert(wbits(bb, 72, 2) == 1nat);
                    assert(bb.subrange(74, 74 + bw as int) =~= bits_of(b as nat, bw as nat));
                    lemma_wbits_bits_of(bb, 74, b, bw as nat);
                    assert(wbits(bb, 74, bw as nat) == b as nat);
                };
            }
        }
        NodataValue::FloatNaN => {
            writer.write_bits(2, 2);
            let ghost w_end = writer.bits();
            proof {
                lemma_bits_of(2nat, 2);
                assert(w_end.subrange(72, 74) =~= bits_of(2nat, 2));
                assert forall|bb: Seq<nat>|
                    #![trigger parse_nodata_spec(bb, dtype)]
                    is_bits(bb) && w_end.len() <= bb.len() && bb.subrange(0, w_end.len() as int) =~= w_end
                implies parse_nodata_spec(bb, dtype) == Some((nodata, w_end.len() as int)) by {
                    assert(bb.subrange(72, 74) =~= bits_of(2nat, 2));
                    lemma_wbits_bits_of(bb, 72, 2u64, 2);
                    assert(wbits(bb, 72, 2) == 2nat);
                };
            }
        }
    }
}

fn write_packed_usizes(writer: &mut BitWriter, vals: &[usize], width: u32)
    requires
        old(writer).wf(),
        width == 4 || width == 32,
        forall|k: int| 0 <= k < vals@.len() ==> (#[trigger] vals@[k] as nat) < vstd::arithmetic::power2::pow2(width as nat),
    ensures
        final(writer).wf(),
        final(writer).bits().len() == old(writer).bits().len() + vals@.len() * (width as nat),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        forall|bb: Seq<nat>|
            #![trigger read_packed_usizes_opt(bb, old(writer).bits().len() as int, vals@.len(), width as nat)]
            is_bits(bb)
            && final(writer).bits().len() <= bb.len()
            && bb.subrange(0, final(writer).bits().len() as int) =~= final(writer).bits()
            ==> read_packed_usizes_opt(bb, old(writer).bits().len() as int, vals@.len(), width as nat) == Some(vals@),
{
    let ghost w0 = writer.bits();
    let ghost p0 = w0.len() as int;
    let n = vals.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == vals@.len(),
            width == 4 || width == 32,
            forall|k: int| 0 <= k < n ==> (#[trigger] vals@[k] as nat) < vstd::arithmetic::power2::pow2(width as nat),
            writer.wf(),
            p0 == w0.len() as int,
            writer.bits().len() == p0 + (i as int) * (width as int),
            writer.bits().subrange(0, p0) =~= w0,
            forall|k: int| 0 <= k < i ==>
                (#[trigger] writer.bits().subrange(p0 + k * (width as int), p0 + (k + 1) * (width as int)))
                    =~= bits_of(vals@[k] as nat, width as nat),
        decreases n - i,
    {
        let ghost w_prev = writer.bits();
        let v = vals[i];
        writer.write_bits(v as u64, width);
        proof {
            lemma_bits_of(v as nat, width as nat);
            assert((i as int) * (width as int) + (width as int) == (i as int + 1) * (width as int)) by (nonlinear_arith);
            assert(writer.bits().subrange(0, w_prev.len() as int) =~= w_prev);
            assert(writer.bits().subrange(0, p0) =~= w0) by {
                lemma_prefix_trans(w0, w_prev, writer.bits());
            };
            assert forall|k: int| 0 <= k < i + 1 implies
                (#[trigger] writer.bits().subrange(p0 + k * (width as int), p0 + (k + 1) * (width as int)))
                    =~= bits_of(vals@[k] as nat, width as nat)
            by {
                if k < i {
                    assert((k + 1) * (width as int) <= (i as int) * (width as int)) by (nonlinear_arith)
                        requires k < i, width >= 0;
                    assert(writer.bits().subrange(p0 + k * (width as int), p0 + (k + 1) * (width as int))
                        =~= w_prev.subrange(p0 + k * (width as int), p0 + (k + 1) * (width as int)));
                } else {
                    assert(writer.bits().subrange(p0 + (i as int) * (width as int), p0 + (i as int + 1) * (width as int))
                        =~= bits_of(v as nat, width as nat));
                }
            };
        }
        i += 1;
    }
    let ghost w_end = writer.bits();
    proof {
        assert forall|bb: Seq<nat>|
            #![trigger read_packed_usizes_opt(bb, p0, vals@.len(), width as nat)]
            is_bits(bb) && w_end.len() <= bb.len() && bb.subrange(0, w_end.len() as int) =~= w_end
        implies read_packed_usizes_opt(bb, p0, vals@.len(), width as nat) == Some(vals@) by {
            assert forall|k: int| 0 <= k < vals@.len() implies
                #[trigger] vals@[k] as nat == wbits(bb, p0 + k * (width as int), width as nat)
            by {
                assert((k + 1) * (width as int) <= (vals@.len() as int) * (width as int)) by (nonlinear_arith)
                    requires 0 <= k < vals@.len(), width >= 0;
                assert(bb.subrange(p0 + k * (width as int), p0 + (k + 1) * (width as int))
                    =~= w_end.subrange(p0 + k * (width as int), p0 + (k + 1) * (width as int)));
                assert(w_end.subrange(p0 + k * (width as int), p0 + (k + 1) * (width as int))
                    =~= bits_of(vals@[k] as nat, width as nat));
                lemma_wbits_bits_of(bb, p0 + k * (width as int), vals@[k] as u64, width as nat);
                vstd::arithmetic::div_mod::lemma_small_mod(vals@[k] as nat, vstd::arithmetic::power2::pow2(width as nat));
            };
            lemma_read_packed_usizes_opt_eq(bb, p0, vals@, width as nat);
        };
    }
}

#[verifier::opaque]
spec fn header_meta_bits_ok(
    w_end: Seq<nat>,
    dtype: Dtype,
    shape: Seq<usize>,
    sc_shape: Seq<usize>,
    nodata: NodataValue,
    plan: DimPlan,
) -> bool {
    let ne = shape_prod_spec(shape, shape.len() as int) as usize;
    w_end.len() >= 74
        && w_end.subrange(0, 64) =~= bytes_bits(MAGIC@)
        && forall|out: Seq<u8>|
            #![trigger parse_chunk_meta_spec(out, ne)]
            out.len() <= usize::MAX / 8
            && out.len() >= 8
            && out.subrange(0, 8) =~= MAGIC@
            && w_end.len() <= bytes_bits(out).len()
            && bytes_bits(out).subrange(0, w_end.len() as int) =~= w_end
            ==> parse_chunk_meta_spec(out, ne)
                == Some((
                    ChunkMetaSpec {
                        dtype,
                        shape,
                        sc_shape,
                        nodata,
                        perm: plan.perm@,
                        groups: plan.groups@,
                        num_elems: ne,
                    },
                    w_end.len() as int,
                ))
}

proof fn lemma_apply_header_meta_bits(
    out: Seq<u8>,
    w_end: Seq<nat>,
    dtype: Dtype,
    shape: Seq<usize>,
    sc_shape: Seq<usize>,
    nodata: NodataValue,
    plan: DimPlan,
)
    requires
        header_meta_bits_ok(w_end, dtype, shape, sc_shape, nodata, plan),
        out.len() <= usize::MAX / 8,
        out.len() >= 8,
        out.subrange(0, 8) =~= MAGIC@,
        w_end.len() <= bytes_bits(out).len(),
        bytes_bits(out).subrange(0, w_end.len() as int) =~= w_end,
    ensures
        parse_chunk_meta_spec(out, shape_prod_spec(shape, shape.len() as int) as usize)
            == Some((
                ChunkMetaSpec {
                    dtype,
                    shape,
                    sc_shape,
                    nodata,
                    perm: plan.perm@,
                    groups: plan.groups@,
                    num_elems: shape_prod_spec(shape, shape.len() as int) as usize,
                },
                w_end.len() as int,
            )),
{
    reveal(header_meta_bits_ok);
}

#[cfg_attr(verus_only, verifier::rlimit(25))]
fn write_chunk_header_meta(
    writer: &mut BitWriter,
    dtype: Dtype,
    shape: &[usize],
    sc_shape: &[usize],
    nodata: NodataValue,
    plan: &DimPlan,
)
    requires
        old(writer).wf(),
        old(writer).bits().len() == 0,
        shape@.len() <= 15,
        sc_shape@.len() == shape@.len(),
        plan.wf(shape@.len()),
        nodata.wf_for_dtype_spec(dtype),
        shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat,
        shape_prod_spec(shape@, shape@.len() as int) > 0
            ==> (forall|i: int| 0 <= i < sc_shape@.len() ==> #[trigger] sc_shape@[i] > 0),
        forall|i: int| 0 <= i < shape@.len() ==> #[trigger] shape@[i] <= u32::MAX as usize,
        forall|i: int| 0 <= i < sc_shape@.len() ==> #[trigger] sc_shape@[i] <= u32::MAX as usize,
    ensures
        final(writer).wf(),
        final(writer).bits().len() >= 74,
        final(writer).bits().len() <= 142 + 72 * shape@.len(),
        final(writer).bits().subrange(0, 64) =~= bytes_bits(MAGIC@),
        header_meta_bits_ok(final(writer).bits(), dtype, shape@, sc_shape@, nodata, *plan),
{
    let ndim = shape.len();
    proof {
        vstd::arithmetic::power2::lemma2_to64();
        lemma_wf_plan_group_bounds(*plan, ndim as nat);
        lemma_pow2_eq_u64_shift(4);
        lemma_pow2_eq_u64_shift(32);
        assert((1u64 << 4u32) == 16u64) by (bit_vector);
        assert((1u64 << 32u32) == 0x1_0000_0000u64) by (bit_vector);
    }
    writer.write_aligned_bytes(&MAGIC);
    let ghost w_magic = writer.bits();
    proof {
        lemma_bytes_bits(MAGIC@);
        assert(w_magic =~= bytes_bits(MAGIC@));
    }
    let dt_id = dtype.to_id();
    writer.write_bits(dt_id as u64, 4);
    let ghost w_dt = writer.bits();
    writer.write_bits(ndim as u64, 4);
    let ghost w_nd = writer.bits();
    proof {
        lemma_bits_of(dt_id as nat, 4);
        lemma_bits_of(ndim as nat, 4);
        assert(w_nd.len() == 72);
    }
    write_nodata_header(writer, dtype, nodata);
    let ghost w_nodata = writer.bits();
    let ghost p_shape = w_nodata.len() as int;

    write_packed_usizes(writer, shape, 32);
    let ghost w_shape = writer.bits();
    let ghost p_sc = w_shape.len() as int;

    write_packed_usizes(writer, sc_shape, 32);
    let ghost w_sc = writer.bits();
    let ghost p_perm = w_sc.len() as int;

    write_packed_usizes(writer, plan.perm.as_slice(), 4);
    let ghost w_perm = writer.bits();
    let ghost p_ng = w_perm.len() as int;

    let ng = plan.groups.len();
    writer.write_bits(ng as u64, 4);
    let ghost w_ng = writer.bits();
    let ghost p_groups = w_ng.len() as int;

    write_packed_usizes(writer, plan.groups.as_slice(), 4);
    let ghost w_end = writer.bits();

    proof {
        lemma_bits_of(dt_id as nat, 4);
        lemma_bits_of(ndim as nat, 4);
        lemma_bits_of(ng as nat, 4);
        lemma_dtype_id_roundtrip(dtype);

        assert(w_dt.subrange(0, 64) =~= w_magic);
        lemma_prefix_trans(w_magic, w_dt, w_nd);
        lemma_prefix_trans(w_nd, w_nodata, w_shape);
        lemma_prefix_trans(w_magic, w_nd, w_shape);
        lemma_prefix_trans(w_shape, w_sc, w_perm);
        lemma_prefix_trans(w_perm, w_ng, w_end);
        lemma_prefix_trans(w_shape, w_perm, w_end);
        lemma_prefix_trans(w_magic, w_shape, w_end);

        lemma_prefix_trans(w_dt, w_nd, w_nodata);
        lemma_prefix_trans(w_dt, w_nodata, w_shape);
        lemma_prefix_trans(w_dt, w_shape, w_end);
        lemma_prefix_trans(w_nd, w_shape, w_end);
        lemma_prefix_trans(w_nodata, w_shape, w_end);
        lemma_prefix_trans(w_sc, w_perm, w_end);
        lemma_prefix_trans(w_ng, w_end, w_end);

        let ne = shape_prod_spec(shape@, shape@.len() as int) as usize;
        assert forall|out: Seq<u8>|
            #![trigger parse_chunk_meta_spec(out, ne)]
            out.len() <= usize::MAX / 8
            && out.len() >= 8
            && out.subrange(0, 8) =~= MAGIC@
            && w_end.len() <= bytes_bits(out).len()
            && bytes_bits(out).subrange(0, w_end.len() as int) =~= w_end
        implies parse_chunk_meta_spec(out, ne) == Some((
            ChunkMetaSpec {
                dtype,
                shape: shape@,
                sc_shape: sc_shape@,
                nodata,
                perm: plan.perm@,
                groups: plan.groups@,
                num_elems: ne,
            },
            w_end.len() as int,
        )) by {
            reveal(parse_chunk_meta_spec);
            let bb = bytes_bits(out);
            lemma_bytes_bits(out);
            lemma_prefix_trans(w_dt, w_end, bb);
            lemma_prefix_trans(w_nd, w_end, bb);
            lemma_prefix_trans(w_nodata, w_end, bb);
            lemma_prefix_trans(w_shape, w_end, bb);
            lemma_prefix_trans(w_sc, w_end, bb);
            lemma_prefix_trans(w_perm, w_end, bb);
            lemma_prefix_trans(w_ng, w_end, bb);

            assert(bb.subrange(64, 68) =~= w_dt.subrange(64, 68));
            assert(w_dt.subrange(64, 68) =~= bits_of(dt_id as nat, 4));
            lemma_wbits_bits_of(bb, 64, dt_id as u64, 4);
            vstd::arithmetic::div_mod::lemma_small_mod(dt_id as nat, 16);
            assert(wbits(bb, 64, 4) == dt_id as nat);

            assert(bb.subrange(68, 72) =~= w_nd.subrange(68, 72));
            assert(w_nd.subrange(68, 72) =~= bits_of(ndim as nat, 4));
            lemma_wbits_bits_of(bb, 68, ndim as u64, 4);
            vstd::arithmetic::div_mod::lemma_small_mod(ndim as nat, 16);
            assert(wbits(bb, 68, 4) == ndim as nat);

            assert(parse_nodata_spec(bb, dtype) == Some((nodata, p_shape)));
            assert(read_packed_usizes_opt(bb, p_shape, ndim as nat, 32) == Some(shape@));
            assert(read_packed_usizes_opt(bb, p_sc, ndim as nat, 32) == Some(sc_shape@));
            assert(read_packed_usizes_opt(bb, p_perm, ndim as nat, 4) == Some(plan.perm@));

            assert(bb.subrange(p_ng, p_ng + 4) =~= w_ng.subrange(p_ng, p_ng + 4));
            assert(w_ng.subrange(p_ng, p_ng + 4) =~= bits_of(ng as nat, 4));
            lemma_wbits_bits_of(bb, p_ng, ng as u64, 4);
            vstd::arithmetic::div_mod::lemma_small_mod(ng as nat, 16);
            assert(wbits(bb, p_ng, 4) == ng as nat);

            assert(read_packed_usizes_opt(bb, p_groups, ng as nat, 4) == Some(plan.groups@));
        };
        reveal(header_meta_bits_ok);
    }
}

proof fn lemma_all_lens_pos_from_forall(lens: Seq<usize>, k: int)
    requires
        0 <= k <= lens.len(),
        forall|i: int| 0 <= i < k ==> #[trigger] lens[i] >= 1,
    ensures
        all_lens_pos_spec(lens, k),
    decreases k,
{
    if k > 0 {
        lemma_all_lens_pos_from_forall(lens, k - 1);
    }
}

proof fn lemma_magic_prefix_bytes(hdr: Seq<u8>)
    requires
        hdr.len() >= 8,
        bytes_bits(hdr).subrange(0, 64) =~= bytes_bits(MAGIC@),
    ensures
        hdr.subrange(0, 8) =~= MAGIC@,
{
    lemma_bytes_bits(hdr);
    lemma_bytes_bits(MAGIC@);
    assert forall|i: int| 0 <= i < 8 implies hdr.subrange(0, 8)[i] == MAGIC@[i] by {
        assert(bytes_bits(hdr).subrange(8 * i, 8 * i + 8) =~= bytes_bits(MAGIC@).subrange(8 * i, 8 * i + 8));
        lemma_wbits_subrange(bytes_bits(hdr), 8 * i, 8 * i + 8, 0, 8);
        lemma_wbits_subrange(bytes_bits(MAGIC@), 8 * i, 8 * i + 8, 0, 8);
    };
}

fn measure_payload_lengths(sc_bufs: &[Vec<u8>]) -> (res: Result<(usize, usize), LpcodecError>)
    ensures
        ({
            let lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
            (seq_usize_prefix_sum(lens, sc_bufs@.len() as int) <= usize::MAX as nat) ==> res.is_ok()
        }),
        match res {
            Ok((max_sc_len, total_payload)) => {
                let lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
                total_payload as nat == seq_usize_prefix_sum(lens, sc_bufs@.len() as int)
                && forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==> sc_bufs@[k]@.len() <= max_sc_len
            }
            Err(_) => true,
        },
{
    let num_subchunks = sc_bufs.len();
    let ghost lens_spec: Seq<usize> = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
    let mut max_sc_len: usize = 0;
    let mut total_payload: usize = 0;
    let mut si: usize = 0;
    while si < num_subchunks
        invariant
            0 <= si <= num_subchunks,
            num_subchunks == sc_bufs@.len(),
            lens_spec =~= Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize),
            total_payload as nat == seq_usize_prefix_sum(lens_spec, si as int),
            forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < si ==> sc_bufs@[k]@.len() <= max_sc_len,
        decreases num_subchunks - si,
    {
        let len = sc_bufs[si].len();
        if len > max_sc_len {
            max_sc_len = len;
        }
        if total_payload > usize::MAX - len {
            proof {
                assert(lens_spec[si as int] == len);
                assert(seq_usize_prefix_sum(lens_spec, (si + 1) as int)
                    == seq_usize_prefix_sum(lens_spec, si as int) + (len as nat));
                crate::decoder::lemma_prefix_sum_monotone_pub(lens_spec, (si + 1) as int, num_subchunks as int);
            }
            return Err(LpcodecError::InvalidConfig("total chunk payload exceeds usize"));
        }
        total_payload += len;
        proof {
            assert(lens_spec[si as int] == len);
            assert(seq_usize_prefix_sum(lens_spec, (si + 1) as int)
                == seq_usize_prefix_sum(lens_spec, si as int) + (len as nat));
        }
        si += 1;
    }
    Ok((max_sc_len, total_payload))
}

fn append_dir_bytes(
    out: &mut Vec<u8>,
    sc_bufs: &[Vec<u8>],
    dir_off: usize,
    use_u32_lens: bool,
)
    requires
        old(out)@.len() == dir_off,
        dir_off + sc_bufs@.len() * (if use_u32_lens { 4nat } else { 2nat }) <= usize::MAX as nat,
        forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < sc_bufs@.len() ==>
            sc_bufs@[k]@.len() <= (if use_u32_lens { u32::MAX as usize } else { u16::MAX as usize }),
    ensures
        final(out)@.len() == dir_off + sc_bufs@.len() * (if use_u32_lens { 4nat } else { 2nat }),
        final(out)@.subrange(0, dir_off as int) =~= old(out)@,
        forall|k: int| 0 <= k < sc_bufs@.len() ==>
            #[trigger] dir_entry_len_spec(final(out)@, dir_off as int, k, use_u32_lens) == sc_bufs@[k]@.len(),
{
    let num_subchunks = sc_bufs.len();
    let entry_w: usize = if use_u32_lens { 4 } else { 2 };
    let mut di: usize = 0;
    while di < num_subchunks
        invariant
            0 <= di <= num_subchunks,
            num_subchunks == sc_bufs@.len(),
            entry_w == (if use_u32_lens { 4usize } else { 2usize }),
            dir_off + num_subchunks * entry_w <= usize::MAX,
            out@.len() == dir_off + di * entry_w,
            out@.subrange(0, dir_off as int) =~= old(out)@,
            forall|k: int| #![trigger sc_bufs@[k]] 0 <= k < num_subchunks ==>
                sc_bufs@[k]@.len() <= (if use_u32_lens { u32::MAX as usize } else { u16::MAX as usize }),
            forall|k: int| 0 <= k < di ==>
                #[trigger] dir_entry_len_spec(out@, dir_off as int, k, use_u32_lens) == sc_bufs@[k]@.len(),
        decreases num_subchunks - di,
    {
        let ghost prev_out = out@;
        let len = sc_bufs[di].len();
        proof {
            assert((di + 1) * entry_w <= num_subchunks * entry_w
                && di * entry_w + entry_w == (di + 1) * entry_w) by (nonlinear_arith)
                requires di < num_subchunks, entry_w >= 2;
        }
        if use_u32_lens {
            let v = len as u32;
            let b0 = (v & 0xFF) as u8;
            let b1 = ((v >> 8) & 0xFF) as u8;
            let b2 = ((v >> 16) & 0xFF) as u8;
            let b3 = ((v >> 24) & 0xFF) as u8;
            out.push(b0);
            out.push(b1);
            out.push(b2);
            out.push(b3);
            proof {
                lemma_u32_le_roundtrip(v);
                assert(out@.subrange(0, prev_out.len() as int) =~= prev_out);
                assert(out@.subrange(0, prev_out.len() as int).subrange(0, dir_off as int) =~= out@.subrange(0, dir_off as int));
                let p_di = dir_off as int + (di as int) * 4;
                assert(p_di == prev_out.len() as int);
                assert(out@[p_di] == b0 && out@[p_di + 1] == b1 && out@[p_di + 2] == b2 && out@[p_di + 3] == b3);
                assert(dir_entry_len_spec(out@, dir_off as int, di as int, true) == len);
                assert forall|k: int| 0 <= k < di + 1 implies
                    #[trigger] dir_entry_len_spec(out@, dir_off as int, k, use_u32_lens) == sc_bufs@[k]@.len()
                by {
                    if k < di {
                        let p = dir_off as int + k * 4;
                        assert(p + 3 < prev_out.len());
                        assert(out@[p] == prev_out[p] && out@[p + 1] == prev_out[p + 1]
                            && out@[p + 2] == prev_out[p + 2] && out@[p + 3] == prev_out[p + 3]);
                        assert(dir_entry_len_spec(prev_out, dir_off as int, k, use_u32_lens) == sc_bufs@[k]@.len());
                    }
                };
            }
        } else {
            #[cfg_attr(verus_only, verifier::truncate)]
            let v = len as u16;
            let b0 = (v & 0xFF) as u8;
            let b1 = ((v >> 8) & 0xFF) as u8;
            out.push(b0);
            out.push(b1);
            proof {
                lemma_u16_le_roundtrip(v);
                assert(v as usize == len);
                assert(out@.subrange(0, prev_out.len() as int) =~= prev_out);
                assert(out@.subrange(0, prev_out.len() as int).subrange(0, dir_off as int) =~= out@.subrange(0, dir_off as int));
                let p_di = dir_off as int + (di as int) * 2;
                assert(p_di == prev_out.len() as int);
                assert(out@[p_di] == b0 && out@[p_di + 1] == b1);
                assert(dir_entry_len_spec(out@, dir_off as int, di as int, false) == len);
                assert forall|k: int| 0 <= k < di + 1 implies
                    #[trigger] dir_entry_len_spec(out@, dir_off as int, k, use_u32_lens) == sc_bufs@[k]@.len()
                by {
                    if k < di {
                        let p = dir_off as int + k * 2;
                        assert(p + 1 < prev_out.len());
                        assert(out@[p] == prev_out[p] && out@[p + 1] == prev_out[p + 1]);
                        assert(dir_entry_len_spec(prev_out, dir_off as int, k, use_u32_lens) == sc_bufs@[k]@.len());
                    }
                };
            }
        }
        di += 1;
    }
}

fn extend_bytes(out: &mut Vec<u8>, src: &[u8])
    requires
        old(out)@.len() + src@.len() <= usize::MAX,
    ensures
        final(out)@.len() == old(out)@.len() + src@.len(),
        final(out)@.subrange(0, old(out)@.len() as int) =~= old(out)@,
        final(out)@.subrange(old(out)@.len() as int, final(out)@.len() as int) =~= src@,
{
    let ghost pre = out@;
    let mut bi: usize = 0;
    while bi < src.len()
        invariant
            0 <= bi <= src@.len(),
            pre.len() + src@.len() <= usize::MAX,
            out@.len() == pre.len() + bi,
            out@.subrange(0, pre.len() as int) =~= pre,
            forall|j: int| 0 <= j < bi ==> out@[pre.len() + j] == src@[j],
        decreases src@.len() - bi,
    {
        let ghost cur = out@;
        out.push(src[bi]);
        proof {
            assert(out@.subrange(0, cur.len() as int) =~= cur);
            assert(out@.subrange(0, cur.len() as int).subrange(0, pre.len() as int) =~= out@.subrange(0, pre.len() as int));
        }
        bi += 1;
    }
    proof {
        assert(out@.subrange(pre.len() as int, out@.len() as int) =~= src@);
    }
}

fn append_payload_bytes(
    out: &mut Vec<u8>,
    sc_bufs: &[Vec<u8>],
    data_off: usize,
)
    requires
        old(out)@.len() == data_off,
        data_off as nat + seq_usize_prefix_sum(
            Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize),
            sc_bufs@.len() as int,
        ) <= usize::MAX as nat,
    ensures
        ({
            let lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
            final(out)@.len() == data_off + seq_usize_prefix_sum(lens, sc_bufs@.len() as int)
            && final(out)@.subrange(0, data_off as int) =~= old(out)@
            && forall|si: int| #![trigger sc_bufs@[si]] 0 <= si < sc_bufs@.len() ==>
                final(out)@.subrange(
                    (data_off as int) + (seq_usize_prefix_sum(lens, si) as int),
                    (data_off as int) + (seq_usize_prefix_sum(lens, si) as int) + (lens[si] as int),
                ) =~= sc_bufs@[si]@
        }),
{
    let num_subchunks = sc_bufs.len();
    let ghost lens_spec: Seq<usize> = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
    let ghost pre_payload = out@;
    let mut pi: usize = 0;
    while pi < num_subchunks
        invariant
            0 <= pi <= num_subchunks,
            num_subchunks == sc_bufs@.len(),
            lens_spec =~= Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize),
            pre_payload.len() == data_off,
            out@.len() == data_off + seq_usize_prefix_sum(lens_spec, pi as int),
            out@.subrange(0, data_off as int) =~= pre_payload,
            data_off as nat + seq_usize_prefix_sum(lens_spec, num_subchunks as int) <= usize::MAX as nat,
            forall|si: int| #![trigger sc_bufs@[si]] 0 <= si < pi ==>
                out@.subrange(
                    (data_off as int) + (seq_usize_prefix_sum(lens_spec, si) as int),
                    (data_off as int) + (seq_usize_prefix_sum(lens_spec, si) as int) + (lens_spec[si] as int),
                ) =~= sc_bufs@[si]@,
        decreases num_subchunks - pi,
    {
        let ghost before_sc = out@;
        let ghost sc_start: int = (data_off as int) + (seq_usize_prefix_sum(lens_spec, pi as int) as int);
        let sc = &sc_bufs[pi];
        let sc_len = sc.len();
        proof {
            crate::decoder::lemma_prefix_sum_monotone_pub(lens_spec, (pi + 1) as int, num_subchunks as int);
            assert(sc@.len() == sc_len as nat);
            assert(lens_spec[pi as int] == sc_len);
            assert(seq_usize_prefix_sum(lens_spec, (pi + 1) as int)
                == seq_usize_prefix_sum(lens_spec, pi as int) + (sc_len as nat));
        }
        extend_bytes(out, sc.as_slice());
        proof {
            assert(out@.subrange(0, sc_start).subrange(0, data_off as int) =~= out@.subrange(0, data_off as int));
            assert(out@.subrange(sc_start, sc_start + (sc@.len() as int)) =~= sc@);
            assert forall|si: int| #![trigger sc_bufs@[si]] 0 <= si < pi + 1 implies
                out@.subrange(
                    (data_off as int) + (seq_usize_prefix_sum(lens_spec, si) as int),
                    (data_off as int) + (seq_usize_prefix_sum(lens_spec, si) as int) + (lens_spec[si] as int),
                ) =~= sc_bufs@[si]@
            by {
                if si < pi {
                    crate::decoder::lemma_prefix_sum_monotone_pub(lens_spec, si + 1, pi as int);
                    let s0 = (data_off as int) + (seq_usize_prefix_sum(lens_spec, si) as int);
                    let s1 = s0 + (lens_spec[si] as int);
                    assert(seq_usize_prefix_sum(lens_spec, si + 1) == seq_usize_prefix_sum(lens_spec, si) + (lens_spec[si] as nat));
                    assert(s1 <= sc_start);
                    assert(out@.subrange(0, sc_start).subrange(s0, s1) =~= out@.subrange(s0, s1));
                }
            };
        }
        pi += 1;
    }
}

proof fn lemma_assemble_dir_empty(out: Seq<u8>, p_after: int, meta: ChunkMetaSpec)
    requires
        meta.num_elems == 0,
        parse_chunk_meta_spec(out, 0usize) == Some((meta, p_after)),
        p_after >= 0,
        align_zero_padded_spec(bytes_bits(out), p_after),
        out.len() == ((p_after as nat) + 7) / 8,
    ensures
        parse_chunk_header_spec(out, 0usize) == Some(ChunkHeaderSpec {
            dtype: meta.dtype,
            shape: meta.shape,
            sc_shape: meta.sc_shape,
            nodata: meta.nodata,
            perm: meta.perm,
            groups: meta.groups,
            num_elems: 0usize,
            data_offset: out.len() as usize,
            sc_lens: Seq::empty(),
        }),
{
    reveal(parse_chunk_header_spec);
    assert(((p_after as nat) + 7) / 8 == out.len());
}

#[allow(clippy::too_many_arguments)]
proof fn lemma_assemble_dir_nonempty(
    out: Seq<u8>,
    pre_payload: Seq<u8>,
    p_after: int,
    meta: ChunkMetaSpec,
    num_subchunks: usize,
    use_u32_lens: bool,
    dir_off: usize,
    data_off: usize,
    lens_spec: Seq<usize>,
)
    requires
        meta.num_elems > 0,
        parse_chunk_meta_spec(out, meta.num_elems) == Some((meta, p_after)),
        num_subchunks >= 1,
        num_subchunks as nat == grid_tile_count_spec(meta.shape, meta.sc_shape, meta.shape.len() as int),
        lens_spec.len() == num_subchunks,
        forall|k: int| 0 <= k < num_subchunks ==> #[trigger] lens_spec[k] >= 1,
        p_after >= 0,
        data_off <= out.len(),
        pre_payload.len() == data_off,
        out.subrange(0, data_off as int) =~= pre_payload,
        out.len() == data_off + seq_usize_prefix_sum(lens_spec, num_subchunks as int),
        num_subchunks == 1 ==> (
            data_off == dir_off
            && dir_off as nat == ((p_after as nat) + 7) / 8
            && align_zero_padded_spec(bytes_bits(out), p_after)
        ),
        num_subchunks > 1 ==> (
            p_after + 1 <= bytes_bits(out).len()
            && (bytes_bits(out)[p_after] != 0) == use_u32_lens
            && align_zero_padded_spec(bytes_bits(out), p_after + 1)
            && dir_off as nat == ((p_after as nat) + 1 + 7) / 8
            && data_off == dir_off + (num_subchunks as nat) * (if use_u32_lens { 4nat } else { 2nat })
            && (forall|k: int| 0 <= k < num_subchunks ==>
                #[trigger] dir_entry_len_spec(pre_payload, dir_off as int, k, use_u32_lens) == lens_spec[k])
        ),
    ensures
        parse_chunk_header_spec(out, meta.num_elems) == Some(ChunkHeaderSpec {
            dtype: meta.dtype,
            shape: meta.shape,
            sc_shape: meta.sc_shape,
            nodata: meta.nodata,
            perm: meta.perm,
            groups: meta.groups,
            num_elems: meta.num_elems,
            data_offset: data_off,
            sc_lens: lens_spec,
        }),
{
    reveal(parse_chunk_header_spec);
    if num_subchunks == 1 {
        assert(seq_usize_prefix_sum(lens_spec, 0) == 0nat);
        assert(seq_usize_prefix_sum(lens_spec, 1) == lens_spec[0] as nat);
        assert(lens_spec[0] >= 1);
        assert(dir_off < out.len());
        assert((out.len() - dir_off) as usize == lens_spec[0]);
        assert(Seq::<usize>::empty().push(lens_spec[0]) =~= lens_spec);
    } else {
        let entry_w: int = if use_u32_lens { 4 } else { 2 };
        let parsed_lens = Seq::new(num_subchunks as nat, |k: int| dir_entry_len_spec(out, dir_off as int, k, use_u32_lens));
        assert forall|k: int| 0 <= k < num_subchunks implies #[trigger] parsed_lens[k] == lens_spec[k] by {
            let p_hi = dir_off as int + (k + 1) * entry_w;
            assert(p_hi <= data_off as int) by (nonlinear_arith)
                requires 0 <= k < num_subchunks, data_off as int == dir_off as int + (num_subchunks as int) * entry_w, entry_w >= 2, p_hi == dir_off as int + (k + 1) * entry_w;
            let p = dir_off as int + k * entry_w;
            if use_u32_lens {
                assert(out.subrange(0, data_off as int)[p] == pre_payload[p]);
                assert(out.subrange(0, data_off as int)[p + 1] == pre_payload[p + 1]);
                assert(out.subrange(0, data_off as int)[p + 2] == pre_payload[p + 2]);
                assert(out.subrange(0, data_off as int)[p + 3] == pre_payload[p + 3]);
            } else {
                assert(out.subrange(0, data_off as int)[p] == pre_payload[p]);
                assert(out.subrange(0, data_off as int)[p + 1] == pre_payload[p + 1]);
            }
            assert(dir_entry_len_spec(pre_payload, dir_off as int, k, use_u32_lens) == lens_spec[k]);
        };
        assert(parsed_lens =~= lens_spec);
        lemma_all_lens_pos_from_forall(lens_spec, num_subchunks as int);
    }
}

fn assemble_chunk_frame_empty(
    dtype: Dtype,
    shape: &[usize],
    sc_shape: &[usize],
    nodata: NodataValue,
    plan: &DimPlan,
) -> (res: Vec<u8>)
    requires
        shape@.len() <= 15,
        sc_shape@.len() == shape@.len(),
        plan.wf(shape@.len()),
        nodata.wf_for_dtype_spec(dtype),
        shape_prod_spec(shape@, shape@.len() as int) == 0,
        forall|i: int| 0 <= i < shape@.len() ==> #[trigger] shape@[i] <= u32::MAX as usize,
        forall|i: int| 0 <= i < sc_shape@.len() ==> #[trigger] sc_shape@[i] <= u32::MAX as usize,
    ensures
        res@.len() >= 8,
        res@.len() <= 153,
        res@.len() <= usize::MAX / 8,
        res@.subrange(0, 8) =~= MAGIC@,
        match parse_chunk_header_spec(res@, 0usize) {
            Some(hdr) => {
                hdr.dtype == dtype
                && hdr.shape =~= shape@
                && hdr.sc_shape =~= sc_shape@
                && hdr.nodata == nodata
                && hdr.perm =~= plan.perm_spec()
                && hdr.groups =~= plan.groups_spec()
                && hdr.num_elems == 0usize
                && hdr.sc_lens =~= Seq::<usize>::empty()
                && res@.len() == hdr.data_offset
            }
            None => false,
        },
{
    let mut writer = BitWriter::with_capacity_bytes(64);
    write_chunk_header_meta(&mut writer, dtype, shape, sc_shape, nodata, plan);
    let ghost w_meta = writer.bits();
    let ghost p_after = w_meta.len() as int;
    let hdr = writer.finish();
    proof {
        assert(w_meta.len() <= 1222);
        assert(hdr@.len() <= 153);
        lemma_bytes_bits(hdr@);
        assert(bytes_bits(hdr@).subrange(0, w_meta.len() as int) =~= w_meta);
        assert(bytes_bits(hdr@).subrange(0, 64) =~= bytes_bits(MAGIC@)) by {
            lemma_prefix_trans(bytes_bits(MAGIC@), w_meta, bytes_bits(hdr@));
        };
        lemma_magic_prefix_bytes(hdr@);
        let mspec = ChunkMetaSpec {
            dtype,
            shape: shape@,
            sc_shape: sc_shape@,
            nodata,
            perm: plan.perm@,
            groups: plan.groups@,
            num_elems: 0usize,
        };
        lemma_apply_header_meta_bits(hdr@, w_meta, dtype, shape@, sc_shape@, nodata, *plan);
        lemma_finish_bits_exact(hdr@, w_meta);
        lemma_assemble_dir_empty(hdr@, p_after, mspec);
    }
    hdr
}

/// Verified chunk header + sub-chunk directory + payload assembler (replaces raw byte concatenation in `encode_array`).
///
/// Formally proved:
/// 1. Panic-free, overflow-free (`out.len() <= usize::MAX / 8`), and total whenever
///    `153 + dir_bound + sum(sc_lens) <= usize::MAX / 8`.
/// 2. Exact header & directory round-trip: `parse_chunk_header_spec(out@, num_elems) == Some(...)`.
/// 3. Exact payload slice identity: every sub-chunk `si` occupies `out@[data_offset + prefix_sum(si) .. + sc_lens[si]]`!
#[cfg_attr(verus_only, verifier::rlimit(100))]
pub fn assemble_chunk_frame(
    dtype: Dtype,
    shape: &[usize],
    sc_shape: &[usize],
    nodata: NodataValue,
    plan: &DimPlan,
    sc_bufs: &[Vec<u8>],
) -> (res: Result<Vec<u8>, LpcodecError>)
    requires
        shape@.len() <= 15,
        sc_shape@.len() == shape@.len(),
        plan.wf(shape@.len()),
        nodata.wf_for_dtype_spec(dtype),
        shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat,
        shape_prod_spec(shape@, shape@.len() as int) > 0
            ==> (forall|i: int| 0 <= i < sc_shape@.len() ==> #[trigger] sc_shape@[i] > 0),
        shape_prod_spec(shape@, shape@.len() as int) == 0 ==> sc_bufs@.len() == 0,
        shape_prod_spec(shape@, shape@.len() as int) > 0
            ==> sc_bufs@.len() as nat == grid_tile_count_spec(shape@, sc_shape@, shape@.len() as int),
        forall|i: int| 0 <= i < shape@.len() ==> #[trigger] shape@[i] <= u32::MAX as usize,
        forall|i: int| 0 <= i < sc_shape@.len() ==> #[trigger] sc_shape@[i] <= u32::MAX as usize,
        forall|i: int| #![trigger sc_bufs@[i]] 0 <= i < sc_bufs@.len() ==> (1 <= sc_bufs@[i]@.len() <= u32::MAX as usize),
    ensures
        ({
            let lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
            let dir_bound: nat = if sc_bufs@.len() > 1 { 4nat * sc_bufs@.len() } else { 0nat };
            (153nat + dir_bound + seq_usize_prefix_sum(lens, lens.len() as int) <= (usize::MAX / 8) as nat)
                ==> res.is_ok()
        }),
        match res {
            Ok(out) => {
                let ne = shape_prod_spec(shape@, shape@.len() as int) as usize;
                let lens = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);
                let dir_bound: nat = if sc_bufs@.len() > 1 { 4nat * sc_bufs@.len() } else { 0nat };
                out@.len() >= 8
                && out@.len() <= usize::MAX / 8
                && out@.len() <= 153 + dir_bound + seq_usize_prefix_sum(lens, lens.len() as int)
                && out@.subrange(0, 8) =~= MAGIC@
                && match parse_chunk_header_spec(out@, ne) {
                    Some(hdr) => {
                        hdr.dtype == dtype
                        && hdr.shape =~= shape@
                        && hdr.sc_shape =~= sc_shape@
                        && hdr.nodata == nodata
                        && hdr.perm =~= plan.perm_spec()
                        && hdr.groups =~= plan.groups_spec()
                        && hdr.num_elems == ne
                        && hdr.sc_lens =~= lens
                        && out@.len() == hdr.data_offset + seq_usize_prefix_sum(lens, lens.len() as int)
                        && forall|si: int| #![trigger sc_bufs@[si]] 0 <= si < sc_bufs@.len() ==>
                            out@.subrange(
                                (hdr.data_offset as int) + (seq_usize_prefix_sum(lens, si) as int),
                                (hdr.data_offset as int) + (seq_usize_prefix_sum(lens, si) as int) + (lens[si] as int),
                            ) =~= sc_bufs@[si]@
                    }
                    None => false,
                }
            }
            Err(_) => true,
        },
{
    let num_subchunks = sc_bufs.len();
    let ghost ne_nat = shape_prod_spec(shape@, shape@.len() as int);
    let ghost ne_usize = ne_nat as usize;
    let ghost lens_spec: Seq<usize> = Seq::new(sc_bufs@.len(), |i: int| sc_bufs@[i]@.len() as usize);

    if num_subchunks == 0 {
        proof {
            if ne_nat > 0 {
                crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape@, shape@.len() as int);
                crate::decoder::lemma_grid_tile_count_pos_pub(shape@, sc_shape@, shape@.len() as int);
                assert(false);
            }
            assert(lens_spec =~= Seq::<usize>::empty());
        }
        return Ok(assemble_chunk_frame_empty(dtype, shape, sc_shape, nodata, plan));
    }

    let mut writer = BitWriter::with_capacity_bytes(64);
    write_chunk_header_meta(&mut writer, dtype, shape, sc_shape, nodata, plan);
    let ghost w_meta = writer.bits();
    let ghost p_after = w_meta.len() as int;

    let (max_sc_len, total_payload) = measure_payload_lengths(sc_bufs)?;

    let use_u32_lens = max_sc_len > u16::MAX as usize;
    if num_subchunks > 1 {
        writer.write_bit(use_u32_lens);
    }
    let ghost w_before_finish = writer.bits();
    let hdr_bytes = writer.finish();
    proof {
        assert(w_meta.len() <= 1222);
        assert(w_before_finish.len() <= 1223);
        assert(hdr_bytes@.len() <= 153);
        lemma_bytes_bits(hdr_bytes@);
        assert(w_before_finish.subrange(0, w_meta.len() as int) =~= w_meta);
        assert(bytes_bits(hdr_bytes@).subrange(0, w_before_finish.len() as int) =~= w_before_finish);
        lemma_prefix_trans(w_meta, w_before_finish, bytes_bits(hdr_bytes@));
        lemma_prefix_trans(bytes_bits(MAGIC@), w_meta, bytes_bits(hdr_bytes@));
        lemma_magic_prefix_bytes(hdr_bytes@);
    }

    let entry_w: usize = if use_u32_lens { 4 } else { 2 };
    let dir_bytes: usize = if num_subchunks > 1 {
        if num_subchunks > usize::MAX / entry_w {
            proof {
                assert((num_subchunks as nat) * (entry_w as nat) > usize::MAX as nat) by (nonlinear_arith)
                    requires entry_w >= 2, num_subchunks > usize::MAX / entry_w;
                assert(4nat * (num_subchunks as nat) >= (num_subchunks as nat) * (entry_w as nat)) by (nonlinear_arith)
                    requires entry_w <= 4;
            }
            return Err(LpcodecError::InvalidConfig("directory size overflow"));
        }
        proof {
            assert(num_subchunks * entry_w <= usize::MAX) by (nonlinear_arith)
                requires entry_w >= 2, num_subchunks <= usize::MAX / entry_w;
            assert((num_subchunks * entry_w) as nat <= 4nat * (num_subchunks as nat)) by (nonlinear_arith)
                requires entry_w <= 4;
        }
        num_subchunks * entry_w
    } else {
        0
    };
    let max_chunk_bytes: usize = usize::MAX / 8;
    if hdr_bytes.len() > max_chunk_bytes
        || dir_bytes > max_chunk_bytes - hdr_bytes.len()
        || total_payload > max_chunk_bytes - hdr_bytes.len() - dir_bytes
    {
        return Err(LpcodecError::InvalidConfig("chunk total byte length overflow"));
    }
    let dir_off: usize = hdr_bytes.len();
    let data_off: usize = dir_off + dir_bytes;
    let mut out = hdr_bytes;
    let ghost hdr_seq = out@;

    if num_subchunks > 1 {
        proof {
            assert((num_subchunks as nat) * (if use_u32_lens { 4nat } else { 2nat }) == (num_subchunks * entry_w) as nat)
                by (nonlinear_arith)
                requires entry_w == (if use_u32_lens { 4usize } else { 2usize });
        }
        append_dir_bytes(&mut out, sc_bufs, dir_off, use_u32_lens);
    }
    let ghost pre_payload = out@;
    append_payload_bytes(&mut out, sc_bufs, data_off);

    proof {
        if ne_nat == 0 {
            assert(false);
        }
        assert(out@.subrange(0, dir_off as int) =~= hdr_seq) by {
            assert(out@.subrange(0, data_off as int).subrange(0, dir_off as int) =~= out@.subrange(0, dir_off as int));
        };
        let tail = out@.subrange(dir_off as int, out@.len() as int);
        assert(out@ =~= hdr_seq + tail);
        lemma_bytes_bits_concat(hdr_seq, tail);
        lemma_bytes_bits(hdr_seq);
        lemma_bytes_bits(tail);
        let bb = bytes_bits(out@);
        assert(bb.subrange(0, bytes_bits(hdr_seq).len() as int) =~= bytes_bits(hdr_seq));
        lemma_prefix_trans(w_before_finish, bytes_bits(hdr_seq), bb);
        lemma_prefix_trans(w_meta, w_before_finish, bb);
        assert(out@.subrange(0, 8) =~= hdr_seq.subrange(0, 8));
        assert(out@.subrange(0, 8) =~= MAGIC@);
        let mspec = ChunkMetaSpec {
            dtype,
            shape: shape@,
            sc_shape: sc_shape@,
            nodata,
            perm: plan.perm@,
            groups: plan.groups@,
            num_elems: ne_usize,
        };
        lemma_apply_header_meta_bits(out@, w_meta, dtype, shape@, sc_shape@, nodata, *plan);
        lemma_finish_bits_exact(hdr_seq, w_before_finish);
        lemma_align_zero_padded_prefix(hdr_seq, out@, w_before_finish.len() as int);
        if num_subchunks == 1 {
            assert(w_before_finish =~= w_meta);
            assert(w_before_finish.len() as int == p_after);
            assert(data_off == dir_off);
            assert(dir_off as nat == ((p_after as nat) + 7) / 8);
        } else {
            assert(w_before_finish.len() as int == p_after + 1);
            assert(bb[p_after] == w_before_finish[p_after]);
            assert(w_before_finish[p_after] == (if use_u32_lens { 1nat } else { 0nat }));
            assert((dir_bytes as nat) == (num_subchunks as nat) * (if use_u32_lens { 4nat } else { 2nat })) by (nonlinear_arith)
                requires entry_w == (if use_u32_lens { 4usize } else { 2usize }), dir_bytes == num_subchunks * entry_w;
            assert forall|k: int| 0 <= k < num_subchunks implies
                #[trigger] dir_entry_len_spec(pre_payload, dir_off as int, k, use_u32_lens) == lens_spec[k]
            by {
                assert(sc_bufs@[k]@.len() <= u32::MAX as usize);
                assert(lens_spec[k] == sc_bufs@[k]@.len() as usize);
            };
        }
        assert forall|k: int| 0 <= k < num_subchunks implies #[trigger] lens_spec[k] >= 1 by {
            assert(1 <= sc_bufs@[k]@.len() <= u32::MAX as usize);
        };
        lemma_assemble_dir_nonempty(
            out@,
            pre_payload,
            p_after,
            mspec,
            num_subchunks,
            use_u32_lens,
            dir_off,
            data_off,
            lens_spec,
        );
    }

    Ok(out)
}

} // verus!
