use crate::bitstream::{BitReader, BitWriter};
#[cfg(verus_only)]
use crate::bitstream::{
    bits_of, bytes_bits, is_bits, lemma_bits_of, lemma_bytes_bits, lemma_pow2_eq_u64_shift,
    lemma_wbits_bit_at, lemma_wbits_bits_of, lemma_wbits_bound, wbits,
};
use crate::error::LpcodecError;
use crate::subexp::{
    best_unsigned_subexp_k, read_unsigned_subexp, unsigned_bit_depth, write_unsigned_subexp,
};
#[cfg(verus_only)]
use crate::subexp::{
    decode_unsigned_subexp_spec, lemma_unsigned_subexp_prefix_roundtrip, unsigned_subexp_bits,
};
use vstd::prelude::*;

verus! {

pub const RUN_WIDTH: u32 = 32;

/// Pure spec of `candidate_xor_strides` (right-to-left scan of `shape[0..a]`).
pub open spec fn candidate_xor_strides_step(
    shape: Seq<usize>,
    a: int,
    suffix: usize,
    acc: Seq<usize>,
) -> Seq<usize>
    decreases a,
{
    if a <= 0 {
        acc
    } else {
        let idx = a - 1;
        let sh = shape[idx];
        let next_acc = if sh > 1 && suffix > 1 && acc.len() < 8 {
            acc.push(suffix)
        } else {
            acc
        };
        let next_suffix: usize = if sh == 0 {
            0usize
        } else if suffix > usize::MAX / sh {
            usize::MAX
        } else {
            (suffix * sh) as usize
        };
        candidate_xor_strides_step(shape, idx, next_suffix, next_acc)
    }
}

pub open spec fn candidate_xor_strides_spec(shape: Seq<usize>) -> Seq<usize> {
    candidate_xor_strides_step(shape, shape.len() as int, 1usize, Seq::empty())
}

/// Pure spec: decode `rem` raw 1-bit booleans starting at `pos`.
pub open spec fn decode_raw_bits_spec(bb: Seq<nat>, pos: int, rem: nat) -> Option<(Seq<bool>, int)>
    decreases rem,
{
    if rem == 0 {
        Some((Seq::empty(), pos))
    } else if pos < 0 || pos >= bb.len() {
        None
    } else {
        let b = bb[pos] != 0;
        match decode_raw_bits_spec(bb, pos + 1, (rem - 1) as nat) {
            Some((rest, end)) => Some((seq![b] + rest, end)),
            None => None,
        }
    }
}

/// Pure spec: repeat boolean `val` `count` times.
pub open spec fn repeat_bool(val: bool, count: nat) -> Seq<bool> {
    Seq::new(count, |_i: int| val)
}

/// Pure spec: decode RLC runs summing to `rem` bits starting at `pos`.
pub open spec fn decode_rlc_runs_spec(
    bb: Seq<nat>,
    pos: int,
    k: u32,
    cur: bool,
    rem: nat,
) -> Option<(Seq<bool>, int)>
    decreases rem,
{
    if rem == 0 {
        Some((Seq::empty(), pos))
    } else {
        match decode_unsigned_subexp_spec(bb, pos, k, RUN_WIDTH) {
            Some((run_m1, next_pos)) => {
                if (run_m1 as nat) >= rem {
                    None
                } else {
                    let run: nat = (run_m1 as nat) + 1;
                    match decode_rlc_runs_spec(bb, next_pos, k, !cur, (rem - run) as nat) {
                        Some((rest, end)) => Some((repeat_bool(cur, run) + rest, end)),
                        None => None,
                    }
                }
            }
            None => None,
        }
    }
}

/// Pure spec: decode RLC mask of length `n` starting at `pos`.
pub open spec fn decode_rlc_spec(bb: Seq<nat>, pos: int, n: nat) -> Option<(Seq<bool>, int)> {
    if pos < 0 || pos + 6 > bb.len() {
        None
    } else {
        let first_bit = bb[pos] != 0;
        let k = wbits(bb, pos + 1, 5) as u32;
        if k >= RUN_WIDTH {
            None
        } else {
            decode_rlc_runs_spec(bb, pos + 6, k, first_bit, n)
        }
    }
}

/// Pure spec: prefix XOR-unfilter along `stride >= 1` (`out[i] = bits[i] ^ out[i - stride]`).
pub open spec fn xor_unfilter_at(bits: Seq<bool>, stride: int, i: int) -> bool
    decreases i,
{
    if i < 0 || i >= bits.len() || stride < 1 {
        false
    } else if i < stride {
        bits[i]
    } else {
        bits[i] != xor_unfilter_at(bits, stride, i - stride)
    }
}

pub open spec fn xor_unfilter_spec(bits: Seq<bool>, stride: int) -> Seq<bool> {
    Seq::new(bits.len(), |i: int| xor_unfilter_at(bits, stride, i))
}

/// Pure functional specification of `decode_mask` on bit sequence `bb` at bit offset `pos`.
#[verifier::opaque]
pub open spec fn decode_mask_spec(
    bb: Seq<nat>,
    pos: int,
    n: nat,
    shape: Seq<usize>,
) -> Option<(Seq<bool>, int)> {
    if pos < 0 || pos + 2 > bb.len() {
        None
    } else {
        let mode = wbits(bb, pos, 2);
        if mode == 0 {
            decode_raw_bits_spec(bb, pos + 2, n)
        } else if mode == 1 {
            decode_rlc_spec(bb, pos + 2, n)
        } else if mode == 2 {
            if pos + 5 > bb.len() {
                None
            } else {
                let idx = wbits(bb, pos + 2, 3) as int;
                let strides = candidate_xor_strides_spec(shape);
                if idx >= strides.len() {
                    None
                } else {
                    let stride = strides[idx] as int;
                    match decode_rlc_spec(bb, pos + 5, n) {
                        Some((bits, end)) => Some((xor_unfilter_spec(bits, stride), end)),
                        None => None,
                    }
                }
            }
        } else {
            None
        }
    }
}

proof fn lemma_decode_raw_bits_spec_len(bb: Seq<nat>, pos: int, n: nat)
    requires
        decode_raw_bits_spec(bb, pos, n).is_some(),
    ensures
        decode_raw_bits_spec(bb, pos, n).unwrap().0.len() == n,
    decreases n,
{
    if n > 0 {
        lemma_decode_raw_bits_spec_len(bb, pos + 1, (n - 1) as nat);
    }
}

proof fn lemma_decode_rlc_runs_spec_len(bb: Seq<nat>, pos: int, k: u32, cur: bool, rem: nat)
    requires
        decode_rlc_runs_spec(bb, pos, k, cur, rem).is_some(),
    ensures
        decode_rlc_runs_spec(bb, pos, k, cur, rem).unwrap().0.len() == rem,
    decreases rem,
{
    if rem > 0 {
        let (run_m1, p1) = decode_unsigned_subexp_spec(bb, pos, k, 32).unwrap();
        let run = (run_m1 as nat) + 1;
        lemma_decode_rlc_runs_spec_len(bb, p1, k, !cur, (rem - run) as nat);
    }
}

pub proof fn lemma_decode_mask_spec_len(bb: Seq<nat>, pos: int, n: nat, shape: Seq<usize>)
    requires
        decode_mask_spec(bb, pos, n, shape).is_some(),
    ensures
        decode_mask_spec(bb, pos, n, shape).unwrap().0.len() == n,
{
    reveal(decode_mask_spec);
    let mode = wbits(bb, pos, 2);
    if mode == 0 {
        lemma_decode_raw_bits_spec_len(bb, pos + 2, n);
    } else if mode == 1 {
        let first_bit = bb[pos + 2] != 0;
        let k = wbits(bb, pos + 3, 5) as u32;
        lemma_decode_rlc_runs_spec_len(bb, pos + 8, k, first_bit, n);
    } else if mode == 2 {
        let first_bit = bb[pos + 5] != 0;
        let k = wbits(bb, pos + 6, 5) as u32;
        lemma_decode_rlc_runs_spec_len(bb, pos + 11, k, first_bit, n);
    }
}
pub open spec fn expand_runs_spec(cur: bool, runs: Seq<u32>) -> Seq<bool>
    decreases runs.len(),
{
    if runs.len() == 0 {
        Seq::empty()
    } else {
        repeat_bool(cur, runs[0] as nat) + expand_runs_spec(!cur, runs.subrange(1, runs.len() as int))
    }
}

/// Spec: encoded bit stream of `runs` using `write_unsigned_subexp(_, run - 1, k, RUN_WIDTH)`.
pub open spec fn encode_runs_bits_spec(runs: Seq<u32>, k: u32) -> Seq<nat>
    decreases runs.len(),
{
    if runs.len() == 0 {
        Seq::empty()
    } else {
        unsigned_subexp_bits((runs[0] - 1) as u64, k, RUN_WIDTH)
            + encode_runs_bits_spec(runs.subrange(1, runs.len() as int), k)
    }
}

proof fn lemma_decode_raw_bits_prefix(bb: Seq<nat>, pos: int, bits: Seq<bool>)
    requires
        is_bits(bb),
        0 <= pos,
        pos + bits.len() <= bb.len(),
        forall|i: int| 0 <= i < bits.len() ==> bb[pos + i] == (if bits[i] { 1nat } else { 0nat }),
    ensures
        decode_raw_bits_spec(bb, pos, bits.len()) == Some((bits, pos + bits.len())),
    decreases bits.len(),
{
    if bits.len() == 0 {
        assert(bits =~= Seq::empty());
    } else {
        let rest = bits.subrange(1, bits.len() as int);
        assert forall|i: int| 0 <= i < rest.len() implies
            bb[pos + 1 + i] == (if rest[i] { 1nat } else { 0nat })
        by {
            assert(bb[pos + (i + 1)] == (if bits[i + 1] { 1nat } else { 0nat }));
        };
        lemma_decode_raw_bits_prefix(bb, pos + 1, rest);
        assert(seq![bits[0]] + rest =~= bits);
    }
}

proof fn lemma_decode_rlc_runs_prefix(
    bb: Seq<nat>,
    pos: int,
    k: u32,
    cur: bool,
    runs: Seq<u32>,
)
    requires
        is_bits(bb),
        k < RUN_WIDTH,
        forall|j: int| 0 <= j < runs.len() ==> runs[j] >= 1,
        0 <= pos,
        pos + encode_runs_bits_spec(runs, k).len() <= bb.len(),
        bb.subrange(pos, pos + encode_runs_bits_spec(runs, k).len()) =~= encode_runs_bits_spec(runs, k),
    ensures
        decode_rlc_runs_spec(bb, pos, k, cur, expand_runs_spec(cur, runs).len())
            == Some((expand_runs_spec(cur, runs), pos + encode_runs_bits_spec(runs, k).len())),
    decreases runs.len(),
{
    if runs.len() == 0 {
        assert(expand_runs_spec(cur, runs) =~= Seq::empty());
        assert(encode_runs_bits_spec(runs, k).len() == 0);
    } else {
        let r0: u32 = runs[0];
        let tail_runs = runs.subrange(1, runs.len() as int);
        let cw0 = unsigned_subexp_bits((r0 - 1) as u64, k, RUN_WIDTH);
        let cw_rest = encode_runs_bits_spec(tail_runs, k);
        let cw_all = encode_runs_bits_spec(runs, k);
        assert(cw_all =~= cw0 + cw_rest);
        assert(bb.subrange(pos, pos + cw0.len()) =~= cw0);
        lemma_pow2_eq_u64_shift(32);
        assert((1u64 << 32u32) == 0x1_0000_0000u64) by (bit_vector);
        lemma_unsigned_subexp_prefix_roundtrip(bb, pos, (r0 - 1) as u64, k, RUN_WIDTH);
        assert(decode_unsigned_subexp_spec(bb, pos, k, RUN_WIDTH)
            == Some(((r0 - 1) as u64, pos + cw0.len())));
        assert(cw_all.subrange(cw0.len() as int, cw_all.len() as int) =~= cw_rest);
        assert(bb.subrange(pos + cw0.len(), pos + cw0.len() + cw_rest.len()) =~= cw_rest);
        lemma_decode_rlc_runs_prefix(bb, pos + cw0.len(), k, !cur, tail_runs);
        let exp_tail = expand_runs_spec(!cur, tail_runs);
        let exp_all = expand_runs_spec(cur, runs);
        assert(exp_all =~= repeat_bool(cur, r0 as nat) + exp_tail);
        assert(exp_all.len() == (r0 as nat) + exp_tail.len());
    }
}

proof fn lemma_expand_runs_push(cur: bool, runs: Seq<u32>, last_val: bool, last_len: u32)
    requires
        runs.len() == 0 ==> last_val == cur,
        runs.len() > 0 ==> (last_val == (if runs.len() % 2 == 0 { cur } else { !cur })),
    ensures
        expand_runs_spec(cur, runs.push(last_len))
            =~= expand_runs_spec(cur, runs) + repeat_bool(last_val, last_len as nat),
    decreases runs.len(),
{
    if runs.len() == 0 {
        let s = runs.push(last_len);
        assert(s.len() == 1);
        assert(s[0] == last_len);
        assert(s.subrange(1, 1) =~= Seq::empty());
        assert(expand_runs_spec(!cur, s.subrange(1, 1)) =~= Seq::empty());
        assert(expand_runs_spec(cur, s) =~= repeat_bool(cur, last_len as nat) + Seq::empty());
    } else {
        let tail = runs.subrange(1, runs.len() as int);
        assert(runs.push(last_len).subrange(1, runs.len() as int + 1) =~= tail.push(last_len));
        lemma_expand_runs_push(!cur, tail, last_val, last_len);
    }
}

proof fn lemma_encode_runs_bits_push(runs: Seq<u32>, last_len: u32, k: u32)
    requires
        last_len >= 1,
    ensures
        encode_runs_bits_spec(runs.push(last_len), k)
            =~= encode_runs_bits_spec(runs, k)
                + unsigned_subexp_bits((last_len - 1) as u64, k, RUN_WIDTH),
    decreases runs.len(),
{
    if runs.len() == 0 {
        let s = runs.push(last_len);
        assert(s.len() == 1 && s[0] == last_len);
        assert(s.subrange(1, 1) =~= Seq::empty());
        assert(encode_runs_bits_spec(s.subrange(1, 1), k) =~= Seq::empty());
        assert(encode_runs_bits_spec(s, k) =~= unsigned_subexp_bits((last_len - 1) as u64, k, RUN_WIDTH) + Seq::empty());
    } else {
        let tail = runs.subrange(1, runs.len() as int);
        assert(runs.push(last_len).subrange(1, runs.len() as int + 1) =~= tail.push(last_len));
        lemma_encode_runs_bits_push(tail, last_len, k);
    }
}

fn collect_runs(bits: &[bool]) -> (runs: Vec<u32>)
    requires
        bits@.len() <= u32::MAX as usize,
    ensures
        bits@.len() == 0 ==> runs@.len() == 0,
        bits@.len() > 0 ==> runs@.len() >= 1,
        forall|j: int| 0 <= j < runs@.len() ==> runs@[j] >= 1,
        bits@.len() > 0 ==> expand_runs_spec(bits@[0], runs@) =~= bits@,
{
    let mut runs: Vec<u32> = Vec::new();
    if bits.len() == 0 {
        return runs;
    }
    let first = bits[0];
    let mut cur = first;
    let mut len: u32 = 1;
    let mut i: usize = 1;
    while i < bits.len()
        invariant
            1 <= i <= bits@.len(),
            bits@.len() <= u32::MAX as usize,
            first == bits@[0],
            1 <= len <= i,
            forall|j: int| 0 <= j < runs@.len() ==> runs@[j] >= 1,
            runs@.len() == 0 ==> cur == first,
            runs@.len() > 0 ==> cur == (if runs@.len() % 2 == 0 { first } else { !first }),
            expand_runs_spec(first, runs@) + repeat_bool(cur, len as nat) =~= bits@.subrange(0, i as int),
        decreases bits@.len() - i,
    {
        if bits[i] == cur {
            proof {
                assert(repeat_bool(cur, (len + 1) as nat) =~= repeat_bool(cur, len as nat).push(cur));
                assert(bits@.subrange(0, i as int + 1) =~= bits@.subrange(0, i as int).push(bits@[i as int]));
            }
            len += 1;
        } else {
            proof {
                lemma_expand_runs_push(first, runs@, cur, len);
                assert(bits@.subrange(0, i as int + 1) =~= bits@.subrange(0, i as int).push(bits@[i as int]));
                assert(repeat_bool(!cur, 1nat) =~= seq![!cur]);
            }
            runs.push(len);
            cur = !cur;
            len = 1;
        }
        i += 1;
    }
    proof {
        lemma_expand_runs_push(first, runs@, cur, len);
        assert(bits@.subrange(0, bits@.len() as int) =~= bits@);
    }
    runs.push(len);
    runs
}

fn write_rlc(writer: &mut BitWriter, first_bit: bool, runs: &[u32], k: u32)
    requires
        old(writer).wf(),
        k < RUN_WIDTH,
        forall|j: int| 0 <= j < runs@.len() ==> runs@[j] >= 1,
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits()
            + seq![if first_bit { 1nat } else { 0nat }]
            + bits_of(k as nat, 5)
            + encode_runs_bits_spec(runs@, k),
{
    let ghost w0 = writer.bits();
    writer.write_bit(first_bit);
    writer.write_bits(k as u64, 5);
    let ghost w_hdr = writer.bits();
    proof {
        assert(w_hdr =~= w0 + seq![if first_bit { 1nat } else { 0nat }] + bits_of(k as nat, 5));
    }
    let mut i: usize = 0;
    while i < runs.len()
        invariant
            0 <= i <= runs@.len(),
            writer.wf(),
            k < RUN_WIDTH,
            forall|j: int| 0 <= j < runs@.len() ==> runs@[j] >= 1,
            writer.bits() =~= w_hdr + encode_runs_bits_spec(runs@.subrange(0, i as int), k),
        decreases runs@.len() - i,
    {
        proof {
            assert(runs@.subrange(0, i as int + 1) =~= runs@.subrange(0, i as int).push(runs@[i as int]));
            lemma_encode_runs_bits_push(runs@.subrange(0, i as int), runs@[i as int], k);
        }
        write_unsigned_subexp(writer, (runs[i] - 1) as u64, k, RUN_WIDTH);
        i += 1;
    }
    proof {
        assert(runs@.subrange(0, runs@.len() as int) =~= runs@);
    }
}

/// Decode a run-length coded boolean mask of exact length `n`.
/// Formally verified panic-free, overflow-free, zip-bomb immune, AND exact against `decode_rlc_spec`!
fn read_rlc(reader: &mut BitReader<'_>, n: usize) -> (res: Result<Vec<bool>, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(out) => {
                out@.len() == n
                && decode_rlc_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int, n as nat)
                    == Some((out@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_rlc_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int, n as nat).is_none()
            }
        },
{
    let ghost p0 = reader.pos() as int;
    let ghost bb = bytes_bits(reader.data_spec());
    proof { lemma_bytes_bits(reader.data_spec()); }

    let first_bit = reader.read_bit()?;
    let ghost pk = reader.pos();
    let k_u64 = reader.read_bits(5)?;
    proof {
        lemma_wbits_bound(bb, pk as int, 5nat);
        lemma_pow2_eq_u64_shift(5);
        assert((1u64 << 5u32) == 32u64) by (bit_vector);
    }
    let k = k_u64 as u32;
    if k >= RUN_WIDTH {
        return Err(LpcodecError::InvalidHeader("invalid mask RLC k"));
    }

    let mut cur = first_bit;
    let mut out: Vec<bool> = Vec::with_capacity(n);
    while out.len() < n
        invariant
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(reader.data_spec()),
            bb.len() == 8 * reader.data_spec().len(),
            p0 == old(reader).pos() as int,
            out@.len() <= n,
            k < RUN_WIDTH,
            p0 + 6 <= bb.len(),
            decode_rlc_spec(bb, p0, n as nat) == match decode_rlc_runs_spec(bb, reader.pos() as int, k, cur, (n - out@.len()) as nat) {
                Some((rest, end)) => Some((out@ + rest, end)),
                None => None,
            },
        decreases n - out@.len(),
    {
        let ghost pre_pos = reader.pos() as int;
        let run_minus_1_u64 = match read_unsigned_subexp(reader, k, RUN_WIDTH) {
            Ok(v) => v,
            Err(e) => {
                proof {
                    assert(decode_unsigned_subexp_spec(bb, pre_pos, k, RUN_WIDTH).is_none());
                    assert(decode_rlc_runs_spec(bb, pre_pos, k, cur, (n - out@.len()) as nat).is_none());
                }
                return Err(e);
            }
        };
        proof {
            match decode_unsigned_subexp_spec(bb, pre_pos, k, RUN_WIDTH) {
                Some((v, end)) => {
                    assert(v == run_minus_1_u64);
                    assert(end >= 0) by {
                        // `read_unsigned_subexp` reads `u` + suffix starting at `pre_pos >= 0`, so `end >= pre_pos >= 0`.
                        crate::bitstream::lemma_read_unary_spec_bound(bb, pre_pos, (RUN_WIDTH - k) as u32);
                    };
                    assert(reader.pos() as int == end);
                }
                None => { assert(false); }
            }
        }
        let rem = n - out.len();
        if run_minus_1_u64 >= rem as u64 {
            return Err(LpcodecError::InvalidHeader(
                "mask run exceeds sub-chunk length",
            ));
        }
        let run_minus_1 = run_minus_1_u64 as usize;
        let run = run_minus_1 + 1;
        let ghost prev_out = out@;
        let mut r: usize = 0;
        while r < run
            invariant
                0 <= r <= run,
                run >= 1,
                out@.len() == prev_out.len() + r,
                prev_out.len() + run <= n,
                out@ =~= prev_out + repeat_bool(cur, r as nat),
            decreases run - r,
        {
            proof {
                assert(repeat_bool(cur, (r + 1) as nat) =~= repeat_bool(cur, r as nat).push(cur));
            }
            out.push(cur);
            r += 1;
        }
        proof {
            assert(decode_unsigned_subexp_spec(bb, pre_pos, k, RUN_WIDTH)
                == Some((run_minus_1_u64, reader.pos() as int)));
            let next_opt = decode_rlc_runs_spec(bb, reader.pos() as int, k, !cur, (n - out@.len()) as nat);
            match next_opt {
                Some((rest, end)) => {
                    assert((prev_out + repeat_bool(cur, run as nat)) + rest
                        =~= prev_out + (repeat_bool(cur, run as nat) + rest));
                }
                None => {}
            }
        }
        cur = !cur;
    }
    proof {
        assert(out@ + Seq::empty() =~= out@);
    }
    Ok(out)
}

/// Candidate XOR strides for an ND shape: suffixes `prod(shape[a+1..])` for axes with `shape[a] > 1`.
pub(crate) fn candidate_xor_strides(shape: &[usize]) -> (strides: Vec<usize>)
    ensures
        strides@ =~= candidate_xor_strides_spec(shape@),
        strides@.len() <= 8,
        forall|j: int| 0 <= j < strides@.len() ==> strides@[j] > 1,
{
    let mut strides: Vec<usize> = Vec::new();
    let mut suffix: usize = 1;
    let mut a: usize = shape.len();
    while a > 0
        invariant
            0 <= a <= shape@.len(),
            strides@.len() <= 8,
            forall|j: int| 0 <= j < strides@.len() ==> strides@[j] > 1,
            candidate_xor_strides_step(shape@, a as int, suffix, strides@)
                =~= candidate_xor_strides_spec(shape@),
        decreases a,
    {
        a -= 1;
        if shape[a] > 1 && suffix > 1 && strides.len() < 8 {
            strides.push(suffix);
        }
        let sh = shape[a];
        suffix = if sh == 0 {
            0
        } else if suffix > usize::MAX / sh {
            usize::MAX
        } else {
            proof {
                assert(suffix * sh <= usize::MAX) by (nonlinear_arith)
                    requires sh > 0, suffix <= usize::MAX / sh;
            }
            suffix * sh
        };
    }
    strides
}

/// Forward/inverse XOR-difference bijection proof along any stride `stride >= 1`.
pub proof fn lemma_xor_stride_roundtrip(valid: Seq<bool>, xored: Seq<bool>, decoded: Seq<bool>, stride: int)
    requires
        stride >= 1,
        xored.len() == valid.len(),
        decoded.len() == valid.len(),
        forall|i: int| 0 <= i < valid.len() ==>
            xored[i] == (if i < stride { valid[i] } else { valid[i] != valid[i - stride] }),
        forall|i: int| 0 <= i < valid.len() ==>
            decoded[i] == (if i < stride { xored[i] } else { xored[i] != decoded[i - stride] }),
    ensures
        decoded =~= valid,
{
    assert forall|i: int| 0 <= i < valid.len() implies decoded[i] == valid[i] by {
        lemma_xor_stride_pointwise(valid, xored, decoded, stride, i);
    };
}

proof fn lemma_xor_stride_pointwise(valid: Seq<bool>, xored: Seq<bool>, decoded: Seq<bool>, stride: int, i: int)
    requires
        stride >= 1,
        0 <= i < valid.len(),
        xored.len() == valid.len(),
        decoded.len() == valid.len(),
        forall|j: int| 0 <= j < valid.len() ==>
            xored[j] == (if j < stride { valid[j] } else { valid[j] != valid[j - stride] }),
        forall|j: int| 0 <= j < valid.len() ==>
            decoded[j] == (if j < stride { xored[j] } else { xored[j] != decoded[j - stride] }),
    ensures
        decoded[i] == valid[i],
    decreases i,
{
    if i >= stride {
        lemma_xor_stride_pointwise(valid, xored, decoded, stride, i - stride);
        assert(xored[i] == (valid[i] != valid[i - stride]));
        assert(decoded[i] == (xored[i] != decoded[i - stride]));
    } else {
        assert(xored[i] == valid[i]);
        assert(decoded[i] == xored[i]);
    }
}

proof fn lemma_xor_unfilter_eq_valid(valid: Seq<bool>, xored: Seq<bool>, stride: int)
    requires
        stride >= 1,
        xored.len() == valid.len(),
        forall|i: int| 0 <= i < valid.len() ==>
            xored[i] == (if i < stride { valid[i] } else { valid[i] != valid[i - stride] }),
    ensures
        xor_unfilter_spec(xored, stride) =~= valid,
{
    let dec = xor_unfilter_spec(xored, stride);
    assert forall|i: int| 0 <= i < valid.len() implies
        dec[i] == (if i < stride { xored[i] } else { xored[i] != dec[i - stride] })
    by {
        if i < stride {
            assert(dec[i] == xor_unfilter_at(xored, stride, i));
        } else {
            assert(dec[i] == (xored[i] != xor_unfilter_at(xored, stride, i - stride)));
            assert(dec[i - stride] == xor_unfilter_at(xored, stride, i - stride));
        }
    };
    lemma_xor_stride_roundtrip(valid, xored, dec, stride);
}

/// Untrusted encoder heuristic oracle: chooses mask mode (`0` = RawBits, `1` = RLC, `2` = XOR-RLC),
/// RLC parameter `k`, and XOR stride index `sidx`. Output is validated/clamped by verified `encode_mask`.
#[cfg_attr(verus_only, verifier::external_body)]
fn choose_mask_strategy_hint(valid: &[bool], shape: &[usize]) -> (u8, u32, usize) {
    let n = valid.len();
    if n == 0 || n > u32::MAX as usize {
        return (0, 0, 0);
    }
    let raw_cost = 2 + n as u64;

    let (direct_k, direct_rlc_body) = rlc_bit_cost_direct(valid);
    let direct_cost = 2 + direct_rlc_body;

    let strides = candidate_xor_strides(shape);
    let mut best_xor: Option<(usize, u32, u64)> = None;
    let mut idx = 0usize;
    while idx < strides.len() {
        let stride = strides[idx];
        let (k, body) = rlc_bit_cost_xor(valid, stride);
        let total = 2 + 3 + body;
        if best_xor.as_ref().is_none_or(|b| total < b.2) {
            best_xor = Some((idx, k, total));
        }
        idx += 1;
    }

    let xor_cost = best_xor.as_ref().map_or(u64::MAX, |b| b.2);
    if raw_cost <= direct_cost && raw_cost <= xor_cost {
        (0, 0, 0)
    } else if direct_cost <= xor_cost {
        (1, direct_k, 0)
    } else if let Some((sidx, k, _cost)) = best_xor {
        (2, k, sidx)
    } else {
        (0, 0, 0)
    }
}

proof fn lemma_bits_of_at_u64(v: u64, n: u32, k: u32)
    requires
        1 <= n <= 56,
        k < n,
    ensures
        bits_of(v as nat, n as nat)[k as int] == (((v >> k) & 1u64) as nat),
{
    lemma_bits_of(v as nat, n as nat);
    let bs = bits_of(v as nat, n as nat);
    lemma_wbits_bit_at(bs, 0, n as nat, k);
    assert((1u64 << n) >= 2u64) by (bit_vector) requires 1 <= n <= 56;
    let m: u64 = ((1u64 << n) - 1) as u64;
    lemma_pow2_eq_u64_shift(n);
    vstd::arithmetic::power2::lemma_pow2_pos(n as nat);
    vstd::bits::lemma_u64_low_bits_mask_is_mod(v, n as nat);
    assert(vstd::bits::low_bits_mask(n as nat) == (vstd::arithmetic::power2::pow2(n as nat) - 1) as nat);
    assert(vstd::bits::low_bits_mask(n as nat) == m as nat);
    assert(wbits(bs, 0, n as nat) == (v as nat) % vstd::arithmetic::power2::pow2(n as nat));
    assert((v as nat) % vstd::arithmetic::power2::pow2(n as nat) == (v & m) as nat);
    assert(wbits(bs, 0, n as nat) as u64 == (v & m));
    assert((((v & m) >> k) & 1u64) == ((v >> k) & 1u64)) by (bit_vector)
        requires 1 <= n <= 56, k < n, m == ((1u64 << n) - 1) as u64;
}

proof fn lemma_decode_raw_bits_chunk(
    bb: Seq<nat>,
    p: int,
    rem: nat,
    chunk: Seq<bool>,
)
    requires
        0 <= p,
        chunk.len() <= rem,
        p + chunk.len() <= bb.len(),
        forall|b: int| 0 <= b < chunk.len() ==> chunk[b] == (bb[p + b] != 0),
    ensures
        decode_raw_bits_spec(bb, p, rem) == match decode_raw_bits_spec(bb, p + chunk.len(), (rem - chunk.len()) as nat) {
            Some((rest, end)) => Some((chunk + rest, end)),
            None => None,
        },
    decreases chunk.len(),
{
    if chunk.len() == 0 {
        match decode_raw_bits_spec(bb, p, rem) {
            Some((rest, _end)) => { assert(chunk + rest =~= rest); }
            None => {}
        }
    } else {
        let tail = chunk.subrange(1, chunk.len() as int);
        lemma_decode_raw_bits_chunk(bb, p + 1, (rem - 1) as nat, tail);
        match decode_raw_bits_spec(bb, p + chunk.len(), (rem - chunk.len()) as nat) {
            Some((rest, _end)) => {
                assert(seq![chunk[0]] + (tail + rest) =~= chunk + rest);
            }
            None => {}
        }
    }
}

proof fn lemma_decode_raw_bits_short_none(bb: Seq<nat>, p: int, rem: nat)
    requires
        0 <= p,
        rem > 0,
        p + rem > bb.len(),
    ensures
        decode_raw_bits_spec(bb, p, rem).is_none(),
    decreases rem,
{
    if p < bb.len() {
        lemma_decode_raw_bits_short_none(bb, p + 1, (rem - 1) as nat);
    }
}

fn encode_mask_raw(writer: &mut BitWriter, valid: &[bool], _shape: &[usize])
    requires
        old(writer).wf(),
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        forall|bb: Seq<nat>, p: int|
            #![trigger decode_mask_spec(bb, p, valid@.len(), _shape@)]
            is_bits(bb)
            && 0 <= p
            && p + (final(writer).bits().len() - old(writer).bits().len()) <= bb.len()
            && bb.subrange(p, p + (final(writer).bits().len() - old(writer).bits().len()))
                =~= final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int)
            ==> decode_mask_spec(bb, p, valid@.len(), _shape@)
                == Some((valid@, p + (final(writer).bits().len() - old(writer).bits().len()))),
{
    let ghost w0 = writer.bits();
    let n = valid.len();
    writer.write_bits(0, 2);
    let ghost w_after_mode = writer.bits();
    proof {
        lemma_bits_of(0nat, 2);
        assert(w_after_mode =~= w0 + bits_of(0nat, 2));
    }
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == valid@.len(),
            writer.wf(),
            writer.bits().len() == w_after_mode.len() + i,
            writer.bits().subrange(0, w_after_mode.len() as int) =~= w_after_mode,
            forall|j: int| 0 <= j < i ==>
                writer.bits()[w_after_mode.len() as int + j] == (if valid@[j] { 1nat } else { 0nat }),
        decreases n - i,
    {
        let rem = n - i;
        let chunk_u: usize = if rem >= 56 { 56 } else { rem };
        let chunk: u32 = chunk_u as u32;
        let mut word: u64 = 0;
        proof {
            assert forall|k: u32| k < 64 implies ((word >> k) & 1u64) == 0u64 by {
                assert(((0u64 >> k) & 1u64) == 0u64) by (bit_vector) requires k < 64u32;
            };
        }
        let mut b: u32 = 0;
        while b < chunk
            invariant
                0 <= b <= chunk,
                1 <= chunk <= 56,
                chunk as usize == chunk_u,
                i + chunk_u <= n,
                n == valid@.len(),
                forall|k: u32| k < b ==> ((word >> k) & 1u64) == (if valid@[(i as int) + (k as int)] { 1u64 } else { 0u64 }),
                forall|k: u32| b <= k < 64 ==> ((word >> k) & 1u64) == 0u64,
            decreases chunk - b,
        {
            let ghost prev_word = word;
            let bit_val: u64 = if valid[i + (b as usize)] { 1u64 } else { 0u64 };
            word = word | (bit_val << b);
            proof {
                assert forall|k: u32| k < b + 1 implies ((word >> k) & 1u64) == (if valid@[(i as int) + (k as int)] { 1u64 } else { 0u64 }) by {
                    if k < b {
                        assert((((prev_word | (bit_val << b)) >> k) & 1u64) == ((prev_word >> k) & 1u64)) by (bit_vector)
                            requires k < b, b < 56u32, bit_val <= 1u64;
                    } else {
                        assert((((prev_word | (bit_val << b)) >> b) & 1u64) == bit_val) by (bit_vector)
                            requires b < 56u32, bit_val <= 1u64, ((prev_word >> b) & 1u64) == 0u64;
                    }
                };
                assert forall|k: u32| b + 1 <= k < 64 implies ((word >> k) & 1u64) == 0u64 by {
                    assert((((prev_word | (bit_val << b)) >> k) & 1u64) == ((prev_word >> k) & 1u64)) by (bit_vector)
                        requires b < k, k < 64u32, bit_val <= 1u64;
                };
            }
            b += 1;
        }
        let ghost pre_w = writer.bits();
        writer.write_bits(word, chunk);
        proof {
            lemma_bits_of(word as nat, chunk as nat);
            assert(writer.bits().subrange(0, w_after_mode.len() as int) =~= w_after_mode);
            assert forall|j: int| 0 <= j < (i + chunk_u) as int implies
                writer.bits()[w_after_mode.len() as int + j] == (if valid@[j] { 1nat } else { 0nat })
            by {
                if j < i as int {
                    assert(writer.bits()[w_after_mode.len() as int + j] == pre_w[w_after_mode.len() as int + j]);
                } else {
                    let k: u32 = (j - (i as int)) as u32;
                    lemma_bits_of_at_u64(word, chunk, k);
                    assert(writer.bits()[w_after_mode.len() as int + j] == bits_of(word as nat, chunk as nat)[k as int]);
                }
            };
        }
        i += chunk_u;
    }
    let ghost cw = writer.bits().subrange(w0.len() as int, writer.bits().len() as int);
    proof {
        vstd::arithmetic::power2::lemma2_to64();
        lemma_bits_of(0nat, 2);
        assert(cw.len() == 2 + valid@.len());
        assert(cw[0] == w_after_mode[w0.len() as int]);
        assert(cw[1] == w_after_mode[w0.len() as int + 1]);
        assert(cw.subrange(0, 2) =~= bits_of(0nat, 2));
        assert forall|bb: Seq<nat>, p: int|
            #![trigger decode_mask_spec(bb, p, valid@.len(), _shape@)]
            is_bits(bb) && 0 <= p && p + cw.len() <= bb.len() && bb.subrange(p, p + cw.len()) =~= cw
        implies decode_mask_spec(bb, p, valid@.len(), _shape@) == Some((valid@, p + cw.len())) by {
            reveal(decode_mask_spec);
            assert(bb.subrange(p, p + 2) =~= bits_of(0nat, 2));
            lemma_wbits_bits_of(bb, p, 0u64, 2);
            assert(wbits(bb, p, 2) == 0);
            assert forall|j: int| 0 <= j < valid@.len() implies
                bb[p + 2 + j] == (if valid@[j] { 1nat } else { 0nat })
            by {
                assert(bb[p + 2 + j] == cw[2 + j]);
                assert(cw[2 + j] == writer.bits()[w_after_mode.len() as int + j]);
            };
            lemma_decode_raw_bits_prefix(bb, p + 2, valid@);
        };
    }
}

fn encode_mask_rlc(writer: &mut BitWriter, valid: &[bool], _shape: &[usize], k: u32)
    requires
        old(writer).wf(),
        valid@.len() > 0,
        valid@.len() <= u32::MAX as usize,
        k < RUN_WIDTH,
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        forall|bb: Seq<nat>, p: int|
            #![trigger decode_mask_spec(bb, p, valid@.len(), _shape@)]
            is_bits(bb)
            && 0 <= p
            && p + (final(writer).bits().len() - old(writer).bits().len()) <= bb.len()
            && bb.subrange(p, p + (final(writer).bits().len() - old(writer).bits().len()))
                =~= final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int)
            ==> decode_mask_spec(bb, p, valid@.len(), _shape@)
                == Some((valid@, p + (final(writer).bits().len() - old(writer).bits().len()))),
{
    let ghost w0 = writer.bits();
    let runs = collect_runs(valid);
    writer.write_bits(1, 2);
    write_rlc(writer, valid[0], runs.as_slice(), k);
    let ghost cw = writer.bits().subrange(w0.len() as int, writer.bits().len() as int);
    proof {
        let ghost runs_bits = encode_runs_bits_spec(runs@, k);
        vstd::arithmetic::power2::lemma2_to64();
        lemma_bits_of(1nat, 2);
        lemma_bits_of(k as nat, 5);
        assert(cw =~= bits_of(1nat, 2) + seq![if valid@[0] { 1nat } else { 0nat }] + bits_of(k as nat, 5) + runs_bits);
        assert forall|bb: Seq<nat>, p: int|
            #![trigger decode_mask_spec(bb, p, valid@.len(), _shape@)]
            is_bits(bb) && 0 <= p && p + cw.len() <= bb.len() && bb.subrange(p, p + cw.len()) =~= cw
        implies decode_mask_spec(bb, p, valid@.len(), _shape@) == Some((valid@, p + cw.len())) by {
            reveal(decode_mask_spec);
            assert(cw.subrange(0, 2) =~= bits_of(1nat, 2));
            assert(bb.subrange(p, p + 2) =~= bits_of(1nat, 2));
            lemma_wbits_bits_of(bb, p, 1u64, 2);
            assert(wbits(bb, p, 2) == 1);
            assert(bb[p + 2] == cw[2]);
            assert(cw[2] == (if valid@[0] { 1nat } else { 0nat }));
            assert(cw.subrange(3, 8) =~= bits_of(k as nat, 5));
            assert(bb.subrange(p + 3, p + 8) =~= bits_of(k as nat, 5));
            lemma_wbits_bits_of(bb, p + 3, k as u64, 5);
            assert(wbits(bb, p + 3, 5) == k as nat);
            assert(cw.subrange(8, 8 + runs_bits.len() as int) =~= runs_bits);
            assert(bb.subrange(p + 8, p + 8 + runs_bits.len()) =~= runs_bits);
            lemma_decode_rlc_runs_prefix(bb, p + 8, k, valid@[0], runs@);
            assert(expand_runs_spec(valid@[0], runs@) =~= valid@);
        };
    }
}

#[cfg_attr(verus_only, verifier::rlimit(20))]
fn encode_mask_xor_rlc(
    writer: &mut BitWriter,
    valid: &[bool],
    _shape: &[usize],
    sidx: usize,
    stride: usize,
    k: u32,
)
    requires
        old(writer).wf(),
        valid@.len() > 0,
        valid@.len() <= u32::MAX as usize,
        k < RUN_WIDTH,
        sidx < candidate_xor_strides_spec(_shape@).len(),
        candidate_xor_strides_spec(_shape@).len() <= 8,
        stride == candidate_xor_strides_spec(_shape@)[sidx as int],
        stride > 1,
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        forall|bb: Seq<nat>, p: int|
            #![trigger decode_mask_spec(bb, p, valid@.len(), _shape@)]
            is_bits(bb)
            && 0 <= p
            && p + (final(writer).bits().len() - old(writer).bits().len()) <= bb.len()
            && bb.subrange(p, p + (final(writer).bits().len() - old(writer).bits().len()))
                =~= final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int)
            ==> decode_mask_spec(bb, p, valid@.len(), _shape@)
                == Some((valid@, p + (final(writer).bits().len() - old(writer).bits().len()))),
{
    let ghost w0 = writer.bits();
    let n = valid.len();
    let mut xored: Vec<bool> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == valid@.len(),
            xored@.len() == i,
            forall|j: int| 0 <= j < i ==>
                xored@[j] == (if j < stride as int { valid@[j] } else { valid@[j] != valid@[j - stride as int] }),
        decreases n - i,
    {
        let b = if i < stride {
            valid[i]
        } else {
            valid[i] ^ valid[i - stride]
        };
        xored.push(b);
        i += 1;
    }
    let runs = collect_runs(xored.as_slice());
    writer.write_bits(2, 2);
    writer.write_bits(sidx as u64, 3);
    write_rlc(writer, xored[0], runs.as_slice(), k);
    let ghost cw = writer.bits().subrange(w0.len() as int, writer.bits().len() as int);
    proof {
        let ghost runs_bits = encode_runs_bits_spec(runs@, k);
        vstd::arithmetic::power2::lemma2_to64();
        lemma_bits_of(2nat, 2);
        lemma_bits_of(sidx as nat, 3);
        lemma_bits_of(k as nat, 5);
        assert(cw =~= bits_of(2nat, 2) + bits_of(sidx as nat, 3) + seq![if xored@[0] { 1nat } else { 0nat }] + bits_of(k as nat, 5) + runs_bits);
        lemma_xor_unfilter_eq_valid(valid@, xored@, stride as int);
        assert forall|bb: Seq<nat>, p: int|
            #![trigger decode_mask_spec(bb, p, valid@.len(), _shape@)]
            is_bits(bb) && 0 <= p && p + cw.len() <= bb.len() && bb.subrange(p, p + cw.len()) =~= cw
        implies decode_mask_spec(bb, p, valid@.len(), _shape@) == Some((valid@, p + cw.len())) by {
            reveal(decode_mask_spec);
            assert(cw.subrange(0, 2) =~= bits_of(2nat, 2));
            assert(bb.subrange(p, p + 2) =~= bits_of(2nat, 2));
            lemma_wbits_bits_of(bb, p, 2u64, 2);
            assert(wbits(bb, p, 2) == 2);
            assert(cw.subrange(2, 5) =~= bits_of(sidx as nat, 3));
            assert(bb.subrange(p + 2, p + 5) =~= bits_of(sidx as nat, 3));
            lemma_wbits_bits_of(bb, p + 2, sidx as u64, 3);
            assert(wbits(bb, p + 2, 3) == sidx as nat);
            assert(bb[p + 5] == cw[5]);
            assert(cw[5] == (if xored@[0] { 1nat } else { 0nat }));
            assert(cw.subrange(6, 11) =~= bits_of(k as nat, 5));
            assert(bb.subrange(p + 6, p + 11) =~= bits_of(k as nat, 5));
            lemma_wbits_bits_of(bb, p + 6, k as u64, 5);
            assert(wbits(bb, p + 6, 5) == k as nat);
            assert(cw.subrange(11, 11 + runs_bits.len() as int) =~= runs_bits);
            assert(bb.subrange(p + 11, p + 11 + runs_bits.len()) =~= runs_bits);
            lemma_decode_rlc_runs_prefix(bb, p + 11, k, xored@[0], runs@);
            assert(expand_runs_spec(xored@[0], runs@) =~= xored@);
            assert(xor_unfilter_spec(xored@, stride as int) =~= valid@);
        };
    }
}

/// Opaque prefix-decoding witness for `encode_mask`, preventing ambient `forall` pollution in callers.
#[verifier::opaque]
pub open spec fn mask_cw_ok(cw: Seq<nat>, valid: Seq<bool>, shape: Seq<usize>) -> bool {
    forall|bb: Seq<nat>, p: int|
        #![trigger decode_mask_spec(bb, p, valid.len(), shape)]
        is_bits(bb)
        && 0 <= p
        && p + cw.len() <= bb.len()
        && bb.subrange(p, p + cw.len()) =~= cw
        ==> decode_mask_spec(bb, p, valid.len(), shape) == Some((valid, p + cw.len()))
}

pub proof fn lemma_mask_cw_decode(
    bb: Seq<nat>,
    p: int,
    cw: Seq<nat>,
    valid: Seq<bool>,
    shape: Seq<usize>,
)
    requires
        mask_cw_ok(cw, valid, shape),
        is_bits(bb),
        0 <= p,
        p + cw.len() <= bb.len(),
        bb.subrange(p, p + cw.len()) =~= cw,
    ensures
        decode_mask_spec(bb, p, valid.len(), shape) == Some((valid, p + cw.len())),
{
    reveal(mask_cw_ok);
}

/// Encode a boolean mask (`valid.len() == prod(shape)`), choosing the smallest of RawBits, RLC, or XOR-RLC.
///
/// Formally proved prefix-free round-trip: `decode_mask_spec` decodes back `valid@` identically
/// regardless of which mode/parameter the heuristic oracle chose and regardless of trailing bits!
pub fn encode_mask(writer: &mut BitWriter, valid: &[bool], shape: &[usize])
    requires
        old(writer).wf(),
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        mask_cw_ok(
            final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int),
            valid@,
            shape@,
        ),
{
    let n = valid.len();
    let (hint_mode, hint_k, hint_sidx) = choose_mask_strategy_hint(valid, shape);
    let k = if hint_k < RUN_WIDTH { hint_k } else { 0u32 };
    let strides = candidate_xor_strides(shape);

    if n > 0 && n <= u32::MAX as usize && hint_mode == 1 {
        encode_mask_rlc(writer, valid, shape, k);
    } else if n > 0 && n <= u32::MAX as usize && hint_mode == 2 && hint_sidx < strides.len() {
        let stride = strides[hint_sidx];
        encode_mask_xor_rlc(writer, valid, shape, hint_sidx, stride, k);
    } else {
        encode_mask_raw(writer, valid, shape);
    }
    proof { reveal(mask_cw_ok); }
}

/// Decode a boolean mask for a sub-chunk of shape `shape` (`n = prod(shape)`).
/// Formally verified panic-free, length-exact (`out.len() == n`), AND exact against `decode_mask_spec`!
pub fn decode_mask(
    reader: &mut BitReader<'_>,
    n: usize,
    shape: &[usize],
) -> (res: Result<Vec<bool>, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(bits) => {
                bits@.len() == n
                && decode_mask_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int, n as nat, shape@)
                    == Some((bits@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_mask_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int, n as nat, shape@).is_none()
            }
        },
{
    let ghost p0 = reader.pos() as int;
    let ghost bb = bytes_bits(reader.data_spec());
    proof {
        reveal(decode_mask_spec);
        lemma_bytes_bits(reader.data_spec());
    }

    let mode = reader.read_bits(2)?;
    match mode {
        0 => {
            let mut out: Vec<bool> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    reader.wf(),
                    reader.data_spec() == old(reader).data_spec(),
                    bb == bytes_bits(reader.data_spec()),
                    bb.len() == 8 * reader.data_spec().len(),
                    is_bits(bb),
                    p0 == old(reader).pos() as int,
                    out@.len() == i,
                    reader.pos() as int == p0 + 2 + i,
                    decode_mask_spec(bb, p0, n as nat, shape@) == match decode_raw_bits_spec(bb, p0 + 2 + i, (n - i) as nat) {
                        Some((rest, end)) => Some((out@ + rest, end)),
                        None => None,
                    },
                decreases n - i,
            {
                let rem = n - i;
                let chunk_u: usize = if rem >= 56 { 56 } else { rem };
                let chunk: u32 = chunk_u as u32;
                let ghost pos_before: int = p0 + 2 + (i as int);
                let word = match reader.read_bits(chunk) {
                    Ok(v) => v,
                    Err(e) => {
                        proof {
                            assert(pos_before + (chunk as int) > bb.len());
                            assert(pos_before + ((n - i) as int) > bb.len());
                            lemma_decode_raw_bits_short_none(bb, pos_before, (n - i) as nat);
                        }
                        return Err(e);
                    }
                };
                let ghost pre_out = out@;
                let mut b: u32 = 0;
                while b < chunk
                    invariant
                        0 <= b <= chunk,
                        1 <= chunk <= 56,
                        chunk as usize == chunk_u,
                        i + chunk_u <= n,
                        0 <= pos_before,
                        pos_before == p0 + 2 + (i as int),
                        pos_before + (chunk as int) <= bb.len(),
                        is_bits(bb),
                        word as nat == wbits(bb, pos_before, chunk as nat),
                        out@.len() == i + (b as usize),
                        out@.subrange(0, i as int) =~= pre_out,
                        forall|k: int| #![trigger out@[i as int + k]] 0 <= k < b as int ==>
                            out@[i as int + k] == (bb[pos_before + k] != 0),
                    decreases chunk - b,
                {
                    let bit = ((word >> b) & 1u64) != 0;
                    proof {
                        lemma_wbits_bit_at(bb, pos_before, chunk as nat, b);
                        assert((((word >> b) & 1u64) as nat) == bb[pos_before + (b as int)]);
                    }
                    out.push(bit);
                    b += 1;
                }
                proof {
                    let ch = out@.subrange(i as int, (i + chunk_u) as int);
                    assert(out@ =~= pre_out + ch);
                    assert forall|k: int| 0 <= k < ch.len() implies ch[k] == (bb[pos_before + k] != 0) by {
                        assert(ch[k] == out@[i as int + k]);
                    };
                    lemma_decode_raw_bits_chunk(bb, pos_before, (n - i) as nat, ch);
                    match decode_raw_bits_spec(bb, pos_before + (chunk_u as int), (n - i - chunk_u) as nat) {
                        Some((rest, _end)) => {
                            assert(pre_out + (ch + rest) =~= (pre_out + ch) + rest);
                        }
                        None => {}
                    }
                }
                i += chunk_u;
            }
            proof {
                assert(out@ + Seq::empty() =~= out@);
            }
            Ok(out)
        }
        1 => read_rlc(reader, n),
        2 => {
            let ghost pi = reader.pos();
            let idx_u64 = reader.read_bits(3)?;
            proof {
                lemma_wbits_bound(bb, pi as int, 3nat);
                lemma_pow2_eq_u64_shift(3);
                assert((1u64 << 3u32) == 8u64) by (bit_vector);
            }
            let idx = idx_u64 as usize;
            let strides = candidate_xor_strides(shape);
            if idx >= strides.len() {
                return Err(LpcodecError::InvalidHeader("invalid mask XOR stride index"));
            }
            let stride = strides[idx];
            let mut bits = read_rlc(reader, n)?;
            let ghost orig_bits = bits@;
            let mut i: usize = stride;
            while i < n
                invariant
                    stride >= 1,
                    bits@.len() == n,
                    orig_bits.len() == n,
                    stride <= i,
                    forall|j: int| 0 <= j < i && j < n ==> bits@[j] == xor_unfilter_at(orig_bits, stride as int, j),
                    forall|j: int| #![trigger bits@[j]] i <= j < n ==> bits@[j] == orig_bits[j],
                decreases n - i,
            {
                let prev = bits[i - stride];
                let cur = bits[i];
                bits.set(i, cur ^ prev);
                i += 1;
            }
            proof {
                reveal(decode_mask_spec);
                assert(bits@ =~= xor_unfilter_spec(orig_bits, stride as int));
            }
            Ok(bits)
        }
        _ => Err(LpcodecError::InvalidHeader("invalid mask mode")),
    }
}

} // verus!

/// Zero-allocation exact bit-length estimate matching `encode_mask(valid, shape)`.
pub(crate) fn estimate_mask_bits(valid: &[bool], shape: &[usize]) -> u64 {
    let n = valid.len();
    if n == 0 || n > u32::MAX as usize {
        return 2 + n as u64;
    }
    let raw_cost = 2 + n as u64;
    let (_, direct_rlc_body) = rlc_bit_cost_direct(valid);
    let mut best = raw_cost.min(2 + direct_rlc_body);
    let strides = candidate_xor_strides(shape);
    let mut idx = 0usize;
    while idx < strides.len() {
        let (_, body) = rlc_bit_cost_xor(valid, strides[idx]);
        let total = 2 + 3 + body;
        if total < best {
            best = total;
        }
        idx += 1;
    }
    best
}

fn rlc_bit_cost_direct(bits: &[bool]) -> (u32, u64) {
    let n = bits.len();
    if n == 0 {
        return (0, 1 + 5);
    }
    let mut counts = [0u64; (RUN_WIDTH + 1) as usize];
    let mut cur = bits[0];
    let mut run = 1u32;
    let mut i = 1usize;
    while i < n {
        if bits[i] == cur {
            run += 1;
        } else {
            let d = unsigned_bit_depth((run - 1) as u64).min(RUN_WIDTH) as usize;
            counts[d] += 1;
            cur = bits[i];
            run = 1;
        }
        i += 1;
    }
    let d = unsigned_bit_depth((run - 1) as u64).min(RUN_WIDTH) as usize;
    counts[d] += 1;
    let (k, body_bits) = best_unsigned_subexp_k(&counts, RUN_WIDTH, 0);
    (k, 1 + 5 + body_bits)
}

fn rlc_bit_cost_xor(bits: &[bool], stride: usize) -> (u32, u64) {
    let n = bits.len();
    if n == 0 {
        return (0, 1 + 5);
    }
    let mut counts = [0u64; (RUN_WIDTH + 1) as usize];
    let mut cur = bits[0];
    let mut run = 1u32;
    let split = stride.min(n);
    let mut i = 1usize;
    while i < split {
        let b = bits[i];
        if b == cur {
            run += 1;
        } else {
            let d = unsigned_bit_depth((run - 1) as u64).min(RUN_WIDTH) as usize;
            counts[d] += 1;
            cur = b;
            run = 1;
        }
        i += 1;
    }
    while i < n {
        let b = bits[i] ^ bits[i - stride];
        if b == cur {
            run += 1;
        } else {
            let d = unsigned_bit_depth((run - 1) as u64).min(RUN_WIDTH) as usize;
            counts[d] += 1;
            cur = b;
            run = 1;
        }
        i += 1;
    }
    let d = unsigned_bit_depth((run - 1) as u64).min(RUN_WIDTH) as usize;
    counts[d] += 1;
    let (k, body_bits) = best_unsigned_subexp_k(&counts, RUN_WIDTH, 0);
    (k, 1 + 5 + body_bits)
}
