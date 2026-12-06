use crate::bitstream::{BitReader, BitWriter};
use crate::error::LpcodecError;
use crate::subexp::{
    best_unsigned_subexp_k, read_unsigned_subexp, unsigned_bit_depth, write_unsigned_subexp,
};
use vstd::prelude::*;

verus! {

const RUN_WIDTH: u32 = 32;

fn collect_runs(bits: &[bool]) -> (runs: Vec<u32>)
    requires
        bits@.len() <= u32::MAX as usize,
    ensures
        bits@.len() == 0 ==> runs@.len() == 0,
        bits@.len() > 0 ==> runs@.len() >= 1,
        forall|j: int| 0 <= j < runs@.len() ==> runs@[j] >= 1,
{
    let mut runs: Vec<u32> = Vec::new();
    if bits.len() == 0 {
        return runs;
    }
    let mut cur = bits[0];
    let mut len: u32 = 1;
    let mut i: usize = 1;
    while i < bits.len()
        invariant
            1 <= i <= bits@.len(),
            bits@.len() <= u32::MAX as usize,
            1 <= len <= i,
            forall|j: int| 0 <= j < runs@.len() ==> runs@[j] >= 1,
        decreases bits@.len() - i,
    {
        if bits[i] == cur {
            len += 1;
        } else {
            runs.push(len);
            cur = bits[i];
            len = 1;
        }
        i += 1;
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
{
    writer.write_bit(first_bit);
    writer.write_bits(k as u64, 5);
    let mut i: usize = 0;
    while i < runs.len()
        invariant
            0 <= i <= runs@.len(),
            writer.wf(),
            k < RUN_WIDTH,
            forall|j: int| 0 <= j < runs@.len() ==> runs@[j] >= 1,
        decreases runs@.len() - i,
    {
        write_unsigned_subexp(writer, (runs[i] - 1) as u64, k, RUN_WIDTH);
        i += 1;
    }
}

/// Decode a run-length coded boolean mask of exact length `n`.
/// Formally verified panic-free, overflow-free, and immune to zip-bomb run lengths on untrusted bitstreams!
fn read_rlc(reader: &mut BitReader<'_>, n: usize) -> (res: Result<Vec<bool>, LpcodecError>)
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
    let mut cur = reader.read_bit()?;
    let ghost pk = reader.pos();
    let k_u64 = reader.read_bits(5)?;
    proof {
        crate::bitstream::lemma_bytes_bits(reader.data_spec());
        crate::bitstream::lemma_wbits_bound(
            crate::bitstream::bytes_bits(reader.data_spec()),
            pk as int,
            5nat,
        );
        crate::bitstream::lemma_pow2_eq_u64_shift(5);
        assert((1u64 << 5u32) == 32u64) by (bit_vector);
    }
    let k = k_u64 as u32;
    if k >= RUN_WIDTH {
        return Err(LpcodecError::InvalidHeader("invalid mask RLC k"));
    }
    let mut out: Vec<bool> = Vec::with_capacity(n);
    while out.len() < n
        invariant
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            out@.len() <= n,
            k < RUN_WIDTH,
        decreases n - out@.len(),
    {
        let run_minus_1_u64 = read_unsigned_subexp(reader, k, RUN_WIDTH)?;
        if run_minus_1_u64 > (usize::MAX as u64) {
            return Err(LpcodecError::InvalidHeader("mask run overflow"));
        }
        let run_minus_1 = run_minus_1_u64 as usize;
        let rem = n - out.len();
        if run_minus_1 >= rem {
            return Err(LpcodecError::InvalidHeader(
                "mask run exceeds sub-chunk length",
            ));
        }
        let run = run_minus_1 + 1;
        let ghost prev_len = out@.len();
        let mut r: usize = 0;
        while r < run
            invariant
                0 <= r <= run,
                run >= 1,
                out@.len() == prev_len + r,
                prev_len + run <= n,
            decreases run - r,
        {
            out.push(cur);
            r += 1;
        }
        cur = !cur;
    }
    Ok(out)
}

/// Candidate XOR strides for an ND shape: suffixes `prod(shape[a+1..])` for axes with `shape[a] > 1`.
pub(crate) fn candidate_xor_strides(shape: &[usize]) -> (strides: Vec<usize>)
    ensures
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

/// Decode a boolean mask for a sub-chunk of shape `shape` (`n = prod(shape)`).
/// Formally verified panic-free and length-exact (`out.len() == n`) on arbitrary untrusted bitstreams!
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
            Ok(bits) => bits@.len() == n,
            Err(_) => true,
        },
{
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
                    out@.len() == i,
                decreases n - i,
            {
                out.push(reader.read_bit()?);
                i += 1;
            }
            Ok(out)
        }
        1 => read_rlc(reader, n),
        2 => {
            let ghost pi = reader.pos();
            let idx_u64 = reader.read_bits(3)?;
            proof {
                crate::bitstream::lemma_bytes_bits(reader.data_spec());
                crate::bitstream::lemma_wbits_bound(
                    crate::bitstream::bytes_bits(reader.data_spec()),
                    pi as int,
                    3nat,
                );
                crate::bitstream::lemma_pow2_eq_u64_shift(3);
                assert((1u64 << 3u32) == 8u64) by (bit_vector);
            }
            let idx = idx_u64 as usize;
            let strides = candidate_xor_strides(shape);
            if idx >= strides.len() {
                return Err(LpcodecError::InvalidHeader("invalid mask XOR stride index"));
            }
            let stride = strides[idx];
            let mut bits = read_rlc(reader, n)?;
            let mut i: usize = stride;
            while i < n
                invariant
                    stride >= 1,
                    bits@.len() == n,
                    stride <= i,
                decreases n - i,
            {
                let prev = bits[i - stride];
                let cur = bits[i];
                bits.set(i, cur ^ prev);
                i += 1;
            }
            Ok(bits)
        }
        _ => Err(LpcodecError::InvalidHeader("invalid mask mode")),
    }
}

} // verus!

fn rlc_bit_cost(runs: &[u32]) -> (u32, u64) {
    let mut counts = [0u64; (RUN_WIDTH + 1) as usize];
    let mut i = 0usize;
    while i < runs.len() {
        let d = unsigned_bit_depth((runs[i] - 1) as u64).min(RUN_WIDTH) as usize;
        counts[d] += 1;
        i += 1;
    }
    let (k, body_bits) = best_unsigned_subexp_k(&counts, RUN_WIDTH, 0);
    (k, 1 + 5 + body_bits)
}

/// Encode a boolean mask (`valid.len() == prod(shape)`), choosing the smallest of RawBits, RLC, or XOR-RLC.
pub fn encode_mask(writer: &mut BitWriter, valid: &[bool], shape: &[usize]) {
    let n = valid.len();
    let raw_cost = 2 + n as u64;

    let direct_runs = collect_runs(valid);
    let (direct_k, direct_rlc_body) = rlc_bit_cost(&direct_runs);
    let direct_cost = 2 + direct_rlc_body;

    let strides = candidate_xor_strides(shape);
    let mut best_xor: Option<(usize, u32, u64, Vec<u32>, bool)> = None;
    let mut xored = vec![false; n];
    let mut idx = 0usize;
    while idx < strides.len() {
        let stride = strides[idx];
        let mut i = 0usize;
        while i < n {
            xored[i] = if i < stride {
                valid[i]
            } else {
                valid[i] ^ valid[i - stride]
            };
            i += 1;
        }
        let runs = collect_runs(&xored);
        let (k, body) = rlc_bit_cost(&runs);
        let total = 2 + 3 + body;
        if best_xor.as_ref().is_none_or(|b| total < b.2) {
            best_xor = Some((idx, k, total, runs, xored[0]));
        }
        idx += 1;
    }

    let xor_cost = best_xor.as_ref().map_or(u64::MAX, |b| b.2);
    if raw_cost <= direct_cost && raw_cost <= xor_cost {
        writer.write_bits(0, 2);
        let mut i = 0usize;
        while i < n {
            writer.write_bit(valid[i]);
            i += 1;
        }
    } else if direct_cost <= xor_cost {
        writer.write_bits(1, 2);
        write_rlc(writer, valid[0], &direct_runs, direct_k);
    } else if let Some((sidx, k, _cost, runs, first)) = best_xor {
        writer.write_bits(2, 2);
        writer.write_bits(sidx as u64, 3);
        write_rlc(writer, first, &runs, k);
    }
}
