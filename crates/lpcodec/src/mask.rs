use crate::bitstream::{BitReader, BitWriter};
use crate::error::LpcodecError;
use crate::subexp::{
    best_unsigned_subexp_k, read_unsigned_subexp, unsigned_bit_depth, write_unsigned_subexp,
};

const RUN_WIDTH: u32 = 32;

fn collect_runs(bits: &[bool]) -> Vec<u32> {
    let mut runs = Vec::new();
    if bits.is_empty() {
        return runs;
    }
    let mut cur = bits[0];
    let mut len = 1u32;
    let mut i = 1usize;
    while i < bits.len() {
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

fn write_rlc(writer: &mut BitWriter, first_bit: bool, runs: &[u32], k: u32) {
    writer.write_bit(first_bit);
    writer.write_bits(k as u64, 5);
    let mut i = 0usize;
    while i < runs.len() {
        write_unsigned_subexp(writer, (runs[i] - 1) as u64, k, RUN_WIDTH);
        i += 1;
    }
}

fn read_rlc(reader: &mut BitReader<'_>, n: usize) -> Result<Vec<bool>, LpcodecError> {
    let mut cur = reader.read_bit()?;
    let k = reader.read_bits(5)? as u32;
    if k >= RUN_WIDTH {
        return Err(LpcodecError::InvalidHeader("invalid mask RLC k"));
    }
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let run_minus_1 = read_unsigned_subexp(reader, k, RUN_WIDTH)? as usize;
        let run = run_minus_1
            .checked_add(1)
            .ok_or(LpcodecError::InvalidHeader("mask run overflow"))?;
        if run > n - out.len() {
            return Err(LpcodecError::InvalidHeader(
                "mask run exceeds sub-chunk length",
            ));
        }
        let mut r = 0usize;
        while r < run {
            out.push(cur);
            r += 1;
        }
        cur = !cur;
    }
    Ok(out)
}

/// Candidate XOR strides for an ND shape: suffixes `prod(shape[a+1..])` for axes with `shape[a] > 1`.
pub(crate) fn candidate_xor_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = Vec::new();
    let mut suffix = 1usize;
    let mut a = shape.len();
    while a > 0 {
        a -= 1;
        if shape[a] > 1 && suffix > 1 && strides.len() < 8 {
            strides.push(suffix);
        }
        suffix = suffix.saturating_mul(shape[a]);
    }
    strides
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

/// Decode a boolean mask for a sub-chunk of shape `shape` (`n = prod(shape)`).
pub fn decode_mask(
    reader: &mut BitReader<'_>,
    n: usize,
    shape: &[usize],
) -> Result<Vec<bool>, LpcodecError> {
    let mode = reader.read_bits(2)?;
    match mode {
        0 => {
            let mut out = Vec::with_capacity(n);
            let mut i = 0usize;
            while i < n {
                out.push(reader.read_bit()?);
                i += 1;
            }
            Ok(out)
        }
        1 => read_rlc(reader, n),
        2 => {
            let idx = reader.read_bits(3)? as usize;
            let strides = candidate_xor_strides(shape);
            if idx >= strides.len() {
                return Err(LpcodecError::InvalidHeader("invalid mask XOR stride index"));
            }
            let stride = strides[idx];
            let mut bits = read_rlc(reader, n)?;
            let mut i = stride;
            while i < n {
                bits[i] ^= bits[i - stride];
                i += 1;
            }
            Ok(bits)
        }
        _ => Err(LpcodecError::InvalidHeader("invalid mask mode")),
    }
}
