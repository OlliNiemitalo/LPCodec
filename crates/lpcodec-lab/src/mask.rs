use crate::bitstream::{BitReader, BitWriter};
use crate::error::LpcodecError;
use crate::subexp::{
    best_unsigned_subexp_k, read_unsigned_subexp, unsigned_bit_depth, write_unsigned_subexp,
};

const RUN_WIDTH: u32 = 32;

/// Mask coding strategy (for partial-nodata sub-chunks).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskCoding {
    /// Pick minimum bit length among RawBits, Rlc, and XorRlc across shape strides.
    Auto,
    RawBits,
    Rlc,
    XorRlc,
}

fn collect_runs(bits: &[bool]) -> Vec<u32> {
    let mut runs = Vec::new();
    if bits.is_empty() {
        return runs;
    }
    let mut cur = bits[0];
    let mut len = 1u32;
    for &b in &bits[1..] {
        if b == cur {
            len += 1;
        } else {
            runs.push(len);
            cur = b;
            len = 1;
        }
    }
    runs.push(len);
    runs
}

fn rlc_bit_cost(runs: &[u32]) -> (u32, u64) {
    let mut counts = [0u64; (RUN_WIDTH + 1) as usize];
    for &r in runs {
        let d = unsigned_bit_depth((r - 1) as u64).min(RUN_WIDTH) as usize;
        counts[d] += 1;
    }
    let (k, body_bits) = best_unsigned_subexp_k(&counts, RUN_WIDTH, 0);
    // 1 bit first_val + 5 bits k_run + body_bits
    (k, 1 + 5 + body_bits)
}

fn write_rlc(writer: &mut BitWriter, first_bit: bool, runs: &[u32], k: u32) {
    writer.write_bit(first_bit);
    writer.write_bits(k as u64, 5);
    for &r in runs {
        write_unsigned_subexp(writer, (r - 1) as u64, k, RUN_WIDTH);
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
            return Err(LpcodecError::InvalidHeader("mask run exceeds sub-chunk length"));
        }
        out.resize(out.len() + run, cur);
        cur = !cur;
    }
    Ok(out)
}

/// Candidate XOR strides for an ND shape: suffixes `prod(shape[a+1..])` for axes with `shape[a] > 1`.
fn candidate_xor_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = Vec::new();
    let mut suffix = 1usize;
    for a in (0..shape.len()).rev() {
        if shape[a] > 1 && suffix > 1 {
            strides.push(suffix);
        }
        suffix = suffix.saturating_mul(shape[a]);
    }
    // Cap at 8 candidates so stride index fits in 3 bits.
    strides.truncate(8);
    strides
}

/// Encode a partial validity mask (`valid.len() == prod(shape)`).
pub fn encode_mask(
    writer: &mut BitWriter,
    valid: &[bool],
    shape: &[usize],
    coding: MaskCoding,
) {
    let n = valid.len();
    let raw_cost = 2 + n as u64;

    let direct_runs = collect_runs(valid);
    let (direct_k, direct_rlc_body) = rlc_bit_cost(&direct_runs);
    let direct_cost = 2 + direct_rlc_body;

    // Evaluate XOR-RLC across candidate strides.
    let strides = candidate_xor_strides(shape);
    let mut best_xor: Option<(usize, usize, u32, u64, Vec<u32>, bool)> = None;
    if matches!(coding, MaskCoding::Auto | MaskCoding::XorRlc) {
        let mut xored = vec![false; n];
        for (idx, &stride) in strides.iter().enumerate() {
            for i in 0..n {
                xored[i] = if i < stride {
                    valid[i]
                } else {
                    valid[i] ^ valid[i - stride]
                };
            }
            let runs = collect_runs(&xored);
            let (k, body) = rlc_bit_cost(&runs);
            let total = 2 + 3 + body;
            if best_xor.as_ref().is_none_or(|b| total < b.3) {
                best_xor = Some((idx, stride, k, total, runs, xored[0]));
            }
        }
    }

    match coding {
        MaskCoding::RawBits => {
            writer.write_bits(0, 2);
            for &b in valid {
                writer.write_bit(b);
            }
        }
        MaskCoding::Rlc => {
            writer.write_bits(1, 2);
            write_rlc(writer, valid[0], &direct_runs, direct_k);
        }
        MaskCoding::XorRlc => {
            if let Some((idx, _stride, k, _cost, runs, first)) = best_xor {
                writer.write_bits(2, 2);
                writer.write_bits(idx as u64, 3);
                write_rlc(writer, first, &runs, k);
            } else {
                writer.write_bits(1, 2);
                write_rlc(writer, valid[0], &direct_runs, direct_k);
            }
        }
        MaskCoding::Auto => {
            let xor_cost = best_xor.as_ref().map_or(u64::MAX, |b| b.3);
            if raw_cost <= direct_cost && raw_cost <= xor_cost {
                writer.write_bits(0, 2);
                for &b in valid {
                    writer.write_bit(b);
                }
            } else if direct_cost <= xor_cost {
                writer.write_bits(1, 2);
                write_rlc(writer, valid[0], &direct_runs, direct_k);
            } else if let Some((idx, _stride, k, _cost, runs, first)) = best_xor {
                writer.write_bits(2, 2);
                writer.write_bits(idx as u64, 3);
                write_rlc(writer, first, &runs, k);
            }
        }
    }
}

/// Decode a partial validity mask for a sub-chunk of shape `shape` (`n = prod(shape)`).
pub fn decode_mask(
    reader: &mut BitReader<'_>,
    n: usize,
    shape: &[usize],
) -> Result<Vec<bool>, LpcodecError> {
    let mode = reader.read_bits(2)?;
    match mode {
        0 => {
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(reader.read_bit()?);
            }
            Ok(out)
        }
        1 => read_rlc(reader, n),
        2 => {
            let idx = reader.read_bits(3)? as usize;
            let strides = candidate_xor_strides(shape);
            let stride = *strides
                .get(idx)
                .ok_or(LpcodecError::InvalidHeader("invalid mask XOR stride index"))?;
            let mut bits = read_rlc(reader, n)?;
            for i in stride..n {
                bits[i] ^= bits[i - stride];
            }
            Ok(bits)
        }
        _ => Err(LpcodecError::InvalidHeader("invalid mask mode")),
    }
}
