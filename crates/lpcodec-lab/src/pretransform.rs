//! Pillar-5 pre-transforms for `LPCodecD`:
//! 1. Shift-only Stein binary `GCD` integer factor scaling (`IntMult`: `x = base + q * mult`).
//! 2. Sub-50% exact-`+0.0` float background pre-masking for `E_min` exponent range squeeze.
//! 3. Low-cardinality (`2..=32` symbols) `Palette` sub-chunk codec competing Gray bit-planes
//!    against causal neighbor-match (`copy-left` / `copy-above`) + run-length coding.

use crate::bitstream::{BitReader, BitWriter};
use crate::dtype::{Dtype, NodataValue, raw_float_is_finite};
use crate::error::LpcodecError;
use crate::mask::{MaskCoding, decode_mask, encode_mask};
use crate::subexp::sign_extend;

/// Division-free Stein binary greatest common divisor (`0` integer divisions).
#[inline]
pub fn binary_gcd_u128(mut u: u128, mut v: u128) -> u128 {
    if u == 0 {
        return v;
    }
    if v == 0 {
        return u;
    }
    let shift = (u | v).trailing_zeros();
    u >>= u.trailing_zeros();
    loop {
        v >>= v.trailing_zeros();
        if u > v {
            core::mem::swap(&mut u, &mut v);
        }
        v -= u;
        if v == 0 {
            return u << shift;
        }
    }
}

/// Detect a common integer factor `mult >= 2` across all valid signed elements `vals`:
/// `vals[i] = base + q[i] * (mult as i128)` with `mult` found via Stein's binary GCD (`0` divisions
/// during the scan; aborts in ~2-4 iterations on ordinary unit-spaced data).
///
/// Returns `Some((base, mult, q_vals, q_eff_width))`.
pub fn detect_int_gcd_scale(
    vals: &[i64],
    valid: &[bool],
    eff_width: u32,
) -> Option<(i64, u64, Vec<i64>, u32)> {
    if eff_width < 2 {
        return None;
    }
    let mut first_base: Option<i64> = None;
    let mut gcd: u128 = 0;
    let mut n_valid = 0usize;

    for (&v, &ok) in vals.iter().zip(valid.iter()) {
        if !ok {
            continue;
        }
        n_valid += 1;
        let b = match first_base {
            None => {
                first_base = Some(v);
                continue;
            }
            Some(b) => b,
        };
        let diff = ((v as i128) - (b as i128)).unsigned_abs();
        if diff == 0 {
            continue;
        }
        gcd = binary_gcd_u128(gcd, diff);
        if gcd <= 1 {
            return None;
        }
    }

    let base = first_base?;
    if n_valid < 8 || gcd < 2 || gcd > (u64::MAX as u128) {
        return None;
    }
    let mult = gcd as u64;
    let mult_i128 = gcd as i128;

    let mut q_vals = vec![0i64; vals.len()];
    let mut max_abs_q = 0u64;
    for (i, (&v, &ok)) in vals.iter().zip(valid.iter()).enumerate() {
        if ok {
            let diff = (v as i128) - (base as i128);
            let q_i128 = diff / mult_i128;
            if q_i128 < (i64::MIN as i128) || q_i128 > (i64::MAX as i128) {
                return None;
            }
            let qi = q_i128 as i64;
            q_vals[i] = qi;
            max_abs_q = max_abs_q.max(qi.unsigned_abs());
        }
    }

    let q_width = if max_abs_q == 0 {
        2
    } else {
        (66 - max_abs_q.leading_zeros()).clamp(2, eff_width)
    };
    Some((base, mult, q_vals, q_width))
}

/// Division-free inverse of `detect_int_gcd_scale`: `base + q * mult` wrapped to `eff_width` signed bits.
pub fn invert_int_gcd_scale(
    q_vals: &[i64],
    valid: &[bool],
    base: i64,
    mult: u64,
    eff_width: u32,
) -> Vec<i64> {
    let b128 = base as i128;
    let m128 = mult as i128;
    let mut out = vec![0i64; q_vals.len()];
    for (i, (&q, &ok)) in q_vals.iter().zip(valid.iter()).enumerate() {
        if ok {
            let v128 = b128.wrapping_add((q as i128).wrapping_mul(m128));
            out[i] = sign_extend(v128 as u64, eff_width);
        }
    }
    out
}

/// Detect whether pre-masking sub-50% exact `+0.0` (`2% <= zero_frac <= 50%`) on a float sub-chunk
/// unlocks a large single-sign `E_min` IEEE 754 exponent dead-zone squeeze (`min_nonzero_exp >= 16`,
/// e.g., dry `0.0` pixels in precipitation or flux rasters).
pub fn find_sub50_float_zero_bg(raw: &[u64], valid: &[bool], dtype: Dtype) -> Option<u64> {
    if !dtype.is_float() {
        return None;
    }
    let w = dtype.bit_width();
    let m = dtype.mantissa_bits();
    let exp_mask = (1u64 << dtype.exp_bits()) - 1;
    let sign_bit = 1u64 << (w - 1);

    let mut n_valid = 0usize;
    let mut n_pos_zero = 0usize;
    let mut fg_sign: Option<u64> = None;
    let mut min_exp = u32::MAX;

    for (&r, &ok) in raw.iter().zip(valid.iter()) {
        if !ok {
            continue;
        }
        n_valid += 1;
        let rc = r & dtype.width_mask();
        if rc == 0 {
            n_pos_zero += 1;
            continue;
        }
        if !raw_float_is_finite(dtype, rc) {
            return None;
        }
        let s = rc & sign_bit;
        match fg_sign {
            None => fg_sign = Some(s),
            Some(ps) if ps != s => return None,
            _ => {}
        }
        let e = ((rc >> m) & exp_mask) as u32;
        if e < 8 {
            return None;
        }
        min_exp = min_exp.min(e);
    }

    let min_exp_thresh = match dtype {
        Dtype::F16 => 4,
        Dtype::BF16 | Dtype::F32 => 16,
        Dtype::F64 => 64,
        _ => return None,
    };
    if n_valid >= 64
        && n_pos_zero >= 16
        && n_pos_zero * 50 >= n_valid
        && n_pos_zero * 2 <= n_valid
        && min_exp < u32::MAX
        && min_exp >= min_exp_thresh
    {
        Some(0u64)
    } else {
        None
    }
}

#[inline]
fn ceil_log2_usize(k: usize) -> u32 {
    if k <= 1 {
        0
    } else {
        usize::BITS - (k - 1).leading_zeros()
    }
}

/// Write a truncated binary symbol `x in 0..alphabet` (`alphabet >= 1`).
#[inline]
fn write_truncated_binary(writer: &mut BitWriter, x: usize, alphabet: usize) {
    if alphabet <= 1 {
        return;
    }
    let b = ceil_log2_usize(alphabet);
    let hi = 1usize << b;
    let threshold = hi - alphabet; // symbols `< threshold` take `b - 1` bits
    if x < threshold {
        if b > 1 {
            writer.write_bits(x as u64, b - 1);
        }
    } else {
        let code = x + threshold;
        if b > 1 {
            writer.write_bits((code >> 1) as u64, b - 1);
        }
        writer.write_bit((code & 1) != 0);
    }
}

/// Read a truncated binary symbol in `0..alphabet`.
#[inline]
fn read_truncated_binary(reader: &mut BitReader<'_>, alphabet: usize) -> Result<usize, LpcodecError> {
    if alphabet <= 1 {
        return Ok(0);
    }
    let b = ceil_log2_usize(alphabet);
    let hi = 1usize << b;
    let threshold = hi - alphabet;
    let v = if b > 1 {
        reader.read_bits(b - 1)? as usize
    } else {
        0
    };
    if v < threshold {
        Ok(v)
    } else {
        let next_bit = reader.read_bit()? as usize;
        let idx = ((v << 1) | next_bit) - threshold;
        if idx >= alphabet {
            Err(LpcodecError::InvalidHeader("truncated binary index out of range"))
        } else {
            Ok(idx)
        }
    }
}

/// Try encoding a low-cardinality (`2 <= K <= 32`) sub-chunk via `Palette` coding, competing
/// Gray-coded bit-planes against causal neighbor-match (`copy-left` / `copy-above`) + RLC.
pub fn try_encode_palette_subchunk(
    raw_perm: &[u64],
    valid: &[bool],
    eff_shape: &[usize],
    dtype: Dtype,
    nodata: NodataValue,
    has_nodata: bool,
    nan_payloads: &[u64],
    mask_coding: MaskCoding,
    sc_mode_constant_code: u64,
) -> Option<(BitWriter, usize, usize, usize, usize)> {
    let n = raw_perm.len();
    let num_valid = valid.iter().filter(|&&v| v).count();
    if num_valid < 32 {
        return None;
    }

    let mut pal: Vec<(u64, usize)> = Vec::with_capacity(33);
    for (&r, &ok) in raw_perm.iter().zip(valid.iter()) {
        if !ok {
            continue;
        }
        let rc = r & dtype.width_mask();
        if let Some(entry) = pal.iter_mut().find(|e| e.0 == rc) {
            entry.1 += 1;
        } else if pal.len() < 32 {
            pal.push((rc, 1));
        } else {
            return None;
        }
    }
    if pal.len() < 2 {
        return None;
    }

    // Sort descending by frequency so index `0` is the dominant symbol.
    pal.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let k_sym = pal.len();
    let mut sym_idx = vec![0usize; n];
    for i in 0..n {
        if valid[i] {
            let rc = raw_perm[i] & dtype.width_mask();
            sym_idx[i] = pal.iter().position(|e| e.0 == rc).unwrap_or(0);
        }
    }

    // Shared palette prefix (`SC_MODE_CONSTANT` + `is_palette=1` + `has_nodata` + nodata + palette table).
    let mut prefix = BitWriter::new();
    prefix.write_bits(sc_mode_constant_code, 2);
    prefix.write_bit(true); // is_palette
    prefix.write_bit(has_nodata);
    let sc_mode_bits = 4usize;

    let mut mask_bits = 0usize;
    if has_nodata {
        let b0 = prefix.bit_len();
        encode_mask(&mut prefix, valid, eff_shape, mask_coding);
        mask_bits += prefix.bit_len() - b0;
    }
    let mut float_meta_bits = 0usize;
    if dtype.is_float() && has_nodata && matches!(nodata, NodataValue::FloatNaN) {
        let all_canon = nan_payloads.is_empty();
        prefix.write_bit(all_canon);
        let b_nan0 = prefix.bit_len();
        if !all_canon {
            crate::float_map::write_nan_payloads(&mut prefix, nan_payloads, dtype.bit_width());
        }
        float_meta_bits += 1 + (prefix.bit_len() - b_nan0);
    }

    let bc0 = prefix.bit_len();
    prefix.write_bits((k_sym - 2) as u64, 5); // 2..=32 -> 0..=30 (5 bits)
    let w = dtype.bit_width();
    for &(sym, _) in &pal {
        prefix.write_bits(sym, w);
    }
    let corner_bits = prefix.bit_len() - bc0;

    // Candidate A: Gray-coded bit-planes (`0` sub-mode bit).
    let bits_idx = ceil_log2_usize(k_sym) as usize;
    let mut gray_w = prefix.clone();
    gray_w.write_bit(false); // sub-mode 0 = Gray bit-planes
    let bg0 = gray_w.bit_len();
    let mut plane = vec![false; n];
    for bp in 0..bits_idx {
        for i in 0..n {
            let g = if valid[i] {
                sym_idx[i] ^ (sym_idx[i] >> 1)
            } else {
                0
            };
            plane[i] = ((g >> bp) & 1) != 0;
        }
        encode_mask(&mut gray_w, &plane, eff_shape, mask_coding);
    }
    let gray_mask_bits = mask_bits + 1 + (gray_w.bit_len() - bg0);

    // Candidate B: Causal neighbor-match (`copy-left` / `copy-above`) + truncated binary residual (`1` sub-mode bit).
    let m = eff_shape.len();
    let inner_len = eff_shape.last().copied().unwrap_or(1);
    let row_stride = if m >= 2 { inner_len } else { 0 };
    let plane_stride = if m >= 2 {
        eff_shape[m - 2] * inner_len
    } else {
        0
    };

    let mut same_left = vec![false; n];
    for i in 0..n {
        if !valid[i] {
            continue;
        }
        let col = if m >= 1 { i % inner_len } else { 0 };
        if col > 0 && valid[i - 1] && sym_idx[i] == sym_idx[i - 1] {
            same_left[i] = true;
        }
    }

    let mut nm_w = prefix;
    nm_w.write_bit(true); // sub-mode 1 = causal neighbor-match
    let bn0 = nm_w.bit_len();
    encode_mask(&mut nm_w, &same_left, eff_shape, mask_coding);

    for i in 0..n {
        if !valid[i] || same_left[i] {
            continue;
        }
        let col = if m >= 1 { i % inner_len } else { 0 };
        let has_left = col > 0 && valid[i - 1];
        let left_sym = if has_left { Some(sym_idx[i - 1]) } else { None };

        let has_above = m >= 2 && (i % plane_stride) >= row_stride && valid[i - row_stride];
        let above_sym = if has_above {
            let a = sym_idx[i - row_stride];
            if Some(a) != left_sym { Some(a) } else { None }
        } else {
            None
        };

        let cur = sym_idx[i];
        if let Some(ab) = above_sym {
            if cur == ab {
                nm_w.write_bit(true);
                continue;
            }
            nm_w.write_bit(false);
        }

        // Exclude known distinct excluded neighbors (`left_sym` and `above_sym`) from the fallback index!
        let mut rank = 0usize;
        let mut rem_alpha = 0usize;
        for s in 0..k_sym {
            if Some(s) == left_sym || Some(s) == above_sym {
                continue;
            }
            if s < cur {
                rank += 1;
            }
            rem_alpha += 1;
        }
        write_truncated_binary(&mut nm_w, rank, rem_alpha);
    }
    let nm_mask_bits = mask_bits + 1 + (nm_w.bit_len() - bn0);

    if nm_w.bit_len() < gray_w.bit_len() {
        Some((nm_w, sc_mode_bits, nm_mask_bits, float_meta_bits, corner_bits))
    } else {
        Some((gray_w, sc_mode_bits, gray_mask_bits, float_meta_bits, corner_bits))
    }
}

/// Decode a `Palette` sub-chunk written by `try_encode_palette_subchunk` (starting right after `is_palette = true`).
pub fn decode_palette_subchunk(
    reader: &mut BitReader<'_>,
    n: usize,
    eff_shape: &[usize],
    dtype: Dtype,
    nodata: NodataValue,
) -> Result<Vec<u64>, LpcodecError> {
    let has_nodata = reader.read_bit()?;
    let valid = if has_nodata {
        decode_mask(reader, n, eff_shape)?
    } else {
        vec![true; n]
    };
    let mut nan_payloads = Vec::new();
    let mut all_canon = true;
    if dtype.is_float() && has_nodata && matches!(nodata, NodataValue::FloatNaN) {
        all_canon = reader.read_bit()?;
        if !all_canon {
            let n_nan = valid.iter().filter(|&&v| !v).count();
            nan_payloads = crate::float_map::read_nan_payloads(reader, n_nan, dtype.bit_width())?;
        }
    }

    let k_sym = (reader.read_bits(5)? as usize) + 2;
    if k_sym > 32 {
        return Err(LpcodecError::InvalidHeader("palette size exceeds 32"));
    }
    let w = dtype.bit_width();
    let mut pal = Vec::with_capacity(k_sym);
    for _ in 0..k_sym {
        pal.push(reader.read_bits(w)? & dtype.width_mask());
    }

    let is_neighbor_match = reader.read_bit()?;
    let mut sym_idx = vec![0usize; n];

    if !is_neighbor_match {
        let bits_idx = ceil_log2_usize(k_sym) as usize;
        let mut gray = vec![0usize; n];
        for bp in 0..bits_idx {
            let plane = decode_mask(reader, n, eff_shape)?;
            for i in 0..n {
                if plane[i] {
                    gray[i] |= 1usize << bp;
                }
            }
        }
        for i in 0..n {
            if valid[i] {
                let mut g = gray[i];
                let mut idx = g;
                while g > 0 {
                    g >>= 1;
                    idx ^= g;
                }
                if idx >= k_sym {
                    return Err(LpcodecError::InvalidHeader("palette Gray index out of range"));
                }
                sym_idx[i] = idx;
            }
        }
    } else {
        let same_left = decode_mask(reader, n, eff_shape)?;
        let m = eff_shape.len();
        let inner_len = eff_shape.last().copied().unwrap_or(1);
        let row_stride = if m >= 2 { inner_len } else { 0 };
        let plane_stride = if m >= 2 {
            eff_shape[m - 2] * inner_len
        } else {
            0
        };

        for i in 0..n {
            if !valid[i] {
                continue;
            }
            let col = if m >= 1 { i % inner_len } else { 0 };
            let has_left = col > 0 && valid[i - 1];
            if same_left[i] {
                if !has_left {
                    return Err(LpcodecError::InvalidHeader(
                        "palette same_left set without valid left neighbor",
                    ));
                }
                sym_idx[i] = sym_idx[i - 1];
                continue;
            }
            let left_sym = if has_left { Some(sym_idx[i - 1]) } else { None };
            let has_above = m >= 2 && (i % plane_stride) >= row_stride && valid[i - row_stride];
            let above_sym = if has_above {
                let a = sym_idx[i - row_stride];
                if Some(a) != left_sym { Some(a) } else { None }
            } else {
                None
            };

            if let Some(ab) = above_sym
                && reader.read_bit()?
            {
                sym_idx[i] = ab;
                continue;
            }

            let mut allowed = [0usize; 32];
            let mut rem_alpha = 0usize;
            for s in 0..k_sym {
                if Some(s) == left_sym || Some(s) == above_sym {
                    continue;
                }
                allowed[rem_alpha] = s;
                rem_alpha += 1;
            }
            if rem_alpha == 0 {
                return Err(LpcodecError::InvalidHeader("empty remaining palette alphabet"));
            }
            let rank = read_truncated_binary(reader, rem_alpha)?;
            sym_idx[i] = allowed[rank];
        }
    }

    let default_nd = match nodata {
        NodataValue::Bits(b) => b & dtype.width_mask(),
        NodataValue::FloatNaN => crate::float_map::canonical_nan_bits(dtype),
        NodataValue::None => 0,
    };
    let mut out = Vec::with_capacity(n);
    let mut ni = 0usize;
    for i in 0..n {
        if !valid[i] {
            if dtype.is_float() && matches!(nodata, NodataValue::FloatNaN) && !all_canon {
                out.push(*nan_payloads.get(ni).ok_or(LpcodecError::TruncatedInput)?);
                ni += 1;
            } else {
                out.push(default_nd);
            }
        } else {
            out.push(pal[sym_idx[i]]);
        }
    }
    Ok(out)
}
