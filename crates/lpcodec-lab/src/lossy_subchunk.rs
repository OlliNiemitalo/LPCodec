//! Lossy sub-chunk quantization, per-band step maps, decoupled `nodata` vs. `bg` vs. finite
//! outlier passthrough (`pt_words`), and 1-bit per-subchunk selection between closed-loop
//! `Q8` N-D dither-conditioned prediction and LPCodec's integer cascade.

use crate::bitstream::{BitReader, BitWriter};
use crate::dither::{
    decode_dither_cond_payload_scaled, dither_dyadic_odd, dither_int_mulhi64,
    encode_dither_cond_payload_scaled, float_abs_dither_recon, float_rel_dither_recon,
    int_dither_recon, quantize_float_rel_dither, quantize_int_odd_step, select_float_dither_scale,
};
use crate::dtype::{
    Dtype, NodataValue, int_raw_to_signed, int_signed_to_raw, raw_float_is_finite,
    raw_float_to_f64,
};
use crate::error::LpcodecError;
use crate::float_map::{
    bitround_raw, canonical_nan_bits, read_nan_payloads, soft_ieee_mul_i64, write_nan_payloads,
};
use crate::mask::{MaskCoding, decode_mask, encode_mask};
use crate::nd::Effort;
use crate::order::permute_slice;
use crate::quant::{
    ResolvedValidRange, Tolerance, canonicalize_float_zero_raw, clamp_raw_to_valid_range,
    float_abs_elem_within_bound, int_odd_step_for_max_error,
};
use crate::subexp::{
    read_signed_subexp, read_unsigned_subexp, signed_bit_depth, write_signed_subexp,
    write_unsigned_subexp,
};

const MAX_FLOAT_ABS_Q: i64 = 1i64 << 44;
const MICROBLOCK_LEN: usize = 64;

const LOSSY_KIND_INT_UNIFORM: u64 = 0;
const LOSSY_KIND_INT_PERSLICE: u64 = 1;
const LOSSY_KIND_FLOAT_ABS_UNIFORM: u64 = 2;
const LOSSY_KIND_FLOAT_ABS_PERSLICE: u64 = 3;
const LOSSY_KIND_FLOAT_REL: u64 = 4;
const LOSSY_KIND_FLOAT_SHOT_COMPAND: u64 = 5;
const LOSSY_KIND_FLOAT_ABS_MICROBLOCK: u64 = 6;
const LOSSY_KIND_INT_MICROBLOCK: u64 = 7;

/// Detect the best heterogeneous slice axis `ax` (`2 <= eff_shape[ax] <= 256`, `n / c_len >= 16`)
/// whose per-slice minimum valid tolerances `slice_errs[c]` vary across slices (`max / min > 1.20`
/// or pure within-slice constant tolerances). Returns `(ax, slice_errs, is_exact_per_slice)`.
fn detect_per_slice_max_errors(
    err_perm: &[f64],
    valid_perm: &[bool],
    eff_shape: &[usize],
) -> Option<(usize, Vec<f64>, bool)> {
    let m = eff_shape.len();
    let n = err_perm.len();
    if m == 0 || n == 0 {
        return None;
    }

    let mut strides = vec![1usize; m];
    for a in (0..m.saturating_sub(1)).rev() {
        strides[a] = strides[a + 1] * eff_shape[a + 1];
    }

    let mut best_approx: Option<(usize, Vec<f64>, f64)> = None;

    for ax in 0..m {
        let c_len = eff_shape[ax];
        if !(2..=256).contains(&c_len) {
            continue;
        }
        let inner = strides[ax];
        let block = c_len * inner;
        let outer = n / block;

        let mut slice_mins = vec![f64::INFINITY; c_len];
        let mut uniform_within_slices = true;
        let mut any_pos = false;
        for c in 0..c_len {
            let mut first_val: Option<f64> = None;
            for o in 0..outer {
                let base = o * block + c * inner;
                for j in 0..inner {
                    let idx = base + j;
                    if !valid_perm[idx] {
                        continue;
                    }
                    let e = err_perm[idx];
                    let norm_e = if e.is_finite() && e > 0.0 {
                        any_pos = true;
                        e
                    } else {
                        0.0
                    };
                    slice_mins[c] = slice_mins[c].min(norm_e);
                    match first_val {
                        None => first_val = Some(norm_e),
                        Some(fv) => {
                            if (fv - norm_e).abs() > 1e-15 * fv.max(1.0) {
                                uniform_within_slices = false;
                            }
                        }
                    }
                }
            }
            if !slice_mins[c].is_finite() {
                slice_mins[c] = 0.0;
            }
        }

        if !any_pos {
            continue;
        }
        if uniform_within_slices {
            let first = slice_mins[0];
            if slice_mins.iter().any(|&v| (v - first).abs() > 1e-12 * first.max(1.0)) {
                return Some((ax, slice_mins, true));
            }
            continue;
        }

        // General heteroscedastic axis check (e.g. `itslive_glacier_vel_3d` time epochs `c_len = 18`!):
        if n / c_len >= 16 {
            let mut min_pos = f64::INFINITY;
            let mut max_pos = 0.0f64;
            let mut sum_log_gain = 0.0f64;
            let mut cnt_pos = 0usize;
            for &sm in &slice_mins {
                if sm > 0.0 {
                    min_pos = min_pos.min(sm);
                    max_pos = max_pos.max(sm);
                    cnt_pos += 1;
                }
            }
            if cnt_pos >= 2 && max_pos > 1.35 * min_pos {
                for &sm in &slice_mins {
                    if sm > 0.0 {
                        sum_log_gain += (sm / min_pos).ln();
                    }
                }
                let mean_log_gain = sum_log_gain / (c_len as f64);
                if mean_log_gain > 0.20
                    && best_approx.as_ref().is_none_or(|b| mean_log_gain > b.2)
                {
                    best_approx = Some((ax, slice_mins, mean_log_gain));
                }
            }
        }
    }

    best_approx.map(|(ax, errs, _)| (ax, errs, false))
}

#[inline(always)]
fn d_to_u_q8(d: i64, step: u64) -> i64 {
    if step <= (1u64 << 54) {
        (d * 256) / (step as i64)
    } else {
        (((d as i128) * 256) / (step as i128)) as i64
    }
}

/// Choose up to two uniform step candidates `(min_pos_err, optional_p05_err_with_outlier_escape)`
/// over positive finite per-element error bounds in a sub-chunk.
fn candidate_uniform_errors(
    raw_perm: &[u64],
    valid_perm: &[bool],
    dtype: Dtype,
    tol: Tolerance,
    err_perm: Option<&[f64]>,
    effort: Effort,
) -> Vec<f64> {
    if let Some(errs) = err_perm {
        let mut pos: Vec<f64> = errs
            .iter()
            .zip(raw_perm.iter())
            .zip(valid_perm.iter())
            .filter_map(|((&e, &r), &ok)| {
                if ok && (!dtype.is_float() || raw_float_is_finite(dtype, r)) && e.is_finite() && e > 0.0 {
                    Some(e)
                } else {
                    None
                }
            })
            .collect();
        if pos.is_empty() {
            return Vec::new();
        }
        pos.sort_by(|a, b| a.total_cmp(b));
        let min_e = pos[0];
        let mut out = vec![min_e];
        if effort != Effort::Fast && pos.len() >= 64 {
            let p05 = pos[pos.len() / 20];
            if p05 > 2.0 * min_e {
                out.push(p05);
            }
        }
        out
    } else {
        match tol {
            Tolerance::Absolute { max_error } if max_error > 0.0 && max_error.is_finite() => {
                vec![max_error]
            }
            _ => Vec::new(),
        }
    }
}

/// Write common sub-chunk nodata + background + outlier header and return `fg_valid` mask
/// (`nodata_valid && !is_bg && !outlier`).
#[allow(clippy::too_many_arguments)]
fn write_lossy_masks_and_pt(
    writer: &mut BitWriter,
    nodata_valid: &[bool],
    has_nodata: bool,
    nan_payloads: &[u64],
    bg_raw: Option<u64>,
    fg_non_bg: &[bool],
    outlier_mask: &[bool],
    pt_words: &[u64],
    eff_shape: &[usize],
    dtype: Dtype,
    nodata: NodataValue,
    mask_coding: MaskCoding,
) {
    writer.write_bit(has_nodata);
    if has_nodata {
        encode_mask(writer, nodata_valid, eff_shape, mask_coding);
        if dtype.is_float() && matches!(nodata, NodataValue::FloatNaN) {
            let all_canon = nan_payloads.is_empty();
            writer.write_bit(all_canon);
            if !all_canon {
                write_nan_payloads(writer, nan_payloads, dtype.bit_width());
            }
        }
    }

    if let Some(bg) = bg_raw {
        writer.write_bit(true);
        writer.write_bits(bg & dtype.width_mask(), dtype.bit_width());
        encode_mask(writer, fg_non_bg, eff_shape, mask_coding);
    } else {
        writer.write_bit(false);
    }

    let has_outliers = !pt_words.is_empty();
    writer.write_bit(has_outliers);
    if has_outliers {
        encode_mask(writer, outlier_mask, eff_shape, mask_coding);
        let w = dtype.bit_width();
        for &pt in pt_words {
            writer.write_bits(pt & dtype.width_mask(), w);
        }
    }
}

/// Read common lossy masks + passthrough words written by `write_lossy_masks_and_pt`.
#[allow(clippy::type_complexity)]
fn read_lossy_masks_and_pt(
    reader: &mut BitReader<'_>,
    n: usize,
    eff_shape: &[usize],
    dtype: Dtype,
    nodata: NodataValue,
) -> Result<
    (
        Vec<bool>,
        bool,
        Vec<u64>,
        Option<u64>,
        Vec<bool>,
        Vec<bool>,
        Vec<u64>,
    ),
    LpcodecError,
> {
    let has_nodata = reader.read_bit()?;
    let mut all_canon = true;
    let mut nan_payloads = Vec::new();
    let nodata_valid = if has_nodata {
        let m = decode_mask(reader, n, eff_shape)?;
        if dtype.is_float() && matches!(nodata, NodataValue::FloatNaN) {
            all_canon = reader.read_bit()?;
            if !all_canon {
                let n_nan = m.iter().filter(|&&v| !v).count();
                nan_payloads = read_nan_payloads(reader, n_nan, dtype.bit_width())?;
            }
        }
        m
    } else {
        vec![true; n]
    };

    let has_bg = reader.read_bit()?;
    let (bg_raw, fg_non_bg) = if has_bg {
        let bg = reader.read_bits(dtype.bit_width())? & dtype.width_mask();
        let fg = decode_mask(reader, n, eff_shape)?;
        (Some(bg), fg)
    } else {
        (None, nodata_valid.clone())
    };

    let has_outliers = reader.read_bit()?;
    let (outlier_mask, pt_words) = if has_outliers {
        let om = decode_mask(reader, n, eff_shape)?;
        let n_pt = om.iter().filter(|&&v| v).count();
        let w = dtype.bit_width();
        let mut pts = Vec::with_capacity(n_pt);
        for _ in 0..n_pt {
            pts.push(reader.read_bits(w)? & dtype.width_mask());
        }
        (om, pts)
    } else {
        (vec![false; n], Vec::new())
    };

    Ok((
        nodata_valid,
        all_canon,
        nan_payloads,
        bg_raw,
        fg_non_bg,
        outlier_mask,
        pt_words,
    ))
}

/// Assemble reconstructed permuted raw words respecting `nodata_valid`, `bg_raw`, `outlier_mask`,
/// and chunk-level `valid_range`.
#[allow(clippy::too_many_arguments)]
fn assemble_lossy_output(
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
    valid_range: ResolvedValidRange,
    nodata_valid: &[bool],
    all_canon: bool,
    nan_payloads: &[u64],
    bg_raw: Option<u64>,
    fg_non_bg: &[bool],
    outlier_mask: &[bool],
    pt_words: &[u64],
    mut recon_fg: impl FnMut(usize) -> u64,
) -> Result<Vec<u64>, LpcodecError> {
    let default_nd = match nodata {
        NodataValue::Bits(b) => b & dtype.width_mask(),
        NodataValue::FloatNaN => canonical_nan_bits(dtype),
        NodataValue::None => 0,
    };
    let bg_clamped = bg_raw.map(|b| clamp_raw_to_valid_range(dtype, b, valid_range));
    let mut out = Vec::with_capacity(n);
    let mut nan_i = 0usize;
    let mut pt_i = 0usize;
    for i in 0..n {
        if !nodata_valid[i] {
            if dtype.is_float() && matches!(nodata, NodataValue::FloatNaN) && !all_canon {
                out.push(*nan_payloads.get(nan_i).ok_or(LpcodecError::TruncatedInput)?);
                nan_i += 1;
            } else {
                out.push(default_nd);
            }
        } else if !fg_non_bg[i] {
            out.push(bg_clamped.unwrap_or(default_nd));
        } else if outlier_mask[i] {
            let pt = *pt_words.get(pt_i).ok_or(LpcodecError::TruncatedInput)?;
            pt_i += 1;
            out.push(clamp_raw_to_valid_range(dtype, pt, valid_range));
        } else {
            let rh = recon_fg(i) & dtype.width_mask();
            out.push(clamp_raw_to_valid_range(dtype, rh, valid_range));
        }
    }
    Ok(out)
}

/// Select optimal float lattice index `cq in [q0, q0 - 1, q0 + 1]`:
/// - When `valid_range` does not touch `q0`'s reconstruction, selects the first valid candidate
///   in `[q0, q0 - 1, q0 + 1]` (preserving exact uniform interior white error).
/// - When `valid_range` clamps a boundary excursion, chooses the valid candidate minimizing
///   post-clamp error `|val(clamp(recon(cq))) - x|` (preserving `reencode_preserving_dither` idempotence).
#[inline]
fn choose_float_lattice_q(
    dtype: Dtype,
    r0: u64,
    x: f64,
    q0: i64,
    bound_i: f64,
    valid_range: ResolvedValidRange,
    mut recon_unclamped: impl FnMut(i64) -> u64,
) -> Option<i64> {
    if valid_range.is_none() {
        for cq in [q0, q0 - 1, q0 + 1] {
            if cq.abs() <= MAX_FLOAT_ABS_Q - 2 {
                let rh = recon_unclamped(cq);
                if float_abs_elem_within_bound(dtype, r0, rh, bound_i) {
                    return Some(cq);
                }
            }
        }
        return None;
    }

    if q0.abs() <= MAX_FLOAT_ABS_Q - 2 {
        let rh0_raw = recon_unclamped(q0) & dtype.width_mask();
        let rh0_clamped = clamp_raw_to_valid_range(dtype, rh0_raw, valid_range);
        if rh0_clamped == rh0_raw && float_abs_elem_within_bound(dtype, r0, rh0_raw, bound_i) {
            return Some(q0);
        }
    }

    let mut best_q: Option<i64> = None;
    let mut best_err = f64::INFINITY;
    for cq in [q0, q0 - 1, q0 + 1] {
        if cq.abs() <= MAX_FLOAT_ABS_Q - 2 {
            let rh_raw = recon_unclamped(cq);
            let rh = clamp_raw_to_valid_range(dtype, rh_raw, valid_range);
            if float_abs_elem_within_bound(dtype, r0, rh, bound_i) {
                let err = (raw_float_to_f64(dtype, rh) - x).abs();
                if err < best_err {
                    best_err = err;
                    best_q = Some(cq);
                }
            }
        }
    }
    best_q
}

fn write_microblock_shifts(writer: &mut BitWriter, shifts: &[u8]) {
    if shifts.is_empty() {
        return;
    }
    writer.write_bits((shifts[0] & 0x0F) as u64, 4);
    for b in 1..shifts.len() {
        let ds = (shifts[b] as i64) - (shifts[b - 1] as i64);
        if ds == 0 {
            writer.write_bit(false);
        } else {
            writer.write_bit(true);
            write_signed_subexp(writer, ds, 1, 5);
        }
    }
}

fn read_microblock_shifts(
    reader: &mut BitReader<'_>,
    num_blocks: usize,
) -> Result<Vec<u8>, LpcodecError> {
    if num_blocks == 0 {
        return Ok(Vec::new());
    }
    let mut shifts = Vec::with_capacity(num_blocks);
    let s0 = reader.read_bits(4)? as u8;
    shifts.push(s0);
    for b in 1..num_blocks {
        let changed = reader.read_bit()?;
        if !changed {
            shifts.push(shifts[b - 1]);
        } else {
            let ds = read_signed_subexp(reader, 1, 5)?;
            let nxt = (shifts[b - 1] as i64) + ds;
            if !(0..=15).contains(&nxt) {
                return Err(LpcodecError::InvalidHeader(
                    "microblock shift out of 0..=15 range",
                ));
            }
            shifts.push(nxt as u8);
        }
    }
    Ok(shifts)
}

#[inline]
fn int_microblock_step(dtype: Dtype, base_half: u64, sb: u8) -> Result<u64, LpcodecError> {
    if sb == 0 {
        return Ok(1);
    }
    let half = base_half
        .checked_shl((sb - 1) as u32)
        .ok_or(LpcodecError::InvalidHeader("int microblock half_step overflow"))?;
    let step = half
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or(LpcodecError::InvalidHeader("int microblock step overflow"))?;
    Ok(step.min(dtype.width_mask()))
}

#[allow(clippy::too_many_arguments)]
fn encode_q_adaptive_scaled(
    writer: &mut BitWriter,
    q_perm: &[i64],
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    mask_coding: MaskCoding,
    enable_dither_cond: bool,
    has_active_dither: bool,
    effort: Effort,
    scale_kind: Option<(&[u8], Option<(Dtype, &[u64], &[i64])>)>,
    encode_cascade_q_fn: &dyn Fn(&mut BitWriter, &[i64], &[bool], u32),
) {
    let mut max_d = 0u32;
    let mut n_val = 0usize;
    for (&v, &ok) in q_perm.iter().zip(fg_valid.iter()) {
        if ok {
            n_val += 1;
            let d = signed_bit_depth(v);
            if d > max_d {
                max_d = d;
            }
        }
    }
    let q_width = (max_d + 1).clamp(2, 64);

    if enable_dither_cond && (has_active_dither || scale_kind.is_some()) {
        let mut w_dc = BitWriter::new();
        w_dc.write_bit(true); // predictor_kind = 1 (closed-loop Q8 N-D dither-conditioned)
        encode_dither_cond_payload_scaled(
            &mut w_dc,
            q_perm,
            u_q8_perm,
            fg_valid,
            eff_shape,
            mask_coding,
            effort,
            scale_kind,
        );
        let skip_casc = match effort {
            Effort::Fast => true,
            Effort::Default => {
                scale_kind.is_some()
                    || q_width <= 8
                    || (n_val > 0 && w_dc.bit_len() <= n_val * 4)
            }
            Effort::Best => false,
        };
        if skip_casc {
            writer.append_bitwriter(&w_dc);
            return;
        }
        let mut w_casc = BitWriter::new();
        w_casc.write_bit(false); // predictor_kind = 0 (integer LP cascade)
        w_casc.write_bits((q_width - 2) as u64, 6);
        encode_cascade_q_fn(&mut w_casc, q_perm, fg_valid, q_width);
        if w_dc.bit_len() <= w_casc.bit_len() {
            writer.append_bitwriter(&w_dc);
        } else {
            writer.append_bitwriter(&w_casc);
        }
        return;
    }

    let mut w_casc = BitWriter::new();
    w_casc.write_bit(false); // predictor_kind = 0 (integer LP cascade)
    w_casc.write_bits((q_width - 2) as u64, 6);
    encode_cascade_q_fn(&mut w_casc, q_perm, fg_valid, q_width);
    writer.append_bitwriter(&w_casc);
}

/// Encode `q_perm` via the smaller of:
/// - `0`: closed-loop `Q8` N-D dither-conditioned predictor (`encode_dither_cond_payload`), vs.
/// - `1`: LPCodec's integer cascade (`encode_cascade_q_fn`).
#[allow(clippy::too_many_arguments)]
fn encode_q_adaptive(
    writer: &mut BitWriter,
    q_perm: &[i64],
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    mask_coding: MaskCoding,
    enable_dither_cond: bool,
    has_active_dither: bool,
    effort: Effort,
    encode_cascade_q_fn: &dyn Fn(&mut BitWriter, &[i64], &[bool], u32),
) {
    encode_q_adaptive_scaled(
        writer,
        q_perm,
        u_q8_perm,
        fg_valid,
        eff_shape,
        mask_coding,
        enable_dither_cond,
        has_active_dither,
        effort,
        None,
        encode_cascade_q_fn,
    );
}

fn decode_q_adaptive_scaled(
    reader: &mut BitReader<'_>,
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    scale_kind: Option<(&[u8], Option<(Dtype, &[u64], &[i64])>)>,
    decode_cascade_q_fn: &dyn Fn(&mut BitReader<'_>, &[bool], u32) -> Result<Vec<i64>, LpcodecError>,
) -> Result<Vec<i64>, LpcodecError> {
    let is_dither_cond = reader.read_bit()?;
    if is_dither_cond {
        decode_dither_cond_payload_scaled(reader, u_q8_perm, fg_valid, eff_shape, scale_kind)
    } else {
        let q_width = (reader.read_bits(6)? as u32) + 2;
        if q_width > 64 {
            return Err(LpcodecError::InvalidHeader("invalid lossy cascade q_width"));
        }
        decode_cascade_q_fn(reader, fg_valid, q_width)
    }
}

fn decode_q_adaptive(
    reader: &mut BitReader<'_>,
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    decode_cascade_q_fn: &dyn Fn(&mut BitReader<'_>, &[bool], u32) -> Result<Vec<i64>, LpcodecError>,
) -> Result<Vec<i64>, LpcodecError> {
    decode_q_adaptive_scaled(
        reader,
        u_q8_perm,
        fg_valid,
        eff_shape,
        None,
        decode_cascade_q_fn,
    )
}

/// Choose optional background raw value for lossy sub-chunks:
/// - dominant (`> 50%`) constant value (such as `28.1%`–`80%` exact `0` background in `silesia_mr_3d`,
///   `goes18_abi_rrqpe_3d`, or masked borders), OR
/// - exact `+0.0` / `0` when `preserve_zero_in_lossy` is enabled (or exact `0` accounts for `>= 10%`
///   of valid pixels on rail-clipped non-negative sub-chunks, eliminating dither chatter on zero backgrounds!).
fn select_lossy_background(
    raw_perm: &[u64],
    nodata_valid: &[bool],
    dtype: Dtype,
    dominant_bg_enabled: bool,
    preserve_zero_in_lossy: bool,
    has_active_dither: bool,
) -> Option<u64> {
    let mut n_valid = 0usize;
    let mut n_zero = 0usize;
    let mut has_neg = false;
    let w = dtype.bit_width();
    let sign_bit = 1u64 << (w - 1);

    for (&r, &ok) in raw_perm.iter().zip(nodata_valid.iter()) {
        if !ok {
            continue;
        }
        n_valid += 1;
        let rc = r & dtype.width_mask();
        if dtype.is_float() {
            if (rc & (sign_bit - 1)) == 0 {
                n_zero += 1;
            } else if (rc & sign_bit) != 0 {
                has_neg = true;
            }
        } else {
            if rc == 0 {
                n_zero += 1;
            } else if !dtype.is_unsigned_int() && int_raw_to_signed(dtype, rc) < 0 {
                has_neg = true;
            }
        }
    }
    if n_valid == 0 {
        return None;
    }
    if preserve_zero_in_lossy && n_zero > 0 && n_zero < n_valid {
        return Some(0);
    }
    // On dithered floats without `preserve_zero_in_lossy`, avoid sub-50% `Some(0)` background
    // bypassing so exact `reencode_preserving_dither` holds across arbitrary sub-chunk shapes;
    // on non-negative integer arrays (e.g. `uint16` dry rainfall or `int16` sea-ice shelves),
    // retain dominant background / rail-zero masking.
    if dominant_bg_enabled
        && !(has_active_dither && dtype.is_float())
        && !has_neg
        && n_zero >= 16
        && n_zero * 12 >= n_valid
        && n_zero < n_valid
    {
        return Some(0);
    }
    if dominant_bg_enabled && !(has_active_dither && dtype.is_float()) {
        // Boyer-Moore >50% majority check for arbitrary non-zero plateau constant.
        let mut cand = 0u64;
        let mut vote = 0usize;
        for (&r, &ok) in raw_perm.iter().zip(nodata_valid.iter()) {
            if !ok {
                continue;
            }
            let rc = r & dtype.width_mask();
            if vote == 0 {
                cand = rc;
                vote = 1;
            } else if rc == cand {
                vote += 1;
            } else {
                vote -= 1;
            }
        }
        if vote > 0 && n_valid >= 32 {
            let cnt = raw_perm
                .iter()
                .zip(nodata_valid.iter())
                .filter(|&(&r, &ok)| ok && (r & dtype.width_mask()) == cand)
                .count();
            if cnt * 2 > n_valid && cnt < n_valid {
                return Some(cand);
            }
        }
    }
    None
}

/// Try encoding a sub-chunk in lossy mode (after `SC_MODE_LP` + `is_lossy_subchunk = 1`).
/// Returns `Some(writer)` if lossy quantization actively applies, or `None` to fall back to lossless LP
/// (e.g., when `step == 1` across the entire integer sub-chunk or `keepbits >= mantissa_bits`).
#[allow(clippy::too_many_arguments)]
pub fn try_encode_lossy_subchunk(
    raw_perm: &[u64],
    nodata_valid: &[bool],
    nan_payloads: &[u64],
    r64_perm: Option<&[u64]>,
    eff_shape: &[usize],
    dtype: Dtype,
    nodata: NodataValue,
    tol: Tolerance,
    valid_range: ResolvedValidRange,
    elem_max_err_perm: Option<&[f64]>,
    mask_coding: MaskCoding,
    dominant_bg: bool,
    preserve_zero_in_lossy: bool,
    enable_dither_cond: bool,
    effort: Effort,
    encode_cascade_q_fn: &dyn Fn(&mut BitWriter, &[i64], &[bool], u32),
) -> Option<BitWriter> {
    let n = raw_perm.len();
    let num_valid = nodata_valid.iter().filter(|&&v| v).count();
    if num_valid == 0 {
        return None;
    }
    let has_nodata = num_valid < n;

    // 1. Float Relative / RelativeUnsignedZero: when undithered (`r64_perm.is_none()`), let
    //    `encode_one_subchunk` run the full `TotalOrderTzSqueeze + E_min squeeze + AdaptiveSignMagFast`
    //    pipeline directly on pre-bitrounded `raw_perm`!
    if dtype.is_float()
        && elem_max_err_perm.is_none()
        && let Tolerance::Relative { keepbits } | Tolerance::RelativeUnsignedZero { keepbits } = tol
    {
        let m = dtype.mantissa_bits();
        if keepbits >= m || r64_perm.is_none() {
            return None;
        }
        let unsigned_zero = matches!(tol, Tolerance::RelativeUnsignedZero { .. });
        let use_rel_dither = true;
        let mut wire_raw = vec![0u64; n];
        for i in 0..n {
            if !nodata_valid[i] {
                wire_raw[i] = raw_perm[i];
            } else if let Some(r64s) = r64_perm {
                wire_raw[i] =
                    quantize_float_rel_dither(dtype, nodata, raw_perm[i], keepbits, unsigned_zero, r64s[i]);
            } else {
                let r0 = if unsigned_zero {
                    canonicalize_float_zero_raw(dtype, raw_perm[i])
                } else {
                    raw_perm[i] & dtype.width_mask()
                };
                wire_raw[i] = bitround_raw(dtype, r0, keepbits);
            }
        }

        // Map `TotalOrder` stripped by `(m - keepbits)` trailing zero bits!
        let drop = m - keepbits;
        let q_width = dtype.bit_width() - drop;
        let mag_mask = (1u64 << (dtype.bit_width() - 1)) - 1;
        let bg_cand = select_lossy_background(
            &wire_raw,
            nodata_valid,
            dtype,
            dominant_bg,
            preserve_zero_in_lossy,
            use_rel_dither,
        );
        let encode_rel_with_bg = |bg_opt: Option<u64>| -> BitWriter {
            let fg_non_bg: Vec<bool> = (0..n)
                .map(|i| nodata_valid[i] && bg_opt != Some(wire_raw[i] & dtype.width_mask()))
                .collect();
            let mut q_perm = vec![0i64; n];
            for i in 0..n {
                if fg_non_bg[i] {
                    let rw = wire_raw[i];
                    let sign = (rw >> (dtype.bit_width() - 1)) & 1;
                    let mag_s = (rw & mag_mask) >> drop;
                    q_perm[i] = if sign == 0 {
                        mag_s as i64
                    } else {
                        !(mag_s as i64)
                    };
                }
            }
            let mut w = BitWriter::new();
            w.write_bits(LOSSY_KIND_FLOAT_REL, 3);
            w.write_bits(keepbits as u64, 6);
            w.write_bit(use_rel_dither);
            write_lossy_masks_and_pt(
                &mut w,
                nodata_valid,
                has_nodata,
                nan_payloads,
                bg_opt,
                &fg_non_bg,
                &vec![false; n],
                &[],
                eff_shape,
                dtype,
                nodata,
                mask_coding,
            );
            encode_cascade_q_fn(&mut w, &q_perm, &fg_non_bg, q_width);
            w
        };

        let mut best_w = encode_rel_with_bg(None);
        if let Some(bg) = bg_cand {
            let wb = encode_rel_with_bg(Some(bg));
            if wb.bit_len() < best_w.bit_len() || preserve_zero_in_lossy {
                best_w = wb;
            }
        }
        return Some(best_w);
    }

    // 2. Float Read+Shot-Noise Companding (`Tolerance::AbsAndRel { max_abs_error, keepbits }`):
    //    Pointwise `max_e[i] = max(max_abs_error, 2^{-(keepbits + 1)} * |x_i|)` (`0` sideband bits, `0` seams!).
    if dtype.is_float()
        && elem_max_err_perm.is_none()
        && let Tolerance::AbsAndRel {
            max_abs_error,
            keepbits,
        } = tol
    {
        let m = dtype.mantissa_bits();
        let rel_factor = if keepbits >= m {
            0.0
        } else {
            2.0_f64.powi(-((keepbits as i32) + 1))
        };
        // Pre-compute reconstructed dithered/bitrounded words for bright shot-noise tail pixels (`rel_err * |x| > 2 * max_abs_error`).
        let mut companded_recon = raw_perm.to_vec();
        let mut need_abs = false;
        let drop_rel = m.saturating_sub(keepbits);
        for i in 0..n {
            if !nodata_valid[i] || !raw_float_is_finite(dtype, raw_perm[i]) {
                continue;
            }
            let r0 = raw_perm[i] & dtype.width_mask();
            let x = raw_float_to_f64(dtype, r0);
            if rel_factor * x.abs() >= max_abs_error && keepbits < m {
                let rh = if let Some(r64s) = r64_perm {
                    let w_cand = quantize_float_rel_dither(dtype, nodata, r0, keepbits, false, r64s[i]);
                    let d_hat = clamp_raw_to_valid_range(
                        dtype,
                        float_rel_dither_recon(dtype, nodata, w_cand, drop_rel, r64s[i]),
                        valid_range,
                    );
                    if float_abs_elem_within_bound(dtype, r0, d_hat, rel_factor * x.abs()) {
                        d_hat
                    } else {
                        clamp_raw_to_valid_range(dtype, bitround_raw(dtype, r0, keepbits), valid_range)
                    }
                } else {
                    clamp_raw_to_valid_range(dtype, bitround_raw(dtype, r0, keepbits), valid_range)
                };
                companded_recon[i] = rh;
            } else if max_abs_error > 0.0 {
                need_abs = true;
            }
        }
        if !need_abs && keepbits < m {
            return try_encode_lossy_subchunk(
                raw_perm,
                nodata_valid,
                nan_payloads,
                r64_perm,
                eff_shape,
                dtype,
                nodata,
                Tolerance::Relative { keepbits },
                valid_range,
                None,
                mask_coding,
                dominant_bg,
                preserve_zero_in_lossy,
                enable_dither_cond,
                effort,
                encode_cascade_q_fn,
            );
        }
        if let Some((scale_sub_bits, b_bits, step)) = select_float_dither_scale(dtype, max_abs_error)
        {
            let mut is_shot_tail = vec![false; n];
            let mut shot_words = Vec::new();
            let mut q_perm = vec![0i64; n];
            let mut u_q8_perm = vec![0i64; n];
            let two_b_f64 = (1u64 << b_bits) as f64;
            for i in 0..n {
                if !nodata_valid[i] {
                    continue;
                }
                let r0 = raw_perm[i] & dtype.width_mask();
                if !raw_float_is_finite(dtype, r0) {
                    is_shot_tail[i] = true;
                    shot_words.push(r0);
                    continue;
                }
                let x = raw_float_to_f64(dtype, r0);
                let bound_i = max_abs_error.max(rel_factor * x.abs());
                if rel_factor * x.abs() > 2.0 * max_abs_error && keepbits < m {
                    is_shot_tail[i] = true;
                    shot_words.push(companded_recon[i] & dtype.width_mask());
                    continue;
                }
                let r64 = r64_perm.map_or(1u64 << (b_bits - 1), |a| a[i]);
                let u_odd = if r64_perm.is_some() {
                    dither_dyadic_odd(r64, b_bits)
                } else {
                    0
                };
                let q0 = (x / step + (u_odd as f64) / (2.0 * two_b_f64)).round() as i64;
                let ok_q = choose_float_lattice_q(dtype, r0, x, q0, bound_i, valid_range, |cq| {
                    if r64_perm.is_some() {
                        float_abs_dither_recon(dtype, cq, scale_sub_bits, b_bits, r64)
                    } else {
                        soft_ieee_mul_i64(cq << (b_bits + 1), scale_sub_bits, dtype)
                    }
                });
                if let Some(cq) = ok_q {
                    q_perm[i] = cq;
                    u_q8_perm[i] = (u_odd * 128) >> b_bits;
                } else {
                    is_shot_tail[i] = true;
                    shot_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                }
            }
            let fg_valid: Vec<bool> = (0..n)
                .map(|i| nodata_valid[i] && !is_shot_tail[i])
                .collect();
            let mut w = BitWriter::new();
            w.write_bits(LOSSY_KIND_FLOAT_SHOT_COMPAND, 3);
            w.write_bits(scale_sub_bits, dtype.bit_width());
            w.write_bits((b_bits - 1) as u64, 4);
            w.write_bit(r64_perm.is_some());
            write_lossy_masks_and_pt(
                &mut w,
                nodata_valid,
                has_nodata,
                nan_payloads,
                None,
                nodata_valid,
                &is_shot_tail,
                &shot_words,
                eff_shape,
                dtype,
                nodata,
                mask_coding,
            );
            encode_q_adaptive(
                &mut w,
                &q_perm,
                &u_q8_perm,
                &fg_valid,
                eff_shape,
                mask_coding,
                enable_dither_cond,
                r64_perm.is_some(),
                effort,
                encode_cascade_q_fn,
            );
            return Some(w);
        }
    }

    // 3. Per-Slice / Per-Band / Per-Epoch Heterogeneous Step Map (`goes18_abi_radm_4d`, `tessera_v2`, `itslive_glacier_vel_3d`)!
    let mut perslice_cand: Option<BitWriter> = None;
    if let Some(errs) = elem_max_err_perm
        && let Some((band_ax, slice_errs, is_exact_perslice)) =
            detect_per_slice_max_errors(errs, nodata_valid, eff_shape)
    {
        let c_len = eff_shape[band_ax];
        let mut strides = vec![1usize; eff_shape.len()];
        for a in (0..eff_shape.len().saturating_sub(1)).rev() {
            strides[a] = strides[a + 1] * eff_shape[a + 1];
        }
        let inner = strides[band_ax];

        if !dtype.is_float() {
            let steps: Vec<u64> = slice_errs
                .iter()
                .map(|&e| int_odd_step_for_max_error(e, dtype))
                .collect();
            if steps.iter().any(|&s| s >= 3) {
                let bg_cand = select_lossy_background(
                    raw_perm,
                    nodata_valid,
                    dtype,
                    dominant_bg,
                    preserve_zero_in_lossy,
                    r64_perm.is_some(),
                );
                let build_int_perslice = |bg_opt: Option<u64>| -> BitWriter {
                    let fg_non_bg: Vec<bool> = (0..n)
                        .map(|i| nodata_valid[i] && bg_opt != Some(raw_perm[i] & dtype.width_mask()))
                        .collect();
                    let mut q_perm = vec![0i64; n];
                    let mut u_q8_perm = vec![0i64; n];
                    for i in 0..n {
                        if !fg_non_bg[i] {
                            continue;
                        }
                        let c = (i / inner) % c_len;
                        let st = steps[c];
                        if st <= 1 {
                            q_perm[i] = int_raw_to_signed(dtype, raw_perm[i]);
                        } else {
                            let d = r64_perm.map_or(0, |a| dither_int_mulhi64(a[i], st));
                            q_perm[i] = quantize_int_odd_step(dtype, raw_perm[i], st, d);
                            u_q8_perm[i] = d_to_u_q8(d, st);
                        }
                    }
                    let mut w = BitWriter::new();
                    w.write_bits(LOSSY_KIND_INT_PERSLICE, 3);
                    w.write_bits(band_ax as u64, 4);
                    w.write_bit(r64_perm.is_some());
                    for &st in &steps {
                        let k_half = (st - 1) / 2;
                        write_signed_subexp(&mut w, k_half as i64, 2, 64);
                    }
                    write_lossy_masks_and_pt(
                        &mut w,
                        nodata_valid,
                        has_nodata,
                        nan_payloads,
                        bg_opt,
                        &fg_non_bg,
                        &vec![false; n],
                        &[],
                        eff_shape,
                        dtype,
                        nodata,
                        mask_coding,
                    );
                    encode_q_adaptive(
                        &mut w,
                        &q_perm,
                        &u_q8_perm,
                        &fg_non_bg,
                        eff_shape,
                        mask_coding,
                        enable_dither_cond,
                        r64_perm.is_some(),
                        effort,
                        encode_cascade_q_fn,
                    );
                    w
                };
                let mut best_w = build_int_perslice(None);
                if let Some(bg) = bg_cand {
                    let wb = build_int_perslice(Some(bg));
                    if wb.bit_len() < best_w.bit_len() || preserve_zero_in_lossy {
                        best_w = wb;
                    }
                }
                if is_exact_perslice {
                    return Some(best_w);
                }
                perslice_cand = Some(best_w);
            } else if is_exact_perslice {
                return None;
            }
        } else {
            let scales: Vec<Option<(u64, u32, f64)>> = slice_errs
                .iter()
                .map(|&e| select_float_dither_scale(dtype, e))
                .collect();
            if scales.iter().any(|s| s.is_some()) {
                let bg_cand = select_lossy_background(
                    raw_perm,
                    nodata_valid,
                    dtype,
                    dominant_bg,
                    preserve_zero_in_lossy,
                    r64_perm.is_some(),
                );
                let build_flt_perslice = |bg_opt: Option<u64>| -> BitWriter {
                    let fg_non_bg: Vec<bool> = (0..n)
                        .map(|i| nodata_valid[i] && bg_opt != Some(raw_perm[i] & dtype.width_mask()))
                        .collect();
                    let mut q_perm = vec![0i64; n];
                    let mut u_q8_perm = vec![0i64; n];
                    let mut outlier_mask = vec![false; n];
                    let mut pt_words = Vec::new();
                    for i in 0..n {
                        if !fg_non_bg[i] {
                            continue;
                        }
                        let c = (i / inner) % c_len;
                        let r0 = raw_perm[i] & dtype.width_mask();
                        let Some((sbits, b_bits, step)) = scales[c] else {
                            outlier_mask[i] = true;
                            pt_words.push(r0);
                            continue;
                        };
                        if !raw_float_is_finite(dtype, r0) {
                            outlier_mask[i] = true;
                            pt_words.push(r0);
                            continue;
                        }
                        let x = raw_float_to_f64(dtype, r0);
                        let r64 = r64_perm.map_or(1u64 << (b_bits - 1), |a| a[i]);
                        let u_odd = if r64_perm.is_some() {
                            dither_dyadic_odd(r64, b_bits)
                        } else {
                            0
                        };
                        let two_b = (1u64 << b_bits) as f64;
                        let qf = (x / step + (u_odd as f64) / (2.0 * two_b)).round();
                        if !qf.is_finite() || qf.abs() > (MAX_FLOAT_ABS_Q - 2) as f64 {
                            outlier_mask[i] = true;
                            pt_words.push(r0);
                            continue;
                        }
                        let q0 = qf as i64;
                        let chosen = choose_float_lattice_q(
                            dtype,
                            r0,
                            x,
                            q0,
                            slice_errs[c],
                            valid_range,
                            |cq| {
                                if r64_perm.is_some() {
                                    float_abs_dither_recon(dtype, cq, sbits, b_bits, r64)
                                } else {
                                    soft_ieee_mul_i64(cq << (b_bits + 1), sbits, dtype)
                                }
                            },
                        );
                        if let Some(cq) = chosen {
                            q_perm[i] = cq;
                            u_q8_perm[i] = (u_odd * 128) >> b_bits;
                        } else {
                            outlier_mask[i] = true;
                            pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                        }
                    }
                    let fg_valid: Vec<bool> = (0..n)
                        .map(|i| fg_non_bg[i] && !outlier_mask[i])
                        .collect();
                    let mut w = BitWriter::new();
                    w.write_bits(LOSSY_KIND_FLOAT_ABS_PERSLICE, 3);
                    w.write_bits(band_ax as u64, 4);
                    w.write_bit(r64_perm.is_some());
                    for sc in &scales {
                        match *sc {
                            None => w.write_bit(false),
                            Some((sbits, b_bits, _)) => {
                                w.write_bit(true);
                                w.write_bits(sbits, dtype.bit_width());
                                w.write_bits((b_bits - 1) as u64, 4);
                            }
                        }
                    }
                    write_lossy_masks_and_pt(
                        &mut w,
                        nodata_valid,
                        has_nodata,
                        nan_payloads,
                        bg_opt,
                        &fg_non_bg,
                        &outlier_mask,
                        &pt_words,
                        eff_shape,
                        dtype,
                        nodata,
                        mask_coding,
                    );
                    encode_q_adaptive(
                        &mut w,
                        &q_perm,
                        &u_q8_perm,
                        &fg_valid,
                        eff_shape,
                        mask_coding,
                        enable_dither_cond,
                        r64_perm.is_some(),
                        effort,
                        encode_cascade_q_fn,
                    );
                    w
                };
                let mut best_w = build_flt_perslice(None);
                if let Some(bg) = bg_cand {
                    let wb = build_flt_perslice(Some(bg));
                    if wb.bit_len() < best_w.bit_len() || preserve_zero_in_lossy {
                        best_w = wb;
                    }
                }
                if is_exact_perslice {
                    return Some(best_w);
                }
                perslice_cand = Some(best_w);
            }
        }
    }

    // 4. Uniform Sub-Chunk Step + Outlier Escape (`IntAbs` & `FloatAbs`).
    let err_cands =
        candidate_uniform_errors(raw_perm, nodata_valid, dtype, tol, elem_max_err_perm, effort);
    if err_cands.is_empty() {
        return perslice_cand;
    }
    let bg_cand = select_lossy_background(
        raw_perm,
        nodata_valid,
        dtype,
        dominant_bg,
        preserve_zero_in_lossy,
        r64_perm.is_some(),
    );

    if !dtype.is_float() {
        let mut best_opt: Option<BitWriter> = perslice_cand;
        for &cand_e in &err_cands {
            let step = int_odd_step_for_max_error(cand_e, dtype);
            if step < 3 {
                continue;
            }
            for bg_opt in [None, bg_cand] {
                if bg_opt.is_none() && preserve_zero_in_lossy && bg_cand.is_some() {
                    continue;
                }
                let fg_non_bg: Vec<bool> = (0..n)
                    .map(|i| nodata_valid[i] && bg_opt != Some(raw_perm[i] & dtype.width_mask()))
                    .collect();
                let mut q_perm = vec![0i64; n];
                let mut u_q8_perm = vec![0i64; n];
                let mut outlier_mask = vec![false; n];
                let mut pt_words = Vec::new();

                for i in 0..n {
                    if !fg_non_bg[i] {
                        continue;
                    }
                    let r0 = raw_perm[i] & dtype.width_mask();
                    let elem_e = elem_max_err_perm.map_or(cand_e, |m| m[i]);
                    if !elem_e.is_finite() || elem_e < 1.0 {
                        outlier_mask[i] = true;
                        pt_words.push(r0);
                        continue;
                    }
                    let d = r64_perm.map_or(0, |a| dither_int_mulhi64(a[i], step));
                    let qi = quantize_int_odd_step(dtype, r0, step, d);
                    let r_hat = clamp_raw_to_valid_range(
                        dtype,
                        int_dither_recon(dtype, qi, step, d),
                        valid_range,
                    );
                    let err_abs = if dtype.is_unsigned_int() {
                        r_hat.abs_diff(r0) as f64
                    } else {
                        (int_raw_to_signed(dtype, r_hat) as i128
                            - int_raw_to_signed(dtype, r0) as i128)
                            .abs() as f64
                    };
                    if err_abs <= elem_e {
                        q_perm[i] = qi;
                        u_q8_perm[i] = d_to_u_q8(d, step);
                    } else {
                        outlier_mask[i] = true;
                        pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                    }
                }
                let fg_valid: Vec<bool> = (0..n)
                    .map(|i| fg_non_bg[i] && !outlier_mask[i])
                    .collect();
                let mut w = BitWriter::new();
                w.write_bits(LOSSY_KIND_INT_UNIFORM, 3);
                let k_half = (step - 1) / 2;
                write_signed_subexp(&mut w, k_half as i64, 2, 64);
                w.write_bit(r64_perm.is_some());
                write_lossy_masks_and_pt(
                    &mut w,
                    nodata_valid,
                    has_nodata,
                    nan_payloads,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    eff_shape,
                    dtype,
                    nodata,
                    mask_coding,
                );
                encode_q_adaptive(
                    &mut w,
                    &q_perm,
                    &u_q8_perm,
                    &fg_valid,
                    eff_shape,
                    mask_coding,
                    enable_dither_cond,
                    r64_perm.is_some(),
                    effort,
                    encode_cascade_q_fn,
                );
                if best_opt.as_ref().is_none_or(|b| w.bit_len() < b.bit_len()) {
                    best_opt = Some(w);
                }
                if bg_cand.is_none() {
                    break;
                }
            }
        }

        // Track A: `64`-element integer micro-block dyadic odd-step scaling (`LOSSY_KIND_INT_MICROBLOCK`),
        // seamlessly mixing `step = 1` lossless blocks (`sb = 0`) and `2 * (base_half << (sb - 1)) + 1` lossy blocks!
        if let Some(errs) = elem_max_err_perm
            && n >= 2 * MICROBLOCK_LEN
            && dtype.bit_width() <= 48
        {
            let mut pos_halves: Vec<u64> = errs
                .iter()
                .zip(nodata_valid.iter())
                .filter_map(|(&e, &ok)| {
                    if ok && e.is_finite() && e >= 1.0 {
                        Some((e.floor() as u64).min(dtype.width_mask() / 2))
                    } else {
                        None
                    }
                })
                .collect();
            if !pos_halves.is_empty() {
                pos_halves.sort_unstable();
                let has_sub1 = errs
                    .iter()
                    .zip(nodata_valid.iter())
                    .any(|(&e, &ok)| ok && (!e.is_finite() || e < 1.0));
                let base_half = if has_sub1 {
                    pos_halves[0].max(1)
                } else {
                    pos_halves[pos_halves.len() / 100].max(1)
                };
                let num_blocks = n.div_ceil(MICROBLOCK_LEN);
                let mut shifts = Vec::with_capacity(num_blocks);
                let mut prev_s = 0u8;
                let max_half_dom = (dtype.width_mask() / 2).max(1);
                let mut blk_es = Vec::with_capacity(MICROBLOCK_LEN);
                for b in 0..num_blocks {
                    let i0 = b * MICROBLOCK_LEN;
                    let i1 = (i0 + MICROBLOCK_LEN).min(n);
                    blk_es.clear();
                    for i in i0..i1 {
                        if nodata_valid[i] {
                            let e = errs[i];
                            blk_es.push(if e.is_finite() && e > 0.0 { e } else { 0.0 });
                        }
                    }
                    if blk_es.is_empty() {
                        shifts.push(prev_s);
                        continue;
                    }
                    blk_es.sort_by(|a, b| a.total_cmp(b));
                    let blk_e = if blk_es.len() >= 16 && blk_es[1] >= 2.0 * blk_es[0].max(0.5) {
                        blk_es[1]
                    } else {
                        blk_es[0]
                    };
                    let sb = if blk_e < (base_half as f64) {
                        0u8
                    } else {
                        let mut best_sb = 1u8;
                        for cand_sb in 2..=15u8 {
                            if let Some(hb) = base_half.checked_shl((cand_sb - 1) as u32)
                                && hb <= max_half_dom
                                && (hb as f64) <= blk_e
                            {
                                best_sb = cand_sb;
                            } else {
                                break;
                            }
                        }
                        best_sb
                    };
                    prev_s = sb;
                    shifts.push(sb);
                }

                if shifts.iter().any(|&s| s > 0) && shifts.iter().any(|&s| s != shifts[0]) {
                    let block_steps: Vec<u64> = shifts
                        .iter()
                        .map(|&s| int_microblock_step(dtype, base_half, s).unwrap_or(1))
                        .collect();
                    let fg_non_bg: Vec<bool> = nodata_valid.to_vec();
                    let mut q_perm = vec![0i64; n];
                    let mut d_vec = vec![0i64; n];
                    let mut u_q8_perm = vec![0i64; n];
                    let mut outlier_mask = vec![false; n];
                    let mut pt_words = Vec::new();
                    for i in 0..n {
                        if !fg_non_bg[i] {
                            continue;
                        }
                        let r0 = raw_perm[i] & dtype.width_mask();
                        let elem_e = errs[i];
                        let st = block_steps[i >> 6];
                        if !elem_e.is_finite() || (st > 1 && elem_e < 1.0) {
                            outlier_mask[i] = true;
                            pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                            continue;
                        }
                        if st <= 1 {
                            q_perm[i] = int_raw_to_signed(dtype, r0);
                        } else {
                            let d = r64_perm.map_or(0, |a| dither_int_mulhi64(a[i], st));
                            let qi = quantize_int_odd_step(dtype, r0, st, d);
                            let r_hat = clamp_raw_to_valid_range(
                                dtype,
                                int_dither_recon(dtype, qi, st, d),
                                valid_range,
                            );
                            let err_abs = if dtype.is_unsigned_int() {
                                r_hat.abs_diff(r0) as f64
                            } else {
                                (int_raw_to_signed(dtype, r_hat) as i128
                                    - int_raw_to_signed(dtype, r0) as i128)
                                    .abs() as f64
                            };
                            if err_abs <= elem_e {
                                q_perm[i] = qi;
                                d_vec[i] = d;
                                u_q8_perm[i] = d_to_u_q8(d, st);
                            } else {
                                outlier_mask[i] = true;
                                pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                            }
                        }
                    }
                    let fg_valid: Vec<bool> = (0..n)
                        .map(|i| fg_non_bg[i] && !outlier_mask[i])
                        .collect();
                    let mut w_mb = BitWriter::new();
                    w_mb.write_bits(LOSSY_KIND_INT_MICROBLOCK, 3);
                    write_unsigned_subexp(&mut w_mb, base_half - 1, 2, 48);
                    w_mb.write_bit(r64_perm.is_some());
                    write_microblock_shifts(&mut w_mb, &shifts);
                    write_lossy_masks_and_pt(
                        &mut w_mb,
                        nodata_valid,
                        has_nodata,
                        nan_payloads,
                        None,
                        &fg_non_bg,
                        &outlier_mask,
                        &pt_words,
                        eff_shape,
                        dtype,
                        nodata,
                        mask_coding,
                    );
                    encode_q_adaptive_scaled(
                        &mut w_mb,
                        &q_perm,
                        &u_q8_perm,
                        &fg_valid,
                        eff_shape,
                        mask_coding,
                        enable_dither_cond,
                        r64_perm.is_some(),
                        effort,
                        Some((&shifts, Some((dtype, &block_steps, &d_vec)))),
                        encode_cascade_q_fn,
                    );
                    if best_opt.as_ref().is_none_or(|b| w_mb.bit_len() < b.bit_len()) {
                        best_opt = Some(w_mb);
                    }
                }
            }
        }
        best_opt
    } else {
        let mut best_opt: Option<BitWriter> = perslice_cand;
        for &cand_e in &err_cands {
            let Some((scale_sub_bits, b_bits, step)) = select_float_dither_scale(dtype, cand_e)
            else {
                continue;
            };
            let two_b_f64 = (1u64 << b_bits) as f64;
            for bg_opt in [None, bg_cand] {
                if bg_opt.is_none() && preserve_zero_in_lossy && bg_cand.is_some() {
                    continue;
                }
                let fg_non_bg: Vec<bool> = (0..n)
                    .map(|i| nodata_valid[i] && bg_opt != Some(raw_perm[i] & dtype.width_mask()))
                    .collect();
                let mut q_perm = vec![0i64; n];
                let mut u_q8_perm = vec![0i64; n];
                let mut outlier_mask = vec![false; n];
                let mut pt_words = Vec::new();

                for i in 0..n {
                    if !fg_non_bg[i] {
                        continue;
                    }
                    let r0 = raw_perm[i] & dtype.width_mask();
                    let elem_e = elem_max_err_perm.map_or(cand_e, |m| m[i]);
                    if !raw_float_is_finite(dtype, r0) || !elem_e.is_finite() || elem_e <= 0.0 {
                        outlier_mask[i] = true;
                        pt_words.push(r0);
                        continue;
                    }
                    let x = raw_float_to_f64(dtype, r0);
                    let r64 = r64_perm.map_or(1u64 << (b_bits - 1), |a| a[i]);
                    let u_odd = if r64_perm.is_some() {
                        dither_dyadic_odd(r64, b_bits)
                    } else {
                        0
                    };
                    let qf = (x / step + (u_odd as f64) / (2.0 * two_b_f64)).round();
                    if !qf.is_finite() || qf.abs() > (MAX_FLOAT_ABS_Q - 2) as f64 {
                        outlier_mask[i] = true;
                        pt_words.push(r0);
                        continue;
                    }
                    let q0 = qf as i64;
                    let chosen = choose_float_lattice_q(
                        dtype,
                        r0,
                        x,
                        q0,
                        elem_e,
                        valid_range,
                        |cq| {
                            if r64_perm.is_some() {
                                float_abs_dither_recon(dtype, cq, scale_sub_bits, b_bits, r64)
                            } else {
                                soft_ieee_mul_i64(cq << (b_bits + 1), scale_sub_bits, dtype)
                            }
                        },
                    );
                    if let Some(cq) = chosen {
                        q_perm[i] = cq;
                        u_q8_perm[i] = (u_odd * 128) >> b_bits;
                    } else {
                        outlier_mask[i] = true;
                        pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                    }
                }
                let fg_valid: Vec<bool> = (0..n)
                    .map(|i| fg_non_bg[i] && !outlier_mask[i])
                    .collect();
                let mut w = BitWriter::new();
                w.write_bits(LOSSY_KIND_FLOAT_ABS_UNIFORM, 3);
                w.write_bits(scale_sub_bits, dtype.bit_width());
                w.write_bits((b_bits - 1) as u64, 4);
                w.write_bit(r64_perm.is_some());
                write_lossy_masks_and_pt(
                    &mut w,
                    nodata_valid,
                    has_nodata,
                    nan_payloads,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    eff_shape,
                    dtype,
                    nodata,
                    mask_coding,
                );
                encode_q_adaptive(
                    &mut w,
                    &q_perm,
                    &u_q8_perm,
                    &fg_valid,
                    eff_shape,
                    mask_coding,
                    enable_dither_cond,
                    r64_perm.is_some(),
                    effort,
                    encode_cascade_q_fn,
                );
                if best_opt.as_ref().is_none_or(|b| w.bit_len() < b.bit_len()) {
                    best_opt = Some(w);
                }
                if bg_cand.is_none() {
                    break;
                }
            }
        }

        // Track A: `64`-element float half-octave micro-block step scaling (`LOSSY_KIND_FLOAT_ABS_MICROBLOCK`),
        // stepping in `~√2` (`0.5`-bit) increments via `(base_sbits, odd_sbits)` + `(sb >> 1) << mantissa_bits`!
        if let Some(errs) = elem_max_err_perm
            && n >= 2 * MICROBLOCK_LEN
            && let Some(&min_cand_e) = err_cands.first()
            && let Some((mut base_sbits, b_bits, mut base_step)) =
                select_float_dither_scale(dtype, min_cand_e)
        {
            let m = dtype.mantissa_bits();
            let exp_mask = (1u64 << dtype.exp_bits()) - 1;
            let denom = (1u64 << (b_bits + 1)) as f64;
            let build_odd_from_base = |bs_step: f64| -> Option<(u64, f64)> {
                let target_odd_sub = (bs_step * (181.0 / 128.0)) / denom;
                let mut os = crate::dtype::f64_to_raw_float_rne(dtype, target_odd_sub) & dtype.width_mask();
                let oe = (os >> m) & exp_mask;
                if oe == 0 || oe >= exp_mask {
                    return None;
                }
                if raw_float_to_f64(dtype, os) * denom > bs_step * (181.0 / 128.0) {
                    os -= 1;
                    let oe2 = (os >> m) & exp_mask;
                    if oe2 == 0 || oe2 >= exp_mask {
                        return None;
                    }
                }
                let ostep = raw_float_to_f64(dtype, os) * denom;
                if ostep > bs_step {
                    Some((os, ostep))
                } else {
                    None
                }
            };

            if let Some((mut odd_sbits, mut odd_step)) = build_odd_from_base(base_step) {
                let base_exp = (base_sbits >> m) & exp_mask;
                let odd_exp = (odd_sbits >> m) & exp_mask;
                let max_oct = exp_mask
                    .saturating_sub(2)
                    .saturating_sub(base_exp.max(odd_exp))
                    .min(7) as u8;
                let max_sb = (2 * max_oct + 1).min(15);
                if max_sb >= 1 {
                    let step_for_sb = |sb: u8, b_st: f64, o_st: f64| -> f64 {
                        let k = (sb >> 1) as u32;
                        let st0 = if (sb & 1) == 0 { b_st } else { o_st };
                        st0 * ((1u64 << k) as f64)
                    };
                    let num_blocks = n.div_ceil(MICROBLOCK_LEN);
                    let mut shifts = Vec::with_capacity(num_blocks);
                    let mut prev_s = 0u8;
                    let mut blk_es = Vec::with_capacity(MICROBLOCK_LEN);
                    for b in 0..num_blocks {
                        let i0 = b * MICROBLOCK_LEN;
                        let i1 = (i0 + MICROBLOCK_LEN).min(n);
                        blk_es.clear();
                        for i in i0..i1 {
                            if nodata_valid[i]
                                && raw_float_is_finite(dtype, raw_perm[i])
                                && errs[i].is_finite()
                                && errs[i] > 0.0
                            {
                                blk_es.push(errs[i]);
                            }
                        }
                        if blk_es.is_empty() {
                            shifts.push(prev_s);
                            continue;
                        }
                        blk_es.sort_by(|a, b| a.total_cmp(b));
                        let blk_e = if blk_es.len() >= 16 && blk_es[1] >= 1.5 * blk_es[0] {
                            blk_es[1]
                        } else {
                            blk_es[0]
                        };
                        let mut best_sb = 0u8;
                        for cand_sb in 1..=max_sb {
                            let st = step_for_sb(cand_sb, base_step, odd_step);
                            if st.is_finite() && st <= 2.0 * blk_e {
                                best_sb = cand_sb;
                            } else {
                                break;
                            }
                        }
                        prev_s = best_sb;
                        shifts.push(best_sb);
                    }

                    // Normalize full-octave minimum (`min_sb / 2` octaves) into `base_sbits`/`odd_sbits`:
                    if let Some(&min_sb) = shifts.iter().min() {
                        let oct = min_sb >> 1;
                        if oct > 0 {
                            base_sbits += (oct as u64) << m;
                            odd_sbits += (oct as u64) << m;
                            let fac = (1u64 << oct) as f64;
                            base_step *= fac;
                            odd_step *= fac;
                            for s in &mut shifts {
                                *s -= 2 * oct;
                            }
                        }
                    }

                    if shifts.iter().any(|&s| s != shifts[0]) {
                        let has_odd = shifts.iter().any(|&s| (s & 1) != 0);
                        let two_b_f64 = (1u64 << b_bits) as f64;
                        let fg_non_bg: Vec<bool> = nodata_valid.to_vec();
                        let mut q_perm = vec![0i64; n];
                        let mut u_q8_perm = vec![0i64; n];
                        let mut outlier_mask = vec![false; n];
                        let mut pt_words = Vec::new();

                        for i in 0..n {
                            if !fg_non_bg[i] {
                                continue;
                            }
                            let r0 = raw_perm[i] & dtype.width_mask();
                            let elem_e = errs[i];
                            if !raw_float_is_finite(dtype, r0)
                                || !elem_e.is_finite()
                                || elem_e <= 0.0
                            {
                                outlier_mask[i] = true;
                                pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                                continue;
                            }
                            let sb = shifts[i >> 6];
                            let k = (sb >> 1) as u64;
                            let sbits_b = (if (sb & 1) == 0 { base_sbits } else { odd_sbits }) + (k << m);
                            let step_b = step_for_sb(sb, base_step, odd_step);
                            let x = raw_float_to_f64(dtype, r0);
                            let r64 = r64_perm.map_or(1u64 << (b_bits - 1), |a| a[i]);
                            let u_odd = if r64_perm.is_some() {
                                dither_dyadic_odd(r64, b_bits)
                            } else {
                                0
                            };
                            let qf = (x / step_b + (u_odd as f64) / (2.0 * two_b_f64)).round();
                            if !qf.is_finite() || qf.abs() > (MAX_FLOAT_ABS_Q - 2) as f64 {
                                outlier_mask[i] = true;
                                pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                                continue;
                            }
                            let q0 = qf as i64;
                            let chosen = choose_float_lattice_q(
                                dtype,
                                r0,
                                x,
                                q0,
                                elem_e,
                                valid_range,
                                |cq| {
                                    if r64_perm.is_some() {
                                        float_abs_dither_recon(dtype, cq, sbits_b, b_bits, r64)
                                    } else {
                                        soft_ieee_mul_i64(cq << (b_bits + 1), sbits_b, dtype)
                                    }
                                },
                            );
                            if let Some(cq) = chosen {
                                q_perm[i] = cq;
                                u_q8_perm[i] = (u_odd * 128) >> b_bits;
                            } else {
                                outlier_mask[i] = true;
                                pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                            }
                        }

                        let fg_valid: Vec<bool> = (0..n)
                            .map(|i| fg_non_bg[i] && !outlier_mask[i])
                            .collect();
                        let mut w_mb = BitWriter::new();
                        w_mb.write_bits(LOSSY_KIND_FLOAT_ABS_MICROBLOCK, 3);
                        w_mb.write_bits(base_sbits, dtype.bit_width());
                        w_mb.write_bit(has_odd);
                        if has_odd {
                            w_mb.write_bits(odd_sbits, dtype.bit_width());
                        }
                        w_mb.write_bits((b_bits - 1) as u64, 4);
                        w_mb.write_bit(r64_perm.is_some());
                        write_microblock_shifts(&mut w_mb, &shifts);
                        write_lossy_masks_and_pt(
                            &mut w_mb,
                            nodata_valid,
                            has_nodata,
                            nan_payloads,
                            None,
                            &fg_non_bg,
                            &outlier_mask,
                            &pt_words,
                            eff_shape,
                            dtype,
                            nodata,
                            mask_coding,
                        );
                        encode_q_adaptive_scaled(
                            &mut w_mb,
                            &q_perm,
                            &u_q8_perm,
                            &fg_valid,
                            eff_shape,
                            mask_coding,
                            enable_dither_cond,
                            r64_perm.is_some(),
                            effort,
                            Some((&shifts, None)),
                            encode_cascade_q_fn,
                        );
                        if best_opt.as_ref().is_none_or(|b| w_mb.bit_len() < b.bit_len()) {
                            best_opt = Some(w_mb);
                        }
                    }
                }
            }
        }
        best_opt
    }
}

/// Pure-integer FPU-free decoder for all lossy sub-chunk modes emitted by `try_encode_lossy_subchunk`.
pub fn decode_lossy_subchunk(
    reader: &mut BitReader<'_>,
    n: usize,
    eff_shape: &[usize],
    dtype: Dtype,
    nodata: NodataValue,
    valid_range: ResolvedValidRange,
    r64_perm: Option<&[u64]>,
    decode_cascade_q_fn: &dyn Fn(&mut BitReader<'_>, &[bool], u32) -> Result<Vec<i64>, LpcodecError>,
) -> Result<Vec<u64>, LpcodecError> {
    let kind = reader.read_bits(3)?;
    match kind {
        LOSSY_KIND_FLOAT_REL => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidHeader("float_rel on integer dtype"));
            }
            let keepbits = reader.read_bits(6)? as u32;
            let m = dtype.mantissa_bits();
            if keepbits >= m {
                return Err(LpcodecError::InvalidHeader("float_rel keepbits >= m"));
            }
            let use_rel_dither = reader.read_bit()?;
            let (nodata_valid, all_canon, nan_payloads, bg_raw, fg_non_bg, outlier_mask, pt_words) =
                read_lossy_masks_and_pt(reader, n, eff_shape, dtype, nodata)?;
            let drop = m - keepbits;
            let q_width = dtype.bit_width() - drop;
            let q_perm = decode_cascade_q_fn(reader, &fg_non_bg, q_width)?;
            let mag_mask_s = (1u64 << (q_width - 1)) - 1;
            let sign_shift = dtype.bit_width() - 1;

            assemble_lossy_output(
                n,
                dtype,
                nodata,
                valid_range,
                &nodata_valid,
                all_canon,
                &nan_payloads,
                bg_raw,
                &fg_non_bg,
                &outlier_mask,
                &pt_words,
                |i| {
                    let v = q_perm[i];
                    let wire = if v >= 0 {
                        ((v as u64) & mag_mask_s) << drop
                    } else {
                        (1u64 << sign_shift) | (((!v) as u64 & mag_mask_s) << drop)
                    };
                    if use_rel_dither {
                        let r64 = r64_perm.map_or(0, |a| a[i]);
                        float_rel_dither_recon(dtype, nodata, wire, drop, r64)
                    } else {
                        wire
                    }
                },
            )
        }
        LOSSY_KIND_FLOAT_SHOT_COMPAND => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidHeader("shot_compand on integer dtype"));
            }
            let scale_sub_bits = reader.read_bits(dtype.bit_width())?;
            let b_bits = (reader.read_bits(4)? as u32) + 1;
            let use_dither = reader.read_bit()?;
            let (nodata_valid, all_canon, nan_payloads, bg_raw, fg_non_bg, is_shot_tail, shot_words) =
                read_lossy_masks_and_pt(reader, n, eff_shape, dtype, nodata)?;
            let fg_valid: Vec<bool> = (0..n).map(|i| fg_non_bg[i] && !is_shot_tail[i]).collect();

            let mut u_q8_perm = vec![0i64; n];
            if use_dither {
                let r64s = r64_perm.ok_or(LpcodecError::InvalidHeader(
                    "missing chunk_key for dithered shot_compand subchunk",
                ))?;
                for i in 0..n {
                    if fg_valid[i] {
                        let u_odd = dither_dyadic_odd(r64s[i], b_bits);
                        u_q8_perm[i] = (u_odd * 128) >> b_bits;
                    }
                }
            }
            let q_perm = decode_q_adaptive(
                reader,
                &u_q8_perm,
                &fg_valid,
                eff_shape,
                decode_cascade_q_fn,
            )?;

            assemble_lossy_output(
                n,
                dtype,
                nodata,
                valid_range,
                &nodata_valid,
                all_canon,
                &nan_payloads,
                bg_raw,
                &fg_non_bg,
                &is_shot_tail,
                &shot_words,
                |i| {
                    if use_dither {
                        let r64 = r64_perm.map_or(0, |a| a[i]);
                        float_abs_dither_recon(dtype, q_perm[i], scale_sub_bits, b_bits, r64)
                    } else {
                        soft_ieee_mul_i64(q_perm[i] << (b_bits + 1), scale_sub_bits, dtype)
                    }
                },
            )
        }
        LOSSY_KIND_INT_UNIFORM => {
            if dtype.is_float() {
                return Err(LpcodecError::InvalidHeader("int_uniform on float dtype"));
            }
            let k_half = read_signed_subexp(reader, 2, 64)?;
            if k_half < 1 {
                return Err(LpcodecError::InvalidHeader("invalid int_uniform k_half"));
            }
            let step = ((k_half as u64)
                .checked_mul(2)
                .and_then(|v| v.checked_add(1))
                .ok_or(LpcodecError::InvalidHeader("int_uniform step overflow"))?)
            .min(dtype.width_mask());
            let use_dither = reader.read_bit()?;
            let (nodata_valid, all_canon, nan_payloads, bg_raw, fg_non_bg, outlier_mask, pt_words) =
                read_lossy_masks_and_pt(reader, n, eff_shape, dtype, nodata)?;
            let fg_valid: Vec<bool> = (0..n).map(|i| fg_non_bg[i] && !outlier_mask[i]).collect();

            let mut d_vec = vec![0i64; n];
            let mut u_q8_perm = vec![0i64; n];
            if use_dither {
                let r64s = r64_perm.ok_or(LpcodecError::InvalidHeader(
                    "missing chunk_key for dithered int subchunk",
                ))?;
                for i in 0..n {
                    if fg_valid[i] {
                        let d = dither_int_mulhi64(r64s[i], step);
                        d_vec[i] = d;
                        u_q8_perm[i] = d_to_u_q8(d, step);
                    }
                }
            }
            let q_perm = decode_q_adaptive(
                reader,
                &u_q8_perm,
                &fg_valid,
                eff_shape,
                decode_cascade_q_fn,
            )?;
            assemble_lossy_output(
                n,
                dtype,
                nodata,
                valid_range,
                &nodata_valid,
                all_canon,
                &nan_payloads,
                bg_raw,
                &fg_non_bg,
                &outlier_mask,
                &pt_words,
                |i| int_dither_recon(dtype, q_perm[i], step, d_vec[i]),
            )
        }
        LOSSY_KIND_INT_PERSLICE => {
            if dtype.is_float() {
                return Err(LpcodecError::InvalidHeader("int_perslice on float dtype"));
            }
            let band_ax = reader.read_bits(4)? as usize;
            if band_ax >= eff_shape.len() {
                return Err(LpcodecError::InvalidHeader("int_perslice axis out of range"));
            }
            let c_len = eff_shape[band_ax];
            let use_dither = reader.read_bit()?;
            let mut steps = Vec::with_capacity(c_len);
            for _ in 0..c_len {
                let k_half = read_signed_subexp(reader, 2, 64)?;
                if k_half < 0 {
                    return Err(LpcodecError::InvalidHeader("negative k_half"));
                }
                let st = if k_half == 0 {
                    1
                } else {
                    ((k_half as u64)
                        .checked_mul(2)
                        .and_then(|v| v.checked_add(1))
                        .ok_or(LpcodecError::InvalidHeader("perslice step overflow"))?)
                    .min(dtype.width_mask())
                };
                steps.push(st);
            }
            let mut strides = vec![1usize; eff_shape.len()];
            for a in (0..eff_shape.len().saturating_sub(1)).rev() {
                strides[a] = strides[a + 1] * eff_shape[a + 1];
            }
            let inner = strides[band_ax];

            let (nodata_valid, all_canon, nan_payloads, bg_raw, fg_non_bg, outlier_mask, pt_words) =
                read_lossy_masks_and_pt(reader, n, eff_shape, dtype, nodata)?;
            let fg_valid: Vec<bool> = (0..n).map(|i| fg_non_bg[i] && !outlier_mask[i]).collect();

            let mut d_vec = vec![0i64; n];
            let mut u_q8_perm = vec![0i64; n];
            if use_dither {
                let r64s = r64_perm.ok_or(LpcodecError::InvalidHeader(
                    "missing chunk_key for dithered int_perslice subchunk",
                ))?;
                for i in 0..n {
                    if fg_valid[i] {
                        let st = steps[(i / inner) % c_len];
                        if st >= 3 {
                            let d = dither_int_mulhi64(r64s[i], st);
                            d_vec[i] = d;
                            u_q8_perm[i] = d_to_u_q8(d, st);
                        }
                    }
                }
            }
            let q_perm = decode_q_adaptive(
                reader,
                &u_q8_perm,
                &fg_valid,
                eff_shape,
                decode_cascade_q_fn,
            )?;
            assemble_lossy_output(
                n,
                dtype,
                nodata,
                valid_range,
                &nodata_valid,
                all_canon,
                &nan_payloads,
                bg_raw,
                &fg_non_bg,
                &outlier_mask,
                &pt_words,
                |i| {
                    let st = steps[(i / inner) % c_len];
                    if st <= 1 {
                        int_signed_to_raw(dtype, q_perm[i])
                    } else {
                        int_dither_recon(dtype, q_perm[i], st, d_vec[i])
                    }
                },
            )
        }
        LOSSY_KIND_FLOAT_ABS_UNIFORM => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidHeader("float_abs on integer dtype"));
            }
            let scale_sub_bits = reader.read_bits(dtype.bit_width())?;
            let b_bits = (reader.read_bits(4)? as u32) + 1;
            let use_dither = reader.read_bit()?;
            let (nodata_valid, all_canon, nan_payloads, bg_raw, fg_non_bg, outlier_mask, pt_words) =
                read_lossy_masks_and_pt(reader, n, eff_shape, dtype, nodata)?;
            let fg_valid: Vec<bool> = (0..n).map(|i| fg_non_bg[i] && !outlier_mask[i]).collect();

            let mut u_q8_perm = vec![0i64; n];
            if use_dither {
                let r64s = r64_perm.ok_or(LpcodecError::InvalidHeader(
                    "missing chunk_key for dithered float_abs subchunk",
                ))?;
                for i in 0..n {
                    if fg_valid[i] {
                        let u_odd = dither_dyadic_odd(r64s[i], b_bits);
                        u_q8_perm[i] = (u_odd * 128) >> b_bits;
                    }
                }
            }
            let q_perm = decode_q_adaptive(
                reader,
                &u_q8_perm,
                &fg_valid,
                eff_shape,
                decode_cascade_q_fn,
            )?;
            assemble_lossy_output(
                n,
                dtype,
                nodata,
                valid_range,
                &nodata_valid,
                all_canon,
                &nan_payloads,
                bg_raw,
                &fg_non_bg,
                &outlier_mask,
                &pt_words,
                |i| {
                    if use_dither {
                        let r64 = r64_perm.map_or(0, |a| a[i]);
                        float_abs_dither_recon(dtype, q_perm[i], scale_sub_bits, b_bits, r64)
                    } else {
                        soft_ieee_mul_i64(q_perm[i] << (b_bits + 1), scale_sub_bits, dtype)
                    }
                },
            )
        }
        LOSSY_KIND_FLOAT_ABS_PERSLICE => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidHeader("float_abs_perslice on integer dtype"));
            }
            let band_ax = reader.read_bits(4)? as usize;
            if band_ax >= eff_shape.len() {
                return Err(LpcodecError::InvalidHeader("float_abs_perslice axis out of range"));
            }
            let c_len = eff_shape[band_ax];
            let use_dither = reader.read_bit()?;
            let mut scales: Vec<Option<(u64, u32)>> = Vec::with_capacity(c_len);
            for _ in 0..c_len {
                if reader.read_bit()? {
                    let sb = reader.read_bits(dtype.bit_width())?;
                    let bb = (reader.read_bits(4)? as u32) + 1;
                    scales.push(Some((sb, bb)));
                } else {
                    scales.push(None);
                }
            }
            let mut strides = vec![1usize; eff_shape.len()];
            for a in (0..eff_shape.len().saturating_sub(1)).rev() {
                strides[a] = strides[a + 1] * eff_shape[a + 1];
            }
            let inner = strides[band_ax];

            let (nodata_valid, all_canon, nan_payloads, bg_raw, fg_non_bg, outlier_mask, pt_words) =
                read_lossy_masks_and_pt(reader, n, eff_shape, dtype, nodata)?;
            let fg_valid: Vec<bool> = (0..n).map(|i| fg_non_bg[i] && !outlier_mask[i]).collect();

            let mut u_q8_perm = vec![0i64; n];
            if use_dither {
                let r64s = r64_perm.ok_or(LpcodecError::InvalidHeader(
                    "missing chunk_key for dithered float_abs_perslice subchunk",
                ))?;
                for i in 0..n {
                    if fg_valid[i]
                        && let Some((_, bb)) = scales[(i / inner) % c_len]
                    {
                        let u_odd = dither_dyadic_odd(r64s[i], bb);
                        u_q8_perm[i] = (u_odd * 128) >> bb;
                    }
                }
            }
            let q_perm = decode_q_adaptive(
                reader,
                &u_q8_perm,
                &fg_valid,
                eff_shape,
                decode_cascade_q_fn,
            )?;
            assemble_lossy_output(
                n,
                dtype,
                nodata,
                valid_range,
                &nodata_valid,
                all_canon,
                &nan_payloads,
                bg_raw,
                &fg_non_bg,
                &outlier_mask,
                &pt_words,
                |i| {
                    let Some((sb, bb)) = scales[(i / inner) % c_len] else {
                        return 0;
                    };
                    if use_dither {
                        let r64 = r64_perm.map_or(0, |a| a[i]);
                        float_abs_dither_recon(dtype, q_perm[i], sb, bb, r64)
                    } else {
                        soft_ieee_mul_i64(q_perm[i] << (bb + 1), sb, dtype)
                    }
                },
            )
        }
        LOSSY_KIND_FLOAT_ABS_MICROBLOCK => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidHeader(
                    "float_abs_microblock on integer dtype",
                ));
            }
            let base_sbits = reader.read_bits(dtype.bit_width())? & dtype.width_mask();
            let has_odd = reader.read_bit()?;
            let odd_sbits = if has_odd {
                reader.read_bits(dtype.bit_width())? & dtype.width_mask()
            } else {
                base_sbits
            };
            let b_bits = (reader.read_bits(4)? as u32) + 1;
            let use_dither = reader.read_bit()?;
            let num_blocks = n.div_ceil(MICROBLOCK_LEN);
            let shifts = read_microblock_shifts(reader, num_blocks)?;

            let m = dtype.mantissa_bits();
            let exp_mask = (1u64 << dtype.exp_bits()) - 1;
            let sign_bit = 1u64 << (dtype.bit_width() - 1);
            let base_exp = (base_sbits >> m) & exp_mask;
            let odd_exp = (odd_sbits >> m) & exp_mask;
            if (base_sbits & sign_bit) != 0
                || base_exp == 0
                || base_exp >= exp_mask
                || (odd_sbits & sign_bit) != 0
                || odd_exp == 0
                || odd_exp >= exp_mask
            {
                return Err(LpcodecError::InvalidHeader(
                    "invalid float_abs_microblock base/odd scale",
                ));
            }
            for &sb in &shifts {
                if !has_odd && (sb & 1) != 0 {
                    return Err(LpcodecError::InvalidHeader(
                        "odd microblock shift without odd_sbits",
                    ));
                }
                let e0 = if (sb & 1) == 0 { base_exp } else { odd_exp };
                if e0 + ((sb >> 1) as u64) >= exp_mask {
                    return Err(LpcodecError::InvalidHeader(
                        "float_abs_microblock exponent overflow",
                    ));
                }
            }

            let (nodata_valid, all_canon, nan_payloads, bg_raw, fg_non_bg, outlier_mask, pt_words) =
                read_lossy_masks_and_pt(reader, n, eff_shape, dtype, nodata)?;
            let fg_valid: Vec<bool> = (0..n).map(|i| fg_non_bg[i] && !outlier_mask[i]).collect();

            let mut u_q8_perm = vec![0i64; n];
            if use_dither {
                let r64s = r64_perm.ok_or(LpcodecError::InvalidHeader(
                    "missing chunk_key for dithered float_abs_microblock subchunk",
                ))?;
                for i in 0..n {
                    if fg_valid[i] {
                        let u_odd = dither_dyadic_odd(r64s[i], b_bits);
                        u_q8_perm[i] = (u_odd * 128) >> b_bits;
                    }
                }
            }
            let q_perm = decode_q_adaptive_scaled(
                reader,
                &u_q8_perm,
                &fg_valid,
                eff_shape,
                Some((&shifts, None)),
                decode_cascade_q_fn,
            )?;
            assemble_lossy_output(
                n,
                dtype,
                nodata,
                valid_range,
                &nodata_valid,
                all_canon,
                &nan_payloads,
                bg_raw,
                &fg_non_bg,
                &outlier_mask,
                &pt_words,
                |i| {
                    let sb = shifts[i >> 6];
                    let k = (sb >> 1) as u64;
                    let sbits_b =
                        (if (sb & 1) == 0 { base_sbits } else { odd_sbits }) + (k << m);
                    if use_dither {
                        let r64 = r64_perm.map_or(0, |a| a[i]);
                        float_abs_dither_recon(dtype, q_perm[i], sbits_b, b_bits, r64)
                    } else {
                        soft_ieee_mul_i64(q_perm[i] << (b_bits + 1), sbits_b, dtype)
                    }
                },
            )
        }
        LOSSY_KIND_INT_MICROBLOCK => {
            if dtype.is_float() || dtype.bit_width() > 48 {
                return Err(LpcodecError::InvalidHeader(
                    "int_microblock on invalid dtype",
                ));
            }
            let base_half_m1 = read_unsigned_subexp(reader, 2, 48)?;
            let base_half = base_half_m1
                .checked_add(1)
                .ok_or(LpcodecError::InvalidHeader("int_microblock base_half overflow"))?;
            let use_dither = reader.read_bit()?;
            let num_blocks = n.div_ceil(MICROBLOCK_LEN);
            let shifts = read_microblock_shifts(reader, num_blocks)?;
            let mut block_steps = Vec::with_capacity(num_blocks);
            for &s in &shifts {
                block_steps.push(int_microblock_step(dtype, base_half, s)?);
            }

            let (nodata_valid, all_canon, nan_payloads, bg_raw, fg_non_bg, outlier_mask, pt_words) =
                read_lossy_masks_and_pt(reader, n, eff_shape, dtype, nodata)?;
            let fg_valid: Vec<bool> = (0..n).map(|i| fg_non_bg[i] && !outlier_mask[i]).collect();

            let mut d_vec = vec![0i64; n];
            let mut u_q8_perm = vec![0i64; n];
            if use_dither {
                let r64s = r64_perm.ok_or(LpcodecError::InvalidHeader(
                    "missing chunk_key for dithered int_microblock subchunk",
                ))?;
                for i in 0..n {
                    if fg_valid[i] {
                        let st = block_steps[i >> 6];
                        if st >= 3 {
                            let d = dither_int_mulhi64(r64s[i], st);
                            d_vec[i] = d;
                            u_q8_perm[i] = d_to_u_q8(d, st);
                        }
                    }
                }
            }
            let q_perm = decode_q_adaptive_scaled(
                reader,
                &u_q8_perm,
                &fg_valid,
                eff_shape,
                Some((&shifts, Some((dtype, &block_steps, &d_vec)))),
                decode_cascade_q_fn,
            )?;
            assemble_lossy_output(
                n,
                dtype,
                nodata,
                valid_range,
                &nodata_valid,
                all_canon,
                &nan_payloads,
                bg_raw,
                &fg_non_bg,
                &outlier_mask,
                &pt_words,
                |i| {
                    let st = block_steps[i >> 6];
                    if st <= 1 {
                        int_signed_to_raw(dtype, q_perm[i])
                    } else {
                        int_dither_recon(dtype, q_perm[i], st, d_vec[i])
                    }
                },
            )
        }
        _ => Err(LpcodecError::InvalidHeader("unknown lossy subchunk kind")),
    }
}

/// Extract a sub-chunk's per-element `max_error` values from a broadcastable `f64` little-endian map
/// `(map_le, map_shape)` (`scale` = `1.0` for `max_error_map`, `0.5 * step_over_sigma` for `sigma_map`),
/// permuted into `plan_perm`.
pub fn extract_subchunk_max_err_perm(
    map_le: &[u8],
    map_shape: &[usize],
    scale: f64,
    full_shape: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
    plan_perm: &[usize],
) -> Vec<f64> {
    let ndim = full_shape.len();
    let m_rank = map_shape.len();
    let offset_rank = ndim - m_rank;
    let mut map_strides = vec![1usize; m_rank];
    for a in (0..m_rank.saturating_sub(1)).rev() {
        map_strides[a] = map_strides[a + 1] * map_shape[a + 1];
    }

    let n: usize = sc_shape.iter().product();
    if n == 0 {
        return Vec::new();
    }
    let mut out_orig = Vec::with_capacity(n);
    if ndim == 0 {
        let raw_v = f64::from_le_bytes([
            map_le[0], map_le[1], map_le[2], map_le[3], map_le[4], map_le[5], map_le[6], map_le[7],
        ]);
        out_orig.push(raw_v * scale);
        return out_orig;
    }

    let row_len = sc_shape[ndim - 1];
    let outer_rows = n / row_len;
    let outer_ndim = ndim - 1;
    let last_varies = m_rank > 0 && map_shape[m_rank - 1] > 1;
    let last_orig = origin[ndim - 1];
    let mut coord = [0usize; 16];

    for _ in 0..outer_rows {
        let mut base_m_idx = 0usize;
        for d in 0..outer_ndim {
            if d >= offset_rank {
                let ma = d - offset_rank;
                if map_shape[ma] > 1 {
                    base_m_idx += (origin[d] + coord[d]) * map_strides[ma];
                }
            }
        }
        if last_varies {
            let b0 = (base_m_idx + last_orig) * 8;
            for ch in map_le[b0..b0 + row_len * 8].chunks_exact(8) {
                let raw_v = f64::from_le_bytes([
                    ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                ]);
                out_orig.push(raw_v * scale);
            }
        } else {
            let b0 = base_m_idx * 8;
            let val = f64::from_le_bytes([
                map_le[b0],
                map_le[b0 + 1],
                map_le[b0 + 2],
                map_le[b0 + 3],
                map_le[b0 + 4],
                map_le[b0 + 5],
                map_le[b0 + 6],
                map_le[b0 + 7],
            ]) * scale;
            out_orig.resize(out_orig.len() + row_len, val);
        }
        for d in (0..outer_ndim).rev() {
            coord[d] += 1;
            if coord[d] < sc_shape[d] {
                break;
            }
            coord[d] = 0;
        }
    }
    permute_slice(&out_orig, sc_shape, plan_perm)
}
