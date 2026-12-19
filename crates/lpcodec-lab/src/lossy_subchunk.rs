//! Lossy sub-chunk quantization, per-band step maps, decoupled `nodata` vs. `bg` vs. finite
//! outlier passthrough (`pt_words`), and 1-bit per-subchunk selection between closed-loop
//! `Q8` N-D dither-conditioned prediction and LPCodec's integer cascade.

use crate::bitstream::{BitReader, BitWriter};
use crate::dither::{
    decode_dither_cond_payload, dither_dyadic_odd, dither_int_mulhi64, encode_dither_cond_payload,
    float_abs_dither_recon, float_rel_dither_recon, int_dither_recon, quantize_float_rel_dither,
    quantize_int_odd_step, select_float_dither_scale,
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
use crate::order::permute_slice;
use crate::quant::{
    ResolvedValidRange, Tolerance, canonicalize_float_zero_raw, clamp_raw_to_valid_range,
    float_abs_elem_within_bound, int_odd_step_for_max_error,
};
use crate::subexp::{read_signed_subexp, signed_bit_depth, write_signed_subexp};

const MAX_FLOAT_ABS_Q: i64 = 1i64 << 44;

const LOSSY_KIND_INT_UNIFORM: u64 = 0;
const LOSSY_KIND_INT_PERSLICE: u64 = 1;
const LOSSY_KIND_FLOAT_ABS_UNIFORM: u64 = 2;
const LOSSY_KIND_FLOAT_ABS_PERSLICE: u64 = 3;
const LOSSY_KIND_FLOAT_REL: u64 = 4;
const LOSSY_KIND_FLOAT_SHOT_COMPAND: u64 = 5;

/// Detect if `err_perm` (`eff_shape` layout) is constant within every slice along some axis `ax`
/// (`2 <= eff_shape[ax] <= 256`) and takes at least 2 distinct values across slices.
fn detect_per_slice_max_errors(
    err_perm: &[f64],
    valid_perm: &[bool],
    eff_shape: &[usize],
) -> Option<(usize, Vec<f64>)> {
    let m = eff_shape.len();
    let n = err_perm.len();
    if m == 0 || n == 0 {
        return None;
    }

    let mut strides = vec![1usize; m];
    for a in (0..m.saturating_sub(1)).rev() {
        strides[a] = strides[a + 1] * eff_shape[a + 1];
    }

    for ax in 0..m {
        let c_len = eff_shape[ax];
        if !(2..=256).contains(&c_len) {
            continue;
        }
        let inner = strides[ax];
        let block = c_len * inner;
        let outer = n / block;

        let mut slice_errs = vec![f64::NAN; c_len];
        let mut uniform_within_slices = true;
        'outer_loop: for c in 0..c_len {
            for o in 0..outer {
                let base = o * block + c * inner;
                for j in 0..inner {
                    let idx = base + j;
                    if !valid_perm[idx] {
                        continue;
                    }
                    let e = err_perm[idx];
                    if !e.is_finite() || e <= 0.0 {
                        // Treat <=0 / NaN as exact 0.0 (lossless slice).
                        let norm_e = 0.0;
                        if slice_errs[c].is_nan() {
                            slice_errs[c] = norm_e;
                        } else if slice_errs[c] != norm_e {
                            uniform_within_slices = false;
                            break 'outer_loop;
                        }
                    } else if slice_errs[c].is_nan() {
                        slice_errs[c] = e;
                    } else if (slice_errs[c] - e).abs() > 1e-15 * e.max(1.0) {
                        uniform_within_slices = false;
                        break 'outer_loop;
                    }
                }
            }
            if slice_errs[c].is_nan() {
                slice_errs[c] = 0.0;
            }
        }

        if uniform_within_slices {
            let first = slice_errs[0];
            if slice_errs.iter().any(|&v| (v - first).abs() > 1e-12 * first.max(1.0)) {
                return Some((ax, slice_errs));
            }
        }
    }
    None
}

/// Choose up to two uniform step candidates `(min_pos_err, optional_p05_err_with_outlier_escape)`
/// over positive finite per-element error bounds in a sub-chunk.
fn candidate_uniform_errors(
    raw_perm: &[u64],
    valid_perm: &[bool],
    dtype: Dtype,
    tol: Tolerance,
    err_perm: Option<&[f64]>,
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
        if pos.len() >= 64 {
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

/// Encode `q_perm` via the smaller of:
/// - `0`: closed-loop `Q8` N-D dither-conditioned predictor (`encode_dither_cond_payload`), vs.
/// - `1`: LPCodec's integer cascade (`encode_cascade_q_fn`).
fn encode_q_adaptive(
    writer: &mut BitWriter,
    q_perm: &[i64],
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    mask_coding: MaskCoding,
    enable_dither_cond: bool,
    has_active_dither: bool,
    encode_cascade_q_fn: &dyn Fn(&mut BitWriter, &[i64], &[bool], u32),
) {
    let max_d = q_perm
        .iter()
        .zip(fg_valid.iter())
        .filter(|&(_, &ok)| ok)
        .map(|(&v, _)| signed_bit_depth(v))
        .max()
        .unwrap_or(0);
    let q_width = (max_d + 1).clamp(2, 64);

    let mut w_casc = BitWriter::new();
    w_casc.write_bit(false); // predictor_kind = 0 (integer LP cascade)
    w_casc.write_bits((q_width - 2) as u64, 6);
    encode_cascade_q_fn(&mut w_casc, q_perm, fg_valid, q_width);

    if enable_dither_cond && has_active_dither {
        let mut w_dc = BitWriter::new();
        w_dc.write_bit(true); // predictor_kind = 1 (closed-loop Q8 N-D dither-conditioned)
        encode_dither_cond_payload(&mut w_dc, q_perm, u_q8_perm, fg_valid, eff_shape, mask_coding);
        if w_dc.bit_len() < w_casc.bit_len() {
            writer.append_bitwriter(&w_dc);
            return;
        }
    }
    writer.append_bitwriter(&w_casc);
}

fn decode_q_adaptive(
    reader: &mut BitReader<'_>,
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    decode_cascade_q_fn: &dyn Fn(&mut BitReader<'_>, &[bool], u32) -> Result<Vec<i64>, LpcodecError>,
) -> Result<Vec<i64>, LpcodecError> {
    let is_dither_cond = reader.read_bit()?;
    if is_dither_cond {
        decode_dither_cond_payload(reader, u_q8_perm, fg_valid, eff_shape)
    } else {
        let q_width = (reader.read_bits(6)? as u32) + 2;
        if q_width > 64 {
            return Err(LpcodecError::InvalidHeader("invalid lossy cascade q_width"));
        }
        decode_cascade_q_fn(reader, fg_valid, q_width)
    }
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
    // Rail-clipped exact-zero background (`>= 8%` zeros on non-negative sub-chunks, e.g. MRI air or dry rain):
    // separating exact `0` eliminates open-loop/boundary dither chatter AND protects exact zeros!
    if dominant_bg_enabled && !has_neg && n_zero >= 16 && n_zero * 12 >= n_valid && n_zero < n_valid {
        return Some(0);
    }
    if dominant_bg_enabled {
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
                encode_cascade_q_fn,
            );
            return Some(w);
        }
    }

    // 3. Per-Slice / Per-Band Heterogeneous Step Map (`goes18_abi_radm_4d`, `aviris`, `hsi_*`, `sentinel2`, `sdo_hmi`)!
    if let Some(errs) = elem_max_err_perm
        && let Some((band_ax, slice_errs)) =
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
                            u_q8_perm[i] = (((d as i128) * 256) / (st as i128)) as i64;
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
                return Some(best_w);
            }
            return None;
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
                return Some(best_w);
            }
        }
    }

    // 4. Uniform Sub-Chunk Step + Outlier Escape (`IntAbs` & `FloatAbs`).
    let err_cands = candidate_uniform_errors(raw_perm, nodata_valid, dtype, tol, elem_max_err_perm);
    if err_cands.is_empty() {
        return None;
    }
    let bg_cand = select_lossy_background(
        raw_perm,
        nodata_valid,
        dtype,
        dominant_bg,
        preserve_zero_in_lossy,
    );

    if !dtype.is_float() {
        let mut best_opt: Option<BitWriter> = None;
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
                        u_q8_perm[i] = (((d as i128) * 256) / (step as i128)) as i64;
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
        best_opt
    } else {
        let mut best_opt: Option<BitWriter> = None;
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
                        u_q8_perm[i] = (((d as i128) * 256) / (step as i128)) as i64;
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
                            u_q8_perm[i] = (((d as i128) * 256) / (st as i128)) as i64;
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
    let mut coord = vec![0usize; ndim];
    for _ in 0..n {
        let mut m_idx = 0usize;
        for d in 0..ndim {
            if d >= offset_rank {
                let ma = d - offset_rank;
                if map_shape[ma] > 1 {
                    m_idx += (origin[d] + coord[d]) * map_strides[ma];
                }
            }
        }
        let b_off = m_idx * 8;
        let raw_v = f64::from_le_bytes([
            map_le[b_off],
            map_le[b_off + 1],
            map_le[b_off + 2],
            map_le[b_off + 3],
            map_le[b_off + 4],
            map_le[b_off + 5],
            map_le[b_off + 6],
            map_le[b_off + 7],
        ]);
        out_orig.push(raw_v * scale);
        for d in (0..ndim).rev() {
            coord[d] += 1;
            if coord[d] < sc_shape[d] {
                break;
            }
            coord[d] = 0;
        }
    }
    permute_slice(&out_orig, sc_shape, plan_perm)
}
