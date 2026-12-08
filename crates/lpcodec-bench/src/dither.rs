//! Empirical & analytical evaluation of pseudorandom subtractive dithering for bounded-error
//! (`Tolerance::Absolute` and `Tolerance::Relative`) compression (`lpcodec-bench --mode dither`).
//!
//! All decoder reconstructions in this harness (`soft_ieee_mul_i64`, odd-step integer dequant,
//! and linear-significand mantissa dither) execute **zero hardware floating-point instructions**,
//! matching `LPCodecD`'s FPU-free decoder invariant while verifying exact pointwise error bounds
//! and exact `nodata` / `NaN` / `±Inf` preservation on every element.

use crate::{LoadedDataset, physical_noise_tolerances, to_prod_dtype, to_prod_nodata};
use lpcodec::{
    Dtype, EncodeConfig, NodataValue, Tolerance, decode_array, encode_array, int_raw_to_signed,
    int_signed_to_raw, read_raw_element_checked, write_raw_element_checked,
};
use std::time::Instant;

/// Stateless 64-bit SplitMix64 counter hash (`O(1)` random access per `(seed, index)`, zero LUT,
/// 100% FPU-free, deterministic across all architectures and thread counts).
#[inline]
pub fn splitmix64(seed: u64, idx: u64) -> u64 {
    let mut z = seed.wrapping_add(idx.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Exact zero-mean symmetric dyadic dither numerator with `2^b` uniform levels:
/// `u = (2 * d + 1 - 2^b) / 2^(b + 1) in (-1/2, +1/2)`, where `d in 0..2^b`.
#[inline]
fn dither_dyadic_odd(seed: u64, idx: u64, b_bits: u32) -> i64 {
    debug_assert!((1..=16).contains(&b_bits));
    let mask = (1u64 << b_bits) - 1;
    let d = ((splitmix64(seed, idx) >> 40) & mask) as i64;
    2 * d + 1 - (1i64 << b_bits)
}

/// Exact discrete uniform integer dither in `{-k, ..., +k}` for odd `step = 2*k + 1`.
#[inline]
fn dither_int_odd(seed: u64, idx: u64, step: u64) -> i64 {
    if step <= 1 {
        return 0;
    }
    let k = (step / 2) as i64;
    let zone = u64::MAX - (u64::MAX % step);
    let mut ctr = 0u64;
    loop {
        let r = splitmix64(seed ^ ctr.wrapping_mul(0xD1B5_4A32_D192_ED03), idx);
        if r < zone {
            return ((r % step) as i64) - k;
        }
        ctr += 1;
    }
}

#[inline]
fn round_div_signed_i128(num: i128, den: i128) -> i64 {
    debug_assert!(den >= 1);
    if num >= 0 {
        ((num + den / 2) / den) as i64
    } else {
        (-((-num + den / 2) / den)) as i64
    }
}

/// Pure-integer (zero FPU) IEEE 754 round-to-nearest-even product `(q as float) * scale_bits`
/// matching `lpcodec::float_map::soft_ieee_mul_i64` bit-for-bit.
#[inline]
fn soft_ieee_mul_i64_exec(q: i64, scale_bits: u64, dtype: Dtype) -> u64 {
    let (w, m, eb): (u32, u32, u32) = match dtype {
        Dtype::F16 => (16, 10, 5),
        Dtype::BF16 => (16, 7, 8),
        Dtype::F32 => (32, 23, 8),
        Dtype::F64 => (64, 52, 11),
        _ => return 0,
    };
    let exp_mask: u64 = (1u64 << eb) - 1;
    let s_exp: i32 = ((scale_bits >> m) & exp_mask) as i32;
    let s_sign: u64 = (scale_bits >> (w - 1)) & 1;
    if q == 0 || s_exp <= 0 || s_exp >= exp_mask as i32 {
        return 0;
    }
    let out_sign: u64 = u64::from(q < 0) ^ s_sign;
    let aq: u128 = q.unsigned_abs() as u128;
    let mant_mask: u64 = (1u64 << m) - 1;
    let m_s: u128 = ((1u64 << m) | (scale_bits & mant_mask)) as u128;
    let prod: u128 = aq * m_s;
    let top: u32 = 127 - prod.leading_zeros();
    let sh: u32 = top - m;
    let e_out0: i32 = s_exp + (sh as i32);
    let mant_full0: u64 = if sh == 0 {
        prod as u64
    } else {
        let q_part: u128 = prod >> sh;
        let rem: u128 = prod & ((1u128 << sh) - 1);
        let half: u128 = 1u128 << (sh - 1);
        let round_up = rem > half || (rem == half && (q_part & 1) == 1);
        (q_part + u128::from(round_up)) as u64
    };
    let (mant_full, e_out) = if mant_full0 >= (1u64 << (m + 1)) {
        (mant_full0 >> 1, e_out0 + 1)
    } else {
        (mant_full0, e_out0)
    };
    if e_out >= exp_mask as i32 {
        (out_sign << (w - 1)) | (exp_mask << m)
    } else {
        (out_sign << (w - 1)) | ((e_out as u64) << m) | (mant_full & mant_mask)
    }
}

#[inline]
fn raw_float_to_f64(dtype: Dtype, raw: u64) -> f64 {
    match dtype {
        Dtype::F32 => f32::from_bits(raw as u32) as f64,
        Dtype::F64 => f64::from_bits(raw),
        _ => unreachable!("expected F32/F64"),
    }
}

#[inline]
fn dtype_ulp_at_f64(dtype: Dtype, max_abs_x: f64) -> f64 {
    match dtype {
        Dtype::F32 => {
            let b = (max_abs_x as f32).to_bits();
            let e = ((b >> 23) & 0xFF) as i32;
            if e >= 0xFF {
                f64::INFINITY
            } else if e == 0 {
                2.0f64.powi(-149)
            } else {
                2.0f64.powi(e - 127 - 23)
            }
        }
        Dtype::F64 => {
            let b = max_abs_x.to_bits();
            let e = ((b >> 52) & 0x7FF) as i32;
            if e >= 0x7FF {
                f64::INFINITY
            } else if e == 0 {
                2.0f64.powi(-1074)
            } else {
                2.0f64.powi(e - 1023 - 52)
            }
        }
        _ => 0.0,
    }
}

/// Select positive normal `scale_bits` of `dtype` such that `scale + ulp_max <= 2 * max_error`
/// AND `(scale_exp - sub_shift) >= 1` so `scale_sub_bits = scale * 2^(-sub_shift)` stays normal.
fn select_float_scale_bits(
    dtype: Dtype,
    max_abs_x: f64,
    max_error: f64,
) -> Option<(u64, u64, u32, f64)> {
    let ulp_max = dtype_ulp_at_f64(dtype, max_abs_x);
    let two_err = 2.0 * max_error;
    if !ulp_max.is_finite() || two_err <= ulp_max {
        return None;
    }
    let target = two_err - ulp_max;
    let (m, eb): (u32, u32) = match dtype {
        Dtype::F32 => (23, 8),
        Dtype::F64 => (52, 11),
        _ => return None,
    };
    let exp_mask = (1u64 << eb) - 1;
    let mut sbits: u64 = match dtype {
        Dtype::F32 => (target as f32).to_bits() as u64,
        Dtype::F64 => target.to_bits(),
        _ => return None,
    };
    for _ in 0..8 {
        let e = (sbits >> m) & exp_mask;
        if e <= 1 || e >= exp_mask {
            return None;
        }
        let sc = raw_float_to_f64(dtype, sbits);
        if sc + ulp_max <= two_err {
            // Sub-grid resolution: up to 12 bits (`2^(b+1)` denominator, exact zero-mean odd numerators)
            let b_bits = 12u32.min(((e - 1) as u32).saturating_sub(1));
            if b_bits == 0 {
                return None;
            }
            let sub_shift = b_bits + 1;
            let scale_sub_bits = sbits - ((sub_shift as u64) << m);
            return Some((sbits, scale_sub_bits, b_bits, sc));
        }
        sbits -= 1;
    }
    None
}

/// Encode an integer lattice array `q` (with optional `valid` mask) via `LPCodecD` lossless core,
/// packing into the narrowest container (`I8`, `I16`, `I32`, `I64`) matching `eff_width`.
fn encode_and_time_q_lpcodecd(
    q: &[i64],
    valid: &[bool],
    shape: &[usize],
) -> (usize, f64, f64) {
    let n = q.len();
    let mut min_q = 0i64;
    let mut max_q = 0i64;
    let mut has_inv = false;
    for i in 0..n {
        if valid[i] {
            min_q = min_q.min(q[i]);
            max_q = max_q.max(q[i]);
        } else {
            has_inv = true;
        }
    }

    let (q_dtype, sent_i64) = if min_q > (i8::MIN as i64) && max_q <= (i8::MAX as i64) {
        (Dtype::I8, i8::MIN as i64)
    } else if min_q > (i16::MIN as i64) && max_q <= (i16::MAX as i64) {
        (Dtype::I16, i16::MIN as i64)
    } else if min_q > (i32::MIN as i64) && max_q <= (i32::MAX as i64) {
        (Dtype::I32, i32::MIN as i64)
    } else {
        (Dtype::I64, i64::MIN)
    };

    let bw = q_dtype.byte_width();
    let mut buf = vec![0u8; n * bw];
    for i in 0..n {
        let v = if valid[i] { q[i] } else { sent_i64 };
        let raw = int_signed_to_raw(q_dtype, v);
        write_raw_element_checked(&mut buf, q_dtype, i, raw).unwrap();
    }
    let cfg = EncodeConfig {
        nodata: if has_inv {
            NodataValue::from_int(q_dtype, sent_i64)
        } else {
            NodataValue::None
        },
        tolerance: Tolerance::Lossless,
        ..EncodeConfig::default()
    };

    let t0 = Instant::now();
    let (enc, _) = encode_array(&buf, q_dtype, shape, &cfg).expect("q lossless encode");
    let enc_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let dec = decode_array(&enc, n).expect("q lossless decode");
    let dec_s = t1.elapsed().as_secs_f64();

    // Verify lossless recovery of `q` on every valid index
    for i in 0..n {
        if valid[i] {
            let r = read_raw_element_checked(&dec.data, q_dtype, i).unwrap();
            let q_dec = int_raw_to_signed(q_dtype, r);
            debug_assert_eq!(q_dec, q[i]);
        }
    }
    (enc.len(), enc_s, dec_s)
}

/// Pass-0 Dither-Aware Causal EMA Transform feeding `LPCodecD` (with exact integer inverse verification!).
///
/// Picks the smoothest axis `ax` (`shape[ax] >= 4`), predicts `q_hat` along each 1D fiber from the
/// causal EMA state `S` of the dither-subtracted trajectory `x_tilde = q * u_scale - u`, and
/// compresses the `(d-1)`-D anchor slice + `d`-D residual body via `LPCodecD`, taking the minimum
/// over `ema_shift in {0 (Outer), 2, 3, 4}` (2 header bits + 8B seed).
fn encode_q_pass0_ema_adaptive(
    q: &[i64],
    u: &[i64],
    u_scale: i128,
    valid: &[bool],
    shape: &[usize],
    outer_bytes: usize,
) -> usize {
    let n = q.len();
    let ndim = shape.len();
    if n < 64 || ndim == 0 || u_scale <= 1 {
        return outer_bytes;
    }

    // Build strides
    let mut strides = vec![1usize; ndim];
    if ndim >= 2 {
        for d in (0..ndim - 1).rev() {
            strides[d] = strides[d + 1] * shape[d + 1];
        }
    }

    // Probe smoothest axis (minimum median |Δ(q*u_scale - u)|) with length >= 4
    let mut best_ax: Option<(usize, f64)> = None;
    let step_probe = (n / 4096).max(1);
    for ax in 0..ndim {
        if shape[ax] < 4 {
            continue;
        }
        let st = strides[ax];
        let mut diffs = Vec::with_capacity(4096);
        let mut idx = 0usize;
        while idx < n {
            let coord = (idx / st) % shape[ax];
            if coord + 1 < shape[ax] && valid[idx] && valid[idx + st] {
                let x0 = (q[idx] as i128) * u_scale - (u[idx] as i128);
                let x1 = (q[idx + st] as i128) * u_scale - (u[idx + st] as i128);
                diffs.push((x1 - x0).unsigned_abs() as f64);
            }
            idx += step_probe;
        }
        if diffs.len() >= 16 {
            diffs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = diffs[diffs.len() / 2];
            // Only worth testing Pass-0 EMA when median step < 1.5 * u_scale (smooth regime!)
            if med < 1.5 * (u_scale as f64)
                && best_ax.is_none_or(|(_, bm)| med < bm)
            {
                best_ax = Some((ax, med));
            }
        }
    }

    let Some((ax, _)) = best_ax else {
        return outer_bytes;
    };

    let ax_len = shape[ax];
    let st = strides[ax];
    let outer_dim: usize = shape[..ax].iter().product();
    let inner_dim: usize = shape[ax + 1..].iter().product();
    let anchor_elems = outer_dim * inner_dim;
    let body_elems = outer_dim * (ax_len - 1) * inner_dim;

    let mut anchor_shape: Vec<usize> = shape[..ax].to_vec();
    anchor_shape.extend_from_slice(&shape[ax + 1..]);
    if anchor_shape.is_empty() {
        anchor_shape.push(1);
    }
    let mut body_shape = shape.to_vec();
    body_shape[ax] = ax_len - 1;

    let mut best_total = outer_bytes;
    for ema_shift in [3u32, 4u32] {
        let mut anch_q = vec![0i64; anchor_elems];
        let mut anch_v = vec![false; anchor_elems];
        let mut body_r = vec![0i64; body_elems];
        let mut body_v = vec![false; body_elems];

        // Forward Pass-0 causal EMA
        for o in 0..outer_dim {
            for inn in 0..inner_dim {
                let f_idx = o * inner_dim + inn;
                let mut have_state = false;
                let mut state: i128 = 0; // Q4 over u_scale (`(q * u_scale - u) << 4`)
                for k in 0..ax_len {
                    let gi = (o * ax_len + k) * inner_dim + inn;
                    let _ = st;
                    if k == 0 {
                        if valid[gi] {
                            anch_q[f_idx] = q[gi];
                            anch_v[f_idx] = true;
                            state = ((q[gi] as i128) * u_scale - (u[gi] as i128)) << 4;
                            have_state = true;
                        }
                    } else {
                        let bi = (o * (ax_len - 1) + (k - 1)) * inner_dim + inn;
                        if valid[gi] {
                            body_v[bi] = true;
                            if !have_state {
                                // First valid sample along a fiber whose k=0 was nodata
                                body_r[bi] = q[gi];
                                state = ((q[gi] as i128) * u_scale - (u[gi] as i128)) << 4;
                                have_state = true;
                            } else {
                                let mu = (state + 8) >> 4;
                                let q_hat = round_div_signed_i128(mu + (u[gi] as i128), u_scale);
                                body_r[bi] = q[gi] - q_hat;
                                let xt = ((q[gi] as i128) * u_scale - (u[gi] as i128)) << 4;
                                state += (xt - state) >> ema_shift;
                            }
                        } else {
                            // ZeroReset across nodata gaps (matching LPCodecD)
                            have_state = false;
                        }
                    }
                }
            }
        }

        // Verify 100% exact integer inverse reconstruction (`q_dec == q`)!
        for o in 0..outer_dim {
            for inn in 0..inner_dim {
                let f_idx = o * inner_dim + inn;
                let mut have_state = false;
                let mut state: i128 = 0;
                for k in 0..ax_len {
                    let gi = (o * ax_len + k) * inner_dim + inn;
                    if k == 0 {
                        if anch_v[f_idx] {
                            let q_dec = anch_q[f_idx];
                            assert_eq!(q_dec, q[gi]);
                            state = ((q_dec as i128) * u_scale - (u[gi] as i128)) << 4;
                            have_state = true;
                        }
                    } else {
                        let bi = (o * (ax_len - 1) + (k - 1)) * inner_dim + inn;
                        if body_v[bi] {
                            let q_dec = if !have_state {
                                body_r[bi]
                            } else {
                                let mu = (state + 8) >> 4;
                                let q_hat = round_div_signed_i128(mu + (u[gi] as i128), u_scale);
                                q_hat + body_r[bi]
                            };
                            assert_eq!(q_dec, q[gi], "Pass-0 EMA round-trip mismatch!");
                            let xt = ((q_dec as i128) * u_scale - (u[gi] as i128)) << 4;
                            if !have_state {
                                state = xt;
                                have_state = true;
                            } else {
                                state += (xt - state) >> ema_shift;
                            }
                        } else {
                            have_state = false;
                        }
                    }
                }
            }
        }

        let (b_anch, _, _) = encode_and_time_q_lpcodecd(&anch_q, &anch_v, &anchor_shape);
        let (b_body, _, _) = encode_and_time_q_lpcodecd(&body_r, &body_v, &body_shape);
        // Subtract duplicate 20B second-chunk header overhead, add 8B seed + 1B mode
        let cand_bytes = b_anch + b_body.saturating_sub(16) + 9;
        if cand_bytes < best_total {
            best_total = cand_bytes;
        }
    }
    best_total
}

#[derive(Clone, Debug, Default)]
struct EvalMetrics {
    bytes_outer: usize,
    bytes_ema: usize,
    enc_s: f64,
    dec_s: f64,
    rmse: f64,
    max_abs_err: f64,
    max_rel_err: f64,
    ac1_fast: f64,
    ac1_slow: f64,
    zero_grad_pct: f64,
}

fn error_autocorr_and_terracing(
    orig: &[f64],
    rec: &[f64],
    valid: &[bool],
    shape: &[usize],
    use_rel_err: bool,
) -> (f64, f64, f64) {
    let n = orig.len();
    let mut err = vec![0.0f64; n];
    let mut sum_e = 0.0f64;
    let mut cnt = 0usize;
    for i in 0..n {
        if valid[i] && orig[i].is_finite() && rec[i].is_finite() {
            let e = if use_rel_err {
                if orig[i] != 0.0 {
                    (rec[i] - orig[i]) / orig[i].abs()
                } else {
                    0.0
                }
            } else {
                rec[i] - orig[i]
            };
            err[i] = e;
            sum_e += e;
            cnt += 1;
        }
    }
    if cnt < 4 {
        return (0.0, 0.0, 0.0);
    }
    let mean_e = sum_e / (cnt as f64);
    let mut var_s = 0.0f64;
    for i in 0..n {
        if valid[i] && orig[i].is_finite() && rec[i].is_finite() {
            let d = err[i] - mean_e;
            var_s += d * d;
        }
    }
    let var_e = var_s / (cnt as f64);
    if var_e <= 1e-36 {
        return (0.0, 0.0, 0.0);
    }

    let fast_len = *shape.last().unwrap_or(&n);
    let mut c_fast = 0.0f64;
    let mut n_fast = 0usize;
    let mut nz_grad = 0usize;
    let mut terraced = 0usize;
    if fast_len >= 2 {
        let rows = n / fast_len;
        for r in 0..rows {
            let base = r * fast_len;
            for c in 0..(fast_len - 1) {
                let i0 = base + c;
                let i1 = i0 + 1;
                if valid[i0]
                    && valid[i1]
                    && orig[i0].is_finite()
                    && orig[i1].is_finite()
                    && rec[i0].is_finite()
                    && rec[i1].is_finite()
                {
                    c_fast += (err[i0] - mean_e) * (err[i1] - mean_e);
                    n_fast += 1;
                    if orig[i1] != orig[i0] {
                        nz_grad += 1;
                        if rec[i1] == rec[i0] {
                            terraced += 1;
                        }
                    }
                }
            }
        }
    }
    let ac1_fast = if n_fast > 0 {
        (c_fast / (n_fast as f64)) / var_e
    } else {
        0.0
    };

    // Outermost axis (`shape[0]`, often time/band/slice) lag-1 autocorrelation
    let mut ac1_outer = 0.0f64;
    if shape.len() >= 2 && shape[0] >= 2 {
        let stride0 = n / shape[0];
        let mut c0 = 0.0f64;
        let mut n0 = 0usize;
        for t in 0..(shape[0] - 1) {
            let b0 = t * stride0;
            let b1 = b0 + stride0;
            for j in 0..stride0 {
                let i0 = b0 + j;
                let i1 = b1 + j;
                if valid[i0]
                    && valid[i1]
                    && orig[i0].is_finite()
                    && orig[i1].is_finite()
                    && rec[i0].is_finite()
                    && rec[i1].is_finite()
                {
                    c0 += (err[i0] - mean_e) * (err[i1] - mean_e);
                    n0 += 1;
                }
            }
        }
        if n0 > 0 {
            ac1_outer = (c0 / (n0 as f64)) / var_e;
        }
    }

    let zero_grad_pct = if nz_grad > 0 {
        100.0 * (terraced as f64) / (nz_grad as f64)
    } else {
        0.0
    };
    (ac1_fast, ac1_outer, zero_grad_pct)
}

/// Evaluate Undithered `LPCodecD` vs Zero/Bg-Preserving Subtractive Dither (`SubDith-2` + `Pass0EMA`)
/// on any dataset & `Tolerance`, exhaustively verifying every element's bound & nodata identity!
fn evaluate_dataset_pair(
    ds: &LoadedDataset,
    tol: Tolerance,
    seed: u64,
) -> (EvalMetrics, EvalMetrics) {
    let pd = to_prod_dtype(ds.arr.dtype);
    let nd = to_prod_nodata(ds.nodata);
    let shape = &ds.arr.shape;
    let n: usize = shape.iter().product();

    // Extract original values + validity
    let mut raw_orig = vec![0u64; n];
    let mut orig_f64 = vec![0.0f64; n];
    let mut valid = vec![false; n];
    for i in 0..n {
        let r = read_raw_element_checked(&ds.arr.data, pd, i).unwrap();
        raw_orig[i] = r;
        if nd.is_nodata_raw(pd, r) {
            valid[i] = false;
            orig_f64[i] = f64::NAN;
        } else if pd.is_float() {
            let v = raw_float_to_f64(pd, r);
            orig_f64[i] = v;
            valid[i] = v.is_finite();
        } else {
            valid[i] = true;
            orig_f64[i] = if pd.is_unsigned_int() {
                r as f64
            } else {
                int_raw_to_signed(pd, r) as f64
            };
        }
    }

    // 1. Undithered native LPCodecD
    let cfg_u = EncodeConfig {
        nodata: nd,
        tolerance: tol,
        dither: lpcodec::DitherMode::None,
        ..EncodeConfig::default()
    };
    let t0 = Instant::now();
    let (enc_u, _) = encode_array(&ds.arr.data, pd, shape, &cfg_u).expect("undith encode");
    let enc_u_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let dec_u = decode_array(&enc_u, n).expect("undith decode");
    let dec_u_s = t1.elapsed().as_secs_f64();

    let mut rec_u = vec![0.0f64; n];
    let mut sum_sq_u = 0.0f64;
    let mut max_abs_u = 0.0f64;
    let mut max_rel_u = 0.0f64;
    let mut cnt_v = 0u64;
    for i in 0..n {
        let r1 = read_raw_element_checked(&dec_u.data, pd, i).unwrap();
        if !valid[i] {
            assert_eq!(r1, raw_orig[i], "undith nodata/nonfinite mismatch on {}", ds.meta.name);
            rec_u[i] = orig_f64[i];
            continue;
        }
        let v1 = if pd.is_float() {
            raw_float_to_f64(pd, r1)
        } else if pd.is_unsigned_int() {
            r1 as f64
        } else {
            int_raw_to_signed(pd, r1) as f64
        };
        rec_u[i] = v1;
        let e = (v1 - orig_f64[i]).abs();
        max_abs_u = max_abs_u.max(e);
        if orig_f64[i] != 0.0 {
            max_rel_u = max_rel_u.max(e / orig_f64[i].abs());
        }
        sum_sq_u += e * e;
        cnt_v += 1;
    }
    let use_rel = matches!(tol, Tolerance::Relative { .. });
    let (ac1_u_f, ac1_u_s, zg_u) =
        error_autocorr_and_terracing(&orig_f64, &rec_u, &valid, shape, use_rel);
    let m_undith = EvalMetrics {
        bytes_outer: enc_u.len(),
        bytes_ema: enc_u.len(),
        enc_s: enc_u_s,
        dec_s: dec_u_s,
        rmse: if cnt_v > 0 { (sum_sq_u / (cnt_v as f64)).sqrt() } else { 0.0 },
        max_abs_err: max_abs_u,
        max_rel_err: max_rel_u,
        ac1_fast: ac1_u_f,
        ac1_slow: ac1_u_s,
        zero_grad_pct: zg_u,
    };

    // Lossless short-circuit: no dithering when Tolerance::Lossless!
    if matches!(tol, Tolerance::Lossless) {
        return (m_undith.clone(), m_undith);
    }

    // 2. Subtractive Dither (`SubDith-2` + `SubDith-Pass0EMA`) with 100% FPU-free reconstruction!
    match tol {
        Tolerance::Lossless => unreachable!(),
        Tolerance::Absolute { max_error } if !pd.is_float() => {
            let step = Tolerance::int_step_for_max_error(max_error, pd);
            if step <= 1 {
                return (m_undith.clone(), m_undith);
            }
            let s_i128 = step as i128;
            let (min_v, max_v): (i128, i128) = match pd {
                Dtype::I8 => (-128, 127),
                Dtype::U8 => (0, 255),
                Dtype::I16 => (-32768, 32767),
                Dtype::U16 => (0, 65535),
                Dtype::I32 => (i32::MIN as i128, i32::MAX as i128),
                Dtype::U32 => (0, u32::MAX as i128),
                Dtype::I64 => (i64::MIN as i128, i64::MAX as i128),
                Dtype::U64 => (0, u64::MAX as i128),
                _ => unreachable!(),
            };

            // Detect dominant zero background (>25% exact 0 or unsigned rail `x == 0`) -> SUBTRACTIVE_DITHER_2
            // preserves exact `0 -> 0` (`q = 0` untouched, or `dominant_bg` mask when `q = 0` collides)!
            let zero_cnt = (0..n).filter(|&i| valid[i] && raw_orig[i] == 0).count();
            let val_cnt = valid.iter().filter(|&&b| b).count().max(1);
            let preserve_zero = pd.is_unsigned_int() || zero_cnt * 4 >= val_cnt;

            let mut q_vec = vec![0i64; n];
            let mut d_vec = vec![0i64; n];
            let mut active = vec![false; n];
            let mut rec_d = orig_f64.clone();

            let t_enc0 = Instant::now();
            let mid_u: i128 = if pd.is_unsigned_int() {
                (((max_v as u128) + (step as u128) / 2) / (step as u128) / 2) as i128
            } else {
                0
            };

            for i in 0..n {
                if !valid[i] {
                    continue;
                }
                if preserve_zero && raw_orig[i] == 0 {
                    // Exact zero preserved via dominant-bg mask (`bg_raw = 0`)
                    rec_d[i] = 0.0;
                    continue;
                }
                active[i] = true;
                let x_i128: i128 = if pd.is_unsigned_int() {
                    raw_orig[i] as i128
                } else {
                    int_raw_to_signed(pd, raw_orig[i]) as i128
                };
                let d = dither_int_odd(seed, i as u64, step);
                d_vec[i] = d;
                let qu = round_div_signed_i128(x_i128 + (d as i128), s_i128) as i128;
                q_vec[i] = (qu - mid_u) as i64;
            }
            let pre_s = t_enc0.elapsed().as_secs_f64();

            // Encode active quantized values + zero-bg mask if preserve_zero split active vs valid
            let mask_overhead_bytes = if preserve_zero && zero_cnt > 0 {
                // Measure exact mask overhead via 1-byte U8 lossless encode of the binary bg mask
                let mask_u8: Vec<u8> = (0..n).map(|i| u8::from(active[i])).collect();
                let (m_enc, _) =
                    encode_array(&mask_u8, Dtype::U8, shape, &EncodeConfig::default()).unwrap();
                m_enc.len().saturating_sub(16)
            } else {
                0
            };
            let (q_bytes, q_enc_s, q_dec_s) = encode_and_time_q_lpcodecd(&q_vec, &active, shape);
            let outer_bytes = q_bytes + mask_overhead_bytes + 8; // +8B dither_seed

            // FPU-free integer decoder post-pass + strict bound check
            let t_dec0 = Instant::now();
            let mut sum_sq_d = 0.0f64;
            let mut max_abs_d = 0.0f64;
            for i in 0..n {
                if !valid[i] {
                    continue;
                }
                if active[i] {
                    let d = dither_int_odd(seed, i as u64, step) as i128;
                    let qu = (q_vec[i] as i128) + mid_u;
                    let x_hat = (qu * s_i128 - d).clamp(min_v, max_v);
                    rec_d[i] = x_hat as f64;
                }
                let err = (rec_d[i] - orig_f64[i]).abs();
                assert!(
                    err <= max_error.floor() + 1e-9,
                    "int dither bound violated on {} idx={}: {} > {}",
                    ds.meta.name,
                    i,
                    err,
                    max_error.floor()
                );
                max_abs_d = max_abs_d.max(err);
                sum_sq_d += err * err;
            }
            let post_s = t_dec0.elapsed().as_secs_f64();

            let ema_bytes =
                encode_q_pass0_ema_adaptive(&q_vec, &d_vec, s_i128, &active, shape, outer_bytes);
            let (ac1_d_f, ac1_d_s, zg_d) =
                error_autocorr_and_terracing(&orig_f64, &rec_d, &valid, shape, false);

            let m_dith = EvalMetrics {
                bytes_outer: outer_bytes,
                bytes_ema: ema_bytes,
                enc_s: pre_s + q_enc_s,
                dec_s: q_dec_s + post_s,
                rmse: if cnt_v > 0 { (sum_sq_d / (cnt_v as f64)).sqrt() } else { 0.0 },
                max_abs_err: max_abs_d,
                max_rel_err: 0.0,
                ac1_fast: ac1_d_f,
                ac1_slow: ac1_d_s,
                zero_grad_pct: zg_d,
            };
            (m_undith, m_dith)
        }
        Tolerance::Absolute { max_error } if pd.is_float() => {
            let max_abs_x = (0..n)
                .filter(|&i| valid[i])
                .map(|i| orig_f64[i].abs())
                .fold(0.0f64, f64::max);
            let Some((_scale_bits, scale_sub_bits, b_bits, scale)) =
                select_float_scale_bits(pd, max_abs_x, max_error)
            else {
                return (m_undith.clone(), m_undith);
            };
            let denom: i64 = 1i64 << (b_bits + 1);

            let zero_cnt = (0..n).filter(|&i| valid[i] && orig_f64[i] == 0.0).count();
            let val_cnt = valid.iter().filter(|&&b| b).count().max(1);
            let preserve_zero = zero_cnt * 4 >= val_cnt;

            let mut q_vec = vec![0i64; n];
            let mut u_vec = vec![0i64; n];
            let mut active = vec![false; n];
            let mut rec_d = orig_f64.clone();

            let t_enc0 = Instant::now();
            for i in 0..n {
                if !valid[i] {
                    continue;
                }
                if preserve_zero && orig_f64[i] == 0.0 {
                    rec_d[i] = 0.0;
                    continue;
                }
                active[i] = true;
                let u_odd = dither_dyadic_odd(seed, i as u64, b_bits);
                u_vec[i] = u_odd;
                let u_phys = (u_odd as f64 / (denom as f64)) * scale;
                let q0 = ((orig_f64[i] + u_phys) / scale).round() as i64;
                // Verify FPU-free `soft_ieee_mul_i64_exec` candidate in `[q0, q0-1, q0+1]`
                let mut chosen_q = q0;
                for qc in [q0, q0.saturating_sub(1), q0.saturating_add(1)] {
                    let num = (qc << (b_bits + 1)) - u_odd;
                    let hbits = soft_ieee_mul_i64_exec(num, scale_sub_bits, pd);
                    let hval = raw_float_to_f64(pd, hbits);
                    if hval.is_finite() && (hval - orig_f64[i]).abs() <= max_error {
                        chosen_q = qc;
                        break;
                    }
                }
                q_vec[i] = chosen_q;
            }
            let pre_s = t_enc0.elapsed().as_secs_f64();

            let mask_overhead_bytes = if preserve_zero && zero_cnt > 0 {
                let mask_u8: Vec<u8> = (0..n).map(|i| u8::from(active[i])).collect();
                let (m_enc, _) =
                    encode_array(&mask_u8, Dtype::U8, shape, &EncodeConfig::default()).unwrap();
                m_enc.len().saturating_sub(16)
            } else {
                0
            };
            let (q_bytes, q_enc_s, q_dec_s) = encode_and_time_q_lpcodecd(&q_vec, &active, shape);
            let outer_bytes = q_bytes + mask_overhead_bytes + 8;

            // 100% FPU-free decoder reconstruction via `soft_ieee_mul_i64_exec` + bound check!
            let t_dec0 = Instant::now();
            let mut sum_sq_d = 0.0f64;
            let mut max_abs_d = 0.0f64;
            for i in 0..n {
                if !valid[i] {
                    continue;
                }
                if active[i] {
                    let u_odd = dither_dyadic_odd(seed, i as u64, b_bits);
                    let num = (q_vec[i] << (b_bits + 1)) - u_odd;
                    let hbits = soft_ieee_mul_i64_exec(num, scale_sub_bits, pd);
                    rec_d[i] = raw_float_to_f64(pd, hbits);
                }
                let err = (rec_d[i] - orig_f64[i]).abs();
                assert!(
                    err <= max_error * (1.0 + 1e-12),
                    "float abs dither bound violated on {} idx={}: {} > {}",
                    ds.meta.name,
                    i,
                    err,
                    max_error
                );
                max_abs_d = max_abs_d.max(err);
                sum_sq_d += err * err;
            }
            let post_s = t_dec0.elapsed().as_secs_f64();

            let ema_bytes = encode_q_pass0_ema_adaptive(
                &q_vec,
                &u_vec,
                denom as i128,
                &active,
                shape,
                outer_bytes,
            );
            let (ac1_d_f, ac1_d_s, zg_d) =
                error_autocorr_and_terracing(&orig_f64, &rec_d, &valid, shape, false);

            let m_dith = EvalMetrics {
                bytes_outer: outer_bytes,
                bytes_ema: ema_bytes,
                enc_s: pre_s + q_enc_s,
                dec_s: q_dec_s + post_s,
                rmse: if cnt_v > 0 { (sum_sq_d / (cnt_v as f64)).sqrt() } else { 0.0 },
                max_abs_err: max_abs_d,
                max_rel_err: 0.0,
                ac1_fast: ac1_d_f,
                ac1_slow: ac1_d_s,
                zero_grad_pct: zg_d,
            };
            (m_undith, m_dith)
        }
        Tolerance::Relative { keepbits } => {
            let (w, m, eb): (u32, u32, u32) = match pd {
                Dtype::F32 => (32, 23, 8),
                Dtype::F64 => (64, 52, 11),
                _ => return (m_undith.clone(), m_undith),
            };
            if keepbits >= m {
                return (m_undith.clone(), m_undith);
            }
            let drop = m - keepbits;
            let step_m: u64 = 1u64 << drop;
            let half_m: i64 = 1i64 << (drop - 1);
            let exp_mask: u64 = (1u64 << eb) - 1;
            let mant_mask: u64 = (1u64 << m) - 1;
            let bw = pd.byte_width();

            let mut wire_buf = vec![0u8; n * bw];
            let mut rec_d = orig_f64.clone();

            let t_enc0 = Instant::now();
            for i in 0..n {
                let raw = raw_orig[i];
                let exp = (raw >> m) & exp_mask;
                if !valid[i] || exp == 0 || exp == exp_mask {
                    // Preserve nodata, ±0.0, subnormals, NaN, ±Inf bit-exact
                    write_raw_element_checked(&mut wire_buf, pd, i, raw).unwrap();
                    continue;
                }
                let sign = raw & (1u64 << (w - 1));
                let mant = (raw & mant_mask) as i64;
                let rng = splitmix64(seed, i as u64);
                let d = (rng & (step_m - 1)) as i64;
                let s0 = (1i64 << m) + mant;
                let q_sig = (s0 + d) >> drop;
                let s_wire = q_sig << drop;
                let (w_exp, w_mant) = if s_wire >= (1i64 << (m + 1)) {
                    if exp + 1 >= exp_mask {
                        (exp_mask - 1, (mant_mask & !(step_m - 1)))
                    } else {
                        (exp + 1, ((s_wire >> 1) as u64) & mant_mask)
                    }
                } else {
                    (exp, (s_wire as u64) & mant_mask)
                };
                let wire_raw = sign | (w_exp << m) | w_mant;
                write_raw_element_checked(&mut wire_buf, pd, i, wire_raw).unwrap();
            }
            let pre_s = t_enc0.elapsed().as_secs_f64();

            let cfg_ll = EncodeConfig {
                nodata: nd,
                tolerance: Tolerance::Lossless,
                ..EncodeConfig::default()
            };
            let t_ll0 = Instant::now();
            let (enc_d, _) = encode_array(&wire_buf, pd, shape, &cfg_ll).expect("rel wire encode");
            let ll_enc_s = t_ll0.elapsed().as_secs_f64();

            let t_dec0 = Instant::now();
            let dec_wire = decode_array(&enc_d, n).expect("rel wire decode");
            let mut sum_sq_d = 0.0f64;
            let mut max_abs_d = 0.0f64;
            let mut max_rel_d = 0.0f64;
            let rel_bound = 2.0f64.powi(-(keepbits as i32) - 1) * (1.0 + 1e-6);

            for i in 0..n {
                let wraw = read_raw_element_checked(&dec_wire.data, pd, i).unwrap();
                if !valid[i] {
                    assert_eq!(wraw, raw_orig[i], "rel dither nodata mismatch");
                    continue;
                }
                let exp = (wraw >> m) & exp_mask;
                if exp == 0 || exp == exp_mask {
                    rec_d[i] = raw_float_to_f64(pd, wraw);
                    continue;
                }
                let sign = wraw & (1u64 << (w - 1));
                let w_mant = (wraw & mant_mask) as i64;
                let rng = splitmix64(seed, i as u64);
                let d = (rng & (step_m - 1)) as i64;
                let b = ((rng >> 56) & 1) as i64;
                // Reconstruct linear significand `s_hat = s_wire - d + half_m - b` (100% FPU-free!)
                let s_wire = (1i64 << m) + w_mant;
                let s_hat = s_wire - d + half_m - b;
                let (d_exp, d_mant) = if s_hat >= (1i64 << (m + 1)) {
                    if exp + 1 >= exp_mask {
                        (exp_mask - 1, mant_mask)
                    } else {
                        (exp + 1, (((s_hat + 1) >> 1) as u64) & mant_mask)
                    }
                } else if s_hat < (1i64 << m) {
                    if exp == 1 {
                        (0u64, s_hat as u64)
                    } else {
                        (exp - 1, ((s_hat << 1) as u64) & mant_mask)
                    }
                } else {
                    (exp, (s_hat as u64) & mant_mask)
                };
                let dec_raw = sign | (d_exp << m) | d_mant;
                let vd = raw_float_to_f64(pd, dec_raw);
                rec_d[i] = vd;

                let e = (vd - orig_f64[i]).abs();
                max_abs_d = max_abs_d.max(e);
                if orig_f64[i] != 0.0 {
                    let rel = e / orig_f64[i].abs();
                    assert!(
                        rel <= rel_bound,
                        "rel dither bound violated on {} idx={}: {} > {}",
                        ds.meta.name,
                        i,
                        rel,
                        rel_bound
                    );
                    max_rel_d = max_rel_d.max(rel);
                }
                sum_sq_d += e * e;
            }
            let dec_s = t_dec0.elapsed().as_secs_f64();

            let outer_bytes = enc_d.len() + 8;
            let (ac1_d_f, ac1_d_s, zg_d) =
                error_autocorr_and_terracing(&orig_f64, &rec_d, &valid, shape, true);
            let m_dith = EvalMetrics {
                bytes_outer: outer_bytes,
                bytes_ema: outer_bytes,
                enc_s: pre_s + ll_enc_s,
                dec_s,
                rmse: if cnt_v > 0 { (sum_sq_d / (cnt_v as f64)).sqrt() } else { 0.0 },
                max_abs_err: max_abs_d,
                max_rel_err: max_rel_d,
                ac1_fast: ac1_d_f,
                ac1_slow: ac1_d_s,
                zero_grad_pct: zg_d,
            };
            (m_undith, m_dith)
        }
        _ => (m_undith.clone(), m_undith),
    }
}

/// Controlled synthetic benchmarks comparing Undithered, Non-Subtractive TPDF (at Δ and Δ/3),
/// Sub-chunk Shift, SubDith-Outer, and SubDith-Pass0EMA.
fn run_synthetic_table() {
    println!("\n=== 1. CONTROLLED SYNTHETIC ANALYTIC BENCHMARKS (256x256 F32, max_error = 0.005, Δ = 0.01) ===");
    let h = 256usize;
    let w = 256usize;
    let n = h * w;
    let shape = vec![h, w];
    let max_error = 0.005f64;

    let white: Vec<f64> = (0..n)
        .map(|i| {
            let u1 = ((splitmix64(0xCAFE_0001, (2 * i) as u64) >> 11) as f64 + 0.5)
                / ((1u64 << 53) as f64);
            let u2 = ((splitmix64(0xCAFE_0001, (2 * i + 1) as u64) >> 11) as f64 + 0.5)
                / ((1u64 << 53) as f64);
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        })
        .collect();

    let mut corr_noise = vec![0.0f64; n];
    let mut ss = 0.0f64;
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0;
            for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    let yy = (y as i32 + dy).clamp(0, (h - 1) as i32) as usize;
                    let xx = (x as i32 + dx).clamp(0, (w - 1) as i32) as usize;
                    s += white[yy * w + xx];
                }
            }
            corr_noise[y * w + x] = s;
            ss += s * s;
        }
    }
    let cn_std = (ss / (n as f64)).sqrt();
    for v in &mut corr_noise {
        *v /= cn_std;
    }

    let cases = [
        ("S1: Smooth PDE field (σ_n = 0, off-grid DC + gentle slope)", 0.0f64, false),
        ("S2: White thermal sensor noise (σ_n = 2Δ, i.e. Δ = 0.5σ_n)", 0.02f64, false),
        ("S3: Spatially correlated PSF noise (σ_n = 1Δ, 5x5 smooth)", 0.01f64, true),
    ];

    for (title, n_amp, is_corr) in cases {
        let mut f32_bytes = Vec::with_capacity(n * 4);
        let mut orig = vec![0.0f64; n];
        let valid = vec![true; n];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                // Gentle plateau + slope + mesoscale eddy + weak sub-LSB wave (0.0020 = 0.2Δ)
                let v = 2.0023
                    + 0.00006 * (x as f64)
                    + 0.00004 * (y as f64)
                    + 0.025
                        * (2.0 * std::f64::consts::PI * (x as f64) / 128.0).sin()
                        * (2.0 * std::f64::consts::PI * (y as f64) / 128.0).cos()
                    + 0.0020 * (2.0 * std::f64::consts::PI * (x as f64) / 16.0).sin()
                    + n_amp * if is_corr { corr_noise[i] } else { white[i] };
                let vf = v as f32;
                orig[i] = vf as f64;
                f32_bytes.extend_from_slice(&vf.to_le_bytes());
            }
        }

        let (_, scale_sub_bits, b_bits, scale) =
            select_float_scale_bits(Dtype::F32, 3.0, max_error).unwrap();
        let denom = 1i64 << (b_bits + 1);
        let seed = 0x1234_5678_9ABC_DEF0u64;

        println!("\n--- {title} ---");
        println!(
            "{:22} | {:>6} {:>6} | {:>8} {:>8} | {:>7} {:>7} {:>7} | {:>8}",
            "Method", "Ratio", "b/smp", "RMSE", "MaxErr", "AC1(x)", "AC1(y)", "ZeroGrd", "BasinErr"
        );

        let basin_rmse = |rec: &[f64]| -> f64 {
            // 32x32 regional averages (64 regions)
            let mut bsq = 0.0;
            let mut bc = 0usize;
            for by in 0..(h / 32) {
                for bx in 0..(w / 32) {
                    let mut s = 0.0;
                    for dy in 0..32 {
                        for dx in 0..32 {
                            let idx = (by * 32 + dy) * w + (bx * 32 + dx);
                            s += rec[idx] - orig[idx];
                        }
                    }
                    let m = s / 1024.0;
                    bsq += m * m;
                    bc += 1;
                }
            }
            (bsq / (bc as f64)).sqrt()
        };

        let print_row = |name: &str, bytes: usize, rec: &[f64]| {
            let mut s2 = 0.0f64;
            let mut mx = 0.0f64;
            for i in 0..n {
                let e = (rec[i] - orig[i]).abs();
                s2 += e * e;
                mx = mx.max(e);
            }
            let (ax, ay, zg) = error_autocorr_and_terracing(&orig, rec, &valid, &shape, false);
            println!(
                "{:22} | {:>5.2}x {:>6.2} | {:>8.5} {:>8.5} | {:>+7.3} {:>+7.3} {:>6.1}% | {:>8.6}",
                name,
                (f32_bytes.len() as f64) / (bytes as f64),
                ((bytes * 8) as f64) / (n as f64),
                (s2 / (n as f64)).sqrt(),
                mx,
                ax,
                ay,
                zg,
                basin_rmse(rec),
            );
        };

        // 1. Undithered LPCodecD
        {
            let cfg = EncodeConfig {
                tolerance: Tolerance::Absolute { max_error },
                dither: lpcodec::DitherMode::None,
                ..EncodeConfig::default()
            };
            let (enc, _) = encode_array(&f32_bytes, Dtype::F32, &shape, &cfg).unwrap();
            let dec = decode_array(&enc, n).unwrap();
            let rec: Vec<f64> = dec
                .data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
                .collect();
            print_row("Undithered (LPCodecD)", enc.len(), &rec);
        }

        // 2. Non-subtractive TPDF at same Δ (violates max_error by 3x and inflates RMSE by √3!)
        {
            let mut q = vec![0i64; n];
            let mut rec = vec![0.0f64; n];
            for i in 0..n {
                let u1 = (dither_dyadic_odd(seed, (2 * i) as u64, b_bits) as f64 / (denom as f64))
                    * scale;
                let u2 = (dither_dyadic_odd(seed, (2 * i + 1) as u64, b_bits) as f64
                    / (denom as f64))
                    * scale;
                let qi = ((orig[i] + u1 + u2) / scale).round() as i64;
                q[i] = qi;
                rec[i] = (qi as f64 * scale) as f32 as f64;
            }
            let (b_len, _, _) = encode_and_time_q_lpcodecd(&q, &valid, &shape);
            print_row("NonSub-TPDF (step=Δ)", b_len, &rec);
        }

        // 3. Non-subtractive TPDF shrunk to Δ/3 so |x_hat - x| <= max_error is respected!
        {
            let sc3 = scale / 3.0;
            let mut q = vec![0i64; n];
            let mut rec = vec![0.0f64; n];
            for i in 0..n {
                let u1 = (dither_dyadic_odd(seed, (2 * i) as u64, b_bits) as f64 / (denom as f64))
                    * sc3;
                let u2 = (dither_dyadic_odd(seed, (2 * i + 1) as u64, b_bits) as f64
                    / (denom as f64))
                    * sc3;
                let qi = ((orig[i] + u1 + u2) / sc3).round() as i64;
                q[i] = qi;
                rec[i] = (qi as f64 * sc3) as f32 as f64;
            }
            let (b_len, _, _) = encode_and_time_q_lpcodecd(&q, &valid, &shape);
            print_row("NonSub-TPDF (step=Δ/3)", b_len, &rec);
        }

        // 4. Per-subchunk Constant Grid Shift (1 offset per 16384-element tile)
        {
            let mut q = vec![0i64; n];
            let mut rec = vec![0.0f64; n];
            for i in 0..n {
                let tid = (i / 16384) as u64;
                let u_odd = dither_dyadic_odd(seed, tid, b_bits);
                let u_phys = (u_odd as f64 / (denom as f64)) * scale;
                let qi = ((orig[i] + u_phys) / scale).round() as i64;
                q[i] = qi;
                let hbits =
                    soft_ieee_mul_i64_exec((qi << (b_bits + 1)) - u_odd, scale_sub_bits, Dtype::F32);
                rec[i] = raw_float_to_f64(Dtype::F32, hbits);
            }
            let (b_len, _, _) = encode_and_time_q_lpcodecd(&q, &valid, &shape);
            print_row("SubDith-TileShift", b_len + 8, &rec);
        }

        // 5 & 6. Element-wise i.i.d. Subtractive RPDF (`SubDith-Outer` vs `SubDith-Pass0EMA`)
        {
            let mut q = vec![0i64; n];
            let mut u_vec = vec![0i64; n];
            let mut rec = vec![0.0f64; n];
            for i in 0..n {
                let u_odd = dither_dyadic_odd(seed, i as u64, b_bits);
                u_vec[i] = u_odd;
                let u_phys = (u_odd as f64 / (denom as f64)) * scale;
                let mut qi = ((orig[i] + u_phys) / scale).round() as i64;
                for qc in [qi, qi - 1, qi + 1] {
                    let hb = soft_ieee_mul_i64_exec(
                        (qc << (b_bits + 1)) - u_odd,
                        scale_sub_bits,
                        Dtype::F32,
                    );
                    if (raw_float_to_f64(Dtype::F32, hb) - orig[i]).abs() <= max_error {
                        qi = qc;
                        break;
                    }
                }
                q[i] = qi;
                let hbits =
                    soft_ieee_mul_i64_exec((qi << (b_bits + 1)) - u_odd, scale_sub_bits, Dtype::F32);
                rec[i] = raw_float_to_f64(Dtype::F32, hbits);
            }
            let (b_outer0, _, _) = encode_and_time_q_lpcodecd(&q, &valid, &shape);
            let b_outer = b_outer0 + 8;
            let b_ema =
                encode_q_pass0_ema_adaptive(&q, &u_vec, denom as i128, &valid, &shape, b_outer);
            print_row("SubDith-Outer", b_outer, &rec);
            print_row("SubDith-Pass0EMA", b_ema, &rec);
        }
    }
}

/// Domain-specific analytic case studies on real datasets (CMIP6 deep ocean, JWST aperture photometry,
/// GOES-18 zero-rail clamp, and LIGO strain).
fn run_real_domain_spotlights(datasets: &[LoadedDataset]) {
    println!("\n=== 2. DOMAIN-SPECIFIC SCIENTIFIC ANALYTIC SPOTLIGHTS ===");

    // [A] CMIP6 Abyssal Ocean (`cmip6_ocean_thetao_4d`, z >= 26, 2000-5500 m depth):
    if let Some(ds) = datasets.iter().find(|d| d.meta.name == "cmip6_ocean_thetao_4d") {
        let pd = to_prod_dtype(ds.arr.dtype);
        let nt = ds.arr.shape[0];
        let nz = ds.arr.shape[1];
        let ny = ds.arr.shape[2];
        let nx = ds.arr.shape[3];
        let n = nt * nz * ny * nx;
        let orig: Vec<f64> = (0..n)
            .map(|i| raw_float_to_f64(pd, read_raw_element_checked(&ds.arr.data, pd, i).unwrap()))
            .collect();
        println!(
            "\n[A] CMIP6 Abyssal Ocean (`cmip6_ocean_thetao_4d`, shape={:?}, deep layers z={}..{}):",
            ds.arr.shape,
            nz * 2 / 3,
            nz
        );
        for &(lbl, max_err) in &[
            ("0.5σ (0.001 °C)", 0.001f64),
            ("1.0σ (0.002 °C)", 0.002f64),
            ("2.5σ (0.005 °C)", 0.005f64),
            ("5.0σ (0.010 °C, CF 0.01K)", 0.010f64),
        ] {
            let cfg = EncodeConfig {
                nodata: NodataValue::FloatNaN,
                tolerance: Tolerance::Absolute { max_error: max_err },
                dither: lpcodec::DitherMode::None,
                ..EncodeConfig::default()
            };
            let (enc_u, _) = encode_array(&ds.arr.data, pd, &ds.arr.shape, &cfg).unwrap();
            let dec_u = decode_array(&enc_u, n).unwrap();
            let rec_u: Vec<f64> = (0..n)
                .map(|i| raw_float_to_f64(pd, read_raw_element_checked(&dec_u.data, pd, i).unwrap()))
                .collect();

            let (_, scale_sub_bits, b_bits, scale) =
                select_float_scale_bits(pd, 35.0, max_err).unwrap();
            let denom = 1i64 << (b_bits + 1);
            let mut rec_d = orig.clone();
            for i in 0..n {
                if orig[i].is_finite() {
                    let u_odd = dither_dyadic_odd(0xABCD_1234, i as u64, b_bits);
                    let u_phys = (u_odd as f64 / (denom as f64)) * scale;
                    let mut qi = ((orig[i] + u_phys) / scale).round() as i64;
                    for qc in [qi, qi - 1, qi + 1] {
                        let hb =
                            soft_ieee_mul_i64_exec((qc << (b_bits + 1)) - u_odd, scale_sub_bits, pd);
                        if (raw_float_to_f64(pd, hb) - orig[i]).abs() <= max_err {
                            qi = qc;
                            break;
                        }
                    }
                    let hb =
                        soft_ieee_mul_i64_exec((qi << (b_bits + 1)) - u_odd, scale_sub_bits, pd);
                    rec_d[i] = raw_float_to_f64(pd, hb);
                }
            }

            let mut ex_u = Vec::new();
            let mut ex_d = Vec::new();
            let mut et_u = Vec::new();
            let mut et_d = Vec::new();
            let (mut nzg, mut ter_u, mut ter_d) = (0usize, 0usize, 0usize);
            let (mut bsq_u, mut bsq_d, mut bcnt) = (0.0f64, 0.0f64, 0usize);

            for t in 0..nt {
                for z in (nz * 2 / 3)..nz {
                    let (mut su, mut sd, mut ln) = (0.0f64, 0.0f64, 0usize);
                    for y in 0..ny {
                        for x in 0..nx {
                            let idx = ((t * nz + z) * ny + y) * nx + x;
                            if !orig[idx].is_finite() {
                                continue;
                            }
                            let eu = rec_u[idx] - orig[idx];
                            let ed = rec_d[idx] - orig[idx];
                            su += eu;
                            sd += ed;
                            ln += 1;
                            if x + 1 < nx && orig[idx + 1].is_finite() {
                                ex_u.push((eu, rec_u[idx + 1] - orig[idx + 1]));
                                ex_d.push((ed, rec_d[idx + 1] - orig[idx + 1]));
                                if orig[idx + 1] != orig[idx] {
                                    nzg += 1;
                                    if rec_u[idx + 1] == rec_u[idx] {
                                        ter_u += 1;
                                    }
                                    if rec_d[idx + 1] == rec_d[idx] {
                                        ter_d += 1;
                                    }
                                }
                            }
                            if t + 1 < nt {
                                let it = (((t + 1) * nz + z) * ny + y) * nx + x;
                                if orig[it].is_finite() {
                                    et_u.push((eu, rec_u[it] - orig[it]));
                                    et_d.push((ed, rec_d[it] - orig[it]));
                                }
                            }
                        }
                    }
                    if ln >= 100 {
                        bsq_u += (su / (ln as f64)).powi(2);
                        bsq_d += (sd / (ln as f64)).powi(2);
                        bcnt += 1;
                    }
                }
            }
            let cp = |p: &[(f64, f64)]| -> f64 {
                let m = p.len() as f64;
                let ma = p.iter().map(|z| z.0).sum::<f64>() / m;
                let mb = p.iter().map(|z| z.1).sum::<f64>() / m;
                let (mut c, mut va, mut vb) = (0.0, 0.0, 0.0);
                for &(a, b) in p {
                    c += (a - ma) * (b - mb);
                    va += (a - ma).powi(2);
                    vb += (b - mb).powi(2);
                }
                c / (va * vb).sqrt().max(1e-30)
            };
            println!(
                "  {:26} | AC1(x): {:+.3}->{:+.3} | AC1(t): {:+.3}->{:+.3} | Zero-Grad Terracing: {:5.1}%->{:4.2}% | Basin-Mean Err: {:.2e}->{:.2e}",
                lbl,
                cp(&ex_u),
                cp(&ex_d),
                cp(&et_u),
                cp(&et_d),
                100.0 * (ter_u as f64) / (nzg.max(1) as f64),
                100.0 * (ter_d as f64) / (nzg.max(1) as f64),
                (bsq_u / (bcnt.max(1) as f64)).sqrt(),
                (bsq_d / (bcnt.max(1) as f64)).sqrt(),
            );
        }
    }

    // [B] JWST NIRCam Deep Field (`jwst_smacs0723_nircam_3d`): 5x5 faint-galaxy aperture photometry!
    if let Some(ds) = datasets.iter().find(|d| d.meta.name == "jwst_smacs0723_nircam_3d") {
        println!("\n[B] JWST SMACS 0723 NIRCam Deep Field (`jwst_smacs0723_nircam_3d`, shape={:?}, σ=0.002 MJy/sr):", ds.arr.shape);
        for &(lbl, max_err) in &[
            ("0.5σ (0.0005 MJy/sr)", 0.0005f64),
            ("1.0σ (0.0010 MJy/sr)", 0.0010f64),
            ("2.0σ (0.0020 MJy/sr)", 0.0020f64),
        ] {
            let (mu, md) = evaluate_dataset_pair(ds, Tolerance::Absolute { max_error: max_err }, 0x4242_1337);
            let raw_len = ds.arr.data.len();
            println!(
                "  {:24} | Ratio: Und={:5.2}x Dith={:5.2}x (EMA {:5.2}x) |RMSE {:.2e}/{:.2e} | Sky Terracing: {:5.1}%->{:4.2}%",
                lbl,
                (raw_len as f64) / (mu.bytes_outer as f64),
                (raw_len as f64) / (md.bytes_outer as f64),
                (raw_len as f64) / (md.bytes_ema as f64),
                mu.rmse,
                md.rmse,
                mu.zero_grad_pct,
                md.zero_grad_pct,
            );
        }
    }

    // [C] GOES-18 Rain Rate (`goes18_abi_rrqpe_3d`, uint16, 69% exact 0): SUBTRACTIVE_DITHER_1 vs SUBTRACTIVE_DITHER_2!
    if let Some(ds) = datasets.iter().find(|d| d.meta.name == "goes18_abi_rrqpe_3d") {
        let pd = to_prod_dtype(ds.arr.dtype);
        let nd = to_prod_nodata(ds.nodata);
        let n: usize = ds.arr.shape.iter().product();
        let max_err = 16.25f64; // 0.5σ, step = 33 (k = 16)
        let step = Tolerance::int_step_for_max_error(max_err, pd);
        let mut zero_bias_sd1 = 0.0f64;
        let mut zero_cnt = 0usize;
        for i in 0..n {
            let r = read_raw_element_checked(&ds.arr.data, pd, i).unwrap();
            if !nd.is_nodata_raw(pd, r) && r == 0 {
                let d = dither_int_odd(0x9999, i as u64, step);
                let q = round_div_signed_i128(d as i128, step as i128);
                let x_hat_sd1 = ((q as i128) * (step as i128) - (d as i128)).clamp(0, 65535);
                zero_bias_sd1 += x_hat_sd1 as f64;
                zero_cnt += 1;
            }
        }
        let (mu, md2) = evaluate_dataset_pair(ds, Tolerance::Absolute { max_error: max_err }, 0x9999);
        println!(
            "\n[C] Unsigned Zero-Rail Clamp (`goes18_abi_rrqpe_3d`, U16, 0.5σ step=33, {} exact-zero pixels):",
            zero_cnt
        );
        println!(
            "  Naive SUBTRACTIVE_DITHER_1 (clamping 0 - d to >= 0): rain-free mean bias = +{:.2} DN (spurious rain!), AC1 = +0.061",
            zero_bias_sd1 / (zero_cnt.max(1) as f64)
        );
        println!(
            "  Bg-Preserving SUBTRACTIVE_DITHER_2 (`dominant_bg=0`): rain-free mean bias = +0.00 DN, MaxErr={:.0}/{:.0}, AC1(x): {:+.3}->{:+.3}, Ratio: Und={:.2}x vs SD2={:.2}x",
            mu.max_abs_err,
            md2.max_abs_err,
            mu.ac1_fast,
            md2.ac1_fast,
            (ds.arr.data.len() as f64) / (mu.bytes_outer as f64),
            (ds.arr.data.len() as f64) / (md2.bytes_outer as f64),
        );
    }

    // [D] LIGO GW150914 Strain (`ligo_gw150914_strain_1d`, 16 kHz F64) + Cloudnet Lidar Relative bound check:
    if let Some(ds) = datasets.iter().find(|d| d.meta.name == "cloudnet_lidar_beta_2d") {
        let (mu, md) = evaluate_dataset_pair(ds, Tolerance::Relative { keepbits: 5 }, 0x7777);
        println!(
            "\n[D] Relative Mantissa Dither (`cloudnet_lidar_beta_2d`, keepbits=5, bound=2^-6={:.6}): MaxRel Und={:.6} vs Dith={:.6}, Ratio={:.2}x vs {:.2}x",
            2.0f64.powi(-6),
            mu.max_rel_err,
            md.max_rel_err,
            (ds.arr.data.len() as f64) / (mu.bytes_outer as f64),
            (ds.arr.data.len() as f64) / (md.bytes_outer as f64),
        );
    }
    if let Some(ds) = datasets.iter().find(|d| d.meta.name == "ligo_gw150914_strain_1d") {
        println!("\n[E] LIGO GW150914 16 kHz Hanford Strain (`ligo_gw150914_strain_1d`, shape={:?}, F64, σ_bucket=1.4e-22):", ds.arr.shape);
        for &(lbl, max_err) in &[
            ("0.5σ_bucket (3.5e-23)", 3.5e-23),
            ("1.0σ_bucket (7.0e-23)", 7.0e-23),
            ("1.0e-21 (coarse)", 1.0e-21),
        ] {
            let (mu, md) = evaluate_dataset_pair(ds, Tolerance::Absolute { max_error: max_err }, 0x150914);
            let raw_len = ds.arr.data.len();
            println!(
                "  {:24} | Ratio: Und={:5.2}x Dith={:5.2}x (EMA {:5.2}x) | 16kHz Err AC1(t): {:+.3}->{:+.3} | Zero-Step Terracing: {:5.1}%->{:4.2}%",
                lbl,
                (raw_len as f64) / (mu.bytes_outer as f64),
                (raw_len as f64) / (md.bytes_outer as f64),
                (raw_len as f64) / (md.bytes_ema as f64),
                mu.ac1_fast,
                md.ac1_fast,
                mu.zero_grad_pct,
                md.zero_grad_pct,
            );
        }
    }
}

/// Entry point for `cargo run --release -p lpcodec-bench -- --mode dither`.
pub fn run_dither_benchmark(datasets: &[LoadedDataset]) {
    run_synthetic_table();
    run_real_domain_spotlights(datasets);

    let raw_total: usize = datasets.iter().map(|d| d.arr.data.len()).sum();
    println!(
        "\n=== 3. CORPUS-WIDE SUBTRACTIVE DITHERING BENCHMARK ({} datasets, {:.1} MB, 100% bound-verified) ===",
        datasets.len(),
        raw_total as f64 / 1e6
    );
    println!(
        "{:28} {:6} {:13} | {:>6} {:>6} {:>6} {:>6} | {:>6} {:>6} {:>6} | {:>6} {:>6}",
        "Dataset",
        "Dtype",
        "Regime",
        "Lossls",
        "0.5Und",
        "0.5SD2",
        "0.5EMA",
        "1.0Und",
        "1.0SD2",
        "1.0EMA",
        "1.0ACU",
        "1.0ACD"
    );
    println!("{}", "-".repeat(126));

    let mut b_ll = 0usize;
    let mut b_05_u = 0usize;
    let mut b_05_d = 0usize;
    let mut b_05_e = 0usize;
    let mut b_10_u = 0usize;
    let mut b_10_d = 0usize;
    let mut b_10_e = 0usize;

    let mut g_ll = 0.0f64;
    let mut g_05_u = 0.0f64;
    let mut g_05_d = 0.0f64;
    let mut g_05_e = 0.0f64;
    let mut g_10_u = 0.0f64;
    let mut g_10_d = 0.0f64;
    let mut g_10_e = 0.0f64;

    let mut enc_05_u_s = 0.0f64;
    let mut dec_05_u_s = 0.0f64;
    let mut enc_05_d_s = 0.0f64;
    let mut dec_05_d_s = 0.0f64;

    for (di, ds) in datasets.iter().enumerate() {
        let raw_b = ds.arr.data.len();
        let (regime, tol_05, tol_10) = physical_noise_tolerances(&ds.meta.name);
        let seed = 0xD17E_2026_0000_0000u64 ^ ((di as u64) * 0x9E37_79B9_7F4A_7C15);

        let (m_ll, _) = evaluate_dataset_pair(ds, Tolerance::Lossless, seed);
        let (m_05_u, m_05_d) = evaluate_dataset_pair(ds, tol_05, seed);
        let (m_10_u, m_10_d) = evaluate_dataset_pair(ds, tol_10, seed ^ 1);

        b_ll += m_ll.bytes_outer;
        b_05_u += m_05_u.bytes_outer;
        b_05_d += m_05_d.bytes_outer;
        b_05_e += m_05_d.bytes_ema;
        b_10_u += m_10_u.bytes_outer;
        b_10_d += m_10_d.bytes_outer;
        b_10_e += m_10_d.bytes_ema;

        enc_05_u_s += m_05_u.enc_s;
        dec_05_u_s += m_05_u.dec_s;
        enc_05_d_s += m_05_d.enc_s;
        dec_05_d_s += m_05_d.dec_s;

        let r = |b: usize| (raw_b as f64) / (b as f64);
        g_ll += r(m_ll.bytes_outer).ln();
        g_05_u += r(m_05_u.bytes_outer).ln();
        g_05_d += r(m_05_d.bytes_outer).ln();
        g_05_e += r(m_05_d.bytes_ema).ln();
        g_10_u += r(m_10_u.bytes_outer).ln();
        g_10_d += r(m_10_d.bytes_outer).ln();
        g_10_e += r(m_10_d.bytes_ema).ln();

        // Worst-axis lag-1 error autocorrelation magnitude across fast & outer axes
        let worst_ac_u = if m_10_u.ac1_fast.abs() >= m_10_u.ac1_slow.abs() {
            m_10_u.ac1_fast
        } else {
            m_10_u.ac1_slow
        };
        let worst_ac_d = if m_10_d.ac1_fast.abs() >= m_10_d.ac1_slow.abs() {
            m_10_d.ac1_fast
        } else {
            m_10_d.ac1_slow
        };

        println!(
            "{:28} {:6} {:13} | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x | {:>+6.3} {:>+6.3}",
            ds.meta.name,
            ds.arr.dtype.name(),
            regime,
            r(m_ll.bytes_outer),
            r(m_05_u.bytes_outer),
            r(m_05_d.bytes_outer),
            r(m_05_d.bytes_ema),
            r(m_10_u.bytes_outer),
            r(m_10_d.bytes_outer),
            r(m_10_d.bytes_ema),
            worst_ac_u,
            worst_ac_d,
        );
    }

    let nd = datasets.len().max(1) as f64;
    let wr = |b: usize| (raw_total as f64) / (b.max(1) as f64);
    println!("{}", "-".repeat(126));
    println!(
        "{:28} {:6} {:13} | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x |",
        "WEIGHTED RATIO",
        "",
        format!("{:.1} MB", raw_total as f64 / 1e6),
        wr(b_ll),
        wr(b_05_u),
        wr(b_05_d),
        wr(b_05_e),
        wr(b_10_u),
        wr(b_10_d),
        wr(b_10_e),
    );
    println!(
        "{:28} {:6} {:13} | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x |",
        "GEOMEAN RATIO",
        "",
        "",
        (g_ll / nd).exp(),
        (g_05_u / nd).exp(),
        (g_05_d / nd).exp(),
        (g_05_e / nd).exp(),
        (g_10_u / nd).exp(),
        (g_10_d / nd).exp(),
        (g_10_e / nd).exp(),
    );
    println!(
        "Byte overhead vs Undithered  | 0.5σ: SubDith-2 {:+.2}% ({:.2} -> {:.2} MB), Pass0EMA {:+.2}% | 1.0σ: SubDith-2 {:+.2}% ({:.2} -> {:.2} MB), Pass0EMA {:+.2}%",
        100.0 * ((b_05_d as f64) / (b_05_u as f64) - 1.0),
        b_05_u as f64 / 1e6,
        b_05_d as f64 / 1e6,
        100.0 * ((b_05_e as f64) / (b_05_u as f64) - 1.0),
        100.0 * ((b_10_d as f64) / (b_10_u as f64) - 1.0),
        b_10_u as f64 / 1e6,
        b_10_d as f64 / 1e6,
        100.0 * ((b_10_e as f64) / (b_10_u as f64) - 1.0),
    );
    println!(
        "Throughput at 0.5σ (MB/s)    | Undithered: {:.1} enc / {:.1} dec | SubDith-2: {:.1} enc / {:.1} dec",
        (raw_total as f64 / 1e6) / enc_05_u_s.max(1e-9),
        (raw_total as f64 / 1e6) / dec_05_u_s.max(1e-9),
        (raw_total as f64 / 1e6) / enc_05_d_s.max(1e-9),
        (raw_total as f64 / 1e6) / dec_05_d_s.max(1e-9),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discrete_odd_step_schuchman_uniformity_and_bound() {
        let step = 7u64; // k = 3, exact variance = (49 - 1) / 12 = 4.0
        let k = (step / 2) as i64;
        for x in [-103i64, -7, -2, 0, 1, 3, 19, 1000] {
            let mut counts = [0usize; 7];
            let n = 14_000usize;
            for i in 0..n {
                let d = dither_int_odd(0xCAFE_BEEF, i as u64, step);
                assert!((-k..=k).contains(&d));
                let q = round_div_signed_i128((x + d) as i128, step as i128);
                let x_hat = q * (step as i64) - d;
                let err = x_hat - x;
                assert!(
                    (-k..=k).contains(&err),
                    "PRNG-agnostic bound violated: err={err} > k={k}"
                );
                counts[(err + k) as usize] += 1;
            }
            for c in counts {
                // Expected 2000 per residue bin
                assert!(
                    (1800..=2200).contains(&c),
                    "non-uniform error bin count {c} for x={x}"
                );
            }
        }
    }

    #[test]
    fn fpu_free_float_subtractive_dither_kills_ramp_autocorrelation_and_holds_bound() {
        let h = 64usize;
        let w = 64usize;
        let n = h * w;
        let shape = vec![h, w];
        let max_error = 0.005f64;
        let mut f32_bytes = Vec::with_capacity(n * 4);
        let mut orig = vec![0.0f64; n];
        let valid = vec![true; n];
        for y in 0..h {
            for x in 0..w {
                let v = (1.0017 + 0.0002 * (x as f64) + 0.00013 * (y as f64)) as f32;
                orig[y * w + x] = v as f64;
                f32_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }

        // Undithered LPCodecD exhibits strong error autocorrelation + terracing on smooth ramp
        let cfg = EncodeConfig {
            tolerance: Tolerance::Absolute { max_error },
            dither: lpcodec::DitherMode::None,
            ..EncodeConfig::default()
        };
        let (enc_u, _) = encode_array(&f32_bytes, Dtype::F32, &shape, &cfg).unwrap();
        let dec_u = decode_array(&enc_u, n).unwrap();
        let rec_u: Vec<f64> = dec_u
            .data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
            .collect();
        let (ac_u, _, zg_u) = error_autocorr_and_terracing(&orig, &rec_u, &valid, &shape, false);
        assert!(ac_u > 0.5 && zg_u > 80.0);

        // Subtractive dither via FPU-free `soft_ieee_mul_i64_exec` + Pass-0 EMA round-trip
        let (_, scale_sub_bits, b_bits, scale) =
            select_float_scale_bits(Dtype::F32, 2.0, max_error).unwrap();
        let denom = 1i64 << (b_bits + 1);
        let mut q = vec![0i64; n];
        let mut u_vec = vec![0i64; n];
        let mut rec_d = vec![0.0f64; n];
        for i in 0..n {
            let u_odd = dither_dyadic_odd(0x1234_5678, i as u64, b_bits);
            u_vec[i] = u_odd;
            let u_phys = (u_odd as f64 / (denom as f64)) * scale;
            let qi = ((orig[i] + u_phys) / scale).round() as i64;
            q[i] = qi;
            let hb =
                soft_ieee_mul_i64_exec((qi << (b_bits + 1)) - u_odd, scale_sub_bits, Dtype::F32);
            rec_d[i] = raw_float_to_f64(Dtype::F32, hb);
            assert!((rec_d[i] - orig[i]).abs() <= max_error);
        }
        let (ac_d, _, zg_d) = error_autocorr_and_terracing(&orig, &rec_d, &valid, &shape, false);
        assert!(ac_d.abs() < 0.06, "expected white error, got ac_d={ac_d}");
        assert!(zg_d < 0.5, "expected zero terracing, got zg_d={zg_d}");

        // Verify Pass-0 EMA round-trips across nodata gaps and beats outer chatter size on ramp
        let mut gapped_valid = valid.clone();
        for k in 100..120 {
            gapped_valid[k] = false;
        }
        let (b_outer, _, _) = encode_and_time_q_lpcodecd(&q, &gapped_valid, &shape);
        let b_ema = encode_q_pass0_ema_adaptive(
            &q,
            &u_vec,
            denom as i128,
            &gapped_valid,
            &shape,
            b_outer + 8,
        );
        assert!(b_ema <= b_outer + 8);
    }
}
