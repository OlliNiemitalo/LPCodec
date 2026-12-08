//! Draft `LPCodecD` candidate multi-dimensional array chunk encoder and decoder (not yet frozen).
//!
//! Current `LPCodecD` draft constants (subject to adjustment during formal verification and
//! `numcodecs`/Zarr v3 integration before freezing as `LPCodec1`):
//! - Magic: `b"LPCodecD"` (8 bytes)
//! - LP coefficient precision: Q4 (`COEF_SHIFT = 4`, `COEF_DIVISOR = 16`)
//! - Minimum subexponential parameter: `k_min = 0`
//! - Gap propagation: `ZeroReset` (zero divisions in predictor inner loops)
//! - Pure AR(2) + exact 2nd-order difference `(c1 = 16, c2 = 0)`
//! - Cross-channel gains up to `MAX_CHANNEL_SLICES = 16`
//! - Delta-coded `FirstAxis` / `LastAxis` per-slice `k` up to `MAX_PER_SLICE_K = 256`
//! - Per-layer `sparse_zero` and per-subchunk `dominant_bg` masks
//! - Byte-aligned independent sub-chunks with compact byte-length directory (`num_subchunks > 1`)
//! - 100% bit-exact, FPU-free decoder across `I8..U64`, `F16`, `BF16`, `F32`, `F64`

use crate::bitstream::BitWriter;
use crate::decoder::{
    BodyPass, Layer, PassHeader, SC_MODE_ALL_NODATA, SC_MODE_CONSTANT, SC_MODE_LP, SC_MODE_RAW,
    SliceKMode, SubchunkGrid, apply_ar2_forward_layer, apply_channel_forward_layer,
    peel_undiff_forward, write_ar2_coefs,
};
pub use crate::decoder::{
    ChunkDirectory, DecodedArray, MAGIC, MAX_CHANNEL_SLICES, MAX_PER_SLICE_K, decode_array,
    decode_one_subchunk, parse_chunk_directory,
};
use crate::dither::DitherMode;
use crate::dtype::{
    Dtype, NodataValue, bf16_bits_to_f64, checked_num_elements, f16_bits_to_f64, int_raw_to_signed,
    read_raw_element,
};
use crate::error::LpcodecError;
use crate::float_map::{FloatTransformMeta, float_forward_with_tolerance, float_inverse};
use crate::framing_proof::{
    assemble_chunk_frame, encode_subchunk_raw_verified, extract_subchunk_raw_verified,
};
use crate::mask::encode_mask;
use crate::ols::{Ar2Gram, fit_cross_gain, fit_cross_gain_robust};
use crate::order::{
    DimPlan, OrderStrategy, compute_strides, permute_slice, select_order_greedy_corr,
};
use crate::predictor::{Ar2Coefs, Ar2State, COEF_DIVISOR, COEF_SHIFT};
use crate::quant::{
    Tolerance, bitround_raw, int_quant_eff_width, int_quant_forward, int_quant_inverse,
};
use crate::subexp::{
    DualEntropyHist, best_signed_subexp_k, k_header_bits, signed_bit_depth, signed_subexp_len,
    wrap_sub, write_rice_esc, write_signed_subexp, write_unsigned_subexp,
};
use vstd::prelude::*;

verus! {

/// Encoder effort preset (all presets emit valid `LPCodecD` decoded by the exact same decoder).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    /// Fast O(n) correlation-based axis ordering (`GreedyCorr`).
    Fast,
    /// Default O(n^2) sequential residual greedy axis ordering (`GreedyForward`).
    Default,
    /// Exhaustive O(n!) permutation search (`Exhaustive`, up to 6D).
    Best,
}

/// Production encoder configuration for `LPCodecD` (draft, 100% bit-exact lossless).
#[derive(Debug, Clone)]
pub struct EncodeConfig {
    pub nodata: NodataValue,
    pub order_strategy: OrderStrategy,
    /// Explicit sub-chunk shape in original coordinates, or `None` for correlation-aware auto-sizing.
    pub subchunk_shape: Option<Vec<usize>>,
    /// Target element count per ND sub-chunk when `subchunk_shape` is `None`.
    pub subchunk_target_elems: usize,
    /// Number of representative sub-chunks sampled by automatic axis-order selectors (`0` = all).
    pub order_sample_subchunks: usize,
    /// Accuracy / bounded-error tolerance (defaults to `Tolerance::Lossless`, 100% bit-exact).
    pub tolerance: Tolerance,
    /// Enable bit-exact FPU-free decimal-scale detection on `f32`/`f64` sub-chunks.
    pub enable_decimal_float: bool,
    /// Enable bit-exact FPU-free `SignSplitCenteredMag` float mode on zero-crossing float sub-chunks.
    pub enable_sign_mag_float: bool,
    /// Enable correlation-aware ND sub-chunk shaping when `subchunk_shape` is `None`.
    pub enable_corr_aware_subchunk: bool,
    /// Enable per-layer `Rice(k)+Esc16` alongside `Subexp(k)` (encoder-only choice).
    pub enable_rice: bool,
    /// Enable per-slice `FirstAxis`/`LastAxis` delta-coded `k` (encoder-only choice).
    pub enable_slice_k: bool,
    /// Enable `sparse_zero` layer coding and `dominant_bg` pre-masking (encoder-only choice).
    pub enable_sparse_bg: bool,
    /// Pseudorandom `Threefry-4x32-12` subtractive dithering mode for bounded-error tolerances.
    pub dither: DitherMode,
    /// Optional override for float signed-zero (`-0.0` vs `+0.0`) preservation in `Tolerance::Absolute`.
    /// (`Tolerance::Lossless` and `Tolerance::Relative` always preserve `-0.0`; use
    /// `Tolerance::LosslessUnsignedZero` or `Tolerance::RelativeUnsignedZero` to canonicalize `-0.0 -> +0.0`.)
    pub preserve_signed_zero: Option<bool>,
    /// Keep exact `0` / `±0.0` values un-dithered (`SUBTRACTIVE_DITHER_2`, default `true`) in float `Absolute` dither.
    pub preserve_zero_in_lossy: bool,
    /// Optional non-`nodata` special scalar raw bit pattern (e.g. `0` or domain sentinel) kept 100% bit-exact in lossy modes.
    pub exact_special_bits: Option<u64>,
}

/// Summary metadata returned alongside encoded `LPCodecD` bytes.
#[derive(Debug, Clone)]
pub struct EncodeStats {
    pub chosen_plan: DimPlan,
    pub subchunk_shape: Vec<usize>,
    pub num_subchunks: usize,
    pub mode_all_nodata: usize,
    pub mode_constant: usize,
    pub mode_raw: usize,
    pub mode_lp: usize,
}

impl EncodeConfig {
    pub fn with_effort(effort: Effort) -> (res: Self)
        ensures
            res.nodata == NodataValue::None,
            res.subchunk_shape.is_none(),
            res.tolerance == Tolerance::Lossless,
            res.order_strategy == (match effort {
                Effort::Fast => OrderStrategy::GreedyCorr,
                Effort::Default => OrderStrategy::GreedyForward,
                Effort::Best => OrderStrategy::Exhaustive,
            }),
    {
        let order_strategy = match effort {
            Effort::Fast => OrderStrategy::GreedyCorr,
            Effort::Default => OrderStrategy::GreedyForward,
            Effort::Best => OrderStrategy::Exhaustive,
        };
        Self {
            nodata: NodataValue::None,
            order_strategy,
            subchunk_shape: None,
            subchunk_target_elems: 16384,
            order_sample_subchunks: 8,
            tolerance: Tolerance::Lossless,
            enable_decimal_float: true,
            enable_sign_mag_float: true,
            enable_corr_aware_subchunk: true,
            enable_rice: true,
            enable_slice_k: true,
            enable_sparse_bg: true,
            dither: DitherMode::Auto,
            preserve_signed_zero: None,
            preserve_zero_in_lossy: true,
            exact_special_bits: None,
        }
    }
}

} // verus!

impl Default for EncodeConfig {
    fn default() -> Self {
        Self::with_effort(Effort::Default)
    }
}

/// Compute a balanced ND sub-chunk shape fitting within `target_elems`.
pub(crate) fn compute_subchunk_shape(shape: &[usize], target_elems: usize) -> Vec<usize> {
    let mut sc = shape.to_vec();
    if sc.is_empty() || target_elems == usize::MAX {
        return sc;
    }
    let target = target_elems.max(1) as u128;
    loop {
        let mut prod: u128 = 1;
        let mut i = 0;
        while i < sc.len() {
            prod = prod.saturating_mul(sc[i] as u128);
            i += 1;
        }
        if prod <= target {
            break;
        }
        let mut best_axis = 0usize;
        let mut best_len = 0usize;
        let mut d = 0;
        while d < sc.len() {
            if sc[d] > best_len {
                best_len = sc[d];
                best_axis = d;
            }
            d += 1;
        }
        if best_len <= 1 {
            break;
        }
        sc[best_axis] = best_len.div_ceil(2);
    }
    sc
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Deterministic golden-ratio coprime step so `k * step mod num_elems` visits `MAX_PROBES`
/// distinct indices uniformly across every axis without power-of-two / composite-stride aliasing.
fn coprime_golden_step(num_elems: usize) -> usize {
    if num_elems <= 2 {
        return 1;
    }
    let approx = ((num_elems as f64) * 0.618_033_988_749_894_9).round() as usize;
    let base = approx.clamp(1, num_elems - 1);
    if gcd_usize(base, num_elems) == 1 {
        return base;
    }
    let mut delta = 1usize;
    while delta < num_elems {
        if base + delta < num_elems && gcd_usize(base + delta, num_elems) == 1 {
            return base + delta;
        }
        if base > delta && gcd_usize(base - delta, num_elems) == 1 {
            return base - delta;
        }
        delta += 1;
    }
    1
}

/// Robust strided lag-1 correlation probe (60th-percentile / MAD ratio) for sub-chunk shaping.
fn probe_axis_correlations(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    strides: &[usize],
    nodata: NodataValue,
    tolerance: Tolerance,
) -> Vec<f64> {
    let ndim = shape.len();
    let mut rhos = vec![0.0f64; ndim];
    let num_elems: usize = shape.iter().product();
    if ndim <= 1 || num_elems == 0 {
        return rhos;
    }

    const MAX_PROBES: usize = 4096;
    let n_probes = MAX_PROBES.min(num_elems);
    let step = if num_elems <= MAX_PROBES {
        1
    } else {
        coprime_golden_step(num_elems)
    };
    let mut global_vals: Vec<f64> = Vec::with_capacity(n_probes);
    let mut axis_diffs: Vec<Vec<f64>> = (0..ndim)
        .map(|_| Vec::with_capacity(n_probes))
        .collect();

    let int_step = if !dtype.is_float() {
        match tolerance {
            Tolerance::Absolute { max_error } => Tolerance::int_step_for_max_error(max_error, dtype),
            _ => 1,
        }
    } else {
        1
    };

    let read_f64 = |idx: usize| -> Option<f64> {
        let mut raw = read_raw_element(data, dtype, idx);
        if nodata.is_nodata_raw(dtype, raw) {
            return None;
        }
        if dtype.is_float() {
            if let Tolerance::Relative { keepbits } | Tolerance::RelativeUnsignedZero { keepbits } =
                tolerance
            {
                raw = bitround_raw(dtype, raw, keepbits);
            }
            let f = match dtype {
                Dtype::F16 => f16_bits_to_f64(raw as u16),
                Dtype::BF16 => bf16_bits_to_f64(raw as u16),
                Dtype::F32 => f32::from_bits(raw as u32) as f64,
                Dtype::F64 => f64::from_bits(raw),
                _ => 0.0,
            };
            if !f.is_finite() {
                return None;
            }
            if let Tolerance::Absolute { max_error } = tolerance
                && max_error > 0.0
                && max_error.is_finite()
            {
                let qstep = 2.0 * max_error;
                return Some((f / qstep).round() * qstep);
            }
            Some(f)
        } else if int_step > 1 {
            Some(int_quant_forward(dtype, raw, int_step) as f64)
        } else {
            Some(int_raw_to_signed(dtype, raw) as f64)
        }
    };

    let mut coord = vec![0usize; ndim];
    let mut probe = 0usize;
    let mut idx = 0usize;
    while probe < n_probes {
        if let Some(x) = read_f64(idx) {
            global_vals.push(x);
            let mut rem = idx;
            let mut d = 0;
            while d < ndim {
                coord[d] = rem / strides[d];
                rem %= strides[d];
                d += 1;
            }
            let mut d = 0;
            while d < ndim {
                if coord[d] + 1 < shape[d]
                    && let Some(y) = read_f64(idx + strides[d])
                {
                    axis_diffs[d].push((y - x).abs());
                }
                d += 1;
            }
        }
        probe += 1;
        idx += step;
        if idx >= num_elems {
            idx -= num_elems;
        }
    }

    if global_vals.len() < 4 {
        return rhos;
    }
    global_vals.sort_by(|a, b| a.total_cmp(b));
    let med = global_vals[global_vals.len() / 2];
    let mut abs_dev: Vec<f64> = global_vals.iter().map(|&v| (v - med).abs()).collect();
    abs_dev.sort_by(|a, b| a.total_cmp(b));
    let mad_global = {
        let m = abs_dev[abs_dev.len() / 2];
        if m > 0.0 {
            m
        } else {
            let q75 = global_vals[(global_vals.len() * 3) / 4];
            let q25 = global_vals[global_vals.len() / 4];
            let iqr = (q75 - q25) * 0.5;
            if iqr > 0.0 {
                iqr
            } else {
                (global_vals[global_vals.len() - 1] - global_vals[0]) * 0.25
            }
        }
    };
    if !(mad_global > 0.0) || !mad_global.is_finite() {
        return vec![1.0; ndim];
    }

    let mut d = 0;
    while d < ndim {
        let diffs = &mut axis_diffs[d];
        if diffs.len() < 4 {
            rhos[d] = 0.0;
        } else {
            diffs.sort_by(|a, b| a.total_cmp(b));
            let diff_scale = diffs[(diffs.len() * 6) / 10];
            let ratio = diff_scale / mad_global;
            rhos[d] = (1.0 - 0.5 * ratio * ratio).clamp(0.0, 1.0);
        }
        d += 1;
    }
    rhos
}

/// Correlation-aware ND sub-chunk sizing.
pub(crate) fn compute_subchunk_shape_corr_aware(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    target_elems: usize,
) -> Vec<usize> {
    compute_subchunk_shape_corr_aware_with_tolerance(
        data,
        dtype,
        shape,
        nodata,
        target_elems,
        Tolerance::Lossless,
    )
}

fn compute_subchunk_shape_corr_aware_with_tolerance(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    target_elems: usize,
    tolerance: Tolerance,
) -> Vec<usize> {
    let ndim = shape.len();
    if ndim <= 1 || target_elems == usize::MAX || shape.contains(&0) {
        return compute_subchunk_shape(shape, target_elems);
    }
    let total: u128 = shape.iter().map(|&d| d as u128).product();
    if total <= target_elems.max(1) as u128 {
        return shape.to_vec();
    }

    let strides = compute_strides(shape);
    let rhos = probe_axis_correlations(data, dtype, shape, &strides, nodata, tolerance);

    let mut weights = vec![1.0f64; ndim];
    let mut d = 0;
    while d < ndim {
        let r = rhos[d].abs();
        if r < 0.15 {
            weights[d] = 0.05;
        } else {
            let rc = r.clamp(0.15, 0.998);
            weights[d] = (1.0 / (1.0 - rc)).sqrt();
        }
        d += 1;
    }

    let target = target_elems.max(1) as u128;
    let mut sc = shape.to_vec();
    loop {
        let mut prod: u128 = 1;
        let mut i = 0;
        while i < ndim {
            prod = prod.saturating_mul(sc[i] as u128);
            i += 1;
        }
        if prod <= target {
            break;
        }
        let mut best_axis = None;
        let mut best_score = -1.0f64;
        let mut d = 0;
        while d < ndim {
            if sc[d] > 1 {
                let mut score = (sc[d] as f64) / weights[d];
                if shape[d] <= 8 && rhos[d].abs() >= 0.20 {
                    score *= 0.1;
                }
                if score > best_score {
                    best_score = score;
                    best_axis = Some(d);
                }
            }
            d += 1;
        }
        let Some(ax) = best_axis else {
            break;
        };
        sc[ax] = if sc[ax] == 2 { 1 } else { sc[ax].div_ceil(2) };
    }
    sc
}

#[inline]
fn shape_product(slice: &[usize]) -> usize {
    let mut p = 1usize;
    let mut i = 0;
    while i < slice.len() {
        p *= slice[i];
        i += 1;
    }
    p
}

fn layer_counts(vals: &[i64], valid: &[bool], eff_width: u32) -> ([u64; 65], usize) {
    let mut counts = [0u64; 65];
    let mut n_valid = 0usize;
    let mut i = 0;
    while i < vals.len() {
        if valid[i] {
            let d = signed_bit_depth(vals[i]).min(eff_width) as usize;
            counts[d] += 1;
            n_valid += 1;
        }
        i += 1;
    }
    (counts, n_valid)
}

#[inline]
fn coef_bit_cost(coefs: Ar2Coefs) -> u64 {
    if coefs.is_zero() {
        return 1;
    }
    let k = COEF_SHIFT - 1;
    let w1 = COEF_SHIFT + 2;
    let w2 = COEF_SHIFT + 1;
    let d1 = signed_bit_depth(coefs.c1 as i64).min(w1);
    let d2 = signed_bit_depth(coefs.c2 as i64).min(w2);
    1 + signed_subexp_len(d1, k, w1) as u64 + signed_subexp_len(d2, k, w2) as u64
}

fn fit_body_ar2_pair(layers: &[Layer], eff_shape: &[usize], p: usize) -> (Ar2Coefs, Ar2Coefs) {
    let axis_len = eff_shape[p];
    if axis_len < 3 {
        let z = Ar2Coefs::default();
        return (z, z);
    }
    let inner = shape_product(&eff_shape[p + 1..]);
    let block = axis_len * inner;
    let mut gram = Ar2Gram::new();
    let mut fvals = vec![0i64; axis_len];
    let mut fvalid = vec![false; axis_len];
    let mut li = 0;
    while li < layers.len() {
        let layer = &layers[li];
        let outer = layer.vals.len() / block;
        let mut o = 0;
        while o < outer {
            let base = o * block;
            let mut i = 0;
            while i < inner {
                let mut t = 0;
                while t < axis_len {
                    let idx = base + t * inner + i;
                    fvals[t] = layer.vals[idx];
                    fvalid[t] = layer.valid[idx];
                    t += 1;
                }
                gram.push_fiber(&fvals, &fvalid, true);
                i += 1;
            }
            o += 1;
        }
        li += 1;
    }
    (gram.solve(), gram.solve_robust())
}

fn fit_body_ar2(layers: &[Layer], eff_shape: &[usize], p: usize) -> Ar2Coefs {
    fit_body_ar2_pair(layers, eff_shape, p).0
}

fn fit_channel_gains_pair(layers: &[Layer], c_len: usize) -> (Vec<i32>, Vec<i32>) {
    let mut gains = vec![0i32; c_len - 1];
    let mut gains_rob = vec![0i32; c_len - 1];
    let mut prev_v = Vec::new();
    let mut prev_m = Vec::new();
    let mut cur_v = Vec::new();
    let mut cur_m = Vec::new();
    let mut c = 1;
    while c < c_len {
        prev_v.clear();
        prev_m.clear();
        cur_v.clear();
        cur_m.clear();
        let mut li = 0;
        while li < layers.len() {
            let layer = &layers[li];
            let outer = layer.vals.len() / c_len;
            let mut o = 0;
            while o < outer {
                let base = o * c_len;
                prev_v.push(layer.vals[base + c - 1]);
                prev_m.push(layer.valid[base + c - 1]);
                cur_v.push(layer.vals[base + c]);
                cur_m.push(layer.valid[base + c]);
                o += 1;
            }
            li += 1;
        }
        gains[c - 1] = fit_cross_gain(&prev_v, &prev_m, &cur_v, &cur_m);
        gains_rob[c - 1] = fit_cross_gain_robust(&prev_v, &prev_m, &cur_v, &cur_m);
        c += 1;
    }
    (gains, gains_rob)
}

fn fit_undiff_delta_ar2_pair(
    undiff: &Layer,
    axis_len: usize,
    tail_len: usize,
    eff_width: u32,
) -> (Ar2Coefs, Ar2Coefs) {
    if axis_len < 4 || axis_len * tail_len < 16 {
        let z = Ar2Coefs::default();
        return (z, z);
    }
    let mut gram = Ar2Gram::new();
    let mut fvals = vec![0i64; axis_len];
    let mut fvalid = vec![false; axis_len];
    let mut i = 0;
    while i < tail_len {
        let mut t = 0;
        while t < axis_len {
            let idx = t * tail_len + i;
            fvals[t] = undiff.vals[idx];
            fvalid[t] = undiff.valid[idx];
            t += 1;
        }
        gram.push_delta_fiber(&fvals, &fvalid, eff_width, true);
        i += 1;
    }
    (gram.solve(), gram.solve_robust())
}

fn fit_undiff_delta_ar2(
    undiff: &Layer,
    axis_len: usize,
    tail_len: usize,
    eff_width: u32,
) -> Ar2Coefs {
    fit_undiff_delta_ar2_pair(undiff, axis_len, tail_len, eff_width).0
}

#[inline]
fn slice_k_delta_len(dk: i64, k_hdr_bits: u32) -> u64 {
    let w = (k_hdr_bits + 1).max(2);
    let d = signed_bit_depth(dk).min(w);
    signed_subexp_len(d, 1.min(w - 1), w) as u64
}

/// Evaluate optimal `(use_rice, slice_mode, ks, total_bits)` for one dense residual layer
/// using a single-pass `(exponent, 3-bit mantissa)` histogram (`DualEntropyHist`) for BOTH
/// `Subexp(k)` and `Rice(k)+Esc` (`cap = 16`) with zero second sample scans.
fn choose_layer_entropy(
    layer: &Layer,
    eff_shape: &[usize],
    eff_width: u32,
    allow_rice: bool,
    allow_slice: bool,
) -> (bool, SliceKMode, Vec<u32>, u64) {
    let k_hdr = k_header_bits(eff_width, 0);
    let mut hist = DualEntropyHist::new(eff_width);
    let mut i = 0;
    while i < layer.vals.len() {
        if layer.valid[i] {
            hist.push(layer.vals[i]);
        }
        i += 1;
    }
    if hist.total() == 0 {
        return (false, SliceKMode::Single, vec![0], 0);
    }

    let layer_shape = &eff_shape[layer.start_axis..];
    let first_len = layer_shape.first().copied().unwrap_or(1);
    let last_len = layer_shape.last().copied().unwrap_or(1);
    let can_last = last_len >= 2 && last_len <= MAX_PER_SLICE_K;
    let can_first = layer_shape.len() >= 2 && first_len >= 2 && first_len <= MAX_PER_SLICE_K;
    let mode_hdr_bits: u64 = 1
        + if can_last && can_first {
            2
        } else if can_last || can_first {
            1
        } else {
            0
        };

    let ((single_sk, single_sbody), (single_rk, single_rbody)) = hist.solve_both();
    let mut best_rice = false;
    let mut best_mode = SliceKMode::Single;
    let mut best_ks = vec![single_sk];
    let mut best_total = mode_hdr_bits + k_hdr as u64 + single_sbody;

    if allow_rice {
        let rtotal_single = mode_hdr_bits + k_hdr as u64 + single_rbody;
        if rtotal_single < best_total {
            best_rice = true;
            best_mode = SliceKMode::Single;
            best_ks = vec![single_rk];
            best_total = rtotal_single;
        }
    }

    if allow_slice && can_last {
        let outer = layer.vals.len() / last_len;
        let mut sub_ks = vec![0u32; last_len];
        let mut rice_ks = vec![0u32; last_len];
        let mut sub_total = mode_hdr_bits;
        let mut rice_total = mode_hdr_bits;
        let mut prev_sub_k: Option<u32> = None;
        let mut prev_rice_k: Option<u32> = None;
        let mut c = 0;
        while c < last_len {
            hist.reset(eff_width);
            let mut o = 0;
            while o < outer {
                let idx = o * last_len + c;
                if layer.valid[idx] {
                    hist.push(layer.vals[idx]);
                }
                o += 1;
            }
            if hist.total() > 0 {
                let ((kc, bc), (rk, rb)) = hist.solve_both();
                sub_ks[c] = kc;
                let hdr_cost = match prev_sub_k {
                    None => k_hdr as u64,
                    Some(pk) => slice_k_delta_len(kc as i64 - pk as i64, k_hdr),
                };
                prev_sub_k = Some(kc);
                sub_total += hdr_cost + bc;

                rice_ks[c] = rk;
                let rhdr_cost = match prev_rice_k {
                    None => k_hdr as u64,
                    Some(pk) => slice_k_delta_len(rk as i64 - pk as i64, k_hdr),
                };
                prev_rice_k = Some(rk);
                rice_total += rhdr_cost + rb;
            }
            c += 1;
        }
        if sub_total < best_total {
            best_rice = false;
            best_mode = SliceKMode::LastAxis;
            best_ks = sub_ks;
            best_total = sub_total;
        }
        if allow_rice && rice_total < best_total {
            best_rice = true;
            best_mode = SliceKMode::LastAxis;
            best_ks = rice_ks;
            best_total = rice_total;
        }
    }

    if allow_slice && can_first {
        let inner = layer.vals.len() / first_len;
        let mut sub_ks = vec![0u32; first_len];
        let mut rice_ks = vec![0u32; first_len];
        let mut sub_total = mode_hdr_bits;
        let mut rice_total = mode_hdr_bits;
        let mut prev_sub_k: Option<u32> = None;
        let mut prev_rice_k: Option<u32> = None;
        let mut s = 0;
        while s < first_len {
            hist.reset(eff_width);
            let base = s * inner;
            let mut i = 0;
            while i < inner {
                let idx = base + i;
                if layer.valid[idx] {
                    hist.push(layer.vals[idx]);
                }
                i += 1;
            }
            if hist.total() > 0 {
                let ((kc, bc), (rk, rb)) = hist.solve_both();
                sub_ks[s] = kc;
                let hdr_cost = match prev_sub_k {
                    None => k_hdr as u64,
                    Some(pk) => slice_k_delta_len(kc as i64 - pk as i64, k_hdr),
                };
                prev_sub_k = Some(kc);
                sub_total += hdr_cost + bc;

                rice_ks[s] = rk;
                let rhdr_cost = match prev_rice_k {
                    None => k_hdr as u64,
                    Some(pk) => slice_k_delta_len(rk as i64 - pk as i64, k_hdr),
                };
                prev_rice_k = Some(rk);
                rice_total += rhdr_cost + rb;
            }
            s += 1;
        }
        if sub_total < best_total {
            best_rice = false;
            best_mode = SliceKMode::FirstAxis;
            best_ks = sub_ks;
            best_total = sub_total;
        }
        if allow_rice && rice_total < best_total {
            best_rice = true;
            best_mode = SliceKMode::FirstAxis;
            best_ks = rice_ks;
            best_total = rice_total;
        }
    }

    (best_rice, best_mode, best_ks, best_total)
}

pub(crate) fn find_dominant_background(raw: &[u64], valid: &[bool]) -> Option<(u64, usize)> {
    let mut cand = 0u64;
    let mut vote = 0usize;
    let mut n_valid = 0usize;
    let mut i = 0;
    while i < raw.len() {
        if valid[i] {
            n_valid += 1;
            if vote == 0 {
                cand = raw[i];
                vote = 1;
            } else if raw[i] == cand {
                vote += 1;
            } else {
                vote -= 1;
            }
        }
        i += 1;
    }
    if n_valid < 32 || vote == 0 {
        return None;
    }
    let mut count = 0usize;
    let mut j = 0;
    while j < raw.len() {
        if valid[j] && raw[j] == cand {
            count += 1;
        }
        j += 1;
    }
    if count * 2 > n_valid && count < n_valid {
        Some((cand, count))
    } else {
        None
    }
}

/// Untrusted heuristic oracle choosing `(body_pass, use_delta, undiff_coefs)` at pass `p` (`axis_len >= 2`).
/// All returned coefficients/gains are sanitized inside verified `lp_encode.rs` before use.
pub(crate) fn choose_pass_hint_outside(
    p: usize,
    eff_shape: &[usize],
    undiff: &Option<Layer>,
    diff_layers: &[Layer],
    eff_width: u32,
    enable_rice: bool,
    enable_slice_k: bool,
) -> (BodyPass, bool, Ar2Coefs) {
    let m = eff_shape.len();
    let axis_len = eff_shape[p];
    let tail_len = shape_product(&eff_shape[p + 1..]);
    let can_channel = p + 1 == m && axis_len <= MAX_CHANNEL_SLICES && !diff_layers.is_empty();
    let eval_homog_cost = |c: Ar2Coefs| -> u64 {
        let mut trial = diff_layers.to_vec();
        let mut li = 0;
        while li < trial.len() {
            apply_ar2_forward_layer(&mut trial[li], eff_shape, p, c, eff_width);
            li += 1;
        }
        let mut cost = coef_bit_cost(c);
        let mut li = 0;
        while li < trial.len() {
            cost += choose_layer_entropy(&trial[li], eff_shape, eff_width, enable_rice, enable_slice_k).3;
            li += 1;
        }
        cost
    };
    let eval_chan_cost = |gains: &[i32]| -> u64 {
        let mut trial_c = diff_layers.to_vec();
        let mut li = 0;
        while li < trial_c.len() {
            apply_channel_forward_layer(&mut trial_c[li], axis_len, gains, eff_width);
            li += 1;
        }
        let mut cost_c = 0u64;
        let mut gi = 0;
        while gi < gains.len() {
            let g = gains[gi];
            if g == 0 {
                cost_c += 1;
            } else {
                let d = signed_bit_depth(g as i64).min(COEF_SHIFT + 3);
                cost_c += 1 + signed_subexp_len(d, COEF_SHIFT, COEF_SHIFT + 3) as u64;
            }
            gi += 1;
        }
        let mut li = 0;
        while li < trial_c.len() {
            cost_c += choose_layer_entropy(
                &trial_c[li],
                eff_shape,
                eff_width,
                enable_rice,
                enable_slice_k,
            )
            .3;
            li += 1;
        }
        cost_c
    };

    let body_pass = if diff_layers.is_empty() {
        BodyPass::Identity
    } else if !can_channel {
        let (c_ols, c_rob) = fit_body_ar2_pair(diff_layers, eff_shape, p);
        let coefs = if c_rob != c_ols && eval_homog_cost(c_rob) < eval_homog_cost(c_ols) {
            c_rob
        } else {
            c_ols
        };
        if coefs.is_zero() {
            BodyPass::Identity
        } else {
            BodyPass::Homogeneous(coefs)
        }
    } else {
        let (c_ols, c_rob) = fit_body_ar2_pair(diff_layers, eff_shape, p);
        let cost_ols = eval_homog_cost(c_ols);
        let (coefs_h, cost_h) = if c_rob != c_ols {
            let cost_rob = eval_homog_cost(c_rob);
            if cost_rob < cost_ols {
                (c_rob, cost_rob)
            } else {
                (c_ols, cost_ols)
            }
        } else {
            (c_ols, cost_ols)
        };

        let (gains_ols, gains_rob) = fit_channel_gains_pair(diff_layers, axis_len);
        let cost_c_ols = eval_chan_cost(&gains_ols);
        let (gains, cost_c) = if gains_rob != gains_ols {
            let cost_c_rob = eval_chan_cost(&gains_rob);
            if cost_c_rob < cost_c_ols {
                (gains_rob, cost_c_rob)
            } else {
                (gains_ols, cost_c_ols)
            }
        } else {
            (gains_ols, cost_c_ols)
        };

        if cost_c < cost_h {
            BodyPass::Channel(gains)
        } else if coefs_h.is_zero() {
            BodyPass::Identity
        } else {
            BodyPass::Homogeneous(coefs_h)
        }
    };

    let mut use_delta = false;
    let mut chosen_coefs = Ar2Coefs::default();
    if let Some(u) = undiff {
        let (c_ols, c_rob) = fit_undiff_delta_ar2_pair(u, axis_len, tail_len, eff_width);
        let (mut next_u_d, body_d) =
            peel_undiff_forward(u, p, axis_len, tail_len, c_ols, eff_width);
        let (cnt_o, _) = layer_counts(&body_d.vals, &body_d.valid, eff_width);
        let mut c_delta = c_ols;
        let mut bits_d_total = coef_bit_cost(c_ols) + best_signed_subexp_k(&cnt_o, eff_width, 0).1;

        if axis_len >= 4 && c_rob != c_ols {
            let (nur, br) = peel_undiff_forward(u, p, axis_len, tail_len, c_rob, eff_width);
            let (cntr, _) = layer_counts(&br.vals, &br.valid, eff_width);
            let bitsr = coef_bit_cost(c_rob) + best_signed_subexp_k(&cntr, eff_width, 0).1;
            if bitsr < bits_d_total {
                c_delta = c_rob;
                next_u_d = nur;
                bits_d_total = bitsr;
            }
        }

        let c_d2 = Ar2Coefs {
            c1: COEF_DIVISOR,
            c2: 0,
        };
        if axis_len >= 4 && c_delta != c_d2 {
            let (nu2, b2) = peel_undiff_forward(u, p, axis_len, tail_len, c_d2, eff_width);
            let (cnt2, _) = layer_counts(&b2.vals, &b2.valid, eff_width);
            let bits2 = coef_bit_cost(c_d2) + best_signed_subexp_k(&cnt2, eff_width, 0).1;
            if bits2 < bits_d_total {
                c_delta = c_d2;
                next_u_d = nu2;
                bits_d_total = bits2;
            }
        }

        let mut anchor_valid = 0u64;
        let mut ai = 0;
        while ai < next_u_d.valid.len() {
            if next_u_d.valid[ai] {
                anchor_valid += 1;
            }
            ai += 1;
        }
        let anchor_est = if p + 1 < m {
            let next_axis_len = eff_shape[p + 1];
            let next_tail = shape_product(&eff_shape[p + 2..]);
            let mut dcounts = [0u64; 65];
            let mut n_anchors_next = 0u64;
            let mut j = 0;
            while j < next_tail {
                let mut prev: Option<i64> = None;
                let mut t = 0;
                while t < next_axis_len {
                    let idx = t * next_tail + j;
                    if next_u_d.valid[idx] {
                        let v = next_u_d.vals[idx];
                        if let Some(pv) = prev {
                            let diff = wrap_sub(v, pv, eff_width);
                            let d = signed_bit_depth(diff).min(eff_width) as usize;
                            dcounts[d] += 1;
                        } else {
                            n_anchors_next += 1;
                        }
                        prev = Some(v);
                    }
                    t += 1;
                }
                j += 1;
            }
            let (_, bits_ad) = best_signed_subexp_k(&dcounts, eff_width, 0);
            (bits_ad + n_anchors_next * (eff_width as u64)).min(anchor_valid * (eff_width as u64))
        } else {
            anchor_valid * (eff_width as u64)
        };
        let cost_delta = bits_d_total + anchor_est;

        let (c_nd_ols, c_nd_rob) = fit_body_ar2_pair(core::slice::from_ref(u), eff_shape, p);
        let mut u_nd = u.clone();
        apply_ar2_forward_layer(&mut u_nd, eff_shape, p, c_nd_ols, eff_width);
        let (cnt_nd, _) = layer_counts(&u_nd.vals, &u_nd.valid, eff_width);
        let mut c_nodelta = c_nd_ols;
        let mut cost_nodelta =
            coef_bit_cost(c_nd_ols) + best_signed_subexp_k(&cnt_nd, eff_width, 0).1;
        if c_nd_rob != c_nd_ols {
            let mut u_ndr = u.clone();
            apply_ar2_forward_layer(&mut u_ndr, eff_shape, p, c_nd_rob, eff_width);
            let (cnt_ndr, _) = layer_counts(&u_ndr.vals, &u_ndr.valid, eff_width);
            let cost_ndr =
                coef_bit_cost(c_nd_rob) + best_signed_subexp_k(&cnt_ndr, eff_width, 0).1;
            if cost_ndr < cost_nodelta {
                c_nodelta = c_nd_rob;
                cost_nodelta = cost_ndr;
            }
        }

        use_delta = cost_delta <= cost_nodelta;
        chosen_coefs = if use_delta { c_delta } else { c_nodelta };
    }
    (body_pass, use_delta, chosen_coefs)
}

/// Untrusted heuristic oracle selecting `(AllZero | Sparse | Dense)` for `write_layer_residuals`.
/// Every field of `LayerEntropyChoice` is validated/clamped inside verified `write_layer_residuals`.
pub(crate) fn choose_layer_entropy_choice(
    layer: &Layer,
    eff_shape: &[usize],
    eff_width: u32,
    k_hdr_bits: u32,
    allow_rice: bool,
    allow_slice: bool,
    allow_sparse: bool,
) -> crate::layer_entropy::LayerEntropyChoice {
    let mut n_valid = 0usize;
    let mut n_zero = 0usize;
    let mut vi = 0;
    while vi < layer.vals.len() {
        if layer.valid[vi] {
            n_valid += 1;
            if layer.vals[vi] == 0 {
                n_zero += 1;
            }
        }
        vi += 1;
    }
    if n_valid == 0 {
        return crate::layer_entropy::LayerEntropyChoice::AllZero;
    }
    if allow_sparse && n_zero == n_valid {
        return crate::layer_entropy::LayerEntropyChoice::AllZero;
    }
    let (use_rice, slice_mode, ks, dense_bits) =
        choose_layer_entropy(layer, eff_shape, eff_width, allow_rice, allow_slice);
    if allow_sparse && n_zero * 2 > n_valid && n_valid >= 16 {
        let layer_shape = &eff_shape[layer.start_axis..];
        let mut nz_mask = vec![false; layer.vals.len()];
        let mut nz_counts = [0u64; 65];
        let mut i = 0;
        while i < layer.vals.len() {
            if layer.valid[i] && layer.vals[i] != 0 {
                nz_mask[i] = true;
                let enc_v = if layer.vals[i] > 0 {
                    layer.vals[i] - 1
                } else {
                    layer.vals[i]
                };
                let d = signed_bit_depth(enc_v).min(eff_width) as usize;
                nz_counts[d] += 1;
            }
            i += 1;
        }
        let (k_nz, nz_body_bits) = best_signed_subexp_k(&nz_counts, eff_width, 0);
        let mut mask_trial = BitWriter::new();
        encode_mask(&mut mask_trial, &nz_mask, layer_shape);
        let sparse_bits = 2u64 + mask_trial.bit_len() as u64 + k_hdr_bits as u64 + nz_body_bits;
        if sparse_bits < 1u64 + dense_bits {
            return crate::layer_entropy::LayerEntropyChoice::Sparse { k_nz };
        }
    }
    crate::layer_entropy::LayerEntropyChoice::Dense {
        use_rice,
        slice_mode,
        ks,
    }
}

fn extract_subchunk_raw(
    data: &[u8],
    dtype: Dtype,
    full_shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
) -> Vec<u64> {
    let ndim = full_shape.len();
    let n = shape_product(sc_shape);
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    let mut coord = vec![0usize; ndim];
    let mut cur_off = 0usize;
    let mut d = 0;
    while d < ndim {
        cur_off += origin[d] * full_strides[d];
        d += 1;
    }
    let mut k = 0;
    while k < n {
        out.push(read_raw_element(data, dtype, cur_off));
        let mut d = ndim;
        while d > 0 {
            d -= 1;
            coord[d] += 1;
            cur_off += full_strides[d];
            if coord[d] < sc_shape[d] {
                break;
            }
            cur_off -= coord[d] * full_strides[d];
            coord[d] = 0;
        }
        k += 1;
    }
    out
}

#[allow(clippy::type_complexity)]
fn map_subchunk_values(
    raw: &[u64],
    dtype: Dtype,
    nodata: NodataValue,
    enable_decimal: bool,
    enable_sign_mag: bool,
    tolerance: Tolerance,
) -> (
    Vec<i64>,
    Vec<bool>,
    u32,
    Option<FloatTransformMeta>,
    u64,
    Vec<u64>,
    Vec<i64>,
) {
    let mut valid = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        valid.push(!nodata.is_nodata_raw(dtype, raw[i]));
        i += 1;
    }
    if dtype.is_float() {
        let (meta, vals, nan_payloads, ulp_errs) = float_forward_with_tolerance(
            raw,
            &valid,
            dtype,
            nodata,
            enable_decimal,
            tolerance,
        );
        if enable_sign_mag
            && !meta.is_decimal_scale
            && matches!(
                tolerance,
                Tolerance::Lossless
                    | Tolerance::LosslessUnsignedZero
                    | Tolerance::Relative { .. }
                    | Tolerance::RelativeUnsignedZero { .. }
            )
            && crate::float_map::screen_sign_mag_gate(raw, &valid, dtype)
                != crate::float_map::SignMagGate::OnlyTotalOrder
        {
            let (sm_tz, mag_ref, sm_vals, sm_ew) =
                crate::float_map::compute_sign_mag_hint_and_vals(raw, &valid, dtype);
            let sm_meta = FloatTransformMeta {
                is_decimal_scale: false,
                is_sign_mag: true,
                tz: sm_tz,
                e_min: 0,
                eff_width: sm_ew,
                all_nans_canonical: meta.all_nans_canonical,
                scale_bits: mag_ref,
                all_ulp_zero: true,
            };
            return (sm_vals, valid, sm_ew, Some(sm_meta), 1, nan_payloads, Vec::new());
        }
        let eff_width = meta.eff_width;
        (vals, valid, eff_width, Some(meta), 1, nan_payloads, ulp_errs)
    } else {
        let int_step = match tolerance {
            Tolerance::Absolute { max_error } => Tolerance::int_step_for_max_error(max_error, dtype),
            _ => 1,
        };
        let eff_width = int_quant_eff_width(dtype, int_step);
        let mut vals = Vec::with_capacity(raw.len());
        let mut i = 0;
        while i < raw.len() {
            vals.push(if valid[i] {
                int_quant_forward(dtype, raw[i], int_step)
            } else {
                0
            });
            i += 1;
        }
        (vals, valid, eff_width, None, int_step, Vec::new(), Vec::new())
    }
}

pub(crate) fn select_sample_tile_indices(num_tiles: usize, max_samples: usize) -> Vec<usize> {
    if num_tiles == 0 {
        return vec![];
    }
    if max_samples == 0 || num_tiles <= max_samples {
        return (0..num_tiles).collect();
    }
    let mut out = Vec::with_capacity(max_samples);
    let mut i = 0;
    while i < max_samples {
        let idx = (((i as u128) * (num_tiles as u128) + ((num_tiles / 2) as u128))
            / (max_samples as u128)) as usize;
        if out.last().copied() != Some(idx) {
            out.push(idx);
        }
        i += 1;
    }
    out
}

fn greedy_step_pass(
    undiff: &Option<(Vec<i64>, Vec<bool>, Vec<usize>)>,
    diff_layers: &[(Vec<i64>, Vec<bool>, Vec<usize>)],
    chosen_so_far: usize,
    rem_axis_idx: usize,
    eff_width: u32,
) -> (
    Option<(Vec<i64>, Vec<bool>, Vec<usize>)>,
    Vec<(Vec<i64>, Vec<bool>, Vec<usize>)>,
    u64,
) {
    let mut new_diffs = Vec::with_capacity(diff_layers.len() + 1);
    let mut extra_bits = 0u64;

    let axis_in_diff = chosen_so_far + rem_axis_idx;
    if !diff_layers.is_empty() {
        let mut gram = Ar2Gram::new();
        for (vals, valid, shape) in diff_layers {
            let axis_len = shape[axis_in_diff];
            if axis_len < 3 {
                continue;
            }
            let inner = shape_product(&shape[axis_in_diff + 1..]);
            let block = axis_len * inner;
            let outer = vals.len() / block;
            let mut fv = vec![0i64; axis_len];
            let mut fm = vec![false; axis_len];
            for o in 0..outer {
                let base = o * block;
                for i in 0..inner {
                    for t in 0..axis_len {
                        let idx = base + t * inner + i;
                        fv[t] = vals[idx];
                        fm[t] = valid[idx];
                    }
                    gram.push_fiber(&fv, &fm, true);
                }
            }
        }
        let coefs = gram.solve();
        extra_bits += coef_bit_cost(coefs);
        for (vals, valid, shape) in diff_layers {
            let mut v = vals.clone();
            let axis_len = shape[axis_in_diff];
            if axis_len >= 2 && !coefs.is_zero() {
                let inner = shape_product(&shape[axis_in_diff + 1..]);
                let block = axis_len * inner;
                let outer = v.len() / block;
                for o in 0..outer {
                    let base = o * block;
                    for i in 0..inner {
                        let mut st = Ar2State::new(coefs, eff_width);
                        for t in 0..axis_len {
                            let idx = base + t * inner + i;
                            if valid[idx] {
                                v[idx] = st.encode_valid(v[idx]);
                            } else {
                                st.on_nodata();
                            }
                        }
                    }
                }
            }
            let mut perm: Vec<usize> = (0..shape.len()).collect();
            let ax = perm.remove(axis_in_diff);
            perm.insert(chosen_so_far, ax);
            let p_vals = permute_slice(&v, shape, &perm);
            let p_valid = permute_slice(valid, shape, &perm);
            let p_shape: Vec<usize> = perm.iter().map(|&d| shape[d]).collect();
            new_diffs.push((p_vals, p_valid, p_shape));
        }
    }

    let mut next_undiff = None;
    if let Some((u_vals, u_valid, u_shape)) = undiff {
        let axis_len = u_shape[rem_axis_idx];
        let mut perm: Vec<usize> = (0..u_shape.len()).collect();
        let ax = perm.remove(rem_axis_idx);
        perm.insert(0, ax);
        let p_vals = permute_slice(u_vals, u_shape, &perm);
        let p_valid = permute_slice(u_valid, u_shape, &perm);
        let p_shape: Vec<usize> = perm.iter().map(|&d| u_shape[d]).collect();
        let tail_len = shape_product(&p_shape[1..]);

        if axis_len <= 1 {
            next_undiff = Some((p_vals, p_valid, p_shape[1..].to_vec()));
        } else {
            let layer_u = Layer {
                start_axis: 0,
                vals: p_vals,
                valid: p_valid,
            };
            let coefs = fit_undiff_delta_ar2(&layer_u, axis_len, tail_len, eff_width);
            extra_bits += coef_bit_cost(coefs);
            let (nu, body_p) =
                peel_undiff_forward(&layer_u, 0, axis_len, tail_len, coefs, eff_width);
            let mut full_b_shape = vec![1usize; chosen_so_far];
            full_b_shape.extend_from_slice(&p_shape);
            new_diffs.push((body_p.vals, body_p.valid, full_b_shape));
            next_undiff = Some((nu.vals, nu.valid, p_shape[1..].to_vec()));
        }
    }

    let mut est_bits = extra_bits;
    for (vals, valid, _) in &new_diffs {
        let (cnt, nv) = layer_counts(vals, valid, eff_width);
        if nv > 0 {
            est_bits += best_signed_subexp_k(&cnt, eff_width, 0).1;
        }
    }
    if let Some((vals, valid, _)) = &next_undiff {
        let (cnt, nv) = layer_counts(vals, valid, eff_width);
        if nv > 0 {
            est_bits += best_signed_subexp_k(&cnt, eff_width, 0).1;
        }
    }

    (next_undiff, new_diffs, est_bits)
}

fn select_order_greedy_forward(
    raw_samples: &[(Vec<u64>, Vec<usize>)],
    mapped_samples: &[(Vec<i64>, Vec<bool>, Vec<usize>, u32)],
    ndim: usize,
    dtype: Dtype,
    config: &EncodeConfig,
) -> DimPlan {
    if ndim <= 1 || mapped_samples.is_empty() {
        return DimPlan::identity(ndim);
    }

    let mut remaining: Vec<usize> = (0..ndim).collect();
    let mut chosen: Vec<usize> = Vec::with_capacity(ndim);
    let mut states: Vec<(
        Option<(Vec<i64>, Vec<bool>, Vec<usize>)>,
        Vec<(Vec<i64>, Vec<bool>, Vec<usize>)>,
        u32,
    )> = mapped_samples
        .iter()
        .map(|(v, m, s, w)| (Some((v.clone(), m.clone(), s.clone())), Vec::new(), *w))
        .collect();

    for step in 0..ndim {
        if remaining.len() == 1 {
            chosen.push(remaining.pop().unwrap());
            break;
        }
        if remaining.len() == 2 {
            let mut p1 = chosen.clone();
            p1.push(remaining[0]);
            p1.push(remaining[1]);
            let mut p2 = chosen.clone();
            p2.push(remaining[1]);
            p2.push(remaining[0]);
            let plan1 = DimPlan {
                perm: p1,
                groups: vec![1; ndim],
            };
            let plan2 = DimPlan {
                perm: p2,
                groups: vec![1; ndim],
            };
            let mut bytes1 = 0usize;
            let mut bytes2 = 0usize;
            for (raw, sc_shape) in raw_samples {
                bytes1 += crate::lp_encode::encode_one_subchunk_for_order_trial(
                    raw, sc_shape, &plan1, dtype, config,
                );
                bytes2 += crate::lp_encode::encode_one_subchunk_for_order_trial(
                    raw, sc_shape, &plan2, dtype, config,
                );
            }
            let greedy_plan = if bytes2 < bytes1 { plan2 } else { plan1 };
            let greedy_bytes = bytes1.min(bytes2);
            let corr_samples: Vec<(Vec<i64>, Vec<bool>, Vec<usize>)> = mapped_samples
                .iter()
                .map(|(v, m, s, _)| (v.clone(), m.clone(), s.clone()))
                .collect();
            let corr_plan = select_order_greedy_corr(&corr_samples, ndim);
            if corr_plan.perm != greedy_plan.perm {
                let mut corr_bytes = 0usize;
                for (raw, sc_shape) in raw_samples {
                    corr_bytes += crate::lp_encode::encode_one_subchunk_for_order_trial(
                        raw, sc_shape, &corr_plan, dtype, config,
                    );
                }
                if corr_bytes < greedy_bytes {
                    return corr_plan;
                }
            }
            return greedy_plan;
        }

        let mut best_ci = 0usize;
        let mut best_cost = u64::MAX;
        let mut best_next_states = None;

        for ci in 0..remaining.len() {
            let mut total_cost = 0u64;
            let mut trial_states = Vec::with_capacity(states.len());
            for (u, diffs, w) in &states {
                let (nu, nd, cost) = greedy_step_pass(u, diffs, step, ci, *w);
                total_cost = total_cost.saturating_add(cost);
                trial_states.push((nu, nd, *w));
            }
            if total_cost < best_cost {
                best_cost = total_cost;
                best_ci = ci;
                best_next_states = Some(trial_states);
            }
        }

        chosen.push(remaining.remove(best_ci));
        if let Some(ns) = best_next_states {
            states = ns;
        }
    }

    DimPlan {
        perm: chosen,
        groups: vec![1; ndim],
    }
}

fn select_order_exhaustive(
    raw_samples: &[(Vec<u64>, Vec<usize>)],
    ndim: usize,
    dtype: Dtype,
    config: &EncodeConfig,
) -> DimPlan {
    if ndim <= 1 || raw_samples.is_empty() {
        return DimPlan::identity(ndim);
    }
    if ndim > 6 {
        let mapped: Vec<_> = raw_samples
            .iter()
            .map(|(r, s)| {
                let (v, m, w, _, _, _, _) = map_subchunk_values(
                    r,
                    dtype,
                    config.nodata,
                    config.enable_decimal_float,
                    config.enable_sign_mag_float,
                    config.tolerance,
                );
                (v, m, s.clone(), w)
            })
            .collect();
        return select_order_greedy_forward(raw_samples, &mapped, ndim, dtype, config);
    }

    let perms = DimPlan::all_permutations(ndim);
    let mut best_plan = DimPlan::identity(ndim);
    let mut best_bits = usize::MAX;

    for plan in perms {
        let mut total_bytes = 0usize;
        for (raw, sc_shape) in raw_samples {
            total_bytes += crate::lp_encode::encode_one_subchunk_for_order_trial(
                raw, sc_shape, &plan, dtype, config,
            );
        }
        if total_bytes < best_bits {
            best_bits = total_bytes;
            best_plan = plan;
        }
    }
    best_plan
}

/// Untrusted heuristic subchunk-shape proposer (clamped inside verified `encode_array_lossless`).
pub(crate) fn choose_subchunk_shape_outside(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    target_elems: usize,
    corr_aware: bool,
) -> Vec<usize> {
    if corr_aware {
        compute_subchunk_shape_corr_aware_with_tolerance(
            data,
            dtype,
            shape,
            nodata,
            target_elems,
            Tolerance::Lossless,
        )
    } else {
        compute_subchunk_shape(shape, target_elems)
    }
}

/// Quasi-random tile sampler using `coprime_golden_step` so small sample budgets (e.g. 6 tiles)
/// spread across all axes of a multi-dimensional tile grid instead of aliasing on power-of-two strides.
fn select_sample_tile_indices_spread(num_tiles: usize, max_samples: usize) -> Vec<usize> {
    if num_tiles == 0 {
        return vec![];
    }
    if max_samples == 0 || num_tiles <= max_samples {
        return (0..num_tiles).collect();
    }
    let step = coprime_golden_step(num_tiles);
    let mut out = Vec::with_capacity(max_samples);
    let mut idx = step / 2;
    let mut i = 0;
    while i < max_samples {
        out.push(idx);
        idx += step;
        if idx >= num_tiles {
            idx -= num_tiles;
        }
        i += 1;
    }
    out.sort_unstable();
    out
}

/// Untrusted heuristic axis-order proposer (validated inside verified `encode_array_lossless`).
pub(crate) fn choose_order_plan_outside(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    sc_shape: &[usize],
    nodata: NodataValue,
    config: &EncodeConfig,
) -> DimPlan {
    let ndim = shape.len();
    let full_strides = compute_strides(shape);
    let Ok(grid) = SubchunkGrid::new(shape, sc_shape) else {
        return DimPlan::identity(ndim);
    };
    let mut cfg = config.clone();
    cfg.nodata = nodata;
    cfg.tolerance = Tolerance::Lossless;
    match &cfg.order_strategy {
        OrderStrategy::Fixed(p) => p.clone(),
        OrderStrategy::GreedyCorr => {
            let idxs = select_sample_tile_indices_spread(
                grid.total_tiles(),
                cfg.order_sample_subchunks,
            );
            let mut samples = Vec::with_capacity(idxs.len());
            for idx in idxs {
                let (origin, clipped) = grid.tile_at(idx);
                let raw = extract_subchunk_raw(data, dtype, shape, &full_strides, &origin, &clipped);
                let (vals, valid, _, _, _, _, _) = map_subchunk_values(
                    &raw,
                    dtype,
                    cfg.nodata,
                    cfg.enable_decimal_float,
                    cfg.enable_sign_mag_float,
                    Tolerance::Lossless,
                );
                if valid.iter().any(|&v| v) {
                    samples.push((vals, valid, clipped));
                }
            }
            select_order_greedy_corr(&samples, ndim)
        }
        OrderStrategy::GreedyForward => {
            let idxs = select_sample_tile_indices_spread(
                grid.total_tiles(),
                cfg.order_sample_subchunks,
            );
            let mut raw_samples = Vec::with_capacity(idxs.len());
            let mut mapped_samples = Vec::with_capacity(idxs.len());
            for idx in idxs {
                let (origin, clipped) = grid.tile_at(idx);
                let raw = extract_subchunk_raw(data, dtype, shape, &full_strides, &origin, &clipped);
                let (vals, valid, eff_w, _, _, _, _) = map_subchunk_values(
                    &raw,
                    dtype,
                    cfg.nodata,
                    cfg.enable_decimal_float,
                    cfg.enable_sign_mag_float,
                    Tolerance::Lossless,
                );
                if valid.iter().any(|&v| v) {
                    raw_samples.push((raw, clipped.clone()));
                    mapped_samples.push((vals, valid, clipped, eff_w));
                }
            }
            select_order_greedy_forward(&raw_samples, &mapped_samples, ndim, dtype, &cfg)
        }
        OrderStrategy::Exhaustive => {
            let idxs = select_sample_tile_indices_spread(
                grid.total_tiles(),
                cfg.order_sample_subchunks,
            );
            let mut samples = Vec::with_capacity(idxs.len());
            for idx in idxs {
                let (origin, clipped) = grid.tile_at(idx);
                let raw = extract_subchunk_raw(data, dtype, shape, &full_strides, &origin, &clipped);
                samples.push((raw, clipped));
            }
            select_order_exhaustive(&samples, ndim, dtype, &cfg)
        }
    }
}

verus! {

enum AbsTolBoundary {
    IntStep(u64),
    FloatBits(u64),
}

/// Verified FPU-free validation and conversion of `Tolerance::Absolute { max_error }` directly
/// from `max_error`'s IEEE-754 bits (`f64::to_bits`), with zero `external_body` here and exact
/// postconditions tying `IntStep(step)` and `FloatBits(clean_bits)` to `max_error`!
fn validate_abs_tolerance_boundary(
    dtype: Dtype,
    max_error: f64,
) -> (res: Result<AbsTolBoundary, LpcodecError>)
    ensures
        !crate::quant::abs_tol_is_valid_f64_spec(max_error) ==> res.is_err(),
        crate::quant::abs_tol_is_valid_f64_spec(max_error) ==> res.is_ok(),
        match res {
            Ok(AbsTolBoundary::IntStep(step)) => {
                let clean_bits = vstd::float::FloatBitsProperties::to_bits_abs_spec(&max_error);
                crate::quant::abs_tol_is_valid_f64_spec(max_error)
                && !dtype.is_float_spec()
                && step == crate::quant::int_step_from_f64_bits_spec(clean_bits, dtype)
                && crate::quant::int_step_valid_for_dtype_spec(dtype, step)
                && 1u64 <= step && step <= dtype.width_mask_spec()
                && ((step / 2) as int) * (vstd::arithmetic::power2::pow2(1074nat) as int)
                    <= crate::quant::float_scaled_int_spec(Dtype::F64, clean_bits)
            }
            Ok(AbsTolBoundary::FloatBits(bits)) => {
                let clean_bits = vstd::float::FloatBitsProperties::to_bits_abs_spec(&max_error);
                crate::quant::abs_tol_is_valid_f64_spec(max_error)
                && dtype.is_float_spec()
                && bits == clean_bits
                && crate::quant::float_is_finite_spec(Dtype::F64, bits)
                && !crate::quant::float_sign_bit_spec(Dtype::F64, bits)
            }
            Err(_) => !crate::quant::abs_tol_is_valid_f64_spec(max_error),
        },
{
    let bits = crate::quant::f64_to_bits_exec(max_error);
    let abs_b = bits & 0x7FFF_FFFF_FFFF_FFFFu64;
    let neg = (bits >> 63) != 0;
    proof {
        assert((bits & 0x7FFF_FFFF_FFFF_FFFFu64)
            == (if bits >= 0x8000_0000_0000_0000u64 { sub(bits, 0x8000_0000_0000_0000u64) } else { bits })
            && ((bits >> 63u32) != 0u64) == (bits >= 0x8000_0000_0000_0000u64))
            by (bit_vector);
    }
    if abs_b >= 0x7FF0_0000_0000_0000u64 || (neg && abs_b != 0) {
        return Err(LpcodecError::InvalidConfig(
            "Tolerance::Absolute requires finite max_error >= 0",
        ));
    }
    if dtype.is_float() {
        proof {
            assert(abs_b < 0x7FF0_0000_0000_0000u64
                ==> ((abs_b >> 52u32) & 0x7FFu64) < 0x7FFu64
                    && (abs_b & (1u64 << 63u32)) == 0u64)
                by (bit_vector);
        }
        Ok(AbsTolBoundary::FloatBits(abs_b))
    } else {
        let step = crate::quant::int_step_from_f64_bits(abs_b, dtype);
        proof {
            crate::quant::lemma_int_step_from_f64_bits_sound(abs_b, dtype);
        }
        Ok(AbsTolBoundary::IntStep(step))
    }
}

/// Shape, byte-length, subchunk-shape, and axis-plan preconditions (independent of `tolerance`)
/// under which `encode_array` is guaranteed to succeed.
pub open spec fn valid_encode_input_shape_spec(
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    config: EncodeConfig,
) -> bool {
    let ndim = shape.len();
    let num_elems = crate::dtype::shape_prod_spec(shape, ndim as int);
    let bw = dtype.byte_width_spec() as nat;
    ndim <= 15
        && (forall|d: int| 0 <= d < ndim ==> #[trigger] shape[d] <= u32::MAX as usize)
        && data.len() == num_elems * bw
        && data.len() <= (usize::MAX / 16) as nat
        && data.len() < u32::MAX as nat
        && 153 + 5 * num_elems + data.len() <= (usize::MAX / 8) as nat
        && match config.subchunk_shape {
            None => true,
            Some(sc) => sc@.len() == ndim
                && forall|d: int| 0 <= d < ndim ==> (
                    #[trigger] sc@[d] <= u32::MAX as usize
                    && (num_elems > 0 ==> sc@[d] >= 1)
                ),
        }
        && match config.order_strategy {
            crate::order::OrderStrategy::Fixed(p) => p.wf(ndim),
            _ => true,
        }
}

/// Open specification predicate characterizing every valid input (across ALL THREE tolerance
/// modes: `Lossless`, `Relative`, and `Absolute`) for which `encode_array` is **mathematically
/// guaranteed to succeed (`res.is_ok()`)** and satisfy its proved size and accuracy theorems.
pub open spec fn valid_encode_input(
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    config: EncodeConfig,
) -> bool {
    valid_encode_input_shape_spec(data, dtype, shape, config)
        && match config.tolerance {
            Tolerance::Lossless => true,
            Tolerance::LosslessUnsignedZero => dtype.is_float_spec(),
            Tolerance::Relative { .. } | Tolerance::RelativeUnsignedZero { .. } => dtype.is_float_spec(),
            Tolerance::Absolute { max_error } => crate::quant::abs_tol_is_valid_f64_spec(max_error),
        }
}

/// Open specification predicate characterizing every valid lossless input for which
/// `encode_array` is **mathematically guaranteed to succeed (`res.is_ok()`)** and satisfy
/// the proved worst-case compressed size bound and bit-exact round-trip theorem.
pub open spec fn valid_lossless_encode_input(
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    config: EncodeConfig,
) -> bool {
    matches!(config.tolerance, Tolerance::Lossless)
        && valid_encode_input_shape_spec(data, dtype, shape, config)
}

/// Encode an arbitrary ND C-contiguous little-endian array into a self-describing `LPCodecD` (draft) chunk.
///
/// Formally verified across ALL THREE tolerance modes (totality, worst-case compressed size bound,
/// and exact bit-exact or bounded-error reconstruction):
pub fn encode_array(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        valid_encode_input(data@, dtype, shape@, *config) ==> res.is_ok(),
        valid_lossless_encode_input(data@, dtype, shape@, *config) ==> res.is_ok(),
        match res {
            Ok((encoded, stats)) => {
                let num_elems_nat = crate::dtype::shape_prod_spec(shape@, shape@.len() as int);
                num_elems_nat <= usize::MAX as nat
                && encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                && (num_elems_nat == 0 ==> stats.num_subchunks == 0)
                && (num_elems_nat > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems_nat)
            }
            Err(_) => true,
        },
        match config.tolerance {
            Tolerance::Lossless => match res {
                Ok((encoded, stats)) => {
                    crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                    && ({
                        let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                        encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                        && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                        && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                        && (num_elems == 0 ==> stats.num_subchunks == 0)
                        && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                        && crate::decoder::spec_decode_array(encoded@, num_elems)
                            == Some((dtype, shape@, data@))
                        && forall|max_elems: usize|
                            #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                            max_elems >= num_elems ==>
                                crate::decoder::spec_decode_array(encoded@, max_elems)
                                    == Some((dtype, shape@, data@))
                    })
                }
                Err(_) => true,
            },
            Tolerance::LosslessUnsignedZero => match res {
                Ok((encoded, _stats)) => {
                    dtype.is_float_spec()
                    && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                    && ({
                        let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                        let bw = dtype.byte_width_spec() as int;
                        let nd = config.nodata.normalize_for_dtype_spec(dtype);
                        match crate::decoder::spec_decode_array(encoded@, num_elems) {
                            Some((d_dt, d_sh, dec_bytes)) => {
                                d_dt == dtype
                                && d_sh == shape@
                                && dec_bytes.len() == data@.len()
                                && (forall|max_elems: usize|
                                    #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                    max_elems >= num_elems ==>
                                        crate::decoder::spec_decode_array(encoded@, max_elems)
                                            == Some((dtype, shape@, dec_bytes)))
                                && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                    0 <= i < num_elems as int ==> ({
                                        let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                        let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                        r1 == (if nd.is_nodata_raw_spec(dtype, r0) {
                                            r0
                                        } else {
                                            crate::quant::canonicalize_float_zero_raw_spec(dtype, r0)
                                        })
                                    }))
                            }
                            None => false,
                        }
                    })
                }
                Err(_) => true,
            },
            Tolerance::Relative { keepbits } => match res {
                Ok((encoded, _stats)) => {
                    dtype.is_float_spec()
                    && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                    && ({
                        let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                        let bw = dtype.byte_width_spec() as int;
                        let nd = config.nodata.normalize_for_dtype_spec(dtype);
                        match crate::decoder::spec_decode_array(encoded@, num_elems) {
                            Some((d_dt, d_sh, dec_bytes)) => {
                                d_dt == dtype
                                && d_sh == shape@
                                && dec_bytes.len() == data@.len()
                                && (forall|max_elems: usize|
                                    #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                    max_elems >= num_elems ==>
                                        crate::decoder::spec_decode_array(encoded@, max_elems)
                                            == Some((dtype, shape@, dec_bytes)))
                                && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                    0 <= i < num_elems as int ==> crate::quant::float_rel_elem_ok(
                                        dtype,
                                        nd,
                                        crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                                        crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw),
                                        keepbits,
                                    ))
                            }
                            None => false,
                        }
                    })
                }
                Err(_) => true,
            },
            Tolerance::RelativeUnsignedZero { keepbits } => match res {
                Ok((encoded, _stats)) => {
                    dtype.is_float_spec()
                    && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                    && ({
                        let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                        let bw = dtype.byte_width_spec() as int;
                        let nd = config.nodata.normalize_for_dtype_spec(dtype);
                        match crate::decoder::spec_decode_array(encoded@, num_elems) {
                            Some((d_dt, d_sh, dec_bytes)) => {
                                d_dt == dtype
                                && d_sh == shape@
                                && dec_bytes.len() == data@.len()
                                && (forall|max_elems: usize|
                                    #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                    max_elems >= num_elems ==>
                                        crate::decoder::spec_decode_array(encoded@, max_elems)
                                            == Some((dtype, shape@, dec_bytes)))
                                && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                    0 <= i < num_elems as int ==> ({
                                        let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                        let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                        crate::quant::float_rel_elem_ok(
                                            dtype,
                                            nd,
                                            if nd.is_nodata_raw_spec(dtype, r0) {
                                                r0
                                            } else {
                                                crate::quant::canonicalize_float_zero_raw_spec(dtype, r0)
                                            },
                                            r1,
                                            keepbits,
                                        )
                                    }))
                            }
                            None => false,
                        }
                    })
                }
                Err(_) => true,
            },
            Tolerance::Absolute { max_error } => {
                (!crate::quant::abs_tol_is_valid_f64_spec(max_error) ==> res.is_err())
                && match res {
                    Ok((encoded, _stats)) => {
                        let clean_bits = vstd::float::FloatBitsProperties::to_bits_abs_spec(&max_error);
                        crate::quant::abs_tol_is_valid_f64_spec(max_error)
                        && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                        && ({
                            let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                            let bw = dtype.byte_width_spec() as int;
                            let nd = config.nodata.normalize_for_dtype_spec(dtype);
                            match crate::decoder::spec_decode_array(encoded@, num_elems) {
                                Some((d_dt, d_sh, dec_bytes)) => {
                                    d_dt == dtype
                                    && d_sh == shape@
                                    && dec_bytes.len() == data@.len()
                                    && (forall|max_elems: usize|
                                        #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                        max_elems >= num_elems ==>
                                            crate::decoder::spec_decode_array(encoded@, max_elems)
                                                == Some((dtype, shape@, dec_bytes)))
                                    && (if dtype.is_float_spec() {
                                        crate::quant::float_is_finite_spec(Dtype::F64, clean_bits)
                                        && !crate::quant::float_sign_bit_spec(Dtype::F64, clean_bits)
                                        && forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                            0 <= i < num_elems as int ==> crate::quant::float_abs_elem_ok(
                                                dtype,
                                                nd,
                                                crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                                                crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw),
                                                clean_bits,
                                            )
                                    } else {
                                        let step = crate::quant::int_step_from_f64_bits_spec(clean_bits, dtype);
                                        crate::quant::int_step_valid_for_dtype_spec(dtype, step)
                                        && 1u64 <= step && step <= dtype.width_mask_spec()
                                        && ((step / 2) as int) * (vstd::arithmetic::power2::pow2(1074nat) as int)
                                            <= crate::quant::float_scaled_int_spec(Dtype::F64, clean_bits)
                                        && forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                            0 <= i < num_elems as int ==> crate::quant::int_abs_elem_ok(
                                                dtype,
                                                nd,
                                                crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                                                crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw),
                                                step,
                                            )
                                    })
                                }
                                None => false,
                            }
                        })
                    }
                    Err(_) => true,
                }
            },
        },
{
    match config.tolerance {
        Tolerance::Lossless => crate::lp_encode::encode_array_lossless(data, dtype, shape, config),
        Tolerance::LosslessUnsignedZero => {
            crate::lp_encode::encode_array_lossless_unsigned_zero_verified(data, dtype, shape, config)
        }
        Tolerance::Relative { keepbits } => {
            crate::lp_encode::encode_array_relative_verified(data, dtype, shape, config, keepbits)
        }
        Tolerance::RelativeUnsignedZero { keepbits } => {
            crate::lp_encode::encode_array_relative_unsigned_zero_verified(
                data, dtype, shape, config, keepbits,
            )
        }
        Tolerance::Absolute { max_error } => {
            let b = validate_abs_tolerance_boundary(dtype, max_error)?;
            match b {
                AbsTolBoundary::IntStep(step) => {
                    crate::lp_encode::encode_array_int_abs_verified(data, dtype, shape, config, step)
                }
                AbsTolBoundary::FloatBits(bits) => {
                    crate::lp_encode::encode_array_float_abs_verified(data, dtype, shape, config, bits)
                }
            }
        }
    }
}

/// **PUBLIC END-TO-END DEDUCTIVE ROUND-TRIP THEOREM**:
/// Composes `encode_array`'s postcondition with `decode_array`'s strict two-sided soundness +
/// completeness (`Ok(dec) ==> spec_decode_array == Some(...)` AND `Err(_) ==> spec_decode_array.is_none()`):
/// any chunk produced by lossless `encode_array` MUST decode via `decode_array` without error
/// (`dec_res.is_ok()`) to the exact original `(dtype, shape, data)` bit-for-bit!
pub proof fn lemma_encode_decode_lossless_roundtrip(
    encoded: Seq<u8>,
    dec_res: Result<DecodedArray, LpcodecError>,
    dtype: Dtype,
    shape: Seq<usize>,
    data: Seq<u8>,
    num_elems: usize,
    max_elements: usize,
)
    requires
        max_elements >= num_elems,
        crate::decoder::spec_decode_array(encoded, num_elems) == Some((dtype, shape, data)),
        match dec_res {
            Ok(arr) => crate::decoder::spec_decode_array(encoded, max_elements)
                == Some((arr.dtype, arr.shape@, arr.data@)),
            Err(_) => crate::decoder::spec_decode_array(encoded, max_elements).is_none(),
        },
    ensures
        dec_res.is_ok(),
        dec_res.unwrap().dtype == dtype,
        dec_res.unwrap().shape@ == shape,
        dec_res.unwrap().data@ == data,
{
    crate::decoder::lemma_spec_decode_array_max_elems_monotone(encoded, num_elems, max_elements);
}

/// Verified end-to-end `exec` composition of `encode_array` followed by `decode_array`
/// (empty `requires` — validates lossless config and `max_elements` at runtime):
/// machine-checked by Verus that:
/// 1. Whenever `valid_lossless_encode_input` and `num_elems <= max_elements` hold, `res.is_ok()`!
/// 2. `decode_array(&encoded, max_elements).unwrap()` NEVER panics or returns `Err`, and recovers
///    `dec.dtype == dtype`, `dec.shape@ == shape@`, `dec.data@ == data@`!
pub fn encode_then_decode_lossless_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    max_elements: usize,
) -> (res: Result<(Vec<u8>, DecodedArray), LpcodecError>)
    ensures
        (valid_lossless_encode_input(data@, dtype, shape@, *config)
            && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= max_elements as nat)
            ==> res.is_ok(),
        match res {
            Ok((_encoded, dec)) => {
                matches!(config.tolerance, Tolerance::Lossless)
                && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= max_elements as nat
                && dec.dtype == dtype
                && dec.shape@ == shape@
                && dec.data@ == data@
            }
            Err(_) => true,
        },
{
    if !matches!(config.tolerance, Tolerance::Lossless) {
        return Err(LpcodecError::InvalidConfig(
            "encode_then_decode_lossless_verified requires Tolerance::Lossless",
        ));
    }
    proof {
        if valid_lossless_encode_input(data@, dtype, shape@, *config) {
            let bw_n = dtype.byte_width_spec() as nat;
            let ne_n = crate::dtype::shape_prod_spec(shape@, shape@.len() as int);
            assert(ne_n <= data@.len()) by (nonlinear_arith)
                requires data@.len() == ne_n * bw_n, bw_n >= 1;
            assert(ne_n <= usize::MAX as nat);
        }
    }
    let num_elems = crate::dtype::checked_num_elements(shape)?;
    if num_elems > max_elements {
        return Err(LpcodecError::ElementLimitExceeded {
            requested: num_elems,
            limit: max_elements,
        });
    }
    let (encoded, _stats) = encode_array(data, dtype, shape, config)?;
    let dec_res = decode_array(encoded.as_slice(), max_elements);
    proof {
        lemma_encode_decode_lossless_roundtrip(
            encoded@, dec_res, dtype, shape@, data@, num_elems, max_elements,
        );
    }
    Ok((encoded, dec_res.unwrap()))
}

} // verus!

