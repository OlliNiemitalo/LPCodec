//! Frozen `LPCodec1` multi-dimensional array chunk encoder and decoder.
//!
//! Frozen `LPCodec1` wire format constants (see `docs/lpcodec1_spec.md`):
//! - Magic: `b"LPCodec1"` (8 bytes)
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

/// Encoder effort preset (all presets emit valid `LPCodec1` decoded by the exact same decoder).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    /// Fast O(n) correlation-based axis ordering (`GreedyCorr`).
    Fast,
    /// Default O(n^2) sequential residual greedy axis ordering (`GreedyForward`).
    Default,
    /// Exhaustive O(n!) permutation search (`Exhaustive`, up to 6D).
    Best,
}

/// Production encoder configuration for `LPCodec1` (defaults to 100% bit-exact lossless).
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
    /// Number of worker threads for parallel sub-chunk encoding (`0` = automatic `available_parallelism()`, `1` = single-threaded).
    pub num_threads: usize,
}

/// Summary metadata returned alongside encoded `LPCodec1` bytes.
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
            num_threads: 0,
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
    if let Some(k0) = valid_true_suffix_start(valid) {
        let n_valid = vals.len() - k0;
        for &v in &vals[k0..] {
            let d = signed_bit_depth(v).min(eff_width) as usize;
            counts[d] += 1;
        }
        return (counts, n_valid);
    }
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

#[inline]
fn all_true(valid: &[bool]) -> bool {
    valid.iter().all(|&b| b)
}

#[inline]
fn all_false(valid: &[bool]) -> bool {
    valid.iter().all(|&b| !b)
}

/// If `valid` consists of `k0` leading `false` entries followed exclusively by `true` entries
/// (`valid[0..k0]` all `false` and `valid[k0..]` all `true`), returns `Some(k0)` (`0 <= k0 <= valid.len()`).
/// Every delta-peeled residual layer `body_p` on a valid-only sub-chunk satisfies this with `k0 == tail_p`.
#[inline]
fn valid_true_suffix_start(valid: &[bool]) -> Option<usize> {
    let n = valid.len();
    let mut k0 = 0usize;
    while k0 < n && !valid[k0] {
        k0 += 1;
    }
    if all_true(&valid[k0..]) {
        Some(k0)
    } else {
        None
    }
}

fn fit_body_ar2_pair(
    layers: &[Layer],
    eff_shape: &[usize],
    p: usize,
    eff_width: u32,
) -> (Ar2Coefs, Ar2Coefs) {
    let axis_len = eff_shape[p];
    if axis_len < 3 {
        let z = Ar2Coefs::default();
        return (z, z);
    }
    let inner = shape_product(&eff_shape[p + 1..]);
    let block = axis_len * inner;
    let mut gram = Ar2Gram::new();
    let mut fvals = Vec::new();
    let mut fvalid = Vec::new();
    let mut li = 0;
    while li < layers.len() {
        let layer = &layers[li];
        let outer = layer.vals.len() / block;
        if let Some(k0) = valid_true_suffix_start(&layer.valid) {
            let mut o = k0 / block;
            if k0 % block != 0 && o < outer {
                if fvals.len() < axis_len {
                    fvals.resize(axis_len, 0);
                    fvalid.resize(axis_len, false);
                }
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
                    gram.push_fiber(&fvals[..axis_len], &fvalid[..axis_len], true);
                    i += 1;
                }
                o += 1;
            }
            while o < outer {
                gram.push_block_all_valid(&layer.vals, o * block, axis_len, inner, eff_width);
                o += 1;
            }
        } else {
            let mut o = 0;
            while o < outer {
                let base = o * block;
                let bvalid = &layer.valid[base..base + block];
                if all_true(bvalid) {
                    gram.push_block_all_valid(&layer.vals, base, axis_len, inner, eff_width);
                } else if !all_false(bvalid) {
                    if fvals.len() < axis_len {
                        fvals.resize(axis_len, 0);
                        fvalid.resize(axis_len, false);
                    }
                    let mut i = 0;
                    while i < inner {
                        let mut t = 0;
                        while t < axis_len {
                            let idx = base + t * inner + i;
                            fvals[t] = layer.vals[idx];
                            fvalid[t] = layer.valid[idx];
                            t += 1;
                        }
                        gram.push_fiber(&fvals[..axis_len], &fvalid[..axis_len], true);
                        i += 1;
                    }
                }
                o += 1;
            }
        }
        li += 1;
    }
    (gram.solve(), gram.solve_robust())
}

fn fit_body_ar2(layers: &[Layer], eff_shape: &[usize], p: usize, eff_width: u32) -> Ar2Coefs {
    fit_body_ar2_pair(layers, eff_shape, p, eff_width).0
}

fn fit_channel_gains_pair(layers: &[Layer], c_len: usize) -> (Vec<i32>, Vec<i32>) {
    let g_len = c_len - 1;
    let mut xx = [0.0f64; MAX_CHANNEL_SLICES];
    let mut xy = [0.0f64; MAX_CHANNEL_SLICES];
    let mut cnt = [0u64; MAX_CHANNEL_SLICES];
    let mut rxx = [0.0f64; MAX_CHANNEL_SLICES];
    let mut rxy = [0.0f64; MAX_CHANNEL_SLICES];
    let mut rcnt = [0u64; MAX_CHANNEL_SLICES];

    let mut li = 0;
    while li < layers.len() {
        let layer = &layers[li];
        let outer = layer.vals.len() / c_len;
        if let Some(k0) = valid_true_suffix_start(&layer.valid) {
            let mut o = k0 / c_len;
            if k0 % c_len != 0 && o < outer {
                let base = o * c_len;
                let mut c = 0;
                while c < g_len {
                    if layer.valid[base + c] && layer.valid[base + c + 1] {
                        let x = layer.vals[base + c] as f64;
                        let y = layer.vals[base + c + 1] as f64;
                        let x2 = x * x;
                        let x_y = x * y;
                        xx[c] += x2;
                        xy[c] += x_y;
                        cnt[c] += 1;
                        let w = 1.0 / (1.0 + x2 + y * y);
                        if w.is_finite() {
                            rxx[c] += w * x2;
                            rxy[c] += w * x_y;
                            rcnt[c] += 1;
                        }
                    }
                    c += 1;
                }
                o += 1;
            }
            while o < outer {
                let row = &layer.vals[o * c_len..o * c_len + c_len];
                let mut c = 0;
                while c < g_len {
                    let x = row[c] as f64;
                    let y = row[c + 1] as f64;
                    let x2 = x * x;
                    let x_y = x * y;
                    xx[c] += x2;
                    xy[c] += x_y;
                    cnt[c] += 1;
                    let w = 1.0 / (1.0 + x2 + y * y);
                    if w.is_finite() {
                        rxx[c] += w * x2;
                        rxy[c] += w * x_y;
                        rcnt[c] += 1;
                    }
                    c += 1;
                }
                o += 1;
            }
        } else {
            let mut o = 0;
            while o < outer {
                let base = o * c_len;
                let mut c = 0;
                while c < g_len {
                    if layer.valid[base + c] && layer.valid[base + c + 1] {
                        let x = layer.vals[base + c] as f64;
                        let y = layer.vals[base + c + 1] as f64;
                        let x2 = x * x;
                        let x_y = x * y;
                        xx[c] += x2;
                        xy[c] += x_y;
                        cnt[c] += 1;
                        let w = 1.0 / (1.0 + x2 + y * y);
                        if w.is_finite() {
                            rxx[c] += w * x2;
                            rxy[c] += w * x_y;
                            rcnt[c] += 1;
                        }
                    }
                    c += 1;
                }
                o += 1;
            }
        }
        li += 1;
    }

    let scale = COEF_DIVISOR as f64;
    let max_g = (COEF_DIVISOR * 4) - 1;
    let quant = |s_xx: f64, s_xy: f64, n: u64| -> i32 {
        if n < 2 || !(s_xx > 0.0) || !s_xx.is_finite() {
            return 0;
        }
        let v = (s_xy / s_xx) * scale;
        if !v.is_finite() {
            0
        } else {
            (v.round().clamp(-32768.0, 32767.0) as i32).clamp(-max_g, max_g)
        }
    };
    let mut gains = vec![0i32; g_len];
    let mut gains_rob = vec![0i32; g_len];
    let mut c = 0;
    while c < g_len {
        gains[c] = quant(xx[c], xy[c], cnt[c]);
        gains_rob[c] = quant(rxx[c], rxy[c], rcnt[c]);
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
    if all_true(&undiff.valid) {
        gram.push_delta_block_all_valid(&undiff.vals, axis_len, tail_len, eff_width);
    } else {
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
    suffix_k0: Option<usize>,
) -> (bool, SliceKMode, Vec<u32>, u64) {
    let k_hdr = k_header_bits(eff_width, 0);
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

    let mut single_hist = DualEntropyHist::new(eff_width);
    let mut best_rice = false;
    let mut best_mode = SliceKMode::Single;
    let mut best_ks = vec![0u32];
    let mut best_total = u64::MAX;
    let mut single_ready = false;

    if allow_slice && can_first {
        // Build `FirstAxis` slice histograms AND merge into `single_hist` in ONE sequential scan!
        let inner = layer.vals.len() / first_len;
        let mut slice_hist = DualEntropyHist::new(eff_width);
        let mut sub_ks = vec![0u32; first_len];
        let mut rice_ks = vec![0u32; first_len];
        let mut sub_total = mode_hdr_bits;
        let mut rice_total = mode_hdr_bits;
        let mut prev_sub_k: Option<u32> = None;
        let mut prev_rice_k: Option<u32> = None;
        let mut s = 0;
        while s < first_len {
            slice_hist.reset(eff_width);
            let base = s * inner;
            let end = base + inner;
            if let Some(k0) = suffix_k0 {
                if end > k0 {
                    let start = base.max(k0);
                    slice_hist.push_slice(&layer.vals[start..end]);
                }
            } else {
                let mut i = base;
                while i < end {
                    if layer.valid[i] {
                        slice_hist.push(layer.vals[i]);
                    }
                    i += 1;
                }
            }
            if slice_hist.total() > 0 {
                single_hist.merge_from(&slice_hist);
                let ((kc, bc), (rk, rb)) = slice_hist.solve_both();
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
        if single_hist.total() == 0 {
            return (false, SliceKMode::Single, vec![0], 0);
        }
        single_ready = true;
        let ((single_sk, single_sbody), (single_rk, single_rbody)) = single_hist.solve_both();
        best_ks[0] = single_sk;
        best_total = mode_hdr_bits + k_hdr as u64 + single_sbody;
        if allow_rice {
            let rtotal_single = mode_hdr_bits + k_hdr as u64 + single_rbody;
            if rtotal_single < best_total {
                best_rice = true;
                best_ks[0] = single_rk;
                best_total = rtotal_single;
            }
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
    } else if !(allow_slice && can_last && last_len <= 16) {
        if let Some(k0) = suffix_k0 {
            single_hist.push_slice(&layer.vals[k0..]);
        } else {
            let mut i = 0;
            while i < layer.vals.len() {
                if layer.valid[i] {
                    single_hist.push(layer.vals[i]);
                }
                i += 1;
            }
        }
        if single_hist.total() == 0 {
            return (false, SliceKMode::Single, vec![0], 0);
        }
        single_ready = true;
        let ((single_sk, single_sbody), (single_rk, single_rbody)) = single_hist.solve_both();
        best_ks[0] = single_sk;
        best_total = mode_hdr_bits + k_hdr as u64 + single_sbody;
        if allow_rice {
            let rtotal_single = mode_hdr_bits + k_hdr as u64 + single_rbody;
            if rtotal_single < best_total {
                best_rice = true;
                best_ks[0] = single_rk;
                best_total = rtotal_single;
            }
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

        if last_len <= 16 {
            // Compact flat `last_len * active_len` histogram buffer (up to 10x smaller than 16x496!)
            // AND merges into `single_hist` when `!single_ready`, eliminating the redundant scan.
            let active_len = crate::subexp::mantissa_hist_len(eff_width);
            let mut flat_bins = vec![0u64; last_len * active_len];
            let mut col_max = [0usize; 16];
            let mut col_tot = [0u64; 16];
            if let Some(k0) = suffix_k0 {
                let mut o = k0 / last_len;
                if k0 % last_len != 0 && o < outer {
                    let base = o * last_len;
                    let mut c = k0 % last_len;
                    while c < last_len {
                        let b = crate::subexp::mantissa_bin(crate::subexp::zigzag_encode(
                            layer.vals[base + c],
                        ));
                        flat_bins[c * active_len + b] += 1;
                        if b > col_max[c] {
                            col_max[c] = b;
                        }
                        col_tot[c] += 1;
                        c += 1;
                    }
                    o += 1;
                }
                while o < outer {
                    let row = &layer.vals[o * last_len..o * last_len + last_len];
                    let mut c = 0;
                    while c < last_len {
                        let b = crate::subexp::mantissa_bin(crate::subexp::zigzag_encode(row[c]));
                        flat_bins[c * active_len + b] += 1;
                        if b > col_max[c] {
                            col_max[c] = b;
                        }
                        col_tot[c] += 1;
                        c += 1;
                    }
                    o += 1;
                }
            } else {
                let mut o = 0;
                while o < outer {
                    let base = o * last_len;
                    let mut c = 0;
                    while c < last_len {
                        if layer.valid[base + c] {
                            let b = crate::subexp::mantissa_bin(crate::subexp::zigzag_encode(
                                layer.vals[base + c],
                            ));
                            flat_bins[c * active_len + b] += 1;
                            if b > col_max[c] {
                                col_max[c] = b;
                            }
                            col_tot[c] += 1;
                        }
                        c += 1;
                    }
                    o += 1;
                }
            }
            let mut c = 0;
            while c < last_len {
                if col_tot[c] > 0 {
                    let cbins = &flat_bins[c * active_len..(c + 1) * active_len];
                    if !single_ready {
                        single_hist.merge_from_slice(cbins, col_max[c], col_tot[c]);
                    }
                    let ((kc, bc), (rk, rb)) = DualEntropyHist::solve_both_bins(
                        cbins,
                        eff_width,
                        col_max[c],
                        col_tot[c],
                    );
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
            if !single_ready {
                if single_hist.total() == 0 {
                    return (false, SliceKMode::Single, vec![0], 0);
                }
                let ((single_sk, single_sbody), (single_rk, single_rbody)) =
                    single_hist.solve_both();
                best_ks[0] = single_sk;
                best_total = mode_hdr_bits + k_hdr as u64 + single_sbody;
                if allow_rice {
                    let rtotal_single = mode_hdr_bits + k_hdr as u64 + single_rbody;
                    if rtotal_single < best_total {
                        best_rice = true;
                        best_ks[0] = single_rk;
                        best_total = rtotal_single;
                    }
                }
            }
        } else {
            let mut hist = DualEntropyHist::new(eff_width);
            let mut c = 0;
            while c < last_len {
                hist.reset(eff_width);
                if let Some(k0) = suffix_k0 {
                    let o_start = if c >= k0 % last_len {
                        k0 / last_len
                    } else {
                        k0 / last_len + 1
                    };
                    let mut idx = o_start * last_len + c;
                    let mut o = o_start;
                    while o < outer {
                        hist.push(layer.vals[idx]);
                        idx += last_len;
                        o += 1;
                    }
                } else {
                    let mut idx = c;
                    let mut o = 0;
                    while o < outer {
                        if layer.valid[idx] {
                            hist.push(layer.vals[idx]);
                        }
                        idx += last_len;
                        o += 1;
                    }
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

#[inline(always)]
fn signed_depth_i32(r: i32) -> usize {
    let z = (((r << 1) ^ (r >> 31)) as u32) | 1u32;
    (32u32 - z.leading_zeros() - (r == 0) as u32) as usize
}

#[inline(always)]
fn signed_depth_i64(r: i64) -> usize {
    let z = (((r << 1) ^ (r >> 63)) as u64) | 1u64;
    (64u32 - z.leading_zeros() - (r == 0) as u32) as usize
}

#[inline(always)]
fn push_depths_i32_8(r: [i32; 8], counts: &mut [u64; 65]) {
    let mut z = [0u32; 8];
    let mut is_z = [0u32; 8];
    for l in 0..8 {
        z[l] = (((r[l] << 1) ^ (r[l] >> 31)) as u32) | 1u32;
        is_z[l] = (r[l] == 0) as u32;
    }
    for l in 0..8 {
        let d = (32u32 - z[l].leading_zeros() - is_z[l]) as usize;
        counts[d] += 1;
    }
}

#[inline(always)]
fn push_depths_i64_4(r: [i64; 4], counts: &mut [u64; 65]) {
    let mut z = [0u64; 4];
    let mut is_z = [0u32; 4];
    for l in 0..4 {
        z[l] = (((r[l] << 1) ^ (r[l] >> 63)) as u64) | 1u64;
        is_z[l] = (r[l] == 0) as u32;
    }
    for l in 0..4 {
        let d = (64u32 - z[l].leading_zeros() - is_z[l]) as usize;
        counts[d] += 1;
    }
}

#[inline(always)]
fn ar2_resids_i32_8(
    rt: &[i64],
    rm1: &[i64],
    rm2: &[i64],
    c1: i32,
    c2: i32,
    lo: i32,
    hi: i32,
    sh32: u32,
) -> [i32; 8] {
    let mut r = [0i32; 8];
    for l in 0..8 {
        let x1 = rm1[l] as i32;
        let x2 = rm2[l] as i32;
        let p = (c1.wrapping_mul(x1).wrapping_add(c2.wrapping_mul(x2)).wrapping_add(8) >> 4)
            .clamp(lo, hi);
        r[l] = ((rt[l] as i32).wrapping_sub(p) << sh32) >> sh32;
    }
    r
}

#[inline(always)]
fn ar2_resids_i64_4(
    rt: &[i64],
    rm1: &[i64],
    rm2: &[i64],
    c1: i64,
    c2: i64,
    lo: i64,
    hi: i64,
    sh64: u32,
) -> [i64; 4] {
    let mut r = [0i64; 4];
    for l in 0..4 {
        let p = (c1.wrapping_mul(rm1[l]).wrapping_add(c2.wrapping_mul(rm2[l])).wrapping_add(8) >> 4)
            .clamp(lo, hi);
        r[l] = (rt[l].wrapping_sub(p) << sh64) >> sh64;
    }
    r
}

/// Helper: stream one valid-only `o`-block (`vals[base .. base + block]`) into 1 or 2 `counts`
/// histograms simultaneously using SIMD-vectorizable 8-wide `i32` (`w <= 25`) or 4-wide `i64` (`w <= 57`).
fn push_ar2_block_all_valid_counts_multi(
    vals: &[i64],
    base: usize,
    axis_len: usize,
    inner: usize,
    cands: &[Ar2Coefs],
    eff_width: u32,
    base_counts: &mut [u64; 65],
    counts: &mut [[u64; 65]],
) {
    let nc = cands.len();
    if eff_width <= 25 {
        let sh32 = 32 - eff_width;
        let half32 = 1i32 << (eff_width - 1);
        let lo32 = -half32;
        let hi32 = half32 - 1;

        if inner == 1 {
            let slice = &vals[base..base + axis_len];
            let v0 = ((slice[0] as i32) << sh32) >> sh32;
            base_counts[signed_depth_i32(v0)] += 1;
            if axis_len >= 2 {
                let x1 = slice[0] as i32;
                let v1 = slice[1] as i32;
                for ci in 0..nc {
                    let c = cands[ci];
                    let p = (c.c1.wrapping_mul(x1).wrapping_add(8) >> 4).clamp(lo32, hi32);
                    let r = (v1.wrapping_sub(p) << sh32) >> sh32;
                    counts[ci][signed_depth_i32(r)] += 1;
                }
            }
            if axis_len >= 3 {
                let n = axis_len - 2;
                let n8 = n & !7;
                let s2 = &slice[..n8];
                let s1 = &slice[1..1 + n8];
                let s0 = &slice[2..2 + n8];
                for ((a2, a1), a0) in s2
                    .chunks_exact(8)
                    .zip(s1.chunks_exact(8))
                    .zip(s0.chunks_exact(8))
                {
                    for ci in 0..nc {
                        let c = cands[ci];
                        let r = ar2_resids_i32_8(a0, a1, a2, c.c1, c.c2, lo32, hi32, sh32);
                        push_depths_i32_8(r, &mut counts[ci]);
                    }
                }
                let mut t = n8;
                while t < n {
                    let x2 = slice[t] as i32;
                    let x1 = slice[t + 1] as i32;
                    let vt = slice[t + 2] as i32;
                    for ci in 0..nc {
                        let c = cands[ci];
                        let p = (c.c1.wrapping_mul(x1).wrapping_add(c.c2.wrapping_mul(x2)).wrapping_add(8) >> 4)
                            .clamp(lo32, hi32);
                        let r = (vt.wrapping_sub(p) << sh32) >> sh32;
                        counts[ci][signed_depth_i32(r)] += 1;
                    }
                    t += 1;
                }
            }
            return;
        }

        // Row t = 0: shared across all candidates.
        let r0 = &vals[base..base + inner];
        let n8 = inner & !7;
        for chunk in r0[..n8].chunks_exact(8) {
            let mut rv = [0i32; 8];
            for l in 0..8 {
                rv[l] = ((chunk[l] as i32) << sh32) >> sh32;
            }
            push_depths_i32_8(rv, base_counts);
        }
        for &v in &r0[n8..] {
            base_counts[signed_depth_i32(((v as i32) << sh32) >> sh32)] += 1;
        }

        if axis_len >= 2 {
            let r1 = &vals[base + inner..base + 2 * inner];
            for (a1, a0) in r1[..n8].chunks_exact(8).zip(r0[..n8].chunks_exact(8)) {
                for ci in 0..nc {
                    let c1 = cands[ci].c1;
                    let mut r = [0i32; 8];
                    for l in 0..8 {
                        let p = (c1.wrapping_mul(a0[l] as i32).wrapping_add(8) >> 4).clamp(lo32, hi32);
                        r[l] = ((a1[l] as i32).wrapping_sub(p) << sh32) >> sh32;
                    }
                    push_depths_i32_8(r, &mut counts[ci]);
                }
            }
            let mut i = n8;
            while i < inner {
                let x1 = r0[i] as i32;
                let vt = r1[i] as i32;
                for ci in 0..nc {
                    let p = (cands[ci].c1.wrapping_mul(x1).wrapping_add(8) >> 4).clamp(lo32, hi32);
                    let r = (vt.wrapping_sub(p) << sh32) >> sh32;
                    counts[ci][signed_depth_i32(r)] += 1;
                }
                i += 1;
            }
        }

        let mut t = 2;
        while t < axis_len {
            let rm2 = &vals[base + (t - 2) * inner..base + (t - 1) * inner];
            let rm1 = &vals[base + (t - 1) * inner..base + t * inner];
            let rt = &vals[base + t * inner..base + (t + 1) * inner];
            for ((a2, a1), a0) in rm2[..n8]
                .chunks_exact(8)
                .zip(rm1[..n8].chunks_exact(8))
                .zip(rt[..n8].chunks_exact(8))
            {
                for ci in 0..nc {
                    let c = cands[ci];
                    let r = ar2_resids_i32_8(a0, a1, a2, c.c1, c.c2, lo32, hi32, sh32);
                    push_depths_i32_8(r, &mut counts[ci]);
                }
            }
            let mut i = n8;
            while i < inner {
                let x2 = rm2[i] as i32;
                let x1 = rm1[i] as i32;
                let vt = rt[i] as i32;
                for ci in 0..nc {
                    let c = cands[ci];
                    let p = (c.c1.wrapping_mul(x1).wrapping_add(c.c2.wrapping_mul(x2)).wrapping_add(8) >> 4)
                        .clamp(lo32, hi32);
                    let r = (vt.wrapping_sub(p) << sh32) >> sh32;
                    counts[ci][signed_depth_i32(r)] += 1;
                }
                i += 1;
            }
            t += 1;
        }
        return;
    }

    if eff_width <= 57 {
        let sh64 = 64 - eff_width;
        let half64 = 1i64 << (eff_width - 1);
        let lo64 = -half64;
        let hi64 = half64 - 1;

        if inner == 1 {
            let slice = &vals[base..base + axis_len];
            base_counts[signed_depth_i64((slice[0] << sh64) >> sh64)] += 1;
            if axis_len >= 2 {
                let x1 = slice[0];
                let v1 = slice[1];
                for ci in 0..nc {
                    let p = ((cands[ci].c1 as i64).wrapping_mul(x1).wrapping_add(8) >> 4)
                        .clamp(lo64, hi64);
                    let r = (v1.wrapping_sub(p) << sh64) >> sh64;
                    counts[ci][signed_depth_i64(r)] += 1;
                }
            }
            if axis_len >= 3 {
                let n = axis_len - 2;
                let n4 = n & !3;
                let s2 = &slice[..n4];
                let s1 = &slice[1..1 + n4];
                let s0 = &slice[2..2 + n4];
                for ((a2, a1), a0) in s2
                    .chunks_exact(4)
                    .zip(s1.chunks_exact(4))
                    .zip(s0.chunks_exact(4))
                {
                    for ci in 0..nc {
                        let c = cands[ci];
                        let r = ar2_resids_i64_4(
                            a0, a1, a2, c.c1 as i64, c.c2 as i64, lo64, hi64, sh64,
                        );
                        push_depths_i64_4(r, &mut counts[ci]);
                    }
                }
                let mut t = n4;
                while t < n {
                    let x2 = slice[t];
                    let x1 = slice[t + 1];
                    let vt = slice[t + 2];
                    for ci in 0..nc {
                        let c = cands[ci];
                        let p = ((c.c1 as i64)
                            .wrapping_mul(x1)
                            .wrapping_add((c.c2 as i64).wrapping_mul(x2))
                            .wrapping_add(8)
                            >> 4)
                            .clamp(lo64, hi64);
                        let r = (vt.wrapping_sub(p) << sh64) >> sh64;
                        counts[ci][signed_depth_i64(r)] += 1;
                    }
                    t += 1;
                }
            }
            return;
        }

        let r0 = &vals[base..base + inner];
        let n4 = inner & !3;
        for chunk in r0[..n4].chunks_exact(4) {
            let rv = [
                (chunk[0] << sh64) >> sh64,
                (chunk[1] << sh64) >> sh64,
                (chunk[2] << sh64) >> sh64,
                (chunk[3] << sh64) >> sh64,
            ];
            push_depths_i64_4(rv, base_counts);
        }
        for &v in &r0[n4..] {
            base_counts[signed_depth_i64((v << sh64) >> sh64)] += 1;
        }

        if axis_len >= 2 {
            let r1 = &vals[base + inner..base + 2 * inner];
            for (a1, a0) in r1[..n4].chunks_exact(4).zip(r0[..n4].chunks_exact(4)) {
                for ci in 0..nc {
                    let c1 = cands[ci].c1 as i64;
                    let mut r = [0i64; 4];
                    for l in 0..4 {
                        let p = (c1.wrapping_mul(a0[l]).wrapping_add(8) >> 4).clamp(lo64, hi64);
                        r[l] = (a1[l].wrapping_sub(p) << sh64) >> sh64;
                    }
                    push_depths_i64_4(r, &mut counts[ci]);
                }
            }
            let mut i = n4;
            while i < inner {
                let x1 = r0[i];
                let vt = r1[i];
                for ci in 0..nc {
                    let p = ((cands[ci].c1 as i64).wrapping_mul(x1).wrapping_add(8) >> 4)
                        .clamp(lo64, hi64);
                    let r = (vt.wrapping_sub(p) << sh64) >> sh64;
                    counts[ci][signed_depth_i64(r)] += 1;
                }
                i += 1;
            }
        }

        let mut t = 2;
        while t < axis_len {
            let rm2 = &vals[base + (t - 2) * inner..base + (t - 1) * inner];
            let rm1 = &vals[base + (t - 1) * inner..base + t * inner];
            let rt = &vals[base + t * inner..base + (t + 1) * inner];
            for ((a2, a1), a0) in rm2[..n4]
                .chunks_exact(4)
                .zip(rm1[..n4].chunks_exact(4))
                .zip(rt[..n4].chunks_exact(4))
            {
                for ci in 0..nc {
                    let c = cands[ci];
                    let r = ar2_resids_i64_4(
                        a0, a1, a2, c.c1 as i64, c.c2 as i64, lo64, hi64, sh64,
                    );
                    push_depths_i64_4(r, &mut counts[ci]);
                }
            }
            let mut i = n4;
            while i < inner {
                let x2 = rm2[i];
                let x1 = rm1[i];
                let vt = rt[i];
                for ci in 0..nc {
                    let c = cands[ci];
                    let p = ((c.c1 as i64)
                        .wrapping_mul(x1)
                        .wrapping_add((c.c2 as i64).wrapping_mul(x2))
                        .wrapping_add(8)
                        >> 4)
                        .clamp(lo64, hi64);
                    let r = (vt.wrapping_sub(p) << sh64) >> sh64;
                    counts[ci][signed_depth_i64(r)] += 1;
                }
                i += 1;
            }
            t += 1;
        }
        return;
    }

    // Wide fallback (`eff_width > 57`): exact `i128` predictor.
    if inner == 1 {
        let slice = &vals[base..base + axis_len];
        base_counts[signed_bit_depth(slice[0]).min(eff_width) as usize] += 1;
        if axis_len >= 2 {
            for ci in 0..nc {
                let pred = crate::predictor::predict_ar2(slice[0], 0, cands[ci], eff_width);
                let r = wrap_sub(slice[1], pred, eff_width);
                counts[ci][signed_bit_depth(r).min(eff_width) as usize] += 1;
            }
        }
        let mut t = 2;
        while t < axis_len {
            let x2 = slice[t - 2];
            let x1 = slice[t - 1];
            let vt = slice[t];
            for ci in 0..nc {
                let pred = crate::predictor::predict_ar2(x1, x2, cands[ci], eff_width);
                let r = wrap_sub(vt, pred, eff_width);
                counts[ci][signed_bit_depth(r).min(eff_width) as usize] += 1;
            }
            t += 1;
        }
    } else {
        for &v in &vals[base..base + inner] {
            base_counts[signed_bit_depth(v).min(eff_width) as usize] += 1;
        }
        if axis_len >= 2 {
            let r0 = &vals[base..base + inner];
            let r1 = &vals[base + inner..base + 2 * inner];
            let mut i = 0;
            while i < inner {
                for ci in 0..nc {
                    let pred = crate::predictor::predict_ar2(r0[i], 0, cands[ci], eff_width);
                    let r = wrap_sub(r1[i], pred, eff_width);
                    counts[ci][signed_bit_depth(r).min(eff_width) as usize] += 1;
                }
                i += 1;
            }
        }
        let mut t = 2;
        while t < axis_len {
            let rm2 = &vals[base + (t - 2) * inner..base + (t - 1) * inner];
            let rm1 = &vals[base + (t - 1) * inner..base + t * inner];
            let rt = &vals[base + t * inner..base + (t + 1) * inner];
            let mut i = 0;
            while i < inner {
                for ci in 0..nc {
                    let pred = crate::predictor::predict_ar2(rm1[i], rm2[i], cands[ci], eff_width);
                    let r = wrap_sub(rt[i], pred, eff_width);
                    counts[ci][signed_bit_depth(r).min(eff_width) as usize] += 1;
                }
                i += 1;
            }
            t += 1;
        }
    }
}

#[inline]
fn push_ar2_block_masked_counts(
    vals: &[i64],
    valid: &[bool],
    base: usize,
    axis_len: usize,
    inner: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
    counts: &mut [u64; 65],
) {
    let mut i = 0;
    while i < inner {
        let mut st = Ar2State::new(coefs, eff_width);
        let mut t = 0;
        while t < axis_len {
            let idx = base + t * inner + i;
            if valid[idx] {
                let sv = crate::subexp::sign_extend(vals[idx] as u64, eff_width);
                let r = st.encode_valid(sv);
                counts[signed_bit_depth(r).min(eff_width) as usize] += 1;
            } else {
                st.on_nodata();
            }
            t += 1;
        }
        i += 1;
    }
}

/// Zero-allocation fused streaming bit-cost estimator for 1 or 2 homogeneous AR(2) candidates.
fn eval_ar2_layers_bits_multi(
    layers: &[Layer],
    eff_shape: &[usize],
    p: usize,
    cands: &[Ar2Coefs],
    eff_width: u32,
) -> [u64; 2] {
    let nc = cands.len();
    debug_assert!(nc >= 1 && nc <= 2);
    let axis_len = eff_shape[p];
    let inner = shape_product(&eff_shape[p + 1..]);
    let block = axis_len * inner;
    let mut totals = [0u64; 2];
    for ci in 0..nc {
        totals[ci] = coef_bit_cost(cands[ci]);
    }
    let mut base_counts = [0u64; 65];
    let mut counts = [[0u64; 65]; 2];
    let ew_u = eff_width as usize;

    let mut li = 0;
    while li < layers.len() {
        let layer = &layers[li];
        base_counts[..=ew_u].fill(0);
        for ci in 0..nc {
            counts[ci][..=ew_u].fill(0);
        }
        let outer = layer.vals.len() / block;
        if nc == 1 && cands[0].is_zero() {
            if let Some(k0) = valid_true_suffix_start(&layer.valid) {
                for &v in &layer.vals[k0..] {
                    counts[0][signed_bit_depth(v).min(eff_width) as usize] += 1;
                }
            } else {
                for (i, &v) in layer.vals.iter().enumerate() {
                    if layer.valid[i] {
                        counts[0][signed_bit_depth(v).min(eff_width) as usize] += 1;
                    }
                }
            }
        } else if let Some(k0) = valid_true_suffix_start(&layer.valid) {
            let mut o = k0 / block;
            if k0 % block != 0 && o < outer {
                for ci in 0..nc {
                    push_ar2_block_masked_counts(
                        &layer.vals,
                        &layer.valid,
                        o * block,
                        axis_len,
                        inner,
                        cands[ci],
                        eff_width,
                        &mut counts[ci],
                    );
                }
                o += 1;
            }
            while o < outer {
                push_ar2_block_all_valid_counts_multi(
                    &layer.vals,
                    o * block,
                    axis_len,
                    inner,
                    cands,
                    eff_width,
                    &mut base_counts,
                    &mut counts[..nc],
                );
                o += 1;
            }
        } else {
            let mut o = 0;
            while o < outer {
                let base = o * block;
                let bvalid = &layer.valid[base..base + block];
                if all_true(bvalid) {
                    push_ar2_block_all_valid_counts_multi(
                        &layer.vals,
                        base,
                        axis_len,
                        inner,
                        cands,
                        eff_width,
                        &mut base_counts,
                        &mut counts[..nc],
                    );
                } else if !all_false(bvalid) {
                    for ci in 0..nc {
                        push_ar2_block_masked_counts(
                            &layer.vals,
                            &layer.valid,
                            base,
                            axis_len,
                            inner,
                            cands[ci],
                            eff_width,
                            &mut counts[ci],
                        );
                    }
                }
                o += 1;
            }
        }
        for ci in 0..nc {
            for d in 0..=ew_u {
                counts[ci][d] += base_counts[d];
            }
            totals[ci] += best_signed_subexp_k(&counts[ci], eff_width, 0).1;
        }
        li += 1;
    }
    totals
}

/// Zero-allocation fused streaming bit-cost estimator for up to 3 `peel_undiff_forward`
/// candidates (`c_ols`, `c_rob`, `c_d2`), sharing `t=1` and `(d0, d1, d2)` in SIMD blocks.
fn eval_peel_delta_bits_multi(
    u: &Layer,
    axis_len: usize,
    tail_len: usize,
    cands: &[Ar2Coefs],
    eff_width: u32,
) -> [u64; 3] {
    let nc = cands.len();
    debug_assert!(nc >= 1 && nc <= 3);
    let ew_u = eff_width as usize;
    let mut base_counts = [0u64; 65];
    let mut counts = [[0u64; 65]; 3];

    if all_true(&u.valid) {
        if eff_width <= 25 {
            let sh32 = 32 - eff_width;
            let half32 = 1i32 << (eff_width - 1);
            let lo32 = -half32;
            let hi32 = half32 - 1;

            if tail_len == 1 {
                if axis_len >= 2 {
                    let d1 = ((u.vals[1] as i32).wrapping_sub(u.vals[0] as i32) << sh32) >> sh32;
                    base_counts[signed_depth_i32(d1)] += 1;
                    if axis_len >= 3 {
                        let d0 = ((u.vals[2] as i32).wrapping_sub(u.vals[1] as i32) << sh32) >> sh32;
                        for ci in 0..nc {
                            let c = cands[ci];
                            let pd = if c.c1 == COEF_DIVISOR && c.c2 == 0 {
                                d1
                            } else {
                                (c.c1.wrapping_mul(d1).wrapping_add(8) >> 4).clamp(lo32, hi32)
                            };
                            let r = (d0.wrapping_sub(pd) << sh32) >> sh32;
                            counts[ci][signed_depth_i32(r)] += 1;
                        }
                    }
                    if axis_len >= 4 {
                        let n = axis_len - 3;
                        let n8 = n & !7;
                        let s3 = &u.vals[..n8];
                        let s2 = &u.vals[1..1 + n8];
                        let s1 = &u.vals[2..2 + n8];
                        let s0 = &u.vals[3..3 + n8];
                        for (((a3, a2), a1), a0) in s3
                            .chunks_exact(8)
                            .zip(s2.chunks_exact(8))
                            .zip(s1.chunks_exact(8))
                            .zip(s0.chunks_exact(8))
                        {
                            let mut d2 = [0i32; 8];
                            let mut d1 = [0i32; 8];
                            let mut d0 = [0i32; 8];
                            for l in 0..8 {
                                let v3 = a3[l] as i32;
                                let v2 = a2[l] as i32;
                                let v1 = a1[l] as i32;
                                let v0 = a0[l] as i32;
                                d2[l] = (v2.wrapping_sub(v3) << sh32) >> sh32;
                                d1[l] = (v1.wrapping_sub(v2) << sh32) >> sh32;
                                d0[l] = v0.wrapping_sub(v1);
                            }
                            for ci in 0..nc {
                                let c = cands[ci];
                                let mut r = [0i32; 8];
                                if c.c1 == COEF_DIVISOR && c.c2 == 0 {
                                    for l in 0..8 {
                                        r[l] = (d0[l].wrapping_sub(d1[l]) << sh32) >> sh32;
                                    }
                                } else {
                                    let c1 = c.c1;
                                    let c2 = c.c2;
                                    for l in 0..8 {
                                        let pd = (c1
                                            .wrapping_mul(d1[l])
                                            .wrapping_add(c2.wrapping_mul(d2[l]))
                                            .wrapping_add(8)
                                            >> 4)
                                            .clamp(lo32, hi32);
                                        r[l] = (d0[l].wrapping_sub(pd) << sh32) >> sh32;
                                    }
                                }
                                push_depths_i32_8(r, &mut counts[ci]);
                            }
                        }
                        let mut t = n8;
                        while t < n {
                            let v3 = u.vals[t] as i32;
                            let v2 = u.vals[t + 1] as i32;
                            let v1 = u.vals[t + 2] as i32;
                            let v0 = u.vals[t + 3] as i32;
                            let d2 = (v2.wrapping_sub(v3) << sh32) >> sh32;
                            let d1 = (v1.wrapping_sub(v2) << sh32) >> sh32;
                            let d0 = v0.wrapping_sub(v1);
                            for ci in 0..nc {
                                let c = cands[ci];
                                let pd = if c.c1 == COEF_DIVISOR && c.c2 == 0 {
                                    d1
                                } else {
                                    (c.c1.wrapping_mul(d1).wrapping_add(c.c2.wrapping_mul(d2)).wrapping_add(8) >> 4)
                                        .clamp(lo32, hi32)
                                };
                                let r = (d0.wrapping_sub(pd) << sh32) >> sh32;
                                counts[ci][signed_depth_i32(r)] += 1;
                            }
                            t += 1;
                        }
                    }
                }
            } else {
                let n8 = tail_len & !7;
                // t = 1: pred_delta = 0 (shared across all candidates)
                if axis_len >= 2 {
                    let r0 = &u.vals[0..tail_len];
                    let r1 = &u.vals[tail_len..2 * tail_len];
                    for (a1, a0) in r1[..n8].chunks_exact(8).zip(r0[..n8].chunks_exact(8)) {
                        let mut r = [0i32; 8];
                        for l in 0..8 {
                            r[l] = ((a1[l] as i32).wrapping_sub(a0[l] as i32) << sh32) >> sh32;
                        }
                        push_depths_i32_8(r, &mut base_counts);
                    }
                    let mut i = n8;
                    while i < tail_len {
                        let r = ((r1[i] as i32).wrapping_sub(r0[i] as i32) << sh32) >> sh32;
                        base_counts[signed_depth_i32(r)] += 1;
                        i += 1;
                    }
                }
                // t = 2: d1 = r1 - r0, d2 = 0
                if axis_len >= 3 {
                    let r0 = &u.vals[0..tail_len];
                    let r1 = &u.vals[tail_len..2 * tail_len];
                    let r2 = &u.vals[2 * tail_len..3 * tail_len];
                    for ((a2, a1), a0) in r2[..n8]
                        .chunks_exact(8)
                        .zip(r1[..n8].chunks_exact(8))
                        .zip(r0[..n8].chunks_exact(8))
                    {
                        let mut d1 = [0i32; 8];
                        let mut d0 = [0i32; 8];
                        for l in 0..8 {
                            let v0 = a0[l] as i32;
                            let v1 = a1[l] as i32;
                            let v2 = a2[l] as i32;
                            d1[l] = (v1.wrapping_sub(v0) << sh32) >> sh32;
                            d0[l] = v2.wrapping_sub(v1);
                        }
                        for ci in 0..nc {
                            let c = cands[ci];
                            let mut r = [0i32; 8];
                            if c.c1 == COEF_DIVISOR && c.c2 == 0 {
                                for l in 0..8 {
                                    r[l] = (d0[l].wrapping_sub(d1[l]) << sh32) >> sh32;
                                }
                            } else {
                                let c1 = c.c1;
                                for l in 0..8 {
                                    let pd = (c1.wrapping_mul(d1[l]).wrapping_add(8) >> 4)
                                        .clamp(lo32, hi32);
                                    r[l] = (d0[l].wrapping_sub(pd) << sh32) >> sh32;
                                }
                            }
                            push_depths_i32_8(r, &mut counts[ci]);
                        }
                    }
                    let mut i = n8;
                    while i < tail_len {
                        let d1 = ((r1[i] as i32).wrapping_sub(r0[i] as i32) << sh32) >> sh32;
                        let d0 = (r2[i] as i32).wrapping_sub(r1[i] as i32);
                        for ci in 0..nc {
                            let c = cands[ci];
                            let pd = if c.c1 == COEF_DIVISOR && c.c2 == 0 {
                                d1
                            } else {
                                (c.c1.wrapping_mul(d1).wrapping_add(8) >> 4).clamp(lo32, hi32)
                            };
                            let r = (d0.wrapping_sub(pd) << sh32) >> sh32;
                            counts[ci][signed_depth_i32(r)] += 1;
                        }
                        i += 1;
                    }
                }
                // t >= 3: compute (d2, d1, d0) once per 8-element SIMD chunk!
                let mut t = 3;
                while t < axis_len {
                    let rm3 = &u.vals[(t - 3) * tail_len..(t - 2) * tail_len];
                    let rm2 = &u.vals[(t - 2) * tail_len..(t - 1) * tail_len];
                    let rm1 = &u.vals[(t - 1) * tail_len..t * tail_len];
                    let rt = &u.vals[t * tail_len..(t + 1) * tail_len];
                    for (((a3, a2), a1), a0) in rm3[..n8]
                        .chunks_exact(8)
                        .zip(rm2[..n8].chunks_exact(8))
                        .zip(rm1[..n8].chunks_exact(8))
                        .zip(rt[..n8].chunks_exact(8))
                    {
                        let mut d2 = [0i32; 8];
                        let mut d1 = [0i32; 8];
                        let mut d0 = [0i32; 8];
                        for l in 0..8 {
                            let v3 = a3[l] as i32;
                            let v2 = a2[l] as i32;
                            let v1 = a1[l] as i32;
                            let v0 = a0[l] as i32;
                            d2[l] = (v2.wrapping_sub(v3) << sh32) >> sh32;
                            d1[l] = (v1.wrapping_sub(v2) << sh32) >> sh32;
                            d0[l] = v0.wrapping_sub(v1);
                        }
                        for ci in 0..nc {
                            let c = cands[ci];
                            let mut r = [0i32; 8];
                            if c.c1 == COEF_DIVISOR && c.c2 == 0 {
                                for l in 0..8 {
                                    r[l] = (d0[l].wrapping_sub(d1[l]) << sh32) >> sh32;
                                }
                            } else {
                                let c1 = c.c1;
                                let c2 = c.c2;
                                for l in 0..8 {
                                    let pd = (c1
                                        .wrapping_mul(d1[l])
                                        .wrapping_add(c2.wrapping_mul(d2[l]))
                                        .wrapping_add(8)
                                        >> 4)
                                        .clamp(lo32, hi32);
                                    r[l] = (d0[l].wrapping_sub(pd) << sh32) >> sh32;
                                }
                            }
                            push_depths_i32_8(r, &mut counts[ci]);
                        }
                    }
                    let mut i = n8;
                    while i < tail_len {
                        let v3 = rm3[i] as i32;
                        let v2 = rm2[i] as i32;
                        let v1 = rm1[i] as i32;
                        let v0 = rt[i] as i32;
                        let d2 = (v2.wrapping_sub(v3) << sh32) >> sh32;
                        let d1 = (v1.wrapping_sub(v2) << sh32) >> sh32;
                        let d0 = v0.wrapping_sub(v1);
                        for ci in 0..nc {
                            let c = cands[ci];
                            let pd = if c.c1 == COEF_DIVISOR && c.c2 == 0 {
                                d1
                            } else {
                                (c.c1.wrapping_mul(d1).wrapping_add(c.c2.wrapping_mul(d2)).wrapping_add(8) >> 4)
                                    .clamp(lo32, hi32)
                            };
                            let r = (d0.wrapping_sub(pd) << sh32) >> sh32;
                            counts[ci][signed_depth_i32(r)] += 1;
                        }
                        i += 1;
                    }
                    t += 1;
                }
            }
        } else if eff_width <= 57 {
            let sh64 = 64 - eff_width;
            let half64 = 1i64 << (eff_width - 1);
            let lo64 = -half64;
            let hi64 = half64 - 1;

            if tail_len == 1 {
                if axis_len >= 2 {
                    let d1 = (u.vals[1].wrapping_sub(u.vals[0]) << sh64) >> sh64;
                    base_counts[signed_depth_i64(d1)] += 1;
                    if axis_len >= 3 {
                        let d0 = u.vals[2].wrapping_sub(u.vals[1]);
                        for ci in 0..nc {
                            let c = cands[ci];
                            let pd = if c.c1 == COEF_DIVISOR && c.c2 == 0 {
                                d1
                            } else {
                                ((c.c1 as i64).wrapping_mul(d1).wrapping_add(8) >> 4)
                                    .clamp(lo64, hi64)
                            };
                            let r = (d0.wrapping_sub(pd) << sh64) >> sh64;
                            counts[ci][signed_depth_i64(r)] += 1;
                        }
                    }
                    if axis_len >= 4 {
                        let n = axis_len - 3;
                        let n4 = n & !3;
                        let s3 = &u.vals[..n4];
                        let s2 = &u.vals[1..1 + n4];
                        let s1 = &u.vals[2..2 + n4];
                        let s0 = &u.vals[3..3 + n4];
                        for (((a3, a2), a1), a0) in s3
                            .chunks_exact(4)
                            .zip(s2.chunks_exact(4))
                            .zip(s1.chunks_exact(4))
                            .zip(s0.chunks_exact(4))
                        {
                            let mut d2 = [0i64; 4];
                            let mut d1 = [0i64; 4];
                            let mut d0 = [0i64; 4];
                            for l in 0..4 {
                                d2[l] = (a2[l].wrapping_sub(a3[l]) << sh64) >> sh64;
                                d1[l] = (a1[l].wrapping_sub(a2[l]) << sh64) >> sh64;
                                d0[l] = a0[l].wrapping_sub(a1[l]);
                            }
                            for ci in 0..nc {
                                let c = cands[ci];
                                let mut r = [0i64; 4];
                                if c.c1 == COEF_DIVISOR && c.c2 == 0 {
                                    for l in 0..4 {
                                        r[l] = (d0[l].wrapping_sub(d1[l]) << sh64) >> sh64;
                                    }
                                } else {
                                    let c1 = c.c1 as i64;
                                    let c2 = c.c2 as i64;
                                    for l in 0..4 {
                                        let pd = (c1
                                            .wrapping_mul(d1[l])
                                            .wrapping_add(c2.wrapping_mul(d2[l]))
                                            .wrapping_add(8)
                                            >> 4)
                                            .clamp(lo64, hi64);
                                        r[l] = (d0[l].wrapping_sub(pd) << sh64) >> sh64;
                                    }
                                }
                                push_depths_i64_4(r, &mut counts[ci]);
                            }
                        }
                        let mut t = n4;
                        while t < n {
                            let d2 = (u.vals[t + 1].wrapping_sub(u.vals[t]) << sh64) >> sh64;
                            let d1 = (u.vals[t + 2].wrapping_sub(u.vals[t + 1]) << sh64) >> sh64;
                            let d0 = u.vals[t + 3].wrapping_sub(u.vals[t + 2]);
                            for ci in 0..nc {
                                let c = cands[ci];
                                let pd = if c.c1 == COEF_DIVISOR && c.c2 == 0 {
                                    d1
                                } else {
                                    ((c.c1 as i64)
                                        .wrapping_mul(d1)
                                        .wrapping_add((c.c2 as i64).wrapping_mul(d2))
                                        .wrapping_add(8)
                                        >> 4)
                                        .clamp(lo64, hi64)
                                };
                                let r = (d0.wrapping_sub(pd) << sh64) >> sh64;
                                counts[ci][signed_depth_i64(r)] += 1;
                            }
                            t += 1;
                        }
                    }
                }
            } else {
                let n4 = tail_len & !3;
                if axis_len >= 2 {
                    let r0 = &u.vals[0..tail_len];
                    let r1 = &u.vals[tail_len..2 * tail_len];
                    for (a1, a0) in r1[..n4].chunks_exact(4).zip(r0[..n4].chunks_exact(4)) {
                        let mut r = [0i64; 4];
                        for l in 0..4 {
                            r[l] = (a1[l].wrapping_sub(a0[l]) << sh64) >> sh64;
                        }
                        push_depths_i64_4(r, &mut base_counts);
                    }
                    let mut i = n4;
                    while i < tail_len {
                        let r = (r1[i].wrapping_sub(r0[i]) << sh64) >> sh64;
                        base_counts[signed_depth_i64(r)] += 1;
                        i += 1;
                    }
                }
                if axis_len >= 3 {
                    let r0 = &u.vals[0..tail_len];
                    let r1 = &u.vals[tail_len..2 * tail_len];
                    let r2 = &u.vals[2 * tail_len..3 * tail_len];
                    for ((a2, a1), a0) in r2[..n4]
                        .chunks_exact(4)
                        .zip(r1[..n4].chunks_exact(4))
                        .zip(r0[..n4].chunks_exact(4))
                    {
                        let mut d1 = [0i64; 4];
                        let mut d0 = [0i64; 4];
                        for l in 0..4 {
                            d1[l] = (a1[l].wrapping_sub(a0[l]) << sh64) >> sh64;
                            d0[l] = a2[l].wrapping_sub(a1[l]);
                        }
                        for ci in 0..nc {
                            let c = cands[ci];
                            let mut r = [0i64; 4];
                            if c.c1 == COEF_DIVISOR && c.c2 == 0 {
                                for l in 0..4 {
                                    r[l] = (d0[l].wrapping_sub(d1[l]) << sh64) >> sh64;
                                }
                            } else {
                                let c1 = c.c1 as i64;
                                for l in 0..4 {
                                    let pd = (c1.wrapping_mul(d1[l]).wrapping_add(8) >> 4)
                                        .clamp(lo64, hi64);
                                    r[l] = (d0[l].wrapping_sub(pd) << sh64) >> sh64;
                                }
                            }
                            push_depths_i64_4(r, &mut counts[ci]);
                        }
                    }
                    let mut i = n4;
                    while i < tail_len {
                        let d1 = (r1[i].wrapping_sub(r0[i]) << sh64) >> sh64;
                        let d0 = r2[i].wrapping_sub(r1[i]);
                        for ci in 0..nc {
                            let c = cands[ci];
                            let pd = if c.c1 == COEF_DIVISOR && c.c2 == 0 {
                                d1
                            } else {
                                ((c.c1 as i64).wrapping_mul(d1).wrapping_add(8) >> 4)
                                    .clamp(lo64, hi64)
                            };
                            let r = (d0.wrapping_sub(pd) << sh64) >> sh64;
                            counts[ci][signed_depth_i64(r)] += 1;
                        }
                        i += 1;
                    }
                }
                let mut t = 3;
                while t < axis_len {
                    let rm3 = &u.vals[(t - 3) * tail_len..(t - 2) * tail_len];
                    let rm2 = &u.vals[(t - 2) * tail_len..(t - 1) * tail_len];
                    let rm1 = &u.vals[(t - 1) * tail_len..t * tail_len];
                    let rt = &u.vals[t * tail_len..(t + 1) * tail_len];
                    for (((a3, a2), a1), a0) in rm3[..n4]
                        .chunks_exact(4)
                        .zip(rm2[..n4].chunks_exact(4))
                        .zip(rm1[..n4].chunks_exact(4))
                        .zip(rt[..n4].chunks_exact(4))
                    {
                        let mut d2 = [0i64; 4];
                        let mut d1 = [0i64; 4];
                        let mut d0 = [0i64; 4];
                        for l in 0..4 {
                            d2[l] = (a2[l].wrapping_sub(a3[l]) << sh64) >> sh64;
                            d1[l] = (a1[l].wrapping_sub(a2[l]) << sh64) >> sh64;
                            d0[l] = a0[l].wrapping_sub(a1[l]);
                        }
                        for ci in 0..nc {
                            let c = cands[ci];
                            let mut r = [0i64; 4];
                            if c.c1 == COEF_DIVISOR && c.c2 == 0 {
                                for l in 0..4 {
                                    r[l] = (d0[l].wrapping_sub(d1[l]) << sh64) >> sh64;
                                }
                            } else {
                                let c1 = c.c1 as i64;
                                let c2 = c.c2 as i64;
                                for l in 0..4 {
                                    let pd = (c1
                                        .wrapping_mul(d1[l])
                                        .wrapping_add(c2.wrapping_mul(d2[l]))
                                        .wrapping_add(8)
                                        >> 4)
                                        .clamp(lo64, hi64);
                                    r[l] = (d0[l].wrapping_sub(pd) << sh64) >> sh64;
                                }
                            }
                            push_depths_i64_4(r, &mut counts[ci]);
                        }
                    }
                    let mut i = n4;
                    while i < tail_len {
                        let d2 = (rm2[i].wrapping_sub(rm3[i]) << sh64) >> sh64;
                        let d1 = (rm1[i].wrapping_sub(rm2[i]) << sh64) >> sh64;
                        let d0 = rt[i].wrapping_sub(rm1[i]);
                        for ci in 0..nc {
                            let c = cands[ci];
                            let pd = if c.c1 == COEF_DIVISOR && c.c2 == 0 {
                                d1
                            } else {
                                ((c.c1 as i64)
                                    .wrapping_mul(d1)
                                    .wrapping_add((c.c2 as i64).wrapping_mul(d2))
                                    .wrapping_add(8)
                                    >> 4)
                                    .clamp(lo64, hi64)
                            };
                            let r = (d0.wrapping_sub(pd) << sh64) >> sh64;
                            counts[ci][signed_depth_i64(r)] += 1;
                        }
                        i += 1;
                    }
                    t += 1;
                }
            }
        } else {
            // Wide fallback (`eff_width > 57`).
            for ci in 0..nc {
                let coefs = cands[ci];
                if tail_len == 1 {
                    let mut st = crate::predictor::DeltaAr2State::new(u.vals[0], coefs, eff_width);
                    let mut t = 1;
                    while t < axis_len {
                        let sv = crate::subexp::sign_extend(u.vals[t] as u64, eff_width);
                        let r = st.encode_valid(sv);
                        counts[ci][signed_bit_depth(r).min(eff_width) as usize] += 1;
                        t += 1;
                    }
                } else {
                    if axis_len >= 2 {
                        let r0 = &u.vals[0..tail_len];
                        let r1 = &u.vals[tail_len..2 * tail_len];
                        for i in 0..tail_len {
                            let r = wrap_sub(r1[i], r0[i], eff_width);
                            counts[ci][signed_bit_depth(r).min(eff_width) as usize] += 1;
                        }
                    }
                    if axis_len >= 3 {
                        let r0 = &u.vals[0..tail_len];
                        let r1 = &u.vals[tail_len..2 * tail_len];
                        let r2 = &u.vals[2 * tail_len..3 * tail_len];
                        for i in 0..tail_len {
                            let d1 = wrap_sub(r1[i], r0[i], eff_width);
                            let pd = crate::predictor::predict_ar2(d1, 0, coefs, eff_width);
                            let pl = crate::subexp::wrap_add(r1[i], pd, eff_width);
                            let r = wrap_sub(r2[i], pl, eff_width);
                            counts[ci][signed_bit_depth(r).min(eff_width) as usize] += 1;
                        }
                    }
                    let mut t = 3;
                    while t < axis_len {
                        let rm3 = &u.vals[(t - 3) * tail_len..(t - 2) * tail_len];
                        let rm2 = &u.vals[(t - 2) * tail_len..(t - 1) * tail_len];
                        let rm1 = &u.vals[(t - 1) * tail_len..t * tail_len];
                        let rt = &u.vals[t * tail_len..(t + 1) * tail_len];
                        for i in 0..tail_len {
                            let d1 = wrap_sub(rm1[i], rm2[i], eff_width);
                            let d2 = wrap_sub(rm2[i], rm3[i], eff_width);
                            let pd = crate::predictor::predict_ar2(d1, d2, coefs, eff_width);
                            let pl = crate::subexp::wrap_add(rm1[i], pd, eff_width);
                            let r = wrap_sub(rt[i], pl, eff_width);
                            counts[ci][signed_bit_depth(r).min(eff_width) as usize] += 1;
                        }
                        t += 1;
                    }
                }
            }
        }
    } else {
        for ci in 0..nc {
            let coefs = cands[ci];
            let mut i = 0;
            while i < tail_len {
                let mut t0 = 0;
                while t0 < axis_len && !u.valid[t0 * tail_len + i] {
                    t0 += 1;
                }
                if t0 < axis_len {
                    let anchor = u.vals[t0 * tail_len + i];
                    let mut st = crate::predictor::DeltaAr2State::new(anchor, coefs, eff_width);
                    let mut t = t0 + 1;
                    while t < axis_len {
                        let idx = t * tail_len + i;
                        if u.valid[idx] {
                            let sv = crate::subexp::sign_extend(u.vals[idx] as u64, eff_width);
                            let r = st.encode_valid(sv);
                            counts[ci][signed_bit_depth(r).min(eff_width) as usize] += 1;
                        } else {
                            st.on_nodata();
                        }
                        t += 1;
                    }
                }
                i += 1;
            }
        }
    }

    let mut out = [0u64; 3];
    for ci in 0..nc {
        for d in 0..=ew_u {
            counts[ci][d] += base_counts[d];
        }
        out[ci] = coef_bit_cost(cands[ci]) + best_signed_subexp_k(&counts[ci], eff_width, 0).1;
    }
    out
}

/// Zero-allocation anchor cost estimator for `use_delta` decision in `choose_pass_hint_outside`.
fn estimate_peel_anchor_bits(
    u: &Layer,
    eff_shape: &[usize],
    p: usize,
    axis_len: usize,
    tail_len: usize,
    eff_width: u32,
) -> u64 {
    let m = eff_shape.len();
    if all_true(&u.valid) {
        let anchors = &u.vals[0..tail_len];
        let anchor_valid = tail_len as u64;
        if p + 1 < m {
            let next_axis_len = eff_shape[p + 1];
            let next_tail = shape_product(&eff_shape[p + 2..]);
            let mut dcounts = [0u64; 65];
            let n_anchors_next = next_tail as u64;
            if next_tail == 1 {
                let mut t = 1;
                while t < next_axis_len {
                    let diff = wrap_sub(anchors[t], anchors[t - 1], eff_width);
                    let d = signed_bit_depth(diff).min(eff_width) as usize;
                    dcounts[d] += 1;
                    t += 1;
                }
            } else {
                let mut t = 1;
                while t < next_axis_len {
                    let prev_r = &anchors[(t - 1) * next_tail..t * next_tail];
                    let cur_r = &anchors[t * next_tail..(t + 1) * next_tail];
                    let mut j = 0;
                    while j < next_tail {
                        let diff = wrap_sub(cur_r[j], prev_r[j], eff_width);
                        let d = signed_bit_depth(diff).min(eff_width) as usize;
                        dcounts[d] += 1;
                        j += 1;
                    }
                    t += 1;
                }
            }
            let (_, bits_ad) = best_signed_subexp_k(&dcounts, eff_width, 0);
            (bits_ad + n_anchors_next * (eff_width as u64)).min(anchor_valid * (eff_width as u64))
        } else {
            anchor_valid * (eff_width as u64)
        }
    } else {
        // Extract just the `tail_len` anchors (small: `1/axis_len` of layer).
        let mut a_vals = vec![0i64; tail_len];
        let mut a_valid = vec![false; tail_len];
        let mut anchor_valid = 0u64;
        let mut i = 0;
        while i < tail_len {
            let mut t0 = 0;
            while t0 < axis_len && !u.valid[t0 * tail_len + i] {
                t0 += 1;
            }
            if t0 < axis_len {
                a_vals[i] = u.vals[t0 * tail_len + i];
                a_valid[i] = true;
                anchor_valid += 1;
            }
            i += 1;
        }
        if p + 1 < m {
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
                    if a_valid[idx] {
                        let v = a_vals[idx];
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
        }
    }
}

/// Score `axis_len` stack depth histograms symmetrically for `Homogeneous`/`Identity` vs `Channel`.
fn score_trailing_col_counts(
    col_counts: &[[u64; 65]; MAX_CHANNEL_SLICES],
    all_counts: &mut [u64; 65],
    layer_start_axis: usize,
    eff_shape: &[usize],
    axis_len: usize,
    eff_width: u32,
    k_hdr: u32,
    enable_slice_k: bool,
) -> u64 {
    let layer_shape = &eff_shape[layer_start_axis..];
    let first_len = layer_shape.first().copied().unwrap_or(1);
    let can_last = axis_len >= 2 && axis_len <= MAX_PER_SLICE_K;
    let can_first = layer_shape.len() >= 2 && first_len >= 2 && first_len <= MAX_PER_SLICE_K;
    let mode_hdr_bits: u64 = 1
        + if can_last && can_first {
            2
        } else if can_last || can_first {
            1
        } else {
            0
        };

    let ew_u = eff_width as usize;
    all_counts[..=ew_u].fill(0);
    let mut total_valid = 0u64;
    let mut slice_bits = mode_hdr_bits;
    let mut prev_k: Option<u32> = None;
    let mut c = 0;
    while c < axis_len {
        let mut c_sum = 0u64;
        let mut b = 0;
        while b <= ew_u {
            let cnt = col_counts[c][b];
            all_counts[b] += cnt;
            c_sum += cnt;
            b += 1;
        }
        total_valid += c_sum;
        if enable_slice_k && can_last && c_sum > 0 {
            let (kc, bc) = best_signed_subexp_k(&col_counts[c], eff_width, 0);
            let hdr_cost = match prev_k {
                None => k_hdr as u64,
                Some(pk) => slice_k_delta_len(kc as i64 - pk as i64, k_hdr),
            };
            prev_k = Some(kc);
            slice_bits += hdr_cost + bc;
        }
        c += 1;
    }
    if total_valid == 0 {
        return 0;
    }
    let single_bits = mode_hdr_bits + k_hdr as u64 + best_signed_subexp_k(all_counts, eff_width, 0).1;
    if enable_slice_k && can_last {
        single_bits.min(slice_bits)
    } else {
        single_bits
    }
}

/// Zero-allocation stack-only streaming bit-cost estimator for homogeneous `Ar2` / `Identity` on a
/// Zero-allocation fused stack-only streaming bit-cost estimator for up to 3 homogeneous AR(2)
/// candidates on a trailing channel-eligible axis (`p + 1 == m`, `axis_len <= MAX_CHANNEL_SLICES`),
/// scored identically to `eval_channel_layers_bits_multi` (`is_channel = 0` + `LastAxis` `SliceK`).
fn eval_trailing_ar2_layers_bits_multi(
    layers: &[Layer],
    eff_shape: &[usize],
    axis_len: usize,
    cands: &[Ar2Coefs],
    eff_width: u32,
    enable_slice_k: bool,
) -> [u64; 3] {
    let nc = cands.len();
    debug_assert!(nc >= 1 && nc <= 3);
    let mut totals = [0u64; 3];
    for ci in 0..nc {
        totals[ci] = 1 + coef_bit_cost(cands[ci]);
    }
    let k_hdr = k_header_bits(eff_width, 0);
    let ew_u = eff_width as usize;
    let mut col_counts = [[[0u64; 65]; MAX_CHANNEL_SLICES]; 3];
    let mut all_counts = [0u64; 65];

    let push_rows_valid_fast = |vals: &[i64],
                                o_start: usize,
                                o_end: usize,
                                col_counts: &mut [[[u64; 65]; MAX_CHANNEL_SLICES]; 3]| {
        if eff_width <= 25 {
            let sh32 = 32 - eff_width;
            let half32 = 1i32 << (eff_width - 1);
            let lo32 = -half32;
            let hi32 = half32 - 1;
            let mut o = o_start;
            while o + 4 <= o_end {
                let r0 = &vals[o * axis_len..(o + 1) * axis_len];
                let r1 = &vals[(o + 1) * axis_len..(o + 2) * axis_len];
                let r2 = &vals[(o + 2) * axis_len..(o + 3) * axis_len];
                let r3 = &vals[(o + 3) * axis_len..(o + 4) * axis_len];
                let mut x1 = [0i32; 4];
                let mut x2 = [0i32; 4];
                for c in 0..axis_len {
                    let v = [r0[c] as i32, r1[c] as i32, r2[c] as i32, r3[c] as i32];
                    if c == 0 {
                        let mut d = [0usize; 4];
                        for l in 0..4 {
                            d[l] = signed_depth_i32((v[l] << sh32) >> sh32);
                        }
                        for ci in 0..nc {
                            for l in 0..4 {
                                col_counts[ci][0][d[l]] += 1;
                            }
                        }
                    } else {
                        for ci in 0..nc {
                            let coef = cands[ci];
                            let mut res = [0i32; 4];
                            if coef.is_zero() {
                                for l in 0..4 {
                                    res[l] = (v[l] << sh32) >> sh32;
                                }
                            } else {
                                let c1 = coef.c1;
                                let c2 = coef.c2;
                                for l in 0..4 {
                                    let p = (c1
                                        .wrapping_mul(x1[l])
                                        .wrapping_add(c2.wrapping_mul(x2[l]))
                                        .wrapping_add(8)
                                        >> 4)
                                        .clamp(lo32, hi32);
                                    res[l] = (v[l].wrapping_sub(p) << sh32) >> sh32;
                                }
                            }
                            for l in 0..4 {
                                col_counts[ci][c][signed_depth_i32(res[l])] += 1;
                            }
                        }
                    }
                    x2 = x1;
                    x1 = v;
                }
                o += 4;
            }
            while o < o_end {
                let row = &vals[o * axis_len..(o + 1) * axis_len];
                let mut x1 = 0i32;
                let mut x2 = 0i32;
                for c in 0..axis_len {
                    let v = row[c] as i32;
                    for ci in 0..nc {
                        let coef = cands[ci];
                        let r = if coef.is_zero() {
                            (v << sh32) >> sh32
                        } else {
                            let p = (coef
                                .c1
                                .wrapping_mul(x1)
                                .wrapping_add(coef.c2.wrapping_mul(x2))
                                .wrapping_add(8)
                                >> 4)
                                .clamp(lo32, hi32);
                            (v.wrapping_sub(p) << sh32) >> sh32
                        };
                        col_counts[ci][c][signed_depth_i32(r)] += 1;
                    }
                    x2 = x1;
                    x1 = v;
                }
                o += 1;
            }
        } else if eff_width <= 57 {
            let sh64 = 64 - eff_width;
            let half64 = 1i64 << (eff_width - 1);
            let lo64 = -half64;
            let hi64 = half64 - 1;
            let mut o = o_start;
            while o + 4 <= o_end {
                let r0 = &vals[o * axis_len..(o + 1) * axis_len];
                let r1 = &vals[(o + 1) * axis_len..(o + 2) * axis_len];
                let r2 = &vals[(o + 2) * axis_len..(o + 3) * axis_len];
                let r3 = &vals[(o + 3) * axis_len..(o + 4) * axis_len];
                let mut x1 = [0i64; 4];
                let mut x2 = [0i64; 4];
                for c in 0..axis_len {
                    let v = [r0[c], r1[c], r2[c], r3[c]];
                    if c == 0 {
                        let mut d = [0usize; 4];
                        for l in 0..4 {
                            d[l] = signed_depth_i64((v[l] << sh64) >> sh64);
                        }
                        for ci in 0..nc {
                            for l in 0..4 {
                                col_counts[ci][0][d[l]] += 1;
                            }
                        }
                    } else {
                        for ci in 0..nc {
                            let coef = cands[ci];
                            let mut res = [0i64; 4];
                            if coef.is_zero() {
                                for l in 0..4 {
                                    res[l] = (v[l] << sh64) >> sh64;
                                }
                            } else {
                                let c1 = coef.c1 as i64;
                                let c2 = coef.c2 as i64;
                                for l in 0..4 {
                                    let p = (c1
                                        .wrapping_mul(x1[l])
                                        .wrapping_add(c2.wrapping_mul(x2[l]))
                                        .wrapping_add(8)
                                        >> 4)
                                        .clamp(lo64, hi64);
                                    res[l] = (v[l].wrapping_sub(p) << sh64) >> sh64;
                                }
                            }
                            for l in 0..4 {
                                col_counts[ci][c][signed_depth_i64(res[l])] += 1;
                            }
                        }
                    }
                    x2 = x1;
                    x1 = v;
                }
                o += 4;
            }
            while o < o_end {
                let row = &vals[o * axis_len..(o + 1) * axis_len];
                let mut x1 = 0i64;
                let mut x2 = 0i64;
                for c in 0..axis_len {
                    let v = row[c];
                    for ci in 0..nc {
                        let coef = cands[ci];
                        let r = if coef.is_zero() {
                            (v << sh64) >> sh64
                        } else {
                            let p = ((coef.c1 as i64)
                                .wrapping_mul(x1)
                                .wrapping_add((coef.c2 as i64).wrapping_mul(x2))
                                .wrapping_add(8)
                                >> 4)
                                .clamp(lo64, hi64);
                            (v.wrapping_sub(p) << sh64) >> sh64
                        };
                        col_counts[ci][c][signed_depth_i64(r)] += 1;
                    }
                    x2 = x1;
                    x1 = v;
                }
                o += 1;
            }
        } else {
            let mut o = o_start;
            while o < o_end {
                let row = &vals[o * axis_len..(o + 1) * axis_len];
                let mut x1 = 0i64;
                let mut x2 = 0i64;
                for c in 0..axis_len {
                    let v = row[c];
                    for ci in 0..nc {
                        let coef = cands[ci];
                        let r = if coef.is_zero() {
                            v
                        } else {
                            let pred = crate::predictor::predict_ar2(x1, x2, coef, eff_width);
                            wrap_sub(v, pred, eff_width)
                        };
                        col_counts[ci][c][signed_bit_depth(r).min(eff_width) as usize] += 1;
                    }
                    x2 = x1;
                    x1 = v;
                }
                o += 1;
            }
        }
    };

    let push_row_masked = |vals: &[i64],
                           valid: &[bool],
                           base: usize,
                           col_counts: &mut [[[u64; 65]; MAX_CHANNEL_SLICES]; 3]| {
        for ci in 0..nc {
            let mut st = Ar2State::new(cands[ci], eff_width);
            let mut c = 0;
            while c < axis_len {
                let idx = base + c;
                if valid[idx] {
                    let sv = crate::subexp::sign_extend(vals[idx] as u64, eff_width);
                    let r = st.encode_valid(sv);
                    col_counts[ci][c][signed_bit_depth(r).min(eff_width) as usize] += 1;
                } else {
                    st.on_nodata();
                }
                c += 1;
            }
        }
    };

    let mut li = 0;
    while li < layers.len() {
        let layer = &layers[li];
        let outer = layer.vals.len() / axis_len;
        for ci in 0..nc {
            for c in 0..axis_len {
                col_counts[ci][c][..=ew_u].fill(0);
            }
        }
        if let Some(k0) = valid_true_suffix_start(&layer.valid) {
            let mut o = k0 / axis_len;
            if k0 % axis_len != 0 && o < outer {
                push_row_masked(&layer.vals, &layer.valid, o * axis_len, &mut col_counts);
                o += 1;
            }
            if o < outer {
                push_rows_valid_fast(&layer.vals, o, outer, &mut col_counts);
            }
        } else {
            let mut o = 0;
            while o < outer {
                let base = o * axis_len;
                let rvalid = &layer.valid[base..base + axis_len];
                if all_true(rvalid) {
                    push_rows_valid_fast(&layer.vals, o, o + 1, &mut col_counts);
                } else if !all_false(rvalid) {
                    push_row_masked(&layer.vals, &layer.valid, base, &mut col_counts);
                }
                o += 1;
            }
        }
        for ci in 0..nc {
            totals[ci] += score_trailing_col_counts(
                &col_counts[ci],
                &mut all_counts,
                layer.start_axis,
                eff_shape,
                axis_len,
                eff_width,
                k_hdr,
                enable_slice_k,
            );
        }
        li += 1;
    }
    totals
}

/// Zero-allocation fused stack-only streaming bit-cost estimator for 1 or 2 `BodyPass::Channel`
/// gain vectors (`gains_ols`, `gains_rob`).
fn eval_channel_layers_bits_multi(
    layers: &[Layer],
    eff_shape: &[usize],
    axis_len: usize,
    gain_cands: &[&[i32]],
    eff_width: u32,
    enable_slice_k: bool,
) -> [u64; 2] {
    let nc = gain_cands.len();
    debug_assert!(nc >= 1 && nc <= 2);
    let mut totals = [0u64; 2];
    for ci in 0..nc {
        let mut cost_c = 1u64; // `is_channel = 1` bit
        for &g in gain_cands[ci] {
            if g == 0 {
                cost_c += 1;
            } else {
                let d = signed_bit_depth(g as i64).min(COEF_SHIFT + 3);
                cost_c += 1 + signed_subexp_len(d, COEF_SHIFT, COEF_SHIFT + 3) as u64;
            }
        }
        totals[ci] = cost_c;
    }
    let k_hdr = k_header_bits(eff_width, 0);
    let ew_u = eff_width as usize;
    let mut col_counts = [[[0u64; 65]; MAX_CHANNEL_SLICES]; 2];
    let mut all_counts = [0u64; 65];

    let push_rows_valid_fast = |vals: &[i64],
                                o_start: usize,
                                o_end: usize,
                                col_counts: &mut [[[u64; 65]; MAX_CHANNEL_SLICES]; 2]| {
        if eff_width <= 24 {
            let sh32 = 32 - eff_width;
            let half32 = 1i32 << (eff_width - 1);
            let lo32 = -half32;
            let hi32 = half32 - 1;
            let mut o = o_start;
            while o + 4 <= o_end {
                let r0 = &vals[o * axis_len..(o + 1) * axis_len];
                let r1 = &vals[(o + 1) * axis_len..(o + 2) * axis_len];
                let r2 = &vals[(o + 2) * axis_len..(o + 3) * axis_len];
                let r3 = &vals[(o + 3) * axis_len..(o + 4) * axis_len];
                let mut prev = [r0[0] as i32, r1[0] as i32, r2[0] as i32, r3[0] as i32];
                {
                    let mut d = [0usize; 4];
                    for l in 0..4 {
                        d[l] = signed_depth_i32((prev[l] << sh32) >> sh32);
                    }
                    for ci in 0..nc {
                        for l in 0..4 {
                            col_counts[ci][0][d[l]] += 1;
                        }
                    }
                }
                for c in 1..axis_len {
                    let cur = [r0[c] as i32, r1[c] as i32, r2[c] as i32, r3[c] as i32];
                    for ci in 0..nc {
                        let g = gain_cands[ci][c - 1];
                        let mut res = [0i32; 4];
                        if g != 0 {
                            for l in 0..4 {
                                let pred =
                                    (g.wrapping_mul(prev[l]).wrapping_add(8) >> 4).clamp(lo32, hi32);
                                res[l] = (cur[l].wrapping_sub(pred) << sh32) >> sh32;
                            }
                        } else {
                            for l in 0..4 {
                                res[l] = (cur[l] << sh32) >> sh32;
                            }
                        }
                        for l in 0..4 {
                            col_counts[ci][c][signed_depth_i32(res[l])] += 1;
                        }
                    }
                    prev = cur;
                }
                o += 4;
            }
            while o < o_end {
                let row = &vals[o * axis_len..(o + 1) * axis_len];
                let mut prev = row[0] as i32;
                let d0 = signed_depth_i32((prev << sh32) >> sh32);
                for ci in 0..nc {
                    col_counts[ci][0][d0] += 1;
                }
                for c in 1..axis_len {
                    let cur = row[c] as i32;
                    for ci in 0..nc {
                        let g = gain_cands[ci][c - 1];
                        let r = if g != 0 {
                            let pred = (g.wrapping_mul(prev).wrapping_add(8) >> 4).clamp(lo32, hi32);
                            (cur.wrapping_sub(pred) << sh32) >> sh32
                        } else {
                            (cur << sh32) >> sh32
                        };
                        col_counts[ci][c][signed_depth_i32(r)] += 1;
                    }
                    prev = cur;
                }
                o += 1;
            }
        } else if eff_width <= 56 {
            let sh64 = 64 - eff_width;
            let half64 = 1i64 << (eff_width - 1);
            let lo64 = -half64;
            let hi64 = half64 - 1;
            let mut o = o_start;
            while o + 4 <= o_end {
                let r0 = &vals[o * axis_len..(o + 1) * axis_len];
                let r1 = &vals[(o + 1) * axis_len..(o + 2) * axis_len];
                let r2 = &vals[(o + 2) * axis_len..(o + 3) * axis_len];
                let r3 = &vals[(o + 3) * axis_len..(o + 4) * axis_len];
                let mut prev = [r0[0], r1[0], r2[0], r3[0]];
                {
                    let mut d = [0usize; 4];
                    for l in 0..4 {
                        d[l] = signed_depth_i64((prev[l] << sh64) >> sh64);
                    }
                    for ci in 0..nc {
                        for l in 0..4 {
                            col_counts[ci][0][d[l]] += 1;
                        }
                    }
                }
                for c in 1..axis_len {
                    let cur = [r0[c], r1[c], r2[c], r3[c]];
                    for ci in 0..nc {
                        let g = gain_cands[ci][c - 1] as i64;
                        let mut res = [0i64; 4];
                        if g != 0 {
                            for l in 0..4 {
                                let pred =
                                    (g.wrapping_mul(prev[l]).wrapping_add(8) >> 4).clamp(lo64, hi64);
                                res[l] = (cur[l].wrapping_sub(pred) << sh64) >> sh64;
                            }
                        } else {
                            for l in 0..4 {
                                res[l] = (cur[l] << sh64) >> sh64;
                            }
                        }
                        for l in 0..4 {
                            col_counts[ci][c][signed_depth_i64(res[l])] += 1;
                        }
                    }
                    prev = cur;
                }
                o += 4;
            }
            while o < o_end {
                let row = &vals[o * axis_len..(o + 1) * axis_len];
                let mut prev = row[0];
                let d0 = signed_depth_i64((prev << sh64) >> sh64);
                for ci in 0..nc {
                    col_counts[ci][0][d0] += 1;
                }
                for c in 1..axis_len {
                    let cur = row[c];
                    for ci in 0..nc {
                        let g = gain_cands[ci][c - 1] as i64;
                        let r = if g != 0 {
                            let pred = (g.wrapping_mul(prev).wrapping_add(8) >> 4).clamp(lo64, hi64);
                            (cur.wrapping_sub(pred) << sh64) >> sh64
                        } else {
                            (cur << sh64) >> sh64
                        };
                        col_counts[ci][c][signed_depth_i64(r)] += 1;
                    }
                    prev = cur;
                }
                o += 1;
            }
        } else {
            let mut o = o_start;
            while o < o_end {
                let row = &vals[o * axis_len..(o + 1) * axis_len];
                let d0 = signed_bit_depth(row[0]).min(eff_width) as usize;
                for ci in 0..nc {
                    col_counts[ci][0][d0] += 1;
                }
                for c in 1..axis_len {
                    for ci in 0..nc {
                        let g = gain_cands[ci][c - 1];
                        let v = if g != 0 {
                            let pred = crate::predictor::predict_gain(row[c - 1], g, eff_width);
                            wrap_sub(row[c], pred, eff_width)
                        } else {
                            row[c]
                        };
                        col_counts[ci][c][signed_bit_depth(v).min(eff_width) as usize] += 1;
                    }
                }
                o += 1;
            }
        }
    };

    let push_row_masked = |vals: &[i64],
                           valid: &[bool],
                           base: usize,
                           col_counts: &mut [[[u64; 65]; MAX_CHANNEL_SLICES]; 2]| {
        if valid[base] {
            let d0 = signed_bit_depth(vals[base]).min(eff_width) as usize;
            for ci in 0..nc {
                col_counts[ci][0][d0] += 1;
            }
        }
        let mut c = 1;
        while c < axis_len {
            if valid[base + c] {
                for ci in 0..nc {
                    let g = gain_cands[ci][c - 1];
                    let v = if g != 0 && valid[base + c - 1] {
                        let pred = crate::predictor::predict_gain(vals[base + c - 1], g, eff_width);
                        wrap_sub(vals[base + c], pred, eff_width)
                    } else {
                        vals[base + c]
                    };
                    col_counts[ci][c][signed_bit_depth(v).min(eff_width) as usize] += 1;
                }
            }
            c += 1;
        }
    };

    let mut li = 0;
    while li < layers.len() {
        let layer = &layers[li];
        let outer = layer.vals.len() / axis_len;
        for ci in 0..nc {
            for c in 0..axis_len {
                col_counts[ci][c][..=ew_u].fill(0);
            }
        }
        if let Some(k0) = valid_true_suffix_start(&layer.valid) {
            let mut o = k0 / axis_len;
            if k0 % axis_len != 0 && o < outer {
                push_row_masked(&layer.vals, &layer.valid, o * axis_len, &mut col_counts);
                o += 1;
            }
            if o < outer {
                push_rows_valid_fast(&layer.vals, o, outer, &mut col_counts);
            }
        } else {
            let mut o = 0;
            while o < outer {
                let base = o * axis_len;
                let rvalid = &layer.valid[base..base + axis_len];
                if all_true(rvalid) {
                    push_rows_valid_fast(&layer.vals, o, o + 1, &mut col_counts);
                } else if !all_false(rvalid) {
                    push_row_masked(&layer.vals, &layer.valid, base, &mut col_counts);
                }
                o += 1;
            }
        }
        for ci in 0..nc {
            totals[ci] += score_trailing_col_counts(
                &col_counts[ci],
                &mut all_counts,
                layer.start_axis,
                eff_shape,
                axis_len,
                eff_width,
                k_hdr,
                enable_slice_k,
            );
        }
        li += 1;
    }
    totals
}

/// Untrusted heuristic oracle choosing `(body_pass, use_delta, undiff_coefs)` at pass `p` (`axis_len >= 2`).
/// All returned coefficients/gains are sanitized inside verified `lp_encode.rs` before use.
pub(crate) fn choose_pass_hint_outside(
    p: usize,
    eff_shape: &[usize],
    undiff: &Option<Layer>,
    diff_layers: &[Layer],
    eff_width: u32,
    _enable_rice: bool,
    enable_slice_k: bool,
) -> (BodyPass, bool, Ar2Coefs) {
    let m = eff_shape.len();
    let axis_len = eff_shape[p];
    let tail_len = shape_product(&eff_shape[p + 1..]);
    let can_channel = p + 1 == m && axis_len <= MAX_CHANNEL_SLICES && !diff_layers.is_empty();

    let body_pass = if diff_layers.is_empty() {
        BodyPass::Identity
    } else if !can_channel {
        let (c_ols, c_rob) = fit_body_ar2_pair(diff_layers, eff_shape, p, eff_width);
        let coefs = if c_rob != c_ols {
            let costs = eval_ar2_layers_bits_multi(
                diff_layers,
                eff_shape,
                p,
                &[c_ols, c_rob],
                eff_width,
            );
            if costs[1] < costs[0] { c_rob } else { c_ols }
        } else {
            c_ols
        };
        if coefs.is_zero() {
            BodyPass::Identity
        } else {
            BodyPass::Homogeneous(coefs)
        }
    } else {
        let (c_ols, c_rob) = fit_body_ar2_pair(diff_layers, eff_shape, p, eff_width);
        let z_coefs = Ar2Coefs::default();
        let mut h_cands = [c_ols; 3];
        let mut n_h = 1usize;
        if c_rob != c_ols {
            h_cands[n_h] = c_rob;
            n_h += 1;
        }
        if !c_ols.is_zero() && !c_rob.is_zero() {
            h_cands[n_h] = z_coefs;
            n_h += 1;
        }
        let h_costs = eval_trailing_ar2_layers_bits_multi(
            diff_layers,
            eff_shape,
            axis_len,
            &h_cands[..n_h],
            eff_width,
            enable_slice_k,
        );
        let mut coefs_h = h_cands[0];
        let mut cost_h = h_costs[0];
        let mut hi = 1;
        while hi < n_h {
            if h_cands[hi].is_zero() {
                if h_costs[hi] <= cost_h {
                    coefs_h = h_cands[hi];
                    cost_h = h_costs[hi];
                }
            } else if h_costs[hi] < cost_h {
                coefs_h = h_cands[hi];
                cost_h = h_costs[hi];
            }
            hi += 1;
        }

        let (gains_ols, gains_rob) = fit_channel_gains_pair(diff_layers, axis_len);
        let (gains, cost_c) = if gains_rob != gains_ols {
            let g_costs = eval_channel_layers_bits_multi(
                diff_layers,
                eff_shape,
                axis_len,
                &[&gains_ols, &gains_rob],
                eff_width,
                enable_slice_k,
            );
            if g_costs[1] < g_costs[0] {
                (gains_rob, g_costs[1])
            } else {
                (gains_ols, g_costs[0])
            }
        } else {
            let g_costs = eval_channel_layers_bits_multi(
                diff_layers,
                eff_shape,
                axis_len,
                &[&gains_ols],
                eff_width,
                enable_slice_k,
            );
            (gains_ols, g_costs[0])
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
        let c_d2 = Ar2Coefs {
            c1: COEF_DIVISOR,
            c2: 0,
        };
        let mut d_cands = [c_ols; 3];
        let mut n_d = 1usize;
        if axis_len >= 4 && c_rob != c_ols {
            d_cands[n_d] = c_rob;
            n_d += 1;
        }
        if axis_len >= 4 && c_d2 != c_ols && c_d2 != c_rob {
            d_cands[n_d] = c_d2;
            n_d += 1;
        }
        let d_costs = eval_peel_delta_bits_multi(u, axis_len, tail_len, &d_cands[..n_d], eff_width);
        let mut c_delta = d_cands[0];
        let mut bits_d_total = d_costs[0];
        let mut di = 1;
        while di < n_d {
            if d_costs[di] < bits_d_total {
                c_delta = d_cands[di];
                bits_d_total = d_costs[di];
            }
            di += 1;
        }

        let anchor_est = estimate_peel_anchor_bits(u, eff_shape, p, axis_len, tail_len, eff_width);
        let cost_delta = bits_d_total + anchor_est;

        let u_slice = core::slice::from_ref(u);
        let (c_nd_ols, c_nd_rob) = fit_body_ar2_pair(u_slice, eff_shape, p, eff_width);
        let (c_nodelta, cost_nodelta) = if c_nd_rob != c_nd_ols {
            let nd_costs = eval_ar2_layers_bits_multi(
                u_slice,
                eff_shape,
                p,
                &[c_nd_ols, c_nd_rob],
                eff_width,
            );
            if nd_costs[1] < nd_costs[0] {
                (c_nd_rob, nd_costs[1])
            } else {
                (c_nd_ols, nd_costs[0])
            }
        } else {
            let nd_costs =
                eval_ar2_layers_bits_multi(u_slice, eff_shape, p, &[c_nd_ols], eff_width);
            (c_nd_ols, nd_costs[0])
        };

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
    let suffix_k0 = valid_true_suffix_start(&layer.valid);
    let (n_valid, n_zero) = if let Some(k0) = suffix_k0 {
        let nv = layer.vals.len() - k0;
        let nz = layer.vals[k0..].iter().filter(|&&v| v == 0).count();
        (nv, nz)
    } else {
        let mut nv = 0usize;
        let mut nz = 0usize;
        let mut vi = 0;
        while vi < layer.vals.len() {
            if layer.valid[vi] {
                nv += 1;
                if layer.vals[vi] == 0 {
                    nz += 1;
                }
            }
            vi += 1;
        }
        (nv, nz)
    };
    if n_valid == 0 {
        return crate::layer_entropy::LayerEntropyChoice::AllZero;
    }
    if allow_sparse && n_zero == n_valid {
        return crate::layer_entropy::LayerEntropyChoice::AllZero;
    }
    let (use_rice, slice_mode, ks, dense_bits) =
        choose_layer_entropy(layer, eff_shape, eff_width, allow_rice, allow_slice, suffix_k0);
    if allow_sparse && n_zero * 2 > n_valid && n_valid >= 16 {
        let layer_shape = &eff_shape[layer.start_axis..];
        let mut nz_mask = vec![false; layer.vals.len()];
        let mut nz_counts = [0u64; 65];
        if let Some(k0) = suffix_k0 {
            let mut i = k0;
            while i < layer.vals.len() {
                let val = layer.vals[i];
                if val != 0 {
                    nz_mask[i] = true;
                    let enc_v = if val > 0 { val - 1 } else { val };
                    let d = signed_bit_depth(enc_v).min(eff_width) as usize;
                    nz_counts[d] += 1;
                }
                i += 1;
            }
        } else {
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
    let total_elems = data.len() / dtype.byte_width();
    if let Ok(out) = crate::tile_proof::extract_subchunk_raw_verified(
        data,
        dtype,
        full_shape,
        full_strides,
        origin,
        sc_shape,
        total_elems,
    ) {
        return out;
    }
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

/// Unit-stride in-place AR(2) forward pass over `(vals, valid)` along `axis_len` with stride `inner`.
fn apply_ar2_forward_slice(
    vals: &mut [i64],
    valid: &[bool],
    axis_len: usize,
    inner: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
) {
    if axis_len < 2 || coefs.is_zero() || inner == 0 {
        return;
    }
    let block = axis_len * inner;
    let outer = vals.len() / block;
    let run_block_valid = |vals: &mut [i64], base: usize| {
        if inner == 1 {
            let mut x1 = 0i64;
            let mut x2 = 0i64;
            for t in 0..axis_len {
                let v = vals[base + t];
                let pred = crate::predictor::predict_ar2(x1, x2, coefs, eff_width);
                vals[base + t] = wrap_sub(v, pred, eff_width);
                x2 = x1;
                x1 = v;
            }
        } else {
            for t in (2..axis_len).rev() {
                let row_t = base + t * inner;
                let row_m1 = row_t - inner;
                let row_m2 = row_m1 - inner;
                for i in 0..inner {
                    let pred =
                        crate::predictor::predict_ar2(vals[row_m1 + i], vals[row_m2 + i], coefs, eff_width);
                    vals[row_t + i] = wrap_sub(vals[row_t + i], pred, eff_width);
                }
            }
            let row_1 = base + inner;
            for i in 0..inner {
                let pred = crate::predictor::predict_ar2(vals[base + i], 0, coefs, eff_width);
                vals[row_1 + i] = wrap_sub(vals[row_1 + i], pred, eff_width);
            }
        }
    };
    let run_block_masked = |vals: &mut [i64], base: usize| {
        for i in 0..inner {
            let mut st = Ar2State::new(coefs, eff_width);
            for t in 0..axis_len {
                let idx = base + t * inner + i;
                if valid[idx] {
                    vals[idx] = st.encode_valid(vals[idx]);
                } else {
                    st.on_nodata();
                }
            }
        }
    };

    if let Some(k0) = valid_true_suffix_start(valid) {
        let mut o = k0 / block;
        if k0 % block != 0 && o < outer {
            run_block_masked(vals, o * block);
            o += 1;
        }
        while o < outer {
            run_block_valid(vals, o * block);
            o += 1;
        }
    } else {
        for o in 0..outer {
            let base = o * block;
            let bvalid = &valid[base..base + block];
            if all_true(bvalid) {
                run_block_valid(vals, base);
            } else if !all_false(bvalid) {
                run_block_masked(vals, base);
            }
        }
    }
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
        let mut fv = Vec::new();
        let mut fm = Vec::new();
        for (vals, valid, shape) in diff_layers {
            let axis_len = shape[axis_in_diff];
            if axis_len < 3 {
                continue;
            }
            let inner = shape_product(&shape[axis_in_diff + 1..]);
            let block = axis_len * inner;
            let outer = vals.len() / block;
            if let Some(k0) = valid_true_suffix_start(valid) {
                let mut o = k0 / block;
                if k0 % block != 0 && o < outer {
                    if fv.len() < axis_len {
                        fv.resize(axis_len, 0);
                        fm.resize(axis_len, false);
                    }
                    let base = o * block;
                    for i in 0..inner {
                        for t in 0..axis_len {
                            let idx = base + t * inner + i;
                            fv[t] = vals[idx];
                            fm[t] = valid[idx];
                        }
                        gram.push_fiber(&fv[..axis_len], &fm[..axis_len], true);
                    }
                    o += 1;
                }
                while o < outer {
                    gram.push_block_all_valid(vals, o * block, axis_len, inner, eff_width);
                    o += 1;
                }
            } else {
                for o in 0..outer {
                    let base = o * block;
                    let bvalid = &valid[base..base + block];
                    if all_true(bvalid) {
                        gram.push_block_all_valid(vals, base, axis_len, inner, eff_width);
                    } else if !all_false(bvalid) {
                        if fv.len() < axis_len {
                            fv.resize(axis_len, 0);
                            fm.resize(axis_len, false);
                        }
                        for i in 0..inner {
                            for t in 0..axis_len {
                                let idx = base + t * inner + i;
                                fv[t] = vals[idx];
                                fm[t] = valid[idx];
                            }
                            gram.push_fiber(&fv[..axis_len], &fm[..axis_len], true);
                        }
                    }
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
                apply_ar2_forward_slice(&mut v, valid, axis_len, inner, coefs, eff_width);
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

/// Evaluate total encoded bytes for each candidate `DimPlan` across `raw_samples`,
/// parallelizing independent `(plan, sample)` trials via `par::run` with deterministic reduction.
fn eval_plans_bytes_batch(
    plans: &[DimPlan],
    raw_samples: &[(Vec<u64>, Vec<usize>)],
    dtype: Dtype,
    config: &EncodeConfig,
) -> Vec<usize> {
    let n_plans = plans.len();
    let n_samp = raw_samples.len();
    if n_plans == 0 || n_samp == 0 {
        return vec![0usize; n_plans];
    }
    let mut trial_cfg = config.clone();
    trial_cfg.num_threads = 1;
    let total_tasks = n_plans * n_samp;
    let sample_elems: usize = raw_samples.iter().map(|(r, _)| r.len()).sum();
    let eff_threads =
        crate::par::effective_threads(config.num_threads, sample_elems.saturating_mul(n_plans));

    let mut totals = vec![0usize; n_plans];
    if eff_threads > 1 && total_tasks > 1 {
        let slots = crate::par::run(total_tasks, eff_threads, &|ti: usize| {
            let pi = ti / n_samp;
            let si = ti % n_samp;
            let (ref raw, ref sc_shape) = raw_samples[si];
            crate::lp_encode::encode_one_subchunk_for_order_trial(
                raw, sc_shape, &plans[pi], dtype, &trial_cfg,
            )
        });
        for (ti, slot) in slots.into_iter().enumerate() {
            let pi = ti / n_samp;
            let si = ti % n_samp;
            let b = slot.unwrap_or_else(|| {
                let (ref raw, ref sc_shape) = raw_samples[si];
                crate::lp_encode::encode_one_subchunk_for_order_trial(
                    raw, sc_shape, &plans[pi], dtype, &trial_cfg,
                )
            });
            totals[pi] += b;
        }
    } else {
        for pi in 0..n_plans {
            for (raw, sc_shape) in raw_samples {
                totals[pi] += crate::lp_encode::encode_one_subchunk_for_order_trial(
                    raw, sc_shape, &plans[pi], dtype, &trial_cfg,
                );
            }
        }
    }
    totals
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
            let corr_samples: Vec<(Vec<i64>, Vec<bool>, Vec<usize>)> = mapped_samples
                .iter()
                .map(|(v, m, s, _)| (v.clone(), m.clone(), s.clone()))
                .collect();
            let corr_plan = select_order_greedy_corr(&corr_samples, ndim);
            let has_distinct_corr = corr_plan.perm != plan1.perm && corr_plan.perm != plan2.perm;
            let mut cand_plans = vec![plan1, plan2];
            if has_distinct_corr {
                cand_plans.push(corr_plan);
            }
            let bytes = eval_plans_bytes_batch(&cand_plans, raw_samples, dtype, config);
            let (greedy_idx, greedy_bytes) = if bytes[1] < bytes[0] {
                (1usize, bytes[1])
            } else {
                (0usize, bytes[0])
            };
            if has_distinct_corr && bytes[2] < greedy_bytes {
                return cand_plans.swap_remove(2);
            }
            return cand_plans.swap_remove(greedy_idx);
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
    let bytes = eval_plans_bytes_batch(&perms, raw_samples, dtype, config);
    let mut best_idx = 0usize;
    let mut best_bits = usize::MAX;
    for (pi, &total_bytes) in bytes.iter().enumerate() {
        if total_bytes < best_bits {
            best_bits = total_bytes;
            best_idx = pi;
        }
    }
    perms.into_iter().nth(best_idx).unwrap_or_else(|| DimPlan::identity(ndim))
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

/// Encode an arbitrary ND C-contiguous little-endian array into a self-describing `LPCodec1` chunk.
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

