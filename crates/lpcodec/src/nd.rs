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

use crate::bitstream::{BitReader, BitWriter};
use crate::dtype::{
    Dtype, NodataValue, bf16_bits_to_f64, checked_num_elements, f16_bits_to_f64, int_raw_to_signed,
    read_raw_element, write_raw_element,
};
use crate::error::LpcodecError;
use crate::float_map::{
    FloatTransformMeta, canonical_nan_bits, float_forward_with_tolerance, float_inverse,
};
use crate::mask::{decode_mask, encode_mask};
use crate::ols::{Ar2Gram, fit_cross_gain};
use crate::order::{
    DimPlan, OrderStrategy, compute_strides, permute_slice, select_order_greedy_corr,
    unpermute_slice,
};
use crate::predictor::{
    Ar2Coefs, Ar2State, COEF_DIVISOR, COEF_SHIFT, DeltaAr2State, predict_gain, sanitize_ar2,
};
use crate::quant::{
    Tolerance, bitround_raw, int_quant_eff_width, int_quant_forward, int_quant_inverse,
};
use crate::subexp::{
    DualEntropyHist, best_signed_subexp_k, k_header_bits, read_rice_esc, read_signed_subexp,
    read_unsigned_subexp, sign_extend, signed_bit_depth, signed_subexp_len, wrap_add, wrap_sub,
    write_rice_esc, write_signed_subexp, write_unsigned_subexp,
};

pub const MAGIC: [u8; 8] = *b"LPCodecD";
pub const MAX_CHANNEL_SLICES: usize = 16;
pub const MAX_PER_SLICE_K: usize = 256;

const SC_MODE_ALL_NODATA: u64 = 0;
const SC_MODE_CONSTANT: u64 = 1;
const SC_MODE_RAW: u64 = 2;
const SC_MODE_LP: u64 = 3;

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
    /// Enable correlation-aware ND sub-chunk shaping when `subchunk_shape` is `None`.
    pub enable_corr_aware_subchunk: bool,
    /// Enable per-layer `Rice(k)+Esc16` alongside `Subexp(k)` (encoder-only choice).
    pub enable_rice: bool,
    /// Enable per-slice `FirstAxis`/`LastAxis` delta-coded `k` (encoder-only choice).
    pub enable_slice_k: bool,
    /// Enable `sparse_zero` layer coding and `dominant_bg` pre-masking (encoder-only choice).
    pub enable_sparse_bg: bool,
}

impl EncodeConfig {
    pub fn with_effort(effort: Effort) -> Self {
        let order_strategy = match effort {
            Effort::Fast => OrderStrategy::GreedyCorr,
            Effort::Default => OrderStrategy::GreedyForward,
            Effort::Best => OrderStrategy::Exhaustive,
        };
        Self {
            order_strategy,
            ..Self::default()
        }
    }
}

impl Default for EncodeConfig {
    fn default() -> Self {
        Self {
            nodata: NodataValue::None,
            order_strategy: OrderStrategy::GreedyForward,
            subchunk_shape: None,
            subchunk_target_elems: 16384,
            order_sample_subchunks: 8,
            tolerance: Tolerance::Lossless,
            enable_decimal_float: true,
            enable_corr_aware_subchunk: true,
            enable_rice: true,
            enable_slice_k: true,
            enable_sparse_bg: true,
        }
    }
}

/// Decoded array returned by `decode_array`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedArray {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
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

/// Compute a balanced ND sub-chunk shape fitting within `target_elems`.
pub fn compute_subchunk_shape(shape: &[usize], target_elems: usize) -> Vec<usize> {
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
    let step = (num_elems / MAX_PROBES).max(1);
    let mut global_vals: Vec<f64> = Vec::with_capacity(MAX_PROBES.min(num_elems));
    let mut axis_diffs: Vec<Vec<f64>> = (0..ndim)
        .map(|_| Vec::with_capacity(MAX_PROBES.min(num_elems)))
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
            if let Tolerance::Relative { keepbits } = tolerance {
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
    let mut idx = 0usize;
    while idx < num_elems {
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
        idx += step;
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
pub fn compute_subchunk_shape_corr_aware(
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

#[derive(Debug, Clone)]
struct Layer {
    start_axis: usize,
    vals: Vec<i64>,
    valid: Vec<bool>,
}

#[derive(Debug, Clone)]
enum BodyPass {
    Identity,
    Homogeneous(Ar2Coefs),
    Channel(Vec<i32>),
}

#[derive(Debug, Clone)]
struct PassHeader {
    axis_len: usize,
    has_undiff: bool,
    use_delta: bool,
    body: BodyPass,
    undiff_coefs: Option<Ar2Coefs>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SliceKMode {
    Single,
    LastAxis,
    FirstAxis,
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

fn write_ar2_coefs(writer: &mut BitWriter, coefs: Option<Ar2Coefs>) {
    match coefs {
        None => writer.write_bit(false),
        Some(c) if c.is_zero() => writer.write_bit(false),
        Some(c) => {
            writer.write_bit(true);
            let k = COEF_SHIFT - 1;
            write_signed_subexp(writer, c.c1 as i64, k, COEF_SHIFT + 2);
            write_signed_subexp(writer, c.c2 as i64, k, COEF_SHIFT + 1);
        }
    }
}

fn read_ar2_coefs(reader: &mut BitReader<'_>) -> Result<Ar2Coefs, LpcodecError> {
    if !reader.read_bit()? {
        return Ok(Ar2Coefs::default());
    }
    let k = COEF_SHIFT - 1;
    let c1 = read_signed_subexp(reader, k, COEF_SHIFT + 2)? as i32;
    let c2 = read_signed_subexp(reader, k, COEF_SHIFT + 1)? as i32;
    Ok(sanitize_ar2(c1, c2))
}

fn apply_ar2_forward_layer(
    layer: &mut Layer,
    eff_shape: &[usize],
    p: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
) {
    if coefs.is_zero() {
        return;
    }
    let axis_len = eff_shape[p];
    let inner = shape_product(&eff_shape[p + 1..]);
    let block = axis_len * inner;
    let outer = layer.vals.len() / block;
    let mut o = 0;
    while o < outer {
        let base = o * block;
        let mut i = 0;
        while i < inner {
            let mut st = Ar2State::new(coefs, eff_width);
            let mut t = 0;
            while t < axis_len {
                let idx = base + t * inner + i;
                if layer.valid[idx] {
                    layer.vals[idx] = st.encode_valid(layer.vals[idx]);
                } else {
                    st.on_nodata();
                }
                t += 1;
            }
            i += 1;
        }
        o += 1;
    }
}

fn apply_ar2_inverse_layer(
    layer: &mut Layer,
    eff_shape: &[usize],
    p: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
) {
    if coefs.is_zero() {
        return;
    }
    let axis_len = eff_shape[p];
    let inner = shape_product(&eff_shape[p + 1..]);
    let block = axis_len * inner;
    let outer = layer.vals.len() / block;
    let mut o = 0;
    while o < outer {
        let base = o * block;
        let mut i = 0;
        while i < inner {
            let mut st = Ar2State::new(coefs, eff_width);
            let mut t = 0;
            while t < axis_len {
                let idx = base + t * inner + i;
                if layer.valid[idx] {
                    layer.vals[idx] = st.decode_valid(layer.vals[idx]);
                } else {
                    st.on_nodata();
                }
                t += 1;
            }
            i += 1;
        }
        o += 1;
    }
}

fn fit_body_ar2(layers: &[Layer], eff_shape: &[usize], p: usize) -> Ar2Coefs {
    let axis_len = eff_shape[p];
    if axis_len < 3 {
        return Ar2Coefs::default();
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
    gram.solve()
}

fn fit_channel_gains(layers: &[Layer], c_len: usize) -> Vec<i32> {
    let mut gains = vec![0i32; c_len - 1];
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
        c += 1;
    }
    gains
}

fn apply_channel_forward_layer(layer: &mut Layer, c_len: usize, gains: &[i32], eff_width: u32) {
    let outer = layer.vals.len() / c_len;
    let mut o = 0;
    while o < outer {
        let base = o * c_len;
        let mut c = c_len;
        while c > 1 {
            c -= 1;
            let g = gains[c - 1];
            if g != 0 && layer.valid[base + c] && layer.valid[base + c - 1] {
                let pred = predict_gain(layer.vals[base + c - 1], g, eff_width);
                layer.vals[base + c] = wrap_sub(layer.vals[base + c], pred, eff_width);
            }
        }
        o += 1;
    }
}

fn apply_channel_inverse_layer(layer: &mut Layer, c_len: usize, gains: &[i32], eff_width: u32) {
    let outer = layer.vals.len() / c_len;
    let mut o = 0;
    while o < outer {
        let base = o * c_len;
        let mut c = 1;
        while c < c_len {
            let g = gains[c - 1];
            if g != 0 && layer.valid[base + c] && layer.valid[base + c - 1] {
                let pred = predict_gain(layer.vals[base + c - 1], g, eff_width);
                layer.vals[base + c] = wrap_add(layer.vals[base + c], pred, eff_width);
            }
            c += 1;
        }
        o += 1;
    }
}

fn fit_undiff_delta_ar2(
    undiff: &Layer,
    axis_len: usize,
    tail_len: usize,
    eff_width: u32,
) -> Ar2Coefs {
    if axis_len < 4 || axis_len * tail_len < 16 {
        return Ar2Coefs::default();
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
    gram.solve()
}

fn peel_undiff_forward(
    undiff: &Layer,
    p: usize,
    axis_len: usize,
    tail_len: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
) -> (Layer, Layer) {
    let mut next_vals = vec![0i64; tail_len];
    let mut next_valid = vec![false; tail_len];
    let mut body_vals = vec![0i64; axis_len * tail_len];
    let mut body_valid = vec![false; axis_len * tail_len];

    let mut i = 0;
    while i < tail_len {
        let mut first_t = None;
        let mut t = 0;
        while t < axis_len {
            if undiff.valid[t * tail_len + i] {
                first_t = Some(t);
                break;
            }
            t += 1;
        }
        if let Some(t0) = first_t {
            let anchor = undiff.vals[t0 * tail_len + i];
            next_vals[i] = anchor;
            next_valid[i] = true;
            let mut st = DeltaAr2State::new(anchor, coefs, eff_width);
            let mut t = t0 + 1;
            while t < axis_len {
                let idx = t * tail_len + i;
                if undiff.valid[idx] {
                    body_vals[idx] = st.encode_valid(undiff.vals[idx]);
                    body_valid[idx] = true;
                } else {
                    st.on_nodata();
                }
                t += 1;
            }
        }
        i += 1;
    }

    (
        Layer {
            start_axis: p + 1,
            vals: next_vals,
            valid: next_valid,
        },
        Layer {
            start_axis: p,
            vals: body_vals,
            valid: body_valid,
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn peel_undiff_inverse(
    next_undiff: &Layer,
    body_p: &Layer,
    prev_valid: Vec<bool>,
    p: usize,
    axis_len: usize,
    tail_len: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
) -> Layer {
    let mut prev_vals = vec![0i64; axis_len * tail_len];
    let mut i = 0;
    while i < tail_len {
        if next_undiff.valid[i] {
            let mut first_t = None;
            let mut t = 0;
            while t < axis_len {
                if prev_valid[t * tail_len + i] {
                    first_t = Some(t);
                    break;
                }
                t += 1;
            }
            if let Some(t0) = first_t {
                let anchor = next_undiff.vals[i];
                prev_vals[t0 * tail_len + i] = anchor;
                let mut st = DeltaAr2State::new(anchor, coefs, eff_width);
                let mut t = t0 + 1;
                while t < axis_len {
                    let idx = t * tail_len + i;
                    if prev_valid[idx] {
                        prev_vals[idx] = st.decode_valid(body_p.vals[idx]);
                    } else {
                        st.on_nodata();
                    }
                    t += 1;
                }
            }
        }
        i += 1;
    }
    Layer {
        start_axis: p,
        vals: prev_vals,
        valid: prev_valid,
    }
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

fn copy_bitwriter(dst: &mut BitWriter, src: BitWriter) {
    let bit_len = src.bit_len();
    let bytes = src.finish();
    let full_bytes = bit_len / 8;
    let rem_bits = (bit_len % 8) as u32;
    let mut i = 0;
    while i + 4 <= full_bytes {
        let word = u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        dst.write_bits(word as u64, 32);
        i += 4;
    }
    while i < full_bytes {
        dst.write_bits(bytes[i] as u64, 8);
        i += 1;
    }
    if rem_bits > 0 {
        dst.write_bits(bytes[full_bytes] as u64, rem_bits);
    }
}

fn find_dominant_background(raw: &[u64], valid: &[bool]) -> Option<(u64, usize)> {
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

#[allow(clippy::too_many_arguments)]
fn encode_subchunk_lp_body(
    writer: &mut BitWriter,
    vals: Vec<i64>,
    nodata_valid: &[bool],
    eff_valid: Vec<bool>,
    bg_raw: Option<u64>,
    eff_shape: &[usize],
    dtype: Dtype,
    eff_width: u32,
    float_meta: Option<FloatTransformMeta>,
    int_step: u64,
    nan_payloads: &[u64],
    ulp_errs: &[i64],
    has_nodata: bool,
    config: &EncodeConfig,
) {
    let m = eff_shape.len();
    let k_hdr_bits = k_header_bits(eff_width, 0);

    writer.write_bit(has_nodata);
    if has_nodata {
        encode_mask(writer, nodata_valid, eff_shape);
    }

    if let Some(bg) = bg_raw {
        writer.write_bit(true);
        writer.write_bits(bg, dtype.bit_width());
        encode_mask(writer, &eff_valid, eff_shape);
    } else {
        writer.write_bit(false);
    }

    if let Some(fmeta) = float_meta {
        let has_nan_nodata = has_nodata && matches!(config.nodata, NodataValue::FloatNaN);
        fmeta.write(writer, dtype, has_nan_nodata);
        if has_nan_nodata && !fmeta.all_nans_canonical {
            let w = dtype.bit_width();
            let mut i = 0;
            while i < nan_payloads.len() {
                writer.write_bits(nan_payloads[i], w);
                i += 1;
            }
        }
        if fmeta.is_decimal_scale && !fmeta.all_ulp_zero {
            let w = dtype.bit_width();
            let mut ucounts = [0u64; 65];
            let mut i = 0;
            while i < ulp_errs.len() {
                if eff_valid[i] {
                    let d = signed_bit_depth(ulp_errs[i]).min(w) as usize;
                    ucounts[d] += 1;
                }
                i += 1;
            }
            let (k_ulp, _) = best_signed_subexp_k(&ucounts, w, 0);
            writer.write_bits(k_ulp as u64, k_header_bits(w, 0));
            let mut j = 0;
            while j < ulp_errs.len() {
                if eff_valid[j] {
                    write_signed_subexp(writer, ulp_errs[j], k_ulp, w);
                }
                j += 1;
            }
        }
    } else if int_step > 1 {
        writer.write_bit(true);
        let w = dtype.bit_width();
        write_unsigned_subexp(writer, int_step - 2, 2.min(w - 1), w);
    } else {
        writer.write_bit(false);
    }

    let mut undiff: Option<Layer> = Some(Layer {
        start_axis: 0,
        vals,
        valid: eff_valid,
    });
    let mut diff_layers: Vec<Layer> = Vec::new();
    let mut headers: Vec<PassHeader> = Vec::with_capacity(m);

    let mut p = 0;
    while p < m {
        let axis_len = eff_shape[p];
        let tail_len = shape_product(&eff_shape[p + 1..]);
        if axis_len <= 1 {
            if let Some(ref mut u) = undiff {
                u.start_axis = p + 1;
            }
            headers.push(PassHeader {
                axis_len,
                has_undiff: undiff.is_some(),
                use_delta: false,
                body: BodyPass::Identity,
                undiff_coefs: None,
            });
            p += 1;
            continue;
        }

        // 1. Transform already-differentiated layers along axis p.
        let can_channel = p + 1 == m && axis_len <= MAX_CHANNEL_SLICES && !diff_layers.is_empty();
        let body_pass = if diff_layers.is_empty() {
            BodyPass::Identity
        } else if !can_channel {
            let coefs = fit_body_ar2(&diff_layers, eff_shape, p);
            if coefs.is_zero() {
                BodyPass::Identity
            } else {
                let mut li = 0;
                while li < diff_layers.len() {
                    apply_ar2_forward_layer(&mut diff_layers[li], eff_shape, p, coefs, eff_width);
                    li += 1;
                }
                BodyPass::Homogeneous(coefs)
            }
        } else {
            let coefs_h = fit_body_ar2(&diff_layers, eff_shape, p);
            let mut trial_h = diff_layers.clone();
            let mut li = 0;
            while li < trial_h.len() {
                apply_ar2_forward_layer(&mut trial_h[li], eff_shape, p, coefs_h, eff_width);
                li += 1;
            }
            let mut cost_h = coef_bit_cost(coefs_h);
            let mut li = 0;
            while li < trial_h.len() {
                cost_h += choose_layer_entropy(
                    &trial_h[li],
                    eff_shape,
                    eff_width,
                    config.enable_rice,
                    config.enable_slice_k,
                )
                .3;
                li += 1;
            }

            let gains = fit_channel_gains(&diff_layers, axis_len);
            let mut trial_c = diff_layers.clone();
            let mut li = 0;
            while li < trial_c.len() {
                apply_channel_forward_layer(&mut trial_c[li], axis_len, &gains, eff_width);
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
                    config.enable_rice,
                    config.enable_slice_k,
                )
                .3;
                li += 1;
            }

            if cost_c < cost_h {
                diff_layers = trial_c;
                BodyPass::Channel(gains)
            } else {
                diff_layers = trial_h;
                if coefs_h.is_zero() {
                    BodyPass::Identity
                } else {
                    BodyPass::Homogeneous(coefs_h)
                }
            }
        };

        // 2. Transform undifferentiated anchor layer along axis p.
        let mut has_undiff_here = false;
        let mut use_delta = false;
        let mut undiff_coefs = None;

        if let Some(u) = undiff.take() {
            has_undiff_here = true;
            let c_ols = fit_undiff_delta_ar2(&u, axis_len, tail_len, eff_width);
            let (mut next_u_d, mut body_d) =
                peel_undiff_forward(&u, p, axis_len, tail_len, c_ols, eff_width);
            let (cnt_o, _) = layer_counts(&body_d.vals, &body_d.valid, eff_width);
            let mut c_delta = c_ols;
            let mut bits_d_total =
                coef_bit_cost(c_ols) + best_signed_subexp_k(&cnt_o, eff_width, 0).1;

            let c_d2 = Ar2Coefs {
                c1: COEF_DIVISOR,
                c2: 0,
            };
            if axis_len >= 4 && c_ols != c_d2 {
                let (nu2, b2) = peel_undiff_forward(&u, p, axis_len, tail_len, c_d2, eff_width);
                let (cnt2, _) = layer_counts(&b2.vals, &b2.valid, eff_width);
                let bits2 = coef_bit_cost(c_d2) + best_signed_subexp_k(&cnt2, eff_width, 0).1;
                if bits2 < bits_d_total {
                    c_delta = c_d2;
                    next_u_d = nu2;
                    body_d = b2;
                    bits_d_total = bits2;
                }
            }

            // Compare Anchor+Delta+AR(2) vs pure AR(2).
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
                (bits_ad + n_anchors_next * (eff_width as u64))
                    .min(anchor_valid * (eff_width as u64))
            } else {
                anchor_valid * (eff_width as u64)
            };
            let cost_delta = bits_d_total + anchor_est;

            let c_nodelta = fit_body_ar2(core::slice::from_ref(&u), eff_shape, p);
            let mut u_nd = u.clone();
            apply_ar2_forward_layer(&mut u_nd, eff_shape, p, c_nodelta, eff_width);
            let (cnt_nd, _) = layer_counts(&u_nd.vals, &u_nd.valid, eff_width);
            let cost_nodelta =
                coef_bit_cost(c_nodelta) + best_signed_subexp_k(&cnt_nd, eff_width, 0).1;

            use_delta = cost_delta <= cost_nodelta;
            if use_delta {
                undiff_coefs = Some(c_delta);
                diff_layers.push(body_d);
                undiff = Some(next_u_d);
            } else {
                undiff_coefs = Some(c_nodelta);
                diff_layers.push(u_nd);
                undiff = None;
            }
        }

        headers.push(PassHeader {
            axis_len,
            has_undiff: has_undiff_here,
            use_delta,
            body: body_pass,
            undiff_coefs,
        });
        p += 1;
    }

    // Write pass headers.
    let mut had_diff_before = false;
    let mut p = 0;
    while p < headers.len() {
        let hdr = &headers[p];
        if hdr.axis_len > 1 {
            let can_channel = p + 1 == m && hdr.axis_len <= MAX_CHANNEL_SLICES && had_diff_before;
            if can_channel {
                writer.write_bit(matches!(hdr.body, BodyPass::Channel(_)));
            }
            if hdr.has_undiff {
                writer.write_bit(hdr.use_delta);
            }
            if had_diff_before {
                match &hdr.body {
                    BodyPass::Identity => writer.write_bit(false),
                    BodyPass::Homogeneous(c) => write_ar2_coefs(writer, Some(*c)),
                    BodyPass::Channel(gains) => {
                        let mut gi = 0;
                        while gi < gains.len() {
                            let g = gains[gi];
                            if g == 0 {
                                writer.write_bit(false);
                            } else {
                                writer.write_bit(true);
                                write_signed_subexp(writer, g as i64, COEF_SHIFT, COEF_SHIFT + 3);
                            }
                            gi += 1;
                        }
                    }
                }
            }
            if hdr.has_undiff {
                write_ar2_coefs(writer, hdr.undiff_coefs);
                had_diff_before = true;
            }
        }
        p += 1;
    }

    // Write corner scalar U_m if present and valid.
    if let Some(ref u) = undiff
        && !u.vals.is_empty()
        && u.valid[0]
    {
        writer.write_bits(u.vals[0] as u64, eff_width);
    }

    // Write residuals for every layer in diff_layers.
    let k_delta_w = (k_hdr_bits + 1).max(2);
    let k_delta_param = 1.min(k_delta_w - 1);
    let mut li = 0;
    while li < diff_layers.len() {
        let layer = &diff_layers[li];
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
            li += 1;
            continue;
        }

        let layer_shape = &eff_shape[layer.start_axis..];
        let first_len = layer_shape.first().copied().unwrap_or(1);
        let last_len = layer_shape.last().copied().unwrap_or(1);
        let can_last = last_len >= 2 && last_len <= MAX_PER_SLICE_K;
        let can_first = layer_shape.len() >= 2 && first_len >= 2 && first_len <= MAX_PER_SLICE_K;
        let (use_rice, slice_mode, ks, dense_bits) = choose_layer_entropy(
            layer,
            eff_shape,
            eff_width,
            config.enable_rice,
            config.enable_slice_k,
        );

        if config.enable_sparse_bg && n_zero == n_valid {
            writer.write_bit(true);
            writer.write_bit(true);
            li += 1;
            continue;
        }
        let mut emitted_sparse = false;
        if config.enable_sparse_bg && n_zero * 2 > n_valid && n_valid >= 16 {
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
            let sparse_bits =
                2u64 + mask_trial.bit_len() as u64 + k_hdr_bits as u64 + nz_body_bits;
            if sparse_bits < 1u64 + dense_bits {
                writer.write_bit(true);
                writer.write_bit(false);
                copy_bitwriter(writer, mask_trial);
                writer.write_bits(k_nz as u64, k_hdr_bits);
                let mut i = 0;
                while i < layer.vals.len() {
                    if nz_mask[i] {
                        let enc_v = if layer.vals[i] > 0 {
                            layer.vals[i] - 1
                        } else {
                            layer.vals[i]
                        };
                        write_signed_subexp(writer, enc_v, k_nz, eff_width);
                    }
                    i += 1;
                }
                emitted_sparse = true;
            }
        }
        if emitted_sparse {
            li += 1;
            continue;
        }
        writer.write_bit(false);
        writer.write_bit(use_rice);

        if can_last && can_first {
            let code = match slice_mode {
                SliceKMode::Single => 0u64,
                SliceKMode::LastAxis => 1u64,
                SliceKMode::FirstAxis => 2u64,
            };
            writer.write_bits(code, 2);
        } else if can_last || can_first {
            writer.write_bit(slice_mode != SliceKMode::Single);
        }

        match slice_mode {
            SliceKMode::LastAxis => {
                let outer = layer.vals.len() / last_len;
                let mut prev_k: Option<u32> = None;
                let mut c = 0;
                while c < last_len {
                    let mut s_has_valid = false;
                    let mut o = 0;
                    while o < outer {
                        if layer.valid[o * last_len + c] {
                            s_has_valid = true;
                            break;
                        }
                        o += 1;
                    }
                    if s_has_valid {
                        let kc = ks[c];
                        match prev_k {
                            None => writer.write_bits(kc as u64, k_hdr_bits),
                            Some(pk) => write_signed_subexp(
                                writer,
                                kc as i64 - pk as i64,
                                k_delta_param,
                                k_delta_w,
                            ),
                        }
                        prev_k = Some(kc);
                        let mut o = 0;
                        while o < outer {
                            let idx = o * last_len + c;
                            if layer.valid[idx] {
                                if use_rice {
                                    write_rice_esc(writer, layer.vals[idx], kc, eff_width);
                                } else {
                                    write_signed_subexp(writer, layer.vals[idx], kc, eff_width);
                                }
                            }
                            o += 1;
                        }
                    }
                    c += 1;
                }
            }
            SliceKMode::FirstAxis => {
                let inner = layer.vals.len() / first_len;
                let mut prev_k: Option<u32> = None;
                let mut s = 0;
                while s < first_len {
                    let base = s * inner;
                    let mut s_has_valid = false;
                    let mut i = 0;
                    while i < inner {
                        if layer.valid[base + i] {
                            s_has_valid = true;
                            break;
                        }
                        i += 1;
                    }
                    if s_has_valid {
                        let kc = ks[s];
                        match prev_k {
                            None => writer.write_bits(kc as u64, k_hdr_bits),
                            Some(pk) => write_signed_subexp(
                                writer,
                                kc as i64 - pk as i64,
                                k_delta_param,
                                k_delta_w,
                            ),
                        }
                        prev_k = Some(kc);
                        let mut i = 0;
                        while i < inner {
                            let idx = base + i;
                            if layer.valid[idx] {
                                if use_rice {
                                    write_rice_esc(writer, layer.vals[idx], kc, eff_width);
                                } else {
                                    write_signed_subexp(writer, layer.vals[idx], kc, eff_width);
                                }
                            }
                            i += 1;
                        }
                    }
                    s += 1;
                }
            }
            SliceKMode::Single => {
                let k = ks[0];
                writer.write_bits(k as u64, k_hdr_bits);
                let mut i = 0;
                while i < layer.vals.len() {
                    if layer.valid[i] {
                        if use_rice {
                            write_rice_esc(writer, layer.vals[i], k, eff_width);
                        } else {
                            write_signed_subexp(writer, layer.vals[i], k, eff_width);
                        }
                    }
                    i += 1;
                }
            }
        }
        li += 1;
    }
}

/// 100% FPU-free `LPCodecD` LP sub-chunk decoder.
fn decode_subchunk_lp_body(
    reader: &mut BitReader<'_>,
    eff_shape: &[usize],
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
) -> Result<Vec<u64>, LpcodecError> {
    let m = eff_shape.len();
    let has_nodata = reader.read_bit()?;
    let nodata_valid = if has_nodata {
        decode_mask(reader, n, eff_shape)?
    } else {
        vec![true; n]
    };

    let (bg_raw, valid) = if reader.read_bit()? {
        let bg = reader.read_bits(dtype.bit_width())?;
        let fg_mask = decode_mask(reader, n, eff_shape)?;
        let mut i = 0;
        while i < n {
            if fg_mask[i] && !nodata_valid[i] {
                return Err(LpcodecError::InvalidHeader(
                    "foreground mask set on nodata element",
                ));
            }
            i += 1;
        }
        (Some(bg), fg_mask)
    } else {
        (None, nodata_valid.clone())
    };

    let (eff_width, float_meta, int_step, nan_payloads, ulp_errs) = if dtype.is_float() {
        let has_nan_nodata = has_nodata && matches!(nodata, NodataValue::FloatNaN);
        let fmeta = FloatTransformMeta::read(reader, dtype, has_nan_nodata)?;
        let mut payloads = Vec::new();
        if has_nan_nodata && !fmeta.all_nans_canonical {
            let mut n_invalid = 0usize;
            let mut i = 0;
            while i < n {
                if !nodata_valid[i] {
                    n_invalid += 1;
                }
                i += 1;
            }
            let w = dtype.bit_width();
            payloads.reserve(n_invalid);
            let mut j = 0;
            while j < n_invalid {
                payloads.push(reader.read_bits(w)?);
                j += 1;
            }
        }
        let mut uerrs = Vec::new();
        if fmeta.is_decimal_scale && !fmeta.all_ulp_zero {
            let w = dtype.bit_width();
            let k_ulp = reader.read_bits(k_header_bits(w, 0))? as u32;
            if k_ulp >= w {
                return Err(LpcodecError::InvalidHeader("ulp k out of range"));
            }
            uerrs.resize(n, 0);
            let mut i = 0;
            while i < n {
                if valid[i] {
                    uerrs[i] = read_signed_subexp(reader, k_ulp, w)?;
                }
                i += 1;
            }
        }
        (fmeta.eff_width, Some(fmeta), 1u64, payloads, uerrs)
    } else {
        let has_int_step = reader.read_bit()?;
        let int_step = if has_int_step {
            let w = dtype.bit_width();
            let m2 = read_unsigned_subexp(reader, 2.min(w - 1), w)?;
            m2.checked_add(2)
                .ok_or(LpcodecError::InvalidHeader("int_step overflow"))?
        } else {
            1u64
        };
        let eff_w = int_quant_eff_width(dtype, int_step);
        (eff_w, None, int_step, Vec::new(), Vec::new())
    };

    let k_hdr_bits = k_header_bits(eff_width, 0);

    // 1. Read pass headers and deterministically derive layer validity masks.
    let mut headers = Vec::with_capacity(m);
    let mut cur_undiff_valid: Option<Vec<bool>> = Some(valid.clone());
    let mut saved_undiff_valids: Vec<Option<Vec<bool>>> = Vec::with_capacity(m);
    let mut diff_layers: Vec<Layer> = Vec::new();

    let mut p = 0;
    while p < m {
        let axis_len = eff_shape[p];
        let tail_len = shape_product(&eff_shape[p + 1..]);
        if axis_len <= 1 {
            saved_undiff_valids.push(None);
            headers.push(PassHeader {
                axis_len,
                has_undiff: cur_undiff_valid.is_some(),
                use_delta: false,
                body: BodyPass::Identity,
                undiff_coefs: None,
            });
            p += 1;
            continue;
        }

        let had_diff_before = !diff_layers.is_empty();
        let can_channel = p + 1 == m && axis_len <= MAX_CHANNEL_SLICES && had_diff_before;
        let is_ch = if can_channel { reader.read_bit()? } else { false };
        let has_undiff = cur_undiff_valid.is_some();
        let use_delta = if has_undiff { reader.read_bit()? } else { false };

        let body = if had_diff_before {
            if is_ch {
                let mut gains = vec![0i32; axis_len - 1];
                let mut gi = 0;
                while gi < gains.len() {
                    if reader.read_bit()? {
                        gains[gi] =
                            read_signed_subexp(reader, COEF_SHIFT, COEF_SHIFT + 3)? as i32;
                    }
                    gi += 1;
                }
                BodyPass::Channel(gains)
            } else {
                let c = read_ar2_coefs(reader)?;
                if c.is_zero() {
                    BodyPass::Identity
                } else {
                    BodyPass::Homogeneous(c)
                }
            }
        } else {
            BodyPass::Identity
        };

        let undiff_coefs = if has_undiff {
            Some(read_ar2_coefs(reader)?)
        } else {
            None
        };

        if let Some(u_valid) = cur_undiff_valid.take() {
            if use_delta {
                let mut next_valid = vec![false; tail_len];
                let mut body_valid = vec![false; axis_len * tail_len];
                let mut i = 0;
                while i < tail_len {
                    let mut first_t = None;
                    let mut t = 0;
                    while t < axis_len {
                        if u_valid[t * tail_len + i] {
                            first_t = Some(t);
                            break;
                        }
                        t += 1;
                    }
                    if let Some(t0) = first_t {
                        next_valid[i] = true;
                        let mut t = t0 + 1;
                        while t < axis_len {
                            let idx = t * tail_len + i;
                            if u_valid[idx] {
                                body_valid[idx] = true;
                            }
                            t += 1;
                        }
                    }
                    i += 1;
                }
                saved_undiff_valids.push(Some(u_valid));
                diff_layers.push(Layer {
                    start_axis: p,
                    vals: vec![0i64; axis_len * tail_len],
                    valid: body_valid,
                });
                cur_undiff_valid = Some(next_valid);
            } else {
                saved_undiff_valids.push(None);
                let len = u_valid.len();
                diff_layers.push(Layer {
                    start_axis: p,
                    vals: vec![0i64; len],
                    valid: u_valid,
                });
                cur_undiff_valid = None;
            }
        } else {
            saved_undiff_valids.push(None);
        }

        headers.push(PassHeader {
            axis_len,
            has_undiff,
            use_delta,
            body,
            undiff_coefs,
        });
        p += 1;
    }

    // 2. Read scalar corner U_m.
    let mut undiff: Option<Layer> = if let Some(u_valid) = cur_undiff_valid {
        let mut vals = vec![0i64; u_valid.len()];
        if !u_valid.is_empty() && u_valid[0] {
            let raw = reader.read_bits(eff_width)?;
            vals[0] = sign_extend(raw, eff_width);
        }
        Some(Layer {
            start_axis: m,
            vals,
            valid: u_valid,
        })
    } else {
        None
    };

    // 3. Read residuals for every non-empty layer.
    let k_delta_w = (k_hdr_bits + 1).max(2);
    let k_delta_param = 1.min(k_delta_w - 1);
    let max_signed = if eff_width == 64 {
        i64::MAX
    } else {
        (1i64 << (eff_width - 1)) - 1
    };

    let mut li = 0;
    while li < diff_layers.len() {
        let layer = &mut diff_layers[li];
        let mut any_valid = false;
        let mut vi = 0;
        while vi < layer.valid.len() {
            if layer.valid[vi] {
                any_valid = true;
                break;
            }
            vi += 1;
        }
        if !any_valid {
            li += 1;
            continue;
        }

        let layer_shape = &eff_shape[layer.start_axis..];
        let first_len = layer_shape.first().copied().unwrap_or(1);
        let last_len = layer_shape.last().copied().unwrap_or(1);
        let can_last = last_len >= 2 && last_len <= MAX_PER_SLICE_K;
        let can_first = layer_shape.len() >= 2 && first_len >= 2 && first_len <= MAX_PER_SLICE_K;

        if reader.read_bit()? {
            if reader.read_bit()? {
                li += 1;
                continue;
            }
            let nz_mask = decode_mask(reader, layer.vals.len(), layer_shape)?;
            let k_nz = reader.read_bits(k_hdr_bits)? as u32;
            if k_nz >= eff_width {
                return Err(LpcodecError::InvalidHeader("sparse layer k out of range"));
            }
            let mut i = 0;
            while i < layer.vals.len() {
                if nz_mask[i] {
                    if !layer.valid[i] {
                        return Err(LpcodecError::InvalidHeader(
                            "sparse residual on invalid position",
                        ));
                    }
                    let u = read_signed_subexp(reader, k_nz, eff_width)?;
                    if u == max_signed {
                        return Err(LpcodecError::InvalidHeader("sparse residual overflow"));
                    }
                    layer.vals[i] = if u >= 0 { u + 1 } else { u };
                }
                i += 1;
            }
            li += 1;
            continue;
        }

        let use_rice = reader.read_bit()?;
        let slice_mode = if can_last && can_first {
            match reader.read_bits(2)? {
                0 => SliceKMode::Single,
                1 => SliceKMode::LastAxis,
                2 => SliceKMode::FirstAxis,
                _ => return Err(LpcodecError::InvalidHeader("invalid slice_k mode")),
            }
        } else if can_last {
            if reader.read_bit()? {
                SliceKMode::LastAxis
            } else {
                SliceKMode::Single
            }
        } else if can_first {
            if reader.read_bit()? {
                SliceKMode::FirstAxis
            } else {
                SliceKMode::Single
            }
        } else {
            SliceKMode::Single
        };

        match slice_mode {
            SliceKMode::LastAxis => {
                let outer = layer.vals.len() / last_len;
                let mut prev_k: Option<u32> = None;
                let mut c = 0;
                while c < last_len {
                    let mut s_has_valid = false;
                    let mut o = 0;
                    while o < outer {
                        if layer.valid[o * last_len + c] {
                            s_has_valid = true;
                            break;
                        }
                        o += 1;
                    }
                    if s_has_valid {
                        let kc = match prev_k {
                            None => reader.read_bits(k_hdr_bits)? as u32,
                            Some(pk) => {
                                let dk = read_signed_subexp(reader, k_delta_param, k_delta_w)?;
                                let next_k = pk as i64 + dk;
                                if next_k < 0 || next_k >= eff_width as i64 {
                                    return Err(LpcodecError::InvalidHeader(
                                        "delta slice k out of range",
                                    ));
                                }
                                next_k as u32
                            }
                        };
                        if kc >= eff_width {
                            return Err(LpcodecError::InvalidHeader("slice k out of range"));
                        }
                        prev_k = Some(kc);
                        let mut o = 0;
                        while o < outer {
                            let idx = o * last_len + c;
                            if layer.valid[idx] {
                                layer.vals[idx] = if use_rice {
                                    read_rice_esc(reader, kc, eff_width)?
                                } else {
                                    read_signed_subexp(reader, kc, eff_width)?
                                };
                            }
                            o += 1;
                        }
                    }
                    c += 1;
                }
            }
            SliceKMode::FirstAxis => {
                let inner = layer.vals.len() / first_len;
                let mut prev_k: Option<u32> = None;
                let mut s = 0;
                while s < first_len {
                    let base = s * inner;
                    let mut s_has_valid = false;
                    let mut i = 0;
                    while i < inner {
                        if layer.valid[base + i] {
                            s_has_valid = true;
                            break;
                        }
                        i += 1;
                    }
                    if s_has_valid {
                        let kc = match prev_k {
                            None => reader.read_bits(k_hdr_bits)? as u32,
                            Some(pk) => {
                                let dk = read_signed_subexp(reader, k_delta_param, k_delta_w)?;
                                let next_k = pk as i64 + dk;
                                if next_k < 0 || next_k >= eff_width as i64 {
                                    return Err(LpcodecError::InvalidHeader(
                                        "delta first-axis slice k out of range",
                                    ));
                                }
                                next_k as u32
                            }
                        };
                        if kc >= eff_width {
                            return Err(LpcodecError::InvalidHeader(
                                "first-axis slice k out of range",
                            ));
                        }
                        prev_k = Some(kc);
                        let mut i = 0;
                        while i < inner {
                            let idx = base + i;
                            if layer.valid[idx] {
                                layer.vals[idx] = if use_rice {
                                    read_rice_esc(reader, kc, eff_width)?
                                } else {
                                    read_signed_subexp(reader, kc, eff_width)?
                                };
                            }
                            i += 1;
                        }
                    }
                    s += 1;
                }
            }
            SliceKMode::Single => {
                let k = reader.read_bits(k_hdr_bits)? as u32;
                if k >= eff_width {
                    return Err(LpcodecError::InvalidHeader("layer k out of range"));
                }
                let mut i = 0;
                while i < layer.vals.len() {
                    if layer.valid[i] {
                        layer.vals[i] = if use_rice {
                            read_rice_esc(reader, k, eff_width)?
                        } else {
                            read_signed_subexp(reader, k, eff_width)?
                        };
                    }
                    i += 1;
                }
            }
        }
        li += 1;
    }

    // 4. Invert cascade passes p = m - 1 down to 0.
    let mut p = m;
    while p > 0 {
        p -= 1;
        let hdr = &headers[p];
        let axis_len = hdr.axis_len;
        let tail_len = shape_product(&eff_shape[p + 1..]);
        if axis_len <= 1 {
            if let Some(ref mut u) = undiff {
                u.start_axis = p;
            }
            continue;
        }
        if hdr.has_undiff {
            let body_p = diff_layers
                .pop()
                .ok_or(LpcodecError::InvalidHeader("missing layer during decode"))?;
            let coefs = hdr.undiff_coefs.unwrap_or_default();
            if hdr.use_delta {
                let next_u = undiff
                    .take()
                    .ok_or(LpcodecError::InvalidHeader("missing undiff during decode"))?;
                let prev_valid = saved_undiff_valids[p]
                    .take()
                    .ok_or(LpcodecError::InvalidHeader("missing saved valid mask"))?;
                undiff = Some(peel_undiff_inverse(
                    &next_u, &body_p, prev_valid, p, axis_len, tail_len, coefs, eff_width,
                ));
            } else {
                let mut u = body_p;
                apply_ar2_inverse_layer(&mut u, eff_shape, p, coefs, eff_width);
                undiff = Some(u);
            }
        }
        match &hdr.body {
            BodyPass::Identity => {}
            BodyPass::Homogeneous(c) => {
                let mut li = 0;
                while li < diff_layers.len() {
                    apply_ar2_inverse_layer(&mut diff_layers[li], eff_shape, p, *c, eff_width);
                    li += 1;
                }
            }
            BodyPass::Channel(gains) => {
                let mut li = 0;
                while li < diff_layers.len() {
                    apply_channel_inverse_layer(&mut diff_layers[li], axis_len, gains, eff_width);
                    li += 1;
                }
            }
        }
    }

    let reconstructed =
        undiff.ok_or(LpcodecError::InvalidHeader("no output layer reconstructed"))?;

    if let Some(fmeta) = float_meta {
        if let Some(bg) = bg_raw {
            let fg_vals = float_inverse(
                &reconstructed.vals,
                &valid,
                dtype,
                NodataValue::None,
                fmeta,
                &[],
                &ulp_errs,
            )?;
            let canonical = canonical_nan_bits(dtype);
            let default_nd = match nodata {
                NodataValue::Bits(b) => b,
                NodataValue::FloatNaN => canonical,
                NodataValue::None => 0,
            };
            let mut full = Vec::with_capacity(n);
            let mut ni = 0usize;
            let mut i = 0;
            while i < n {
                if !nodata_valid[i] {
                    if matches!(nodata, NodataValue::FloatNaN) && !fmeta.all_nans_canonical {
                        if ni >= nan_payloads.len() {
                            return Err(LpcodecError::TruncatedInput);
                        }
                        full.push(nan_payloads[ni]);
                        ni += 1;
                    } else {
                        full.push(default_nd);
                    }
                } else if !valid[i] {
                    full.push(bg);
                } else {
                    full.push(fg_vals[i]);
                }
                i += 1;
            }
            Ok(full)
        } else {
            float_inverse(
                &reconstructed.vals,
                &valid,
                dtype,
                nodata,
                fmeta,
                &nan_payloads,
                &ulp_errs,
            )
        }
    } else {
        let nodata_bits = match nodata {
            NodataValue::Bits(b) => b,
            _ => 0,
        };
        let mut out = Vec::with_capacity(n);
        let mut i = 0;
        while i < n {
            if !nodata_valid[i] {
                out.push(nodata_bits);
            } else if !valid[i] {
                out.push(bg_raw.unwrap_or(nodata_bits));
            } else {
                out.push(int_quant_inverse(dtype, reconstructed.vals[i], int_step));
            }
            i += 1;
        }
        Ok(out)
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

fn scatter_subchunk_raw(
    dst: &mut [u8],
    dtype: Dtype,
    full_shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
    raw: &[u64],
) {
    let ndim = full_shape.len();
    let n = raw.len();
    if n == 0 {
        return;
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
        write_raw_element(dst, dtype, cur_off, raw[k]);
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
}

struct SubchunkGrid<'a> {
    full_shape: &'a [usize],
    sc_shape: Vec<usize>,
    grid: Vec<usize>,
    gcoord: Vec<usize>,
    total_tiles: usize,
    emitted: usize,
}

impl<'a> SubchunkGrid<'a> {
    fn new(full_shape: &'a [usize], sc_shape: &[usize]) -> Result<Self, LpcodecError> {
        let ndim = full_shape.len();
        if ndim == 0 {
            return Ok(Self {
                full_shape,
                sc_shape: Vec::new(),
                grid: Vec::new(),
                gcoord: Vec::new(),
                total_tiles: 1,
                emitted: 0,
            });
        }
        let mut clamped_sc = Vec::with_capacity(ndim);
        let mut grid = Vec::with_capacity(ndim);
        let mut total_tiles = 1usize;
        let mut d = 0;
        while d < ndim {
            let f = full_shape[d];
            if f == 0 {
                return Ok(Self {
                    full_shape,
                    sc_shape: vec![0; ndim],
                    grid: vec![0; ndim],
                    gcoord: vec![0; ndim],
                    total_tiles: 0,
                    emitted: 0,
                });
            }
            let s = sc_shape[d].max(1).min(f);
            let g = f.div_ceil(s);
            clamped_sc.push(s);
            grid.push(g);
            total_tiles = total_tiles
                .checked_mul(g)
                .ok_or(LpcodecError::InvalidHeader("subchunk grid overflow"))?;
            d += 1;
        }
        Ok(Self {
            full_shape,
            sc_shape: clamped_sc,
            grid,
            gcoord: vec![0usize; ndim],
            total_tiles,
            emitted: 0,
        })
    }

    fn total_tiles(&self) -> usize {
        self.total_tiles
    }

    fn tile_at(&self, mut flat_idx: usize) -> (Vec<usize>, Vec<usize>) {
        let ndim = self.full_shape.len();
        let mut origin = vec![0usize; ndim];
        let mut clipped = vec![0usize; ndim];
        let mut d = ndim;
        while d > 0 {
            d -= 1;
            let g = self.grid[d];
            let c = flat_idx % g;
            flat_idx /= g;
            let o = c * self.sc_shape[d];
            origin[d] = o;
            clipped[d] = (self.full_shape[d] - o).min(self.sc_shape[d]);
        }
        (origin, clipped)
    }

    fn next_tile(&mut self, origin: &mut [usize], clipped: &mut [usize]) -> bool {
        if self.emitted >= self.total_tiles {
            return false;
        }
        let ndim = self.full_shape.len();
        let mut d = 0;
        while d < ndim {
            let o = self.gcoord[d] * self.sc_shape[d];
            origin[d] = o;
            clipped[d] = (self.full_shape[d] - o).min(self.sc_shape[d]);
            d += 1;
        }
        self.emitted += 1;
        if self.emitted < self.total_tiles {
            let mut d = ndim;
            while d > 0 {
                d -= 1;
                self.gcoord[d] += 1;
                if self.gcoord[d] < self.grid[d] {
                    break;
                }
                self.gcoord[d] = 0;
            }
        }
        true
    }
}

#[allow(clippy::type_complexity)]
fn map_subchunk_values(
    raw: &[u64],
    dtype: Dtype,
    nodata: NodataValue,
    enable_decimal: bool,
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

/// Encode one self-contained, byte-aligned sub-chunk, returning `(sc_mode, sc_bytes)`.
///
/// Always satisfies the exact upper bound `sc_bytes.len() <= 1 + n * dtype.byte_width()`.
fn encode_one_subchunk(
    raw_orig: &[u64],
    sc_shape: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    config: &EncodeConfig,
) -> (u64, Vec<u8>) {
    let n = raw_orig.len();
    let eff_shape = plan.effective_shape(sc_shape);
    let raw_perm = permute_slice(raw_orig, sc_shape, &plan.perm);

    let (vals, valid, eff_width, float_meta, int_step, nan_payloads, ulp_errs) =
        map_subchunk_values(
            &raw_perm,
            dtype,
            config.nodata,
            config.enable_decimal_float,
            config.tolerance,
        );

    let mut num_valid = 0usize;
    let mut first_valid_idx = 0usize;
    let mut i = 0;
    while i < n {
        if valid[i] {
            if num_valid == 0 {
                first_valid_idx = i;
            }
            num_valid += 1;
        }
        i += 1;
    }
    let has_nodata = num_valid < n;
    // Exact byte size of `SC_MODE_RAW`: 1 mode/align byte (`0x02`) + `n * bw` raw little-endian bytes.
    let raw_byte_len = 1 + n * dtype.byte_width();

    // Reconstructed raw bits for constant/dominant-background checks under bounded-error tolerances.
    let eff_raw_perm_owned: Vec<u64>;
    let eff_raw_perm: &[u64] = match config.tolerance {
        Tolerance::Lossless => &raw_perm,
        Tolerance::Relative { keepbits } if dtype.is_float() => {
            eff_raw_perm_owned = raw_perm
                .iter()
                .enumerate()
                .map(|(idx, &r)| {
                    if valid[idx] {
                        bitround_raw(dtype, r, keepbits)
                    } else {
                        r
                    }
                })
                .collect();
            &eff_raw_perm_owned
        }
        Tolerance::Absolute { .. } if !dtype.is_float() && int_step > 1 => {
            eff_raw_perm_owned = vals
                .iter()
                .enumerate()
                .map(|(idx, &q)| {
                    if valid[idx] {
                        int_quant_inverse(dtype, q, int_step)
                    } else {
                        raw_perm[idx]
                    }
                })
                .collect();
            &eff_raw_perm_owned
        }
        Tolerance::Absolute { .. } if dtype.is_float() => {
            if let Some(fmeta) = float_meta {
                if let Ok(inv) = float_inverse(
                    &vals,
                    &valid,
                    dtype,
                    config.nodata,
                    fmeta,
                    &nan_payloads,
                    &ulp_errs,
                ) {
                    eff_raw_perm_owned = inv;
                    &eff_raw_perm_owned
                } else {
                    &raw_perm
                }
            } else {
                &raw_perm
            }
        }
        _ => &raw_perm,
    };

    // 1. ALL_NODATA shortcut.
    if num_valid == 0 {
        let mut trial = BitWriter::new();
        trial.write_bits(SC_MODE_ALL_NODATA, 2);
        if matches!(config.nodata, NodataValue::FloatNaN) && dtype.is_float() {
            let all_canon = nan_payloads.is_empty();
            trial.write_bit(all_canon);
            if !all_canon {
                let w = dtype.bit_width();
                let mut j = 0;
                while j < nan_payloads.len() {
                    trial.write_bits(nan_payloads[j], w);
                    j += 1;
                }
            }
        }
        let bytes = trial.finish();
        if bytes.len() <= raw_byte_len {
            return (SC_MODE_ALL_NODATA, bytes);
        }
    }

    // 2. CONSTANT shortcut (fires on quantized values too so flat noisy sub-chunks collapse!).
    if num_valid > 0 {
        let first_raw = eff_raw_perm[first_valid_idx];
        let mut is_const = true;
        let mut i = 0;
        while i < n {
            if valid[i] && eff_raw_perm[i] != first_raw {
                is_const = false;
                break;
            }
            i += 1;
        }
        if is_const {
            let mut trial = BitWriter::new();
            trial.write_bits(SC_MODE_CONSTANT, 2);
            trial.write_bit(has_nodata);
            if has_nodata {
                encode_mask(&mut trial, &valid, &eff_shape);
            }
            if dtype.is_float() && has_nodata && matches!(config.nodata, NodataValue::FloatNaN) {
                let all_canon = nan_payloads.is_empty();
                trial.write_bit(all_canon);
                if !all_canon {
                    let w = dtype.bit_width();
                    let mut j = 0;
                    while j < nan_payloads.len() {
                        trial.write_bits(nan_payloads[j], w);
                        j += 1;
                    }
                }
            }
            trial.write_bits(first_raw, dtype.bit_width());
            let bytes = trial.finish();
            if bytes.len() <= raw_byte_len {
                return (SC_MODE_CONSTANT, bytes);
            }
        }
    }

    // 3. LP mode (plus optional dominant-background pre-masked LP) vs exact byte-level RAW fallback.
    let mut best_lp = BitWriter::with_capacity_bytes(n * dtype.byte_width() + 32);
    best_lp.write_bits(SC_MODE_LP, 2);
    encode_subchunk_lp_body(
        &mut best_lp,
        vals,
        &valid,
        valid.clone(),
        None,
        &eff_shape,
        dtype,
        eff_width,
        float_meta,
        int_step,
        &nan_payloads,
        &ulp_errs,
        has_nodata,
        config,
    );

    if config.enable_sparse_bg
        && let Some((bg_raw, _)) = find_dominant_background(eff_raw_perm, &valid)
    {
        let mut fg_valid = vec![false; n];
        let mut i = 0;
        while i < n {
            fg_valid[i] = valid[i] && eff_raw_perm[i] != bg_raw;
            i += 1;
        }
        let (fg_vals, fg_eff_w, fg_fmeta, fg_int_step, fg_ulps) = if dtype.is_float() {
            let (mut fm, fv, _, fu) = float_forward_with_tolerance(
                &raw_perm,
                &fg_valid,
                dtype,
                NodataValue::None,
                config.enable_decimal_float,
                config.tolerance,
            );
            fm.all_nans_canonical = float_meta.map_or(true, |m| m.all_nans_canonical);
            let ew = fm.eff_width;
            (fv, ew, Some(fm), 1u64, fu)
        } else {
            let mut fv = vec![0i64; n];
            let mut i = 0;
            while i < n {
                if fg_valid[i] {
                    fv[i] = int_quant_forward(dtype, raw_perm[i], int_step);
                }
                i += 1;
            }
            (fv, eff_width, None, int_step, Vec::new())
        };
        let mut bg_trial = BitWriter::with_capacity_bytes(best_lp.byte_len() + 32);
        bg_trial.write_bits(SC_MODE_LP, 2);
        encode_subchunk_lp_body(
            &mut bg_trial,
            fg_vals,
            &valid,
            fg_valid,
            Some(bg_raw),
            &eff_shape,
            dtype,
            fg_eff_w,
            fg_fmeta,
            fg_int_step,
            &nan_payloads,
            &fg_ulps,
            has_nodata,
            config,
        );
        if bg_trial.bit_len() < best_lp.bit_len() {
            best_lp = bg_trial;
        }
    }

    let lp_bytes = best_lp.finish();
    // Safety net: if a float tolerance sub-chunk still needed a non-empty ULP side-stream
    // (e.g. mixed `±Inf` or overly fine tolerance), ensure we never exceed Lossless LP size.
    if dtype.is_float()
        && !matches!(config.tolerance, Tolerance::Lossless)
        && float_meta.is_some_and(|fm| fm.is_decimal_scale && !fm.all_ulp_zero)
    {
        let mut ll_cfg = config.clone();
        ll_cfg.tolerance = Tolerance::Lossless;
        let (ll_mode, ll_bytes) = encode_one_subchunk(raw_orig, sc_shape, plan, dtype, &ll_cfg);
        if ll_bytes.len() < lp_bytes.len() {
            return (ll_mode, ll_bytes);
        }
    }
    if lp_bytes.len() <= raw_byte_len {
        (SC_MODE_LP, lp_bytes)
    } else {
        let mut out = vec![0u8; raw_byte_len];
        out[0] = SC_MODE_RAW as u8;
        let payload = &mut out[1..];
        let mut i = 0;
        while i < n {
            write_raw_element(payload, dtype, i, raw_orig[i]);
            i += 1;
        }
        (SC_MODE_RAW, out)
    }
}

fn select_sample_tile_indices(num_tiles: usize, max_samples: usize) -> Vec<usize> {
    if num_tiles == 0 {
        return vec![];
    }
    if max_samples == 0 || num_tiles <= max_samples {
        return (0..num_tiles).collect();
    }
    let mut out = Vec::with_capacity(max_samples);
    let mut i = 0;
    while i < max_samples {
        let idx = (i * num_tiles + num_tiles / 2) / max_samples;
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
                bytes1 += encode_one_subchunk(raw, sc_shape, &plan1, dtype, config).1.len();
                bytes2 += encode_one_subchunk(raw, sc_shape, &plan2, dtype, config).1.len();
            }
            return if bytes2 < bytes1 { plan2 } else { plan1 };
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
            total_bytes += encode_one_subchunk(raw, sc_shape, &plan, dtype, config).1.len();
        }
        if total_bytes < best_bits {
            best_bits = total_bytes;
            best_plan = plan;
        }
    }
    best_plan
}

/// Encode an arbitrary ND C-contiguous little-endian array into a self-describing `LPCodecD` (draft) chunk.
///
/// Always 100% bit-exact lossless (`decode_array(&encode_array(x)) == Ok(x)`).
pub fn encode_array(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
) -> Result<(Vec<u8>, EncodeStats), LpcodecError> {
    if shape.len() > 15 {
        return Err(LpcodecError::InvalidConfig("ndim must be <= 15"));
    }
    match config.tolerance {
        Tolerance::Lossless => {}
        Tolerance::Absolute { max_error } => {
            if !max_error.is_finite() || max_error < 0.0 {
                return Err(LpcodecError::InvalidConfig(
                    "Tolerance::Absolute requires finite max_error >= 0",
                ));
            }
        }
        Tolerance::Relative { .. } => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidConfig(
                    "Tolerance::Relative requires a floating-point dtype",
                ));
            }
        }
    }
    let num_elems = checked_num_elements(shape)?;
    let expected_bytes = num_elems
        .checked_mul(dtype.byte_width())
        .ok_or(LpcodecError::InvalidConfig("byte length overflow"))?;
    if data.len() != expected_bytes {
        return Err(LpcodecError::ShapeMismatch {
            expected: expected_bytes,
            actual: data.len(),
        });
    }

    let ndim = shape.len();
    let sc_shape = match &config.subchunk_shape {
        Some(s) => {
            if s.len() != ndim || (num_elems > 0 && s.contains(&0)) {
                return Err(LpcodecError::InvalidConfig("invalid explicit subchunk_shape"));
            }
            s.clone()
        }
        None => {
            if config.enable_corr_aware_subchunk {
                compute_subchunk_shape_corr_aware_with_tolerance(
                    data,
                    dtype,
                    shape,
                    config.nodata,
                    config.subchunk_target_elems,
                    config.tolerance,
                )
            } else {
                compute_subchunk_shape(shape, config.subchunk_target_elems)
            }
        }
    };

    let full_strides = if num_elems > 0 {
        compute_strides(shape)
    } else {
        vec![0usize; ndim]
    };
    let mut grid = SubchunkGrid::new(shape, &sc_shape)?;

    let chosen_plan = if num_elems == 0 {
        match &config.order_strategy {
            OrderStrategy::Fixed(p) => {
                p.validate(ndim)?;
                p.clone()
            }
            _ => DimPlan::identity(ndim),
        }
    } else {
        match &config.order_strategy {
            OrderStrategy::Fixed(p) => {
                p.validate(ndim)?;
                p.clone()
            }
            OrderStrategy::GreedyCorr => {
                let idxs =
                    select_sample_tile_indices(grid.total_tiles(), config.order_sample_subchunks);
                let mut samples = Vec::with_capacity(idxs.len());
                for idx in idxs {
                    let (origin, clipped) = grid.tile_at(idx);
                    let raw =
                        extract_subchunk_raw(data, dtype, shape, &full_strides, &origin, &clipped);
                    let (vals, valid, _, _, _, _, _) = map_subchunk_values(
                        &raw,
                        dtype,
                        config.nodata,
                        config.enable_decimal_float,
                        config.tolerance,
                    );
                    if valid.iter().any(|&v| v) {
                        samples.push((vals, valid, clipped));
                    }
                }
                select_order_greedy_corr(&samples, ndim)
            }
            OrderStrategy::GreedyForward => {
                let idxs =
                    select_sample_tile_indices(grid.total_tiles(), config.order_sample_subchunks);
                let mut raw_samples = Vec::with_capacity(idxs.len());
                let mut mapped_samples = Vec::with_capacity(idxs.len());
                for idx in idxs {
                    let (origin, clipped) = grid.tile_at(idx);
                    let raw =
                        extract_subchunk_raw(data, dtype, shape, &full_strides, &origin, &clipped);
                    let (vals, valid, eff_w, _, _, _, _) = map_subchunk_values(
                        &raw,
                        dtype,
                        config.nodata,
                        config.enable_decimal_float,
                        config.tolerance,
                    );
                    if valid.iter().any(|&v| v) {
                        raw_samples.push((raw, clipped.clone()));
                        mapped_samples.push((vals, valid, clipped, eff_w));
                    }
                }
                select_order_greedy_forward(&raw_samples, &mapped_samples, ndim, dtype, config)
            }
            OrderStrategy::Exhaustive => {
                let idxs =
                    select_sample_tile_indices(grid.total_tiles(), config.order_sample_subchunks);
                let mut samples = Vec::with_capacity(idxs.len());
                for idx in idxs {
                    let (origin, clipped) = grid.tile_at(idx);
                    let raw =
                        extract_subchunk_raw(data, dtype, shape, &full_strides, &origin, &clipped);
                    samples.push((raw, clipped));
                }
                select_order_exhaustive(&samples, ndim, dtype, config)
            }
        }
    };
    chosen_plan.validate(ndim)?;

    let mut writer = BitWriter::with_capacity_bytes(64);
    writer.write_aligned_bytes(&MAGIC);
    writer.write_bits(dtype.to_id() as u64, 4);
    writer.write_bits(ndim as u64, 4);
    match config.nodata {
        NodataValue::None => writer.write_bits(0, 2),
        NodataValue::Bits(b) => {
            writer.write_bits(1, 2);
            writer.write_bits(b, dtype.bit_width());
        }
        NodataValue::FloatNaN => writer.write_bits(2, 2),
    }
    let mut d = 0;
    while d < ndim {
        writer.write_bits(shape[d] as u64, 32);
        d += 1;
    }
    let mut d = 0;
    while d < ndim {
        writer.write_bits(sc_shape[d] as u64, 32);
        d += 1;
    }
    let mut d = 0;
    while d < ndim {
        writer.write_bits(chosen_plan.perm[d] as u64, 4);
        d += 1;
    }
    writer.write_bits(chosen_plan.groups.len() as u64, 4);
    let mut gi = 0;
    while gi < chosen_plan.groups.len() {
        writer.write_bits(chosen_plan.groups[gi] as u64, 4);
        gi += 1;
    }

    let num_subchunks = grid.total_tiles();
    let mut stats = EncodeStats {
        chosen_plan: chosen_plan.clone(),
        subchunk_shape: sc_shape.clone(),
        num_subchunks,
        mode_all_nodata: 0,
        mode_constant: 0,
        mode_raw: 0,
        mode_lp: 0,
    };

    if num_elems == 0 {
        return Ok((writer.finish(), stats));
    }

    // Encode each sub-chunk into its own byte-aligned buffer for exact RAW fallback,
    // future parallel encode/decode, and Zarr partial chunk reads.
    let mut sc_bufs: Vec<Vec<u8>> = Vec::with_capacity(num_subchunks);
    let mut total_payload = 0usize;
    let mut max_sc_len = 0usize;
    let mut origin = vec![0usize; ndim];
    let mut clipped = vec![0usize; ndim];
    while grid.next_tile(&mut origin, &mut clipped) {
        let raw = extract_subchunk_raw(data, dtype, shape, &full_strides, &origin, &clipped);
        let (mode, sc_bytes) = encode_one_subchunk(&raw, &clipped, &chosen_plan, dtype, config);
        if sc_bytes.len() > u32::MAX as usize {
            return Err(LpcodecError::InvalidConfig(
                "single subchunk exceeds 4 GiB limit",
            ));
        }
        if sc_bytes.len() > max_sc_len {
            max_sc_len = sc_bytes.len();
        }
        total_payload += sc_bytes.len();
        sc_bufs.push(sc_bytes);
        match mode {
            SC_MODE_ALL_NODATA => stats.mode_all_nodata += 1,
            SC_MODE_CONSTANT => stats.mode_constant += 1,
            SC_MODE_RAW => stats.mode_raw += 1,
            SC_MODE_LP => stats.mode_lp += 1,
            _ => {}
        }
    }

    let use_u32_lens = max_sc_len > u16::MAX as usize;
    if num_subchunks > 1 {
        writer.write_bit(use_u32_lens);
    }
    let hdr_bytes = writer.finish();
    let dir_bytes = if num_subchunks > 1 {
        num_subchunks * if use_u32_lens { 4 } else { 2 }
    } else {
        0
    };
    let mut out = Vec::with_capacity(hdr_bytes.len() + dir_bytes + total_payload);
    out.extend_from_slice(&hdr_bytes);
    if num_subchunks > 1 {
        let mut si = 0;
        while si < sc_bufs.len() {
            if use_u32_lens {
                out.extend_from_slice(&(sc_bufs[si].len() as u32).to_le_bytes());
            } else {
                out.extend_from_slice(&(sc_bufs[si].len() as u16).to_le_bytes());
            }
            si += 1;
        }
    }
    let mut si = 0;
    while si < sc_bufs.len() {
        out.extend_from_slice(&sc_bufs[si]);
        si += 1;
    }

    Ok((out, stats))
}

/// Decode one isolated, byte-aligned sub-chunk slice into original-order raw element bits.
fn decode_one_subchunk(
    sc_bytes: &[u8],
    clipped: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    default_nodata_bits: u64,
) -> Result<Vec<u64>, LpcodecError> {
    let n = shape_product(clipped);
    let eff_shape = plan.effective_shape(clipped);
    let mut reader = BitReader::new(sc_bytes);
    let sc_mode = reader.read_bits(2)?;

    match sc_mode {
        SC_MODE_ALL_NODATA => {
            if matches!(nodata, NodataValue::FloatNaN) && dtype.is_float() {
                let all_canon = reader.read_bit()?;
                if all_canon {
                    Ok(vec![default_nodata_bits; n])
                } else {
                    let w = dtype.bit_width();
                    let mut perm_raw = Vec::with_capacity(n);
                    let mut i = 0;
                    while i < n {
                        perm_raw.push(reader.read_bits(w)?);
                        i += 1;
                    }
                    Ok(unpermute_slice(&perm_raw, clipped, &plan.perm))
                }
            } else {
                Ok(vec![default_nodata_bits; n])
            }
        }
        SC_MODE_CONSTANT => {
            let has_nodata = reader.read_bit()?;
            let valid = if has_nodata {
                decode_mask(&mut reader, n, &eff_shape)?
            } else {
                vec![true; n]
            };
            let mut nan_payloads = Vec::new();
            let mut all_canon = true;
            if dtype.is_float() && has_nodata && matches!(nodata, NodataValue::FloatNaN) {
                all_canon = reader.read_bit()?;
                if !all_canon {
                    let mut n_inv = 0usize;
                    let mut i = 0;
                    while i < n {
                        if !valid[i] {
                            n_inv += 1;
                        }
                        i += 1;
                    }
                    let w = dtype.bit_width();
                    nan_payloads.reserve(n_inv);
                    let mut j = 0;
                    while j < n_inv {
                        nan_payloads.push(reader.read_bits(w)?);
                        j += 1;
                    }
                }
            }
            let val_raw = reader.read_bits(dtype.bit_width())?;
            let mut perm_raw = Vec::with_capacity(n);
            let mut ni = 0usize;
            let mut i = 0;
            while i < n {
                if valid[i] {
                    perm_raw.push(val_raw);
                } else if !all_canon {
                    perm_raw.push(nan_payloads[ni]);
                    ni += 1;
                } else {
                    perm_raw.push(default_nodata_bits);
                }
                i += 1;
            }
            Ok(unpermute_slice(&perm_raw, clipped, &plan.perm))
        }
        SC_MODE_RAW => {
            let bw = dtype.byte_width();
            let slice = reader.read_aligned_bytes(n * bw)?;
            let mut orig = Vec::with_capacity(n);
            let mut i = 0;
            while i < n {
                orig.push(read_raw_element(slice, dtype, i));
                i += 1;
            }
            Ok(orig)
        }
        SC_MODE_LP => {
            let perm_raw = decode_subchunk_lp_body(&mut reader, &eff_shape, n, dtype, nodata)?;
            Ok(unpermute_slice(&perm_raw, clipped, &plan.perm))
        }
        _ => Err(LpcodecError::InvalidHeader("invalid subchunk mode")),
    }
}

/// Decode an `LPCodecD` (draft) chunk buffer, enforcing `max_elements` before allocating output memory.
///
/// 100% FPU-free and panic-free on arbitrary untrusted byte slices.
pub fn decode_array(encoded: &[u8], max_elements: usize) -> Result<DecodedArray, LpcodecError> {
    let mut reader = BitReader::new(encoded);
    let magic = reader.read_aligned_bytes(8)?;
    if magic != MAGIC {
        return Err(LpcodecError::InvalidHeader("bad magic"));
    }
    let dtype_id = reader.read_bits(4)? as u8;
    let dtype = Dtype::from_id(dtype_id).ok_or(LpcodecError::UnsupportedDtype)?;
    let ndim = reader.read_bits(4)? as usize;

    let nodata_kind = reader.read_bits(2)?;
    let nodata = match nodata_kind {
        0 => NodataValue::None,
        1 => NodataValue::Bits(reader.read_bits(dtype.bit_width())?),
        2 => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidHeader(
                    "FloatNaN nodata requires float dtype",
                ));
            }
            NodataValue::FloatNaN
        }
        _ => return Err(LpcodecError::InvalidHeader("invalid nodata kind")),
    };

    let mut shape = Vec::with_capacity(ndim);
    let mut d = 0;
    while d < ndim {
        shape.push(reader.read_bits(32)? as usize);
        d += 1;
    }
    let num_elems = checked_num_elements(&shape)?;
    if num_elems > max_elements {
        return Err(LpcodecError::ElementLimitExceeded {
            requested: num_elems,
            limit: max_elements,
        });
    }

    let mut sc_shape = Vec::with_capacity(ndim);
    let mut d = 0;
    while d < ndim {
        let s = reader.read_bits(32)? as usize;
        if s == 0 && num_elems > 0 {
            return Err(LpcodecError::InvalidHeader("zero subchunk dimension"));
        }
        sc_shape.push(s);
        d += 1;
    }

    let mut perm = Vec::with_capacity(ndim);
    let mut d = 0;
    while d < ndim {
        perm.push(reader.read_bits(4)? as usize);
        d += 1;
    }
    let num_groups = reader.read_bits(4)? as usize;
    let mut groups = Vec::with_capacity(num_groups);
    let mut gi = 0;
    while gi < num_groups {
        groups.push(reader.read_bits(4)? as usize);
        gi += 1;
    }
    let plan =
        DimPlan::new(perm, groups).map_err(|_| LpcodecError::InvalidHeader("invalid dim plan"))?;

    if num_elems == 0 {
        return Ok(DecodedArray {
            dtype,
            shape,
            data: Vec::new(),
        });
    }

    let mut grid = SubchunkGrid::new(&shape, &sc_shape)?;
    let num_subchunks = grid.total_tiles();
    let use_u32_lens = if num_subchunks > 1 {
        reader.read_bit()?
    } else {
        false
    };
    let mut off = reader.align_to_byte_offset()?;

    // Validate and parse sub-chunk byte-length directory before allocating output memory.
    let sc_lens: Vec<usize> = if num_subchunks == 1 {
        if off >= encoded.len() {
            return Err(LpcodecError::TruncatedInput);
        }
        vec![encoded.len() - off]
    } else {
        let entry_w = if use_u32_lens { 4usize } else { 2usize };
        let dir_bytes = num_subchunks
            .checked_mul(entry_w)
            .ok_or(LpcodecError::InvalidHeader("subchunk directory size overflow"))?;
        let dir_end = off
            .checked_add(dir_bytes)
            .ok_or(LpcodecError::TruncatedInput)?;
        if dir_end > encoded.len() {
            return Err(LpcodecError::TruncatedInput);
        }
        let mut lens = Vec::with_capacity(num_subchunks);
        let mut payload_sum = 0usize;
        let mut si = 0usize;
        while si < num_subchunks {
            let p = off + si * entry_w;
            let len = if use_u32_lens {
                u32::from_le_bytes([encoded[p], encoded[p + 1], encoded[p + 2], encoded[p + 3]])
                    as usize
            } else {
                u16::from_le_bytes([encoded[p], encoded[p + 1]]) as usize
            };
            if len == 0 {
                return Err(LpcodecError::InvalidHeader("zero-length subchunk entry"));
            }
            payload_sum = payload_sum
                .checked_add(len)
                .ok_or(LpcodecError::InvalidHeader("subchunk payload length overflow"))?;
            lens.push(len);
            si += 1;
        }
        if payload_sum > encoded.len() - dir_end {
            return Err(LpcodecError::TruncatedInput);
        }
        off = dir_end;
        lens
    };

    let total_bytes = num_elems
        .checked_mul(dtype.byte_width())
        .ok_or(LpcodecError::InvalidHeader("output byte count overflow"))?;
    let mut out = vec![0u8; total_bytes];
    let full_strides = compute_strides(&shape);

    let default_nodata_bits = match nodata {
        NodataValue::Bits(b) => b,
        NodataValue::FloatNaN => canonical_nan_bits(dtype),
        NodataValue::None => 0,
    };

    let mut origin = vec![0usize; ndim];
    let mut clipped = vec![0usize; ndim];
    let mut si = 0usize;
    while grid.next_tile(&mut origin, &mut clipped) {
        let sc_len = sc_lens[si];
        let sc_slice = &encoded[off..off + sc_len];
        off += sc_len;
        si += 1;
        let raw_orig =
            decode_one_subchunk(sc_slice, &clipped, &plan, dtype, nodata, default_nodata_bits)?;
        scatter_subchunk_raw(&mut out, dtype, &shape, &full_strides, &origin, &clipped, &raw_orig);
    }

    Ok(DecodedArray {
        dtype,
        shape,
        data: out,
    })
}
