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
use crate::ols::{Ar1Gram, Ar2Gram, fit_cross_gain, fit_cross_gain_robust};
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
    /// Optional per-axis upper bound (`>= 1` caps axis `d`, `0` leaves axis `d` uncapped) when
    /// `subchunk_shape` is `None` (e.g. `Some(vec![4, 0, 0])` to split `[T, Y, X]` chunks along time).
    pub max_subchunk_shape: Option<Vec<usize>>,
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
    /// Number of sub-chunks emitted with an outer `0xA6` (`SC_TAG_DITHERED`) subtractive-dither envelope.
    pub mode_dithered: usize,
    /// Chunk-level 128-bit `Threefry-4x32-12` dither key used (`Some` when chunk-level
    /// `Auto`/`Seeded` dithering ran, `None` when lossless, undithered, or using per-subchunk replay).
    pub dither_chunk_key: Option<[u32; 4]>,
}

impl EncodeStats {
    /// Return `dither_chunk_key` packed as a little-endian `u128`, if chunk-level dithering ran.
    #[inline]
    pub const fn dither_chunk_key_u128(&self) -> (res: Option<u128>) {
        match self.dither_chunk_key {
            Some(k) => Some(crate::dither::pack_key_u128(k)),
            None => None,
        }
    }
}

impl EncodeConfig {
    pub fn with_effort(effort: Effort) -> (res: Self)
        ensures
            res.nodata == NodataValue::None,
            res.subchunk_shape.is_none(),
            res.max_subchunk_shape.is_none(),
            res.subchunk_target_elems == 16384,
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
            max_subchunk_shape: None,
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

/// Compute a balanced ND sub-chunk shape fitting within `target_elems` (honoring optional `max_sc` caps).
pub(crate) fn compute_subchunk_shape_capped(
    shape: &[usize],
    target_elems: usize,
    max_sc: Option<&[usize]>,
) -> Vec<usize> {
    let mut sc = shape.to_vec();
    if let Some(ms) = max_sc {
        for (d, slot) in sc.iter_mut().enumerate() {
            if d < ms.len() && ms[d] >= 1 && *slot > ms[d] {
                *slot = ms[d];
            }
        }
    }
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
pub(crate) fn compute_subchunk_shape(shape: &[usize], target_elems: usize) -> Vec<usize> {
    compute_subchunk_shape_capped(shape, target_elems, None)
}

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
        None,
    )
}

fn compute_subchunk_shape_corr_aware_with_tolerance(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    target_elems: usize,
    tolerance: Tolerance,
    max_sc: Option<&[usize]>,
) -> Vec<usize> {
    let ndim = shape.len();
    if ndim <= 1 || target_elems == usize::MAX || shape.contains(&0) {
        return compute_subchunk_shape_capped(shape, target_elems, max_sc);
    }
    let mut init_sc = shape.to_vec();
    if let Some(ms) = max_sc {
        for (d, slot) in init_sc.iter_mut().enumerate() {
            if d < ms.len() && ms[d] >= 1 && *slot > ms[d] {
                *slot = ms[d];
            }
        }
    }
    let total: u128 = init_sc.iter().map(|&d| d as u128).product();
    if total <= target_elems.max(1) as u128 {
        return init_sc;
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
    let mut sc = init_sc;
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
    if axis_len < 2 {
        let z = Ar2Coefs::default();
        return (z, z);
    }
    let inner = shape_product(&eff_shape[p + 1..]);
    let block = axis_len * inner;
    if axis_len == 2 {
        let mut g1 = Ar1Gram::new();
        for layer in layers {
            let outer = layer.vals.len() / block;
            if let Some(k0) = valid_true_suffix_start(&layer.valid) {
                let mut o = k0 / block;
                if k0 % block != 0 && o < outer {
                    g1.push_masked_block(&layer.vals, &layer.valid, o * block, 2, inner);
                    o += 1;
                }
                while o < outer {
                    g1.push_len2_block_all_valid(&layer.vals, o * block, inner);
                    o += 1;
                }
            } else {
                for o in 0..outer {
                    let base = o * block;
                    let bvalid = &layer.valid[base..base + block];
                    if all_true(bvalid) {
                        g1.push_len2_block_all_valid(&layer.vals, base, inner);
                    } else if !all_false(bvalid) {
                        g1.push_masked_block(&layer.vals, &layer.valid, base, 2, inner);
                    }
                }
            }
        }
        return (g1.solve(false), g1.solve_robust(false));
    }
    let mut gram = Ar2Gram::new();
    let mut li = 0;
    while li < layers.len() {
        let layer = &layers[li];
        let outer = layer.vals.len() / block;
        if let Some(k0) = valid_true_suffix_start(&layer.valid) {
            let mut o = k0 / block;
            if k0 % block != 0 && o < outer {
                gram.push_masked_block(&layer.vals, &layer.valid, o * block, axis_len, inner, true);
                o += 1;
            }
            if inner == 1 {
                if o < outer {
                    gram.push_trailing_rows_all_valid(&layer.vals, o, outer, axis_len, eff_width);
                }
            } else {
                while o < outer {
                    gram.push_block_all_valid(&layer.vals, o * block, axis_len, inner, eff_width);
                    o += 1;
                }
            }
        } else if inner == 1 {
            let mut o = 0;
            while o < outer {
                let run_start = o;
                while o < outer && all_true(&layer.valid[o * axis_len..(o + 1) * axis_len]) {
                    o += 1;
                }
                if o > run_start {
                    gram.push_trailing_rows_all_valid(
                        &layer.vals,
                        run_start,
                        o,
                        axis_len,
                        eff_width,
                    );
                }
                if o < outer {
                    let base = o * axis_len;
                    let rvalid = &layer.valid[base..base + axis_len];
                    if !all_false(rvalid) {
                        gram.push_fiber(&layer.vals[base..base + axis_len], rvalid, true);
                    }
                    o += 1;
                }
            }
        } else {
            let mut o = 0;
            while o < outer {
                let base = o * block;
                let bvalid = &layer.valid[base..base + block];
                if all_true(bvalid) {
                    gram.push_block_all_valid(&layer.vals, base, axis_len, inner, eff_width);
                } else if !all_false(bvalid) {
                    gram.push_masked_block(&layer.vals, &layer.valid, base, axis_len, inner, true);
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

/// Fused single-pass trailing-axis OLS: accumulates BOTH `Ar2Gram` (if `c_len >= 3`) AND
/// per-slice channel gains `(gains_ols, gains_rob)` over `layers` with 2-wide SIMD across rows.
fn fit_trailing_ar2_and_channel_gains(
    layers: &[Layer],
    c_len: usize,
    eff_width: u32,
) -> (Ar2Coefs, Ar2Coefs, Vec<i32>, Vec<i32>) {
    let g_len = c_len - 1;
    let mut gram = Ar2Gram::new();
    let mut xx = [0.0f64; MAX_CHANNEL_SLICES];
    let mut xy = [0.0f64; MAX_CHANNEL_SLICES];
    let mut cnt = [0u64; MAX_CHANNEL_SLICES];
    let mut rxx = [0.0f64; MAX_CHANNEL_SLICES];
    let mut rxy = [0.0f64; MAX_CHANNEL_SLICES];
    let mut rcnt = [0u64; MAX_CHANNEL_SLICES];

    let push_chan_rows_all_valid = |vals: &[i64],
                                    o_start: usize,
                                    o_end: usize,
                                    xx: &mut [f64; MAX_CHANNEL_SLICES],
                                    xy: &mut [f64; MAX_CHANNEL_SLICES],
                                    cnt: &mut [u64; MAX_CHANNEL_SLICES],
                                    rxx: &mut [f64; MAX_CHANNEL_SLICES],
                                    rxy: &mut [f64; MAX_CHANNEL_SLICES],
                                    rcnt: &mut [u64; MAX_CHANNEL_SLICES]| {
        if o_start >= o_end {
            return;
        }
        let n_rows = (o_end - o_start) as u64;
        let mut o = o_start;
        if eff_width <= 32 {
            while o + 2 <= o_end {
                let r0 = &vals[o * c_len..(o + 1) * c_len];
                let r1 = &vals[(o + 1) * c_len..(o + 2) * c_len];
                let mut x = [(r0[0] as i32) as f64, (r1[0] as i32) as f64];
                let mut c = 0;
                while c < g_len {
                    let y = [(r0[c + 1] as i32) as f64, (r1[c + 1] as i32) as f64];
                    let x2 = [x[0] * x[0], x[1] * x[1]];
                    let x_y = [x[0] * y[0], x[1] * y[1]];
                    let y2 = [y[0] * y[0], y[1] * y[1]];
                    let w = [1.0 / (1.0 + x2[0] + y2[0]), 1.0 / (1.0 + x2[1] + y2[1])];
                    xx[c] += x2[0] + x2[1];
                    xy[c] += x_y[0] + x_y[1];
                    rxx[c] += w[0] * x2[0] + w[1] * x2[1];
                    rxy[c] += w[0] * x_y[0] + w[1] * x_y[1];
                    x = y;
                    c += 1;
                }
                o += 2;
            }
        } else {
            while o + 2 <= o_end {
                let r0 = &vals[o * c_len..(o + 1) * c_len];
                let r1 = &vals[(o + 1) * c_len..(o + 2) * c_len];
                let mut x = [r0[0] as f64, r1[0] as f64];
                let mut c = 0;
                while c < g_len {
                    let y = [r0[c + 1] as f64, r1[c + 1] as f64];
                    let x2 = [x[0] * x[0], x[1] * x[1]];
                    let x_y = [x[0] * y[0], x[1] * y[1]];
                    let y2 = [y[0] * y[0], y[1] * y[1]];
                    let w = [1.0 / (1.0 + x2[0] + y2[0]), 1.0 / (1.0 + x2[1] + y2[1])];
                    xx[c] += x2[0] + x2[1];
                    xy[c] += x_y[0] + x_y[1];
                    if w[0].is_finite() {
                        rxx[c] += w[0] * x2[0];
                        rxy[c] += w[0] * x_y[0];
                        rcnt[c] += 1;
                    }
                    if w[1].is_finite() {
                        rxx[c] += w[1] * x2[1];
                        rxy[c] += w[1] * x_y[1];
                        rcnt[c] += 1;
                    }
                    x = y;
                    c += 1;
                }
                o += 2;
            }
        }
        if eff_width <= 32 {
            let mut c = 0;
            while c < g_len {
                cnt[c] += n_rows;
                rcnt[c] += n_rows;
                c += 1;
            }
            if o < o_end {
                let row = &vals[o * c_len..(o + 1) * c_len];
                let mut x = (row[0] as i32) as f64;
                let mut c = 0;
                while c < g_len {
                    let y = (row[c + 1] as i32) as f64;
                    let x2 = x * x;
                    let x_y = x * y;
                    let w = 1.0 / (1.0 + x2 + y * y);
                    xx[c] += x2;
                    xy[c] += x_y;
                    rxx[c] += w * x2;
                    rxy[c] += w * x_y;
                    x = y;
                    c += 1;
                }
            }
        } else {
            let mut c = 0;
            while c < g_len {
                cnt[c] += n_rows;
                c += 1;
            }
            if o < o_end {
                let row = &vals[o * c_len..(o + 1) * c_len];
                let mut x = row[0] as f64;
                let mut c = 0;
                while c < g_len {
                    let y = row[c + 1] as f64;
                    let x2 = x * x;
                    let x_y = x * y;
                    xx[c] += x2;
                    xy[c] += x_y;
                    let w = 1.0 / (1.0 + x2 + y * y);
                    if w.is_finite() {
                        rxx[c] += w * x2;
                        rxy[c] += w * x_y;
                        rcnt[c] += 1;
                    }
                    x = y;
                    c += 1;
                }
            }
        }
    };

    let push_chan_row_masked = |vals: &[i64],
                                valid: &[bool],
                                base: usize,
                                xx: &mut [f64; MAX_CHANNEL_SLICES],
                                xy: &mut [f64; MAX_CHANNEL_SLICES],
                                cnt: &mut [u64; MAX_CHANNEL_SLICES],
                                rxx: &mut [f64; MAX_CHANNEL_SLICES],
                                rxy: &mut [f64; MAX_CHANNEL_SLICES],
                                rcnt: &mut [u64; MAX_CHANNEL_SLICES]| {
        let mut c = 0;
        while c < g_len {
            if valid[base + c] && valid[base + c + 1] {
                let x = vals[base + c] as f64;
                let y = vals[base + c + 1] as f64;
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
    };

    let mut li = 0;
    while li < layers.len() {
        let layer = &layers[li];
        let outer = layer.vals.len() / c_len;
        if let Some(k0) = valid_true_suffix_start(&layer.valid) {
            let mut o = k0 / c_len;
            if k0 % c_len != 0 && o < outer {
                let base = o * c_len;
                if c_len >= 3 {
                    gram.push_fiber(
                        &layer.vals[base..base + c_len],
                        &layer.valid[base..base + c_len],
                        true,
                    );
                }
                push_chan_row_masked(
                    &layer.vals,
                    &layer.valid,
                    base,
                    &mut xx,
                    &mut xy,
                    &mut cnt,
                    &mut rxx,
                    &mut rxy,
                    &mut rcnt,
                );
                o += 1;
            }
            if o < outer {
                if c_len >= 3 {
                    gram.push_trailing_rows_all_valid(&layer.vals, o, outer, c_len, eff_width);
                }
                push_chan_rows_all_valid(
                    &layer.vals,
                    o,
                    outer,
                    &mut xx,
                    &mut xy,
                    &mut cnt,
                    &mut rxx,
                    &mut rxy,
                    &mut rcnt,
                );
            }
        } else {
            let mut o = 0;
            while o < outer {
                let run_start = o;
                while o < outer && all_true(&layer.valid[o * c_len..(o + 1) * c_len]) {
                    o += 1;
                }
                if o > run_start {
                    if c_len >= 3 {
                        gram.push_trailing_rows_all_valid(
                            &layer.vals,
                            run_start,
                            o,
                            c_len,
                            eff_width,
                        );
                    }
                    push_chan_rows_all_valid(
                        &layer.vals,
                        run_start,
                        o,
                        &mut xx,
                        &mut xy,
                        &mut cnt,
                        &mut rxx,
                        &mut rxy,
                        &mut rcnt,
                    );
                }
                if o < outer {
                    let base = o * c_len;
                    let rvalid = &layer.valid[base..base + c_len];
                    if !all_false(rvalid) {
                        if c_len >= 3 {
                            gram.push_fiber(&layer.vals[base..base + c_len], rvalid, true);
                        }
                        push_chan_row_masked(
                            &layer.vals,
                            &layer.valid,
                            base,
                            &mut xx,
                            &mut xy,
                            &mut cnt,
                            &mut rxx,
                            &mut rxy,
                            &mut rcnt,
                        );
                    }
                    o += 1;
                }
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
    let (c_ols, c_rob) = if c_len >= 3 {
        (gram.solve(), gram.solve_robust())
    } else {
        let z = Ar2Coefs::default();
        (z, z)
    };
    (c_ols, c_rob, gains, gains_rob)
}

fn fit_undiff_delta_ar2_pair(
    undiff: &Layer,
    axis_len: usize,
    tail_len: usize,
    eff_width: u32,
) -> (Ar2Coefs, Ar2Coefs) {
    if axis_len == 3 && axis_len * tail_len >= 12 && tail_len > 0 {
        let mut g1 = Ar1Gram::new();
        if all_true(&undiff.valid) {
            g1.push_delta_len3_block_all_valid(&undiff.vals, tail_len, eff_width);
        } else {
            g1.push_delta_masked_block(&undiff.vals, &undiff.valid, 0, 3, tail_len, eff_width);
        }
        return (g1.solve(true), g1.solve_robust(true));
    }
    if axis_len < 4 || axis_len * tail_len < 16 {
        let z = Ar2Coefs::default();
        return (z, z);
    }
    let mut gram = Ar2Gram::new();
    if all_true(&undiff.valid) {
        gram.push_delta_block_all_valid(&undiff.vals, axis_len, tail_len, eff_width);
    } else {
        gram.push_delta_masked_block(
            &undiff.vals,
            &undiff.valid,
            0,
            axis_len,
            tail_len,
            eff_width,
            true,
        );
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
    let n = raw.len();
    if n < 32 {
        return None;
    }
    if all_true(valid) {
        let mut cand = 0u64;
        let mut vote = 0usize;
        let mut i = 0;
        while i < n {
            let v = raw[i];
            if vote == 0 {
                cand = v;
                vote = 1;
            } else if v == cand {
                vote += 1;
            } else {
                vote -= 1;
            }
            i += 1;
        }
        if vote == 0 {
            return None;
        }
        let mut count = 0usize;
        let mut j = 0;
        while j < n {
            count += (raw[j] == cand) as usize;
            j += 1;
        }
        return if count * 2 > n && count < n {
            Some((cand, count))
        } else {
            None
        };
    }
    let mut cand = 0u64;
    let mut vote = 0usize;
    let mut n_valid = 0usize;
    let mut i = 0;
    while i < n {
        if valid[i] {
            n_valid += 1;
            let v = raw[i];
            if vote == 0 {
                cand = v;
                vote = 1;
            } else if v == cand {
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
    while j < n {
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
    (1u32 + z.ilog2() - (r == 0) as u32) as usize
}

#[inline(always)]
fn signed_depth_i64(r: i64) -> usize {
    let z = (((r << 1) ^ (r >> 63)) as u64) | 1u64;
    (1u32 + z.ilog2() - (r == 0) as u32) as usize
}

/// Fast shifted depth histogramming: increments `counts[1 + ilog2(z | 1)]` (collapsing `r == 0`
/// and `r == -1` into `counts[1]`) and returns the number of exact zeros in the 8-lane chunk so
/// the caller can transfer `n_zeros` from `counts[1]` to `counts[0]` once after the loop.
#[inline(always)]
fn push_depths_i32_4_nz(r: [i32; 4], counts: &mut [u64; 65]) -> u64 {
    let mut z = [0u32; 4];
    let mut nz = 0u32;
    for l in 0..4 {
        z[l] = (((r[l] << 1) ^ (r[l] >> 31)) as u32) | 1u32;
        nz += (r[l] == 0) as u32;
    }
    let c1 = &mut counts[1..];
    for l in 0..4 {
        c1[z[l].ilog2() as usize] += 1;
    }
    nz as u64
}

#[inline(always)]
fn push_depths_i32_8_nz(r: [i32; 8], counts: &mut [u64; 65]) -> u64 {
    let mut z = [0u32; 8];
    let mut nz = 0u32;
    for l in 0..8 {
        z[l] = (((r[l] << 1) ^ (r[l] >> 31)) as u32) | 1u32;
        nz += (r[l] == 0) as u32;
    }
    let c1 = &mut counts[1..];
    for l in 0..8 {
        c1[z[l].ilog2() as usize] += 1;
    }
    nz as u64
}

#[inline(always)]
fn push_depths_i64_4_nz(r: [i64; 4], counts: &mut [u64; 65]) -> u64 {
    let mut z = [0u64; 4];
    let mut nz = 0u32;
    for l in 0..4 {
        z[l] = (((r[l] << 1) ^ (r[l] >> 63)) as u64) | 1u64;
        nz += (r[l] == 0) as u32;
    }
    let c1 = &mut counts[1..];
    for l in 0..4 {
        c1[z[l].ilog2() as usize] += 1;
    }
    nz as u64
}

#[inline(always)]
fn push_depths_i32_8(r: [i32; 8], counts: &mut [u64; 65]) {
    let nz = push_depths_i32_8_nz(r, counts);
    counts[0] += nz;
    counts[1] -= nz;
}

#[inline(always)]
fn push_depths_i64_4(r: [i64; 4], counts: &mut [u64; 65]) {
    let nz = push_depths_i64_4_nz(r, counts);
    counts[0] += nz;
    counts[1] -= nz;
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

/// Helper: stream contiguous all-valid `o`-blocks (`o_start..o_end`, each of size `axis_len * inner`)
/// into 1 or 2 `counts` histograms simultaneously using specialized SIMD-vectorizable 8-wide `i32`
/// (`w <= 25`) or 4-wide `i64` (`w <= 57`) loops with zero-hoisted `(z | 1).ilog2()` histogramming.
#[allow(clippy::too_many_arguments)]
fn push_ar2_blocks_all_valid_counts_multi(
    vals: &[i64],
    o_start: usize,
    o_end: usize,
    axis_len: usize,
    inner: usize,
    cands: &[Ar2Coefs],
    eff_width: u32,
    base_counts: &mut [u64; 65],
    counts: &mut [[u64; 65]],
) {
    if o_start >= o_end {
        return;
    }
    let nc = cands.len();
    debug_assert!(nc == 1 || nc == 2);
    let block = axis_len * inner;

    if eff_width <= 25 {
        let sh32 = 32 - eff_width;
        let half32 = 1i32 << (eff_width - 1);
        let lo32 = -half32;
        let hi32 = half32 - 1;
        let c0 = cands[0];
        let mut nz_base = 0u64;
        let mut nz0 = 0u64;
        let mut nz1 = 0u64;

        if inner == 1 {
            let n = axis_len.saturating_sub(2);
            let n8 = n & !7;
            if nc == 1 {
                let c1 = c0.c1;
                let c2 = c0.c2;
                let cnt0 = &mut counts[0];
                let mut o = o_start;
                while o < o_end {
                    let base = o * axis_len;
                    let slice = &vals[base..base + axis_len];
                    let v0 = ((slice[0] as i32) << sh32) >> sh32;
                    base_counts[signed_depth_i32(v0)] += 1;
                    if axis_len >= 2 {
                        let p = (c1.wrapping_mul(slice[0] as i32).wrapping_add(8) >> 4).clamp(lo32, hi32);
                        let r = ((slice[1] as i32).wrapping_sub(p) << sh32) >> sh32;
                        cnt0[signed_depth_i32(r)] += 1;
                    }
                    if n8 > 0 {
                        let s2 = &slice[..n8];
                        let s1 = &slice[1..1 + n8];
                        let s0 = &slice[2..2 + n8];
                        for ((a2, a1), a0) in s2
                            .chunks_exact(8)
                            .zip(s1.chunks_exact(8))
                            .zip(s0.chunks_exact(8))
                        {
                            let r = ar2_resids_i32_8(a0, a1, a2, c1, c2, lo32, hi32, sh32);
                            nz0 += push_depths_i32_8_nz(r, cnt0);
                        }
                    }
                    let mut t = n8;
                    while t < n {
                        let p = (c1
                            .wrapping_mul(slice[t + 1] as i32)
                            .wrapping_add(c2.wrapping_mul(slice[t] as i32))
                            .wrapping_add(8)
                            >> 4)
                            .clamp(lo32, hi32);
                        let r = ((slice[t + 2] as i32).wrapping_sub(p) << sh32) >> sh32;
                        cnt0[signed_depth_i32(r)] += 1;
                        t += 1;
                    }
                    o += 1;
                }
                cnt0[0] += nz0;
                cnt0[1] -= nz0;
            } else {
                let c0_1 = c0.c1;
                let c0_2 = c0.c2;
                let c1_1 = cands[1].c1;
                let c1_2 = cands[1].c2;
                let (head, tail) = counts.split_at_mut(1);
                let cnt0 = &mut head[0];
                let cnt1 = &mut tail[0];
                let mut o = o_start;
                while o < o_end {
                    let base = o * axis_len;
                    let slice = &vals[base..base + axis_len];
                    let v0 = ((slice[0] as i32) << sh32) >> sh32;
                    base_counts[signed_depth_i32(v0)] += 1;
                    if axis_len >= 2 {
                        let x1 = slice[0] as i32;
                        let v1 = slice[1] as i32;
                        let p0 = (c0_1.wrapping_mul(x1).wrapping_add(8) >> 4).clamp(lo32, hi32);
                        cnt0[signed_depth_i32((v1.wrapping_sub(p0) << sh32) >> sh32)] += 1;
                        let p1 = (c1_1.wrapping_mul(x1).wrapping_add(8) >> 4).clamp(lo32, hi32);
                        cnt1[signed_depth_i32((v1.wrapping_sub(p1) << sh32) >> sh32)] += 1;
                    }
                    if n8 > 0 {
                        let s2 = &slice[..n8];
                        let s1 = &slice[1..1 + n8];
                        let s0 = &slice[2..2 + n8];
                        for ((a2, a1), a0) in s2
                            .chunks_exact(8)
                            .zip(s1.chunks_exact(8))
                            .zip(s0.chunks_exact(8))
                        {
                            let r0 = ar2_resids_i32_8(a0, a1, a2, c0_1, c0_2, lo32, hi32, sh32);
                            nz0 += push_depths_i32_8_nz(r0, cnt0);
                            let r1 = ar2_resids_i32_8(a0, a1, a2, c1_1, c1_2, lo32, hi32, sh32);
                            nz1 += push_depths_i32_8_nz(r1, cnt1);
                        }
                    }
                    let mut t = n8;
                    while t < n {
                        let x2 = slice[t] as i32;
                        let x1 = slice[t + 1] as i32;
                        let vt = slice[t + 2] as i32;
                        let p0 = (c0_1.wrapping_mul(x1).wrapping_add(c0_2.wrapping_mul(x2)).wrapping_add(8) >> 4)
                            .clamp(lo32, hi32);
                        cnt0[signed_depth_i32((vt.wrapping_sub(p0) << sh32) >> sh32)] += 1;
                        let p1 = (c1_1.wrapping_mul(x1).wrapping_add(c1_2.wrapping_mul(x2)).wrapping_add(8) >> 4)
                            .clamp(lo32, hi32);
                        cnt1[signed_depth_i32((vt.wrapping_sub(p1) << sh32) >> sh32)] += 1;
                        t += 1;
                    }
                    o += 1;
                }
                cnt0[0] += nz0;
                cnt0[1] -= nz0;
                cnt1[0] += nz1;
                cnt1[1] -= nz1;
            }
            return;
        }

        let n8 = inner & !7;
        if nc == 1 {
            let c1 = c0.c1;
            let c2 = c0.c2;
            let cnt0 = &mut counts[0];
            let mut o = o_start;
            while o < o_end {
                let base = o * block;
                let r0 = &vals[base..base + inner];
                for chunk in r0[..n8].chunks_exact(8) {
                    let mut rv = [0i32; 8];
                    for l in 0..8 {
                        rv[l] = ((chunk[l] as i32) << sh32) >> sh32;
                    }
                    nz_base += push_depths_i32_8_nz(rv, base_counts);
                }
                for &v in &r0[n8..] {
                    base_counts[signed_depth_i32(((v as i32) << sh32) >> sh32)] += 1;
                }
                if axis_len >= 2 {
                    let r1 = &vals[base + inner..base + 2 * inner];
                    for (a1, a0) in r1[..n8].chunks_exact(8).zip(r0[..n8].chunks_exact(8)) {
                        let mut r = [0i32; 8];
                        for l in 0..8 {
                            let p = (c1.wrapping_mul(a0[l] as i32).wrapping_add(8) >> 4).clamp(lo32, hi32);
                            r[l] = ((a1[l] as i32).wrapping_sub(p) << sh32) >> sh32;
                        }
                        nz0 += push_depths_i32_8_nz(r, cnt0);
                    }
                    let mut i = n8;
                    while i < inner {
                        let p = (c1.wrapping_mul(r0[i] as i32).wrapping_add(8) >> 4).clamp(lo32, hi32);
                        cnt0[signed_depth_i32(((r1[i] as i32).wrapping_sub(p) << sh32) >> sh32)] += 1;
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
                        let r = ar2_resids_i32_8(a0, a1, a2, c1, c2, lo32, hi32, sh32);
                        nz0 += push_depths_i32_8_nz(r, cnt0);
                    }
                    let mut i = n8;
                    while i < inner {
                        let p = (c1
                            .wrapping_mul(rm1[i] as i32)
                            .wrapping_add(c2.wrapping_mul(rm2[i] as i32))
                            .wrapping_add(8)
                            >> 4)
                            .clamp(lo32, hi32);
                        cnt0[signed_depth_i32(((rt[i] as i32).wrapping_sub(p) << sh32) >> sh32)] += 1;
                        i += 1;
                    }
                    t += 1;
                }
                o += 1;
            }
            base_counts[0] += nz_base;
            base_counts[1] -= nz_base;
            cnt0[0] += nz0;
            cnt0[1] -= nz0;
        } else {
            let c0_1 = c0.c1;
            let c0_2 = c0.c2;
            let c1_1 = cands[1].c1;
            let c1_2 = cands[1].c2;
            let (head, tail) = counts.split_at_mut(1);
            let cnt0 = &mut head[0];
            let cnt1 = &mut tail[0];
            let mut o = o_start;
            while o < o_end {
                let base = o * block;
                let r0 = &vals[base..base + inner];
                for chunk in r0[..n8].chunks_exact(8) {
                    let mut rv = [0i32; 8];
                    for l in 0..8 {
                        rv[l] = ((chunk[l] as i32) << sh32) >> sh32;
                    }
                    nz_base += push_depths_i32_8_nz(rv, base_counts);
                }
                for &v in &r0[n8..] {
                    base_counts[signed_depth_i32(((v as i32) << sh32) >> sh32)] += 1;
                }
                if axis_len >= 2 {
                    let r1 = &vals[base + inner..base + 2 * inner];
                    for (a1, a0) in r1[..n8].chunks_exact(8).zip(r0[..n8].chunks_exact(8)) {
                        let mut rr0 = [0i32; 8];
                        let mut rr1 = [0i32; 8];
                        for l in 0..8 {
                            let x1 = a0[l] as i32;
                            let vt = a1[l] as i32;
                            let p0 = (c0_1.wrapping_mul(x1).wrapping_add(8) >> 4).clamp(lo32, hi32);
                            rr0[l] = (vt.wrapping_sub(p0) << sh32) >> sh32;
                            let p1 = (c1_1.wrapping_mul(x1).wrapping_add(8) >> 4).clamp(lo32, hi32);
                            rr1[l] = (vt.wrapping_sub(p1) << sh32) >> sh32;
                        }
                        nz0 += push_depths_i32_8_nz(rr0, cnt0);
                        nz1 += push_depths_i32_8_nz(rr1, cnt1);
                    }
                    let mut i = n8;
                    while i < inner {
                        let x1 = r0[i] as i32;
                        let vt = r1[i] as i32;
                        let p0 = (c0_1.wrapping_mul(x1).wrapping_add(8) >> 4).clamp(lo32, hi32);
                        cnt0[signed_depth_i32((vt.wrapping_sub(p0) << sh32) >> sh32)] += 1;
                        let p1 = (c1_1.wrapping_mul(x1).wrapping_add(8) >> 4).clamp(lo32, hi32);
                        cnt1[signed_depth_i32((vt.wrapping_sub(p1) << sh32) >> sh32)] += 1;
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
                        let r0 = ar2_resids_i32_8(a0, a1, a2, c0_1, c0_2, lo32, hi32, sh32);
                        nz0 += push_depths_i32_8_nz(r0, cnt0);
                        let r1 = ar2_resids_i32_8(a0, a1, a2, c1_1, c1_2, lo32, hi32, sh32);
                        nz1 += push_depths_i32_8_nz(r1, cnt1);
                    }
                    let mut i = n8;
                    while i < inner {
                        let x2 = rm2[i] as i32;
                        let x1 = rm1[i] as i32;
                        let vt = rt[i] as i32;
                        let p0 = (c0_1.wrapping_mul(x1).wrapping_add(c0_2.wrapping_mul(x2)).wrapping_add(8) >> 4)
                            .clamp(lo32, hi32);
                        cnt0[signed_depth_i32((vt.wrapping_sub(p0) << sh32) >> sh32)] += 1;
                        let p1 = (c1_1.wrapping_mul(x1).wrapping_add(c1_2.wrapping_mul(x2)).wrapping_add(8) >> 4)
                            .clamp(lo32, hi32);
                        cnt1[signed_depth_i32((vt.wrapping_sub(p1) << sh32) >> sh32)] += 1;
                        i += 1;
                    }
                    t += 1;
                }
                o += 1;
            }
            base_counts[0] += nz_base;
            base_counts[1] -= nz_base;
            cnt0[0] += nz0;
            cnt0[1] -= nz0;
            cnt1[0] += nz1;
            cnt1[1] -= nz1;
        }
        return;
    }

    if eff_width <= 57 {
        let sh64 = 64 - eff_width;
        let half64 = 1i64 << (eff_width - 1);
        let lo64 = -half64;
        let hi64 = half64 - 1;
        let mut nz_base = 0u64;
        let mut nz = [0u64; 2];

        let mut o = o_start;
        while o < o_end {
            let base = o * block;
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
                            nz[ci] += push_depths_i64_4_nz(r, &mut counts[ci]);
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
            } else {
                let r0 = &vals[base..base + inner];
                let n4 = inner & !3;
                for chunk in r0[..n4].chunks_exact(4) {
                    let rv = [
                        (chunk[0] << sh64) >> sh64,
                        (chunk[1] << sh64) >> sh64,
                        (chunk[2] << sh64) >> sh64,
                        (chunk[3] << sh64) >> sh64,
                    ];
                    nz_base += push_depths_i64_4_nz(rv, base_counts);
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
                            nz[ci] += push_depths_i64_4_nz(r, &mut counts[ci]);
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
                            nz[ci] += push_depths_i64_4_nz(r, &mut counts[ci]);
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
            }
            o += 1;
        }
        base_counts[0] += nz_base;
        base_counts[1] -= nz_base;
        for ci in 0..nc {
            counts[ci][0] += nz[ci];
            counts[ci][1] -= nz[ci];
        }
        return;
    }

    // Wide fallback (`eff_width > 57`): exact `i128` predictor.
    let mut o = o_start;
    while o < o_end {
        let base = o * block;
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
        o += 1;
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
            if o < outer {
                push_ar2_blocks_all_valid_counts_multi(
                    &layer.vals,
                    o,
                    outer,
                    axis_len,
                    inner,
                    cands,
                    eff_width,
                    &mut base_counts,
                    &mut counts[..nc],
                );
            }
        } else {
            let mut o = 0;
            while o < outer {
                let run_start = o;
                while o < outer && all_true(&layer.valid[o * block..(o + 1) * block]) {
                    o += 1;
                }
                if o > run_start {
                    push_ar2_blocks_all_valid_counts_multi(
                        &layer.vals,
                        run_start,
                        o,
                        axis_len,
                        inner,
                        cands,
                        eff_width,
                        &mut base_counts,
                        &mut counts[..nc],
                    );
                }
                if o < outer {
                    let base = o * block;
                    if !all_false(&layer.valid[base..base + block]) {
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
                // t >= 3: compute (d2, d1, d0) once per 8-element SIMD chunk with hoisted candidate dispatch!
                let mut nz_c = [0u64; 3];
                let mut t = 3;
                if nc == 2 && cands[1].c1 == COEF_DIVISOR && cands[1].c2 == 0 {
                    let c0_1 = cands[0].c1;
                    let c0_2 = cands[0].c2;
                    let (head, tail) = counts.split_at_mut(1);
                    let cnt0 = &mut head[0];
                    let cnt1 = &mut tail[0];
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
                            let mut r0 = [0i32; 8];
                            let mut r1 = [0i32; 8];
                            for l in 0..8 {
                                let v3 = a3[l] as i32;
                                let v2 = a2[l] as i32;
                                let v1 = a1[l] as i32;
                                let v0 = a0[l] as i32;
                                let d2 = (v2.wrapping_sub(v3) << sh32) >> sh32;
                                let d1 = (v1.wrapping_sub(v2) << sh32) >> sh32;
                                let d0 = v0.wrapping_sub(v1);
                                let pd0 = (c0_1
                                    .wrapping_mul(d1)
                                    .wrapping_add(c0_2.wrapping_mul(d2))
                                    .wrapping_add(8)
                                    >> 4)
                                    .clamp(lo32, hi32);
                                r0[l] = (d0.wrapping_sub(pd0) << sh32) >> sh32;
                                r1[l] = (d0.wrapping_sub(d1) << sh32) >> sh32;
                            }
                            nz_c[0] += push_depths_i32_8_nz(r0, cnt0);
                            nz_c[1] += push_depths_i32_8_nz(r1, cnt1);
                        }
                        let mut i = n8;
                        while i < tail_len {
                            let d2 = ((rm2[i] as i32).wrapping_sub(rm3[i] as i32) << sh32) >> sh32;
                            let d1 = ((rm1[i] as i32).wrapping_sub(rm2[i] as i32) << sh32) >> sh32;
                            let d0 = (rt[i] as i32).wrapping_sub(rm1[i] as i32);
                            let pd0 = (c0_1
                                .wrapping_mul(d1)
                                .wrapping_add(c0_2.wrapping_mul(d2))
                                .wrapping_add(8)
                                >> 4)
                                .clamp(lo32, hi32);
                            cnt0[signed_depth_i32((d0.wrapping_sub(pd0) << sh32) >> sh32)] += 1;
                            cnt1[signed_depth_i32((d0.wrapping_sub(d1) << sh32) >> sh32)] += 1;
                            i += 1;
                        }
                        t += 1;
                    }
                    cnt0[0] += nz_c[0];
                    cnt0[1] -= nz_c[0];
                    cnt1[0] += nz_c[1];
                    cnt1[1] -= nz_c[1];
                } else if nc == 3 && cands[2].c1 == COEF_DIVISOR && cands[2].c2 == 0 {
                    let c0_1 = cands[0].c1;
                    let c0_2 = cands[0].c2;
                    let c1_1 = cands[1].c1;
                    let c1_2 = cands[1].c2;
                    let (s0, rest) = counts.split_at_mut(1);
                    let (s1, s2) = rest.split_at_mut(1);
                    let cnt0 = &mut s0[0];
                    let cnt1 = &mut s1[0];
                    let cnt2 = &mut s2[0];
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
                            let mut r0 = [0i32; 8];
                            let mut r1 = [0i32; 8];
                            let mut r2 = [0i32; 8];
                            for l in 0..8 {
                                let v3 = a3[l] as i32;
                                let v2 = a2[l] as i32;
                                let v1 = a1[l] as i32;
                                let v0 = a0[l] as i32;
                                let d2 = (v2.wrapping_sub(v3) << sh32) >> sh32;
                                let d1 = (v1.wrapping_sub(v2) << sh32) >> sh32;
                                let d0 = v0.wrapping_sub(v1);
                                let pd0 = (c0_1
                                    .wrapping_mul(d1)
                                    .wrapping_add(c0_2.wrapping_mul(d2))
                                    .wrapping_add(8)
                                    >> 4)
                                    .clamp(lo32, hi32);
                                r0[l] = (d0.wrapping_sub(pd0) << sh32) >> sh32;
                                let pd1 = (c1_1
                                    .wrapping_mul(d1)
                                    .wrapping_add(c1_2.wrapping_mul(d2))
                                    .wrapping_add(8)
                                    >> 4)
                                    .clamp(lo32, hi32);
                                r1[l] = (d0.wrapping_sub(pd1) << sh32) >> sh32;
                                r2[l] = (d0.wrapping_sub(d1) << sh32) >> sh32;
                            }
                            nz_c[0] += push_depths_i32_8_nz(r0, cnt0);
                            nz_c[1] += push_depths_i32_8_nz(r1, cnt1);
                            nz_c[2] += push_depths_i32_8_nz(r2, cnt2);
                        }
                        let mut i = n8;
                        while i < tail_len {
                            let d2 = ((rm2[i] as i32).wrapping_sub(rm3[i] as i32) << sh32) >> sh32;
                            let d1 = ((rm1[i] as i32).wrapping_sub(rm2[i] as i32) << sh32) >> sh32;
                            let d0 = (rt[i] as i32).wrapping_sub(rm1[i] as i32);
                            let pd0 = (c0_1
                                .wrapping_mul(d1)
                                .wrapping_add(c0_2.wrapping_mul(d2))
                                .wrapping_add(8)
                                >> 4)
                                .clamp(lo32, hi32);
                            cnt0[signed_depth_i32((d0.wrapping_sub(pd0) << sh32) >> sh32)] += 1;
                            let pd1 = (c1_1
                                .wrapping_mul(d1)
                                .wrapping_add(c1_2.wrapping_mul(d2))
                                .wrapping_add(8)
                                >> 4)
                                .clamp(lo32, hi32);
                            cnt1[signed_depth_i32((d0.wrapping_sub(pd1) << sh32) >> sh32)] += 1;
                            cnt2[signed_depth_i32((d0.wrapping_sub(d1) << sh32) >> sh32)] += 1;
                            i += 1;
                        }
                        t += 1;
                    }
                    cnt0[0] += nz_c[0];
                    cnt0[1] -= nz_c[0];
                    cnt1[0] += nz_c[1];
                    cnt1[1] -= nz_c[1];
                    cnt2[0] += nz_c[2];
                    cnt2[1] -= nz_c[2];
                } else {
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
                                nz_c[ci] += push_depths_i32_8_nz(r, &mut counts[ci]);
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
                    for ci in 0..nc {
                        counts[ci][0] += nz_c[ci];
                        counts[ci][1] -= nz_c[ci];
                    }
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
            let mut nz_col = [[0u64; MAX_CHANNEL_SLICES]; 3];
            if nc == 2 && cands[1].is_zero() {
                let c0_1 = cands[0].c1;
                let c0_2 = cands[0].c2;
                let (h0, h1) = col_counts.split_at_mut(1);
                let cc0 = &mut h0[0];
                let cc1 = &mut h1[0];
                while o + 4 <= o_end {
                    let r0 = &vals[o * axis_len..(o + 1) * axis_len];
                    let r1 = &vals[(o + 1) * axis_len..(o + 2) * axis_len];
                    let r2 = &vals[(o + 2) * axis_len..(o + 3) * axis_len];
                    let r3 = &vals[(o + 3) * axis_len..(o + 4) * axis_len];
                    let mut x1 = [r0[0] as i32, r1[0] as i32, r2[0] as i32, r3[0] as i32];
                    let mut x2 = [0i32; 4];
                    {
                        let mut v0 = [0i32; 4];
                        for l in 0..4 {
                            v0[l] = (x1[l] << sh32) >> sh32;
                        }
                        let mut z = [0u32; 4];
                        let mut nz = 0u32;
                        for l in 0..4 {
                            z[l] = (((v0[l] << 1) ^ (v0[l] >> 31)) as u32) | 1u32;
                            nz += (v0[l] == 0) as u32;
                        }
                        for l in 0..4 {
                            let idx = z[l].ilog2() as usize + 1;
                            cc0[0][idx] += 1;
                            cc1[0][idx] += 1;
                        }
                        nz_col[0][0] += nz as u64;
                        nz_col[1][0] += nz as u64;
                    }
                    for c in 1..axis_len {
                        let v = [r0[c] as i32, r1[c] as i32, r2[c] as i32, r3[c] as i32];
                        let mut res0 = [0i32; 4];
                        let mut res1 = [0i32; 4];
                        for l in 0..4 {
                            let p = (c0_1
                                .wrapping_mul(x1[l])
                                .wrapping_add(c0_2.wrapping_mul(x2[l]))
                                .wrapping_add(8)
                                >> 4)
                                .clamp(lo32, hi32);
                            res0[l] = (v[l].wrapping_sub(p) << sh32) >> sh32;
                            res1[l] = (v[l] << sh32) >> sh32;
                        }
                        nz_col[0][c] += push_depths_i32_4_nz(res0, &mut cc0[c]);
                        nz_col[1][c] += push_depths_i32_4_nz(res1, &mut cc1[c]);
                        x2 = x1;
                        x1 = v;
                    }
                    o += 4;
                }
                for c in 0..axis_len {
                    cc0[c][0] += nz_col[0][c];
                    cc0[c][1] -= nz_col[0][c];
                    cc1[c][0] += nz_col[1][c];
                    cc1[c][1] -= nz_col[1][c];
                }
            } else if nc == 3 && cands[2].is_zero() {
                let c0_1 = cands[0].c1;
                let c0_2 = cands[0].c2;
                let c1_1 = cands[1].c1;
                let c1_2 = cands[1].c2;
                let (h0, rest) = col_counts.split_at_mut(1);
                let (h1, h2) = rest.split_at_mut(1);
                let cc0 = &mut h0[0];
                let cc1 = &mut h1[0];
                let cc2 = &mut h2[0];
                while o + 4 <= o_end {
                    let r0 = &vals[o * axis_len..(o + 1) * axis_len];
                    let r1 = &vals[(o + 1) * axis_len..(o + 2) * axis_len];
                    let r2 = &vals[(o + 2) * axis_len..(o + 3) * axis_len];
                    let r3 = &vals[(o + 3) * axis_len..(o + 4) * axis_len];
                    let mut x1 = [r0[0] as i32, r1[0] as i32, r2[0] as i32, r3[0] as i32];
                    let mut x2 = [0i32; 4];
                    {
                        let mut v0 = [0i32; 4];
                        for l in 0..4 {
                            v0[l] = (x1[l] << sh32) >> sh32;
                        }
                        let mut z = [0u32; 4];
                        let mut nz = 0u32;
                        for l in 0..4 {
                            z[l] = (((v0[l] << 1) ^ (v0[l] >> 31)) as u32) | 1u32;
                            nz += (v0[l] == 0) as u32;
                        }
                        for l in 0..4 {
                            let idx = z[l].ilog2() as usize + 1;
                            cc0[0][idx] += 1;
                            cc1[0][idx] += 1;
                            cc2[0][idx] += 1;
                        }
                        nz_col[0][0] += nz as u64;
                        nz_col[1][0] += nz as u64;
                        nz_col[2][0] += nz as u64;
                    }
                    for c in 1..axis_len {
                        let v = [r0[c] as i32, r1[c] as i32, r2[c] as i32, r3[c] as i32];
                        let mut res0 = [0i32; 4];
                        let mut res1 = [0i32; 4];
                        let mut res2 = [0i32; 4];
                        for l in 0..4 {
                            let p0 = (c0_1
                                .wrapping_mul(x1[l])
                                .wrapping_add(c0_2.wrapping_mul(x2[l]))
                                .wrapping_add(8)
                                >> 4)
                                .clamp(lo32, hi32);
                            res0[l] = (v[l].wrapping_sub(p0) << sh32) >> sh32;
                            let p1 = (c1_1
                                .wrapping_mul(x1[l])
                                .wrapping_add(c1_2.wrapping_mul(x2[l]))
                                .wrapping_add(8)
                                >> 4)
                                .clamp(lo32, hi32);
                            res1[l] = (v[l].wrapping_sub(p1) << sh32) >> sh32;
                            res2[l] = (v[l] << sh32) >> sh32;
                        }
                        nz_col[0][c] += push_depths_i32_4_nz(res0, &mut cc0[c]);
                        nz_col[1][c] += push_depths_i32_4_nz(res1, &mut cc1[c]);
                        nz_col[2][c] += push_depths_i32_4_nz(res2, &mut cc2[c]);
                        x2 = x1;
                        x1 = v;
                    }
                    o += 4;
                }
                for c in 0..axis_len {
                    cc0[c][0] += nz_col[0][c];
                    cc0[c][1] -= nz_col[0][c];
                    cc1[c][0] += nz_col[1][c];
                    cc1[c][1] -= nz_col[1][c];
                    cc2[c][0] += nz_col[2][c];
                    cc2[c][1] -= nz_col[2][c];
                }
            } else {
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
                                nz_col[ci][c] += push_depths_i32_4_nz(res, &mut col_counts[ci][c]);
                            }
                        }
                        x2 = x1;
                        x1 = v;
                    }
                    o += 4;
                }
                for ci in 0..nc {
                    for c in 1..axis_len {
                        col_counts[ci][c][0] += nz_col[ci][c];
                        col_counts[ci][c][1] -= nz_col[ci][c];
                    }
                }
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
                let run_start = o;
                while o < outer && all_true(&layer.valid[o * axis_len..(o + 1) * axis_len]) {
                    o += 1;
                }
                if o > run_start {
                    push_rows_valid_fast(&layer.vals, run_start, o, &mut col_counts);
                }
                if o < outer {
                    let base = o * axis_len;
                    if !all_false(&layer.valid[base..base + axis_len]) {
                        push_row_masked(&layer.vals, &layer.valid, base, &mut col_counts);
                    }
                    o += 1;
                }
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
            let mut nz_col = [[0u64; MAX_CHANNEL_SLICES]; 2];
            if nc == 1 {
                let gs0 = gain_cands[0];
                let cc0 = &mut col_counts[0];
                while o + 4 <= o_end {
                    let r0 = &vals[o * axis_len..(o + 1) * axis_len];
                    let r1 = &vals[(o + 1) * axis_len..(o + 2) * axis_len];
                    let r2 = &vals[(o + 2) * axis_len..(o + 3) * axis_len];
                    let r3 = &vals[(o + 3) * axis_len..(o + 4) * axis_len];
                    let mut prev = [r0[0] as i32, r1[0] as i32, r2[0] as i32, r3[0] as i32];
                    let mut v0 = [0i32; 4];
                    for l in 0..4 {
                        v0[l] = (prev[l] << sh32) >> sh32;
                    }
                    nz_col[0][0] += push_depths_i32_4_nz(v0, &mut cc0[0]);
                    for c in 1..axis_len {
                        let cur = [r0[c] as i32, r1[c] as i32, r2[c] as i32, r3[c] as i32];
                        let g = gs0[c - 1];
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
                        nz_col[0][c] += push_depths_i32_4_nz(res, &mut cc0[c]);
                        prev = cur;
                    }
                    o += 4;
                }
                for c in 0..axis_len {
                    cc0[c][0] += nz_col[0][c];
                    cc0[c][1] -= nz_col[0][c];
                }
            } else {
                let gs0 = gain_cands[0];
                let gs1 = gain_cands[1];
                let (h0, h1) = col_counts.split_at_mut(1);
                let cc0 = &mut h0[0];
                let cc1 = &mut h1[0];
                while o + 4 <= o_end {
                    let r0 = &vals[o * axis_len..(o + 1) * axis_len];
                    let r1 = &vals[(o + 1) * axis_len..(o + 2) * axis_len];
                    let r2 = &vals[(o + 2) * axis_len..(o + 3) * axis_len];
                    let r3 = &vals[(o + 3) * axis_len..(o + 4) * axis_len];
                    let mut prev = [r0[0] as i32, r1[0] as i32, r2[0] as i32, r3[0] as i32];
                    {
                        let mut v0 = [0i32; 4];
                        for l in 0..4 {
                            v0[l] = (prev[l] << sh32) >> sh32;
                        }
                        let mut z = [0u32; 4];
                        let mut nz = 0u32;
                        for l in 0..4 {
                            z[l] = (((v0[l] << 1) ^ (v0[l] >> 31)) as u32) | 1u32;
                            nz += (v0[l] == 0) as u32;
                        }
                        for l in 0..4 {
                            let idx = z[l].ilog2() as usize + 1;
                            cc0[0][idx] += 1;
                            cc1[0][idx] += 1;
                        }
                        nz_col[0][0] += nz as u64;
                        nz_col[1][0] += nz as u64;
                    }
                    for c in 1..axis_len {
                        let cur = [r0[c] as i32, r1[c] as i32, r2[c] as i32, r3[c] as i32];
                        let g0 = gs0[c - 1];
                        let g1 = gs1[c - 1];
                        let mut res0 = [0i32; 4];
                        let mut res1 = [0i32; 4];
                        if g0 != 0 {
                            for l in 0..4 {
                                let pred =
                                    (g0.wrapping_mul(prev[l]).wrapping_add(8) >> 4).clamp(lo32, hi32);
                                res0[l] = (cur[l].wrapping_sub(pred) << sh32) >> sh32;
                            }
                        } else {
                            for l in 0..4 {
                                res0[l] = (cur[l] << sh32) >> sh32;
                            }
                        }
                        if g1 != 0 {
                            for l in 0..4 {
                                let pred =
                                    (g1.wrapping_mul(prev[l]).wrapping_add(8) >> 4).clamp(lo32, hi32);
                                res1[l] = (cur[l].wrapping_sub(pred) << sh32) >> sh32;
                            }
                        } else {
                            for l in 0..4 {
                                res1[l] = (cur[l] << sh32) >> sh32;
                            }
                        }
                        nz_col[0][c] += push_depths_i32_4_nz(res0, &mut cc0[c]);
                        nz_col[1][c] += push_depths_i32_4_nz(res1, &mut cc1[c]);
                        prev = cur;
                    }
                    o += 4;
                }
                for c in 0..axis_len {
                    cc0[c][0] += nz_col[0][c];
                    cc0[c][1] -= nz_col[0][c];
                    cc1[c][0] += nz_col[1][c];
                    cc1[c][1] -= nz_col[1][c];
                }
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
            let mut nz_col = [[0u64; MAX_CHANNEL_SLICES]; 2];
            while o + 4 <= o_end {
                let r0 = &vals[o * axis_len..(o + 1) * axis_len];
                let r1 = &vals[(o + 1) * axis_len..(o + 2) * axis_len];
                let r2 = &vals[(o + 2) * axis_len..(o + 3) * axis_len];
                let r3 = &vals[(o + 3) * axis_len..(o + 4) * axis_len];
                let mut prev = [r0[0], r1[0], r2[0], r3[0]];
                {
                    let mut v0 = [0i64; 4];
                    for l in 0..4 {
                        v0[l] = (prev[l] << sh64) >> sh64;
                    }
                    for ci in 0..nc {
                        nz_col[ci][0] += push_depths_i64_4_nz(v0, &mut col_counts[ci][0]);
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
                        nz_col[ci][c] += push_depths_i64_4_nz(res, &mut col_counts[ci][c]);
                    }
                    prev = cur;
                }
                o += 4;
            }
            for ci in 0..nc {
                for c in 0..axis_len {
                    col_counts[ci][c][0] += nz_col[ci][c];
                    col_counts[ci][c][1] -= nz_col[ci][c];
                }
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
                let run_start = o;
                while o < outer && all_true(&layer.valid[o * axis_len..(o + 1) * axis_len]) {
                    o += 1;
                }
                if o > run_start {
                    push_rows_valid_fast(&layer.vals, run_start, o, &mut col_counts);
                }
                if o < outer {
                    let base = o * axis_len;
                    if !all_false(&layer.valid[base..base + axis_len]) {
                        push_row_masked(&layer.vals, &layer.valid, base, &mut col_counts);
                    }
                    o += 1;
                }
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
        let mut coefs = if c_rob != c_ols {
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
        if axis_len == 2 && !coefs.is_zero() {
            let z = Ar2Coefs::default();
            let z_costs =
                eval_ar2_layers_bits_multi(diff_layers, eff_shape, p, &[coefs, z], eff_width);
            if z_costs[1] <= z_costs[0] + 2 {
                coefs = z;
            }
        }
        if coefs.is_zero() {
            BodyPass::Identity
        } else {
            BodyPass::Homogeneous(coefs)
        }
    } else {
        let (c_ols, c_rob, gains_ols, gains_rob) =
            fit_trailing_ar2_and_channel_gains(diff_layers, axis_len, eff_width);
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
        let any_gain_ols = gains_ols.iter().any(|&g| g != 0);
        let any_gain_rob = gains_rob.iter().any(|&g| g != 0);

        if !any_gain_ols && !any_gain_rob {
            // All-zero `BodyPass::Channel` produces identical residuals to `Identity` with strictly
            // more header bits (`1 + (axis_len - 1)` vs `1 + 1` when `axis_len >= 2`), so it can
            // never beat `Identity`. Only evaluate homogeneous candidates if any is non-zero.
            if n_h == 1 && h_cands[0].is_zero() {
                BodyPass::Identity
            } else {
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
                if coefs_h.is_zero() {
                    BodyPass::Identity
                } else {
                    BodyPass::Homogeneous(coefs_h)
                }
            }
        } else {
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

            let (gains, cost_c) = if gains_rob != gains_ols {
                if !any_gain_ols {
                    let g_costs = eval_channel_layers_bits_multi(
                        diff_layers,
                        eff_shape,
                        axis_len,
                        &[&gains_rob],
                        eff_width,
                        enable_slice_k,
                    );
                    (gains_rob, g_costs[0])
                } else if !any_gain_rob {
                    let g_costs = eval_channel_layers_bits_multi(
                        diff_layers,
                        eff_shape,
                        axis_len,
                        &[&gains_ols],
                        eff_width,
                        enable_slice_k,
                    );
                    (gains_ols, g_costs[0])
                } else {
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
        let (c_delta, bits_d_total) = if axis_len == 3 {
            let z = Ar2Coefs::default();
            let mut d_cands = [z; 3];
            let mut n_d = 1usize;
            if !c_ols.is_zero() {
                d_cands[n_d] = c_ols;
                n_d += 1;
            }
            if !c_rob.is_zero() && c_rob != c_ols && n_d < 3 {
                d_cands[n_d] = c_rob;
                n_d += 1;
            }
            if c_d2 != c_ols && c_d2 != c_rob && n_d < 3 {
                d_cands[n_d] = c_d2;
                n_d += 1;
            }
            let d_costs =
                eval_peel_delta_bits_multi(u, axis_len, tail_len, &d_cands[..n_d], eff_width);
            let mut best_c = d_cands[0];
            let mut best_b = d_costs[0];
            let mut di = 1;
            while di < n_d {
                if d_costs[di] + 2 < best_b {
                    best_c = d_cands[di];
                    best_b = d_costs[di];
                }
                di += 1;
            }
            (best_c, best_b)
        } else {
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
            let d_costs =
                eval_peel_delta_bits_multi(u, axis_len, tail_len, &d_cands[..n_d], eff_width);
            let mut best_c = d_cands[0];
            let mut best_b = d_costs[0];
            let mut di = 1;
            while di < n_d {
                if d_costs[di] < best_b {
                    best_c = d_cands[di];
                    best_b = d_costs[di];
                }
                di += 1;
            }
            (best_c, best_b)
        };

        let anchor_est = estimate_peel_anchor_bits(u, eff_shape, p, axis_len, tail_len, eff_width);
        let cost_delta = bits_d_total + anchor_est;

        let u_slice = core::slice::from_ref(u);
        let (c_nd_ols, c_nd_rob) = fit_body_ar2_pair(u_slice, eff_shape, p, eff_width);
        let (mut c_nodelta, mut cost_nodelta) = if c_nd_rob != c_nd_ols {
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
        if axis_len == 2 && !c_nodelta.is_zero() {
            let z = Ar2Coefs::default();
            let z_cost = eval_ar2_layers_bits_multi(u_slice, eff_shape, p, &[z], eff_width)[0];
            if z_cost <= cost_nodelta + 2 {
                c_nodelta = z;
                cost_nodelta = z_cost;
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
        let mask_bits = crate::mask::estimate_mask_bits(&nz_mask, layer_shape);
        let sparse_bits = 2u64 + mask_bits + k_hdr_bits as u64 + nz_body_bits;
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

/// Fit `fit_undiff_delta_ar2` directly along axis `rem_axis_idx` (`axis_len`, `inner`, `outer`)
/// without physically transposing `u_vals` / `u_valid`, preserving exact IEEE-754 pair order.
fn fit_undiff_delta_ar2_strided(
    u_vals: &[i64],
    u_valid: &[bool],
    axis_len: usize,
    inner: usize,
    outer: usize,
    eff_width: u32,
) -> Ar2Coefs {
    let tail_len = outer * inner;
    if tail_len == 0 {
        return Ar2Coefs::default();
    }
    let block = axis_len * inner;
    if axis_len == 3 && axis_len * tail_len >= 12 {
        let mut g1 = Ar1Gram::new();
        if all_true(u_valid) {
            for o in 0..outer {
                g1.push_delta_len3_block_all_valid(
                    &u_vals[o * block..(o + 1) * block],
                    inner,
                    eff_width,
                );
            }
        } else {
            for o in 0..outer {
                g1.push_delta_masked_block(u_vals, u_valid, o * block, 3, inner, eff_width);
            }
        }
        return g1.solve(true);
    }
    if axis_len < 4 || axis_len * tail_len < 16 {
        return Ar2Coefs::default();
    }
    let mut gram = Ar2Gram::new();
    if all_true(u_valid) {
        for o in 0..outer {
            gram.push_delta_block_all_valid(
                &u_vals[o * block..(o + 1) * block],
                axis_len,
                inner,
                eff_width,
            );
        }
    } else {
        for o in 0..outer {
            gram.push_delta_masked_block(
                u_vals,
                u_valid,
                o * block,
                axis_len,
                inner,
                eff_width,
                true,
            );
        }
    }
    gram.solve()
}

/// Stream delta-AR(2) residual bit-depths of one all-valid `axis_len x inner` block into `counts`
/// without allocating `Layer` vectors.
fn push_peel_delta_block_valid_counts_single(
    bvals: &[i64],
    axis_len: usize,
    inner: usize,
    coefs: Ar2Coefs,
    eff_width: u32,
    counts: &mut [u64; 65],
) {
    if axis_len < 2 || inner == 0 {
        return;
    }
    if eff_width <= 25 {
        let sh32 = 32 - eff_width;
        let half32 = 1i32 << (eff_width - 1);
        let lo32 = -half32;
        let hi32 = half32 - 1;
        let c1 = coefs.c1;
        let c2 = coefs.c2;
        let is_d2 = c1 == COEF_DIVISOR && c2 == 0;
        let mut nz = 0u64;
        if inner == 1 {
            let d1_init = ((bvals[1] as i32).wrapping_sub(bvals[0] as i32) << sh32) >> sh32;
            counts[signed_depth_i32(d1_init)] += 1;
            if axis_len >= 3 {
                let d0 = ((bvals[2] as i32).wrapping_sub(bvals[1] as i32) << sh32) >> sh32;
                let pd = if is_d2 {
                    d1_init
                } else {
                    (c1.wrapping_mul(d1_init).wrapping_add(8) >> 4).clamp(lo32, hi32)
                };
                counts[signed_depth_i32((d0.wrapping_sub(pd) << sh32) >> sh32)] += 1;
            }
            if axis_len >= 4 {
                let n = axis_len - 3;
                let n8 = n & !7;
                for (((a3, a2), a1), a0) in bvals[..n8]
                    .chunks_exact(8)
                    .zip(bvals[1..1 + n8].chunks_exact(8))
                    .zip(bvals[2..2 + n8].chunks_exact(8))
                    .zip(bvals[3..3 + n8].chunks_exact(8))
                {
                    let mut r = [0i32; 8];
                    for l in 0..8 {
                        let d2 = ((a2[l] as i32).wrapping_sub(a3[l] as i32) << sh32) >> sh32;
                        let d1 = ((a1[l] as i32).wrapping_sub(a2[l] as i32) << sh32) >> sh32;
                        let d0 = (a0[l] as i32).wrapping_sub(a1[l] as i32);
                        let pd = if is_d2 {
                            d1
                        } else {
                            (c1.wrapping_mul(d1).wrapping_add(c2.wrapping_mul(d2)).wrapping_add(8) >> 4)
                                .clamp(lo32, hi32)
                        };
                        r[l] = (d0.wrapping_sub(pd) << sh32) >> sh32;
                    }
                    nz += push_depths_i32_8_nz(r, counts);
                }
                for t in n8..n {
                    let d2 = ((bvals[t + 1] as i32).wrapping_sub(bvals[t] as i32) << sh32) >> sh32;
                    let d1 = ((bvals[t + 2] as i32).wrapping_sub(bvals[t + 1] as i32) << sh32) >> sh32;
                    let d0 = (bvals[t + 3] as i32).wrapping_sub(bvals[t + 2] as i32);
                    let pd = if is_d2 {
                        d1
                    } else {
                        (c1.wrapping_mul(d1).wrapping_add(c2.wrapping_mul(d2)).wrapping_add(8) >> 4)
                            .clamp(lo32, hi32)
                    };
                    counts[signed_depth_i32((d0.wrapping_sub(pd) << sh32) >> sh32)] += 1;
                }
            }
            counts[0] += nz;
            counts[1] -= nz;
            return;
        }
        let n8 = inner & !7;
        let r0 = &bvals[0..inner];
        let r1 = &bvals[inner..2 * inner];
        for (a1, a0) in r1[..n8].chunks_exact(8).zip(r0[..n8].chunks_exact(8)) {
            let mut r = [0i32; 8];
            for l in 0..8 {
                r[l] = ((a1[l] as i32).wrapping_sub(a0[l] as i32) << sh32) >> sh32;
            }
            nz += push_depths_i32_8_nz(r, counts);
        }
        for i in n8..inner {
            let r = ((r1[i] as i32).wrapping_sub(r0[i] as i32) << sh32) >> sh32;
            counts[signed_depth_i32(r)] += 1;
        }
        if axis_len >= 3 {
            let r2 = &bvals[2 * inner..3 * inner];
            for ((a2, a1), a0) in r2[..n8]
                .chunks_exact(8)
                .zip(r1[..n8].chunks_exact(8))
                .zip(r0[..n8].chunks_exact(8))
            {
                let mut r = [0i32; 8];
                for l in 0..8 {
                    let d1 = ((a1[l] as i32).wrapping_sub(a0[l] as i32) << sh32) >> sh32;
                    let d0 = (a2[l] as i32).wrapping_sub(a1[l] as i32);
                    let pd = if is_d2 {
                        d1
                    } else {
                        (c1.wrapping_mul(d1).wrapping_add(8) >> 4).clamp(lo32, hi32)
                    };
                    r[l] = (d0.wrapping_sub(pd) << sh32) >> sh32;
                }
                nz += push_depths_i32_8_nz(r, counts);
            }
            for i in n8..inner {
                let d1 = ((r1[i] as i32).wrapping_sub(r0[i] as i32) << sh32) >> sh32;
                let d0 = (r2[i] as i32).wrapping_sub(r1[i] as i32);
                let pd = if is_d2 {
                    d1
                } else {
                    (c1.wrapping_mul(d1).wrapping_add(8) >> 4).clamp(lo32, hi32)
                };
                counts[signed_depth_i32((d0.wrapping_sub(pd) << sh32) >> sh32)] += 1;
            }
        }
        for t in 3..axis_len {
            let rm3 = &bvals[(t - 3) * inner..(t - 2) * inner];
            let rm2 = &bvals[(t - 2) * inner..(t - 1) * inner];
            let rm1 = &bvals[(t - 1) * inner..t * inner];
            let rt = &bvals[t * inner..(t + 1) * inner];
            for (((a3, a2), a1), a0) in rm3[..n8]
                .chunks_exact(8)
                .zip(rm2[..n8].chunks_exact(8))
                .zip(rm1[..n8].chunks_exact(8))
                .zip(rt[..n8].chunks_exact(8))
            {
                let mut r = [0i32; 8];
                for l in 0..8 {
                    let d2 = ((a2[l] as i32).wrapping_sub(a3[l] as i32) << sh32) >> sh32;
                    let d1 = ((a1[l] as i32).wrapping_sub(a2[l] as i32) << sh32) >> sh32;
                    let d0 = (a0[l] as i32).wrapping_sub(a1[l] as i32);
                    let pd = if is_d2 {
                        d1
                    } else {
                        (c1.wrapping_mul(d1).wrapping_add(c2.wrapping_mul(d2)).wrapping_add(8) >> 4)
                            .clamp(lo32, hi32)
                    };
                    r[l] = (d0.wrapping_sub(pd) << sh32) >> sh32;
                }
                nz += push_depths_i32_8_nz(r, counts);
            }
            for i in n8..inner {
                let d2 = ((rm2[i] as i32).wrapping_sub(rm3[i] as i32) << sh32) >> sh32;
                let d1 = ((rm1[i] as i32).wrapping_sub(rm2[i] as i32) << sh32) >> sh32;
                let d0 = (rt[i] as i32).wrapping_sub(rm1[i] as i32);
                let pd = if is_d2 {
                    d1
                } else {
                    (c1.wrapping_mul(d1).wrapping_add(c2.wrapping_mul(d2)).wrapping_add(8) >> 4)
                        .clamp(lo32, hi32)
                };
                counts[signed_depth_i32((d0.wrapping_sub(pd) << sh32) >> sh32)] += 1;
            }
        }
        counts[0] += nz;
        counts[1] -= nz;
    } else {
        for i in 0..inner {
            let mut st = crate::predictor::DeltaAr2State::new(bvals[i], coefs, eff_width);
            for t in 1..axis_len {
                let sv = crate::subexp::sign_extend(bvals[t * inner + i] as u64, eff_width);
                let r = st.encode_valid(sv);
                counts[signed_bit_depth(r).min(eff_width) as usize] += 1;
            }
        }
    }
}

/// Zero-allocation, zero-transpose bit-cost evaluator matching `greedy_step_pass.2` exactly.
fn greedy_step_score_only(
    undiff: &Option<(Vec<i64>, Vec<bool>, Vec<usize>)>,
    diff_layers: &[(Vec<i64>, Vec<bool>, Vec<usize>)],
    chosen_so_far: usize,
    rem_axis_idx: usize,
    eff_width: u32,
) -> u64 {
    let mut est_bits = 0u64;
    let ew_u = eff_width as usize;
    let axis_in_diff = chosen_so_far + rem_axis_idx;

    if !diff_layers.is_empty() {
        let mut gram = Ar2Gram::new();
        let mut g1 = Ar1Gram::new();
        for (vals, valid, shape) in diff_layers {
            let axis_len = shape[axis_in_diff];
            if axis_len < 2 {
                continue;
            }
            let inner = shape_product(&shape[axis_in_diff + 1..]);
            let block = axis_len * inner;
            let outer = vals.len() / block;
            if axis_len == 2 {
                if let Some(k0) = valid_true_suffix_start(valid) {
                    let mut o = k0 / block;
                    if k0 % block != 0 && o < outer {
                        g1.push_masked_block(vals, valid, o * block, 2, inner);
                        o += 1;
                    }
                    while o < outer {
                        g1.push_len2_block_all_valid(vals, o * block, inner);
                        o += 1;
                    }
                } else {
                    for o in 0..outer {
                        let base = o * block;
                        let bvalid = &valid[base..base + block];
                        if all_true(bvalid) {
                            g1.push_len2_block_all_valid(vals, base, inner);
                        } else if !all_false(bvalid) {
                            g1.push_masked_block(vals, valid, base, 2, inner);
                        }
                    }
                }
                continue;
            }
            if let Some(k0) = valid_true_suffix_start(valid) {
                let mut o = k0 / block;
                if k0 % block != 0 && o < outer {
                    gram.push_masked_block(vals, valid, o * block, axis_len, inner, true);
                    o += 1;
                }
                if inner == 1 {
                    if o < outer {
                        gram.push_trailing_rows_all_valid(vals, o, outer, axis_len, eff_width);
                    }
                } else {
                    while o < outer {
                        gram.push_block_all_valid(vals, o * block, axis_len, inner, eff_width);
                        o += 1;
                    }
                }
            } else {
                for o in 0..outer {
                    let base = o * block;
                    let bvalid = &valid[base..base + block];
                    if all_true(bvalid) {
                        gram.push_block_all_valid(vals, base, axis_len, inner, eff_width);
                    } else if !all_false(bvalid) {
                        gram.push_masked_block(vals, valid, base, axis_len, inner, true);
                    }
                }
            }
        }
        let coefs = if gram.count() >= 2 {
            gram.solve()
        } else {
            g1.solve(false)
        };
        est_bits += coef_bit_cost(coefs);
        let cands = [coefs];
        let mut base_counts = [0u64; 65];
        let mut counts = [[0u64; 65]; 1];
        for (vals, valid, shape) in diff_layers {
            let axis_len = shape[axis_in_diff];
            if axis_len < 2 || coefs.is_zero() {
                let (cnt, nv) = layer_counts(vals, valid, eff_width);
                if nv > 0 {
                    est_bits += best_signed_subexp_k(&cnt, eff_width, 0).1;
                }
            } else {
                let inner = shape_product(&shape[axis_in_diff + 1..]);
                let block = axis_len * inner;
                let outer = vals.len() / block;
                base_counts[..=ew_u].fill(0);
                counts[0][..=ew_u].fill(0);
                if let Some(k0) = valid_true_suffix_start(valid) {
                    let mut o = k0 / block;
                    if k0 % block != 0 && o < outer {
                        push_ar2_block_masked_counts(
                            vals,
                            valid,
                            o * block,
                            axis_len,
                            inner,
                            coefs,
                            eff_width,
                            &mut counts[0],
                        );
                        o += 1;
                    }
                    if o < outer {
                        push_ar2_blocks_all_valid_counts_multi(
                            vals,
                            o,
                            outer,
                            axis_len,
                            inner,
                            &cands,
                            eff_width,
                            &mut base_counts,
                            &mut counts,
                        );
                    }
                } else {
                    let mut o = 0;
                    while o < outer {
                        let run_start = o;
                        while o < outer && all_true(&valid[o * block..(o + 1) * block]) {
                            o += 1;
                        }
                        if o > run_start {
                            push_ar2_blocks_all_valid_counts_multi(
                                vals,
                                run_start,
                                o,
                                axis_len,
                                inner,
                                &cands,
                                eff_width,
                                &mut base_counts,
                                &mut counts,
                            );
                        }
                        if o < outer {
                            let base = o * block;
                            if !all_false(&valid[base..base + block]) {
                                push_ar2_block_masked_counts(
                                    vals,
                                    valid,
                                    base,
                                    axis_len,
                                    inner,
                                    coefs,
                                    eff_width,
                                    &mut counts[0],
                                );
                            }
                            o += 1;
                        }
                    }
                }
                let mut nv = 0u64;
                for d in 0..=ew_u {
                    counts[0][d] += base_counts[d];
                    nv += counts[0][d];
                }
                if nv > 0 {
                    est_bits += best_signed_subexp_k(&counts[0], eff_width, 0).1;
                }
            }
        }
    }

    if let Some((u_vals, u_valid, u_shape)) = undiff {
        let axis_len = u_shape[rem_axis_idx];
        if axis_len <= 1 {
            let (cnt, nv) = layer_counts(u_vals, u_valid, eff_width);
            if nv > 0 {
                est_bits += best_signed_subexp_k(&cnt, eff_width, 0).1;
            }
        } else {
            let inner = shape_product(&u_shape[rem_axis_idx + 1..]);
            let block = axis_len * inner;
            let outer = u_vals.len() / block;
            let coefs = fit_undiff_delta_ar2_strided(
                u_vals, u_valid, axis_len, inner, outer, eff_width,
            );
            est_bits += coef_bit_cost(coefs);
            let mut anchor_counts = [0u64; 65];
            let mut body_counts = [0u64; 65];
            let mut n_anchor = 0usize;
            let mut n_body = 0usize;
            if all_true(u_valid) {
                for o in 0..outer {
                    let base = o * block;
                    for &v in &u_vals[base..base + inner] {
                        anchor_counts[signed_bit_depth(v).min(eff_width) as usize] += 1;
                    }
                    push_peel_delta_block_valid_counts_single(
                        &u_vals[base..base + block],
                        axis_len,
                        inner,
                        coefs,
                        eff_width,
                        &mut body_counts,
                    );
                }
                n_anchor = outer * inner;
                n_body = outer * (axis_len - 1) * inner;
            } else {
                for o in 0..outer {
                    let base = o * block;
                    for i in 0..inner {
                        let mut t0 = 0usize;
                        while t0 < axis_len && !u_valid[base + t0 * inner + i] {
                            t0 += 1;
                        }
                        if t0 < axis_len {
                            let anchor = u_vals[base + t0 * inner + i];
                            anchor_counts[signed_bit_depth(anchor).min(eff_width) as usize] += 1;
                            n_anchor += 1;
                            let mut st =
                                crate::predictor::DeltaAr2State::new(anchor, coefs, eff_width);
                            for t in (t0 + 1)..axis_len {
                                let idx = base + t * inner + i;
                                if u_valid[idx] {
                                    let sv =
                                        crate::subexp::sign_extend(u_vals[idx] as u64, eff_width);
                                    let r = st.encode_valid(sv);
                                    body_counts[signed_bit_depth(r).min(eff_width) as usize] += 1;
                                    n_body += 1;
                                } else {
                                    st.on_nodata();
                                }
                            }
                        }
                    }
                }
            }
            if n_body > 0 {
                est_bits += best_signed_subexp_k(&body_counts, eff_width, 0).1;
            }
            if n_anchor > 0 {
                est_bits += best_signed_subexp_k(&anchor_counts, eff_width, 0).1;
            }
        }
    }

    est_bits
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
        let mut g1 = Ar1Gram::new();
        for (vals, valid, shape) in diff_layers {
            let axis_len = shape[axis_in_diff];
            if axis_len < 2 {
                continue;
            }
            let inner = shape_product(&shape[axis_in_diff + 1..]);
            let block = axis_len * inner;
            let outer = vals.len() / block;
            if axis_len == 2 {
                if let Some(k0) = valid_true_suffix_start(valid) {
                    let mut o = k0 / block;
                    if k0 % block != 0 && o < outer {
                        g1.push_masked_block(vals, valid, o * block, 2, inner);
                        o += 1;
                    }
                    while o < outer {
                        g1.push_len2_block_all_valid(vals, o * block, inner);
                        o += 1;
                    }
                } else {
                    for o in 0..outer {
                        let base = o * block;
                        let bvalid = &valid[base..base + block];
                        if all_true(bvalid) {
                            g1.push_len2_block_all_valid(vals, base, inner);
                        } else if !all_false(bvalid) {
                            g1.push_masked_block(vals, valid, base, 2, inner);
                        }
                    }
                }
                continue;
            }
            if let Some(k0) = valid_true_suffix_start(valid) {
                let mut o = k0 / block;
                if k0 % block != 0 && o < outer {
                    gram.push_masked_block(vals, valid, o * block, axis_len, inner, true);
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
                        gram.push_masked_block(vals, valid, base, axis_len, inner, true);
                    }
                }
            }
        }
        let coefs = if gram.count() >= 2 {
            gram.solve()
        } else {
            g1.solve(false)
        };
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

/// Produce the final 2–3 candidate `DimPlan`s from `GreedyForward` without running
/// `eval_plans_bytes_batch`, scoring intermediate axes in-place without transposing rejected axes
/// and skipping `states` materialization on the penultimate step (`remaining.len() == 3`).
fn select_order_greedy_forward_candidates(
    mapped_samples: &[(Vec<i64>, Vec<bool>, Vec<usize>, u32)],
    ndim: usize,
) -> Vec<DimPlan> {
    if ndim <= 1 || mapped_samples.is_empty() {
        return vec![DimPlan::identity(ndim)];
    }
    if ndim == 2 {
        return vec![
            DimPlan {
                perm: vec![0, 1],
                groups: vec![1, 1],
            },
            DimPlan {
                perm: vec![1, 0],
                groups: vec![1, 1],
            },
        ];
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
            let mut cand_plans = vec![plan1, plan2];
            let corr_samples: Vec<(Vec<i64>, Vec<bool>, Vec<usize>)> = mapped_samples
                .iter()
                .map(|(v, m, s, _)| (v.clone(), m.clone(), s.clone()))
                .collect();
            let corr_plan = select_order_greedy_corr(&corr_samples, ndim);
            if corr_plan.perm != cand_plans[0].perm && corr_plan.perm != cand_plans[1].perm {
                cand_plans.push(corr_plan);
            }
            return cand_plans;
        }

        let mut best_ci = 0usize;
        let mut best_cost = u64::MAX;
        for ci in 0..remaining.len() {
            let mut total_cost = 0u64;
            for (u, diffs, w) in &states {
                let cost = greedy_step_score_only(u, diffs, step, ci, *w);
                total_cost = total_cost.saturating_add(cost);
            }
            if total_cost < best_cost {
                best_cost = total_cost;
                best_ci = ci;
            }
        }

        // Only advance `states` when at least one more greedy scoring step follows (`remaining.len() > 3`)!
        if remaining.len() > 3 {
            let mut next_states = Vec::with_capacity(states.len());
            for (u, diffs, w) in &states {
                let (nu, nd, _) = greedy_step_pass(u, diffs, step, best_ci, *w);
                next_states.push((nu, nd, *w));
            }
            states = next_states;
        }
        chosen.push(remaining.remove(best_ci));
    }

    vec![DimPlan {
        perm: chosen,
        groups: vec![1; ndim],
    }]
}

fn pick_best_plan_by_bytes(
    cand_plans: Vec<DimPlan>,
    raw_samples: &[(Vec<u64>, Vec<usize>)],
    ndim: usize,
    dtype: Dtype,
    config: &EncodeConfig,
) -> DimPlan {
    if cand_plans.is_empty() {
        return DimPlan::identity(ndim);
    }
    if cand_plans.len() == 1 || raw_samples.is_empty() {
        return cand_plans.into_iter().next().unwrap();
    }
    let bytes = eval_plans_bytes_batch(&cand_plans, raw_samples, dtype, config);
    let mut best_idx = 0usize;
    let mut best_bytes = usize::MAX;
    for (pi, &b) in bytes.iter().enumerate() {
        if b < best_bytes {
            best_bytes = b;
            best_idx = pi;
        }
    }
    cand_plans
        .into_iter()
        .nth(best_idx)
        .unwrap_or_else(|| DimPlan::identity(ndim))
}

fn select_order_greedy_forward(
    raw_samples: &[(Vec<u64>, Vec<usize>)],
    mapped_samples: &[(Vec<i64>, Vec<bool>, Vec<usize>, u32)],
    ndim: usize,
    dtype: Dtype,
    config: &EncodeConfig,
) -> DimPlan {
    if ndim <= 1 || raw_samples.is_empty() {
        return DimPlan::identity(ndim);
    }
    let cand_plans = select_order_greedy_forward_candidates(mapped_samples, ndim);
    pick_best_plan_by_bytes(cand_plans, raw_samples, ndim, dtype, config)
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
    pick_best_plan_by_bytes(perms, raw_samples, ndim, dtype, config)
}

/// Untrusted heuristic subchunk-shape proposer (clamped inside verified `encode_array_lossless`).
pub(crate) fn choose_subchunk_shape_outside(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    target_elems: usize,
    corr_aware: bool,
    max_subchunk_shape: &Option<Vec<usize>>,
) -> Vec<usize> {
    let max_sc = max_subchunk_shape.as_deref();
    if corr_aware {
        compute_subchunk_shape_corr_aware_with_tolerance(
            data,
            dtype,
            shape,
            nodata,
            target_elems,
            Tolerance::Lossless,
            max_sc,
        )
    } else {
        compute_subchunk_shape_capped(shape, target_elems, max_sc)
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

/// Untrusted heuristic axis-order proposer returning either a resolved single `DimPlan`
/// (`resolve_now == true`) or `(candidate_plans, sample_tile_indices)` (`resolve_now == false`)
/// so verified `encode_array_lossless` can evaluate candidate plans via `encode_tile_lossless_at`
/// and reuse the winning plan's encoded sample sub-chunks without encoding them a second time.
pub(crate) fn choose_order_candidates_outside(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    sc_shape: &[usize],
    nodata: NodataValue,
    config: &EncodeConfig,
    resolve_now: bool,
) -> (Vec<DimPlan>, Vec<usize>) {
    let ndim = shape.len();
    if ndim <= 1 {
        return (vec![DimPlan::identity(ndim)], Vec::new());
    }
    let full_strides = compute_strides(shape);
    let Ok(grid) = SubchunkGrid::new(shape, sc_shape) else {
        return (vec![DimPlan::identity(ndim)], Vec::new());
    };
    let mut cfg = config.clone();
    cfg.nodata = nodata;
    cfg.tolerance = Tolerance::Lossless;
    match &cfg.order_strategy {
        OrderStrategy::Fixed(p) => (vec![p.clone()], Vec::new()),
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
            (vec![select_order_greedy_corr(&samples, ndim)], Vec::new())
        }
        OrderStrategy::GreedyForward => {
            let idxs = select_sample_tile_indices_spread(
                grid.total_tiles(),
                cfg.order_sample_subchunks,
            );
            if ndim == 2 {
                // In 2D, `GreedyForward` immediately compares `(0, 1)` vs `(1, 0)` without reading
                // `mapped_samples` — skip `map_subchunk_values` completely!
                let cand_plans = vec![
                    DimPlan {
                        perm: vec![0, 1],
                        groups: vec![1, 1],
                    },
                    DimPlan {
                        perm: vec![1, 0],
                        groups: vec![1, 1],
                    },
                ];
                if !resolve_now {
                    let mut valid_idxs = Vec::with_capacity(idxs.len());
                    for idx in idxs {
                        let (origin, clipped) = grid.tile_at(idx);
                        let raw = extract_subchunk_raw(
                            data, dtype, shape, &full_strides, &origin, &clipped,
                        );
                        if raw.iter().any(|&r| !cfg.nodata.is_nodata_raw(dtype, r)) {
                            valid_idxs.push(idx);
                        }
                    }
                    if valid_idxs.is_empty() {
                        return (vec![DimPlan::identity(ndim)], Vec::new());
                    }
                    return (cand_plans, valid_idxs);
                }
                let mut raw_samples = Vec::with_capacity(idxs.len());
                for idx in idxs {
                    let (origin, clipped) = grid.tile_at(idx);
                    let raw =
                        extract_subchunk_raw(data, dtype, shape, &full_strides, &origin, &clipped);
                    if raw.iter().any(|&r| !cfg.nodata.is_nodata_raw(dtype, r)) {
                        raw_samples.push((raw, clipped));
                    }
                }
                let best = pick_best_plan_by_bytes(cand_plans, &raw_samples, ndim, dtype, &cfg);
                return (vec![best], Vec::new());
            }

            let mut valid_idxs = Vec::with_capacity(idxs.len());
            let mut raw_samples = Vec::with_capacity(if resolve_now { idxs.len() } else { 0 });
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
                    valid_idxs.push(idx);
                    if resolve_now {
                        raw_samples.push((raw, clipped.clone()));
                    }
                    mapped_samples.push((vals, valid, clipped, eff_w));
                }
            }
            if valid_idxs.is_empty() {
                return (vec![DimPlan::identity(ndim)], Vec::new());
            }
            let cand_plans = select_order_greedy_forward_candidates(&mapped_samples, ndim);
            if !resolve_now {
                (cand_plans, valid_idxs)
            } else {
                let best = pick_best_plan_by_bytes(cand_plans, &raw_samples, ndim, dtype, &cfg);
                (vec![best], Vec::new())
            }
        }
        OrderStrategy::Exhaustive => {
            let idxs = select_sample_tile_indices_spread(
                grid.total_tiles(),
                cfg.order_sample_subchunks,
            );
            if idxs.is_empty() {
                return (vec![DimPlan::identity(ndim)], Vec::new());
            }
            if ndim <= 6 {
                let perms = DimPlan::all_permutations(ndim);
                if !resolve_now {
                    return (perms, idxs);
                }
                let mut samples = Vec::with_capacity(idxs.len());
                for idx in idxs {
                    let (origin, clipped) = grid.tile_at(idx);
                    let raw =
                        extract_subchunk_raw(data, dtype, shape, &full_strides, &origin, &clipped);
                    samples.push((raw, clipped));
                }
                let best = pick_best_plan_by_bytes(perms, &samples, ndim, dtype, &cfg);
                (vec![best], Vec::new())
            } else {
                let mut raw_samples = Vec::with_capacity(if resolve_now { idxs.len() } else { 0 });
                let mut mapped = Vec::with_capacity(idxs.len());
                for &idx in &idxs {
                    let (origin, clipped) = grid.tile_at(idx);
                    let raw =
                        extract_subchunk_raw(data, dtype, shape, &full_strides, &origin, &clipped);
                    let (v, m, w, _, _, _, _) = map_subchunk_values(
                        &raw,
                        dtype,
                        cfg.nodata,
                        cfg.enable_decimal_float,
                        cfg.enable_sign_mag_float,
                        Tolerance::Lossless,
                    );
                    if resolve_now {
                        raw_samples.push((raw, clipped.clone()));
                    }
                    mapped.push((v, m, clipped, w));
                }
                let cand_plans = select_order_greedy_forward_candidates(&mapped, ndim);
                if !resolve_now {
                    (cand_plans, idxs)
                } else {
                    let best = pick_best_plan_by_bytes(cand_plans, &raw_samples, ndim, dtype, &cfg);
                    (vec![best], Vec::new())
                }
            }
        }
    }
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
    let (mut plans, _) =
        choose_order_candidates_outside(data, dtype, shape, sc_shape, nodata, config, true);
    if plans.is_empty() {
        DimPlan::identity(shape.len())
    } else {
        plans.swap_remove(0)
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
                Ok((encoded, stats)) => {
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
                                && crate::dither::chunk_rel_dither_integrity_spec(
                                    data@, dec_bytes, dtype, nd, shape@, stats.subchunk_shape@,
                                    keepbits, true, config.exact_special_bits, config.dither, stats.dither_chunk_key,
                                )
                            }
                            None => false,
                        }
                    })
                }
                Err(_) => true,
            },
            Tolerance::RelativeUnsignedZero { keepbits } => match res {
                Ok((encoded, stats)) => {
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
                                && crate::dither::chunk_rel_dither_integrity_spec(
                                    data@, dec_bytes, dtype, nd, shape@, stats.subchunk_shape@,
                                    keepbits, false, config.exact_special_bits, config.dither, stats.dither_chunk_key,
                                )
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
                    Ok((encoded, stats)) => {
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
                                    && crate::dither::chunk_abs_dither_integrity_spec(
                                        data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                        config.dither, config.preserve_signed_zero, stats.dither_chunk_key,
                                    )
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

fn clone_usize_slice_nd(s: &[usize]) -> (out: Vec<usize>)
    ensures
        out@ == s@,
{
    let mut out: Vec<usize> = Vec::with_capacity(s.len());
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> out@[k] == s@[k],
        decreases s@.len() - i,
    {
        out.push(s[i]);
        i += 1;
    }
    proof {
        assert(out@ =~= s@);
    }
    out
}

fn usize_slices_eq_nd(a: &[usize], b: &[usize]) -> (eq: bool)
    ensures
        eq == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            0 <= i <= a@.len(),
            a@.len() == b@.len(),
            forall|k: int| 0 <= k < i ==> a@[k] == b@[k],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

fn clone_encode_config_with(
    config: &EncodeConfig,
    nodata: NodataValue,
    subchunk_shape: Option<Vec<usize>>,
    dither: crate::dither::DitherMode,
) -> (res: EncodeConfig)
    ensures
        res.nodata == nodata,
        res.tolerance == config.tolerance,
        res.dither == dither,
        res.subchunk_shape == subchunk_shape,
        res.subchunk_target_elems == config.subchunk_target_elems,
        match (config.order_strategy, res.order_strategy) {
            (OrderStrategy::Fixed(p1), OrderStrategy::Fixed(p2)) => {
                p2.perm_spec() == p1.perm_spec()
                && p2.groups_spec() == p1.groups_spec()
                && forall|n: nat| #[trigger] p1.wf(n) ==> p2.wf(n)
            }
            (OrderStrategy::GreedyCorr, OrderStrategy::GreedyCorr) => true,
            (OrderStrategy::GreedyForward, OrderStrategy::GreedyForward) => true,
            (OrderStrategy::Exhaustive, OrderStrategy::Exhaustive) => true,
            _ => false,
        },
{
    let order_strategy = match &config.order_strategy {
        OrderStrategy::Fixed(p) => OrderStrategy::Fixed(p.clone_verified()),
        OrderStrategy::GreedyCorr => OrderStrategy::GreedyCorr,
        OrderStrategy::GreedyForward => OrderStrategy::GreedyForward,
        OrderStrategy::Exhaustive => OrderStrategy::Exhaustive,
    };
    let max_subchunk_shape = match &config.max_subchunk_shape {
        None => None,
        Some(ms) => {
            let n = ms.len();
            let mut out: Vec<usize> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    n == ms@.len(),
                    out@.len() == i,
                    forall|k: int| #![trigger out@[k]] 0 <= k < i ==> out@[k] == ms@[k],
                decreases n - i,
            {
                out.push(ms[i]);
                i += 1;
            }
            proof { assert(out@ =~= ms@); }
            Some(out)
        }
    };
    EncodeConfig {
        nodata,
        order_strategy,
        subchunk_shape,
        max_subchunk_shape,
        subchunk_target_elems: config.subchunk_target_elems,
        order_sample_subchunks: config.order_sample_subchunks,
        tolerance: config.tolerance,
        enable_decimal_float: config.enable_decimal_float,
        enable_sign_mag_float: config.enable_sign_mag_float,
        enable_corr_aware_subchunk: config.enable_corr_aware_subchunk,
        enable_rice: config.enable_rice,
        enable_slice_k: config.enable_slice_k,
        enable_sparse_bg: config.enable_sparse_bg,
        dither,
        preserve_signed_zero: config.preserve_signed_zero,
        preserve_zero_in_lossy: config.preserve_zero_in_lossy,
        exact_special_bits: config.exact_special_bits,
        num_threads: config.num_threads,
    }
}

/// Encode an ND C-contiguous little-endian array into `LPCodec1` using an explicit per-subchunk
/// [`crate::dither::SubchunkDither`] replay plan (matching the sub-chunk grid of `config`).
pub fn encode_array_with_subchunk_dither(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    subchunk_dither: &[crate::dither::SubchunkDither],
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        match config.tolerance {
            Tolerance::Lossless => match res {
                Ok((encoded, _stats)) => {
                    let num_elems_nat = crate::dtype::shape_prod_spec(shape@, shape@.len() as int);
                    num_elems_nat <= usize::MAX as nat
                    && crate::decoder::spec_decode_array(encoded@, num_elems_nat as usize)
                        == Some((dtype, shape@, data@))
                }
                Err(_) => true,
            },
            Tolerance::LosslessUnsignedZero => match res {
                Ok((encoded, _stats)) => {
                    dtype.is_float_spec()
                    && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                    && match crate::decoder::spec_decode_array(
                        encoded@,
                        crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize,
                    ) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype && d_sh == shape@ && dec_bytes.len() == data@.len()
                        }
                        None => false,
                    }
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
                                && forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                    0 <= i < num_elems as int ==> crate::quant::float_rel_elem_ok(
                                        dtype,
                                        nd,
                                        crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                                        crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw),
                                        keepbits,
                                    )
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
                                && forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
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
                                    })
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
                                    && if dtype.is_float_spec() {
                                        forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                            0 <= i < num_elems as int ==> crate::quant::float_abs_elem_ok(
                                                dtype,
                                                nd,
                                                crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                                                crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw),
                                                clean_bits,
                                            )
                                    } else {
                                        let step = crate::quant::int_step_from_f64_bits_spec(clean_bits, dtype);
                                        forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                            0 <= i < num_elems as int ==> crate::quant::int_abs_elem_ok(
                                                dtype,
                                                nd,
                                                crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                                                crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw),
                                                step,
                                            )
                                    }
                                }
                                None => false,
                            }
                        })
                    }
                    Err(_) => true,
                }
            }
        },
{
    match config.tolerance {
        Tolerance::Lossless => {
            let (enc, st) = crate::lp_encode::encode_array_lossless(data, dtype, shape, config)?;
            if subchunk_dither.len() != st.num_subchunks {
                return Err(LpcodecError::InvalidConfig(
                    "subchunk_dither slice length does not match subchunk count",
                ));
            }
            Ok((enc, st))
        }
        Tolerance::LosslessUnsignedZero => {
            let (enc, st) = crate::lp_encode::encode_array_lossless_unsigned_zero_verified(
                data, dtype, shape, config,
            )?;
            if subchunk_dither.len() != st.num_subchunks {
                return Err(LpcodecError::InvalidConfig(
                    "subchunk_dither slice length does not match subchunk count",
                ));
            }
            Ok((enc, st))
        }
        Tolerance::Relative { keepbits } => {
            crate::lp_encode::encode_array_relative_with_plan_verified(
                data,
                dtype,
                shape,
                config,
                keepbits,
                Some(subchunk_dither),
            )
        }
        Tolerance::RelativeUnsignedZero { keepbits } => {
            crate::lp_encode::encode_array_relative_unsigned_zero_with_plan_verified(
                data,
                dtype,
                shape,
                config,
                keepbits,
                Some(subchunk_dither),
            )
        }
        Tolerance::Absolute { max_error } => {
            let b = validate_abs_tolerance_boundary(dtype, max_error)?;
            match b {
                AbsTolBoundary::IntStep(step) => {
                    crate::lp_encode::encode_array_int_abs_with_plan_verified(
                        data,
                        dtype,
                        shape,
                        config,
                        step,
                        Some(subchunk_dither),
                    )
                }
                AbsTolBoundary::FloatBits(bits) => {
                    crate::lp_encode::encode_array_float_abs_with_plan_verified(
                        data,
                        dtype,
                        shape,
                        config,
                        bits,
                        Some(subchunk_dither),
                    )
                }
            }
        }
    }
}

/// Open specification predicate characterizing inputs on which [`reencode_preserving_dither`]
/// is deductively guaranteed to succeed (`res.is_ok()`).
pub open spec fn valid_reencode_input(
    encoded: Seq<u8>,
    max_elements: usize,
    config: EncodeConfig,
) -> bool {
    matches!(config.tolerance, Tolerance::Lossless)
        && config.subchunk_shape.is_none()
        && config.subchunk_target_elems >= 1
        && match crate::decoder::spec_decode_array(encoded, max_elements) {
            Some((_dtype, shape_seq, orig_bytes)) => {
                let num_elems = crate::dtype::shape_prod_spec(shape_seq, shape_seq.len() as int);
                orig_bytes.len() <= (usize::MAX / 16) as nat
                    && orig_bytes.len() < u32::MAX as nat
                    && 153 + 5 * num_elems + orig_bytes.len() <= (usize::MAX / 8) as nat
                    && match config.order_strategy {
                        OrderStrategy::Fixed(p) => p.wf(shape_seq.len()),
                        _ => true,
                    }
            }
            None => false,
        }
}

fn u8_slices_eq_nd(a: &[u8], b: &[u8]) -> (eq: bool)
    ensures
        eq == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            0 <= i <= a@.len(),
            a@.len() == b@.len(),
            forall|k: int| 0 <= k < i ==> a@[k] == b@[k],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

/// Re-encode a valid `LPCodec1` chunk (for example, transcoding `Effort::Fast` -> `Effort::Best`
/// or re-chunking `LPCodec-Micro` gateway packets) with **deductively verified zero additional
/// error** (`spec_decode_array(reencoded@, num_elems) == Some((dtype, shape_seq, orig_bytes))`):
/// - For dithered (`Auto`, `Seeded`, or heteroscedastic `0xA6`) chunks: locks `subchunk_shape` to
///   the input directory's `sc_shape`, transcodes each `0xA6` sub-chunk's inner quantized lattice
///   directly under the new `Effort`/`OrderStrategy` (keeping its 36-byte `0xA6` header + `sc_key`
///   + passthrough slice untouched, without even requiring `Tolerance` or `noise_sigma_map`), and
///   preserves non-`0xA6` remainder/fallback tiles losslessly. Passing a conflicting
///   `config.subchunk_shape` returns `Err(LpcodecError::InvalidConfig(...))`.
/// - For undithered chunks (`Lossless`, `DitherMode::None`, or muxed `LPCodec-Micro` packets):
///   forces `DitherMode::None` (preventing the `Auto` dither $+3\text{ dB}$ gateway trap), allows
///   `config.subchunk_shape` to merge or resize sub-chunks freely, and rejects any coarser
///   `config.tolerance` that would alter `orig_bytes`.
pub fn reencode_preserving_dither(
    encoded: &[u8],
    max_elements: usize,
    config: &EncodeConfig,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        valid_reencode_input(encoded@, max_elements, *config) ==> res.is_ok(),
        match res {
            Ok((reencoded, _stats)) => {
                match crate::decoder::spec_decode_array(encoded@, max_elements) {
                    Some((dtype, shape_seq, orig_bytes)) => {
                        let num_elems_nat = crate::dtype::shape_prod_spec(shape_seq, shape_seq.len() as int);
                        num_elems_nat <= usize::MAX as nat
                        && crate::decoder::spec_decode_array(reencoded@, num_elems_nat as usize)
                            == Some((dtype, shape_seq, orig_bytes))
                        && (forall|lim: usize|
                            #![trigger crate::decoder::spec_decode_array(reencoded@, lim)]
                            lim >= (num_elems_nat as usize) ==>
                                crate::decoder::spec_decode_array(reencoded@, lim)
                                    == Some((dtype, shape_seq, orig_bytes)))
                    }
                    None => false,
                }
            }
            Err(_) => true,
        },
{
    if config.subchunk_target_elems == 0 {
        return Err(LpcodecError::InvalidConfig(
            "subchunk_target_elems must be >= 1",
        ));
    }
    proof {
        if crate::decoder::spec_decode_array(encoded@, max_elements).is_some() {
            crate::decoder::lemma_spec_decode_array_props(encoded@, max_elements);
        }
    }
    let dir = crate::decoder::parse_chunk_directory(encoded, max_elements)?;
    let orig = crate::decoder::decode_array(encoded, max_elements)?;
    if orig.data.len() > usize::MAX / 16 {
        return Err(LpcodecError::InvalidConfig(
            "input array exceeds max bit-stream capacity",
        ));
    }
    let num_elems = dir.num_elems();
    let bw = orig.dtype.byte_width();
    let tiny_chunk = num_elems <= crate::dither::DITHER_HEADER_BYTES / bw;
    let has_any_dither = dir.has_any_dithered_subchunk(encoded);
    if (has_any_dither || tiny_chunk) && num_elems > 0 {
        if let Some(ref req_sc) = config.subchunk_shape {
            if !usize_slices_eq_nd(req_sc.as_slice(), dir.sc_shape()) {
                return Err(LpcodecError::InvalidConfig(
                    "cannot change subchunk_shape when replaying dithered subchunks",
                ));
            }
        }
        if let OrderStrategy::Fixed(ref p) = config.order_strategy {
            p.validate(orig.shape.len())?;
        }
        crate::lp_encode::transcode_dithered_chunk_verified(
            encoded,
            &dir,
            orig.data.as_slice(),
            orig.dtype,
            orig.shape.as_slice(),
            dir.sc_shape(),
            dir.nodata(),
            config,
            num_elems,
        )
    } else {
        let sc_opt = match &config.subchunk_shape {
            Some(s) => Some(clone_usize_slice_nd(s.as_slice())),
            None => None,
        };
        let eff_cfg = clone_encode_config_with(
            config,
            dir.nodata(),
            sc_opt,
            crate::dither::DitherMode::None,
        );
        if matches!(config.tolerance, Tolerance::Lossless) {
            proof {
                if valid_reencode_input(encoded@, max_elements, *config) {
                    assert(valid_lossless_encode_input(
                        orig.data@, orig.dtype, orig.shape@, eff_cfg,
                    ));
                }
            }
            crate::lp_encode::encode_array_lossless(
                orig.data.as_slice(),
                orig.dtype,
                orig.shape.as_slice(),
                &eff_cfg,
            )
        } else {
            let (cand_enc, cand_stats) = encode_array(
                orig.data.as_slice(),
                orig.dtype,
                orig.shape.as_slice(),
                &eff_cfg,
            )?;
            let cand_dec = crate::decoder::decode_array(cand_enc.as_slice(), num_elems)?;
            if !u8_slices_eq_nd(cand_dec.data.as_slice(), orig.data.as_slice()) {
                return Err(LpcodecError::InvalidConfig(
                    "reencode tolerance would alter decoded values; pass matching tolerance or Tolerance::Lossless",
                ));
            }
            proof {
                assert(cand_dec.data@ == orig.data@);
                assert forall|lim: usize|
                    #![trigger crate::decoder::spec_decode_array(cand_enc@, lim)]
                    lim >= num_elems
                implies crate::decoder::spec_decode_array(cand_enc@, lim)
                    == Some((orig.dtype, orig.shape@, orig.data@))
                by {
                    crate::decoder::lemma_spec_decode_array_max_elems_monotone(
                        cand_enc@, num_elems, lim,
                    );
                };
            }
            Ok((cand_enc, cand_stats))
        }
    }
}

/// Open specification predicate characterizing valid NumPy-broadcastable heteroscedastic `max_error`
/// map inputs (`map_f64_le` of shape `map_shape` right-aligned broadcastable to `shape`, with zero
/// full-array `8 * num_elems` expansion) for which [`encode_array_heteroscedastic`] succeeds.
pub open spec fn valid_heteroscedastic_encode_input(
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    config: EncodeConfig,
    map_f64_le: Seq<u8>,
    map_shape: Seq<usize>,
) -> bool {
    let ndim = shape.len();
    let num_elems = crate::dtype::shape_prod_spec(shape, ndim as int);
    let map_elems = crate::dtype::shape_prod_spec(map_shape, map_shape.len() as int);
    let bw = dtype.byte_width_spec() as int;
    let nd = config.nodata.normalize_for_dtype_spec(dtype);
    valid_encode_input_shape_spec(data, dtype, shape, config)
        && crate::tile_proof::broadcast_shape_compatible_spec(map_shape, shape)
        && map_elems <= (usize::MAX / 8) as nat
        && map_f64_le.len() == map_elems * 8
        && forall|g: int|
            #![trigger crate::dtype::le_bytes_to_u64_spec(data, dtype, g * bw)]
            0 <= g < num_elems as int ==> (
                crate::quant::raw_elem_needs_abs_tol_spec(
                    dtype,
                    nd,
                    crate::dtype::le_bytes_to_u64_spec(data, dtype, g * bw),
                ) ==> crate::quant::f64_bits_nonneg_finite_spec(
                    crate::dtype::le_bytes_to_u64_spec(
                        map_f64_le,
                        Dtype::F64,
                        (crate::tile_proof::broadcast_flat_idx_spec(map_shape, shape, g as nat) as int) * 8,
                    ),
                )
            )
}

/// Open specification predicate characterizing valid NumPy-broadcastable heteroscedastic
/// `(sigma_f64_le, sigma_shape, step_over_sigma)` inputs for [`encode_array_noise_sigma_map`].
pub open spec fn valid_noise_sigma_map_encode_input(
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    config: EncodeConfig,
    sigma_f64_le: Seq<u8>,
    sigma_shape: Seq<usize>,
    step_over_sigma: f64,
) -> bool {
    let ndim = shape.len();
    let num_elems = crate::dtype::shape_prod_spec(shape, ndim as int);
    let map_elems = crate::dtype::shape_prod_spec(sigma_shape, sigma_shape.len() as int);
    let bw = dtype.byte_width_spec() as int;
    let nd = config.nodata.normalize_for_dtype_spec(dtype);
    valid_encode_input_shape_spec(data, dtype, shape, config)
        && crate::quant::abs_tol_is_valid_f64_spec(step_over_sigma)
        && crate::tile_proof::broadcast_shape_compatible_spec(sigma_shape, shape)
        && map_elems <= ((isize::MAX as usize) / 8) as nat
        && sigma_f64_le.len() == map_elems * 8
        && forall|g: int|
            #![trigger crate::dtype::le_bytes_to_u64_spec(data, dtype, g * bw)]
            0 <= g < num_elems as int ==> (
                crate::quant::raw_elem_needs_abs_tol_spec(
                    dtype,
                    nd,
                    crate::dtype::le_bytes_to_u64_spec(data, dtype, g * bw),
                ) ==> crate::quant::f64_bits_nonneg_finite_spec(
                    crate::dtype::le_bytes_to_u64_spec(
                        sigma_f64_le,
                        Dtype::F64,
                        (crate::tile_proof::broadcast_flat_idx_spec(sigma_shape, shape, g as nat) as int) * 8,
                    ),
                )
            )
}

/// Encode an ND C-contiguous little-endian array into a standard `LPCodec1` chunk with a
/// NumPy-broadcastable heteroscedastic `max_error` map (`map_f64_le` of shape `map_shape`),
/// without expanding `map_f64_le` into an `8 * num_elems`-byte global buffer.
pub fn encode_array_heteroscedastic(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    map_f64_le: &[u8],
    map_shape: &[usize],
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        valid_heteroscedastic_encode_input(
            data@, dtype, shape@, *config, map_f64_le@, map_shape@,
        ) ==> res.is_ok(),
        !crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@) ==> res.is_err(),
        match res {
            Ok((encoded, stats)) => {
                let num_elems_nat = crate::dtype::shape_prod_spec(shape@, shape@.len() as int);
                let map_elems_nat = crate::dtype::shape_prod_spec(map_shape@, map_shape@.len() as int);
                crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@)
                && num_elems_nat <= usize::MAX as nat
                && map_elems_nat <= (usize::MAX / 8) as nat
                && map_f64_le@.len() == map_elems_nat * 8
                && ({
                    let num_elems = num_elems_nat as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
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
                                0 <= i < num_elems as int ==> crate::quant::hetero_abs_elem_ok(
                                    dtype,
                                    nd,
                                    crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                                    crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw),
                                    crate::dtype::le_bytes_to_u64_spec(
                                        map_f64_le@,
                                        Dtype::F64,
                                        (crate::tile_proof::broadcast_flat_idx_spec(map_shape@, shape@, i as nat) as int) * 8,
                                    ),
                                ))
                            && crate::dither::chunk_abs_dither_integrity_spec(
                                data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                config.dither, config.preserve_signed_zero, stats.dither_chunk_key,
                            )
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    encode_array_heteroscedastic_with_policy(
        data,
        dtype,
        shape,
        config,
        map_f64_le,
        map_shape,
        crate::quant::InvalidMapEntryPolicy::Error,
    )
}

/// Encode an ND C-contiguous little-endian array with a broadcastable `max_error` map and an
/// explicit [`crate::quant::InvalidMapEntryPolicy`] (`Error` vs. `Lossless` on `NaN`/`< 0` entries
/// at valid finite data elements).
pub fn encode_array_heteroscedastic_with_policy(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    map_f64_le: &[u8],
    map_shape: &[usize],
    policy: crate::quant::InvalidMapEntryPolicy,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        valid_heteroscedastic_encode_input(
            data@, dtype, shape@, *config, map_f64_le@, map_shape@,
        ) ==> res.is_ok(),
        (matches!(policy, crate::quant::InvalidMapEntryPolicy::Lossless)
            && valid_encode_input_shape_spec(data@, dtype, shape@, *config)
            && crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@)
            && crate::dtype::shape_prod_spec(map_shape@, map_shape@.len() as int) <= (usize::MAX / 8) as nat
            && map_f64_le@.len() == crate::dtype::shape_prod_spec(map_shape@, map_shape@.len() as int) * 8) ==> res.is_ok(),
        !crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@) ==> res.is_err(),
        match res {
            Ok((encoded, stats)) => {
                let num_elems_nat = crate::dtype::shape_prod_spec(shape@, shape@.len() as int);
                let map_elems_nat = crate::dtype::shape_prod_spec(map_shape@, map_shape@.len() as int);
                crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@)
                && num_elems_nat <= usize::MAX as nat
                && map_elems_nat <= (usize::MAX / 8) as nat
                && map_f64_le@.len() == map_elems_nat * 8
                && ({
                    let num_elems = num_elems_nat as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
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
                                0 <= i < num_elems as int ==> crate::quant::hetero_abs_elem_with_policy_ok(
                                    dtype,
                                    nd,
                                    crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                                    crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw),
                                    crate::dtype::le_bytes_to_u64_spec(
                                        map_f64_le@,
                                        Dtype::F64,
                                        (crate::tile_proof::broadcast_flat_idx_spec(map_shape@, shape@, i as nat) as int) * 8,
                                    ),
                                    policy,
                                ))
                            && crate::dither::chunk_abs_dither_integrity_spec(
                                data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                config.dither, config.preserve_signed_zero, stats.dither_chunk_key,
                            )
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    crate::lp_encode::encode_array_hetero_verified(
        data, dtype, shape, config, map_f64_le, map_shape, policy,
    )
}

/// Encode an ND C-contiguous little-endian array into a standard `LPCodec1` chunk calibrated to a
/// NumPy-broadcastable uncertainty map `(sigma_f64_le, sigma_shape)` with step ratio `step_over_sigma`,
/// converting only the compact `sigma_f64_le` buffer (`O(prod(sigma_shape))` bytes, zero global expansion).
pub fn encode_array_noise_sigma_map(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    sigma_f64_le: &[u8],
    sigma_shape: &[usize],
    step_over_sigma: f64,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        !crate::quant::abs_tol_is_valid_f64_spec(step_over_sigma) ==> res.is_err(),
        !crate::tile_proof::broadcast_shape_compatible_spec(sigma_shape@, shape@) ==> res.is_err(),
        valid_noise_sigma_map_encode_input(
            data@, dtype, shape@, *config, sigma_f64_le@, sigma_shape@, step_over_sigma,
        ) ==> res.is_ok(),
        match res {
            Ok((encoded, stats)) => {
                let num_elems_nat = crate::dtype::shape_prod_spec(shape@, shape@.len() as int);
                let map_elems_nat = crate::dtype::shape_prod_spec(sigma_shape@, sigma_shape@.len() as int);
                let f_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&step_over_sigma);
                let p1074 = vstd::arithmetic::power2::pow2(1074nat) as int;
                crate::quant::abs_tol_is_valid_f64_spec(step_over_sigma)
                && crate::tile_proof::broadcast_shape_compatible_spec(sigma_shape@, shape@)
                && num_elems_nat <= usize::MAX as nat
                && map_elems_nat <= (usize::MAX / 8) as nat
                && sigma_f64_le@.len() == map_elems_nat * 8
                && ({
                    let num_elems = num_elems_nat as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    crate::decoder::spec_decode_array(encoded@, max_elems)
                                        == Some((dtype, shape@, dec_bytes)))
                            && crate::dither::chunk_abs_dither_integrity_spec(
                                data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                config.dither, config.preserve_signed_zero, stats.dither_chunk_key,
                            )
                            && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> ({
                                    let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                    let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                    let bi = crate::tile_proof::broadcast_flat_idx_spec(sigma_shape@, shape@, i as nat) as int;
                                    let sb = crate::dtype::le_bytes_to_u64_spec(sigma_f64_le@, Dtype::F64, bi * 8);
                                    let sig_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, sb & 0x7FFF_FFFF_FFFF_FFFFu64);
                                    let fac_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, f_abs);
                                    (r1 & dtype.width_mask_spec()) == r1
                                    && if dtype.is_float_spec() {
                                        ((nd.is_nodata_raw_spec(dtype, r0) || !crate::quant::float_is_finite_spec(dtype, r0)) ==> r1 == r0)
                                        && ((!nd.is_nodata_raw_spec(dtype, r0) && crate::quant::float_is_finite_spec(dtype, r0)) ==> ({
                                            let diff = crate::quant::float_scaled_int_spec(dtype, r1)
                                                - crate::quant::float_scaled_int_spec(dtype, r0);
                                            crate::quant::f64_bits_nonneg_finite_spec(sb)
                                            && crate::quant::float_is_finite_spec(dtype, r1)
                                            && -(sig_1074 * fac_1074) <= 2 * diff * p1074
                                            && 2 * diff * p1074 <= sig_1074 * fac_1074
                                        }))
                                    } else {
                                        (nd.is_nodata_raw_spec(dtype, r0) ==> r1 == r0)
                                        && (!nd.is_nodata_raw_spec(dtype, r0) ==> ({
                                            let diff = crate::quant::int_raw_math_val_spec(dtype, r1)
                                                - crate::quant::int_raw_math_val_spec(dtype, r0);
                                            crate::quant::f64_bits_nonneg_finite_spec(sb)
                                            && (r0 == 0u64 ==> r1 == 0u64)
                                            && -(sig_1074 * fac_1074) <= (2 * diff * p1074) * p1074
                                            && (2 * diff * p1074) * p1074 <= sig_1074 * fac_1074
                                        }))
                                    }
                                }))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    let fb = crate::quant::f64_to_bits_exec(step_over_sigma);
    let f_abs = fb & 0x7FFF_FFFF_FFFF_FFFFu64;
    let f_neg = (fb >> 63u32) != 0u64;
    proof {
        assert((fb & 0x7FFF_FFFF_FFFF_FFFFu64)
            == (if fb >= 0x8000_0000_0000_0000u64 { sub(fb, 0x8000_0000_0000_0000u64) } else { fb })
            && ((fb >> 63u32) != 0u64) == (fb >= 0x8000_0000_0000_0000u64))
            by (bit_vector);
    }
    if f_abs >= 0x7FF0_0000_0000_0000u64 || (f_neg && f_abs != 0u64) {
        return Err(LpcodecError::InvalidConfig(
            "step_over_sigma must be finite and >= 0",
        ));
    }
    if shape.len() > 15 {
        return Err(LpcodecError::InvalidConfig("ndim must be <= 15"));
    }
    let mut shi: usize = 0;
    while shi < shape.len()
        invariant
            0 <= shi <= shape@.len(),
            forall|k: int| 0 <= k < shi ==> #[trigger] shape@[k] <= u32::MAX as usize,
        decreases shape@.len() - shi,
    {
        if shape[shi] > u32::MAX as usize {
            return Err(LpcodecError::InvalidConfig("dimension exceeds u32::MAX"));
        }
        shi += 1;
    }
    proof {
        if valid_noise_sigma_map_encode_input(
            data@, dtype, shape@, *config, sigma_f64_le@, sigma_shape@, step_over_sigma,
        ) {
            let ps = crate::tile_proof::padded_map_shape_spec(sigma_shape@, shape@.len());
            let pad: int = (shape@.len() as int) - (sigma_shape@.len() as int);
            assert forall|k: int| 0 <= k < sigma_shape@.len() implies #[trigger] sigma_shape@[k] <= u32::MAX as usize by {
                let d = k + pad;
                assert(ps[d] == sigma_shape@[k]);
                assert(ps[d] == shape@[d] || ps[d] == 1usize);
            };
        }
        assert(usize::MAX >= 0xffff_ffffusize);
    }
    let (_, _, map_elems) =
        crate::tile_proof::validate_broadcast_map_shape_verified(sigma_shape, shape, sigma_f64_le)?;
    if map_elems > (isize::MAX as usize) / 8 {
        return Err(LpcodecError::InvalidConfig("sigma_map exceeds isize::MAX bytes"));
    }
    proof {
        assert(usize::MAX >= 0xffff_ffffusize);
        assert((isize::MAX as usize) / 8 <= usize::MAX / 8);
        assert(map_elems <= usize::MAX / 8);
        assert((map_elems * 8) <= (isize::MAX as usize));
    }
    let max_err_buf =
        crate::quant::noise_sigma_le_to_max_error_le_verified(sigma_f64_le, step_over_sigma, map_elems)?;
    proof {
        if valid_noise_sigma_map_encode_input(
            data@, dtype, shape@, *config, sigma_f64_le@, sigma_shape@, step_over_sigma,
        ) {
            let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int);
            let bw = dtype.byte_width_spec() as int;
            let nd = config.nodata.normalize_for_dtype_spec(dtype);
            assert forall|g: int|
                #![trigger crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * bw)]
                0 <= g < num_elems as int
                    && crate::quant::raw_elem_needs_abs_tol_spec(
                        dtype,
                        nd,
                        crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * bw),
                    )
            implies crate::quant::f64_bits_nonneg_finite_spec(
                crate::dtype::le_bytes_to_u64_spec(
                    max_err_buf@,
                    Dtype::F64,
                    (crate::tile_proof::broadcast_flat_idx_spec(sigma_shape@, shape@, g as nat) as int) * 8,
                ),
            ) by {
                crate::tile_proof::lemma_broadcast_flat_idx_lt_prod(sigma_shape@, shape@, g as nat);
                let bi = crate::tile_proof::broadcast_flat_idx_spec(sigma_shape@, shape@, g as nat) as int;
                let _ = crate::dtype::le_bytes_to_u64_spec(max_err_buf@, Dtype::F64, bi * 8);
            };
        }
    }
    let (encoded, stats) = encode_array_heteroscedastic(
        data, dtype, shape, config, max_err_buf.as_slice(), sigma_shape,
    )?;
    proof {
        let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
        let bw = dtype.byte_width_spec() as int;
        let nd = config.nodata.normalize_for_dtype_spec(dtype);
        vstd::arithmetic::power2::lemma_pow2_pos(1074nat);
        let p1074: int = vstd::arithmetic::power2::pow2(1074nat) as int;
        let (_, _, dec_bytes) = crate::decoder::spec_decode_array(encoded@, num_elems).unwrap();
        let fac_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, f_abs);
        assert forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
            0 <= i < num_elems as int
        implies ({
            let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
            let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
            let bi = crate::tile_proof::broadcast_flat_idx_spec(sigma_shape@, shape@, i as nat) as int;
            let sb = crate::dtype::le_bytes_to_u64_spec(sigma_f64_le@, Dtype::F64, bi * 8);
            let sig_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, sb & 0x7FFF_FFFF_FFFF_FFFFu64);
            (r1 & dtype.width_mask_spec()) == r1
            && if dtype.is_float_spec() {
                ((nd.is_nodata_raw_spec(dtype, r0) || !crate::quant::float_is_finite_spec(dtype, r0)) ==> r1 == r0)
                && ((!nd.is_nodata_raw_spec(dtype, r0) && crate::quant::float_is_finite_spec(dtype, r0)) ==> ({
                    let diff = crate::quant::float_scaled_int_spec(dtype, r1)
                        - crate::quant::float_scaled_int_spec(dtype, r0);
                    crate::quant::f64_bits_nonneg_finite_spec(sb)
                    && crate::quant::float_is_finite_spec(dtype, r1)
                    && -(sig_1074 * fac_1074) <= 2 * diff * p1074
                    && 2 * diff * p1074 <= sig_1074 * fac_1074
                }))
            } else {
                (nd.is_nodata_raw_spec(dtype, r0) ==> r1 == r0)
                && (!nd.is_nodata_raw_spec(dtype, r0) ==> ({
                    let diff = crate::quant::int_raw_math_val_spec(dtype, r1)
                        - crate::quant::int_raw_math_val_spec(dtype, r0);
                    crate::quant::f64_bits_nonneg_finite_spec(sb)
                    && (r0 == 0u64 ==> r1 == 0u64)
                    && -(sig_1074 * fac_1074) <= (2 * diff * p1074) * p1074
                    && (2 * diff * p1074) * p1074 <= sig_1074 * fac_1074
                }))
            }
        }) by {
            crate::tile_proof::lemma_broadcast_flat_idx_lt_prod(sigma_shape@, shape@, i as nat);
            let bi = crate::tile_proof::broadcast_flat_idx_spec(sigma_shape@, shape@, i as nat) as int;
            let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
            let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
            let sb = crate::dtype::le_bytes_to_u64_spec(sigma_f64_le@, Dtype::F64, bi * 8);
            let mb = crate::dtype::le_bytes_to_u64_spec(max_err_buf@, Dtype::F64, bi * 8);
            assert(crate::quant::hetero_abs_elem_ok(dtype, nd, r0, r1, mb));
            let sig_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, sb & 0x7FFF_FFFF_FFFF_FFFFu64);
            let m_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, mb);
            if dtype.is_float_spec() {
                if !nd.is_nodata_raw_spec(dtype, r0) && crate::quant::float_is_finite_spec(dtype, r0) {
                    assert(crate::quant::f64_bits_nonneg_finite_spec(mb));
                    assert(crate::quant::f64_bits_nonneg_finite_spec(sb));
                    assert((mb & 0x7FFF_FFFF_FFFF_FFFFu64) == mb);
                    let diff = crate::quant::float_scaled_int_spec(dtype, r1)
                        - crate::quant::float_scaled_int_spec(dtype, r0);
                    assert(-m_1074 <= diff && diff <= m_1074);
                    assert(-(sig_1074 * fac_1074) <= 2 * diff * p1074
                        && 2 * diff * p1074 <= sig_1074 * fac_1074)
                        by (nonlinear_arith)
                        requires -m_1074 <= diff && diff <= m_1074,
                                 2 * m_1074 * p1074 <= sig_1074 * fac_1074,
                                 p1074 >= 1;
                }
            } else {
                if !nd.is_nodata_raw_spec(dtype, r0) {
                    assert(crate::quant::f64_bits_nonneg_finite_spec(mb));
                    assert(crate::quant::f64_bits_nonneg_finite_spec(sb));
                    assert((mb & 0x7FFF_FFFF_FFFF_FFFFu64) == mb);
                    let step = crate::quant::int_step_from_f64_bits_spec(mb, dtype);
                    let half_step: int = (step / 2u64) as int;
                    let diff = crate::quant::int_raw_math_val_spec(dtype, r1)
                        - crate::quant::int_raw_math_val_spec(dtype, r0);
                    assert(-half_step <= diff && diff <= half_step);
                    assert(half_step * p1074 <= m_1074);
                    assert(-(sig_1074 * fac_1074) <= (2 * diff * p1074) * p1074
                        && (2 * diff * p1074) * p1074 <= sig_1074 * fac_1074)
                        by (nonlinear_arith)
                        requires -half_step <= diff && diff <= half_step,
                                 half_step * p1074 <= m_1074,
                                 2 * m_1074 * p1074 <= sig_1074 * fac_1074,
                                 p1074 >= 1;
                }
            }
        };
    }
    Ok((encoded, stats))
}

/// Encode an ND C-contiguous little-endian array calibrated to a broadcastable uncertainty map
/// `(sigma_f64_le, sigma_shape)` with an explicit [`crate::quant::InvalidMapEntryPolicy`]
/// (`Error` vs. `Lossless` when a valid finite pixel has `NaN` or `< 0` uncertainty).
pub fn encode_array_noise_sigma_map_with_policy(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    sigma_f64_le: &[u8],
    sigma_shape: &[usize],
    step_over_sigma: f64,
    policy: crate::quant::InvalidMapEntryPolicy,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        !crate::quant::abs_tol_is_valid_f64_spec(step_over_sigma) ==> res.is_err(),
        !crate::tile_proof::broadcast_shape_compatible_spec(sigma_shape@, shape@) ==> res.is_err(),
        valid_noise_sigma_map_encode_input(
            data@, dtype, shape@, *config, sigma_f64_le@, sigma_shape@, step_over_sigma,
        ) ==> res.is_ok(),
        (matches!(policy, crate::quant::InvalidMapEntryPolicy::Lossless)
            && crate::quant::abs_tol_is_valid_f64_spec(step_over_sigma)
            && valid_encode_input_shape_spec(data@, dtype, shape@, *config)
            && crate::tile_proof::broadcast_shape_compatible_spec(sigma_shape@, shape@)
            && crate::dtype::shape_prod_spec(sigma_shape@, sigma_shape@.len() as int) <= ((isize::MAX as usize) / 8) as nat
            && sigma_f64_le@.len() == crate::dtype::shape_prod_spec(sigma_shape@, sigma_shape@.len() as int) * 8) ==> res.is_ok(),
        match res {
            Ok((encoded, stats)) => {
                let num_elems_nat = crate::dtype::shape_prod_spec(shape@, shape@.len() as int);
                let map_elems_nat = crate::dtype::shape_prod_spec(sigma_shape@, sigma_shape@.len() as int);
                let f_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&step_over_sigma);
                let p1074 = vstd::arithmetic::power2::pow2(1074nat) as int;
                crate::quant::abs_tol_is_valid_f64_spec(step_over_sigma)
                && crate::tile_proof::broadcast_shape_compatible_spec(sigma_shape@, shape@)
                && num_elems_nat <= usize::MAX as nat
                && map_elems_nat <= (usize::MAX / 8) as nat
                && sigma_f64_le@.len() == map_elems_nat * 8
                && ({
                    let num_elems = num_elems_nat as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    crate::decoder::spec_decode_array(encoded@, max_elems)
                                        == Some((dtype, shape@, dec_bytes)))
                            && crate::dither::chunk_abs_dither_integrity_spec(
                                data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                config.dither, config.preserve_signed_zero, stats.dither_chunk_key,
                            )
                            && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> ({
                                    let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                    let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                    let bi = crate::tile_proof::broadcast_flat_idx_spec(sigma_shape@, shape@, i as nat) as int;
                                    let sb = crate::dtype::le_bytes_to_u64_spec(sigma_f64_le@, Dtype::F64, bi * 8);
                                    let sb_eff = crate::quant::effective_hetero_err_bits_spec(sb, policy);
                                    let sig_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, sb_eff & 0x7FFF_FFFF_FFFF_FFFFu64);
                                    let fac_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, f_abs);
                                    (r1 & dtype.width_mask_spec()) == r1
                                    && if dtype.is_float_spec() {
                                        ((nd.is_nodata_raw_spec(dtype, r0) || !crate::quant::float_is_finite_spec(dtype, r0)) ==> r1 == r0)
                                        && ((!nd.is_nodata_raw_spec(dtype, r0) && crate::quant::float_is_finite_spec(dtype, r0)) ==> ({
                                            let diff = crate::quant::float_scaled_int_spec(dtype, r1)
                                                - crate::quant::float_scaled_int_spec(dtype, r0);
                                            crate::quant::f64_bits_nonneg_finite_spec(sb_eff)
                                            && crate::quant::float_is_finite_spec(dtype, r1)
                                            && -(sig_1074 * fac_1074) <= 2 * diff * p1074
                                            && 2 * diff * p1074 <= sig_1074 * fac_1074
                                        }))
                                    } else {
                                        (nd.is_nodata_raw_spec(dtype, r0) ==> r1 == r0)
                                        && (!nd.is_nodata_raw_spec(dtype, r0) ==> ({
                                            let diff = crate::quant::int_raw_math_val_spec(dtype, r1)
                                                - crate::quant::int_raw_math_val_spec(dtype, r0);
                                            crate::quant::f64_bits_nonneg_finite_spec(sb_eff)
                                            && (r0 == 0u64 ==> r1 == 0u64)
                                            && -(sig_1074 * fac_1074) <= (2 * diff * p1074) * p1074
                                            && (2 * diff * p1074) * p1074 <= sig_1074 * fac_1074
                                        }))
                                    }
                                }))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    match policy {
        crate::quant::InvalidMapEntryPolicy::Error => {
            encode_array_noise_sigma_map(data, dtype, shape, config, sigma_f64_le, sigma_shape, step_over_sigma)
        }
        crate::quant::InvalidMapEntryPolicy::Lossless => {
            let fb = crate::quant::f64_to_bits_exec(step_over_sigma);
            let f_abs = fb & 0x7FFF_FFFF_FFFF_FFFFu64;
            let f_neg = (fb >> 63u32) != 0u64;
            proof {
                assert((fb & 0x7FFF_FFFF_FFFF_FFFFu64)
                    == (if fb >= 0x8000_0000_0000_0000u64 { sub(fb, 0x8000_0000_0000_0000u64) } else { fb })
                    && ((fb >> 63u32) != 0u64) == (fb >= 0x8000_0000_0000_0000u64))
                    by (bit_vector);
            }
            if f_abs >= 0x7FF0_0000_0000_0000u64 || (f_neg && f_abs != 0u64) {
                return Err(LpcodecError::InvalidConfig(
                    "step_over_sigma must be finite and >= 0",
                ));
            }
            if shape.len() > 15 {
                return Err(LpcodecError::InvalidConfig("ndim must be <= 15"));
            }
            let mut shi: usize = 0;
            while shi < shape.len()
                invariant
                    0 <= shi <= shape@.len(),
                    forall|k: int| 0 <= k < shi ==> #[trigger] shape@[k] <= u32::MAX as usize,
                decreases shape@.len() - shi,
            {
                if shape[shi] > u32::MAX as usize {
                    return Err(LpcodecError::InvalidConfig("dimension exceeds u32::MAX"));
                }
                shi += 1;
            }
            proof {
                if valid_encode_input_shape_spec(data@, dtype, shape@, *config)
                    && crate::tile_proof::broadcast_shape_compatible_spec(sigma_shape@, shape@)
                {
                    let ps = crate::tile_proof::padded_map_shape_spec(sigma_shape@, shape@.len());
                    let pad: int = (shape@.len() as int) - (sigma_shape@.len() as int);
                    assert forall|k: int| 0 <= k < sigma_shape@.len() implies #[trigger] sigma_shape@[k] <= u32::MAX as usize by {
                        let d = k + pad;
                        assert(ps[d] == sigma_shape@[k]);
                        assert(ps[d] == shape@[d] || ps[d] == 1usize);
                    };
                }
                assert(usize::MAX >= 0xffff_ffffusize);
            }
            let (_, _, map_elems) =
                crate::tile_proof::validate_broadcast_map_shape_verified(sigma_shape, shape, sigma_f64_le)?;
            if map_elems > (isize::MAX as usize) / 8 {
                return Err(LpcodecError::InvalidConfig("sigma_map exceeds isize::MAX bytes"));
            }
            proof {
                assert(usize::MAX >= 0xffff_ffffusize);
                assert((isize::MAX as usize) / 8 <= usize::MAX / 8);
                assert(map_elems <= usize::MAX / 8);
                assert((map_elems * 8) <= (isize::MAX as usize));
            }
            let max_err_buf =
                crate::quant::noise_sigma_le_to_max_error_le_verified(sigma_f64_le, step_over_sigma, map_elems)?;
            let (encoded, stats) = encode_array_heteroscedastic_with_policy(
                data, dtype, shape, config, max_err_buf.as_slice(), sigma_shape, policy,
            )?;
            proof {
                let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                let bw = dtype.byte_width_spec() as int;
                let nd = config.nodata.normalize_for_dtype_spec(dtype);
                vstd::arithmetic::power2::lemma_pow2_pos(1074nat);
                let p1074: int = vstd::arithmetic::power2::pow2(1074nat) as int;
                let (_, _, dec_bytes) = crate::decoder::spec_decode_array(encoded@, num_elems).unwrap();
                let fac_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, f_abs);
                assert((0u64 & 0x7FFF_FFFF_FFFF_FFFFu64) == 0u64
                    && ((0u64 >> 52u32) & 0x7FFu64) == 0u64
                    && (0u64 & 0x000F_FFFF_FFFF_FFFFu64) == 0u64
                    && (0u64 & (1u64 << 63u32)) == 0u64
                    && crate::quant::f64_bits_nonneg_finite_spec(0u64))
                    by (bit_vector);
                assert(0nat * vstd::arithmetic::power2::pow2(0nat) == 0nat) by (nonlinear_arith);
                assert(crate::quant::float_scaled_int_spec(Dtype::F64, 0u64) == 0);
                assert forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                    0 <= i < num_elems as int
                implies ({
                    let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                    let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                    let bi = crate::tile_proof::broadcast_flat_idx_spec(sigma_shape@, shape@, i as nat) as int;
                    let sb = crate::dtype::le_bytes_to_u64_spec(sigma_f64_le@, Dtype::F64, bi * 8);
                    let sb_eff = crate::quant::effective_hetero_err_bits_spec(sb, policy);
                    let sig_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, sb_eff & 0x7FFF_FFFF_FFFF_FFFFu64);
                    (r1 & dtype.width_mask_spec()) == r1
                    && if dtype.is_float_spec() {
                        ((nd.is_nodata_raw_spec(dtype, r0) || !crate::quant::float_is_finite_spec(dtype, r0)) ==> r1 == r0)
                        && ((!nd.is_nodata_raw_spec(dtype, r0) && crate::quant::float_is_finite_spec(dtype, r0)) ==> ({
                            let diff = crate::quant::float_scaled_int_spec(dtype, r1)
                                - crate::quant::float_scaled_int_spec(dtype, r0);
                            crate::quant::f64_bits_nonneg_finite_spec(sb_eff)
                            && crate::quant::float_is_finite_spec(dtype, r1)
                            && -(sig_1074 * fac_1074) <= 2 * diff * p1074
                            && 2 * diff * p1074 <= sig_1074 * fac_1074
                        }))
                    } else {
                        (nd.is_nodata_raw_spec(dtype, r0) ==> r1 == r0)
                        && (!nd.is_nodata_raw_spec(dtype, r0) ==> ({
                            let diff = crate::quant::int_raw_math_val_spec(dtype, r1)
                                - crate::quant::int_raw_math_val_spec(dtype, r0);
                            crate::quant::f64_bits_nonneg_finite_spec(sb_eff)
                            && (r0 == 0u64 ==> r1 == 0u64)
                            && -(sig_1074 * fac_1074) <= (2 * diff * p1074) * p1074
                            && (2 * diff * p1074) * p1074 <= sig_1074 * fac_1074
                        }))
                    }
                }) by {
                    crate::tile_proof::lemma_broadcast_flat_idx_lt_prod(sigma_shape@, shape@, i as nat);
                    let bi = crate::tile_proof::broadcast_flat_idx_spec(sigma_shape@, shape@, i as nat) as int;
                    let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                    let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                    let sb = crate::dtype::le_bytes_to_u64_spec(sigma_f64_le@, Dtype::F64, bi * 8);
                    let mb = crate::dtype::le_bytes_to_u64_spec(max_err_buf@, Dtype::F64, bi * 8);
                    let _ = crate::dtype::le_bytes_to_u64_spec(max_err_buf@, Dtype::F64, bi * 8);
                    assert(crate::quant::hetero_abs_elem_with_policy_ok(dtype, nd, r0, r1, mb, policy));
                    let sb_eff = crate::quant::effective_hetero_err_bits_spec(sb, policy);
                    let mb_eff = crate::quant::effective_hetero_err_bits_spec(mb, policy);
                    let sig_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, sb_eff & 0x7FFF_FFFF_FFFF_FFFFu64);
                    let m_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, mb_eff & 0x7FFF_FFFF_FFFF_FFFFu64);
                    if !crate::quant::f64_bits_nonneg_finite_spec(sb) {
                        assert(!crate::quant::f64_bits_nonneg_finite_spec(mb));
                        assert(sb_eff == 0u64 && mb_eff == 0u64);
                        assert(sig_1074 == 0 && m_1074 == 0);
                        assert(2 * m_1074 * p1074 <= sig_1074 * fac_1074) by (nonlinear_arith)
                            requires sig_1074 == 0, m_1074 == 0;
                    } else {
                        assert(sb_eff == sb && mb_eff == mb);
                        assert((mb & 0x7FFF_FFFF_FFFF_FFFFu64) == mb);
                    }
                    if dtype.is_float_spec() {
                        if !nd.is_nodata_raw_spec(dtype, r0) && crate::quant::float_is_finite_spec(dtype, r0) {
                            let diff = crate::quant::float_scaled_int_spec(dtype, r1)
                                - crate::quant::float_scaled_int_spec(dtype, r0);
                            assert(-m_1074 <= diff && diff <= m_1074);
                            assert(-(sig_1074 * fac_1074) <= 2 * diff * p1074
                                && 2 * diff * p1074 <= sig_1074 * fac_1074)
                                by (nonlinear_arith)
                                requires -m_1074 <= diff && diff <= m_1074,
                                         2 * m_1074 * p1074 <= sig_1074 * fac_1074,
                                         p1074 >= 1;
                        }
                    } else {
                        if !nd.is_nodata_raw_spec(dtype, r0) {
                            let step = crate::quant::int_step_from_f64_bits_spec(mb_eff & 0x7FFF_FFFF_FFFF_FFFFu64, dtype);
                            let half_step: int = (step / 2u64) as int;
                            let diff = crate::quant::int_raw_math_val_spec(dtype, r1)
                                - crate::quant::int_raw_math_val_spec(dtype, r0);
                            assert(-half_step <= diff && diff <= half_step);
                            assert(half_step * p1074 <= m_1074);
                            assert(-(sig_1074 * fac_1074) <= (2 * diff * p1074) * p1074
                                && (2 * diff * p1074) * p1074 <= sig_1074 * fac_1074)
                                by (nonlinear_arith)
                                requires -half_step <= diff && diff <= half_step,
                                         half_step * p1074 <= m_1074,
                                         2 * m_1074 * p1074 <= sig_1074 * fac_1074,
                                         p1074 >= 1;
                        }
                    }
                };
            }
            Ok((encoded, stats))
        }
    }
}

} // verus!

