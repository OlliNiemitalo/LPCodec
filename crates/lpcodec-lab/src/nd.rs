use crate::bitstream::{BitReader, BitWriter};
use crate::dtype::{
    Dtype, NodataValue, checked_num_elements, int_raw_to_signed, int_signed_to_raw,
    read_raw_element, write_raw_element,
};
use crate::entropy_eval::{EntropyTotals, EvalAcc, PairTotals, PartitionTotals};
use crate::error::LpcodecError;
use crate::float_map::{
    FloatEncodingKind, FloatMode, FloatTransformMeta, SignMagGate, canonical_nan_bits,
    float_forward, float_forward_sign_mag, float_inverse, screen_sign_mag_gate,
};
use crate::mask::{MaskCoding, decode_mask, encode_mask};
use crate::ols::{Ar1Gram, Ar2Gram, fit_arma2_fibers, fit_cross_gain};
use crate::order::{
    DimPlan, OrderStrategy, compute_strides, permute_slice, select_order_greedy_corr,
    unpermute_slice,
};
use crate::predictor::{
    Ar2Coefs, Ar2State, DeltaAr2State, Ma2Coefs, ShadowMode, StartupMode, predict_gain,
    sanitize_ar1_1lag, sanitize_ar2, sanitize_ma2, stepdown_ar2_for_mode, stepdown_ar2_to_ar1,
};
use crate::subexp::{
    DualEntropyHist, best_signed_subexp_k, k_header_bits, read_rice_esc, read_signed_subexp,
    sign_extend, signed_bit_depth, wrap_add, wrap_sub, write_rice_esc, write_signed_subexp,
};

pub const MAGIC: [u8; 8] = *b"LPCodecD";
const MAX_CHANNEL_SLICES: usize = 16;
const MAX_PER_SLICE_K: usize = 256;

const SC_MODE_ALL_NODATA: u64 = 0;
const SC_MODE_CONSTANT: u64 = 1;
const SC_MODE_RAW: u64 = 2;
const SC_MODE_LP: u64 = 3;

/// Policy for applying first-order delta transform on undifferentiated anchor layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaPolicy {
    /// Always differentiate undifferentiated layers once (anchor peel), never re-differentiate residuals.
    DeltaOnce,
    /// Never differentiate (pure AR(2) from zero history).
    NoDelta,
    /// Choose `use_delta` per undifferentiated pass by minimizing residual bits.
    Auto,
}

/// Policy for heterogeneous per-slice ("channel") handling on the last effective axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelMode {
    Off,
    Auto,
    Force,
}

/// Policy for sizing ND sub-chunks when `subchunk_shape` is `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubchunkPolicy {
    /// Halve the longest axis symmetrically until `prod(sc_shape) <= subchunk_target_elems`.
    Symmetric,
    /// Probe strided lag-1 correlations first, shrinking uncorrelated axes toward 1 and keeping
    /// highly correlated axes longer inside each sub-chunk.
    CorrelationAware,
}

/// Steady-state Kalman / ARMA innovation-feedback mode (models observation noise V > 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KalmanMaMode {
    /// Pure AR(2) (no MA / innovation feedback).
    Off,
    /// ARMA(2,1): adds 1 innovation-feedback tap `theta1 * r_{t-1}` (includes exact Local-Level Kalman).
    Ma1,
    /// ARMA(2,2): adds 2 innovation-feedback taps `theta1 * r_{t-1} + theta2 * r_{t-2}` (includes Local-Linear-Trend Kalman).
    Ma2,
}

impl KalmanMaMode {
    #[inline]
    pub const fn order(self) -> usize {
        match self {
            Self::Off => 0,
            Self::Ma1 => 1,
            Self::Ma2 => 2,
        }
    }

    #[inline]
    pub const fn from_id(id: u64) -> Option<Self> {
        match id {
            0 => Some(Self::Off),
            1 => Some(Self::Ma1),
            2 => Some(Self::Ma2),
            _ => None,
        }
    }
}

/// Full encoder configuration for research, ablations, and production evaluation.
#[derive(Debug, Clone)]
pub struct EncodeConfig {
    pub nodata: NodataValue,
    pub float_mode: FloatMode,
    pub order_strategy: OrderStrategy,
    /// Explicit sub-chunk shape in original coordinates, or `None` to auto-size to `subchunk_target_elems`.
    pub subchunk_shape: Option<Vec<usize>>,
    /// Automatic sub-chunk sizing strategy when `subchunk_shape` is `None`.
    pub subchunk_policy: SubchunkPolicy,
    /// Target element count per ND sub-chunk when `subchunk_shape` is `None`.
    pub subchunk_target_elems: usize,
    /// Fixed-point shift for LP coefficients (e.g., 4 = Q4, 6 = Q6, 8 = Q8; valid 1..=12).
    pub coef_shift: u32,
    /// Minimum subexponential parameter `k` (`0` allows down to 1 bit/sample).
    pub k_min: u32,
    /// Gap propagation mode for `nodata`.
    pub shadow_mode: ShadowMode,
    /// Steady-state Kalman / ARMA innovation-feedback mode (`Off`, `Ma1`, `Ma2`).
    pub kalman_ma: KalmanMaMode,
    /// Mask encoding strategy for partial `nodata`.
    pub mask_coding: MaskCoding,
    /// Delta policy along undifferentiated anchor passes.
    pub delta_policy: DeltaPolicy,
    /// Per-slice / channel mode on the last effective axis.
    pub channel_mode: ChannelMode,
    /// Enable table-free per-layer sparse-zero residual coding (< 1 bit/sample without V2V tables).
    pub sparse_zero: bool,
    /// Enable dominant-background sub-chunk pre-masking inside LP mode (eliminates background LP ringing).
    pub dominant_bg: bool,
    /// Enable 1-bit per-layer `Subexp(k)` / `Rice(k)+Esc16` hybrid (`LPCodec1` parity).
    pub enable_rice: bool,
    /// Enable log-magnitude correlation fallback during `CorrelationAware` sub-chunk sizing on zero-crossing floats.
    pub mag_corr_probe: bool,
    /// Enable 1-sample gap midpoint interpolation during OLS Gram accumulation.
    pub ols_interp_1gap: bool,
    /// Number of representative sub-chunks sampled by `GreedyCorr` / `GreedyForward` / `Exhaustive`.
    /// Set to `0` to evaluate on ALL sub-chunks.
    pub order_sample_subchunks: usize,
    /// `LPCodecD` 1-lag predictor startup / gap-reentry coefficient rule.
    pub startup_mode: StartupMode,
    /// Fit 1-tap AR(1) `(c1, 0)` on short axes (`axis_len == 2` body / `axis_len == 3` delta) or sparse triples.
    pub short_axis_ar1: bool,
    /// Evaluate Cauchy/directional outlier-robust OLS candidate alongside unweighted OLS (`LPCodec1` parity).
    pub robust_ols: bool,
    /// Separate 0-lag unpredicted boundary & post-gap margin residuals into an optional `(use_rice_m, k_m)` bin.
    pub warmup_margin_k: bool,
    /// Per-subchunk 1-bit adaptive toggle between `shadow_mode` (`ZeroReset`) and `ShortGapKalman` when `has_nodata`.
    pub adaptive_short_gap: bool,
    /// Low-cardinality (`<= 16` symbols) frequency-sorted palette + Gray bitplane `MaskCoding` sub-chunk mode.
    pub palette_subchunk: bool,
}

impl Default for EncodeConfig {
    fn default() -> Self {
        Self {
            nodata: NodataValue::None,
            float_mode: FloatMode::TotalOrderDecimal,
            order_strategy: OrderStrategy::GreedyForward,
            subchunk_shape: None,
            subchunk_policy: SubchunkPolicy::CorrelationAware,
            subchunk_target_elems: 16384,
            coef_shift: 4,
            k_min: 0,
            shadow_mode: ShadowMode::ZeroReset,
            kalman_ma: KalmanMaMode::Off,
            mask_coding: MaskCoding::Auto,
            delta_policy: DeltaPolicy::Auto,
            channel_mode: ChannelMode::Auto,
            sparse_zero: true,
            dominant_bg: true,
            enable_rice: false,
            mag_corr_probe: false,
            ols_interp_1gap: true,
            order_sample_subchunks: 8,
            startup_mode: StartupMode::RawC1,
            short_axis_ar1: false,
            robust_ols: false,
            warmup_margin_k: false,
            adaptive_short_gap: false,
            palette_subchunk: false,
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

/// Exact bit-budget breakdown across header and payload categories.
#[derive(Debug, Clone, Default)]
pub struct BitBreakdown {
    pub chunk_hdr_bits: usize,
    pub sc_mode_bits: usize,
    pub mask_bits: usize,
    pub bg_meta_bits: usize,
    pub float_meta_bits: usize,
    pub pass_hdr_bits: usize,
    pub corner_bits: usize,
    pub k_hdr_bits: usize,
    pub residual_bits: usize,
    pub raw_bits: usize,
}

impl BitBreakdown {
    pub fn add_assign(&mut self, other: &Self) {
        self.chunk_hdr_bits += other.chunk_hdr_bits;
        self.sc_mode_bits += other.sc_mode_bits;
        self.mask_bits += other.mask_bits;
        self.bg_meta_bits += other.bg_meta_bits;
        self.float_meta_bits += other.float_meta_bits;
        self.pass_hdr_bits += other.pass_hdr_bits;
        self.corner_bits += other.corner_bits;
        self.k_hdr_bits += other.k_hdr_bits;
        self.residual_bits += other.residual_bits;
        self.raw_bits += other.raw_bits;
    }

    pub fn non_payload_header_bits(&self) -> usize {
        self.chunk_hdr_bits
            + self.sc_mode_bits
            + self.bg_meta_bits
            + self.float_meta_bits
            + self.pass_hdr_bits
            + self.corner_bits
            + self.k_hdr_bits
    }

    pub fn total_bits(&self) -> usize {
        self.non_payload_header_bits() + self.mask_bits + self.residual_bits + self.raw_bits
    }
}

/// Summary metadata returned alongside encoded bytes.
#[derive(Debug, Clone)]
pub struct EncodeStats {
    pub chosen_plan: DimPlan,
    pub subchunk_shape: Vec<usize>,
    pub num_subchunks: usize,
    pub mode_all_nodata: usize,
    pub mode_constant: usize,
    pub mode_raw: usize,
    pub mode_lp: usize,
    pub mode_sign_mag: usize,
    pub bits: BitBreakdown,
}

/// Compute a balanced ND sub-chunk shape fitting within `target_elems`.
pub fn compute_subchunk_shape(shape: &[usize], target_elems: usize) -> Vec<usize> {
    let mut sc = shape.to_vec();
    if sc.is_empty() || target_elems == usize::MAX {
        return sc;
    }
    let target = target_elems.max(1);
    loop {
        let mut prod: u128 = 1;
        for &d in &sc {
            prod = prod.saturating_mul(d as u128);
        }
        if prod <= target as u128 {
            break;
        }
        // Halve the largest dimension (keeping short axes <= 4 intact while larger axes exist).
        let mut best_axis = 0usize;
        let mut best_len = 0usize;
        for (i, &d) in sc.iter().enumerate() {
            if d > best_len {
                best_len = d;
                best_axis = i;
            }
        }
        if best_len <= 1 {
            break;
        }
        sc[best_axis] = best_len.div_ceil(2);
    }
    sc
}

fn mad_rho_from_samples(global_vals: &mut [f64], axis_diffs: &mut [Vec<f64>]) -> Vec<f64> {
    let ndim = axis_diffs.len();
    let mut rhos = vec![0.0f64; ndim];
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
    for d in 0..ndim {
        let diffs = &mut axis_diffs[d];
        if diffs.len() < 4 {
            rhos[d] = 0.0;
            continue;
        }
        diffs.sort_by(|a, b| a.total_cmp(b));
        let diff_scale = diffs[(diffs.len() * 6) / 10];
        let ratio = diff_scale / mad_global;
        rhos[d] = (1.0 - 0.5 * ratio * ratio).clamp(0.0, 1.0);
    }
    rhos
}

/// Fast strided robust lag-1 correlation probe (median absolute difference ratio) to guide
/// correlation-aware sub-chunk shaping without being distorted by unmasked clouds or absorption lines.
fn probe_axis_correlations(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    strides: &[usize],
    nodata: NodataValue,
    mag_corr_probe: bool,
) -> Vec<f64> {
    let ndim = shape.len();
    let num_elems: usize = shape.iter().product();
    if ndim <= 1 || num_elems == 0 {
        return vec![0.0f64; ndim];
    }

    const MAX_PROBES: usize = 4096;
    let step = (num_elems / MAX_PROBES).max(1);

    let mut global_vals: Vec<f64> = Vec::with_capacity(MAX_PROBES.min(num_elems));
    let mut axis_diffs: Vec<Vec<f64>> = (0..ndim)
        .map(|_| Vec::with_capacity(MAX_PROBES.min(num_elems)))
        .collect();

    let want_mag = mag_corr_probe && dtype.is_float();
    let mag_mask = if dtype.is_float() {
        (1u64 << (dtype.bit_width() - 1)) - 1
    } else {
        0
    };
    let mut global_mags: Vec<f64> = if want_mag {
        Vec::with_capacity(MAX_PROBES.min(num_elems))
    } else {
        Vec::new()
    };
    let mut axis_mag_diffs: Vec<Vec<f64>> = if want_mag {
        (0..ndim)
            .map(|_| Vec::with_capacity(MAX_PROBES.min(num_elems)))
            .collect()
    } else {
        Vec::new()
    };
    let mut n_neg = 0usize;
    let mut n_pos = 0usize;

    let read_val_and_mag = |idx: usize| -> Option<(f64, f64)> {
        let raw = read_raw_element(data, dtype, idx);
        if nodata.is_nodata_raw(dtype, raw) {
            return None;
        }
        match dtype {
            Dtype::F32 => {
                let f = f32::from_bits(raw as u32) as f64;
                if !f.is_finite() {
                    return None;
                }
                Some((f, (raw & mag_mask) as f64))
            }
            Dtype::F64 => {
                let f = f64::from_bits(raw);
                if !f.is_finite() {
                    return None;
                }
                Some((f, (raw & mag_mask) as f64))
            }
            _ => Some((int_raw_to_signed(dtype, raw) as f64, 0.0)),
        }
    };

    let mut coord = vec![0usize; ndim];
    let mut idx = 0usize;
    while idx < num_elems {
        if let Some((x, mx)) = read_val_and_mag(idx) {
            global_vals.push(x);
            if want_mag {
                global_mags.push(mx);
                if x < 0.0 {
                    n_neg += 1;
                } else if x > 0.0 {
                    n_pos += 1;
                }
            }
            let mut rem = idx;
            for d in 0..ndim {
                coord[d] = rem / strides[d];
                rem %= strides[d];
            }
            for d in 0..ndim {
                if coord[d] + 1 < shape[d]
                    && let Some((y, my)) = read_val_and_mag(idx + strides[d])
                {
                    axis_diffs[d].push((y - x).abs());
                    if want_mag {
                        axis_mag_diffs[d].push((my - mx).abs());
                    }
                }
            }
        }
        idx += step;
    }

    let mut rhos = mad_rho_from_samples(&mut global_vals, &mut axis_diffs);
    if want_mag && n_neg * 10 >= global_mags.len() && n_pos * 10 >= global_mags.len() {
        let mag_rhos = mad_rho_from_samples(&mut global_mags, &mut axis_mag_diffs);
        for d in 0..ndim {
            rhos[d] = rhos[d].max(mag_rhos[d]);
        }
    }
    rhos
}

/// Correlation-aware ND sub-chunk sizing: shrinks uncorrelated axes toward 1 and preserves
/// highly correlated axes at longer lengths inside the `target_elems` L1 budget.
pub fn compute_subchunk_shape_corr_aware(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    target_elems: usize,
) -> Vec<usize> {
    compute_subchunk_shape_corr_aware_inner(data, dtype, shape, nodata, target_elems, false)
}

fn compute_subchunk_shape_corr_aware_inner(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    target_elems: usize,
    mag_corr_probe: bool,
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
    let rhos = probe_axis_correlations(data, dtype, shape, &strides, nodata, mag_corr_probe);

    // Compute per-axis desired relative length scale from |rho_d|.
    let mut weights = vec![1.0f64; ndim];
    for d in 0..ndim {
        let r = rhos[d].abs();
        if r < 0.15 {
            // Weakly correlated / noisy axis (e.g. embedding dims): shrink aggressively toward 1.
            weights[d] = 0.05;
        } else {
            let rc = r.clamp(0.15, 0.998);
            weights[d] = (1.0 / (1.0 - rc)).sqrt();
        }
    }

    let target = target_elems.max(1) as u128;
    let mut sc = shape.to_vec();
    loop {
        let prod: u128 = sc.iter().map(|&d| d as u128).product();
        if prod <= target {
            break;
        }
        let mut best_axis = None;
        let mut best_score = -1.0f64;
        for d in 0..ndim {
            if sc[d] <= 1 {
                continue;
            }
            let mut score = (sc[d] as f64) / weights[d];
            if shape[d] <= 8 && rhos[d].abs() >= 0.20 {
                score *= 0.1;
            }
            if score > best_score {
                best_score = score;
                best_axis = Some(d);
            }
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
    Homogeneous(Ar2Coefs, i32, Ma2Coefs),
    Channel(Vec<i32>), // length = axis_len - 1, entry c-1 is d0[c]
}

#[derive(Debug, Clone)]
struct PassHeader {
    axis_len: usize,
    has_undiff: bool,
    use_delta: bool,
    body: BodyPass,
    undiff_coefs: Option<Ar2Coefs>,
    undiff_a1: i32,
    undiff_ma: Ma2Coefs,
}

fn layer_counts(vals: &[i64], valid: &[bool], eff_width: u32) -> ([u64; 65], usize) {
    let mut counts = [0u64; 65];
    let mut n_valid = 0usize;
    for (&v, &ok) in vals.iter().zip(valid.iter()) {
        if ok {
            let d = signed_bit_depth(v).min(eff_width) as usize;
            counts[d] += 1;
            n_valid += 1;
        }
    }
    (counts, n_valid)
}

fn coef_bit_cost(coefs: Ar2Coefs, shift: u32) -> u64 {
    if coefs.c1 == 0 && coefs.c2 == 0 {
        return 1;
    }
    let k = shift.saturating_sub(1);
    let w1 = shift + 2;
    let w2 = shift + 1;
    let d1 = signed_bit_depth(coefs.c1 as i64).min(w1);
    let d2 = signed_bit_depth(coefs.c2 as i64).min(w2);
    1 + crate::subexp::signed_subexp_len(d1, k, w1) as u64
        + crate::subexp::signed_subexp_len(d2, k, w2) as u64
}

fn write_ar2_coefs(writer: &mut BitWriter, coefs: Option<Ar2Coefs>, shift: u32) {
    match coefs {
        None => writer.write_bit(false),
        Some(c) if c.c1 == 0 && c.c2 == 0 => writer.write_bit(false),
        Some(c) => {
            writer.write_bit(true);
            let k = shift.saturating_sub(1);
            write_signed_subexp(writer, c.c1 as i64, k, shift + 2);
            write_signed_subexp(writer, c.c2 as i64, k, shift + 1);
        }
    }
}

fn read_ar2_coefs(reader: &mut BitReader<'_>, shift: u32) -> Result<Ar2Coefs, LpcodecError> {
    if !reader.read_bit()? {
        return Ok(Ar2Coefs::default());
    }
    let k = shift.saturating_sub(1);
    let c1 = read_signed_subexp(reader, k, shift + 2)? as i32;
    let c2 = read_signed_subexp(reader, k, shift + 1)? as i32;
    Ok(sanitize_ar2(c1, c2, shift))
}

fn ma_bit_cost(ma: Ma2Coefs, ma_order: usize, shift: u32) -> u64 {
    if ma_order == 0 {
        return 0;
    }
    if ma.is_zero() {
        return 1;
    }
    let k = shift.saturating_sub(1);
    let w1 = shift + 2;
    let d1 = signed_bit_depth(ma.t1 as i64).min(w1);
    if ma_order == 1 {
        1 + crate::subexp::signed_subexp_len(d1, k, w1) as u64
    } else {
        let w2 = shift + 1;
        let d2 = signed_bit_depth(ma.t2 as i64).min(w2);
        1 + crate::subexp::signed_subexp_len(d1, k, w1) as u64
            + crate::subexp::signed_subexp_len(d2, k, w2) as u64
    }
}

fn write_ma_coefs(writer: &mut BitWriter, ma: Ma2Coefs, ma_order: usize, shift: u32) {
    if ma_order == 0 {
        return;
    }
    if ma.is_zero() {
        writer.write_bit(false);
        return;
    }
    writer.write_bit(true);
    let k = shift.saturating_sub(1);
    write_signed_subexp(writer, ma.t1 as i64, k, shift + 2);
    if ma_order >= 2 {
        write_signed_subexp(writer, ma.t2 as i64, k, shift + 1);
    }
}

fn read_ma_coefs(
    reader: &mut BitReader<'_>,
    ma_order: usize,
    shift: u32,
) -> Result<Ma2Coefs, LpcodecError> {
    if ma_order == 0 || !reader.read_bit()? {
        return Ok(Ma2Coefs::default());
    }
    let k = shift.saturating_sub(1);
    let t1 = read_signed_subexp(reader, k, shift + 2)? as i32;
    let t2 = if ma_order >= 2 {
        read_signed_subexp(reader, k, shift + 1)? as i32
    } else {
        0
    };
    Ok(sanitize_ma2(t1, t2, shift))
}

fn explicit_a1_bit_cost(coefs: Ar2Coefs, a1: i32, startup: StartupMode, shift: u32) -> u64 {
    if startup != StartupMode::Explicit1Lag || (coefs.c1 == 0 && coefs.c2 == 0) {
        return 0;
    }
    let sd = stepdown_ar2_to_ar1(coefs, shift);
    let da1 = sanitize_ar1_1lag(a1, shift) - sd;
    if da1 == 0 {
        1
    } else {
        let w = shift + 2;
        let k = 2.min(w - 1);
        let d = signed_bit_depth(da1 as i64).min(w);
        1 + crate::subexp::signed_subexp_len(d, k, w) as u64
    }
}

fn write_explicit_a1(
    writer: &mut BitWriter,
    coefs: Option<Ar2Coefs>,
    a1: i32,
    startup: StartupMode,
    shift: u32,
) {
    if startup != StartupMode::Explicit1Lag {
        return;
    }
    let Some(c) = coefs else {
        return;
    };
    if c.c1 == 0 && c.c2 == 0 {
        return;
    }
    let sd = stepdown_ar2_to_ar1(c, shift);
    let da1 = sanitize_ar1_1lag(a1, shift) - sd;
    if da1 == 0 {
        writer.write_bit(false);
    } else {
        writer.write_bit(true);
        let w = shift + 2;
        let k = 2.min(w - 1);
        write_signed_subexp(writer, da1 as i64, k, w);
    }
}

fn read_explicit_a1(
    reader: &mut BitReader<'_>,
    coefs: Ar2Coefs,
    startup: StartupMode,
    shift: u32,
) -> Result<i32, LpcodecError> {
    let sd = stepdown_ar2_to_ar1(coefs, shift);
    if startup != StartupMode::Explicit1Lag || (coefs.c1 == 0 && coefs.c2 == 0) {
        return Ok(sd);
    }
    if !reader.read_bit()? {
        return Ok(sd);
    }
    let w = shift + 2;
    let k = 2.min(w - 1);
    let da1 = read_signed_subexp(reader, k, w)? as i32;
    Ok(sanitize_ar1_1lag(sd.saturating_add(da1), shift))
}

/// Apply forward pure AR(2) / ARMA(2,2) pass in-place on `layer` along axis `p` of `eff_shape`.
#[allow(clippy::too_many_arguments)]
fn apply_ar2_forward_layer(
    layer: &mut Layer,
    eff_shape: &[usize],
    p: usize,
    coefs: Ar2Coefs,
    a1: i32,
    startup: StartupMode,
    ma: Ma2Coefs,
    shift: u32,
    eff_width: u32,
    shadow: ShadowMode,
) {
    if coefs.c1 == 0 && coefs.c2 == 0 && ma.is_zero() {
        return;
    }
    let axis_len = eff_shape[p];
    let inner: usize = eff_shape[p + 1..].iter().product();
    let block = axis_len * inner;
    let outer = layer.vals.len() / block;
    for o in 0..outer {
        let base = o * block;
        for i in 0..inner {
            let mut st =
                Ar2State::with_startup(coefs, a1, startup, ma, shift, eff_width, shadow);
            for t in 0..axis_len {
                let idx = base + t * inner + i;
                if layer.valid[idx] {
                    layer.vals[idx] = st.encode_valid(layer.vals[idx]);
                } else {
                    st.on_nodata();
                }
            }
        }
    }
}

/// Apply inverse pure AR(2) / ARMA(2,2) pass in-place on `layer` along axis `p` of `eff_shape`.
#[allow(clippy::too_many_arguments)]
fn apply_ar2_inverse_layer(
    layer: &mut Layer,
    eff_shape: &[usize],
    p: usize,
    coefs: Ar2Coefs,
    a1: i32,
    startup: StartupMode,
    ma: Ma2Coefs,
    shift: u32,
    eff_width: u32,
    shadow: ShadowMode,
) {
    if coefs.c1 == 0 && coefs.c2 == 0 && ma.is_zero() {
        return;
    }
    let axis_len = eff_shape[p];
    let inner: usize = eff_shape[p + 1..].iter().product();
    let block = axis_len * inner;
    let outer = layer.vals.len() / block;
    for o in 0..outer {
        let base = o * block;
        for i in 0..inner {
            let mut st =
                Ar2State::with_startup(coefs, a1, startup, ma, shift, eff_width, shadow);
            for t in 0..axis_len {
                let idx = base + t * inner + i;
                if layer.valid[idx] {
                    layer.vals[idx] = st.decode_valid(layer.vals[idx]);
                } else {
                    st.on_nodata();
                }
            }
        }
    }
}

/// Collect fibers from `layers` along axis `p` for ARMA fitting (capped to keep fitting fast).
fn collect_body_fibers(
    layers: &[Layer],
    eff_shape: &[usize],
    p: usize,
) -> Vec<(Vec<i64>, Vec<bool>)> {
    let axis_len = eff_shape[p];
    let inner: usize = eff_shape[p + 1..].iter().product();
    let block = axis_len * inner;
    let mut fibers = Vec::new();
    for layer in layers {
        let outer = layer.vals.len() / block;
        for o in 0..outer {
            let base = o * block;
            for i in 0..inner {
                let mut fv = Vec::with_capacity(axis_len);
                let mut fm = Vec::with_capacity(axis_len);
                for t in 0..axis_len {
                    let idx = base + t * inner + i;
                    fv.push(layer.vals[idx]);
                    fm.push(layer.valid[idx]);
                }
                fibers.push((fv, fm));
            }
        }
    }
    fibers
}

/// Collect first-order delta fibers from `undiff` along its leading axis for ARMA fitting.
fn collect_delta_fibers(
    undiff: &Layer,
    axis_len: usize,
    tail_len: usize,
    eff_width: u32,
) -> Vec<(Vec<i64>, Vec<bool>)> {
    let mut fibers = Vec::with_capacity(tail_len);
    for i in 0..tail_len {
        let mut dv = Vec::with_capacity(axis_len.saturating_sub(1));
        let mut dm = Vec::with_capacity(axis_len.saturating_sub(1));
        let mut prev: Option<(usize, i64)> = None;
        for t in 0..axis_len {
            let idx = t * tail_len + i;
            if undiff.valid[idx] {
                if let Some((pt, pv)) = prev {
                    if t == pt + 1 {
                        dv.push(wrap_sub(undiff.vals[idx], pv, eff_width));
                        dm.push(true);
                    } else {
                        dv.push(0);
                        dm.push(false);
                    }
                }
                prev = Some((t, undiff.vals[idx]));
            } else if prev.is_some() {
                dv.push(0);
                dm.push(false);
            }
        }
        if dv.len() >= 4 {
            fibers.push((dv, dm));
        }
    }
    fibers
}

/// Fit shared pure AR(2) candidate coefficients across all layers along axis `p` of `eff_shape`.
fn fit_body_ar2_cands(
    layers: &[Layer],
    eff_shape: &[usize],
    p: usize,
    shift: u32,
    interp_1gap: bool,
    short_axis_ar1: bool,
    robust_ols: bool,
) -> Vec<Ar2Coefs> {
    let axis_len = eff_shape[p];
    if axis_len < 2 || (axis_len < 3 && !short_axis_ar1) {
        return vec![Ar2Coefs::default()];
    }
    let inner: usize = eff_shape[p + 1..].iter().product();
    let block = axis_len * inner;
    let mut gram = Ar2Gram::new();
    let mut g1 = Ar1Gram::new();
    let mut fvals = vec![0i64; axis_len];
    let mut fvalid = vec![false; axis_len];
    for layer in layers {
        let outer = layer.vals.len() / block;
        for o in 0..outer {
            let base = o * block;
            for i in 0..inner {
                for t in 0..axis_len {
                    let idx = base + t * inner + i;
                    fvals[t] = layer.vals[idx];
                    fvalid[t] = layer.valid[idx];
                }
                if axis_len >= 3 {
                    gram.push_fiber(&fvals, &fvalid, interp_1gap);
                }
                if short_axis_ar1 {
                    g1.push_fiber_all_pairs(&fvals, &fvalid);
                }
            }
        }
    }
    let mut cands = Vec::with_capacity(3);
    if axis_len >= 3 && gram.count() >= 2 {
        let c_ols = gram.solve(shift);
        cands.push(c_ols);
        if robust_ols {
            let c_rob = gram.solve_robust(shift);
            if c_rob != c_ols {
                cands.push(c_rob);
            }
        }
    } else if short_axis_ar1 && g1.count() >= 2 {
        let c_ols = Ar2Coefs {
            c1: g1.solve(shift, false),
            c2: 0,
        };
        cands.push(c_ols);
        if robust_ols {
            let c_rob = Ar2Coefs {
                c1: g1.solve_robust(shift, false),
                c2: 0,
            };
            if c_rob != c_ols {
                cands.push(c_rob);
            }
        }
    } else {
        cands.push(Ar2Coefs::default());
    }
    if cands.iter().all(|c| c.c1 != 0 || c.c2 != 0) {
        cands.push(Ar2Coefs::default());
    }
    cands
}

/// Fit explicit 1-lag `a1` on strictly 1-lag body transitions along axis `p`.
fn fit_body_1lag_a1(layers: &[Layer], eff_shape: &[usize], p: usize, shift: u32) -> Option<i32> {
    let axis_len = eff_shape[p];
    if axis_len < 2 {
        return None;
    }
    let inner: usize = eff_shape[p + 1..].iter().product();
    let block = axis_len * inner;
    let mut g1 = Ar1Gram::new();
    let mut fvals = vec![0i64; axis_len];
    let mut fvalid = vec![false; axis_len];
    for layer in layers {
        let outer = layer.vals.len() / block;
        for o in 0..outer {
            let base = o * block;
            for i in 0..inner {
                for t in 0..axis_len {
                    let idx = base + t * inner + i;
                    fvals[t] = layer.vals[idx];
                    fvalid[t] = layer.valid[idx];
                }
                g1.push_fiber_1lag_only(&fvals, &fvalid);
            }
        }
    }
    if g1.count() >= 4 {
        Some(g1.solve(shift, false))
    } else {
        None
    }
}

/// Fit per-slice cross-gain `d0[1..C]` on the last axis `p == m - 1` across `layers`.
fn fit_channel_gains(layers: &[Layer], c_len: usize, shift: u32) -> Vec<i32> {
    let mut gains = vec![0i32; c_len - 1];
    let mut prev_v = Vec::new();
    let mut prev_m = Vec::new();
    let mut cur_v = Vec::new();
    let mut cur_m = Vec::new();
    for c in 1..c_len {
        prev_v.clear();
        prev_m.clear();
        cur_v.clear();
        cur_m.clear();
        for layer in layers {
            let outer = layer.vals.len() / c_len;
            for o in 0..outer {
                let base = o * c_len;
                prev_v.push(layer.vals[base + c - 1]);
                prev_m.push(layer.valid[base + c - 1]);
                cur_v.push(layer.vals[base + c]);
                cur_m.push(layer.valid[base + c]);
            }
        }
        gains[c - 1] = fit_cross_gain(&prev_v, &prev_m, &cur_v, &cur_m, shift);
    }
    gains
}

fn apply_channel_forward_layer(
    layer: &mut Layer,
    c_len: usize,
    gains: &[i32],
    shift: u32,
    eff_width: u32,
) {
    let outer = layer.vals.len() / c_len;
    for o in 0..outer {
        let base = o * c_len;
        for c in (1..c_len).rev() {
            let g = gains[c - 1];
            if g != 0 && layer.valid[base + c] && layer.valid[base + c - 1] {
                let pred = predict_gain(layer.vals[base + c - 1], g, shift, eff_width);
                layer.vals[base + c] = wrap_sub(layer.vals[base + c], pred, eff_width);
            }
        }
    }
}

fn apply_channel_inverse_layer(
    layer: &mut Layer,
    c_len: usize,
    gains: &[i32],
    shift: u32,
    eff_width: u32,
) {
    let outer = layer.vals.len() / c_len;
    for o in 0..outer {
        let base = o * c_len;
        for c in 1..c_len {
            let g = gains[c - 1];
            if g != 0 && layer.valid[base + c] && layer.valid[base + c - 1] {
                let pred = predict_gain(layer.vals[base + c - 1], g, shift, eff_width);
                layer.vals[base + c] = wrap_add(layer.vals[base + c], pred, eff_width);
            }
        }
    }
}

/// Fit delta-domain AR(2) candidate coefficients for `undiff` along its leading axis `eff_shape[p]`.
fn fit_undiff_delta_ar2_cands(
    undiff: &Layer,
    axis_len: usize,
    tail_len: usize,
    shift: u32,
    eff_width: u32,
    interp_1gap: bool,
    short_axis_ar1: bool,
    robust_ols: bool,
) -> Vec<Ar2Coefs> {
    if axis_len < 3 || (axis_len < 4 && !short_axis_ar1) {
        return vec![Ar2Coefs::default()];
    }
    let min_elems = if short_axis_ar1 && axis_len == 3 { 9 } else { 16 };
    if axis_len * tail_len < min_elems {
        return vec![Ar2Coefs::default()];
    }
    let mut gram = Ar2Gram::new();
    let mut g1 = Ar1Gram::new();
    let mut fvals = vec![0i64; axis_len];
    let mut fvalid = vec![false; axis_len];
    for i in 0..tail_len {
        for t in 0..axis_len {
            let idx = t * tail_len + i;
            fvals[t] = undiff.vals[idx];
            fvalid[t] = undiff.valid[idx];
        }
        if axis_len >= 4 {
            gram.push_delta_fiber(&fvals, &fvalid, eff_width, interp_1gap);
        }
        if short_axis_ar1 {
            g1.push_delta_fiber_all_pairs(&fvals, &fvalid, eff_width);
        }
    }
    let mut cands = Vec::with_capacity(3);
    if axis_len >= 4 && gram.count() >= 2 {
        let c_ols = gram.solve(shift);
        cands.push(c_ols);
        if robust_ols {
            let c_rob = gram.solve_robust(shift);
            if c_rob != c_ols {
                cands.push(c_rob);
            }
        }
    } else if short_axis_ar1 && g1.count() >= 2 {
        let c_ols = Ar2Coefs {
            c1: g1.solve(shift, true),
            c2: 0,
        };
        cands.push(c_ols);
        if robust_ols {
            let c_rob = Ar2Coefs {
                c1: g1.solve_robust(shift, true),
                c2: 0,
            };
            if c_rob != c_ols {
                cands.push(c_rob);
            }
        }
    } else {
        cands.push(Ar2Coefs::default());
    }
    cands
}

/// Fit explicit 1-lag delta `a1` on strictly 1-lag delta transitions.
fn fit_delta_1lag_a1(
    undiff: &Layer,
    axis_len: usize,
    tail_len: usize,
    shift: u32,
    eff_width: u32,
) -> Option<i32> {
    if axis_len < 3 {
        return None;
    }
    let mut g1 = Ar1Gram::new();
    let mut fvals = vec![0i64; axis_len];
    let mut fvalid = vec![false; axis_len];
    for i in 0..tail_len {
        for t in 0..axis_len {
            let idx = t * tail_len + i;
            fvals[t] = undiff.vals[idx];
            fvalid[t] = undiff.valid[idx];
        }
        g1.push_delta_fiber_1lag_only(&fvals, &fvalid, eff_width);
    }
    if g1.count() >= 4 {
        Some(g1.solve(shift, true))
    } else {
        None
    }
}

/// Peel `undiff` (leading axis length `axis_len`, inner stride `tail_len`) into
/// `(next_undiff, body_p)` using Anchor + Delta + ARMA(2,2) / AR(2).
#[allow(clippy::too_many_arguments)]
fn peel_undiff_forward(
    undiff: &Layer,
    p: usize,
    axis_len: usize,
    tail_len: usize,
    coefs: Ar2Coefs,
    a1: i32,
    startup: StartupMode,
    ma: Ma2Coefs,
    shift: u32,
    eff_width: u32,
    shadow: ShadowMode,
) -> (Layer, Layer) {
    let mut next_vals = vec![0i64; tail_len];
    let mut next_valid = vec![false; tail_len];
    let mut body_vals = vec![0i64; axis_len * tail_len];
    let mut body_valid = vec![false; axis_len * tail_len];

    for i in 0..tail_len {
        let mut first_t = None;
        for t in 0..axis_len {
            if undiff.valid[t * tail_len + i] {
                first_t = Some(t);
                break;
            }
        }
        let Some(t0) = first_t else {
            continue;
        };
        let anchor = undiff.vals[t0 * tail_len + i];
        next_vals[i] = anchor;
        next_valid[i] = true;
        let mut st =
            DeltaAr2State::with_startup(anchor, coefs, a1, startup, ma, shift, eff_width, shadow);
        for t in (t0 + 1)..axis_len {
            let idx = t * tail_len + i;
            if undiff.valid[idx] {
                body_vals[idx] = st.encode_valid(undiff.vals[idx]);
                body_valid[idx] = true;
            } else {
                st.on_nodata();
            }
        }
    }

    let next_undiff = Layer {
        start_axis: p + 1,
        vals: next_vals,
        valid: next_valid,
    };
    let body_p = Layer {
        start_axis: p,
        vals: body_vals,
        valid: body_valid,
    };
    (next_undiff, body_p)
}

/// Invert `peel_undiff_forward`, reconstructing `prev_undiff` from `(next_undiff, body_p)`
/// using the known validity mask `prev_valid`.
#[allow(clippy::too_many_arguments)]
fn peel_undiff_inverse(
    next_undiff: &Layer,
    body_p: &Layer,
    prev_valid: Vec<bool>,
    p: usize,
    axis_len: usize,
    tail_len: usize,
    coefs: Ar2Coefs,
    a1: i32,
    startup: StartupMode,
    ma: Ma2Coefs,
    shift: u32,
    eff_width: u32,
    shadow: ShadowMode,
) -> Layer {
    let mut prev_vals = vec![0i64; axis_len * tail_len];
    for i in 0..tail_len {
        if !next_undiff.valid[i] {
            continue;
        }
        let mut first_t = None;
        for t in 0..axis_len {
            if prev_valid[t * tail_len + i] {
                first_t = Some(t);
                break;
            }
        }
        let Some(t0) = first_t else {
            continue;
        };
        let anchor = next_undiff.vals[i];
        prev_vals[t0 * tail_len + i] = anchor;
        let mut st =
            DeltaAr2State::with_startup(anchor, coefs, a1, startup, ma, shift, eff_width, shadow);
        for t in (t0 + 1)..axis_len {
            let idx = t * tail_len + i;
            if prev_valid[idx] {
                prev_vals[idx] = st.decode_valid(body_p.vals[idx]);
            } else {
                st.on_nodata();
            }
        }
    }
    Layer {
        start_axis: p,
        vals: prev_vals,
        valid: prev_valid,
    }
}

/// Deterministic multi-axis 0-lag boundary / gap-jump mask over `layer_valid` (shape `eff_shape[start_axis..]`).
/// Returns `Some(margin)` iff both margin (`true`) and interior (`false`) have sufficient valid samples.
fn compute_layer_margin_mask(
    layer_valid: &[bool],
    start_axis: usize,
    eff_shape: &[usize],
    headers: &[PassHeader],
) -> Option<Vec<bool>> {
    let lshape = &eff_shape[start_axis..];
    if lshape.is_empty() || layer_valid.len() < 32 {
        return None;
    }
    let d_len = lshape.len();
    let mut active = vec![false; d_len];
    for lp in 0..d_len {
        let p = start_axis + lp;
        let hdr = &headers[p];
        if hdr.axis_len <= 1 {
            continue;
        }
        if lp == 0 {
            active[lp] = hdr.use_delta
                || hdr
                    .undiff_coefs
                    .is_some_and(|c| c.c1 != 0 || c.c2 != 0)
                || !hdr.undiff_ma.is_zero();
        } else {
            active[lp] = matches!(
                hdr.body,
                BodyPass::Homogeneous(c, _, ma) if c.c1 != 0 || c.c2 != 0 || !ma.is_zero()
            );
        }
    }
    if !active.iter().any(|&a| a) {
        return None;
    }
    let strides = compute_strides(lshape);
    let mut margin = vec![false; layer_valid.len()];
    let mut coord = vec![0usize; d_len];
    let mut n_margin = 0usize;
    let mut n_interior = 0usize;
    for (idx, &ok) in layer_valid.iter().enumerate() {
        if ok {
            let mut is_m = false;
            for lp in 0..d_len {
                if active[lp] && (coord[lp] == 0 || !layer_valid[idx - strides[lp]]) {
                    is_m = true;
                    break;
                }
            }
            if is_m {
                margin[idx] = true;
                n_margin += 1;
            } else {
                n_interior += 1;
            }
        }
        for lp in (0..d_len).rev() {
            coord[lp] += 1;
            if coord[lp] < lshape[lp] {
                break;
            }
            coord[lp] = 0;
        }
    }
    if n_margin >= 4 && n_interior >= 16 {
        Some(margin)
    } else {
        None
    }
}

/// Bit cost of delta-coding `dk = k_cur - k_prev` for per-slice `k[c]`.
#[inline]
fn slice_k_delta_len(dk: i64, k_hdr_bits: u32) -> u64 {
    let w = (k_hdr_bits + 1).max(2);
    let d = signed_bit_depth(dk).min(w);
    crate::subexp::signed_subexp_len(d, 1.min(w - 1), w) as u64
}

/// Layer residual `k`-grouping mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SliceKMode {
    Single,
    LastAxis,
    FirstAxis,
}

/// Evaluate the bit cost of encoding one layer with single `k`, per-slice `k` on the last axis,
/// or per-slice `k` on the layer's leading axis (`layer.start_axis`), and (when `allow_rice`)
/// `Subexp(k)` vs `Rice(k)+Esc16`.
fn choose_layer_entropy(
    layer: &Layer,
    eff_shape: &[usize],
    eff_width: u32,
    k_min_eff: u32,
    allow_per_slice_k: bool,
    allow_rice: bool,
) -> (bool, SliceKMode, Vec<u32>, u64) {
    let k_hdr = k_header_bits(eff_width, k_min_eff);
    let rice_hdr_bits: u64 = if allow_rice { 1 } else { 0 };
    let layer_shape = &eff_shape[layer.start_axis..];
    let first_len = layer_shape.first().copied().unwrap_or(1);
    let last_len = layer_shape.last().copied().unwrap_or(1);
    let can_last = allow_per_slice_k && last_len >= 2 && last_len <= MAX_PER_SLICE_K;
    let can_first =
        allow_per_slice_k && layer_shape.len() >= 2 && first_len >= 2 && first_len <= MAX_PER_SLICE_K;
    let mode_hdr_bits: u64 = rice_hdr_bits
        + if can_last && can_first {
            2
        } else if can_last || can_first {
            1
        } else {
            0
        };

    if !allow_rice {
        let (counts, n_valid) = layer_counts(&layer.vals, &layer.valid, eff_width);
        if n_valid == 0 {
            return (false, SliceKMode::Single, vec![k_min_eff], 0);
        }
        let (single_k, single_body) = best_signed_subexp_k(&counts, eff_width, k_min_eff);
        let mut best_mode = SliceKMode::Single;
        let mut best_ks = vec![single_k];
        let mut best_total = mode_hdr_bits + k_hdr as u64 + single_body;

        let mut s_counts = [0u64; 65];
        if can_last {
            let outer = layer.vals.len() / last_len;
            let mut slice_ks = vec![k_min_eff; last_len];
            let mut total = mode_hdr_bits;
            let mut prev_k: Option<u32> = None;
            for c in 0..last_len {
                s_counts.fill(0);
                let mut s_valid = 0usize;
                for o in 0..outer {
                    let idx = o * last_len + c;
                    if layer.valid[idx] {
                        let d = signed_bit_depth(layer.vals[idx]).min(eff_width) as usize;
                        s_counts[d] += 1;
                        s_valid += 1;
                    }
                }
                if s_valid > 0 {
                    let (kc, bc) = best_signed_subexp_k(&s_counts, eff_width, k_min_eff);
                    slice_ks[c] = kc;
                    let hdr_cost = match prev_k {
                        None => k_hdr as u64,
                        Some(pk) => slice_k_delta_len(kc as i64 - pk as i64, k_hdr),
                    };
                    prev_k = Some(kc);
                    total += hdr_cost + bc;
                }
            }
            if total < best_total {
                best_mode = SliceKMode::LastAxis;
                best_ks = slice_ks;
                best_total = total;
            }
        }

        if can_first {
            let inner = layer.vals.len() / first_len;
            let mut slice_ks = vec![k_min_eff; first_len];
            let mut total = mode_hdr_bits;
            let mut prev_k: Option<u32> = None;
            for s in 0..first_len {
                s_counts.fill(0);
                let mut s_valid = 0usize;
                let base = s * inner;
                for i in 0..inner {
                    let idx = base + i;
                    if layer.valid[idx] {
                        let d = signed_bit_depth(layer.vals[idx]).min(eff_width) as usize;
                        s_counts[d] += 1;
                        s_valid += 1;
                    }
                }
                if s_valid > 0 {
                    let (kc, bc) = best_signed_subexp_k(&s_counts, eff_width, k_min_eff);
                    slice_ks[s] = kc;
                    let hdr_cost = match prev_k {
                        None => k_hdr as u64,
                        Some(pk) => slice_k_delta_len(kc as i64 - pk as i64, k_hdr),
                    };
                    prev_k = Some(kc);
                    total += hdr_cost + bc;
                }
            }
            if total < best_total {
                best_mode = SliceKMode::FirstAxis;
                best_ks = slice_ks;
                best_total = total;
            }
        }

        return (false, best_mode, best_ks, best_total);
    }

    // `allow_rice == true`: evaluate both Subexp(k) and Rice(k)+Esc16 via DualEntropyHist.
    let mut hist = DualEntropyHist::new(eff_width);
    for (&v, &ok) in layer.vals.iter().zip(layer.valid.iter()) {
        if ok {
            hist.push(v);
        }
    }
    if hist.total() == 0 {
        return (false, SliceKMode::Single, vec![k_min_eff], 0);
    }
    let ((sk, sb), (rk, rb)) = hist.solve_both(k_min_eff);
    let mut best_rice = rb < sb;
    let mut best_mode = SliceKMode::Single;
    let mut best_ks = vec![if best_rice { rk } else { sk }];
    let mut best_total = mode_hdr_bits + k_hdr as u64 + sb.min(rb);

    if can_last {
        let outer = layer.vals.len() / last_len;
        let mut sub_ks = vec![k_min_eff; last_len];
        let mut rice_ks = vec![k_min_eff; last_len];
        let mut sub_tot = mode_hdr_bits;
        let mut rice_tot = mode_hdr_bits;
        let mut prev_sk: Option<u32> = None;
        let mut prev_rk: Option<u32> = None;
        for c in 0..last_len {
            hist.reset(eff_width);
            for o in 0..outer {
                let idx = o * last_len + c;
                if layer.valid[idx] {
                    hist.push(layer.vals[idx]);
                }
            }
            if hist.total() > 0 {
                let ((ck_s, cb_s), (ck_r, cb_r)) = hist.solve_both(k_min_eff);
                sub_ks[c] = ck_s;
                rice_ks[c] = ck_r;
                let sh = match prev_sk {
                    None => k_hdr as u64,
                    Some(pk) => slice_k_delta_len(ck_s as i64 - pk as i64, k_hdr),
                };
                let rh = match prev_rk {
                    None => k_hdr as u64,
                    Some(pk) => slice_k_delta_len(ck_r as i64 - pk as i64, k_hdr),
                };
                prev_sk = Some(ck_s);
                prev_rk = Some(ck_r);
                sub_tot += sh + cb_s;
                rice_tot += rh + cb_r;
            }
        }
        if sub_tot < best_total {
            best_rice = false;
            best_mode = SliceKMode::LastAxis;
            best_ks = sub_ks;
            best_total = sub_tot;
        }
        if rice_tot < best_total {
            best_rice = true;
            best_mode = SliceKMode::LastAxis;
            best_ks = rice_ks;
            best_total = rice_tot;
        }
    }

    if can_first {
        let inner = layer.vals.len() / first_len;
        let mut sub_ks = vec![k_min_eff; first_len];
        let mut rice_ks = vec![k_min_eff; first_len];
        let mut sub_tot = mode_hdr_bits;
        let mut rice_tot = mode_hdr_bits;
        let mut prev_sk: Option<u32> = None;
        let mut prev_rk: Option<u32> = None;
        for s in 0..first_len {
            hist.reset(eff_width);
            let base = s * inner;
            for i in 0..inner {
                let idx = base + i;
                if layer.valid[idx] {
                    hist.push(layer.vals[idx]);
                }
            }
            if hist.total() > 0 {
                let ((ck_s, cb_s), (ck_r, cb_r)) = hist.solve_both(k_min_eff);
                sub_ks[s] = ck_s;
                rice_ks[s] = ck_r;
                let sh = match prev_sk {
                    None => k_hdr as u64,
                    Some(pk) => slice_k_delta_len(ck_s as i64 - pk as i64, k_hdr),
                };
                let rh = match prev_rk {
                    None => k_hdr as u64,
                    Some(pk) => slice_k_delta_len(ck_r as i64 - pk as i64, k_hdr),
                };
                prev_sk = Some(ck_s);
                prev_rk = Some(ck_r);
                sub_tot += sh + cb_s;
                rice_tot += rh + cb_r;
            }
        }
        if sub_tot < best_total {
            best_rice = false;
            best_mode = SliceKMode::FirstAxis;
            best_ks = sub_ks;
            best_total = sub_tot;
        }
        if rice_tot < best_total {
            best_rice = true;
            best_mode = SliceKMode::FirstAxis;
            best_ks = rice_ks;
            best_total = rice_tot;
        }
    }

    (best_rice, best_mode, best_ks, best_total)
}

/// Helper to copy all bits written to `src` into `dst`.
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

/// Boyer-Moore majority vote over valid elements: returns `Some((bg_raw, bg_count))` if a single
/// raw bit pattern accounts for strictly more than 50% (and < 100%) of valid elements.
fn find_dominant_background(raw: &[u64], valid: &[bool]) -> Option<(u64, usize)> {
    let mut cand = 0u64;
    let mut vote = 0usize;
    let mut n_valid = 0usize;
    for (&r, &ok) in raw.iter().zip(valid.iter()) {
        if !ok {
            continue;
        }
        n_valid += 1;
        if vote == 0 {
            cand = r;
            vote = 1;
        } else if r == cand {
            vote += 1;
        } else {
            vote -= 1;
        }
    }
    if n_valid < 32 || vote == 0 {
        return None;
    }
    let mut count = 0usize;
    for (&r, &ok) in raw.iter().zip(valid.iter()) {
        if ok && r == cand {
            count += 1;
        }
    }
    if count * 2 > n_valid && count < n_valid {
        Some((cand, count))
    } else {
        None
    }
}

/// Encode the LP payload for one sub-chunk (already mapped to `vals`/`valid` in `eff_shape`)
/// into `writer` (starting after the 2-bit `SC_MODE_LP` flag).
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
    nan_payloads: &[u64],
    ulp_errs: &[i64],
    float_signs: &[bool],
    has_nodata: bool,
    config: &EncodeConfig,
    bd: &mut BitBreakdown,
    entropy_acc: Option<&mut EvalAcc>,
) {
    let b0 = writer.bit_len();
    writer.write_bit(has_nodata);
    bd.sc_mode_bits += writer.bit_len() - b0;
    if has_nodata {
        let bm = writer.bit_len();
        encode_mask(writer, nodata_valid, eff_shape, config.mask_coding);
        bd.mask_bits += writer.bit_len() - bm;
    }

    if config.dominant_bg {
        let bbg = writer.bit_len();
        if let Some(bg) = bg_raw {
            writer.write_bit(true);
            writer.write_bits(bg, dtype.bit_width());
            bd.bg_meta_bits += writer.bit_len() - bbg;
            let bm = writer.bit_len();
            encode_mask(writer, &eff_valid, eff_shape, config.mask_coding);
            bd.mask_bits += writer.bit_len() - bm;
        } else {
            writer.write_bit(false);
            bd.bg_meta_bits += writer.bit_len() - bbg;
        }
    }

    if let Some(fmeta) = float_meta {
        let bf = writer.bit_len();
        let has_nan_nodata = has_nodata && matches!(config.nodata, NodataValue::FloatNaN);
        fmeta.write(writer, dtype, has_nan_nodata);
        bd.float_meta_bits += writer.bit_len() - bf;
        if has_nan_nodata && !fmeta.all_nans_canonical {
            let br = writer.bit_len();
            let w = dtype.bit_width();
            for &bits in nan_payloads {
                writer.write_bits(bits, w);
            }
            bd.residual_bits += writer.bit_len() - br;
        }
        if fmeta.kind == FloatEncodingKind::DecimalScale && !fmeta.all_ulp_zero {
            let w = dtype.bit_width();
            let mut ucounts = [0u64; 65];
            for (&e, &ok) in ulp_errs.iter().zip(eff_valid.iter()) {
                if ok {
                    let d = signed_bit_depth(e).min(w) as usize;
                    ucounts[d] += 1;
                }
            }
            let (k_ulp, _) = best_signed_subexp_k(&ucounts, w, 0);
            let bk = writer.bit_len();
            writer.write_bits(k_ulp as u64, k_header_bits(w, 0));
            bd.k_hdr_bits += writer.bit_len() - bk;
            let br = writer.bit_len();
            for (&e, &ok) in ulp_errs.iter().zip(eff_valid.iter()) {
                if ok {
                    write_signed_subexp(writer, e, k_ulp, w);
                }
            }
            bd.residual_bits += writer.bit_len() - br;
        }
        if fmeta.kind == FloatEncodingKind::SignSplitCenteredMag {
            let bs = writer.bit_len();
            let n_fg_valid = eff_valid.iter().filter(|&&v| v).count();
            if n_fg_valid == eff_valid.len() {
                encode_mask(writer, float_signs, eff_shape, config.mask_coding);
            } else if n_fg_valid > 0 {
                encode_mask(writer, float_signs, &[n_fg_valid], config.mask_coding);
            }
            bd.mask_bits += writer.bit_len() - bs;
        }
    }

    let has_any_invalid = eff_valid.iter().any(|&v| !v);
    if config.adaptive_short_gap && has_nodata {
        if has_any_invalid && config.shadow_mode != ShadowMode::ShortGapKalman {
            let mut w_zero = BitWriter::new();
            let mut bd_zero = BitBreakdown::default();
            let mut ent_zero = entropy_acc.as_deref().map(EvalAcc::empty_like);
            encode_subchunk_lp_cascade_tail(
                &mut w_zero,
                vals.clone(),
                eff_valid.clone(),
                eff_shape,
                eff_width,
                config.shadow_mode,
                config,
                &mut bd_zero,
                ent_zero.as_mut(),
            );
            let mut w_sg = BitWriter::new();
            let mut bd_sg = BitBreakdown::default();
            let mut ent_sg = entropy_acc.as_deref().map(EvalAcc::empty_like);
            encode_subchunk_lp_cascade_tail(
                &mut w_sg,
                vals,
                eff_valid,
                eff_shape,
                eff_width,
                ShadowMode::ShortGapKalman,
                config,
                &mut bd_sg,
                ent_sg.as_mut(),
            );
            if w_sg.bit_len() < w_zero.bit_len() {
                writer.write_bit(true);
                bd.sc_mode_bits += 1;
                bd.add_assign(&bd_sg);
                if let (Some(acc), Some(ref e)) = (entropy_acc, ent_sg) {
                    acc.add_assign(e);
                }
                copy_bitwriter(writer, w_sg);
            } else {
                writer.write_bit(false);
                bd.sc_mode_bits += 1;
                bd.add_assign(&bd_zero);
                if let (Some(acc), Some(ref e)) = (entropy_acc, ent_zero) {
                    acc.add_assign(e);
                }
                copy_bitwriter(writer, w_zero);
            }
            return;
        }
        writer.write_bit(false);
        bd.sc_mode_bits += 1;
    }

    encode_subchunk_lp_cascade_tail(
        writer,
        vals,
        eff_valid,
        eff_shape,
        eff_width,
        config.shadow_mode,
        config,
        bd,
        entropy_acc,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_subchunk_lp_cascade_tail(
    writer: &mut BitWriter,
    vals: Vec<i64>,
    eff_valid: Vec<bool>,
    eff_shape: &[usize],
    eff_width: u32,
    eff_shadow: ShadowMode,
    config: &EncodeConfig,
    bd: &mut BitBreakdown,
    mut entropy_acc: Option<&mut EvalAcc>,
) {
    let m = eff_shape.len();
    let shift = config.coef_shift;
    let ma_order = config.kalman_ma.order();
    let startup = config.startup_mode;
    let k_min_eff = config.k_min.min(eff_width - 1);
    let k_hdr_bits = k_header_bits(eff_width, k_min_eff);

    let mut undiff: Option<Layer> = Some(Layer {
        start_axis: 0,
        vals,
        valid: eff_valid,
    });
    let mut diff_layers: Vec<Layer> = Vec::new();
    let mut headers: Vec<PassHeader> = Vec::with_capacity(m);

    for p in 0..m {
        let axis_len = eff_shape[p];
        let tail_len: usize = eff_shape[p + 1..].iter().product();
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
                undiff_a1: 0,
                undiff_ma: Ma2Coefs::default(),
            });
            continue;
        }

        // Helper to fit homogeneous AR(2) vs steady-state Kalman ARMA(2, ma_order) on `diff_layers`.
        let fit_best_body_homo = |layers: &[Layer]| -> (Ar2Coefs, i32, Ma2Coefs, Vec<Layer>, u64) {
            let eval_homo = |c: Ar2Coefs, a1: i32, ma: Ma2Coefs| -> (Vec<Layer>, u64) {
                let mut trial = layers.to_vec();
                for l in &mut trial {
                    apply_ar2_forward_layer(
                        l,
                        eff_shape,
                        p,
                        c,
                        a1,
                        startup,
                        ma,
                        shift,
                        eff_width,
                        eff_shadow,
                    );
                }
                let cost: u64 = coef_bit_cost(c, shift)
                    + explicit_a1_bit_cost(c, a1, startup, shift)
                    + ma_bit_cost(ma, ma_order, shift)
                    + trial
                        .iter()
                        .map(|l| {
                            choose_layer_entropy(
                                l,
                                eff_shape,
                                eff_width,
                                k_min_eff,
                                false,
                                config.enable_rice,
                            )
                            .3
                        })
                        .sum::<u64>();
                (trial, cost)
            };

            let cands = fit_body_ar2_cands(
                layers,
                eff_shape,
                p,
                shift,
                config.ols_interp_1gap,
                config.short_axis_ar1,
                config.robust_ols,
            );
            let a1_sd0 = stepdown_ar2_for_mode(cands[0], shift, startup);
            let (mut best_layers, mut best_cost) =
                eval_homo(cands[0], a1_sd0, Ma2Coefs::default());
            let mut best_ar = cands[0];
            let mut best_a1 = a1_sd0;
            let mut best_ma = Ma2Coefs::default();

            for &c in &cands[1..] {
                let a1_sd = stepdown_ar2_for_mode(c, shift, startup);
                let (trial, cost) = eval_homo(c, a1_sd, Ma2Coefs::default());
                let better = if c.c1 == 0 && c.c2 == 0 {
                    cost <= best_cost
                } else {
                    cost < best_cost
                };
                if better {
                    best_ar = c;
                    best_a1 = a1_sd;
                    best_ma = Ma2Coefs::default();
                    best_layers = trial;
                    best_cost = cost;
                }
            }

            if startup == StartupMode::Explicit1Lag
                && (best_ar.c1 != 0 || best_ar.c2 != 0)
                && let Some(a1_fit) = fit_body_1lag_a1(layers, eff_shape, p, shift)
                && a1_fit != best_a1
            {
                let (trial, cost) = eval_homo(best_ar, a1_fit, Ma2Coefs::default());
                if cost < best_cost {
                    best_a1 = a1_fit;
                    best_layers = trial;
                    best_cost = cost;
                }
            }

            if ma_order > 0 && axis_len >= 4 {
                let fibers = collect_body_fibers(layers, eff_shape, p);
                let (c_arma, ma_arma) = fit_arma2_fibers(&fibers, ma_order, shift);
                if !ma_arma.is_zero() {
                    let a1_sd = stepdown_ar2_for_mode(c_arma, shift, startup);
                    let (trial, cost) = eval_homo(c_arma, a1_sd, ma_arma);
                    if cost < best_cost {
                        best_ar = c_arma;
                        best_a1 = a1_sd;
                        best_ma = ma_arma;
                        best_layers = trial;
                        best_cost = cost;
                    }
                }
            }
            (best_ar, best_a1, best_ma, best_layers, best_cost)
        };

        // 1. Transform already-differentiated layers along axis p.
        let can_channel = p + 1 == m
            && axis_len <= MAX_CHANNEL_SLICES
            && !diff_layers.is_empty()
            && !matches!(config.channel_mode, ChannelMode::Off);

        let body_pass = if diff_layers.is_empty() {
            BodyPass::Identity
        } else if !can_channel {
            let (coefs, a1, ma, transformed, _) = fit_best_body_homo(&diff_layers);
            diff_layers = transformed;
            if coefs.c1 == 0 && coefs.c2 == 0 && ma.is_zero() {
                BodyPass::Identity
            } else {
                BodyPass::Homogeneous(coefs, a1, ma)
            }
        } else if matches!(config.channel_mode, ChannelMode::Force) {
            let gains = fit_channel_gains(&diff_layers, axis_len, shift);
            for layer in &mut diff_layers {
                apply_channel_forward_layer(layer, axis_len, &gains, shift, eff_width);
            }
            BodyPass::Channel(gains)
        } else {
            // Auto: compare homogeneous AR(2)/ARMA vs per-slice cross-gain on `diff_layers`.
            let (coefs_h, a1_h, ma_h, trial_h, _) = fit_best_body_homo(&diff_layers);
            let cost_h: u64 = coef_bit_cost(coefs_h, shift)
                + explicit_a1_bit_cost(coefs_h, a1_h, startup, shift)
                + ma_bit_cost(ma_h, ma_order, shift)
                + trial_h
                    .iter()
                    .map(|l| {
                        choose_layer_entropy(
                            l,
                            eff_shape,
                            eff_width,
                            k_min_eff,
                            true,
                            config.enable_rice,
                        )
                        .3
                    })
                    .sum::<u64>();

            let gains = fit_channel_gains(&diff_layers, axis_len, shift);
            let mut trial_c = diff_layers.clone();
            for layer in &mut trial_c {
                apply_channel_forward_layer(layer, axis_len, &gains, shift, eff_width);
            }
            let gain_hdr: u64 = gains
                .iter()
                .map(|&g| {
                    if g == 0 {
                        1
                    } else {
                        let d = signed_bit_depth(g as i64).min(shift + 3);
                        1 + crate::subexp::signed_subexp_len(d, shift, shift + 3) as u64
                    }
                })
                .sum();
            let cost_c: u64 = gain_hdr
                + trial_c
                    .iter()
                    .map(|l| {
                        choose_layer_entropy(
                            l,
                            eff_shape,
                            eff_width,
                            k_min_eff,
                            true,
                            config.enable_rice,
                        )
                        .3
                    })
                    .sum::<u64>();

            if cost_c < cost_h {
                diff_layers = trial_c;
                BodyPass::Channel(gains)
            } else {
                diff_layers = trial_h;
                if coefs_h.c1 == 0 && coefs_h.c2 == 0 && ma_h.is_zero() {
                    BodyPass::Identity
                } else {
                    BodyPass::Homogeneous(coefs_h, a1_h, ma_h)
                }
            }
        };

        // 2. Transform undifferentiated anchor layer along axis p.
        let mut has_undiff_here = false;
        let mut use_delta = false;
        let mut undiff_coefs = None;
        let mut undiff_a1 = 0i32;
        let mut undiff_ma = Ma2Coefs::default();

        if let Some(u) = undiff.take() {
            has_undiff_here = true;
            // Fit OLS delta-domain AR(2), exact 2nd-order difference (c1 = D, c2 = 0),
            // and (when kalman_ma != Off) ARMA(2, ma_order) + Local-Level Kalman candidates.
            let best_delta_coefs =
                |u_layer: &Layer| -> (Ar2Coefs, i32, Ma2Coefs, Layer, Layer, u64) {
                    let eval_cand = |c: Ar2Coefs, a1: i32, ma: Ma2Coefs| -> (Layer, Layer, u64) {
                        let (nu, b) = peel_undiff_forward(
                            u_layer,
                            p,
                            axis_len,
                            tail_len,
                            c,
                            a1,
                            startup,
                            ma,
                            shift,
                            eff_width,
                            eff_shadow,
                        );
                        let body_bits = choose_layer_entropy(
                            &b,
                            eff_shape,
                            eff_width,
                            k_min_eff,
                            false,
                            config.enable_rice,
                        )
                        .3;
                        let bits = coef_bit_cost(c, shift)
                            + explicit_a1_bit_cost(c, a1, startup, shift)
                            + ma_bit_cost(ma, ma_order, shift)
                            + body_bits;
                        (nu, b, bits)
                    };

                    let mut cands = fit_undiff_delta_ar2_cands(
                        u_layer,
                        axis_len,
                        tail_len,
                        shift,
                        eff_width,
                        config.ols_interp_1gap,
                        config.short_axis_ar1,
                        config.robust_ols,
                    );
                    let c_d2 = Ar2Coefs {
                        c1: 1i32 << shift,
                        c2: 0,
                    };
                    let min_d2_len = if config.short_axis_ar1 { 3 } else { 4 };
                    if axis_len >= min_d2_len && !cands.contains(&c_d2) {
                        cands.push(c_d2);
                    }

                    let a1_0 = stepdown_ar2_for_mode(cands[0], shift, startup);
                    let (mut best_nu, mut best_b, mut best_bits) =
                        eval_cand(cands[0], a1_0, Ma2Coefs::default());
                    let mut best_c = cands[0];
                    let mut best_a1 = a1_0;
                    let mut best_ma = Ma2Coefs::default();

                    for &c in &cands[1..] {
                        let a1_sd = stepdown_ar2_for_mode(c, shift, startup);
                        let (nu2, b2, bits2) = eval_cand(c, a1_sd, Ma2Coefs::default());
                        if bits2 < best_bits {
                            best_c = c;
                            best_a1 = a1_sd;
                            best_ma = Ma2Coefs::default();
                            best_nu = nu2;
                            best_b = b2;
                            best_bits = bits2;
                        }
                    }

                    if startup == StartupMode::Explicit1Lag
                        && (best_c.c1 != 0 || best_c.c2 != 0)
                        && let Some(a1_fit) =
                            fit_delta_1lag_a1(u_layer, axis_len, tail_len, shift, eff_width)
                        && a1_fit != best_a1
                    {
                        let (nu_e, b_e, bits_e) = eval_cand(best_c, a1_fit, Ma2Coefs::default());
                        if bits_e < best_bits {
                            best_a1 = a1_fit;
                            best_nu = nu_e;
                            best_b = b_e;
                            best_bits = bits_e;
                        }
                    }

                    if ma_order > 0 && axis_len >= 4 && axis_len * tail_len >= 16 {
                        let dfibers = collect_delta_fibers(u_layer, axis_len, tail_len, eff_width);
                        let (c_arma, ma_arma) = fit_arma2_fibers(&dfibers, ma_order, shift);
                        if !ma_arma.is_zero() {
                            let a1_sd = stepdown_ar2_for_mode(c_arma, shift, startup);
                            let (nu_a, b_a, bits_a) = eval_cand(c_arma, a1_sd, ma_arma);
                            if bits_a < best_bits {
                                best_c = c_arma;
                                best_a1 = a1_sd;
                                best_ma = ma_arma;
                                best_nu = nu_a;
                                best_b = b_a;
                                best_bits = bits_a;
                            }
                        }

                        let d = 1i32 << shift;
                        for frac_num in [1, 2, 3, 4, 5, 6, 7] {
                            let t1 = -((d * frac_num) / 8).clamp(1, d - 1);
                            let ma_ll = Ma2Coefs { t1, t2: 0 };
                            let (nu_l, b_l, bits_l) = eval_cand(Ar2Coefs::default(), 0, ma_ll);
                            if bits_l < best_bits {
                                best_c = Ar2Coefs::default();
                                best_a1 = 0;
                                best_ma = ma_ll;
                                best_nu = nu_l;
                                best_b = b_l;
                                best_bits = bits_l;
                            }
                        }
                    }

                    (best_c, best_a1, best_ma, best_nu, best_b, best_bits)
                };

            let (c_delta, a1_delta, ma_delta, next_u_d, body_d, bits_d_total) =
                if !matches!(config.delta_policy, DeltaPolicy::NoDelta) {
                    let res = best_delta_coefs(&u);
                    (res.0, res.1, res.2, Some(res.3), Some(res.4), res.5)
                } else {
                    (
                        Ar2Coefs::default(),
                        0,
                        Ma2Coefs::default(),
                        None,
                        None,
                        u64::MAX,
                    )
                };

            let choose_delta = match config.delta_policy {
                DeltaPolicy::DeltaOnce => true,
                DeltaPolicy::NoDelta => false,
                DeltaPolicy::Auto => {
                    let next_u = next_u_d.as_ref().unwrap();
                    let anchor_valid = next_u.valid.iter().filter(|&&v| v).count() as u64;
                    let anchor_est = if p + 1 < m {
                        let next_axis_len = eff_shape[p + 1];
                        let next_tail: usize = eff_shape[p + 2..].iter().product();
                        let mut dcounts = [0u64; 65];
                        let mut n_anchors_next = 0u64;
                        for j in 0..next_tail {
                            let mut prev: Option<i64> = None;
                            for t in 0..next_axis_len {
                                let idx = t * next_tail + j;
                                if next_u.valid[idx] {
                                    let v = next_u.vals[idx];
                                    if let Some(pv) = prev {
                                        let diff = wrap_sub(v, pv, eff_width);
                                        let d = signed_bit_depth(diff).min(eff_width) as usize;
                                        dcounts[d] += 1;
                                    } else {
                                        n_anchors_next += 1;
                                    }
                                    prev = Some(v);
                                }
                            }
                        }
                        let (_, bits_d) = best_signed_subexp_k(&dcounts, eff_width, k_min_eff);
                        let est = bits_d + n_anchors_next * (eff_width as u64);
                        est.min(anchor_valid * (eff_width as u64))
                    } else {
                        anchor_valid * (eff_width as u64)
                    };
                    let cost_delta = bits_d_total + anchor_est;

                    let (_, _, _, _, cost_nodelta) = fit_best_body_homo(core::slice::from_ref(&u));

                    cost_delta <= cost_nodelta
                }
            };

            use_delta = choose_delta;
            if use_delta {
                undiff_coefs = Some(c_delta);
                undiff_a1 = a1_delta;
                undiff_ma = ma_delta;
                diff_layers.push(body_d.unwrap());
                undiff = next_u_d;
            } else {
                let (c_nd, a1_nd, ma_nd, mut transformed, _) =
                    fit_best_body_homo(core::slice::from_ref(&u));
                undiff_coefs = Some(c_nd);
                undiff_a1 = a1_nd;
                undiff_ma = ma_nd;
                diff_layers.push(transformed.pop().unwrap());
                undiff = None;
            }
        }

        headers.push(PassHeader {
            axis_len,
            has_undiff: has_undiff_here,
            use_delta,
            body: body_pass,
            undiff_coefs,
            undiff_a1,
            undiff_ma,
        });
    }

    // Write pass headers.
    let bp = writer.bit_len();
    let mut had_diff_before = false;
    for (p, hdr) in headers.iter().enumerate() {
        if hdr.axis_len <= 1 {
            continue;
        }
        let is_last = p + 1 == m;
        let can_channel = is_last && hdr.axis_len <= MAX_CHANNEL_SLICES && had_diff_before;
        if can_channel {
            let is_ch = matches!(hdr.body, BodyPass::Channel(_));
            writer.write_bit(is_ch);
        }
        if hdr.has_undiff {
            writer.write_bit(hdr.use_delta);
        }
        if had_diff_before {
            match &hdr.body {
                BodyPass::Identity => {
                    writer.write_bit(false);
                    write_ma_coefs(writer, Ma2Coefs::default(), ma_order, shift);
                }
                BodyPass::Homogeneous(c, a1, ma) => {
                    write_ar2_coefs(writer, Some(*c), shift);
                    write_explicit_a1(writer, Some(*c), *a1, startup, shift);
                    write_ma_coefs(writer, *ma, ma_order, shift);
                }
                BodyPass::Channel(gains) => {
                    for &g in gains {
                        if g == 0 {
                            writer.write_bit(false);
                        } else {
                            writer.write_bit(true);
                            write_signed_subexp(writer, g as i64, shift, shift + 3);
                        }
                    }
                }
            }
        }
        if hdr.has_undiff {
            write_ar2_coefs(writer, hdr.undiff_coefs, shift);
            write_explicit_a1(writer, hdr.undiff_coefs, hdr.undiff_a1, startup, shift);
            write_ma_coefs(writer, hdr.undiff_ma, ma_order, shift);
            had_diff_before = true;
        }
    }
    bd.pass_hdr_bits += writer.bit_len() - bp;

    // Write corner scalar U_m if present and valid.
    if let Some(ref u) = undiff
        && !u.vals.is_empty()
        && u.valid[0]
    {
        let bc = writer.bit_len();
        writer.write_bits(u.vals[0] as u64, eff_width);
        bd.corner_bits += writer.bit_len() - bc;
    }

    // Write residuals for every layer in diff_layers.
    let allow_per_slice_k = !matches!(config.channel_mode, ChannelMode::Off);
    let k_delta_w = (k_hdr_bits + 1).max(2);
    let k_delta_param = 1.min(k_delta_w - 1);

    for layer in &diff_layers {
        let any_valid = layer.valid.iter().any(|&v| v);
        if !any_valid {
            continue;
        }
        let layer_b0 = writer.bit_len();
        let mut sparse_bits_opt: Option<u64> = None;
        let layer_shape = &eff_shape[layer.start_axis..];
        let first_len = layer_shape.first().copied().unwrap_or(1);
        let last_len = layer_shape.last().copied().unwrap_or(1);
        let can_last = allow_per_slice_k && last_len >= 2 && last_len <= MAX_PER_SLICE_K;
        let can_first = allow_per_slice_k
            && layer_shape.len() >= 2
            && first_len >= 2
            && first_len <= MAX_PER_SLICE_K;

        let (use_rice, slice_mode, ks, dense_bits) = choose_layer_entropy(
            layer,
            eff_shape,
            eff_width,
            k_min_eff,
            allow_per_slice_k,
            config.enable_rice,
        );

        if config.sparse_zero {
            let mut n_valid = 0usize;
            let mut n_zero = 0usize;
            for (&v, &ok) in layer.vals.iter().zip(layer.valid.iter()) {
                if ok {
                    n_valid += 1;
                    if v == 0 {
                        n_zero += 1;
                    }
                }
            }
            if n_zero == n_valid {
                // Entire layer is exact zero residuals: 2 bits total!
                writer.write_bit(true);
                writer.write_bit(true);
                bd.k_hdr_bits += 2;
                if let Some(ref mut acc) = entropy_acc {
                    acc.record_layer(
                        &layer.vals,
                        &layer.valid,
                        layer_shape,
                        eff_width,
                        (writer.bit_len() - layer_b0) as u64,
                        Some(2),
                    );
                }
                continue;
            }
            if n_zero * 2 > n_valid && n_valid >= 16 {
                let nz_mask: Vec<bool> = layer
                    .vals
                    .iter()
                    .zip(layer.valid.iter())
                    .map(|(&v, &ok)| ok && v != 0)
                    .collect();
                let mut nz_counts = [0u64; 65];
                for (&v, &is_nz) in layer.vals.iter().zip(nz_mask.iter()) {
                    if is_nz {
                        let enc_v = if v > 0 { v - 1 } else { v };
                        let d = signed_bit_depth(enc_v).min(eff_width) as usize;
                        nz_counts[d] += 1;
                    }
                }
                let (k_nz, nz_body_bits) = best_signed_subexp_k(&nz_counts, eff_width, k_min_eff);
                let mut mask_trial = BitWriter::new();
                encode_mask(&mut mask_trial, &nz_mask, layer_shape, config.mask_coding);
                let sparse_bits =
                    2u64 + mask_trial.bit_len() as u64 + k_hdr_bits as u64 + nz_body_bits;
                sparse_bits_opt = Some(sparse_bits);
                if sparse_bits < 1u64 + dense_bits {
                    writer.write_bit(true);
                    writer.write_bit(false);
                    bd.k_hdr_bits += 2;
                    let bm = writer.bit_len();
                    copy_bitwriter(writer, mask_trial);
                    bd.mask_bits += writer.bit_len() - bm;
                    let bk = writer.bit_len();
                    writer.write_bits((k_nz - k_min_eff) as u64, k_hdr_bits);
                    bd.k_hdr_bits += writer.bit_len() - bk;
                    let br = writer.bit_len();
                    let mut group_vals = Vec::new();
                    for (&v, &is_nz) in layer.vals.iter().zip(nz_mask.iter()) {
                        if is_nz {
                            let enc_v = if v > 0 { v - 1 } else { v };
                            write_signed_subexp(writer, enc_v, k_nz, eff_width);
                            if entropy_acc.is_some() {
                                group_vals.push(enc_v);
                            }
                        }
                    }
                    bd.residual_bits += writer.bit_len() - br;
                    if let Some(ref mut acc) = entropy_acc {
                        acc.record_group(&group_vals, eff_width);
                        acc.record_layer(
                            &layer.vals,
                            &layer.valid,
                            layer_shape,
                            eff_width,
                            (writer.bit_len() - layer_b0) as u64,
                            sparse_bits_opt,
                        );
                    }
                    continue;
                }
            }
            writer.write_bit(false);
            bd.k_hdr_bits += 1;
        }

        // Optional 2-bin 0-lag unpredicted margin vs steady-state interior `k` split.
        if config.warmup_margin_k
            && let Some(margin) =
                compute_layer_margin_mask(&layer.valid, layer.start_axis, eff_shape, &headers)
        {
            let mut int_layer = Layer {
                start_axis: layer.start_axis,
                vals: layer.vals.clone(),
                valid: layer
                    .valid
                    .iter()
                    .zip(margin.iter())
                    .map(|(&ok, &is_m)| ok && !is_m)
                    .collect(),
            };
            let (i_rice, i_mode, i_ks, i_bits) = choose_layer_entropy(
                &int_layer,
                eff_shape,
                eff_width,
                k_min_eff,
                allow_per_slice_k,
                config.enable_rice,
            );
            let (m_rice, m_k, m_body) = if config.enable_rice {
                let mut mhist = DualEntropyHist::new(eff_width);
                for (idx, &v) in layer.vals.iter().enumerate() {
                    if layer.valid[idx] && margin[idx] {
                        mhist.push(v);
                    }
                }
                let ((sk, sb), (rk, rb)) = mhist.solve_both(k_min_eff);
                if rb < sb {
                    (true, rk, rb)
                } else {
                    (false, sk, sb)
                }
            } else {
                let mut mcnt = [0u64; 65];
                for (idx, &v) in layer.vals.iter().enumerate() {
                    if layer.valid[idx] && margin[idx] {
                        mcnt[signed_bit_depth(v).min(eff_width) as usize] += 1;
                    }
                }
                let (sk, sb) = best_signed_subexp_k(&mcnt, eff_width, k_min_eff);
                (false, sk, sb)
            };
            let m_hdr_bits = (if config.enable_rice { 1u64 } else { 0u64 }) + k_hdr_bits as u64;
            let split_total = 1u64 + m_hdr_bits + m_body + i_bits;
            if split_total < 1u64 + dense_bits {
                writer.write_bit(true);
                bd.k_hdr_bits += 1;
                if config.enable_rice {
                    writer.write_bit(m_rice);
                    bd.k_hdr_bits += 1;
                }
                writer.write_bits((m_k - k_min_eff) as u64, k_hdr_bits);
                bd.k_hdr_bits += k_hdr_bits as usize;
                let br_m = writer.bit_len();
                for (idx, &v) in layer.vals.iter().enumerate() {
                    if layer.valid[idx] && margin[idx] {
                        if m_rice {
                            write_rice_esc(writer, v, m_k, eff_width);
                        } else {
                            write_signed_subexp(writer, v, m_k, eff_width);
                        }
                    }
                }
                bd.residual_bits += writer.bit_len() - br_m;

                // Now emit interior using `(i_rice, i_mode, i_ks)` on `int_layer.valid`!
                if can_last && can_first {
                    let code = match i_mode {
                        SliceKMode::Single => 0u64,
                        SliceKMode::LastAxis => 1u64,
                        SliceKMode::FirstAxis => 2u64,
                    };
                    writer.write_bits(code, 2);
                    bd.k_hdr_bits += 2;
                } else if can_last || can_first {
                    writer.write_bit(i_mode != SliceKMode::Single);
                    bd.k_hdr_bits += 1;
                }
                if config.enable_rice {
                    writer.write_bit(i_rice);
                    bd.k_hdr_bits += 1;
                }
                let write_isym = |w: &mut BitWriter, val: i64, k: u32| {
                    if i_rice {
                        write_rice_esc(w, val, k, eff_width);
                    } else {
                        write_signed_subexp(w, val, k, eff_width);
                    }
                };
                match i_mode {
                    SliceKMode::LastAxis => {
                        let outer = int_layer.vals.len() / last_len;
                        let mut prev_k: Option<u32> = None;
                        for c in 0..last_len {
                            let s_has_valid = (0..outer).any(|o| int_layer.valid[o * last_len + c]);
                            if !s_has_valid {
                                continue;
                            }
                            let kc = i_ks[c];
                            let bk = writer.bit_len();
                            match prev_k {
                                None => writer.write_bits((kc - k_min_eff) as u64, k_hdr_bits),
                                Some(pk) => write_signed_subexp(
                                    writer,
                                    kc as i64 - pk as i64,
                                    k_delta_param,
                                    k_delta_w,
                                ),
                            }
                            prev_k = Some(kc);
                            bd.k_hdr_bits += writer.bit_len() - bk;
                            let br = writer.bit_len();
                            for o in 0..outer {
                                let idx = o * last_len + c;
                                if int_layer.valid[idx] {
                                    write_isym(writer, int_layer.vals[idx], kc);
                                }
                            }
                            bd.residual_bits += writer.bit_len() - br;
                        }
                    }
                    SliceKMode::FirstAxis => {
                        let inner = int_layer.vals.len() / first_len;
                        let mut prev_k: Option<u32> = None;
                        for s in 0..first_len {
                            let base = s * inner;
                            let s_has_valid = (0..inner).any(|i| int_layer.valid[base + i]);
                            if !s_has_valid {
                                continue;
                            }
                            let kc = i_ks[s];
                            let bk = writer.bit_len();
                            match prev_k {
                                None => writer.write_bits((kc - k_min_eff) as u64, k_hdr_bits),
                                Some(pk) => write_signed_subexp(
                                    writer,
                                    kc as i64 - pk as i64,
                                    k_delta_param,
                                    k_delta_w,
                                ),
                            }
                            prev_k = Some(kc);
                            bd.k_hdr_bits += writer.bit_len() - bk;
                            let br = writer.bit_len();
                            for i in 0..inner {
                                let idx = base + i;
                                if int_layer.valid[idx] {
                                    write_isym(writer, int_layer.vals[idx], kc);
                                }
                            }
                            bd.residual_bits += writer.bit_len() - br;
                        }
                    }
                    SliceKMode::Single => {
                        let k = i_ks[0];
                        writer.write_bits((k - k_min_eff) as u64, k_hdr_bits);
                        bd.k_hdr_bits += k_hdr_bits as usize;
                        let br = writer.bit_len();
                        for (&v, &ok) in int_layer.vals.iter().zip(int_layer.valid.iter()) {
                            if ok {
                                write_isym(writer, v, k);
                            }
                        }
                        bd.residual_bits += writer.bit_len() - br;
                    }
                }
                let _ = &mut int_layer;
                continue;
            }
            writer.write_bit(false);
            bd.k_hdr_bits += 1;
        }

        if can_last && can_first {
            let code = match slice_mode {
                SliceKMode::Single => 0u64,
                SliceKMode::LastAxis => 1u64,
                SliceKMode::FirstAxis => 2u64,
            };
            writer.write_bits(code, 2);
            bd.k_hdr_bits += 2;
        } else if can_last || can_first {
            writer.write_bit(slice_mode != SliceKMode::Single);
            bd.k_hdr_bits += 1;
        }
        if config.enable_rice {
            writer.write_bit(use_rice);
            bd.k_hdr_bits += 1;
        }

        let write_sym = |w: &mut BitWriter, val: i64, k: u32| {
            if use_rice {
                write_rice_esc(w, val, k, eff_width);
            } else {
                write_signed_subexp(w, val, k, eff_width);
            }
        };

        match slice_mode {
            SliceKMode::LastAxis => {
                let outer = layer.vals.len() / last_len;
                let mut prev_k: Option<u32> = None;
                for c in 0..last_len {
                    let mut s_has_valid = false;
                    for o in 0..outer {
                        if layer.valid[o * last_len + c] {
                            s_has_valid = true;
                            break;
                        }
                    }
                    if !s_has_valid {
                        continue;
                    }
                    let kc = ks[c];
                    let bk = writer.bit_len();
                    match prev_k {
                        None => writer.write_bits((kc - k_min_eff) as u64, k_hdr_bits),
                        Some(pk) => write_signed_subexp(
                            writer,
                            kc as i64 - pk as i64,
                            k_delta_param,
                            k_delta_w,
                        ),
                    }
                    prev_k = Some(kc);
                    bd.k_hdr_bits += writer.bit_len() - bk;
                    let br = writer.bit_len();
                    let mut group_vals = Vec::new();
                    for o in 0..outer {
                        let idx = o * last_len + c;
                        if layer.valid[idx] {
                            write_sym(writer, layer.vals[idx], kc);
                            if entropy_acc.is_some() {
                                group_vals.push(layer.vals[idx]);
                            }
                        }
                    }
                    bd.residual_bits += writer.bit_len() - br;
                    if let Some(ref mut acc) = entropy_acc {
                        acc.record_group(&group_vals, eff_width);
                    }
                }
            }
            SliceKMode::FirstAxis => {
                let inner = layer.vals.len() / first_len;
                let mut prev_k: Option<u32> = None;
                for s in 0..first_len {
                    let base = s * inner;
                    let mut s_has_valid = false;
                    for i in 0..inner {
                        if layer.valid[base + i] {
                            s_has_valid = true;
                            break;
                        }
                    }
                    if !s_has_valid {
                        continue;
                    }
                    let kc = ks[s];
                    let bk = writer.bit_len();
                    match prev_k {
                        None => writer.write_bits((kc - k_min_eff) as u64, k_hdr_bits),
                        Some(pk) => write_signed_subexp(
                            writer,
                            kc as i64 - pk as i64,
                            k_delta_param,
                            k_delta_w,
                        ),
                    }
                    prev_k = Some(kc);
                    bd.k_hdr_bits += writer.bit_len() - bk;
                    let br = writer.bit_len();
                    let mut group_vals = Vec::new();
                    for i in 0..inner {
                        let idx = base + i;
                        if layer.valid[idx] {
                            write_sym(writer, layer.vals[idx], kc);
                            if entropy_acc.is_some() {
                                group_vals.push(layer.vals[idx]);
                            }
                        }
                    }
                    bd.residual_bits += writer.bit_len() - br;
                    if let Some(ref mut acc) = entropy_acc {
                        acc.record_group(&group_vals, eff_width);
                    }
                }
            }
            SliceKMode::Single => {
                let k = ks[0];
                let bk = writer.bit_len();
                writer.write_bits((k - k_min_eff) as u64, k_hdr_bits);
                bd.k_hdr_bits += writer.bit_len() - bk;
                let br = writer.bit_len();
                let mut group_vals = Vec::new();
                for (&v, &ok) in layer.vals.iter().zip(layer.valid.iter()) {
                    if ok {
                        write_sym(writer, v, k);
                        if entropy_acc.is_some() {
                            group_vals.push(v);
                        }
                    }
                }
                bd.residual_bits += writer.bit_len() - br;
                if let Some(ref mut acc) = entropy_acc {
                    acc.record_group(&group_vals, eff_width);
                }
            }
        }
        if let Some(ref mut acc) = entropy_acc {
            acc.record_layer(
                &layer.vals,
                &layer.valid,
                layer_shape,
                eff_width,
                (writer.bit_len() - layer_b0) as u64,
                sparse_bits_opt,
            );
        }
    }
}

/// Decode one LP sub-chunk body, returning raw little-endian element bits in `eff_shape` order.
#[allow(clippy::too_many_arguments)]
fn decode_subchunk_lp_body(
    reader: &mut BitReader<'_>,
    eff_shape: &[usize],
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
    shift: u32,
    k_min: u32,
    shadow: ShadowMode,
    startup: StartupMode,
    ma_order: usize,
    allow_per_slice_k: bool,
    allow_sparse_zero: bool,
    allow_dominant_bg: bool,
    allow_rice: bool,
    allow_warmup_margin_k: bool,
    allow_adaptive_short_gap: bool,
) -> Result<Vec<u64>, LpcodecError> {
    let m = eff_shape.len();
    let has_nodata = reader.read_bit()?;
    let nodata_valid = if has_nodata {
        decode_mask(reader, n, eff_shape)?
    } else {
        vec![true; n]
    };

    let (bg_raw, valid) = if allow_dominant_bg && reader.read_bit()? {
        let bg = reader.read_bits(dtype.bit_width())?;
        let fg_mask = decode_mask(reader, n, eff_shape)?;
        for (&fg, &nd_v) in fg_mask.iter().zip(nodata_valid.iter()) {
            if fg && !nd_v {
                return Err(LpcodecError::InvalidHeader(
                    "foreground mask set on nodata element",
                ));
            }
        }
        (Some(bg), fg_mask)
    } else {
        (None, nodata_valid.clone())
    };

    let (eff_width, float_meta, nan_payloads, ulp_errs, float_signs) = if dtype.is_float() {
        let has_nan_nodata = has_nodata && matches!(nodata, NodataValue::FloatNaN);
        let fmeta = FloatTransformMeta::read(reader, dtype, has_nan_nodata)?;
        let mut payloads = Vec::new();
        if has_nan_nodata && !fmeta.all_nans_canonical {
            let n_invalid = nodata_valid.iter().filter(|&&v| !v).count();
            let w = dtype.bit_width();
            payloads.reserve(n_invalid);
            for _ in 0..n_invalid {
                payloads.push(reader.read_bits(w)?);
            }
        }
        let mut uerrs = Vec::new();
        if fmeta.kind == FloatEncodingKind::DecimalScale && !fmeta.all_ulp_zero {
            let w = dtype.bit_width();
            let k_ulp = reader.read_bits(k_header_bits(w, 0))? as u32;
            if k_ulp >= w {
                return Err(LpcodecError::InvalidHeader("ulp k out of range"));
            }
            uerrs.resize(n, 0);
            for i in 0..n {
                if valid[i] {
                    uerrs[i] = read_signed_subexp(reader, k_ulp, w)?;
                }
            }
        }
        let fsigns = if fmeta.kind == FloatEncodingKind::SignSplitCenteredMag {
            let n_fg_valid = valid.iter().filter(|&&v| v).count();
            if n_fg_valid == n {
                decode_mask(reader, n, eff_shape)?
            } else if n_fg_valid > 0 {
                decode_mask(reader, n_fg_valid, &[n_fg_valid])?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        (fmeta.eff_width, Some(fmeta), payloads, uerrs, fsigns)
    } else {
        (dtype.bit_width(), None, Vec::new(), Vec::new(), Vec::new())
    };

    let eff_shadow = if allow_adaptive_short_gap && has_nodata {
        if reader.read_bit()? {
            ShadowMode::ShortGapKalman
        } else {
            shadow
        }
    } else {
        shadow
    };

    let k_min_eff = k_min.min(eff_width - 1);
    let k_hdr_bits = k_header_bits(eff_width, k_min_eff);

    // 1. Read pass headers and reconstruct deterministic layer validity masks.
    let mut headers = Vec::with_capacity(m);
    let mut cur_undiff_valid: Option<Vec<bool>> = Some(valid.clone());
    let mut saved_undiff_valids: Vec<Option<Vec<bool>>> = Vec::with_capacity(m);
    let mut diff_layers: Vec<Layer> = Vec::new();

    for p in 0..m {
        let axis_len = eff_shape[p];
        let tail_len: usize = eff_shape[p + 1..].iter().product();
        if axis_len <= 1 {
            saved_undiff_valids.push(None);
            headers.push(PassHeader {
                axis_len,
                has_undiff: cur_undiff_valid.is_some(),
                use_delta: false,
                body: BodyPass::Identity,
                undiff_coefs: None,
                undiff_a1: 0,
                undiff_ma: Ma2Coefs::default(),
            });
            continue;
        }

        let is_last = p + 1 == m;
        let had_diff_before = !diff_layers.is_empty();
        let can_channel = is_last && axis_len <= MAX_CHANNEL_SLICES && had_diff_before;
        let is_ch = if can_channel { reader.read_bit()? } else { false };

        let has_undiff = cur_undiff_valid.is_some();
        let use_delta = if has_undiff { reader.read_bit()? } else { false };

        let body = if had_diff_before {
            if is_ch {
                let mut gains = vec![0i32; axis_len - 1];
                for g in &mut gains {
                    if reader.read_bit()? {
                        *g = read_signed_subexp(reader, shift, shift + 3)? as i32;
                    }
                }
                BodyPass::Channel(gains)
            } else {
                let c = read_ar2_coefs(reader, shift)?;
                let a1 = if startup == StartupMode::Explicit1Lag {
                    read_explicit_a1(reader, c, startup, shift)?
                } else {
                    stepdown_ar2_for_mode(c, shift, startup)
                };
                let ma = read_ma_coefs(reader, ma_order, shift)?;
                if c.c1 == 0 && c.c2 == 0 && ma.is_zero() {
                    BodyPass::Identity
                } else {
                    BodyPass::Homogeneous(c, a1, ma)
                }
            }
        } else {
            BodyPass::Identity
        };

        let (undiff_coefs, undiff_a1, undiff_ma) = if has_undiff {
            let c = read_ar2_coefs(reader, shift)?;
            let a1 = if startup == StartupMode::Explicit1Lag {
                read_explicit_a1(reader, c, startup, shift)?
            } else {
                stepdown_ar2_for_mode(c, shift, startup)
            };
            let ma = read_ma_coefs(reader, ma_order, shift)?;
            (Some(c), a1, ma)
        } else {
            (None, 0, Ma2Coefs::default())
        };

        if let Some(u_valid) = cur_undiff_valid.take() {
            if use_delta {
                let mut next_valid = vec![false; tail_len];
                let mut body_valid = vec![false; axis_len * tail_len];
                for i in 0..tail_len {
                    let mut first_t = None;
                    for t in 0..axis_len {
                        if u_valid[t * tail_len + i] {
                            first_t = Some(t);
                            break;
                        }
                    }
                    if let Some(t0) = first_t {
                        next_valid[i] = true;
                        for t in (t0 + 1)..axis_len {
                            let idx = t * tail_len + i;
                            if u_valid[idx] {
                                body_valid[idx] = true;
                            }
                        }
                    }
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
                diff_layers.push(Layer {
                    start_axis: p,
                    vals: vec![0i64; u_valid.len()],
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
            undiff_a1,
            undiff_ma,
        });
    }

    // 2. Read scalar corner U_m if present and valid.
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

    // 3. Read residuals for every layer in diff_layers.
    let k_delta_w = (k_hdr_bits + 1).max(2);
    let k_delta_param = 1.min(k_delta_w - 1);
    let max_signed = if eff_width == 64 {
        i64::MAX
    } else {
        (1i64 << (eff_width - 1)) - 1
    };
    for layer in &mut diff_layers {
        let any_valid = layer.valid.iter().any(|&v| v);
        if !any_valid {
            continue;
        }
        let layer_shape = &eff_shape[layer.start_axis..];
        let first_len = layer_shape.first().copied().unwrap_or(1);
        let last_len = layer_shape.last().copied().unwrap_or(1);
        let can_last = allow_per_slice_k && last_len >= 2 && last_len <= MAX_PER_SLICE_K;
        let can_first = allow_per_slice_k
            && layer_shape.len() >= 2
            && first_len >= 2
            && first_len <= MAX_PER_SLICE_K;

        if allow_sparse_zero && reader.read_bit()? {
            let all_zero = reader.read_bit()?;
            if all_zero {
                continue;
            }
            let nz_mask = decode_mask(reader, layer.vals.len(), layer_shape)?;
            let k_nz = k_min_eff + reader.read_bits(k_hdr_bits)? as u32;
            if k_nz >= eff_width {
                return Err(LpcodecError::InvalidHeader("sparse layer k out of range"));
            }
            for i in 0..layer.vals.len() {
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
            }
            continue;
        }

        let active_valid: std::borrow::Cow<'_, [bool]> = if allow_warmup_margin_k
            && let Some(margin) =
                compute_layer_margin_mask(&layer.valid, layer.start_axis, eff_shape, &headers)
            && reader.read_bit()?
        {
            let m_rice = if allow_rice {
                reader.read_bit()?
            } else {
                false
            };
            let m_k = k_min_eff + reader.read_bits(k_hdr_bits)? as u32;
            if m_k >= eff_width {
                return Err(LpcodecError::InvalidHeader("margin k out of range"));
            }
            for i in 0..layer.vals.len() {
                if layer.valid[i] && margin[i] {
                    layer.vals[i] = if m_rice {
                        read_rice_esc(reader, m_k, eff_width)?
                    } else {
                        read_signed_subexp(reader, m_k, eff_width)?
                    };
                }
            }
            std::borrow::Cow::Owned(
                layer
                    .valid
                    .iter()
                    .zip(margin.iter())
                    .map(|(&ok, &is_m)| ok && !is_m)
                    .collect(),
            )
        } else {
            std::borrow::Cow::Borrowed(layer.valid.as_slice())
        };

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

        let use_rice = if allow_rice {
            reader.read_bit()?
        } else {
            false
        };
        let read_sym = |r: &mut BitReader<'_>, k: u32| -> Result<i64, LpcodecError> {
            if use_rice {
                read_rice_esc(r, k, eff_width)
            } else {
                read_signed_subexp(r, k, eff_width)
            }
        };

        match slice_mode {
            SliceKMode::LastAxis => {
                let outer = layer.vals.len() / last_len;
                let mut prev_k: Option<u32> = None;
                for c in 0..last_len {
                    let mut s_has_valid = false;
                    for o in 0..outer {
                        if active_valid[o * last_len + c] {
                            s_has_valid = true;
                            break;
                        }
                    }
                    if !s_has_valid {
                        continue;
                    }
                    let kc = match prev_k {
                        None => k_min_eff + reader.read_bits(k_hdr_bits)? as u32,
                        Some(pk) => {
                            let dk = read_signed_subexp(reader, k_delta_param, k_delta_w)?;
                            let next_k = pk as i64 + dk;
                            if next_k < k_min_eff as i64 || next_k >= eff_width as i64 {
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
                    for o in 0..outer {
                        let idx = o * last_len + c;
                        if active_valid[idx] {
                            layer.vals[idx] = read_sym(reader, kc)?;
                        }
                    }
                }
            }
            SliceKMode::FirstAxis => {
                let inner = layer.vals.len() / first_len;
                let mut prev_k: Option<u32> = None;
                for s in 0..first_len {
                    let base = s * inner;
                    let mut s_has_valid = false;
                    for i in 0..inner {
                        if active_valid[base + i] {
                            s_has_valid = true;
                            break;
                        }
                    }
                    if !s_has_valid {
                        continue;
                    }
                    let kc = match prev_k {
                        None => k_min_eff + reader.read_bits(k_hdr_bits)? as u32,
                        Some(pk) => {
                            let dk = read_signed_subexp(reader, k_delta_param, k_delta_w)?;
                            let next_k = pk as i64 + dk;
                            if next_k < k_min_eff as i64 || next_k >= eff_width as i64 {
                                return Err(LpcodecError::InvalidHeader(
                                    "delta first-axis slice k out of range",
                                ));
                            }
                            next_k as u32
                        }
                    };
                    if kc >= eff_width {
                        return Err(LpcodecError::InvalidHeader("first-axis slice k out of range"));
                    }
                    prev_k = Some(kc);
                    for i in 0..inner {
                        let idx = base + i;
                        if active_valid[idx] {
                            layer.vals[idx] = read_sym(reader, kc)?;
                        }
                    }
                }
            }
            SliceKMode::Single => {
                let k = k_min_eff + reader.read_bits(k_hdr_bits)? as u32;
                if k >= eff_width {
                    return Err(LpcodecError::InvalidHeader("layer k out of range"));
                }
                for i in 0..layer.vals.len() {
                    if active_valid[i] {
                        layer.vals[i] = read_sym(reader, k)?;
                    }
                }
            }
        }
    }

    // 4. Invert cascade passes p = m-1 down to 0.
    for p in (0..m).rev() {
        let hdr = &headers[p];
        let axis_len = hdr.axis_len;
        let tail_len: usize = eff_shape[p + 1..].iter().product();
        if axis_len <= 1 {
            if let Some(ref mut u) = undiff {
                u.start_axis = p;
            }
            continue;
        }

        // First reconstruct undiff at pass p (popping its body_p from diff_layers).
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
                    &next_u,
                    &body_p,
                    prev_valid,
                    p,
                    axis_len,
                    tail_len,
                    coefs,
                    hdr.undiff_a1,
                    startup,
                    hdr.undiff_ma,
                    shift,
                    eff_width,
                    eff_shadow,
                ));
            } else {
                let mut u = body_p;
                apply_ar2_inverse_layer(
                    &mut u,
                    eff_shape,
                    p,
                    coefs,
                    hdr.undiff_a1,
                    startup,
                    hdr.undiff_ma,
                    shift,
                    eff_width,
                    eff_shadow,
                );
                undiff = Some(u);
            }
        }

        // Second invert body transform on all remaining diff_layers.
        match &hdr.body {
            BodyPass::Identity => {}
            BodyPass::Homogeneous(c, a1, ma) => {
                for layer in &mut diff_layers {
                    apply_ar2_inverse_layer(
                        layer,
                        eff_shape,
                        p,
                        *c,
                        *a1,
                        startup,
                        *ma,
                        shift,
                        eff_width,
                        eff_shadow,
                    );
                }
            }
            BodyPass::Channel(gains) => {
                for layer in &mut diff_layers {
                    apply_channel_inverse_layer(layer, axis_len, gains, shift, eff_width);
                }
            }
        }
    }

    let reconstructed = undiff
        .ok_or(LpcodecError::InvalidHeader("no output layer reconstructed"))?;
    debug_assert_eq!(reconstructed.vals.len(), n);

    let mut out = if let Some(fmeta) = float_meta {
        if bg_raw.is_some() {
            // Reconstruct foreground float values (nodata handled below using nodata_valid & nan_payloads).
            let fg_vals = float_inverse(
                &reconstructed.vals,
                &valid,
                dtype,
                NodataValue::None,
                fmeta,
                &[],
                &ulp_errs,
                &float_signs,
            )?;
            let canonical = canonical_nan_bits(dtype);
            let default_nd = match nodata {
                NodataValue::Bits(b) => b,
                NodataValue::FloatNaN => canonical,
                NodataValue::None => 0,
            };
            let bg = bg_raw.unwrap();
            let mut full = Vec::with_capacity(n);
            let mut ni = 0usize;
            for i in 0..n {
                if !nodata_valid[i] {
                    if matches!(nodata, NodataValue::FloatNaN) && !fmeta.all_nans_canonical {
                        full.push(*nan_payloads.get(ni).ok_or(LpcodecError::TruncatedInput)?);
                        ni += 1;
                    } else {
                        full.push(default_nd);
                    }
                } else if !valid[i] {
                    full.push(bg);
                } else {
                    full.push(fg_vals[i]);
                }
            }
            full
        } else {
            float_inverse(
                &reconstructed.vals,
                &valid,
                dtype,
                nodata,
                fmeta,
                &nan_payloads,
                &ulp_errs,
                &float_signs,
            )?
        }
    } else {
        let nodata_bits = match nodata {
            NodataValue::Bits(b) => b,
            _ => 0,
        };
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            if !nodata_valid[i] {
                out.push(nodata_bits);
            } else if !valid[i] {
                out.push(bg_raw.unwrap_or(nodata_bits));
            } else {
                out.push(int_signed_to_raw(dtype, reconstructed.vals[i]));
            }
        }
        out
    };
    let _ = &mut out;
    Ok(out)
}

/// Extract a sub-chunk's raw elements from the full array into a C-contiguous Vec<u64>.
fn extract_subchunk_raw(
    data: &[u8],
    dtype: Dtype,
    full_shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
) -> Vec<u64> {
    let ndim = full_shape.len();
    let n: usize = sc_shape.iter().product();
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    let mut coord = vec![0usize; ndim];
    let mut base_off = 0usize;
    for d in 0..ndim {
        base_off += origin[d] * full_strides[d];
    }
    let mut cur_off = base_off;
    for _ in 0..n {
        out.push(read_raw_element(data, dtype, cur_off));
        for d in (0..ndim).rev() {
            coord[d] += 1;
            cur_off += full_strides[d];
            if coord[d] < sc_shape[d] {
                break;
            }
            cur_off -= coord[d] * full_strides[d];
            coord[d] = 0;
        }
    }
    out
}

/// Write a sub-chunk's raw elements back into the full output array buffer.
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
    for d in 0..ndim {
        cur_off += origin[d] * full_strides[d];
    }
    for &elem in raw {
        write_raw_element(dst, dtype, cur_off, elem);
        for d in (0..ndim).rev() {
            coord[d] += 1;
            cur_off += full_strides[d];
            if coord[d] < sc_shape[d] {
                break;
            }
            cur_off -= coord[d] * full_strides[d];
            coord[d] = 0;
        }
    }
}

/// Lazy ND sub-chunk tile stepper (avoids eager O(num_tiles) heap allocation on untrusted headers).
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
        for d in 0..ndim {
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
        for d in (0..ndim).rev() {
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
        for d in 0..ndim {
            let o = self.gcoord[d] * self.sc_shape[d];
            origin[d] = o;
            clipped[d] = (self.full_shape[d] - o).min(self.sc_shape[d]);
        }
        self.emitted += 1;
        if self.emitted < self.total_tiles {
            for d in (0..ndim).rev() {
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

/// Prepare a sub-chunk's `(vals, valid, eff_width, float_meta, nan_payloads, ulp_errs, float_signs)` in order.
#[allow(clippy::type_complexity)]
fn map_subchunk_values(
    raw: &[u64],
    dtype: Dtype,
    nodata: NodataValue,
    float_mode: FloatMode,
) -> (
    Vec<i64>,
    Vec<bool>,
    u32,
    Option<FloatTransformMeta>,
    Vec<u64>,
    Vec<i64>,
    Vec<bool>,
) {
    let valid: Vec<bool> = raw
        .iter()
        .map(|&r| !nodata.is_nodata_raw(dtype, r))
        .collect();
    if dtype.is_float() {
        let (meta, vals, nan_payloads, ulp_errs, float_signs) =
            float_forward(raw, &valid, dtype, nodata, float_mode);
        let eff_width = meta.eff_width;
        (
            vals,
            valid,
            eff_width,
            Some(meta),
            nan_payloads,
            ulp_errs,
            float_signs,
        )
    } else {
        let vals: Vec<i64> = raw
            .iter()
            .zip(valid.iter())
            .map(|(&r, &ok)| if ok { int_raw_to_signed(dtype, r) } else { 0 })
            .collect();
        (vals, valid, dtype.bit_width(), None, Vec::new(), Vec::new(), Vec::new())
    }
}

/// Map a sub-chunk specifically for `GreedyCorr` / `GreedyForward` axis-order probing so
/// zero-crossing sub-chunks under `AdaptiveSignMag` / `AdaptiveSignMagFast` order axes on centered magnitudes.
fn map_subchunk_for_order_probe(
    raw: &[u64],
    dtype: Dtype,
    nodata: NodataValue,
    float_mode: FloatMode,
) -> (Vec<i64>, Vec<bool>, u32) {
    if dtype.is_float()
        && matches!(
            float_mode,
            FloatMode::AdaptiveSignMag | FloatMode::AdaptiveSignMagFast
        )
    {
        let valid: Vec<bool> = raw
            .iter()
            .map(|&r| !nodata.is_nodata_raw(dtype, r))
            .collect();
        if screen_sign_mag_gate(raw, &valid, dtype) != SignMagGate::OnlyTotalOrder {
            let (_, vals, _, _, _) =
                float_forward(raw, &valid, dtype, nodata, FloatMode::SignSplitCenteredMag);
            let or_mag = raw
                .iter()
                .zip(valid.iter())
                .fold(0u64, |acc, (&r, &ok)| {
                    if ok {
                        acc | (r & ((1u64 << (dtype.bit_width() - 1)) - 1))
                    } else {
                        acc
                    }
                });
            let m = if dtype == Dtype::F32 { 23 } else { 52 };
            let tz = if or_mag == 0 {
                m
            } else {
                or_mag.trailing_zeros().min(m)
            };
            return (vals, valid, dtype.bit_width() - 1 - tz);
        }
    }
    let (vals, valid, eff_w, _, _, _, _) = map_subchunk_values(raw, dtype, nodata, float_mode);
    (vals, valid, eff_w)
}

/// Encode one sub-chunk under `plan` into `writer`, returning `(mode, used_sign_mag)`.
#[allow(clippy::too_many_arguments)]
fn encode_one_subchunk(
    writer: &mut BitWriter,
    raw_orig: &[u64],
    sc_shape: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    config: &EncodeConfig,
    bd: &mut BitBreakdown,
    entropy_acc: Option<&mut EvalAcc>,
) -> (u64, bool) {
    let n = raw_orig.len();
    let eff_shape = plan.effective_shape(sc_shape);
    let raw_perm = permute_slice(raw_orig, sc_shape, &plan.perm);

    let (vals, valid, eff_width, float_meta, nan_payloads, ulp_errs, float_signs) =
        map_subchunk_values(&raw_perm, dtype, config.nodata, config.float_mode);

    let num_valid = valid.iter().filter(|&&v| v).count();
    let has_nodata = num_valid < n;
    let raw_bits_cost = 2 + 7 + (n * dtype.byte_width() * 8);

    // 1. ALL_NODATA mode.
    if num_valid == 0 {
        let mut trial = BitWriter::new();
        trial.write_bits(SC_MODE_ALL_NODATA, 2);
        if matches!(config.nodata, NodataValue::FloatNaN) && dtype.is_float() {
            let all_canon = nan_payloads.is_empty();
            trial.write_bit(all_canon);
            if !all_canon {
                let w = dtype.bit_width();
                for &b in &nan_payloads {
                    trial.write_bits(b, w);
                }
            }
        }
        if trial.bit_len() <= raw_bits_cost {
            let b0 = writer.bit_len();
            writer.write_bits(SC_MODE_ALL_NODATA, 2);
            if matches!(config.nodata, NodataValue::FloatNaN) && dtype.is_float() {
                let all_canon = nan_payloads.is_empty();
                writer.write_bit(all_canon);
                if !all_canon {
                    let w = dtype.bit_width();
                    for &b in &nan_payloads {
                        writer.write_bits(b, w);
                    }
                }
            }
            bd.sc_mode_bits += writer.bit_len() - b0;
            return (SC_MODE_ALL_NODATA, false);
        }
    }

    // 2. CONSTANT mode (for bit-exact modes, check raw_perm directly so +x/-x in SignSplitCenteredMag
    // is never conflated; for bounded-error BitRound/UniformQuant, check post-mapped vals).
    if num_valid > 0 {
        let first_idx = valid.iter().position(|&v| v).unwrap();
        let is_const = if dtype.is_float() && !config.float_mode.is_bit_exact() {
            let first_val = vals[first_idx];
            vals.iter()
                .zip(valid.iter())
                .all(|(&v, &ok)| !ok || v == first_val)
        } else {
            let first_raw = raw_perm[first_idx];
            raw_perm
                .iter()
                .zip(valid.iter())
                .all(|(&r, &ok)| !ok || r == first_raw)
        };
        if is_const {
            let const_raw = if let Some(fmeta) = float_meta {
                if config.float_mode.is_bit_exact() {
                    raw_perm[first_idx]
                } else {
                    float_inverse(
                        &[vals[first_idx]],
                        &[true],
                        dtype,
                        config.nodata,
                        fmeta,
                        &[],
                        &[],
                        &[false],
                    )
                    .map(|v| v[0])
                    .unwrap_or(raw_perm[first_idx])
                }
            } else {
                raw_perm[first_idx]
            };
            let mut trial = BitWriter::new();
            trial.write_bits(SC_MODE_CONSTANT, 2);
            if config.palette_subchunk {
                trial.write_bit(false);
            }
            trial.write_bit(has_nodata);
            if has_nodata {
                encode_mask(&mut trial, &valid, &eff_shape, config.mask_coding);
            }
            if dtype.is_float() && has_nodata && matches!(config.nodata, NodataValue::FloatNaN) {
                let all_canon = nan_payloads.is_empty();
                trial.write_bit(all_canon);
                if !all_canon {
                    let w = dtype.bit_width();
                    for &b in &nan_payloads {
                        trial.write_bits(b, w);
                    }
                }
            }
            trial.write_bits(const_raw, dtype.bit_width());
            if trial.bit_len() <= raw_bits_cost {
                writer.write_bits(SC_MODE_CONSTANT, 2);
                if config.palette_subchunk {
                    writer.write_bit(false);
                    bd.sc_mode_bits += 1;
                }
                writer.write_bit(has_nodata);
                bd.sc_mode_bits += 3;
                if has_nodata {
                    let bm = writer.bit_len();
                    encode_mask(writer, &valid, &eff_shape, config.mask_coding);
                    bd.mask_bits += writer.bit_len() - bm;
                }
                if dtype.is_float()
                    && has_nodata
                    && matches!(config.nodata, NodataValue::FloatNaN)
                {
                    let all_canon = nan_payloads.is_empty();
                    writer.write_bit(all_canon);
                    bd.float_meta_bits += 1;
                    if !all_canon {
                        let w = dtype.bit_width();
                        for &b in &nan_payloads {
                            writer.write_bits(b, w);
                        }
                        bd.residual_bits += nan_payloads.len() * (w as usize);
                    }
                }
                writer.write_bits(const_raw, dtype.bit_width());
                bd.corner_bits += dtype.bit_width() as usize;
                return (SC_MODE_CONSTANT, false);
            }
        }
    }

    // 3. LP mode (plus optional SignSplitCenteredMag comparison & dominant-background LP) vs RAW fallback.
    let mut best_lp = BitWriter::with_capacity_bytes(n * dtype.byte_width() + 32);
    let mut best_bd = BitBreakdown::default();
    let mut best_ent = entropy_acc.as_deref().map(EvalAcc::empty_like);
    let mut best_is_sign_mag =
        float_meta.is_some_and(|m| m.kind == FloatEncodingKind::SignSplitCenteredMag);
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
        &nan_payloads,
        &ulp_errs,
        &float_signs,
        has_nodata,
        config,
        &mut best_bd,
        best_ent.as_mut(),
    );

    // Per-subchunk adaptive SignSplitCenteredMag trial when primary candidate was TotalOrderTzSqueeze.
    let try_sign_mag = dtype.is_float()
        && float_meta.is_some_and(|m| m.kind == FloatEncodingKind::TotalOrderTzSqueeze)
        && match config.float_mode {
            FloatMode::AdaptiveSignMag => true,
            FloatMode::AdaptiveSignMagFast => {
                screen_sign_mag_gate(&raw_perm, &valid, dtype) == SignMagGate::TryBoth
            }
            _ => false,
        };
    if try_sign_mag {
        let all_canon = float_meta.map_or(true, |m| m.all_nans_canonical);
        let (sm_meta, sm_vals, sm_signs) =
            float_forward_sign_mag(&raw_perm, &valid, dtype, all_canon);
        let mut sm_trial = BitWriter::with_capacity_bytes(best_lp.byte_len() + 32);
        let mut sm_bd = BitBreakdown::default();
        let mut sm_ent = entropy_acc.as_deref().map(EvalAcc::empty_like);
        encode_subchunk_lp_body(
            &mut sm_trial,
            sm_vals,
            &valid,
            valid.clone(),
            None,
            &eff_shape,
            dtype,
            sm_meta.eff_width,
            Some(sm_meta),
            &nan_payloads,
            &[],
            &sm_signs,
            has_nodata,
            config,
            &mut sm_bd,
            sm_ent.as_mut(),
        );
        if sm_trial.bit_len() < best_lp.bit_len() {
            best_lp = sm_trial;
            best_bd = sm_bd;
            best_ent = sm_ent;
            best_is_sign_mag = true;
        }
    }

    if config.dominant_bg
        && (config.float_mode.is_bit_exact() || !dtype.is_float())
        && let Some((bg_raw, _bg_cnt)) = find_dominant_background(&raw_perm, &valid)
    {
        let fg_valid: Vec<bool> = raw_perm
            .iter()
            .zip(valid.iter())
            .map(|(&r, &ok)| ok && r != bg_raw)
            .collect();
        let (fg_vals, fg_eff_w, fg_fmeta, fg_ulps, fg_signs) = if dtype.is_float() {
            let (mut fm, fv, _, fu, fs) =
                float_forward(&raw_perm, &fg_valid, dtype, NodataValue::None, config.float_mode);
            fm.all_nans_canonical = float_meta.map_or(true, |m| m.all_nans_canonical);
            let ew = fm.eff_width;
            (fv, ew, Some(fm), fu, fs)
        } else {
            let fv: Vec<i64> = raw_perm
                .iter()
                .zip(fg_valid.iter())
                .map(|(&r, &ok)| if ok { int_raw_to_signed(dtype, r) } else { 0 })
                .collect();
            (fv, dtype.bit_width(), None, Vec::new(), Vec::new())
        };
        let mut bg_trial = BitWriter::with_capacity_bytes(best_lp.byte_len() + 32);
        let mut bg_bd = BitBreakdown::default();
        let mut bg_ent = entropy_acc.as_deref().map(EvalAcc::empty_like);
        encode_subchunk_lp_body(
            &mut bg_trial,
            fg_vals,
            &valid,
            fg_valid.clone(),
            Some(bg_raw),
            &eff_shape,
            dtype,
            fg_eff_w,
            fg_fmeta,
            &nan_payloads,
            &fg_ulps,
            &fg_signs,
            has_nodata,
            config,
            &mut bg_bd,
            bg_ent.as_mut(),
        );
        if bg_trial.bit_len() < best_lp.bit_len() {
            best_lp = bg_trial;
            best_bd = bg_bd;
            best_ent = bg_ent;
            best_is_sign_mag =
                fg_fmeta.is_some_and(|m| m.kind == FloatEncodingKind::SignSplitCenteredMag);
        }

        // Also allow AdaptiveSignMag on foreground elements if primary fg was TotalOrderTzSqueeze.
        let try_fg_sm = dtype.is_float()
            && fg_fmeta.is_some_and(|m| m.kind == FloatEncodingKind::TotalOrderTzSqueeze)
            && match config.float_mode {
                FloatMode::AdaptiveSignMag => true,
                FloatMode::AdaptiveSignMagFast => {
                    screen_sign_mag_gate(&raw_perm, &fg_valid, dtype) == SignMagGate::TryBoth
                }
                _ => false,
            };
        if try_fg_sm {
            let all_canon = float_meta.map_or(true, |m| m.all_nans_canonical);
            let (sm_meta, sm_vals, sm_signs) =
                float_forward_sign_mag(&raw_perm, &fg_valid, dtype, all_canon);
            let mut sm_bg_trial = BitWriter::with_capacity_bytes(best_lp.byte_len() + 32);
            let mut sm_bg_bd = BitBreakdown::default();
            let mut sm_bg_ent = entropy_acc.as_deref().map(EvalAcc::empty_like);
            encode_subchunk_lp_body(
                &mut sm_bg_trial,
                sm_vals,
                &valid,
                fg_valid,
                Some(bg_raw),
                &eff_shape,
                dtype,
                sm_meta.eff_width,
                Some(sm_meta),
                &nan_payloads,
                &[],
                &sm_signs,
                has_nodata,
                config,
                &mut sm_bg_bd,
                sm_bg_ent.as_mut(),
            );
            if sm_bg_trial.bit_len() < best_lp.bit_len() {
                best_lp = sm_bg_trial;
                best_bd = sm_bg_bd;
                best_ent = sm_bg_ent;
                best_is_sign_mag = true;
            }
        }
    }

    // Optional low-cardinality (`2..=16` distinct valid raw symbols) palette + Gray bitplane RLC mode.
    if config.palette_subchunk && num_valid >= 32 && (!dtype.is_float() || config.float_mode.is_bit_exact()) {
        let mut pal: Vec<(u64, usize)> = Vec::with_capacity(17);
        let mut ok_pal = true;
        for (&r, &ok) in raw_perm.iter().zip(valid.iter()) {
            if !ok {
                continue;
            }
            if let Some(entry) = pal.iter_mut().find(|e| e.0 == r) {
                entry.1 += 1;
            } else if pal.len() < 16 {
                pal.push((r, 1));
            } else {
                ok_pal = false;
                break;
            }
        }
        if ok_pal && pal.len() >= 2 {
            // Sort descending by frequency so index `0` (Gray `0`) is the dominant class.
            pal.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let k_sym = pal.len();
            let bits_idx = (usize::BITS - (k_sym - 1).leading_zeros()) as usize; // 1..=4
            let mut pal_trial = BitWriter::new();
            let mut pal_bd = BitBreakdown::default();
            pal_trial.write_bits(SC_MODE_CONSTANT, 2);
            pal_trial.write_bit(true); // is_palette = true
            pal_trial.write_bit(has_nodata);
            pal_bd.sc_mode_bits += 4;
            if has_nodata {
                let bm = pal_trial.bit_len();
                encode_mask(&mut pal_trial, &valid, &eff_shape, config.mask_coding);
                pal_bd.mask_bits += pal_trial.bit_len() - bm;
            }
            if dtype.is_float() && has_nodata && matches!(config.nodata, NodataValue::FloatNaN) {
                let all_canon = nan_payloads.is_empty();
                pal_trial.write_bit(all_canon);
                pal_bd.float_meta_bits += 1;
                if !all_canon {
                    let w = dtype.bit_width();
                    for &b in &nan_payloads {
                        pal_trial.write_bits(b, w);
                    }
                    pal_bd.residual_bits += nan_payloads.len() * (w as usize);
                }
            }
            let bh = pal_trial.bit_len();
            pal_trial.write_bits((k_sym - 2) as u64, 4);
            let w = dtype.bit_width();
            for &(sym, _) in &pal {
                pal_trial.write_bits(sym, w);
            }
            pal_bd.corner_bits += pal_trial.bit_len() - bh;

            let mut plane = vec![false; n];
            let bp0 = pal_trial.bit_len();
            for bp in 0..bits_idx {
                for i in 0..n {
                    let g = if valid[i] {
                        let idx = pal.iter().position(|e| e.0 == raw_perm[i]).unwrap_or(0);
                        idx ^ (idx >> 1)
                    } else {
                        0
                    };
                    plane[i] = ((g >> bp) & 1) != 0;
                }
                encode_mask(&mut pal_trial, &plane, &eff_shape, config.mask_coding);
            }
            pal_bd.mask_bits += pal_trial.bit_len() - bp0;

            let lp_bits_cur = 2 + best_lp.bit_len();
            if pal_trial.bit_len() < lp_bits_cur && pal_trial.bit_len() <= raw_bits_cost {
                bd.add_assign(&pal_bd);
                copy_bitwriter(writer, pal_trial);
                return (SC_MODE_CONSTANT, false);
            }
        }
    }

    let lp_bits = 2 + best_lp.bit_len();
    if lp_bits <= raw_bits_cost {
        writer.write_bits(SC_MODE_LP, 2);
        bd.sc_mode_bits += 2;
        bd.add_assign(&best_bd);
        if let (Some(acc), Some(ref ent)) = (entropy_acc, best_ent) {
            acc.add_assign(ent);
        }
        copy_bitwriter(writer, best_lp);
        (SC_MODE_LP, best_is_sign_mag)
    } else {
        let b0 = writer.bit_len();
        writer.write_bits(SC_MODE_RAW, 2);
        let bw = dtype.byte_width();
        let mut raw_bytes = vec![0u8; n * bw];
        for (i, &r) in raw_orig.iter().enumerate() {
            write_raw_element(&mut raw_bytes, dtype, i, r);
        }
        writer.write_aligned_bytes(&raw_bytes);
        bd.raw_bits += writer.bit_len() - b0;
        (SC_MODE_RAW, false)
    }
}

/// Select representative sub-chunk indices evenly spaced across `tiles`.
fn select_sample_tile_indices(num_tiles: usize, max_samples: usize) -> Vec<usize> {
    if num_tiles == 0 {
        return vec![];
    }
    if max_samples == 0 || num_tiles <= max_samples {
        return (0..num_tiles).collect();
    }
    let mut out = Vec::with_capacity(max_samples);
    for i in 0..max_samples {
        let idx = (i * num_tiles + num_tiles / 2) / max_samples;
        if out.last().copied() != Some(idx) {
            out.push(idx);
        }
    }
    out
}

/// Apply one forward pass along arbitrary axis `a` of an `n`-D tensor `(vals, valid, shape)`,
/// returning `(next_undiff, body_layer)` (both in their respective shapes).
/// Used exclusively by `select_order_greedy_forward` to evaluate candidate next axes in O(n^2).
fn greedy_step_pass(
    undiff: &Option<(Vec<i64>, Vec<bool>, Vec<usize>)>,
    diff_layers: &[(Vec<i64>, Vec<bool>, Vec<usize>)],
    chosen_so_far: usize,
    rem_axis_idx: usize,
    eff_width: u32,
    config: &EncodeConfig,
) -> (
    Option<(Vec<i64>, Vec<bool>, Vec<usize>)>,
    Vec<(Vec<i64>, Vec<bool>, Vec<usize>)>,
    u64,
) {
    let shift = config.coef_shift;
    let k_min_eff = config.k_min.min(eff_width - 1);
    let mut new_diffs = Vec::with_capacity(diff_layers.len() + 1);
    let mut extra_bits = 0u64;

    // 1. Transform all existing diff_layers along axis `chosen_so_far + rem_axis_idx`.
    let axis_in_diff = chosen_so_far + rem_axis_idx;
    if !diff_layers.is_empty() {
        let mut gram = Ar2Gram::new();
        let mut g1 = Ar1Gram::new();
        for (vals, valid, shape) in diff_layers {
            let axis_len = shape[axis_in_diff];
            if axis_len < 2 || (axis_len < 3 && !config.short_axis_ar1) {
                continue;
            }
            let inner: usize = shape[axis_in_diff + 1..].iter().product();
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
                    if axis_len >= 3 {
                        gram.push_fiber(&fv, &fm, config.ols_interp_1gap);
                    }
                    if config.short_axis_ar1 {
                        g1.push_fiber_all_pairs(&fv, &fm);
                    }
                }
            }
        }
        let coefs = if gram.count() >= 2 {
            gram.solve(shift)
        } else if config.short_axis_ar1 && g1.count() >= 2 {
            Ar2Coefs {
                c1: g1.solve(shift, false),
                c2: 0,
            }
        } else {
            Ar2Coefs::default()
        };
        let a1_sd = stepdown_ar2_for_mode(coefs, shift, config.startup_mode);
        extra_bits += coef_bit_cost(coefs, shift);
        for (vals, valid, shape) in diff_layers {
            let mut v = vals.clone();
            let axis_len = shape[axis_in_diff];
            if axis_len >= 2 && (coefs.c1 != 0 || coefs.c2 != 0) {
                let inner: usize = shape[axis_in_diff + 1..].iter().product();
                let block = axis_len * inner;
                let outer = v.len() / block;
                for o in 0..outer {
                    let base = o * block;
                    for i in 0..inner {
                        let mut st = Ar2State::with_startup(
                            coefs,
                            a1_sd,
                            config.startup_mode,
                            Ma2Coefs::default(),
                            shift,
                            eff_width,
                            config.shadow_mode,
                        );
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
            // Permute `axis_in_diff` into slot `chosen_so_far` so remaining axes stay aligned!
            let mut perm: Vec<usize> = (0..shape.len()).collect();
            let ax = perm.remove(axis_in_diff);
            perm.insert(chosen_so_far, ax);
            let p_vals = permute_slice(&v, shape, &perm);
            let p_valid = permute_slice(valid, shape, &perm);
            let p_shape: Vec<usize> = perm.iter().map(|&d| shape[d]).collect();
            new_diffs.push((p_vals, p_valid, p_shape));
        }
    }

    // 2. Transform `undiff` along axis `rem_axis_idx` (peeling it into `next_undiff` + `body_p`).
    let mut next_undiff = None;
    if let Some((u_vals, u_valid, u_shape)) = undiff {
        let axis_len = u_shape[rem_axis_idx];
        let mut perm: Vec<usize> = (0..u_shape.len()).collect();
        let ax = perm.remove(rem_axis_idx);
        perm.insert(0, ax);
        let p_vals = permute_slice(u_vals, u_shape, &perm);
        let p_valid = permute_slice(u_valid, u_shape, &perm);
        let p_shape: Vec<usize> = perm.iter().map(|&d| u_shape[d]).collect();
        let tail_len: usize = p_shape[1..].iter().product();

        if axis_len <= 1 {
            next_undiff = Some((p_vals, p_valid, p_shape[1..].to_vec()));
        } else {
            let layer_u = Layer {
                start_axis: 0,
                vals: p_vals,
                valid: p_valid,
            };
            let use_delta = !matches!(config.delta_policy, DeltaPolicy::NoDelta);
            if use_delta {
                let cands = fit_undiff_delta_ar2_cands(
                    &layer_u,
                    axis_len,
                    tail_len,
                    shift,
                    eff_width,
                    config.ols_interp_1gap,
                    config.short_axis_ar1,
                    config.robust_ols,
                );
                let coefs = cands[0];
                let a1_sd = stepdown_ar2_for_mode(coefs, shift, config.startup_mode);
                extra_bits += coef_bit_cost(coefs, shift);
                let (nu, body_p) = peel_undiff_forward(
                    &layer_u,
                    0,
                    axis_len,
                    tail_len,
                    coefs,
                    a1_sd,
                    config.startup_mode,
                    Ma2Coefs::default(),
                    shift,
                    eff_width,
                    config.shadow_mode,
                );
                // Pad body_p shape to match diff_layers' coordinate system (`chosen_so_far` leading dims of 1).
                let mut full_b_shape = vec![1usize; chosen_so_far];
                full_b_shape.extend_from_slice(&p_shape);
                new_diffs.push((body_p.vals, body_p.valid, full_b_shape));
                next_undiff = Some((nu.vals, nu.valid, p_shape[1..].to_vec()));
            } else {
                let cands = fit_body_ar2_cands(
                    core::slice::from_ref(&layer_u),
                    &p_shape,
                    0,
                    shift,
                    config.ols_interp_1gap,
                    config.short_axis_ar1,
                    config.robust_ols,
                );
                let coefs = cands[0];
                let a1_sd = stepdown_ar2_for_mode(coefs, shift, config.startup_mode);
                extra_bits += coef_bit_cost(coefs, shift);
                let mut body_p = layer_u;
                apply_ar2_forward_layer(
                    &mut body_p,
                    &p_shape,
                    0,
                    coefs,
                    a1_sd,
                    config.startup_mode,
                    Ma2Coefs::default(),
                    shift,
                    eff_width,
                    config.shadow_mode,
                );
                let mut full_b_shape = vec![1usize; chosen_so_far];
                full_b_shape.extend_from_slice(&p_shape);
                new_diffs.push((body_p.vals, body_p.valid, full_b_shape));
                next_undiff = None;
            }
        }
    }

    // Estimate total bit cost across all diff_layers + remaining undiff.
    let mut est_bits = extra_bits;
    for (vals, valid, _) in &new_diffs {
        let (cnt, nv) = layer_counts(vals, valid, eff_width);
        if nv > 0 {
            est_bits += best_signed_subexp_k(&cnt, eff_width, k_min_eff).1;
        }
    }
    if let Some((vals, valid, _)) = &next_undiff {
        let (cnt, nv) = layer_counts(vals, valid, eff_width);
        if nv > 0 {
            est_bits += best_signed_subexp_k(&cnt, eff_width, k_min_eff).1;
        }
    }

    (next_undiff, new_diffs, est_bits)
}

/// O(n^2) sequential residual greedy axis-order selector.
///
/// Uses single-axis greedy steps for steps `0..ndim-2`, then evaluates the final 2 remaining axes
/// in both orders with the exact sub-chunk encoder so trailing channel-mode, per-slice `k[c]`, and
/// mask XOR-stride interactions are captured exactly.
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

    // Maintain working cascade state per sampled sub-chunk.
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
            // Exact evaluation of the 2 remaining orders (a, b) vs (b, a).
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
            let mut bits1 = 0usize;
            let mut bits2 = 0usize;
            for (raw, sc_shape) in raw_samples {
                let mut w1 = BitWriter::new();
                let mut tmp = BitBreakdown::default();
                encode_one_subchunk(&mut w1, raw, sc_shape, &plan1, dtype, config, &mut tmp, None);
                bits1 += w1.bit_len();
                let mut w2 = BitWriter::new();
                encode_one_subchunk(&mut w2, raw, sc_shape, &plan2, dtype, config, &mut tmp, None);
                bits2 += w2.bit_len();
            }
            return if bits2 < bits1 { plan2 } else { plan1 };
        }

        let mut best_ci = 0usize;
        let mut best_cost = u64::MAX;
        let mut best_next_states = None;

        for ci in 0..remaining.len() {
            let mut total_cost = 0u64;
            let mut trial_states = Vec::with_capacity(states.len());
            for (u, diffs, w) in &states {
                let (nu, nd, cost) = greedy_step_pass(u, diffs, step, ci, *w, config);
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

/// O(n!) exhaustive permutation selector over sampled sub-chunks.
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
                let (v, m, w) =
                    map_subchunk_for_order_probe(r, dtype, config.nodata, config.float_mode);
                (v, m, s.clone(), w)
            })
            .collect();
        return select_order_greedy_forward(raw_samples, &mapped, ndim, dtype, config);
    }

    let perms = DimPlan::all_permutations(ndim);
    let mut best_plan = DimPlan::identity(ndim);
    let mut best_bits = usize::MAX;

    for plan in perms {
        let mut total_bits = 0usize;
        let mut tmp = BitBreakdown::default();
        for (raw, sc_shape) in raw_samples {
            let mut w = BitWriter::new();
            encode_one_subchunk(&mut w, raw, sc_shape, &plan, dtype, config, &mut tmp, None);
            total_bits += w.bit_len();
        }
        if total_bits < best_bits {
            best_bits = total_bits;
            best_plan = plan;
        }
    }
    best_plan
}

/// Encode an arbitrary ND C-contiguous little-endian byte buffer into a self-describing LPCodec chunk.
pub fn encode_array(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
) -> Result<(Vec<u8>, EncodeStats), LpcodecError> {
    encode_array_inner(data, dtype, shape, config, None)
}

/// Evaluate alternative entropy coders (`Subexp`, `EG_k`, `Rice+Esc`, `Golomb+Esc`, `DepthHuff`,
/// `DepthH0`, `FullH0`) on the exact residual groups produced by `encode_array`.
pub fn evaluate_entropy_coders(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
) -> Result<(usize, EntropyTotals), LpcodecError> {
    let mut acc = EvalAcc::Entropy(EntropyTotals::default());
    let (enc, _stats) = encode_array_inner(data, dtype, shape, config, Some(&mut acc))?;
    match acc {
        EvalAcc::Entropy(t) => Ok((enc.len(), t)),
        _ => unreachable!(),
    }
}

/// Evaluate pair-coding schemes & 1D/2D information-theoretic bounds on the exact residual groups.
pub fn evaluate_pair_coders(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
) -> Result<(usize, PairTotals), LpcodecError> {
    let mut acc = EvalAcc::Pairs(PairTotals::default());
    let (enc, _stats) = encode_array_inner(data, dtype, shape, config, Some(&mut acc))?;
    match acc {
        EvalAcc::Pairs(t) => Ok((enc.len(), t)),
        _ => unreachable!(),
    }
}

/// Evaluate partitioned-k ("sub-sub-chunks for k") schemes on all ND residual layers.
pub fn evaluate_partition_coders(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
) -> Result<(usize, PartitionTotals), LpcodecError> {
    let mut acc = EvalAcc::Partition(PartitionTotals::default());
    let (enc, _stats) = encode_array_inner(data, dtype, shape, config, Some(&mut acc))?;
    match acc {
        EvalAcc::Partition(t) => Ok((enc.len(), t)),
        _ => unreachable!(),
    }
}

fn encode_array_inner(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    mut entropy_acc: Option<&mut EvalAcc>,
) -> Result<(Vec<u8>, EncodeStats), LpcodecError> {
    if !(1..=12).contains(&config.coef_shift) {
        return Err(LpcodecError::InvalidConfig("coef_shift must be in 1..=12"));
    }
    if shape.len() > 15 {
        return Err(LpcodecError::InvalidConfig("ndim must be <= 15"));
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
            if s.len() != ndim || (num_elems > 0 && s.iter().any(|&d| d == 0)) {
                return Err(LpcodecError::InvalidConfig("invalid explicit subchunk_shape"));
            }
            s.clone()
        }
        None => match config.subchunk_policy {
            SubchunkPolicy::Symmetric => compute_subchunk_shape(shape, config.subchunk_target_elems),
            SubchunkPolicy::CorrelationAware => compute_subchunk_shape_corr_aware_inner(
                data,
                dtype,
                shape,
                config.nodata,
                config.subchunk_target_elems,
                config.mag_corr_probe,
            ),
        },
    };

    let full_strides = if num_elems > 0 {
        compute_strides(shape)
    } else {
        vec![0usize; ndim]
    };
    let mut grid = SubchunkGrid::new(shape, &sc_shape)?;

    // Choose DimPlan according to OrderStrategy.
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
                    let (vals, valid, _) =
                        map_subchunk_for_order_probe(&raw, dtype, config.nodata, config.float_mode);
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
                    let (vals, valid, eff_w) =
                        map_subchunk_for_order_probe(&raw, dtype, config.nodata, config.float_mode);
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

    let mut writer = BitWriter::with_capacity_bytes(data.len() / 2 + 64);
    // Write chunk header.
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
    writer.write_bits((config.coef_shift - 1) as u64, 4);
    writer.write_bits(config.k_min.min(63) as u64, 6);
    let sm_id = config.shadow_mode.to_id();
    if sm_id < 3 {
        writer.write_bits(sm_id, 2);
    } else {
        writer.write_bits(3, 2);
        writer.write_bits(sm_id - 3, 3);
    }
    let has_v2_ext = config.startup_mode != StartupMode::RawC1
        || config.warmup_margin_k
        || config.adaptive_short_gap
        || config.palette_subchunk;
    if has_v2_ext {
        writer.write_bits(3, 2); // escape tag in 2-bit kalman_ma slot
        writer.write_bits(config.kalman_ma.order() as u64, 2);
        writer.write_bits(config.startup_mode.to_id(), 4);
        writer.write_bit(config.warmup_margin_k);
        writer.write_bit(config.adaptive_short_gap);
        writer.write_bit(config.palette_subchunk);
    } else {
        writer.write_bits(config.kalman_ma.order() as u64, 2);
    }
    let allow_per_slice_k = !matches!(config.channel_mode, ChannelMode::Off);
    writer.write_bit(allow_per_slice_k);
    writer.write_bit(config.sparse_zero);
    writer.write_bit(config.dominant_bg);
    writer.write_bit(config.enable_rice);

    for &d in shape {
        writer.write_bits(d as u64, 32);
    }
    for &s in &sc_shape {
        writer.write_bits(s as u64, 32);
    }
    for &p in &chosen_plan.perm {
        writer.write_bits(p as u64, 4);
    }
    writer.write_bits(chosen_plan.groups.len() as u64, 4);
    for &g in &chosen_plan.groups {
        writer.write_bits(g as u64, 4);
    }

    let mut stats = EncodeStats {
        chosen_plan: chosen_plan.clone(),
        subchunk_shape: sc_shape.clone(),
        num_subchunks: grid.total_tiles(),
        mode_all_nodata: 0,
        mode_constant: 0,
        mode_raw: 0,
        mode_lp: 0,
        mode_sign_mag: 0,
        bits: BitBreakdown {
            chunk_hdr_bits: writer.bit_len(),
            ..BitBreakdown::default()
        },
    };

    if num_elems == 0 {
        return Ok((writer.finish(), stats));
    }

    let mut origin = vec![0usize; ndim];
    let mut clipped = vec![0usize; ndim];
    while grid.next_tile(&mut origin, &mut clipped) {
        let raw = extract_subchunk_raw(data, dtype, shape, &full_strides, &origin, &clipped);
        let (mode, used_sm) = encode_one_subchunk(
            &mut writer,
            &raw,
            &clipped,
            &chosen_plan,
            dtype,
            config,
            &mut stats.bits,
            entropy_acc.as_deref_mut(),
        );
        if used_sm {
            stats.mode_sign_mag += 1;
        }
        match mode {
            SC_MODE_ALL_NODATA => stats.mode_all_nodata += 1,
            SC_MODE_CONSTANT => stats.mode_constant += 1,
            SC_MODE_RAW => stats.mode_raw += 1,
            SC_MODE_LP => stats.mode_lp += 1,
            _ => {}
        }
    }

    Ok((writer.finish(), stats))
}

/// Decode an LPCodec-encoded chunk buffer, enforcing `max_elements` before allocating output memory.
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
        2 => NodataValue::FloatNaN,
        _ => return Err(LpcodecError::InvalidHeader("invalid nodata kind")),
    };
    let coef_shift = (reader.read_bits(4)? as u32) + 1;
    if !(1..=12).contains(&coef_shift) {
        return Err(LpcodecError::InvalidHeader("invalid coef_shift"));
    }
    let k_min = reader.read_bits(6)? as u32;
    let sm_tag = reader.read_bits(2)?;
    let sm_id = if sm_tag < 3 {
        sm_tag
    } else {
        3 + reader.read_bits(3)?
    };
    let shadow_mode =
        ShadowMode::from_id(sm_id).ok_or(LpcodecError::InvalidHeader("invalid shadow mode"))?;
    let ma_raw = reader.read_bits(2)?;
    let (kalman_ma, startup_mode, allow_warmup_margin_k, allow_adaptive_short_gap, allow_palette) =
        if ma_raw == 3 {
            let km = KalmanMaMode::from_id(reader.read_bits(2)?)
                .ok_or(LpcodecError::InvalidHeader("invalid kalman_ma mode"))?;
            let su = StartupMode::from_id(reader.read_bits(4)?)
                .ok_or(LpcodecError::InvalidHeader("invalid startup mode"))?;
            let wm = reader.read_bit()?;
            let asg = reader.read_bit()?;
            let pal = reader.read_bit()?;
            (km, su, wm, asg, pal)
        } else {
            let km = KalmanMaMode::from_id(ma_raw)
                .ok_or(LpcodecError::InvalidHeader("invalid kalman_ma mode"))?;
            (km, StartupMode::RawC1, false, false, false)
        };
    let allow_per_slice_k = reader.read_bit()?;
    let allow_sparse_zero = reader.read_bit()?;
    let allow_dominant_bg = reader.read_bit()?;
    let allow_rice = reader.read_bit()?;

    let mut shape = Vec::with_capacity(ndim);
    for _ in 0..ndim {
        shape.push(reader.read_bits(32)? as usize);
    }
    let num_elems = checked_num_elements(&shape)?;
    if num_elems > max_elements {
        return Err(LpcodecError::ElementLimitExceeded {
            requested: num_elems,
            limit: max_elements,
        });
    }

    let mut sc_shape = Vec::with_capacity(ndim);
    for _ in 0..ndim {
        let s = reader.read_bits(32)? as usize;
        if s == 0 && !shape.contains(&0) {
            return Err(LpcodecError::InvalidHeader("zero subchunk dimension"));
        }
        sc_shape.push(s);
    }

    let mut perm = Vec::with_capacity(ndim);
    for _ in 0..ndim {
        perm.push(reader.read_bits(4)? as usize);
    }
    let num_groups = reader.read_bits(4)? as usize;
    let mut groups = Vec::with_capacity(num_groups);
    for _ in 0..num_groups {
        groups.push(reader.read_bits(4)? as usize);
    }
    let plan = DimPlan::new(perm, groups).map_err(|_| LpcodecError::InvalidHeader("invalid dim plan"))?;

    if num_elems == 0 {
        return Ok(DecodedArray {
            dtype,
            shape,
            data: Vec::new(),
        });
    }

    let total_bytes = num_elems
        .checked_mul(dtype.byte_width())
        .ok_or(LpcodecError::InvalidHeader("output byte count overflow"))?;
    let mut out = vec![0u8; total_bytes];
    let full_strides = compute_strides(&shape);
    let mut grid = SubchunkGrid::new(&shape, &sc_shape)?;

    let default_nodata_bits = match nodata {
        NodataValue::Bits(b) => b,
        NodataValue::FloatNaN => canonical_nan_bits(dtype),
        NodataValue::None => 0,
    };

    let mut origin = vec![0usize; ndim];
    let mut clipped = vec![0usize; ndim];
    while grid.next_tile(&mut origin, &mut clipped) {
        let n: usize = clipped.iter().product();
        let eff_shape = plan.effective_shape(&clipped);
        let sc_mode = reader.read_bits(2)?;

        let raw_orig = match sc_mode {
            SC_MODE_ALL_NODATA => {
                if matches!(nodata, NodataValue::FloatNaN) && dtype.is_float() {
                    let all_canon = reader.read_bit()?;
                    if all_canon {
                        vec![default_nodata_bits; n]
                    } else {
                        let w = dtype.bit_width();
                        let mut perm_raw = Vec::with_capacity(n);
                        for _ in 0..n {
                            perm_raw.push(reader.read_bits(w)?);
                        }
                        unpermute_slice(&perm_raw, &clipped, &plan.perm)
                    }
                } else {
                    vec![default_nodata_bits; n]
                }
            }
            SC_MODE_CONSTANT => {
                let is_palette = if allow_palette {
                    reader.read_bit()?
                } else {
                    false
                };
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
                        let n_inv = valid.iter().filter(|&&v| !v).count();
                        let w = dtype.bit_width();
                        nan_payloads.reserve(n_inv);
                        for _ in 0..n_inv {
                            nan_payloads.push(reader.read_bits(w)?);
                        }
                    }
                }
                if is_palette {
                    let k_sym = (reader.read_bits(4)? as usize) + 2;
                    let w = dtype.bit_width();
                    let mut pal = Vec::with_capacity(k_sym);
                    for _ in 0..k_sym {
                        pal.push(reader.read_bits(w)?);
                    }
                    let bits_idx = (usize::BITS - (k_sym - 1).leading_zeros()) as usize;
                    let mut g_idx = vec![0usize; n];
                    for bp in 0..bits_idx {
                        let plane = decode_mask(&mut reader, n, &eff_shape)?;
                        for i in 0..n {
                            if plane[i] {
                                g_idx[i] |= 1usize << bp;
                            }
                        }
                    }
                    let mut perm_raw = Vec::with_capacity(n);
                    let mut ni = 0usize;
                    for (i, &ok) in valid.iter().enumerate() {
                        if ok {
                            // Invert 4-bit Gray code `g = idx ^ (idx >> 1)`.
                            let mut idx = g_idx[i];
                            idx ^= idx >> 2;
                            idx ^= idx >> 1;
                            if idx >= k_sym {
                                return Err(LpcodecError::InvalidHeader(
                                    "palette index out of range",
                                ));
                            }
                            perm_raw.push(pal[idx]);
                        } else if !all_canon {
                            perm_raw.push(nan_payloads[ni]);
                            ni += 1;
                        } else {
                            perm_raw.push(default_nodata_bits);
                        }
                    }
                    unpermute_slice(&perm_raw, &clipped, &plan.perm)
                } else {
                    let val_raw = reader.read_bits(dtype.bit_width())?;
                    let mut perm_raw = Vec::with_capacity(n);
                    let mut ni = 0usize;
                    for &ok in &valid {
                        if ok {
                            perm_raw.push(val_raw);
                        } else if !all_canon {
                            perm_raw.push(nan_payloads[ni]);
                            ni += 1;
                        } else {
                            perm_raw.push(default_nodata_bits);
                        }
                    }
                    unpermute_slice(&perm_raw, &clipped, &plan.perm)
                }
            }
            SC_MODE_RAW => {
                let bw = dtype.byte_width();
                let slice = reader.read_aligned_bytes(n * bw)?;
                let mut orig = Vec::with_capacity(n);
                for i in 0..n {
                    orig.push(read_raw_element(slice, dtype, i));
                }
                orig
            }
            SC_MODE_LP => {
                let perm_raw = decode_subchunk_lp_body(
                    &mut reader,
                    &eff_shape,
                    n,
                    dtype,
                    nodata,
                    coef_shift,
                    k_min,
                    shadow_mode,
                    startup_mode,
                    kalman_ma.order(),
                    allow_per_slice_k,
                    allow_sparse_zero,
                    allow_dominant_bg,
                    allow_rice,
                    allow_warmup_margin_k,
                    allow_adaptive_short_gap,
                )?;
                unpermute_slice(&perm_raw, &clipped, &plan.perm)
            }
            _ => return Err(LpcodecError::InvalidHeader("invalid subchunk mode")),
        };

        scatter_subchunk_raw(&mut out, dtype, &shape, &full_strides, &origin, &clipped, &raw_orig);
    }

    Ok(DecodedArray {
        dtype,
        shape,
        data: out,
    })
}
