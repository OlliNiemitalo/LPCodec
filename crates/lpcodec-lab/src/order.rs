//! Dimension-order and dimension-flattening plans plus automated axis-order selection
//! (O(n) correlation heuristic, O(n^2) sequential residual greedy, and O(n!) exhaustive).

use crate::error::LpcodecError;

/// Axis permutation and contiguous flattening plan for an `ndim`-dimensional array/sub-chunk.
///
/// Axes are first permuted into `perm`, then consecutive groups of sizes `groups` (summing to
/// `ndim`) are flattened into a single axis each.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DimPlan {
    pub perm: Vec<usize>,
    pub groups: Vec<usize>,
}

impl DimPlan {
    pub fn identity(ndim: usize) -> Self {
        Self {
            perm: (0..ndim).collect(),
            groups: vec![1; ndim],
        }
    }

    pub fn from_perm(perm: Vec<usize>) -> Result<Self, LpcodecError> {
        let ndim = perm.len();
        let plan = Self {
            perm,
            groups: vec![1; ndim],
        };
        plan.validate(ndim)?;
        Ok(plan)
    }

    pub fn new(perm: Vec<usize>, groups: Vec<usize>) -> Result<Self, LpcodecError> {
        let ndim = perm.len();
        let plan = Self { perm, groups };
        plan.validate(ndim)?;
        Ok(plan)
    }

    pub fn flattened_1d(ndim: usize) -> Self {
        Self {
            perm: (0..ndim).collect(),
            groups: if ndim == 0 { vec![] } else { vec![ndim] },
        }
    }

    pub fn validate(&self, ndim: usize) -> Result<(), LpcodecError> {
        if self.perm.len() != ndim {
            return Err(LpcodecError::InvalidConfig("perm length mismatch"));
        }
        let mut seen = vec![false; ndim];
        for &a in &self.perm {
            if a >= ndim || seen[a] {
                return Err(LpcodecError::InvalidConfig("perm is not a valid permutation"));
            }
            seen[a] = true;
        }
        if ndim == 0 {
            if !self.groups.is_empty() {
                return Err(LpcodecError::InvalidConfig("groups must be empty for 0D"));
            }
            return Ok(());
        }
        let mut sum = 0usize;
        for &g in &self.groups {
            if g == 0 {
                return Err(LpcodecError::InvalidConfig("group size must be >= 1"));
            }
            sum += g;
        }
        if sum != ndim {
            return Err(LpcodecError::InvalidConfig("groups sum must equal ndim"));
        }
        Ok(())
    }

    pub fn is_identity_perm(&self) -> bool {
        self.perm.iter().enumerate().all(|(i, &p)| i == p)
    }

    /// Compute the effective shape after applying `perm` and then flattening according to `groups`.
    pub fn effective_shape(&self, shape: &[usize]) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.groups.len());
        let mut idx = 0;
        for &g in &self.groups {
            let mut prod = 1usize;
            for _ in 0..g {
                prod *= shape[self.perm[idx]];
                idx += 1;
            }
            out.push(prod);
        }
        out
    }

    /// All `2^(ndim - 1)` contiguous axis flattenings (compositions of `ndim`) under identity order.
    pub fn contiguous_flattenings(ndim: usize) -> Vec<Self> {
        if ndim == 0 {
            return vec![Self::identity(0)];
        }
        let num_splits = 1usize << (ndim - 1);
        let mut plans = Vec::with_capacity(num_splits);
        for mask in 0..num_splits {
            let mut groups = Vec::new();
            let mut cur = 1usize;
            for bit in 0..(ndim - 1) {
                if (mask & (1 << bit)) != 0 {
                    groups.push(cur);
                    cur = 1;
                } else {
                    cur += 1;
                }
            }
            groups.push(cur);
            plans.push(Self {
                perm: (0..ndim).collect(),
                groups,
            });
        }
        plans
    }

    /// All `ndim!` full-ND permutations (for `ndim <= 6`).
    pub fn all_permutations(ndim: usize) -> Vec<Self> {
        let mut perms = Vec::new();
        let mut cur: Vec<usize> = (0..ndim).collect();
        generate_perms(&mut cur, 0, &mut perms);
        perms
            .into_iter()
            .map(|p| Self {
                perm: p,
                groups: vec![1; ndim],
            })
            .collect()
    }

    /// Human-readable label, e.g. "(0,1,2,3)" or "([0*1],2,3)".
    pub fn label(&self) -> String {
        let mut parts = Vec::with_capacity(self.groups.len());
        let mut idx = 0;
        for &g in &self.groups {
            if g == 1 {
                parts.push(self.perm[idx].to_string());
                idx += 1;
            } else {
                let joined: Vec<String> = self.perm[idx..idx + g]
                    .iter()
                    .map(|a| a.to_string())
                    .collect();
                parts.push(format!("[{}]", joined.join("*")));
                idx += g;
            }
        }
        format!("({})", parts.join(","))
    }
}

fn generate_perms(arr: &mut [usize], start: usize, out: &mut Vec<Vec<usize>>) {
    if start == arr.len() {
        out.push(arr.to_vec());
        return;
    }
    for i in start..arr.len() {
        arr.swap(start, i);
        generate_perms(arr, start + 1, out);
        arr.swap(start, i);
    }
}

/// Strategy for selecting axis cascade order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OrderStrategy {
    /// Use the explicit `DimPlan` (default: identity order, no flattening).
    Fixed(DimPlan),
    /// Fast O(n) heuristic ranking axes by normalized lag-1 difference variance / correlation.
    GreedyCorr,
    /// O(n^2) sequential greedy: at each cascade step `p`, test each remaining axis and commit
    /// the axis giving the lowest residual + anchor bit cost.
    GreedyForward,
    /// Exhaustive O(n!) combinatorics over all permutations (falls back to GreedyForward if n > 6).
    Exhaustive,
}

/// Compute row-major strides for `shape`.
pub fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let n = shape.len();
    let mut strides = vec![1usize; n];
    for i in (0..n.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// Permute a C-contiguous buffer of `T` from `src_shape` into axis order `perm` (row-batched).
pub fn permute_slice<T: Copy + Default>(src: &[T], src_shape: &[usize], perm: &[usize]) -> Vec<T> {
    let ndim = src_shape.len();
    let total = src.len();
    if ndim <= 1 || total == 0 || perm.iter().enumerate().all(|(i, &p)| i == p) {
        return src.to_vec();
    }
    let mut dst = vec![T::default(); total];
    let src_strides = compute_strides(src_shape);
    let dst_shape: Vec<usize> = perm.iter().map(|&p| src_shape[p]).collect();
    let perm_src_strides: Vec<usize> = perm.iter().map(|&p| src_strides[p]).collect();

    let row_len = dst_shape[ndim - 1];
    let inner_step = perm_src_strides[ndim - 1];
    let outer_rows = total / row_len;
    let outer_ndim = ndim - 1;
    let mut coord = [0usize; 16];
    let mut src_row_base = 0usize;

    for r in 0..outer_rows {
        let dst_off = r * row_len;
        if inner_step == 1 {
            dst[dst_off..dst_off + row_len]
                .copy_from_slice(&src[src_row_base..src_row_base + row_len]);
        } else {
            let mut s = src_row_base;
            for slot in &mut dst[dst_off..dst_off + row_len] {
                *slot = src[s];
                s += inner_step;
            }
        }
        for d in (0..outer_ndim).rev() {
            coord[d] += 1;
            src_row_base += perm_src_strides[d];
            if coord[d] < dst_shape[d] {
                break;
            }
            src_row_base -= coord[d] * perm_src_strides[d];
            coord[d] = 0;
        }
    }
    dst
}

/// Zero-copy owned inverse permutation when `perm` is identity; row-batched scatter otherwise.
pub fn unpermute_slice_owned<T: Copy + Default>(
    src: Vec<T>,
    orig_shape: &[usize],
    perm: &[usize],
) -> Vec<T> {
    let ndim = orig_shape.len();
    if ndim <= 1 || src.is_empty() || perm.iter().enumerate().all(|(i, &p)| i == p) {
        return src;
    }
    unpermute_slice(&src, orig_shape, perm)
}

/// Inverse of `permute_slice`: map a buffer in `perm` order back to `orig_shape` (row-batched).
pub fn unpermute_slice<T: Copy + Default>(
    src: &[T],
    orig_shape: &[usize],
    perm: &[usize],
) -> Vec<T> {
    let ndim = orig_shape.len();
    let total = src.len();
    if ndim <= 1 || total == 0 || perm.iter().enumerate().all(|(i, &p)| i == p) {
        return src.to_vec();
    }
    let mut dst = vec![T::default(); total];
    let orig_strides = compute_strides(orig_shape);
    let perm_shape: Vec<usize> = perm.iter().map(|&p| orig_shape[p]).collect();
    let perm_dst_strides: Vec<usize> = perm.iter().map(|&p| orig_strides[p]).collect();

    let row_len = perm_shape[ndim - 1];
    let inner_step = perm_dst_strides[ndim - 1];
    let outer_rows = total / row_len;
    let outer_ndim = ndim - 1;
    let mut coord = [0usize; 16];
    let mut dst_row_base = 0usize;

    for r in 0..outer_rows {
        let src_off = r * row_len;
        if inner_step == 1 {
            dst[dst_row_base..dst_row_base + row_len]
                .copy_from_slice(&src[src_off..src_off + row_len]);
        } else {
            let mut d_idx = dst_row_base;
            for &val in &src[src_off..src_off + row_len] {
                dst[d_idx] = val;
                d_idx += inner_step;
            }
        }
        for d in (0..outer_ndim).rev() {
            coord[d] += 1;
            dst_row_base += perm_dst_strides[d];
            if coord[d] < perm_shape[d] {
                break;
            }
            dst_row_base -= coord[d] * perm_dst_strides[d];
            coord[d] = 0;
        }
    }
    dst
}

/// Fast O(n) axis ranking by normalized lag-1 difference variance across sampled sub-chunks.
///
/// Axes with lower `E[(x_t - x_{t-1})^2] / (Var(x) + eps)` (smoother / higher correlation) are
/// placed earlier in the cascade; axes of length 1 are placed last.
pub fn select_order_greedy_corr(
    samples: &[(Vec<i64>, Vec<bool>, Vec<usize>)],
    ndim: usize,
) -> DimPlan {
    if ndim <= 1 || samples.is_empty() {
        return DimPlan::identity(ndim);
    }
    let mut diff_sq_sum = vec![0.0f64; ndim];
    let mut pair_count = vec![0u64; ndim];
    let mut axis_max_len = vec![1usize; ndim];
    let mut total_sum = 0.0f64;
    let mut total_sq = 0.0f64;
    let mut total_valid = 0u64;

    for (vals, valid, shape) in samples {
        let strides = compute_strides(shape);
        for d in 0..ndim {
            axis_max_len[d] = axis_max_len[d].max(shape[d]);
        }
        for (&v, &ok) in vals.iter().zip(valid.iter()) {
            if ok {
                let vf = v as f64;
                total_sum += vf;
                total_sq += vf * vf;
                total_valid += 1;
            }
        }
        for d in 0..ndim {
            let len = shape[d];
            if len < 2 {
                continue;
            }
            let inner = strides[d];
            let block = len * inner;
            let outer = vals.len() / block;
            for o in 0..outer {
                let base = o * block;
                for i in 0..inner {
                    for t in 1..len {
                        let idx0 = base + (t - 1) * inner + i;
                        let idx1 = base + t * inner + i;
                        if valid[idx0] && valid[idx1] {
                            let diff = (vals[idx1] as f64) - (vals[idx0] as f64);
                            diff_sq_sum[d] += diff * diff;
                            pair_count[d] += 1;
                        }
                    }
                }
            }
        }
    }

    let var = if total_valid > 1 {
        let mean = total_sum / (total_valid as f64);
        (total_sq / (total_valid as f64) - mean * mean).max(1.0)
    } else {
        1.0
    };

    let mut axes: Vec<usize> = (0..ndim).collect();
    axes.sort_by(|&a, &b| {
        let score = |d: usize| -> f64 {
            if axis_max_len[d] <= 1 || pair_count[d] == 0 {
                return f64::INFINITY;
            }
            let mse = diff_sq_sum[d] / (pair_count[d] as f64);
            let norm = mse / var;
            // Small penalty for very short axes (anchor face fraction = 1/L).
            let anchor_pen = 1.0 + 0.5 / (axis_max_len[d] as f64);
            norm * anchor_pen
        };
        score(a)
            .partial_cmp(&score(b))
            .unwrap_or(core::cmp::Ordering::Equal)
            .then_with(|| axis_max_len[b].cmp(&axis_max_len[a]))
            .then_with(|| a.cmp(&b))
    });

    DimPlan {
        perm: axes,
        groups: vec![1; ndim],
    }
}
