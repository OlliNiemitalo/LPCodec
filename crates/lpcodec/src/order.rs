//! Dimension-order and dimension-flattening plans plus automated axis-order selection
//! (O(n) correlation heuristic, O(n^2) sequential residual greedy, and O(n!) exhaustive).

use crate::error::LpcodecError;
use vstd::prelude::*;

verus! {

/// Spec predicate: `perm` is a valid permutation of `0..ndim`.
pub open spec fn is_valid_perm(perm: Seq<usize>, ndim: nat) -> bool {
    perm.len() == ndim
        && (forall|i: int| 0 <= i < perm.len() ==> perm[i] < ndim)
        && (forall|i: int, j: int| 0 <= i < perm.len() && 0 <= j < perm.len() && i != j ==> perm[i] != perm[j])
}

/// Sum of `groups[start..groups.len()]`.
pub open spec fn groups_sum(groups: Seq<usize>, start: int) -> nat
    decreases groups.len() - start,
{
    if start < 0 || start >= groups.len() {
        0nat
    } else {
        (groups[start] as nat) + groups_sum(groups, start + 1)
    }
}

/// Product of `shape[start..shape.len()]` in mathematical `nat`.
pub open spec fn shape_suffix_prod(shape: Seq<usize>, start: int) -> nat
    decreases shape.len() - start,
{
    if start < 0 || start >= shape.len() {
        1nat
    } else {
        (shape[start] as nat) * shape_suffix_prod(shape, start + 1)
    }
}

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
    pub open spec fn wf(&self, ndim: nat) -> bool {
        is_valid_perm(self.perm@, ndim)
            && (ndim == 0 ==> self.groups@.len() == 0)
            && (forall|i: int| 0 <= i < self.groups@.len() ==> self.groups@[i] >= 1)
            && groups_sum(self.groups@, 0) == ndim
    }

    pub fn new(perm: Vec<usize>, groups: Vec<usize>) -> (res: Result<Self, LpcodecError>)
        ensures
            match res {
                Ok(p) => p.wf(perm@.len()) && p.perm@.len() == perm@.len(),
                Err(_) => true,
            },
    {
        let ndim = perm.len();
        let plan = Self { perm, groups };
        plan.validate(ndim)?;
        Ok(plan)
    }

    pub fn validate(&self, ndim: usize) -> (res: Result<(), LpcodecError>)
        ensures
            res.is_ok() ==> self.wf(ndim as nat),
            res.is_ok() ==> self.perm@.len() == ndim,
    {
        if self.perm.len() != ndim {
            return Err(LpcodecError::InvalidConfig("perm length mismatch"));
        }
        let mut seen: Vec<bool> = Vec::with_capacity(ndim);
        let mut s_i: usize = 0;
        while s_i < ndim
            invariant
                0 <= s_i <= ndim,
                seen@.len() == s_i,
                forall|k: int| 0 <= k < s_i ==> !seen@[k],
            decreases ndim - s_i,
        {
            seen.push(false);
            s_i += 1;
        }

        let mut i: usize = 0;
        while i < ndim
            invariant
                0 <= i <= ndim,
                self.perm@.len() == ndim,
                seen@.len() == ndim,
                forall|k: int| 0 <= k < i ==> self.perm@[k] < ndim,
                forall|k: int| 0 <= k < i ==> seen@[#[trigger] self.perm@[k] as int],
                forall|k: int| 0 <= k < ndim && seen@[k] ==> exists|p: int| 0 <= p < i && self.perm@[p] == k,
                forall|p: int, q: int| 0 <= p < i && 0 <= q < i && p != q ==> self.perm@[p] != self.perm@[q],
            decreases ndim - i,
        {
            let a = self.perm[i];
            if a >= ndim || seen[a] {
                return Err(LpcodecError::InvalidConfig("perm is not a valid permutation"));
            }
            seen.set(a, true);
            i += 1;
        }

        if ndim == 0 {
            if self.groups.len() != 0 {
                return Err(LpcodecError::InvalidConfig("groups must be empty for 0D"));
            }
            return Ok(());
        }
        let mut sum: usize = 0;
        let mut gi: usize = 0;
        while gi < self.groups.len()
            invariant
                0 <= gi <= self.groups@.len(),
                sum <= ndim,
                sum as nat + groups_sum(self.groups@, gi as int) == groups_sum(self.groups@, 0),
                forall|k: int| 0 <= k < gi ==> self.groups@[k] >= 1,
            decreases self.groups@.len() - gi,
        {
            let g = self.groups[gi];
            if g == 0 || g > ndim - sum {
                return Err(LpcodecError::InvalidConfig("groups sum must equal ndim"));
            }
            proof {
                assert(groups_sum(self.groups@, gi as int) == (g as nat) + groups_sum(self.groups@, gi as int + 1));
            }
            sum += g;
            gi += 1;
        }
        if sum != ndim {
            return Err(LpcodecError::InvalidConfig("groups sum must equal ndim"));
        }
        proof {
            assert(groups_sum(self.groups@, self.groups@.len() as int) == 0nat);
        }
        Ok(())
    }

    pub fn is_identity_perm(&self) -> (res: bool)
        ensures
            res <==> (forall|i: int| 0 <= i < self.perm@.len() ==> self.perm@[i] == i),
    {
        let mut i: usize = 0;
        while i < self.perm.len()
            invariant
                0 <= i <= self.perm@.len(),
                forall|k: int| 0 <= k < i ==> self.perm@[k] == k,
            decreases self.perm@.len() - i,
        {
            if self.perm[i] != i {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Overflow-checked effective shape after applying `perm` and flattening according to `groups`.
    pub fn effective_shape_checked(&self, shape: &[usize]) -> (res: Result<Vec<usize>, LpcodecError>)
        requires
            self.wf(shape@.len()),
        ensures
            match res {
                Ok(out) => out@.len() == self.groups@.len(),
                Err(_) => true,
            },
    {
        let mut out: Vec<usize> = Vec::with_capacity(self.groups.len());
        let mut idx: usize = 0;
        let mut gi: usize = 0;
        while gi < self.groups.len()
            invariant
                0 <= gi <= self.groups@.len(),
                self.wf(shape@.len()),
                idx as nat + groups_sum(self.groups@, gi as int) == shape@.len() as nat,
                out@.len() == gi,
            decreases self.groups@.len() - gi,
        {
            let g = self.groups[gi];
            proof {
                assert(groups_sum(self.groups@, gi as int) == (g as nat) + groups_sum(self.groups@, gi as int + 1));
            }
            let mut prod: usize = 1;
            let ghost prev_idx: usize = idx;
            let mut j: usize = 0;
            while j < g
                invariant
                    0 <= j <= g,
                    self.wf(shape@.len()),
                    idx == prev_idx + j,
                    prev_idx + g <= shape@.len(),
                decreases g - j,
            {
                let d = shape[self.perm[idx]];
                if d == 0 {
                    prod = 0;
                } else if prod > usize::MAX / d {
                    return Err(LpcodecError::InvalidHeader("effective shape product overflow"));
                } else {
                    proof {
                        assert(prod * d <= usize::MAX) by (nonlinear_arith)
                            requires d > 0, prod <= usize::MAX / d;
                    }
                    prod *= d;
                }
                idx += 1;
                j += 1;
            }
            out.push(prod);
            gi += 1;
        }
        Ok(out)
    }
}

/// Verified panic-free inverse permutation for `u64` slices (`unpermute_slice` for decoder).
pub fn unpermute_u64_checked(
    src: &[u64],
    orig_shape: &[usize],
    perm: &[usize],
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        is_valid_perm(perm@, orig_shape@.len()),
    ensures
        match res {
            Ok(dst) => dst@.len() == src@.len(),
            Err(_) => true,
        },
{
    let ndim = orig_shape.len();
    let total = src.len();
    let mut is_id = true;
    let mut ii: usize = 0;
    while ii < ndim
        invariant
            0 <= ii <= ndim,
            perm@.len() == ndim,
        decreases ndim - ii,
    {
        if perm[ii] != ii {
            is_id = false;
            break;
        }
        ii += 1;
    }
    if ndim <= 1 || is_id || total == 0 {
        let mut copy: Vec<u64> = Vec::with_capacity(total);
        let mut k: usize = 0;
        while k < total
            invariant
                0 <= k <= total,
                total == src@.len(),
                copy@.len() == k,
            decreases total - k,
        {
            copy.push(src[k]);
            k += 1;
        }
        return Ok(copy);
    }

    let orig_strides = match compute_strides_checked(orig_shape) {
        Some(s) => s,
        None => return Err(LpcodecError::InvalidHeader("stride overflow in unpermute")),
    };
    let mut perm_shape: Vec<usize> = Vec::with_capacity(ndim);
    let mut perm_dst_strides: Vec<usize> = Vec::with_capacity(ndim);
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            is_valid_perm(perm@, ndim as nat),
            orig_shape@.len() == ndim,
            orig_strides@.len() == ndim,
            perm_shape@.len() == d,
            perm_dst_strides@.len() == d,
        decreases ndim - d,
    {
        let p = perm[d];
        perm_shape.push(orig_shape[p]);
        perm_dst_strides.push(orig_strides[p]);
        d += 1;
    }

    let mut dst: Vec<u64> = Vec::with_capacity(total);
    let mut di: usize = 0;
    while di < total
        invariant
            0 <= di <= total,
            dst@.len() == di,
        decreases total - di,
    {
        dst.push(0);
        di += 1;
    }

    let mut coord: Vec<usize> = Vec::with_capacity(ndim);
    let mut ci: usize = 0;
    while ci < ndim
        invariant
            0 <= ci <= ndim,
            coord@.len() == ci,
        decreases ndim - ci,
    {
        coord.push(0);
        ci += 1;
    }

    let mut dst_idx: usize = 0;
    let mut src_idx: usize = 0;
    while src_idx < total
        invariant
            0 <= src_idx <= total,
            total == src@.len(),
            dst@.len() == total,
            coord@.len() == ndim,
            perm_shape@.len() == ndim,
            perm_dst_strides@.len() == ndim,
        decreases total - src_idx,
    {
        if dst_idx >= total {
            return Err(LpcodecError::InvalidHeader("unpermute index out of bounds"));
        }
        dst.set(dst_idx, src[src_idx]);
        if src_idx + 1 < total {
            let mut k: usize = ndim;
            while k > 0
                invariant
                    0 <= k <= ndim,
                    coord@.len() == ndim,
                    perm_shape@.len() == ndim,
                    perm_dst_strides@.len() == ndim,
                decreases k,
            {
                k -= 1;
                if perm_shape[k] > 0 && coord[k] < perm_shape[k] - 1 {
                    coord.set(k, coord[k] + 1);
                    let step = perm_dst_strides[k];
                    if dst_idx > usize::MAX - step {
                        return Err(LpcodecError::InvalidHeader("unpermute offset overflow"));
                    }
                    dst_idx += step;
                    break;
                } else {
                    let old_c = coord[k];
                    let step = perm_dst_strides[k];
                    let back = if step == 0 || old_c == 0 {
                        0usize
                    } else if old_c > usize::MAX / step {
                        return Err(LpcodecError::InvalidHeader("unpermute rollback overflow"));
                    } else {
                        proof {
                            assert(old_c * step <= usize::MAX) by (nonlinear_arith)
                                requires step > 0, old_c <= usize::MAX / step;
                        }
                        old_c * step
                    };
                    if back > dst_idx {
                        return Err(LpcodecError::InvalidHeader("unpermute offset underflow"));
                    }
                    dst_idx -= back;
                    coord.set(k, 0);
                }
            }
        }
        src_idx += 1;
    }
    Ok(dst)
}

/// Compute row-major strides for `shape` with overflow-safe multiplication.
pub fn compute_strides_checked(shape: &[usize]) -> (res: Option<Vec<usize>>)
    ensures
        match res {
            Some(s) => s@.len() == shape@.len()
                && (forall|i: int| 0 <= i < shape@.len() ==> s@[i] as nat == shape_suffix_prod(shape@, i + 1)),
            None => true,
        },
{
    let n = shape.len();
    let mut strides: Vec<usize> = Vec::with_capacity(n);
    let mut k: usize = 0;
    while k < n
        invariant
            0 <= k <= n,
            strides@.len() == k,
            forall|j: int| 0 <= j < k ==> strides@[j] == 1usize,
        decreases n - k,
    {
        strides.push(1);
        k += 1;
    }
    if n <= 1 {
        return Some(strides);
    }
    let mut i: usize = n - 1;
    while i > 0
        invariant
            0 <= i <= n - 1,
            n == shape@.len(),
            strides@.len() == n,
            forall|j: int| i <= j < n ==> strides@[j] as nat == shape_suffix_prod(shape@, j + 1),
        decreases i,
    {
        i -= 1;
        let next_s = strides[i + 1];
        let next_d = shape[i + 1];
        let prod = if next_d == 0 {
            0usize
        } else if next_s > usize::MAX / next_d {
            return None;
        } else {
            proof {
                assert(next_s * next_d <= usize::MAX) by (nonlinear_arith)
                    requires next_d > 0, next_s <= usize::MAX / next_d;
            }
            next_s * next_d
        };
        strides.set(i, prod);
        proof {
            assert((prod as nat) == (next_d as nat) * (next_s as nat)) by (nonlinear_arith)
                requires (next_d == 0 && prod == 0) || (next_d > 0 && prod == next_s * next_d);
            assert(shape_suffix_prod(shape@, i + 1) == (next_d as nat) * shape_suffix_prod(shape@, i + 2));
            assert(strides@[i as int] as nat == shape_suffix_prod(shape@, i + 1));
        }
    }
    Some(strides)
}

} // verus!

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

    pub fn flattened_1d(ndim: usize) -> Self {
        Self {
            perm: (0..ndim).collect(),
            groups: if ndim == 0 { vec![] } else { vec![ndim] },
        }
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

/// Permute a C-contiguous buffer of `T` from `src_shape` into axis order `perm`.
pub fn permute_slice<T: Copy + Default>(src: &[T], src_shape: &[usize], perm: &[usize]) -> Vec<T> {
    let ndim = src_shape.len();
    if ndim <= 1 || perm.iter().enumerate().all(|(i, &p)| i == p) {
        return src.to_vec();
    }
    let total = src.len();
    let mut dst = vec![T::default(); total];
    let src_strides = compute_strides(src_shape);
    let dst_shape: Vec<usize> = perm.iter().map(|&p| src_shape[p]).collect();
    let perm_src_strides: Vec<usize> = perm.iter().map(|&p| src_strides[p]).collect();

    let mut coord = vec![0usize; ndim];
    let mut src_idx = 0usize;
    for dst_idx in 0..total {
        dst[dst_idx] = src[src_idx];
        // Increment multi-index in dst order.
        for d in (0..ndim).rev() {
            coord[d] += 1;
            src_idx += perm_src_strides[d];
            if coord[d] < dst_shape[d] {
                break;
            }
            src_idx -= coord[d] * perm_src_strides[d];
            coord[d] = 0;
        }
    }
    dst
}

/// Inverse of `permute_slice`: map a buffer in `perm` order back to `orig_shape`.
pub fn unpermute_slice<T: Copy + Default>(
    src: &[T],
    orig_shape: &[usize],
    perm: &[usize],
) -> Vec<T> {
    let ndim = orig_shape.len();
    if ndim <= 1 || perm.iter().enumerate().all(|(i, &p)| i == p) {
        return src.to_vec();
    }
    let total = src.len();
    let mut dst = vec![T::default(); total];
    let orig_strides = compute_strides(orig_shape);
    let perm_shape: Vec<usize> = perm.iter().map(|&p| orig_shape[p]).collect();
    let perm_dst_strides: Vec<usize> = perm.iter().map(|&p| orig_strides[p]).collect();

    let mut coord = vec![0usize; ndim];
    let mut dst_idx = 0usize;
    for src_idx in 0..total {
        dst[dst_idx] = src[src_idx];
        for d in (0..ndim).rev() {
            coord[d] += 1;
            dst_idx += perm_dst_strides[d];
            if coord[d] < perm_shape[d] {
                break;
            }
            dst_idx -= coord[d] * perm_dst_strides[d];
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
