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
    pub(crate) perm: Vec<usize>,
    pub(crate) groups: Vec<usize>,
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

proof fn lemma_ones_groups_sum(groups: Seq<usize>, start: int)
    requires
        0 <= start <= groups.len(),
        forall|i: int| start <= i < groups.len() ==> #[trigger] groups[i] == 1usize,
    ensures
        groups_sum(groups, start) == (groups.len() - start) as nat,
    decreases groups.len() - start,
{
    if start < groups.len() {
        assert(groups[start] == 1usize);
        lemma_ones_groups_sum(groups, start + 1);
    }
}

impl DimPlan {
    /// Spec view of `perm` (publicly callable; transparent within `lpcodec`).
    pub open(crate) spec fn perm_spec(&self) -> Seq<usize> {
        self.perm@
    }

    /// Spec view of `groups` (publicly callable; transparent within `lpcodec`).
    pub open(crate) spec fn groups_spec(&self) -> Seq<usize> {
        self.groups@
    }

    /// Axis permutation `perm` of `0..ndim`.
    pub fn perm(&self) -> (res: &[usize])
        ensures
            res@ == self.perm_spec(),
    {
        self.perm.as_slice()
    }

    /// Contiguous flattening group sizes summing to `ndim`.
    pub fn groups(&self) -> (res: &[usize])
        ensures
            res@ == self.groups_spec(),
    {
        self.groups.as_slice()
    }

    pub fn identity_verified(ndim: usize) -> (res: Self)
        ensures
            res.wf(ndim as nat),
            res.perm_spec().len() == ndim,
            res.groups_spec().len() == ndim,
    {
        let mut perm: Vec<usize> = Vec::with_capacity(ndim);
        let mut groups: Vec<usize> = Vec::with_capacity(ndim);
        let mut i: usize = 0;
        while i < ndim
            invariant
                0 <= i <= ndim,
                perm@.len() == i,
                groups@.len() == i,
                forall|k: int| 0 <= k < i ==> #[trigger] perm@[k] == k as usize,
                forall|k: int| 0 <= k < i ==> #[trigger] groups@[k] == 1usize,
            decreases ndim - i,
        {
            perm.push(i);
            groups.push(1);
            i += 1;
        }
        proof {
            lemma_ones_groups_sum(groups@, 0);
        }
        Self { perm, groups }
    }

    pub fn clone_verified(&self) -> (res: Self)
        ensures
            res.perm_spec() == self.perm_spec(),
            res.groups_spec() == self.groups_spec(),
            forall|n: nat| #[trigger] self.wf(n) ==> res.wf(n),
    {
        let np = self.perm.len();
        let ng = self.groups.len();
        let mut perm: Vec<usize> = Vec::with_capacity(np);
        let mut groups: Vec<usize> = Vec::with_capacity(ng);
        let mut i: usize = 0;
        while i < np
            invariant
                0 <= i <= np,
                np == self.perm@.len(),
                perm@.len() == i,
                forall|k: int| 0 <= k < i ==> #[trigger] perm@[k] == self.perm@[k],
            decreases np - i,
        {
            perm.push(self.perm[i]);
            i += 1;
        }
        let mut j: usize = 0;
        while j < ng
            invariant
                0 <= j <= ng,
                ng == self.groups@.len(),
                groups@.len() == j,
                forall|k: int| 0 <= k < j ==> #[trigger] groups@[k] == self.groups@[k],
            decreases ng - j,
        {
            groups.push(self.groups[j]);
            j += 1;
        }
        proof {
            assert(perm@ =~= self.perm@);
            assert(groups@ =~= self.groups@);
        }
        Self { perm, groups }
    }

    pub open spec fn wf(&self, ndim: nat) -> bool {
        is_valid_perm(self.perm_spec(), ndim)
            && (ndim == 0 ==> self.groups_spec().len() == 0)
            && (forall|i: int| 0 <= i < self.groups_spec().len() ==> self.groups_spec()[i] >= 1)
            && groups_sum(self.groups_spec(), 0) == ndim
    }

    pub fn identity(ndim: usize) -> (res: Self)
        ensures
            res.wf(ndim as nat),
            res.perm_spec().len() == ndim,
            res.groups_spec().len() == ndim,
    {
        Self::identity_verified(ndim)
    }

    pub fn from_perm(perm: Vec<usize>) -> (res: Result<Self, LpcodecError>)
        ensures
            match res {
                Ok(p) => p.wf(perm@.len()) && p.perm_spec() == perm@,
                Err(_) => !is_valid_perm(perm@, perm@.len()),
            },
    {
        let ndim = perm.len();
        let mut groups: Vec<usize> = Vec::with_capacity(ndim);
        let mut i: usize = 0;
        while i < ndim
            invariant
                0 <= i <= ndim,
                groups@.len() == i,
                forall|k: int| 0 <= k < i ==> #[trigger] groups@[k] == 1usize,
            decreases ndim - i,
        {
            groups.push(1);
            i += 1;
        }
        proof {
            lemma_ones_groups_sum(groups@, 0);
        }
        Self::new(perm, groups)
    }

    pub fn flattened_1d(ndim: usize) -> (res: Self)
        ensures
            res.wf(ndim as nat),
            res.perm_spec().len() == ndim,
    {
        let mut perm: Vec<usize> = Vec::with_capacity(ndim);
        let mut i: usize = 0;
        while i < ndim
            invariant
                0 <= i <= ndim,
                perm@.len() == i,
                forall|k: int| 0 <= k < i ==> #[trigger] perm@[k] == k as usize,
            decreases ndim - i,
        {
            perm.push(i);
            i += 1;
        }
        let mut groups: Vec<usize> = Vec::new();
        if ndim > 0 {
            groups.push(ndim);
            proof {
                assert(groups@.len() == 1 && groups@[0] == ndim);
                assert(groups_sum(groups@, 1) == 0nat);
                assert(groups_sum(groups@, 0) == ndim as nat);
            }
        } else {
            proof {
                assert(groups@.len() == 0);
                assert(groups_sum(groups@, 0) == 0nat);
            }
        }
        Self { perm, groups }
    }

    pub fn new(perm: Vec<usize>, groups: Vec<usize>) -> (res: Result<Self, LpcodecError>)
        ensures
            match res {
                Ok(p) => p.wf(perm@.len())
                    && p.perm_spec() == perm@
                    && p.groups_spec() == groups@,
                Err(_) => !(is_valid_perm(perm@, perm@.len())
                    && (perm@.len() == 0 ==> groups@.len() == 0)
                    && (forall|i: int| 0 <= i < groups@.len() ==> #[trigger] groups@[i] >= 1)
                    && groups_sum(groups@, 0) == perm@.len()),
            },
    {
        let ndim = perm.len();
        let plan = Self { perm, groups };
        plan.validate(ndim)?;
        Ok(plan)
    }

    pub fn validate(&self, ndim: usize) -> (res: Result<(), LpcodecError>)
        ensures
            res.is_ok() <==> self.wf(ndim as nat),
            res.is_ok() ==> self.perm_spec().len() == ndim,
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
                proof {
                    if a < ndim && seen@[a as int] {
                        let p = choose|p: int| 0 <= p < i && self.perm@[p] == a;
                        assert(p != i as int);
                        assert(self.perm@[p] == self.perm@[i as int]);
                    }
                }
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
                proof {
                    assert(groups_sum(self.groups@, gi as int) == (g as nat) + groups_sum(self.groups@, gi as int + 1));
                    if g > ndim - sum {
                        assert(groups_sum(self.groups@, 0) > ndim as nat);
                    }
                }
                return Err(LpcodecError::InvalidConfig("groups sum must equal ndim"));
            }
            proof {
                assert(groups_sum(self.groups@, gi as int) == (g as nat) + groups_sum(self.groups@, gi as int + 1));
            }
            sum += g;
            gi += 1;
        }
        if sum != ndim {
            proof {
                assert(groups_sum(self.groups@, self.groups@.len() as int) == 0nat);
            }
            return Err(LpcodecError::InvalidConfig("groups sum must equal ndim"));
        }
        proof {
            assert(groups_sum(self.groups@, self.groups@.len() as int) == 0nat);
        }
        Ok(())
    }

    pub fn is_identity_perm(&self) -> (res: bool)
        ensures
            res <==> (forall|i: int| 0 <= i < self.perm_spec().len() ==> self.perm_spec()[i] == i),
    {
        let mut i: usize = 0;
        while i < self.perm.len()
            invariant
                0 <= i <= self.perm@.len(),
                forall|k: int| 0 <= k < i ==> self.perm@[k] == k,
            decreases self.perm@.len() - i,
        {
            if self.perm[i] != i {
                proof {
                    assert(self.perm_spec()[i as int] != i);
                }
                return false;
            }
            i += 1;
        }
        true
    }

    /// Overflow-checked effective shape after applying `perm` and flattening according to `groups`.
    /// Validates `self.wf(shape.len())` at runtime (empty `requires` for safe Rust callers).
    pub fn effective_shape_checked(&self, shape: &[usize]) -> (res: Result<Vec<usize>, LpcodecError>)
        ensures
            (self.wf(shape@.len())
                && (forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] >= 1)
                && shape_suffix_prod(shape@, 0) <= usize::MAX as nat) ==> res.is_ok(),
            match res {
                Ok(out) => {
                    self.wf(shape@.len())
                    && out@.len() == self.groups_spec().len()
                    && effective_shape_checked_spec(*self, shape@) == Some(out@)
                    && (((forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] >= 1)
                        && shape_suffix_prod(shape@, 0) <= usize::MAX as nat)
                        ==> (
                            out@ =~= effective_shape_spec(*self, shape@)
                            && (forall|p: int| 0 <= p < out@.len() ==> #[trigger] out@[p] >= 1)
                            && shape_suffix_prod(out@, 0) == shape_suffix_prod(shape@, 0)
                        ))
                }
                Err(_) => !self.wf(shape@.len()) || effective_shape_checked_spec(*self, shape@).is_none(),
            },
    {
        self.validate(shape.len())?;
        self.effective_shape_checked_wf(shape)
    }

    /// Internal fast path when `self.wf(shape@.len())` is already established.
    pub(crate) fn effective_shape_checked_wf(&self, shape: &[usize]) -> (res: Result<Vec<usize>, LpcodecError>)
        requires
            self.wf(shape@.len()),
        ensures
            ((forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] >= 1)
                && shape_suffix_prod(shape@, 0) <= usize::MAX as nat) ==> res.is_ok(),
            match res {
                Ok(out) => {
                    out@.len() == self.groups@.len()
                    && effective_shape_checked_spec(*self, shape@) == Some(out@)
                    && (((forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] >= 1)
                        && shape_suffix_prod(shape@, 0) <= usize::MAX as nat)
                        ==> (
                            out@ =~= effective_shape_spec(*self, shape@)
                            && (forall|p: int| 0 <= p < out@.len() ==> #[trigger] out@[p] >= 1)
                            && shape_suffix_prod(out@, 0) == shape_suffix_prod(shape@, 0)
                        ))
                }
                Err(_) => effective_shape_checked_spec(*self, shape@).is_none(),
            },
    {
        let ghost pshape = perm_shape_spec(shape@, self.perm@);
        let ghost all_pos = (forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] >= 1)
            && shape_suffix_prod(shape@, 0) <= usize::MAX as nat;
        proof {
            lemma_perm_shape_prod_eq(shape@, self.perm@);
            lemma_shape_prod_eq_suffix_prod(pshape);
            if all_pos {
                assert forall|k: int| 0 <= k < pshape.len() implies #[trigger] pshape[k] >= 1 by {
                    let ak = self.perm@[k] as int;
                    assert(0 <= ak < shape@.len());
                    assert(shape@[ak] >= 1);
                };
            }
        }
        let mut out: Vec<usize> = Vec::with_capacity(self.groups.len());
        proof { assert(out@ =~= Seq::empty()); }
        let mut idx: usize = 0;
        let mut gi: usize = 0;
        while gi < self.groups.len()
            invariant
                0 <= gi <= self.groups@.len(),
                self.wf(shape@.len()),
                pshape =~= perm_shape_spec(shape@, self.perm@),
                idx as nat + groups_sum(self.groups@, gi as int) == shape@.len() as nat,
                idx as int == group_offset_spec(self.groups@, gi as int),
                out@.len() == gi,
                effective_shape_loop_spec(pshape, self.groups@, Seq::empty(), 0, 0)
                    == effective_shape_loop_spec(pshape, self.groups@, out@, idx as int, gi as int),
                all_pos == ((forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] >= 1)
                    && shape_suffix_prod(shape@, 0) <= usize::MAX as nat),
                all_pos ==> (
                    (forall|k: int| 0 <= k < pshape.len() ==> #[trigger] pshape[k] >= 1)
                    && crate::dtype::shape_prod_spec(pshape, pshape.len() as int) == shape_suffix_prod(shape@, 0)
                    && crate::dtype::shape_prod_spec(out@, gi as int) == crate::dtype::shape_prod_spec(pshape, idx as int)
                    && (forall|p: int| 0 <= p < gi ==> #[trigger] out@[p] >= 1
                        && out@[p] as nat == group_prod_spec(pshape, group_offset_spec(self.groups@, p), self.groups@[p] as nat))
                ),
            decreases self.groups@.len() - gi,
        {
            proof { reveal(effective_shape_loop_spec); }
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
                    g == self.groups@[gi as int],
                    g >= 1,
                    gi < self.groups@.len(),
                    self.wf(shape@.len()),
                    pshape =~= perm_shape_spec(shape@, self.perm@),
                    prev_idx as int == group_offset_spec(self.groups@, gi as int),
                    idx == prev_idx + j,
                    prev_idx + g <= shape@.len(),
                    effective_shape_loop_spec(pshape, self.groups@, Seq::empty(), 0, 0)
                        == effective_shape_loop_spec(pshape, self.groups@, out@, prev_idx as int, gi as int),
                    group_prod_checked_spec(pshape, prev_idx as int, 1usize, 0, g as nat)
                        == group_prod_checked_spec(pshape, prev_idx as int, prod, j as nat, g as nat),
                    all_pos == ((forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] >= 1)
                        && shape_suffix_prod(shape@, 0) <= usize::MAX as nat),
                    all_pos ==> (
                        (forall|k: int| 0 <= k < pshape.len() ==> #[trigger] pshape[k] >= 1)
                        && crate::dtype::shape_prod_spec(pshape, pshape.len() as int) == shape_suffix_prod(shape@, 0)
                        && prod >= 1
                        && prod as nat == group_prod_spec(pshape, prev_idx as int, j as nat)
                        && crate::dtype::shape_prod_spec(pshape, prev_idx as int) * (prod as nat)
                            == crate::dtype::shape_prod_spec(pshape, idx as int)
                    ),
                decreases g - j,
            {
                let d = shape[self.perm[idx]];
                proof {
                    assert(d == pshape[(prev_idx + j) as int]);
                }
                if d == 0 {
                    proof {
                        if all_pos {
                            assert(pshape[idx as int] >= 1);
                            assert(false);
                        }
                    }
                    prod = 0;
                } else if prod > usize::MAX / d {
                    proof {
                        if all_pos {
                            lemma_shape_prod_pos(pshape, prev_idx as int);
                            let p0 = crate::dtype::shape_prod_spec(pshape, prev_idx as int);
                            assert(d == pshape[idx as int]);
                            assert((prod as nat) * (d as nat) > usize::MAX as nat) by (nonlinear_arith)
                                requires d > 0, prod > usize::MAX / d;
                            assert(p0 * ((prod as nat) * (d as nat)) >= (prod as nat) * (d as nat)) by (nonlinear_arith)
                                requires p0 >= 1;
                            assert((p0 * (prod as nat)) * (d as nat) == p0 * ((prod as nat) * (d as nat))) by (nonlinear_arith);
                            assert(crate::dtype::shape_prod_spec(pshape, (idx + 1) as int)
                                == crate::dtype::shape_prod_spec(pshape, idx as int) * (d as nat));
                            lemma_shape_prod_mono_prefix(pshape, (idx + 1) as int, pshape.len() as int);
                            assert(false);
                        }
                        reveal(effective_shape_loop_spec);
                    }
                    return Err(LpcodecError::InvalidHeader("effective shape product overflow"));
                } else {
                    proof {
                        assert(prod * d <= usize::MAX) by (nonlinear_arith)
                            requires d > 0, prod <= usize::MAX / d;
                        if all_pos {
                            assert(d == pshape[idx as int]);
                            assert(prod * d >= 1) by (nonlinear_arith) requires prod >= 1, d >= 1;
                            let p0 = crate::dtype::shape_prod_spec(pshape, prev_idx as int);
                            assert(p0 * ((prod as nat) * (d as nat)) == (p0 * (prod as nat)) * (d as nat)) by (nonlinear_arith);
                        }
                    }
                    prod *= d;
                }
                idx += 1;
                j += 1;
            }
            let ghost prev_out = out@;
            out.push(prod);
            proof {
                assert(out@ =~= prev_out.push(prod));
                if all_pos {
                    assert(crate::dtype::shape_prod_spec(out@, gi as int) == crate::dtype::shape_prod_spec(prev_out, gi as int)) by {
                        lemma_shape_prod_prefix_eq(out@, prev_out, gi as int);
                    };
                }
            }
            gi += 1;
        }
        proof {
            reveal(effective_shape_loop_spec);
            if all_pos {
                assert(groups_sum(self.groups@, self.groups@.len() as int) == 0nat);
                assert(idx == shape@.len());
                lemma_shape_prod_eq_suffix_prod(out@);
                assert forall|p: int| 0 <= p < out@.len() implies out@[p] == effective_shape_spec(*self, shape@)[p] by {
                    assert(out@[p] >= 1);
                    assert(out@[p] as nat == group_prod_spec(pshape, group_offset_spec(self.groups@, p), self.groups@[p] as nat));
                };
            }
        }
        Ok(out)
    }
}

pub open spec fn group_offset_spec(groups: Seq<usize>, gi: int) -> int
    decreases gi,
{
    if gi <= 0 {
        0int
    } else {
        group_offset_spec(groups, gi - 1) + (groups[gi - 1] as int)
    }
}

pub open spec fn group_prod_spec(pshape: Seq<usize>, start: int, len: nat) -> nat
    decreases len,
{
    if len == 0 {
        1nat
    } else {
        group_prod_spec(pshape, start, (len - 1) as nat) * (pshape[start + (len - 1) as int] as nat)
    }
}

/// Pure spec of `DimPlan::effective_shape_checked(shape)` when no overflow occurs.
pub open spec fn effective_shape_spec(plan: DimPlan, shape: Seq<usize>) -> Seq<usize> {
    let pshape = perm_shape_spec(shape, plan.perm_spec());
    Seq::new(plan.groups_spec().len(), |gi: int| {
        group_prod_spec(pshape, group_offset_spec(plan.groups_spec(), gi), plan.groups_spec()[gi] as nat) as usize
    })
}

pub open spec fn group_prod_checked_spec(
    pshape: Seq<usize>,
    start: int,
    cur: usize,
    j: nat,
    g: nat,
) -> Option<usize>
    decreases g - j,
{
    if j >= g {
        Some(cur)
    } else {
        let d = pshape[start + (j as int)];
        if d == 0 {
            group_prod_checked_spec(pshape, start, 0usize, j + 1, g)
        } else if cur > usize::MAX / d {
            None
        } else {
            group_prod_checked_spec(pshape, start, (cur * d) as usize, j + 1, g)
        }
    }
}

#[verifier::opaque]
pub open spec fn effective_shape_loop_spec(
    pshape: Seq<usize>,
    groups: Seq<usize>,
    acc: Seq<usize>,
    idx: int,
    gi: int,
) -> Option<Seq<usize>>
    decreases groups.len() - gi,
{
    if gi < 0 || gi >= groups.len() {
        Some(acc)
    } else {
        let g = groups[gi];
        match group_prod_checked_spec(pshape, idx, 1usize, 0, g as nat) {
            Some(p) => effective_shape_loop_spec(pshape, groups, acc.push(p), idx + (g as int), gi + 1),
            None => None,
        }
    }
}

pub open spec fn effective_shape_from_seqs_spec(
    perm: Seq<usize>,
    groups: Seq<usize>,
    shape: Seq<usize>,
) -> Option<Seq<usize>> {
    effective_shape_loop_spec(perm_shape_spec(shape, perm), groups, Seq::empty(), 0, 0)
}

pub open spec fn effective_shape_checked_spec(plan: DimPlan, shape: Seq<usize>) -> Option<Seq<usize>> {
    effective_shape_from_seqs_spec(plan.perm_spec(), plan.groups_spec(), shape)
}

proof fn lemma_shape_prod_pos(shape: Seq<usize>, k: int)
    requires
        0 <= k <= shape.len(),
        forall|i: int| 0 <= i < k ==> #[trigger] shape[i] >= 1,
    ensures
        crate::dtype::shape_prod_spec(shape, k) >= 1,
    decreases k,
{
    if k > 0 {
        lemma_shape_prod_pos(shape, k - 1);
        assert(shape[k - 1] >= 1);
        let prev = crate::dtype::shape_prod_spec(shape, k - 1);
        assert(prev * (shape[k - 1] as nat) >= 1) by (nonlinear_arith)
            requires prev >= 1, shape[k - 1] >= 1;
    }
}

proof fn lemma_shape_prod_mono_prefix(shape: Seq<usize>, a: int, b: int)
    requires
        0 <= a <= b <= shape.len(),
        forall|i: int| 0 <= i < shape.len() ==> #[trigger] shape[i] >= 1,
    ensures
        crate::dtype::shape_prod_spec(shape, a) <= crate::dtype::shape_prod_spec(shape, b),
    decreases b - a,
{
    if a < b {
        lemma_shape_prod_mono_prefix(shape, a, b - 1);
        assert(shape[b - 1] >= 1);
        let prev = crate::dtype::shape_prod_spec(shape, b - 1);
        assert(prev <= prev * (shape[b - 1] as nat)) by (nonlinear_arith)
            requires shape[b - 1] >= 1;
    }
}

proof fn lemma_prod_split_eq(shape: Seq<usize>, k: int)
    requires
        0 <= k <= shape.len(),
    ensures
        crate::dtype::shape_prod_spec(shape, k) * shape_suffix_prod(shape, k)
            == shape_suffix_prod(shape, 0),
    decreases k,
{
    if k == 0 {
        assert(crate::dtype::shape_prod_spec(shape, 0) == 1nat);
        assert(1nat * shape_suffix_prod(shape, 0) == shape_suffix_prod(shape, 0));
    } else {
        lemma_prod_split_eq(shape, k - 1);
        let p = crate::dtype::shape_prod_spec(shape, k - 1);
        let d = shape[k - 1] as nat;
        let s = shape_suffix_prod(shape, k);
        assert(crate::dtype::shape_prod_spec(shape, k) == p * d);
        assert(shape_suffix_prod(shape, k - 1) == d * s);
        assert((p * d) * s == p * (d * s)) by (nonlinear_arith);
    }
}

/// Bridge theorem: `dtype::shape_prod_spec(shape, len) == order::shape_suffix_prod(shape, 0)`.
pub proof fn lemma_shape_prod_eq_suffix_prod(shape: Seq<usize>)
    ensures
        crate::dtype::shape_prod_spec(shape, shape.len() as int) == shape_suffix_prod(shape, 0),
{
    lemma_prod_split_eq(shape, shape.len() as int);
    let p = crate::dtype::shape_prod_spec(shape, shape.len() as int);
    assert(shape_suffix_prod(shape, shape.len() as int) == 1nat);
    assert(p * 1nat == p);
}

pub proof fn lemma_dot_from_add(a: Seq<nat>, b: Seq<nat>, strides: Seq<nat>, start: int)
    requires
        a.len() == b.len(),
        a.len() == strides.len(),
        0 <= start <= a.len(),
    ensures
        dot_from(Seq::new(a.len(), |d: int| a[d] + b[d]), strides, start)
            == dot_from(a, strides, start) + dot_from(b, strides, start),
    decreases a.len() - start,
{
    if start < a.len() {
        lemma_dot_from_add(a, b, strides, start + 1);
        let sum_seq = Seq::new(a.len(), |d: int| a[d] + b[d]);
        assert(sum_seq[start] * strides[start] == a[start] * strides[start] + b[start] * strides[start])
            by (nonlinear_arith)
            requires sum_seq[start] == a[start] + b[start];
    }
}

pub proof fn lemma_suffix_prod_mono_pointwise(a: Seq<usize>, b: Seq<usize>, start: int)
    requires
        a.len() == b.len(),
        0 <= start <= a.len(),
        forall|d: int| start <= d < a.len() ==> #[trigger] a[d] <= b[d],
    ensures
        shape_suffix_prod(a, start) <= shape_suffix_prod(b, start),
    decreases a.len() - start,
{
    if start < a.len() {
        lemma_suffix_prod_mono_pointwise(a, b, start + 1);
        assert(a[start] <= b[start]);
        let sa = shape_suffix_prod(a, start + 1);
        let sb = shape_suffix_prod(b, start + 1);
        assert((a[start] as nat) * sa <= (b[start] as nat) * sb) by (nonlinear_arith)
            requires a[start] <= b[start], sa <= sb;
    }
}
/// Pure spec: permuted shape `perm_shape[d] = orig_shape[perm[d]]`.
pub open spec fn perm_shape_spec(orig_shape: Seq<usize>, perm: Seq<usize>) -> Seq<usize> {
    Seq::new(perm.len(), |d: int| orig_shape[perm[d] as int])
}

/// Pure spec: mixed-radix coordinate `d` of flat index `idx` in `shape`.
pub open spec fn coord_at(idx: nat, shape: Seq<usize>, d: int) -> nat {
    let stride = shape_suffix_prod(shape, d + 1);
    if stride == 0 || shape[d] == 0 {
        0nat
    } else {
        (idx / stride) % (shape[d] as nat)
    }
}

/// Pure spec: weighted sum `sum_{d = start..n} coord[d] * strides[d]`.
pub open spec fn dot_from(coord: Seq<nat>, strides: Seq<nat>, start: int) -> nat
    decreases coord.len() - start,
{
    if start < 0 || start >= coord.len() {
        0nat
    } else {
        coord[start] * strides[start] + dot_from(coord, strides, start + 1)
    }
}

/// Pure spec: map a permuted flat index `j` (`0 <= j < prod(orig_shape)`) to its original flat index.
pub open spec fn perm_to_orig_flat(orig_shape: Seq<usize>, perm: Seq<usize>, j: nat) -> nat {
    let pshape = perm_shape_spec(orig_shape, perm);
    let coords = Seq::new(perm.len(), |d: int| coord_at(j, pshape, d));
    let pstrides = Seq::new(perm.len(), |d: int| shape_suffix_prod(orig_shape, perm[d] as int + 1));
    dot_from(coords, pstrides, 0)
}

/// Pure spec: map an original flat index `i` (`0 <= i < prod(orig_shape)`) to its permuted flat index.
pub open spec fn orig_to_perm_flat(orig_shape: Seq<usize>, perm: Seq<usize>, i: nat) -> nat {
    let pshape = perm_shape_spec(orig_shape, perm);
    let oc = Seq::new(orig_shape.len(), |k: int| coord_at(i, orig_shape, k));
    let pc = Seq::new(perm.len(), |d: int| oc[perm[d] as int]);
    let pstrides = Seq::new(perm.len(), |d: int| shape_suffix_prod(pshape, d + 1));
    dot_from(pc, pstrides, 0)
}

/// Pure spec: `permute_u64` result on `src` of shape `orig_shape` under permutation `perm`.
pub open spec fn permute_u64_spec(src: Seq<u64>, orig_shape: Seq<usize>, perm: Seq<usize>) -> Seq<u64> {
    Seq::new(src.len(), |j: int| src[perm_to_orig_flat(orig_shape, perm, j as nat) as int])
}

/// Pure spec: `unpermute_u64` result on `src` of permuted shape back to `orig_shape`.
pub open spec fn unpermute_u64_spec(src: Seq<u64>, orig_shape: Seq<usize>, perm: Seq<usize>) -> Seq<u64> {
    Seq::new(src.len(), |i: int| src[orig_to_perm_flat(orig_shape, perm, i as nat) as int])
}

/// Well-formed `DimPlan` group-count and group-size bounds (`groups.len() <= ndim` and `groups[i] <= ndim`).
pub proof fn lemma_wf_plan_group_bounds(plan: DimPlan, ndim: nat)
    requires
        plan.wf(ndim),
    ensures
        plan.groups_spec().len() <= ndim,
        forall|i: int| 0 <= i < plan.groups_spec().len() ==> plan.groups_spec()[i] <= ndim,
{
    lemma_groups_sum_len_bound(plan.groups@, 0);
}

proof fn lemma_groups_sum_len_bound(groups: Seq<usize>, start: int)
    requires
        0 <= start <= groups.len(),
        forall|i: int| 0 <= i < groups.len() ==> groups[i] >= 1,
    ensures
        (groups.len() - start) as nat <= groups_sum(groups, start),
        forall|i: int| start <= i < groups.len() ==> (groups[i] as nat) <= groups_sum(groups, start),
    decreases groups.len() - start,
{
    if start < groups.len() {
        lemma_groups_sum_len_bound(groups, start + 1);
    }
}

proof fn lemma_suffix_prod_le_full(shape: Seq<usize>, k: int)
    requires
        0 <= k <= shape.len(),
        forall|d: int| 0 <= d < shape.len() ==> shape[d] >= 1,
    ensures
        shape_suffix_prod(shape, k) <= shape_suffix_prod(shape, 0),
    decreases k,
{
    if k > 0 {
        lemma_suffix_prod_le_full(shape, k - 1);
        lemma_suffix_prod_pos(shape, k);
        assert(shape_suffix_prod(shape, k) <= (shape[k - 1] as nat) * shape_suffix_prod(shape, k))
            by (nonlinear_arith)
            requires shape[k - 1] >= 1, shape_suffix_prod(shape, k) >= 1;
    }
}

proof fn lemma_shape_prod_prefix_eq(a: Seq<usize>, b: Seq<usize>, k: int)
    requires
        0 <= k <= a.len(),
        k <= b.len(),
        forall|i: int| 0 <= i < k ==> a[i] == b[i],
    ensures
        crate::dtype::shape_prod_spec(a, k) == crate::dtype::shape_prod_spec(b, k),
    decreases k,
{
    if k > 0 {
        lemma_shape_prod_prefix_eq(a, b, k - 1);
    }
}

pub proof fn lemma_dot_from_term_le(coord: Seq<nat>, strides: Seq<nat>, start: int, k: int)
    requires
        coord.len() == strides.len(),
        0 <= start <= k < coord.len(),
    ensures
        coord[k] * strides[k] <= dot_from(coord, strides, start),
    decreases k - start,
{
    if start < k {
        lemma_dot_from_term_le(coord, strides, start + 1, k);
    }
}

pub proof fn lemma_suffix_prod_pos(shape: Seq<usize>, start: int)
    requires
        0 <= start <= shape.len(),
        forall|d: int| 0 <= d < shape.len() ==> shape[d] >= 1,
    ensures
        shape_suffix_prod(shape, start) >= 1,
    decreases shape.len() - start,
{
    if start < shape.len() {
        lemma_suffix_prod_pos(shape, start + 1);
        assert(shape[start] >= 1);
        assert(shape_suffix_prod(shape, start) == (shape[start] as nat) * shape_suffix_prod(shape, start + 1));
        assert((shape[start] as nat) * shape_suffix_prod(shape, start + 1) >= 1) by (nonlinear_arith)
            requires shape[start] >= 1, shape_suffix_prod(shape, start + 1) >= 1;
    }
}

pub proof fn lemma_dot_from_update(coord: Seq<nat>, strides: Seq<nat>, start: int, k: int, new_v: nat)
    requires
        coord.len() == strides.len(),
        0 <= start <= k < coord.len(),
    ensures
        dot_from(coord.update(k, new_v), strides, start) + coord[k] * strides[k]
            == dot_from(coord, strides, start) + new_v * strides[k],
    decreases k - start,
{
    if start == k {
        assert(coord.update(k, new_v).subrange(start + 1, coord.len() as int) =~= coord.subrange(start + 1, coord.len() as int));
        lemma_dot_from_eq_tail(coord.update(k, new_v), coord, strides, start + 1);
    } else {
        lemma_dot_from_update(coord, strides, start + 1, k, new_v);
    }
}

proof fn lemma_dot_from_eq_tail(a: Seq<nat>, b: Seq<nat>, strides: Seq<nat>, start: int)
    requires
        a.len() == b.len(),
        a.len() == strides.len(),
        0 <= start <= a.len(),
        forall|i: int| start <= i < a.len() ==> a[i] == b[i],
    ensures
        dot_from(a, strides, start) == dot_from(b, strides, start),
    decreases a.len() - start,
{
    if start < a.len() {
        lemma_dot_from_eq_tail(a, b, strides, start + 1);
    }
}

pub proof fn lemma_dot_from_zeros(n: nat, strides: Seq<nat>, start: int)
    requires
        strides.len() == n,
        0 <= start <= n,
    ensures
        dot_from(Seq::new(n, |_i: int| 0nat), strides, start) == 0nat,
    decreases n - start,
{
    if start < n {
        lemma_dot_from_zeros(n, strides, start + 1);
    }
}

/// Core mixed-radix representation theorem: `sum_{d=start..n} coord_at(idx, shape, d) * suffix_prod(shape, d+1) == idx % suffix_prod(shape, start)`.
pub proof fn lemma_mixed_radix_reconstruct(idx: nat, shape: Seq<usize>, start: int)
    requires
        0 <= start <= shape.len(),
        forall|d: int| 0 <= d < shape.len() ==> shape[d] >= 1,
    ensures
        ({
            let coords = Seq::new(shape.len(), |d: int| coord_at(idx, shape, d));
            let strides = Seq::new(shape.len(), |d: int| shape_suffix_prod(shape, d + 1));
            dot_from(coords, strides, start) == idx % shape_suffix_prod(shape, start)
        }),
    decreases shape.len() - start,
{
    let n = shape.len();
    let coords = Seq::new(n, |d: int| coord_at(idx, shape, d));
    let strides = Seq::new(n, |d: int| shape_suffix_prod(shape, d + 1));
    if start == n {
        assert(shape_suffix_prod(shape, n as int) == 1nat);
        assert(idx % 1nat == 0nat);
    } else {
        lemma_mixed_radix_reconstruct(idx, shape, start + 1);
        lemma_suffix_prod_pos(shape, start + 1);
        let s_next = shape_suffix_prod(shape, start + 1);
        let d_len = shape[start] as nat;
        let s_cur = shape_suffix_prod(shape, start);
        assert(shape[start] >= 1);
        assert(s_cur == d_len * s_next);
        assert(coords[start] == (idx / s_next) % d_len);
        assert(strides[start] == s_next);
        // Classic identity: ((idx / s_next) % d_len) * s_next + (idx % s_next) == idx % (d_len * s_next).
        let q = idx / s_next;
        let r = idx % s_next;
        let q_hi = q / d_len;
        let q_lo = q % d_len;
        assert(idx == q * s_next + r && r < s_next) by (nonlinear_arith)
            requires s_next >= 1, q == idx / s_next, r == idx % s_next;
        assert(q == q_hi * d_len + q_lo && q_lo < d_len) by (nonlinear_arith)
            requires d_len >= 1, q_hi == q / d_len, q_lo == q % d_len;
        assert(idx == q_hi * (d_len * s_next) + (q_lo * s_next + r) && q_lo * s_next + r < d_len * s_next) by (nonlinear_arith)
            requires idx == q * s_next + r, r < s_next, q == q_hi * d_len + q_lo, q_lo < d_len, s_next >= 1, d_len >= 1;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            idx as int,
            (d_len * s_next) as int,
            q_hi as int,
            (q_lo * s_next + r) as int,
        );
        assert(idx % s_cur == q_lo * s_next + r);
    }
}

/// Core mixed-radix uniqueness theorem: for any bounded `c[d] < shape[d]`,
/// `coord_at(dot_from(c, strides, 0), shape, k) == c[k]` and `dot_from(c, strides, 0) < shape_suffix_prod(shape, 0)`.
pub proof fn lemma_mixed_radix_decode(c: Seq<nat>, shape: Seq<usize>, start: int)
    requires
        c.len() == shape.len(),
        0 <= start <= shape.len(),
        forall|d: int| 0 <= d < shape.len() ==> shape[d] >= 1 && c[d] < shape[d],
    ensures
        ({
            let strides = Seq::new(shape.len(), |d: int| shape_suffix_prod(shape, d + 1));
            let val = dot_from(c, strides, start);
            val < shape_suffix_prod(shape, start)
                && (forall|k: int| start <= k < shape.len() ==> coord_at(val, shape, k) == c[k])
        }),
    decreases shape.len() - start,
{
    let n = shape.len();
    let strides = Seq::new(n, |d: int| shape_suffix_prod(shape, d + 1));
    if start < n {
        lemma_mixed_radix_decode(c, shape, start + 1);
        lemma_suffix_prod_pos(shape, start + 1);
        let s_next = shape_suffix_prod(shape, start + 1);
        let d_len = shape[start] as nat;
        let tail = dot_from(c, strides, start + 1);
        let val = c[start] * s_next + tail;
        assert(tail < s_next);
        assert(val < d_len * s_next) by (nonlinear_arith)
            requires d_len >= 1, c[start] < d_len, tail < s_next, s_next >= 1, val == c[start] * s_next + tail;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            val as int,
            s_next as int,
            c[start] as int,
            tail as int,
        );
        assert(val / s_next == c[start]);
        vstd::arithmetic::div_mod::lemma_small_mod(c[start], d_len);
        assert(coord_at(val, shape, start) == c[start]);
        assert forall|k: int| start + 1 <= k < n implies coord_at(val, shape, k) == c[k] by {
            lemma_suffix_prod_pos(shape, k + 1);
            let sk = shape_suffix_prod(shape, k + 1);
            let dk = shape[k] as nat;
            // `s_next` is a multiple of `dk * sk`, so adding `c[start] * s_next` does not change `(val / sk) % dk`!
            lemma_suffix_prod_divisible(shape, start + 1, k);
            let mult = shape_suffix_prod(shape, start + 1) / (dk * sk);
            assert(s_next == mult * (dk * sk));
            assert(val == (c[start] * mult * dk) * sk + tail) by (nonlinear_arith)
                requires val == c[start] * s_next + tail, s_next == mult * (dk * sk);
            let q_tail = tail / sk;
            let r_tail = tail % sk;
            assert(tail == q_tail * sk + r_tail && r_tail < sk) by (nonlinear_arith)
                requires sk >= 1, q_tail == tail / sk, r_tail == tail % sk;
            assert(val == (c[start] * mult * dk + q_tail) * sk + r_tail) by (nonlinear_arith)
                requires val == (c[start] * mult * dk) * sk + tail, tail == q_tail * sk + r_tail;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                val as int,
                sk as int,
                (c[start] * mult * dk + q_tail) as int,
                r_tail as int,
            );
            assert(val / sk == c[start] * mult * dk + q_tail);
            let qq = q_tail / dk;
            let qr = q_tail % dk;
            assert(q_tail == qq * dk + qr && qr < dk) by (nonlinear_arith)
                requires dk >= 1, qq == q_tail / dk, qr == q_tail % dk;
            assert(val / sk == (c[start] * mult + qq) * dk + qr) by (nonlinear_arith)
                requires val / sk == c[start] * mult * dk + q_tail, q_tail == qq * dk + qr;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                (val / sk) as int,
                dk as int,
                (c[start] * mult + qq) as int,
                qr as int,
            );
            assert((val / sk) % dk == q_tail % dk);
        };
    }
}

proof fn lemma_suffix_prod_divisible(shape: Seq<usize>, a: int, k: int)
    requires
        0 <= a <= k < shape.len(),
        forall|d: int| 0 <= d < shape.len() ==> shape[d] >= 1,
    ensures
        ({
            let div = (shape[k] as nat) * shape_suffix_prod(shape, k + 1);
            div >= 1 && shape_suffix_prod(shape, a) == (shape_suffix_prod(shape, a) / div) * div
        }),
    decreases k - a,
{
    lemma_suffix_prod_pos(shape, k + 1);
    let div = (shape[k] as nat) * shape_suffix_prod(shape, k + 1);
    assert(div == shape_suffix_prod(shape, k));
    assert(div >= 1) by (nonlinear_arith)
        requires shape[k] >= 1, shape_suffix_prod(shape, k + 1) >= 1, div == (shape[k] as nat) * shape_suffix_prod(shape, k + 1);
    if a == k {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(div as int, div as int, 1, 0);
    } else {
        lemma_suffix_prod_divisible(shape, a + 1, k);
        let q = shape_suffix_prod(shape, a + 1) / div;
        let sa = shape[a] as nat;
        assert(shape_suffix_prod(shape, a) == (sa * q) * div) by (nonlinear_arith)
            requires shape_suffix_prod(shape, a) == sa * shape_suffix_prod(shape, a + 1),
                     shape_suffix_prod(shape, a + 1) == q * div;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            shape_suffix_prod(shape, a) as int,
            div as int,
            (sa * q) as int,
            0,
        );
    }
}

/// Helper: every valid permutation `perm` of `0..n` has a unique inverse permutation `inv`
/// with `perm[inv[k]] == k` and `inv[perm[d]] == d`.
proof fn lemma_perm_has_inverse(perm: Seq<usize>, n: nat) -> (inv: Seq<int>)
    requires
        is_valid_perm(perm, n),
    ensures
        inv.len() == n,
        forall|k: int| 0 <= k < n ==> 0 <= inv[k] < n && perm[inv[k]] == k,
        forall|d: int| 0 <= d < n ==> inv[perm[d] as int] == d,
{
    let inv = Seq::new(n, |k: int| choose|d: int| 0 <= d < n && perm[d] == k);
    assert forall|k: int| 0 <= k < n implies 0 <= inv[k] < n && perm[inv[k]] == k by {
        lemma_perm_surjective_at(perm, n, k);
    };
    assert forall|d: int| 0 <= d < n implies inv[perm[d] as int] == d by {
        let k = perm[d] as int;
        let d2 = inv[k];
        assert(perm[d2] == k);
        if d2 != d {
            assert(perm[d2] != perm[d]);
        }
    };
    inv
}

pub open spec fn range_set(n: nat) -> Set<int>
    decreases n,
{
    if n == 0 {
        Set::empty()
    } else {
        range_set((n - 1) as nat).insert((n - 1) as int)
    }
}

pub open spec fn perm_img_set(perm: Seq<usize>, m: nat) -> Set<int>
    decreases m,
{
    if m == 0 {
        Set::empty()
    } else {
        perm_img_set(perm, (m - 1) as nat).insert(perm[(m - 1) as int] as int)
    }
}

proof fn lemma_range_set_props(n: nat)
    ensures
        range_set(n).len() == n,
        forall|k: int| range_set(n).contains(k) <==> (0 <= k < n),
    decreases n,
{
    if n > 0 {
        lemma_range_set_props((n - 1) as nat);
    }
}

proof fn lemma_perm_img_props(perm: Seq<usize>, n: nat, m: nat)
    requires
        is_valid_perm(perm, n),
        m <= n,
    ensures
        perm_img_set(perm, m).len() == m,
        forall|k: int| perm_img_set(perm, m).contains(k) <==> (exists|d: int| 0 <= d < m && perm[d] == k),
    decreases m,
{
    if m > 0 {
        lemma_perm_img_props(perm, n, (m - 1) as nat);
        let prev = perm_img_set(perm, (m - 1) as nat);
        let x = perm[(m - 1) as int] as int;
        assert(!prev.contains(x)) by {
            if prev.contains(x) {
                let d = choose|d: int| 0 <= d < m - 1 && perm[d] == x;
                assert(d != m - 1);
                assert(perm[d] != perm[(m - 1) as int]);
            }
        };
        assert forall|k: int| perm_img_set(perm, m).contains(k) <==> (exists|d: int| 0 <= d < m && perm[d] == k) by {
            if k == x {
                assert(0 <= m - 1 < m && perm[(m - 1) as int] == x);
            } else {
                if exists|d: int| 0 <= d < m && perm[d] == k {
                    let d = choose|d: int| 0 <= d < m && perm[d] == k;
                    assert(d != m - 1);
                    assert(0 <= d < m - 1 && perm[d] == k);
                }
            }
        };
    }
}

proof fn lemma_perm_surjective_at(perm: Seq<usize>, n: nat, k: int)
    requires
        is_valid_perm(perm, n),
        0 <= k < n,
    ensures
        exists|d: int| 0 <= d < n && perm[d] == k,
{
    lemma_range_set_props(n);
    lemma_perm_img_props(perm, n, n);
    let img = perm_img_set(perm, n);
    let target = range_set(n);
    assert(img.subset_of(target));
    if !img.contains(k) {
        assert(img.subset_of(target.remove(k)));
        vstd::set_lib::lemma_len_subset(img, target.remove(k));
        assert(target.remove(k).len() == n - 1);
        assert(false);
    }
}

/// Permuting `dot_from` preserves the exact total sum (re-indexing a finite sum by a bijection `perm`).
proof fn lemma_dot_sum_perm_invariant(
    a: Seq<nat>,
    b: Seq<nat>,
    perm: Seq<usize>,
    n: nat,
)
    requires
        is_valid_perm(perm, n),
        a.len() == n,
        b.len() == n,
    ensures
        dot_from(
            Seq::new(n, |d: int| a[perm[d] as int]),
            Seq::new(n, |d: int| b[perm[d] as int]),
            0,
        ) == dot_from(a, b, 0),
{
    let ap = Seq::new(n, |d: int| a[perm[d] as int]);
    let bp = Seq::new(n, |d: int| b[perm[d] as int]);
    let terms = Seq::new(n, |k: int| a[k] * b[k]);
    let pterms = Seq::new(n, |d: int| ap[d] * bp[d]);
    assert(pterms =~= Seq::new(n, |d: int| terms[perm[d] as int]));
    lemma_dot_eq_sum(a, b, 0);
    lemma_dot_eq_sum(ap, bp, 0);
    lemma_seq_sum_perm(terms, perm, n);
}

pub open spec fn seq_sum(s: Seq<nat>, start: int) -> nat
    decreases s.len() - start,
{
    if start < 0 || start >= s.len() {
        0nat
    } else {
        s[start] + seq_sum(s, start + 1)
    }
}

proof fn lemma_dot_eq_sum(a: Seq<nat>, b: Seq<nat>, start: int)
    requires
        a.len() == b.len(),
        0 <= start <= a.len(),
    ensures
        dot_from(a, b, start) == seq_sum(Seq::new(a.len(), |i: int| a[i] * b[i]), start),
    decreases a.len() - start,
{
    if start < a.len() {
        lemma_dot_eq_sum(a, b, start + 1);
    }
}

proof fn lemma_seq_sum_update(s: Seq<nat>, start: int, k: int, new_v: nat)
    requires
        0 <= start <= k < s.len(),
    ensures
        seq_sum(s.update(k, new_v), start) + s[k] == seq_sum(s, start) + new_v,
    decreases k - start,
{
    if start == k {
        lemma_seq_sum_eq_tail(s.update(k, new_v), s, start + 1);
    } else {
        lemma_seq_sum_update(s, start + 1, k, new_v);
    }
}

proof fn lemma_seq_sum_eq_tail(a: Seq<nat>, b: Seq<nat>, start: int)
    requires
        a.len() == b.len(),
        0 <= start <= a.len(),
        forall|i: int| start <= i < a.len() ==> a[i] == b[i],
    ensures
        seq_sum(a, start) == seq_sum(b, start),
    decreases a.len() - start,
{
    if start < a.len() {
        lemma_seq_sum_eq_tail(a, b, start + 1);
    }
}

proof fn lemma_seq_sum_zeros(n: nat, start: int)
    requires
        0 <= start <= n,
    ensures
        seq_sum(Seq::new(n, |_i: int| 0nat), start) == 0nat,
    decreases n - start,
{
    if start < n {
        lemma_seq_sum_zeros(n, start + 1);
    }
}

proof fn lemma_seq_sum_perm(terms: Seq<nat>, perm: Seq<usize>, n: nat)
    requires
        is_valid_perm(perm, n),
        terms.len() == n,
    ensures
        seq_sum(Seq::new(n, |d: int| terms[perm[d] as int]), 0) == seq_sum(terms, 0),
{
    lemma_seq_sum_perm_prefix(terms, perm, n, 0);
    let rem0 = Seq::new(n, |k: int| if exists|d: int| 0 <= d < 0 && perm[d] == k { 0nat } else { terms[k] });
    assert(rem0 =~= terms);
}

proof fn lemma_seq_sum_perm_prefix(terms: Seq<nat>, perm: Seq<usize>, n: nat, m: int)
    requires
        is_valid_perm(perm, n),
        terms.len() == n,
        0 <= m <= n,
    ensures
        ({
            let pterms = Seq::new(n, |d: int| terms[perm[d] as int]);
            let rem_terms = Seq::new(n, |k: int| if exists|d: int| 0 <= d < m && perm[d] == k { 0nat } else { terms[k] });
            seq_sum(pterms, m) == seq_sum(rem_terms, 0)
        }),
    decreases n - m,
{
    let pterms = Seq::new(n, |d: int| terms[perm[d] as int]);
    let rem_m = Seq::new(n, |k: int| if exists|d: int| 0 <= d < m && perm[d] == k { 0nat } else { terms[k] });
    if m == n {
        assert forall|k: int| 0 <= k < n implies rem_m[k] == 0nat by {
            lemma_perm_surjective_at(perm, n, k);
        };
        assert(rem_m =~= Seq::new(n, |_k: int| 0nat));
        lemma_seq_sum_zeros(n, 0);
    } else {
        lemma_seq_sum_perm_prefix(terms, perm, n, m + 1);
        let rem_m1 = Seq::new(n, |k: int| if exists|d: int| 0 <= d < m + 1 && perm[d] == k { 0nat } else { terms[k] });
        let km = perm[m] as int;
        assert(rem_m[km] == terms[km]) by {
            if exists|d: int| 0 <= d < m && perm[d] == km {
                let d = choose|d: int| 0 <= d < m && perm[d] == km;
                assert(d != m);
                assert(perm[d] != perm[m]);
            }
        };
        assert(rem_m1 =~= rem_m.update(km, 0nat)) by {
            assert forall|k: int| 0 <= k < n implies rem_m1[k] == rem_m.update(km, 0nat)[k] by {
                if k == km {
                    assert(0 <= m < m + 1 && perm[m] == km);
                } else {
                    assert((exists|d: int| 0 <= d < m + 1 && perm[d] == k)
                        <==> (exists|d: int| 0 <= d < m && perm[d] == k)) by {
                        if exists|d: int| 0 <= d < m + 1 && perm[d] == k {
                            let d = choose|d: int| 0 <= d < m + 1 && perm[d] == k;
                            assert(d != m);
                        }
                    };
                }
            };
        };
        lemma_seq_sum_update(rem_m, 0, km, 0nat);
        assert(seq_sum(rem_m, 0) == seq_sum(rem_m1, 0) + terms[km]);
    }
}

/// Product of a permuted shape equals the product of the original shape.
pub proof fn lemma_perm_shape_prod_eq(orig_shape: Seq<usize>, perm: Seq<usize>)
    requires
        is_valid_perm(perm, orig_shape.len()),
    ensures
        shape_suffix_prod(perm_shape_spec(orig_shape, perm), 0) == shape_suffix_prod(orig_shape, 0),
{
    let n = orig_shape.len();
    lemma_perm_shape_prod_prefix(orig_shape, perm, n, 0);
    let rem0 = Seq::new(n, |k: int| if exists|d: int| 0 <= d < 0 && perm[d] == k { 1usize } else { orig_shape[k] });
    assert(rem0 =~= orig_shape);
}

proof fn lemma_perm_shape_prod_prefix(orig_shape: Seq<usize>, perm: Seq<usize>, n: nat, m: int)
    requires
        is_valid_perm(perm, n),
        orig_shape.len() == n,
        0 <= m <= n,
    ensures
        ({
            let pshape = perm_shape_spec(orig_shape, perm);
            let rem_shape = Seq::new(n, |k: int| if exists|d: int| 0 <= d < m && perm[d] == k { 1usize } else { orig_shape[k] });
            shape_suffix_prod(pshape, m) == shape_suffix_prod(rem_shape, 0)
        }),
    decreases n - m,
{
    let pshape = perm_shape_spec(orig_shape, perm);
    let rem_m = Seq::new(n, |k: int| if exists|d: int| 0 <= d < m && perm[d] == k { 1usize } else { orig_shape[k] });
    if m == n {
        assert forall|k: int| 0 <= k < n implies rem_m[k] == 1usize by {
            lemma_perm_surjective_at(perm, n, k);
        };
        assert(rem_m =~= Seq::new(n, |_k: int| 1usize));
        lemma_suffix_prod_ones(n, 0);
    } else {
        lemma_perm_shape_prod_prefix(orig_shape, perm, n, m + 1);
        let rem_m1 = Seq::new(n, |k: int| if exists|d: int| 0 <= d < m + 1 && perm[d] == k { 1usize } else { orig_shape[k] });
        let km = perm[m] as int;
        assert(rem_m[km] == orig_shape[km]) by {
            if exists|d: int| 0 <= d < m && perm[d] == km {
                let d = choose|d: int| 0 <= d < m && perm[d] == km;
                assert(d != m);
                assert(perm[d] != perm[m]);
            }
        };
        assert(rem_m1 =~= rem_m.update(km, 1usize)) by {
            assert forall|k: int| 0 <= k < n implies rem_m1[k] == rem_m.update(km, 1usize)[k] by {
                if k == km {
                    assert(0 <= m < m + 1 && perm[m] == km);
                } else {
                    assert((exists|d: int| 0 <= d < m + 1 && perm[d] == k)
                        <==> (exists|d: int| 0 <= d < m && perm[d] == k)) by {
                        if exists|d: int| 0 <= d < m + 1 && perm[d] == k {
                            let d = choose|d: int| 0 <= d < m + 1 && perm[d] == k;
                            assert(d != m);
                        }
                    };
                }
            };
        };
        lemma_suffix_prod_update(rem_m, 0, km, 1usize);
        assert(shape_suffix_prod(rem_m, 0) * 1nat == shape_suffix_prod(rem_m1, 0) * (orig_shape[km] as nat));
        assert(shape_suffix_prod(rem_m, 0) == (orig_shape[km] as nat) * shape_suffix_prod(rem_m1, 0))
            by (nonlinear_arith)
            requires shape_suffix_prod(rem_m, 0) * 1nat == shape_suffix_prod(rem_m1, 0) * (orig_shape[km] as nat);
    }
}

proof fn lemma_suffix_prod_ones(n: nat, start: int)
    requires
        0 <= start <= n,
    ensures
        shape_suffix_prod(Seq::new(n, |_i: int| 1usize), start) == 1nat,
    decreases n - start,
{
    if start < n {
        lemma_suffix_prod_ones(n, start + 1);
    }
}

proof fn lemma_suffix_prod_update(s: Seq<usize>, start: int, k: int, new_v: usize)
    requires
        0 <= start <= k < s.len(),
    ensures
        shape_suffix_prod(s, start) * (new_v as nat) == shape_suffix_prod(s.update(k, new_v), start) * (s[k] as nat),
    decreases k - start,
{
    if start == k {
        lemma_suffix_prod_eq_tail(s.update(k, new_v), s, start + 1);
        let tail = shape_suffix_prod(s, start + 1);
        assert(((s[k] as nat) * tail) * (new_v as nat) == ((new_v as nat) * tail) * (s[k] as nat)) by (nonlinear_arith);
    } else {
        lemma_suffix_prod_update(s, start + 1, k, new_v);
        let sa = s[start] as nat;
        let t1 = shape_suffix_prod(s, start + 1);
        let t2 = shape_suffix_prod(s.update(k, new_v), start + 1);
        assert((sa * t1) * (new_v as nat) == (sa * t2) * (s[k] as nat)) by (nonlinear_arith)
            requires t1 * (new_v as nat) == t2 * (s[k] as nat);
    }
}

proof fn lemma_suffix_prod_eq_tail(a: Seq<usize>, b: Seq<usize>, start: int)
    requires
        a.len() == b.len(),
        0 <= start <= a.len(),
        forall|i: int| start <= i < a.len() ==> a[i] == b[i],
    ensures
        shape_suffix_prod(a, start) == shape_suffix_prod(b, start),
    decreases a.len() - start,
{
    if start < a.len() {
        lemma_suffix_prod_eq_tail(a, b, start + 1);
    }
}

/// **THEOREM**: `perm_to_orig_flat` maps `0..total` into `0..total`!
pub proof fn lemma_perm_to_orig_bound(orig_shape: Seq<usize>, perm: Seq<usize>, j: nat)
    requires
        is_valid_perm(perm, orig_shape.len()),
        forall|d: int| 0 <= d < orig_shape.len() ==> orig_shape[d] >= 1,
        j < shape_suffix_prod(orig_shape, 0),
    ensures
        perm_to_orig_flat(orig_shape, perm, j) < shape_suffix_prod(orig_shape, 0),
{
    let n = orig_shape.len();
    let pshape = perm_shape_spec(orig_shape, perm);
    let inv = lemma_perm_has_inverse(perm, n);
    lemma_perm_shape_prod_eq(orig_shape, perm);
    let ostrides = Seq::new(n, |k: int| shape_suffix_prod(orig_shape, k + 1));
    let pc = Seq::new(n, |d: int| coord_at(j, pshape, d));
    let oc = Seq::new(n, |k: int| pc[inv[k]]);
    assert forall|k: int| 0 <= k < n implies orig_shape[k] >= 1 && oc[k] < orig_shape[k] by {
        let d = inv[k];
        assert(pshape[d] == orig_shape[k]);
        lemma_suffix_prod_pos(pshape, d + 1);
        assert(pc[d] < pshape[d]);
    };
    assert(Seq::new(n, |d: int| oc[perm[d] as int]) =~= pc);
    assert(Seq::new(n, |d: int| ostrides[perm[d] as int])
        =~= Seq::new(n, |d: int| shape_suffix_prod(orig_shape, perm[d] as int + 1)));
    lemma_dot_sum_perm_invariant(oc, ostrides, perm, n);
    assert(perm_to_orig_flat(orig_shape, perm, j) == dot_from(oc, ostrides, 0));
    lemma_mixed_radix_decode(oc, orig_shape, 0);
}

/// **THEOREM**: `perm_to_orig_flat` is injective on `0..total`!
pub proof fn lemma_perm_to_orig_injective(orig_shape: Seq<usize>, perm: Seq<usize>, j1: nat, j2: nat)
    requires
        is_valid_perm(perm, orig_shape.len()),
        forall|d: int| 0 <= d < orig_shape.len() ==> orig_shape[d] >= 1,
        j1 < shape_suffix_prod(orig_shape, 0),
        j2 < shape_suffix_prod(orig_shape, 0),
        perm_to_orig_flat(orig_shape, perm, j1) == perm_to_orig_flat(orig_shape, perm, j2),
    ensures
        j1 == j2,
{
    let n = orig_shape.len();
    let total = shape_suffix_prod(orig_shape, 0);
    let pshape = perm_shape_spec(orig_shape, perm);
    let inv = lemma_perm_has_inverse(perm, n);
    lemma_perm_shape_prod_eq(orig_shape, perm);
    let ostrides = Seq::new(n, |k: int| shape_suffix_prod(orig_shape, k + 1));
    let pc1 = Seq::new(n, |d: int| coord_at(j1, pshape, d));
    let pc2 = Seq::new(n, |d: int| coord_at(j2, pshape, d));
    let oc1 = Seq::new(n, |k: int| pc1[inv[k]]);
    let oc2 = Seq::new(n, |k: int| pc2[inv[k]]);
    assert forall|k: int| 0 <= k < n implies orig_shape[k] >= 1 && oc1[k] < orig_shape[k] && oc2[k] < orig_shape[k] by {
        let d = inv[k];
        assert(pshape[d] == orig_shape[k]);
        lemma_suffix_prod_pos(pshape, d + 1);
    };
    assert(Seq::new(n, |d: int| oc1[perm[d] as int]) =~= pc1);
    assert(Seq::new(n, |d: int| oc2[perm[d] as int]) =~= pc2);
    assert(Seq::new(n, |d: int| ostrides[perm[d] as int])
        =~= Seq::new(n, |d: int| shape_suffix_prod(orig_shape, perm[d] as int + 1)));
    lemma_dot_sum_perm_invariant(oc1, ostrides, perm, n);
    lemma_dot_sum_perm_invariant(oc2, ostrides, perm, n);
    lemma_mixed_radix_decode(oc1, orig_shape, 0);
    lemma_mixed_radix_decode(oc2, orig_shape, 0);
    assert(pc1 =~= pc2) by {
        assert forall|d: int| 0 <= d < n implies pc1[d] == pc2[d] by {
            let k = perm[d] as int;
            assert(oc1[k] == coord_at(dot_from(oc1, ostrides, 0), orig_shape, k));
            assert(oc2[k] == coord_at(dot_from(oc2, ostrides, 0), orig_shape, k));
        };
    };
    lemma_mixed_radix_reconstruct(j1, pshape, 0);
    lemma_mixed_radix_reconstruct(j2, pshape, 0);
    vstd::arithmetic::div_mod::lemma_small_mod(j1, total);
    vstd::arithmetic::div_mod::lemma_small_mod(j2, total);
}

/// **THEOREM**: `perm_to_orig_flat` is surjective onto `0..total` (explicit preimage `orig_to_perm_flat`).
pub proof fn lemma_perm_to_orig_surjective(orig_shape: Seq<usize>, perm: Seq<usize>, i: nat) -> (j: nat)
    requires
        is_valid_perm(perm, orig_shape.len()),
        forall|d: int| 0 <= d < orig_shape.len() ==> orig_shape[d] >= 1,
        i < shape_suffix_prod(orig_shape, 0),
    ensures
        j == orig_to_perm_flat(orig_shape, perm, i),
        j < shape_suffix_prod(orig_shape, 0),
        perm_to_orig_flat(orig_shape, perm, j) == i,
{
    let n = orig_shape.len();
    let total = shape_suffix_prod(orig_shape, 0);
    let pshape = perm_shape_spec(orig_shape, perm);
    lemma_perm_shape_prod_eq(orig_shape, perm);
    let ostrides = Seq::new(n, |k: int| shape_suffix_prod(orig_shape, k + 1));
    let pstrides = Seq::new(n, |d: int| shape_suffix_prod(pshape, d + 1));
    let oc = Seq::new(n, |k: int| coord_at(i, orig_shape, k));
    let pc = Seq::new(n, |d: int| oc[perm[d] as int]);
    assert forall|d: int| 0 <= d < n implies pshape[d] >= 1 && pc[d] < pshape[d] by {
        let k = perm[d] as int;
        lemma_suffix_prod_pos(orig_shape, k + 1);
        assert(oc[k] < orig_shape[k]);
    };
    let j = dot_from(pc, pstrides, 0);
    lemma_mixed_radix_decode(pc, pshape, 0);
    let pc2 = Seq::new(n, |d: int| coord_at(j, pshape, d));
    assert(pc2 =~= pc);
    assert(Seq::new(n, |d: int| ostrides[perm[d] as int])
        =~= Seq::new(n, |d: int| shape_suffix_prod(orig_shape, perm[d] as int + 1)));
    lemma_dot_sum_perm_invariant(oc, ostrides, perm, n);
    lemma_mixed_radix_reconstruct(i, orig_shape, 0);
    vstd::arithmetic::div_mod::lemma_small_mod(i, total);
    j
}

/// Verified odometer step proof: incrementing `coord` in mixed-radix `pshape` advances `flat_idx` by 1
/// and updates `mapped_idx = dot_from(coord, pstrides, 0)` identically!
pub proof fn lemma_odometer_next(
    coord: Seq<nat>,
    pshape: Seq<usize>,
    pstrides: Seq<nat>,
    idx: nat,
    k: int,
)
    requires
        coord.len() == pshape.len(),
        pstrides.len() == pshape.len(),
        0 <= k < pshape.len(),
        forall|d: int| #![auto] 0 <= d < pshape.len() ==> pshape[d] >= 1 && coord[d] < pshape[d],
        forall|d: int| #![auto] 0 <= d < pshape.len() ==> coord[d] == coord_at(idx, pshape, d),
        idx + 1 < shape_suffix_prod(pshape, 0),
        coord[k] + 1 < pshape[k],
        forall|d: int| #![auto] k < d < pshape.len() ==> coord[d] == pshape[d] - 1,
    ensures
        ({
            let next_c = Seq::new(pshape.len(), |d: int|
                if d < k { coord[d] } else if d == k { coord[k] + 1 } else { 0nat });
            forall|d: int| 0 <= d < pshape.len() ==> next_c[d] == coord_at(idx + 1, pshape, d)
        }),
{
    let n = pshape.len();
    let next_c = Seq::new(n, |d: int|
        if d < k { coord[d] } else if d == k { coord[k] + 1 } else { 0nat });
    let self_strides = Seq::new(n, |d: int| shape_suffix_prod(pshape, d + 1));
    // Prove dot_from(next_c, self_strides, 0) == dot_from(coord, self_strides, 0) + 1 == idx + 1!
    lemma_odometer_tail_max(coord, pshape, k + 1);
    lemma_dot_from_zeros_tail(next_c, self_strides, k + 1);
    lemma_odometer_prefix_eq(next_c, coord, self_strides, 0, k);
    lemma_mixed_radix_reconstruct(idx, pshape, 0);
    assert(coord =~= Seq::new(n, |d: int| coord_at(idx, pshape, d)));
    vstd::arithmetic::div_mod::lemma_small_mod(idx, shape_suffix_prod(pshape, 0));
    assert(dot_from(next_c, self_strides, 0) == idx + 1);
    lemma_mixed_radix_decode(next_c, pshape, 0);
}

pub proof fn lemma_odometer_tail_max(coord: Seq<nat>, pshape: Seq<usize>, start: int)
    requires
        coord.len() == pshape.len(),
        0 <= start <= pshape.len(),
        forall|d: int| #![auto] 0 <= d < pshape.len() ==> pshape[d] >= 1,
        forall|d: int| #![auto] start <= d < pshape.len() ==> coord[d] == pshape[d] - 1,
    ensures
        dot_from(coord, Seq::new(pshape.len(), |d: int| shape_suffix_prod(pshape, d + 1)), start) + 1
            == shape_suffix_prod(pshape, start),
    decreases pshape.len() - start,
{
    if start < pshape.len() {
        lemma_odometer_tail_max(coord, pshape, start + 1);
        let s_next = shape_suffix_prod(pshape, start + 1);
        let d_len = pshape[start] as nat;
        assert(((d_len - 1) as nat) * s_next + s_next == d_len * s_next) by (nonlinear_arith)
            requires d_len >= 1;
    }
}

proof fn lemma_dot_from_zeros_tail(c: Seq<nat>, strides: Seq<nat>, start: int)
    requires
        c.len() == strides.len(),
        0 <= start <= c.len(),
        forall|d: int| start <= d < c.len() ==> c[d] == 0nat,
    ensures
        dot_from(c, strides, start) == 0nat,
    decreases c.len() - start,
{
    if start < c.len() {
        lemma_dot_from_zeros_tail(c, strides, start + 1);
    }
}

proof fn lemma_odometer_prefix_eq(
    next_c: Seq<nat>,
    coord: Seq<nat>,
    strides: Seq<nat>,
    start: int,
    k: int,
)
    requires
        next_c.len() == coord.len(),
        coord.len() == strides.len(),
        0 <= start <= k < coord.len(),
        forall|d: int| start <= d < k ==> next_c[d] == coord[d],
        next_c[k] == coord[k] + 1,
        dot_from(next_c, strides, k + 1) == 0,
        dot_from(coord, strides, k + 1) + 1 == strides[k],
    ensures
        dot_from(next_c, strides, start) == dot_from(coord, strides, start) + 1,
    decreases k - start,
{
    if start == k {
        assert((coord[k] + 1) * strides[k] == coord[k] * strides[k] + strides[k]) by (nonlinear_arith);
    } else {
        lemma_odometer_prefix_eq(next_c, coord, strides, start + 1, k);
    }
}

/// Mixed-radix row-column decomposition for innermost-axis batching:
/// For `ndim = shape.len() >= 1`, `last = shape[ndim - 1] >= 1`, and `0 <= j < last`,
/// flat index `k = row_base + j` (where `row_base = r * last`) shares all outer coordinates `0..ndim-1`
/// with `row_base`, has last coordinate `j`, and shifts any strided dot product by `j * strides[ndim - 1]`.
pub proof fn lemma_coord_at_row_col(
    shape: Seq<usize>,
    strides: Seq<nat>,
    r: nat,
    j: nat,
)
    requires
        shape.len() >= 1,
        strides.len() == shape.len(),
        forall|d: int| 0 <= d < shape.len() ==> #[trigger] shape[d] >= 1,
        j < shape[shape.len() - 1] as nat,
    ensures
        ({
            let ndim = shape.len() as int;
            let last = shape[ndim - 1] as nat;
            let row_base = r * last;
            let k = row_base + j;
            let c0 = Seq::new(shape.len(), |d: int| coord_at(row_base, shape, d));
            let ck = Seq::new(shape.len(), |d: int| coord_at(k, shape, d));
            coord_at(row_base, shape, ndim - 1) == 0nat
                && coord_at(k, shape, ndim - 1) == j
                && (forall|d: int| 0 <= d < ndim - 1 ==> coord_at(k, shape, d) == coord_at(row_base, shape, d))
                && dot_from(ck, strides, 0) == dot_from(c0, strides, 0) + j * strides[ndim - 1]
        }),
{
    let ndim = shape.len() as int;
    let last = shape[ndim - 1] as nat;
    let row_base = r * last;
    let k = row_base + j;
    assert(shape_suffix_prod(shape, ndim) == 1nat);
    assert(coord_at(row_base, shape, ndim - 1) == (row_base / 1nat) % last);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(row_base as int, last as int, r as int, 0);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(k as int, last as int, r as int, j as int);
    assert(coord_at(row_base, shape, ndim - 1) == 0nat);
    assert(coord_at(k, shape, ndim - 1) == j);

    assert forall|d: int| 0 <= d < ndim - 1 implies coord_at(k, shape, d) == coord_at(row_base, shape, d) by {
        lemma_suffix_prod_div_last(shape, d + 1);
        let q = shape_suffix_prod(shape, d + 1) / last;
        lemma_suffix_prod_pos(shape, d + 1);
        assert(shape_suffix_prod(shape, d + 1) == q * last && q >= 1) by (nonlinear_arith)
            requires shape_suffix_prod(shape, d + 1) == last * q, shape_suffix_prod(shape, d + 1) >= 1, last >= 1;
        vstd::arithmetic::div_mod::lemma_div_denominator(k as int, last as int, q as int);
        vstd::arithmetic::div_mod::lemma_div_denominator(row_base as int, last as int, q as int);
        assert(k / last == r && row_base / last == r);
        assert(k / (last * q) == row_base / (last * q));
        assert(last * q == q * last) by (nonlinear_arith);
    };

    let c0 = Seq::new(shape.len(), |d: int| coord_at(row_base, shape, d));
    let ck = Seq::new(shape.len(), |d: int| coord_at(k, shape, d));
    assert(ck =~= c0.update(ndim - 1, j));
    lemma_dot_from_update(c0, strides, 0, ndim - 1, j);
    assert(c0[ndim - 1] == 0nat);
    assert(0nat * strides[ndim - 1] == 0nat) by (nonlinear_arith);
}

proof fn lemma_suffix_prod_div_last(shape: Seq<usize>, start: int)
    requires
        shape.len() >= 1,
        0 <= start <= shape.len() - 1,
        forall|d: int| 0 <= d < shape.len() ==> #[trigger] shape[d] >= 1,
    ensures
        ({
            let last = shape[shape.len() - 1] as nat;
            shape_suffix_prod(shape, start) == last * (shape_suffix_prod(shape, start) / last)
        }),
    decreases shape.len() - 1 - start,
{
    let ndim = shape.len() as int;
    let last = shape[ndim - 1] as nat;
    if start == ndim - 1 {
        assert(shape_suffix_prod(shape, start + 1) == 1nat);
        assert(shape_suffix_prod(shape, start) == last * 1nat);
        assert(shape_suffix_prod(shape, start) == last);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(last as int, last as int, 1, 0);
    } else {
        lemma_suffix_prod_div_last(shape, start + 1);
        let q1 = shape_suffix_prod(shape, start + 1) / last;
        let a = shape[start] as nat;
        assert(shape_suffix_prod(shape, start) == a * (last * q1));
        assert(a * (last * q1) == (a * q1) * last) by (nonlinear_arith);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            shape_suffix_prod(shape, start) as int,
            last as int,
            (a * q1) as int,
            0,
        );
        assert(last * (a * q1) == (a * q1) * last) by (nonlinear_arith);
    }
}

/// Outer-axis odometer lemma: when `coord[ndim - 1] == 0` at `row_base = r * last`,
/// stepping the outer axes `0..ndim-1` at carry position `k < ndim - 1` lands at `(r + 1) * last`!
pub proof fn lemma_odometer_next_row(
    coord: Seq<nat>,
    pshape: Seq<usize>,
    pstrides: Seq<nat>,
    r: nat,
    k: int,
)
    requires
        coord.len() == pshape.len(),
        pstrides.len() == pshape.len(),
        pshape.len() >= 2,
        0 <= k < pshape.len() - 1,
        forall|d: int| #![auto] 0 <= d < pshape.len() ==> pshape[d] >= 1 && coord[d] < pshape[d],
        forall|d: int| #![auto] 0 <= d < pshape.len() ==> coord[d] == coord_at(r * (pshape[pshape.len() - 1] as nat), pshape, d),
        coord[pshape.len() - 1] == 0nat,
        (r + 1) * (pshape[pshape.len() - 1] as nat) < shape_suffix_prod(pshape, 0),
        coord[k] + 1 < pshape[k],
        forall|d: int| #![auto] k < d < pshape.len() - 1 ==> coord[d] == pshape[d] - 1,
    ensures
        ({
            let last = pshape[pshape.len() - 1] as nat;
            let next_c = Seq::new(pshape.len(), |d: int|
                if d < k { coord[d] } else if d == k { coord[k] + 1 } else { 0nat });
            forall|d: int| 0 <= d < pshape.len() ==> next_c[d] == coord_at((r + 1) * last, pshape, d)
        }),
{
    let n = pshape.len() as int;
    let last = pshape[n - 1] as nat;
    let row_base = r * last;
    let end_idx = (row_base + last - 1) as nat;
    assert((r + 1) * last == row_base + last && end_idx + 1 == (r + 1) * last) by (nonlinear_arith)
        requires row_base == r * last, end_idx == row_base + last - 1, last >= 1;
    lemma_coord_at_row_col(pshape, pstrides, r, (last - 1) as nat);
    let end_coord = Seq::new(pshape.len(), |d: int| coord_at(end_idx, pshape, d));
    assert forall|d: int| 0 <= d < n implies
        end_coord[d] < pshape[d]
        && end_coord[d] == (if d == n - 1 { (last - 1) as nat } else { coord[d] })
    by {
        if d < n - 1 {
            assert(coord_at(end_idx, pshape, d) == coord_at(row_base, pshape, d));
        }
    };
    assert(end_coord[k] + 1 < pshape[k]);
    assert forall|d: int| k < d < n implies end_coord[d] == pshape[d] - 1 by {
        if d == n - 1 {
            assert(end_coord[d] == (last - 1) as nat);
        } else {
            assert(end_coord[d] == coord[d]);
        }
    };
    lemma_odometer_next(end_coord, pshape, pstrides, end_idx, k);
    let next_from_end = Seq::new(pshape.len(), |d: int|
        if d < k { end_coord[d] } else if d == k { end_coord[k] + 1 } else { 0nat });
    let next_c = Seq::new(pshape.len(), |d: int|
        if d < k { coord[d] } else if d == k { coord[k] + 1 } else { 0nat });
    assert(next_c =~= next_from_end);
}

/// Verified panic-free forward permutation for `u64` slices (`permute_slice` for encoder),
/// proved exact against `permute_u64_spec`!
pub(crate) fn permute_u64_checked(
    src: &[u64],
    orig_shape: &[usize],
    perm: &[usize],
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        is_valid_perm(perm@, orig_shape@.len()),
        src@.len() as nat == shape_suffix_prod(orig_shape@, 0),
    ensures
        (forall|d: int| 0 <= d < orig_shape@.len() ==> orig_shape@[d] >= 1) ==> res.is_ok(),
        match res {
            Ok(dst) => {
                dst@.len() == src@.len()
                && ((forall|d: int| 0 <= d < orig_shape@.len() ==> orig_shape@[d] >= 1)
                    ==> dst@ =~= permute_u64_spec(src@, orig_shape@, perm@))
            }
            Err(_) => true,
        },
{
    let ndim = orig_shape.len();
    let total = src.len();
    let mut is_id = true;
    let mut ii: usize = 0;
    while ii < ndim && is_id
        invariant
            0 <= ii <= ndim,
            perm@.len() == ndim,
            is_id ==> forall|k: int| 0 <= k < ii ==> perm@[k] == k,
        decreases ndim - ii,
    {
        if perm[ii] != ii {
            is_id = false;
        }
        ii += 1;
    }
    if ndim <= 1 || is_id || total == 0 {
        let mut copy: Vec<u64> = Vec::with_capacity(total);
        copy.extend_from_slice(src);
        proof {
            if total > 0 && forall|d: int| 0 <= d < orig_shape@.len() ==> orig_shape@[d] >= 1 {
                assert(forall|d: int| 0 <= d < ndim ==> perm@[d] == d) by {
                    if ndim == 1 {
                        assert(perm@[0] < 1);
                    }
                };
                assert(perm_shape_spec(orig_shape@, perm@) =~= orig_shape@);
                assert(Seq::new(ndim as nat, |d: int| shape_suffix_prod(orig_shape@, perm@[d] as int + 1))
                    =~= Seq::new(ndim as nat, |d: int| shape_suffix_prod(orig_shape@, d + 1)));
                assert forall|j: int| 0 <= j < total implies copy@[j] == permute_u64_spec(src@, orig_shape@, perm@)[j] by {
                    lemma_mixed_radix_reconstruct(j as nat, orig_shape@, 0);
                    vstd::arithmetic::div_mod::lemma_small_mod(j as nat, total as nat);
                    assert(perm_to_orig_flat(orig_shape@, perm@, j as nat) == j as nat);
                };
            }
        }
        return Ok(copy);
    }

    let orig_strides = match compute_strides_checked(orig_shape) {
        Some(s) => s,
        None => return Err(LpcodecError::InvalidHeader("stride overflow in permute")),
    };
    let mut perm_shape: Vec<usize> = Vec::with_capacity(ndim);
    let mut perm_src_strides: Vec<usize> = Vec::with_capacity(ndim);
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            is_valid_perm(perm@, ndim as nat),
            orig_shape@.len() == ndim,
            orig_strides@.len() == ndim,
            forall|i: int| 0 <= i < ndim ==> orig_strides@[i] as nat == shape_suffix_prod(orig_shape@, i + 1),
            perm_shape@.len() == d,
            perm_src_strides@.len() == d,
            forall|i: int| 0 <= i < d ==> perm_shape@[i] == orig_shape@[perm@[i] as int],
            forall|i: int| 0 <= i < d ==> perm_src_strides@[i] as nat == shape_suffix_prod(orig_shape@, perm@[i] as int + 1),
        decreases ndim - d,
    {
        let p = perm[d];
        perm_shape.push(orig_shape[p]);
        perm_src_strides.push(orig_strides[p]);
        d += 1;
    }

    let mut dst: Vec<u64> = Vec::with_capacity(total);
    let mut coord: Vec<usize> = Vec::with_capacity(ndim);
    let mut ci: usize = 0;
    while ci < ndim
        invariant
            0 <= ci <= ndim,
            coord@.len() == ci,
            forall|i: int| 0 <= i < ci ==> coord@[i] == 0usize,
        decreases ndim - ci,
    {
        coord.push(0);
        ci += 1;
    }

    let ghost pstrides_nat = Seq::new(ndim as nat, |i: int| perm_src_strides@[i] as nat);
    proof {
        assert(perm_shape@ =~= perm_shape_spec(orig_shape@, perm@));
        lemma_perm_shape_prod_eq(orig_shape@, perm@);
        let zeros = Seq::new(ndim as nat, |_i: int| 0nat);
        lemma_dot_from_zeros(ndim as nat, pstrides_nat, 0);
        assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat) =~= zeros);
        if forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1 {
            assert forall|i: int| 0 <= i < ndim implies coord_at(0nat, perm_shape@, i) == 0nat by {
                lemma_suffix_prod_pos(perm_shape@, i + 1);
                assert(perm_shape@[i] >= 1);
                assert(0nat / shape_suffix_prod(perm_shape@, i + 1) == 0nat);
            };
        }
    }

    let last = perm_shape[ndim - 1];
    let inner_stride = perm_src_strides[ndim - 1];
    if last >= 2 && total % last == 0 {
        let row_count = total / last;
        proof {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(total as int, last as int);
            assert((row_count as nat) * (last as nat) == total as nat) by (nonlinear_arith)
                requires total as int == (last as int) * (row_count as int) + ((total as int) % (last as int)),
                         total % last == 0;
        }
        let mut src_idx: usize = 0;
        let mut r: usize = 0;
        let mut row_base: usize = 0;
        while r < row_count
            invariant
                0 <= r <= row_count,
                (row_count as nat) * (last as nat) == total as nat,
                row_base as nat == (r as nat) * (last as nat),
                row_base <= total,
                last >= 2,
                ndim >= 2,
                ndim == orig_shape@.len(),
                is_valid_perm(perm@, orig_shape@.len()),
                total == src@.len(),
                total as nat == shape_suffix_prod(orig_shape@, 0),
                total as nat == shape_suffix_prod(perm_shape@, 0),
                dst@.len() == row_base,
                coord@.len() == ndim,
                coord@[ndim - 1] == 0usize,
                perm_shape@.len() == ndim,
                perm_src_strides@.len() == ndim,
                perm_shape@ =~= perm_shape_spec(orig_shape@, perm@),
                last == perm_shape@[ndim - 1],
                inner_stride == perm_src_strides@[ndim - 1],
                pstrides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(orig_shape@, perm@[i] as int + 1)),
                forall|i: int| 0 <= i < ndim ==> perm_src_strides@[i] as nat == pstrides_nat[i],
                src_idx as nat == dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), pstrides_nat, 0),
                (forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1) ==> (
                    (r < row_count ==> forall|i: int| 0 <= i < ndim ==> coord@[i] < perm_shape@[i] && coord@[i] as nat == coord_at(row_base as nat, perm_shape@, i))
                    && (forall|j: int| 0 <= j < row_base ==> dst@[j] == src@[perm_to_orig_flat(orig_shape@, perm@, j as nat) as int])
                ),
            decreases row_count - r,
        {
            proof {
                assert(((r + 1) as nat) * (last as nat) == (row_base as nat) + (last as nat)
                    && (row_base as nat) + (last as nat) <= (total as nat)
                    && ((r + 1 < row_count) <==> (row_base + last < total))) by (nonlinear_arith)
                    requires r < row_count, (row_count as nat) * (last as nat) == total as nat,
                             row_base as nat == (r as nat) * (last as nat), last >= 2;
            }
            let ghost r_nat: nat = r as nat;
            if inner_stride == 1 {
                if src_idx > total || last > total - src_idx {
                    proof {
                        if forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1 {
                            lemma_coord_at_row_col(perm_shape@, pstrides_nat, r_nat, (last - 1) as nat);
                            assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat)
                                =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, perm_shape@, i)));
                            assert((src_idx as nat) + ((last - 1) as nat) == perm_to_orig_flat(orig_shape@, perm@, (row_base + last - 1) as nat));
                            lemma_perm_to_orig_bound(orig_shape@, perm@, (row_base + last - 1) as nat);
                            assert(false);
                        }
                    }
                    return Err(LpcodecError::InvalidHeader("permute row out of bounds"));
                }
                let ghost pre_dst = dst@;
                dst.extend_from_slice(&src[src_idx..src_idx + last]);
                proof {
                    if forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1 {
                        assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat)
                            =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, perm_shape@, i)));
                        assert forall|idx: int| 0 <= idx < row_base + last implies
                            dst@[idx] == src@[perm_to_orig_flat(orig_shape@, perm@, idx as nat) as int]
                        by {
                            if idx < row_base {
                                assert(dst@[idx] == pre_dst[idx]);
                            } else {
                                let col: nat = (idx - row_base) as nat;
                                lemma_coord_at_row_col(perm_shape@, pstrides_nat, r_nat, col);
                                assert(perm_to_orig_flat(orig_shape@, perm@, idx as nat) == (src_idx as nat) + col);
                                assert(dst@[idx] == src@[(src_idx as int) + (col as int)]);
                            }
                        };
                    }
                }
            } else {
                let span_m1: usize = match (last - 1).checked_mul(inner_stride) {
                    Some(v) => v,
                    None => {
                        proof {
                            if forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1 {
                                lemma_coord_at_row_col(perm_shape@, pstrides_nat, r_nat, (last - 1) as nat);
                                assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat)
                                    =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, perm_shape@, i)));
                                assert((src_idx as nat) + ((last - 1) as nat) * (inner_stride as nat)
                                    == perm_to_orig_flat(orig_shape@, perm@, (row_base + last - 1) as nat));
                                lemma_perm_to_orig_bound(orig_shape@, perm@, (row_base + last - 1) as nat);
                                assert(false);
                            }
                        }
                        return Err(LpcodecError::InvalidHeader("permute inner stride overflow"));
                    }
                };
                if src_idx >= total || span_m1 >= total - src_idx {
                    proof {
                        if forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1 {
                            lemma_coord_at_row_col(perm_shape@, pstrides_nat, r_nat, (last - 1) as nat);
                            assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat)
                                =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, perm_shape@, i)));
                            assert((src_idx as nat) + (span_m1 as nat)
                                == perm_to_orig_flat(orig_shape@, perm@, (row_base + last - 1) as nat));
                            lemma_perm_to_orig_bound(orig_shape@, perm@, (row_base + last - 1) as nat);
                            assert(false);
                        }
                    }
                    return Err(LpcodecError::InvalidHeader("permute index out of bounds"));
                }
                let mut cur_s = src_idx;
                let mut col: usize = 0;
                while col < last
                    invariant
                        0 <= col <= last,
                        last >= 2,
                        row_base + last <= total,
                        total == src@.len(),
                        total as nat == shape_suffix_prod(orig_shape@, 0),
                        total as nat == shape_suffix_prod(perm_shape@, 0),
                        ndim == orig_shape@.len(),
                        is_valid_perm(perm@, orig_shape@.len()),
                        perm_shape@.len() == ndim,
                        perm_shape@ =~= perm_shape_spec(orig_shape@, perm@),
                        last == perm_shape@[ndim - 1],
                        pstrides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(orig_shape@, perm@[i] as int + 1)),
                        inner_stride as nat == pstrides_nat[ndim - 1],
                        (src_idx as nat) + ((last - 1) as nat) * (inner_stride as nat) < total as nat,
                        coord@.len() == ndim,
                        src_idx as nat == dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), pstrides_nat, 0),
                        col < last ==> cur_s as nat == (src_idx as nat) + (col as nat) * (inner_stride as nat),
                        r_nat * (last as nat) == row_base as nat,
                        dst@.len() == row_base + col,
                        (forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1) ==> (
                            (forall|i: int| 0 <= i < ndim ==> coord@[i] < perm_shape@[i] && coord@[i] as nat == coord_at(row_base as nat, perm_shape@, i))
                            && (forall|j: int| 0 <= j < row_base + col ==> dst@[j] == src@[perm_to_orig_flat(orig_shape@, perm@, j as nat) as int])
                        ),
                    decreases last - col,
                {
                    proof {
                        assert((cur_s as nat) < total as nat) by (nonlinear_arith)
                            requires col < last,
                                     cur_s as nat == (src_idx as nat) + (col as nat) * (inner_stride as nat),
                                     (src_idx as nat) + ((last - 1) as nat) * (inner_stride as nat) < total as nat;
                        if forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1 {
                            lemma_coord_at_row_col(perm_shape@, pstrides_nat, r_nat, col as nat);
                            assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat)
                                =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, perm_shape@, i)));
                            assert(cur_s as nat == perm_to_orig_flat(orig_shape@, perm@, (row_base + col) as nat));
                        }
                    }
                    dst.push(src[cur_s]);
                    if col + 1 < last {
                        proof {
                            assert(((col + 1) as nat) * (inner_stride as nat)
                                == (col as nat) * (inner_stride as nat) + (inner_stride as nat)
                                && (cur_s as nat) + (inner_stride as nat) < total as nat) by (nonlinear_arith)
                                requires col + 1 < last,
                                         cur_s as nat == (src_idx as nat) + (col as nat) * (inner_stride as nat),
                                         (src_idx as nat) + ((last - 1) as nat) * (inner_stride as nat) < total as nat;
                        }
                        cur_s += inner_stride;
                    }
                    col += 1;
                }
            }

            if row_base + last < total {
                let ghost orig_coord = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                let mut k: usize = ndim - 1;
                let mut broke = false;
                while k > 0 && !broke
                    invariant
                        0 <= k <= ndim - 1,
                        ndim >= 2,
                        ndim == orig_shape@.len(),
                        is_valid_perm(perm@, orig_shape@.len()),
                        coord@.len() == ndim,
                        coord@[ndim - 1] == 0usize,
                        orig_coord.len() == ndim,
                        orig_coord[ndim - 1] == 0nat,
                        perm_shape@.len() == ndim,
                        perm_src_strides@.len() == ndim,
                        pstrides_nat.len() == ndim,
                        perm_shape@ =~= perm_shape_spec(orig_shape@, perm@),
                        last == perm_shape@[ndim - 1],
                        pstrides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(orig_shape@, perm@[i] as int + 1)),
                        total as nat == shape_suffix_prod(orig_shape@, 0),
                        total as nat == shape_suffix_prod(perm_shape@, 0),
                        row_base as nat == r_nat * (last as nat),
                        (r_nat + 1) * (last as nat) == (row_base + last) as nat,
                        row_base + last < total,
                        forall|i: int| 0 <= i < ndim ==> perm_src_strides@[i] as nat == pstrides_nat[i],
                        src_idx as nat == dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), pstrides_nat, 0),
                        (forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1) ==> (
                            forall|i: int| 0 <= i < ndim ==> perm_shape@[i] >= 1 && orig_coord[i] < perm_shape@[i] && orig_coord[i] == coord_at(row_base as nat, perm_shape@, i)
                        ),
                        !broke ==> (
                            (forall|i: int| 0 <= i < k ==> coord@[i] as nat == orig_coord[i])
                            && (forall|i: int| k <= i < ndim ==> coord@[i] == 0usize)
                            && ((forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1) ==> (
                                forall|i: int| k <= i < ndim - 1 ==> orig_coord[i] == perm_shape@[i] - 1
                            ))
                        ),
                        broke ==> ((forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1) ==> (
                            forall|i: int| 0 <= i < ndim ==> coord@[i] < perm_shape@[i] && coord@[i] as nat == coord_at((row_base + last) as nat, perm_shape@, i)
                        )),
                    decreases k,
                {
                    k -= 1;
                    if perm_shape[k] > 0 && coord[k] < perm_shape[k] - 1 {
                        let old_c = coord[k];
                        let step = perm_src_strides[k];
                        let ghost c_before = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                        if src_idx > usize::MAX - step {
                            proof {
                                if forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1 {
                                    let c_after = c_before.update(k as int, (old_c + 1) as nat);
                                    lemma_dot_from_update(c_before, pstrides_nat, 0, k as int, (old_c + 1) as nat);
                                    assert(((old_c + 1) as nat) * pstrides_nat[k as int]
                                        == (old_c as nat) * pstrides_nat[k as int] + pstrides_nat[k as int]) by (nonlinear_arith);
                                    assert(orig_coord[k as int] == old_c as nat);
                                    lemma_odometer_next_row(orig_coord, perm_shape@, pstrides_nat, r_nat, k as int);
                                    let expected_c = Seq::new(ndim as nat, |d: int|
                                        if d < k as int { orig_coord[d] } else if d == k as int { orig_coord[k as int] + 1 } else { 0nat });
                                    assert(c_after =~= expected_c);
                                    assert(c_after =~= Seq::new(ndim as nat, |d: int| coord_at((row_base + last) as nat, perm_shape@, d)));
                                    assert((src_idx as nat) + (step as nat) == perm_to_orig_flat(orig_shape@, perm@, (row_base + last) as nat));
                                    lemma_perm_to_orig_bound(orig_shape@, perm@, (row_base + last) as nat);
                                    assert(false);
                                }
                            }
                            return Err(LpcodecError::InvalidHeader("permute offset overflow"));
                        }
                        coord.set(k, old_c + 1);
                        src_idx += step;
                        broke = true;
                        proof {
                            let c_after = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                            assert(c_after =~= c_before.update(k as int, (old_c + 1) as nat));
                            lemma_dot_from_update(c_before, pstrides_nat, 0, k as int, (old_c + 1) as nat);
                            assert(((old_c + 1) as nat) * pstrides_nat[k as int]
                                == (old_c as nat) * pstrides_nat[k as int] + pstrides_nat[k as int]) by (nonlinear_arith);
                            if forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1 {
                                assert(orig_coord[k as int] == old_c as nat);
                                lemma_odometer_next_row(orig_coord, perm_shape@, pstrides_nat, r_nat, k as int);
                                let expected_c = Seq::new(ndim as nat, |d: int|
                                    if d < k as int { orig_coord[d] } else if d == k as int { orig_coord[k as int] + 1 } else { 0nat });
                                assert(c_after =~= expected_c);
                                assert forall|i: int| 0 <= i < ndim implies coord@[i] < perm_shape@[i] && coord@[i] as nat == coord_at((row_base + last) as nat, perm_shape@, i) by {
                                    assert(coord@[i] as nat == expected_c[i]);
                                };
                            }
                        }
                    } else {
                        let old_c = coord[k];
                        let step = perm_src_strides[k];
                        let ghost c_before = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                        let back = if step == 0 || old_c == 0 {
                            0usize
                        } else if old_c > usize::MAX / step {
                            proof {
                                lemma_dot_from_term_le(c_before, pstrides_nat, 0, k as int);
                                assert(c_before[k as int] == old_c as nat);
                                assert(pstrides_nat[k as int] == step as nat);
                                assert((old_c as nat) * (step as nat) > usize::MAX as nat) by (nonlinear_arith)
                                    requires step > 0, old_c > usize::MAX / step;
                                assert(false);
                            }
                            return Err(LpcodecError::InvalidHeader("permute rollback overflow"));
                        } else {
                            proof {
                                assert(old_c * step <= usize::MAX) by (nonlinear_arith)
                                    requires step > 0, old_c <= usize::MAX / step;
                            }
                            old_c * step
                        };
                        if back > src_idx {
                            proof {
                                lemma_dot_from_term_le(c_before, pstrides_nat, 0, k as int);
                                assert(c_before[k as int] == old_c as nat);
                                assert(pstrides_nat[k as int] == step as nat);
                                assert(back as nat == (old_c as nat) * (step as nat)) by (nonlinear_arith)
                                    requires (step == 0 || old_c == 0) ==> back == 0,
                                             (step > 0 && old_c > 0) ==> back == old_c * step;
                                assert(false);
                            }
                            return Err(LpcodecError::InvalidHeader("permute offset underflow"));
                        }
                        src_idx -= back;
                        coord.set(k, 0);
                        proof {
                            let c_after = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                            assert(c_after =~= c_before.update(k as int, 0nat));
                            lemma_dot_from_update(c_before, pstrides_nat, 0, k as int, 0nat);
                            assert(back as nat == (old_c as nat) * pstrides_nat[k as int]) by (nonlinear_arith)
                                requires (step == 0 || old_c == 0) ==> back == 0,
                                         (step > 0 && old_c > 0) ==> back == old_c * step,
                                         pstrides_nat[k as int] == step as nat;
                        }
                    }
                }
                proof {
                    if !broke && forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1 {
                        let end_coord = orig_coord.update(ndim - 1, (last - 1) as nat);
                        lemma_coord_at_row_col(perm_shape@, pstrides_nat, r_nat, (last - 1) as nat);
                        assert(end_coord =~= Seq::new(ndim as nat, |i: int| coord_at((row_base + last - 1) as nat, perm_shape@, i)));
                        lemma_odometer_tail_max(end_coord, perm_shape@, 0);
                        lemma_mixed_radix_reconstruct((row_base + last - 1) as nat, perm_shape@, 0);
                        vstd::arithmetic::div_mod::lemma_small_mod((row_base + last - 1) as nat, total as nat);
                        assert(false);
                    }
                }
            }
            row_base += last;
            r += 1;
        }
        return Ok(dst);
    }

    let mut src_idx: usize = 0;
    let mut dst_idx: usize = 0;
    while dst_idx < total
        invariant
            0 <= dst_idx <= total,
            ndim == orig_shape@.len(),
            is_valid_perm(perm@, orig_shape@.len()),
            total == src@.len(),
            total as nat == shape_suffix_prod(orig_shape@, 0),
            total as nat == shape_suffix_prod(perm_shape@, 0),
            dst@.len() == dst_idx,
            coord@.len() == ndim,
            perm_shape@.len() == ndim,
            perm_src_strides@.len() == ndim,
            perm_shape@ =~= perm_shape_spec(orig_shape@, perm@),
            pstrides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(orig_shape@, perm@[i] as int + 1)),
            forall|i: int| 0 <= i < ndim ==> perm_src_strides@[i] as nat == pstrides_nat[i],
            src_idx as nat == dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), pstrides_nat, 0),
            (forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1) ==> (
                (dst_idx < total ==> forall|i: int| 0 <= i < ndim ==> coord@[i] < perm_shape@[i] && coord@[i] as nat == coord_at(dst_idx as nat, perm_shape@, i))
                && (forall|j: int| 0 <= j < dst_idx ==> dst@[j] == src@[perm_to_orig_flat(orig_shape@, perm@, j as nat) as int])
            ),
        decreases total - dst_idx,
    {
        if src_idx >= total {
            proof {
                if forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1 {
                    assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat)
                        =~= Seq::new(ndim as nat, |i: int| coord_at(dst_idx as nat, perm_shape@, i)));
                    assert(src_idx as nat == perm_to_orig_flat(orig_shape@, perm@, dst_idx as nat));
                    lemma_perm_to_orig_bound(orig_shape@, perm@, dst_idx as nat);
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidHeader("permute index out of bounds"));
        }
        proof {
            if forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1 {
                assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat)
                    =~= Seq::new(ndim as nat, |i: int| coord_at(dst_idx as nat, perm_shape@, i)));
                assert(src_idx as nat == perm_to_orig_flat(orig_shape@, perm@, dst_idx as nat));
            }
        }
        dst.push(src[src_idx]);
        if dst_idx + 1 < total {
            let ghost orig_coord = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
            let mut k: usize = ndim;
            let mut broke = false;
            while k > 0 && !broke
                invariant
                    0 <= k <= ndim,
                    ndim == orig_shape@.len(),
                    is_valid_perm(perm@, orig_shape@.len()),
                    coord@.len() == ndim,
                    orig_coord.len() == ndim,
                    perm_shape@.len() == ndim,
                    perm_src_strides@.len() == ndim,
                    pstrides_nat.len() == ndim,
                    perm_shape@ =~= perm_shape_spec(orig_shape@, perm@),
                    pstrides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(orig_shape@, perm@[i] as int + 1)),
                    total as nat == shape_suffix_prod(orig_shape@, 0),
                    total as nat == shape_suffix_prod(perm_shape@, 0),
                    dst_idx + 1 < total,
                    forall|i: int| 0 <= i < ndim ==> perm_src_strides@[i] as nat == pstrides_nat[i],
                    src_idx as nat == dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), pstrides_nat, 0),
                    (forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1) ==> (
                        (forall|i: int| 0 <= i < ndim ==> perm_shape@[i] >= 1 && orig_coord[i] < perm_shape@[i] && orig_coord[i] == coord_at(dst_idx as nat, perm_shape@, i))
                    ),
                    !broke ==> (
                        (forall|i: int| 0 <= i < k ==> coord@[i] as nat == orig_coord[i])
                        && (forall|i: int| k <= i < ndim ==> coord@[i] == 0usize)
                        && ((forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1) ==> (
                            forall|i: int| k <= i < ndim ==> orig_coord[i] == perm_shape@[i] - 1
                        ))
                    ),
                    broke ==> ((forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1) ==> (
                        forall|i: int| 0 <= i < ndim ==> coord@[i] < perm_shape@[i] && coord@[i] as nat == coord_at((dst_idx + 1) as nat, perm_shape@, i)
                    )),
                decreases k,
            {
                k -= 1;
                if perm_shape[k] > 0 && coord[k] < perm_shape[k] - 1 {
                    let old_c = coord[k];
                    let step = perm_src_strides[k];
                    let ghost c_before = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                    if src_idx > usize::MAX - step {
                        proof {
                            if forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1 {
                                let c_after = c_before.update(k as int, (old_c + 1) as nat);
                                lemma_dot_from_update(c_before, pstrides_nat, 0, k as int, (old_c + 1) as nat);
                                assert(((old_c + 1) as nat) * pstrides_nat[k as int]
                                    == (old_c as nat) * pstrides_nat[k as int] + pstrides_nat[k as int]) by (nonlinear_arith);
                                assert(orig_coord[k as int] == old_c as nat);
                                lemma_odometer_next(orig_coord, perm_shape@, pstrides_nat, dst_idx as nat, k as int);
                                let expected_c = Seq::new(ndim as nat, |d: int|
                                    if d < k as int { orig_coord[d] } else if d == k as int { orig_coord[k as int] + 1 } else { 0nat });
                                assert(c_after =~= expected_c);
                                assert(c_after =~= Seq::new(ndim as nat, |d: int| coord_at((dst_idx + 1) as nat, perm_shape@, d)));
                                assert((src_idx as nat) + (step as nat) == perm_to_orig_flat(orig_shape@, perm@, (dst_idx + 1) as nat));
                                lemma_perm_to_orig_bound(orig_shape@, perm@, (dst_idx + 1) as nat);
                                assert(false);
                            }
                        }
                        return Err(LpcodecError::InvalidHeader("permute offset overflow"));
                    }
                    coord.set(k, old_c + 1);
                    src_idx += step;
                    broke = true;
                    proof {
                        let c_after = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                        assert(c_after =~= c_before.update(k as int, (old_c + 1) as nat));
                        lemma_dot_from_update(c_before, pstrides_nat, 0, k as int, (old_c + 1) as nat);
                        assert(((old_c + 1) as nat) * pstrides_nat[k as int]
                            == (old_c as nat) * pstrides_nat[k as int] + pstrides_nat[k as int]) by (nonlinear_arith);
                        if forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1 {
                            assert(orig_coord[k as int] == old_c as nat);
                            lemma_odometer_next(orig_coord, perm_shape@, pstrides_nat, dst_idx as nat, k as int);
                            let expected_c = Seq::new(ndim as nat, |d: int|
                                if d < k as int { orig_coord[d] } else if d == k as int { orig_coord[k as int] + 1 } else { 0nat });
                            assert(c_after =~= expected_c);
                            assert forall|i: int| 0 <= i < ndim implies coord@[i] < perm_shape@[i] && coord@[i] as nat == coord_at((dst_idx + 1) as nat, perm_shape@, i) by {
                                assert(coord@[i] as nat == expected_c[i]);
                            };
                        }
                    }
                } else {
                    let old_c = coord[k];
                    let step = perm_src_strides[k];
                    let ghost c_before = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                    let back = if step == 0 || old_c == 0 {
                        0usize
                    } else if old_c > usize::MAX / step {
                        proof {
                            lemma_dot_from_term_le(c_before, pstrides_nat, 0, k as int);
                            assert(c_before[k as int] == old_c as nat);
                            assert(pstrides_nat[k as int] == step as nat);
                            assert((old_c as nat) * (step as nat) > usize::MAX as nat) by (nonlinear_arith)
                                requires step > 0, old_c > usize::MAX / step;
                            assert(false);
                        }
                        return Err(LpcodecError::InvalidHeader("permute rollback overflow"));
                    } else {
                        proof {
                            assert(old_c * step <= usize::MAX) by (nonlinear_arith)
                                requires step > 0, old_c <= usize::MAX / step;
                        }
                        old_c * step
                    };
                    if back > src_idx {
                        proof {
                            lemma_dot_from_term_le(c_before, pstrides_nat, 0, k as int);
                            assert(c_before[k as int] == old_c as nat);
                            assert(pstrides_nat[k as int] == step as nat);
                            assert(back as nat == (old_c as nat) * (step as nat)) by (nonlinear_arith)
                                requires (step == 0 || old_c == 0) ==> back == 0,
                                         (step > 0 && old_c > 0) ==> back == old_c * step;
                            assert(false);
                        }
                        return Err(LpcodecError::InvalidHeader("permute offset underflow"));
                    }
                    src_idx -= back;
                    coord.set(k, 0);
                    proof {
                        let c_after = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                        assert(c_after =~= c_before.update(k as int, 0nat));
                        lemma_dot_from_update(c_before, pstrides_nat, 0, k as int, 0nat);
                        assert(back as nat == (old_c as nat) * pstrides_nat[k as int]) by (nonlinear_arith)
                            requires (step == 0 || old_c == 0) ==> back == 0,
                                     (step > 0 && old_c > 0) ==> back == old_c * step,
                                     pstrides_nat[k as int] == step as nat;
                    }
                }
            }
            proof {
                if !broke && forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1 {
                    lemma_odometer_tail_max(orig_coord, perm_shape@, 0);
                    lemma_mixed_radix_reconstruct(dst_idx as nat, perm_shape@, 0);
                    assert(orig_coord =~= Seq::new(ndim as nat, |i: int| coord_at(dst_idx as nat, perm_shape@, i)));
                    vstd::arithmetic::div_mod::lemma_small_mod(dst_idx as nat, total as nat);
                    assert(false);
                }
            }
        }
        dst_idx += 1;
    }
    Ok(dst)
}

/// Verified panic-free inverse permutation for `u64` slices (`unpermute_slice` for decoder),
/// proved exact inverse of `permute_u64_checked` (`unpermute(permute(src)) == Ok(src)`)!
/// Zero-copy owned wrapper around `unpermute_u64_checked`: returns `src` untouched when
/// `ndim <= 1`, `total == 0`, or `perm` is the identity permutation!
pub(crate) fn unpermute_u64_owned(
    src: Vec<u64>,
    orig_shape: &[usize],
    perm: &[usize],
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        is_valid_perm(perm@, orig_shape@.len()),
    ensures
        (src@.len() == 0 || (src@.len() as nat == shape_suffix_prod(orig_shape@, 0)
            && forall|d: int| 0 <= d < orig_shape@.len() ==> orig_shape@[d] >= 1)) ==> res.is_ok(),
        match res {
            Ok(dst) => {
                dst@.len() == src@.len()
                && ((src@.len() as nat == shape_suffix_prod(orig_shape@, 0)
                    && forall|d: int| 0 <= d < orig_shape@.len() ==> orig_shape@[d] >= 1) ==> (
                        (src@.len() > 0 ==> dst@ =~= unpermute_u64_spec(src@, orig_shape@, perm@))
                        && forall|j: int| 0 <= j < src@.len() ==>
                            dst@[perm_to_orig_flat(orig_shape@, perm@, j as nat) as int] == src@[j]))
            }
            Err(_) => true,
        },
{
    let ndim = orig_shape.len();
    let total = src.len();
    let mut is_id = true;
    let mut ii: usize = 0;
    while ii < ndim && is_id
        invariant
            0 <= ii <= ndim,
            perm@.len() == ndim,
            is_id ==> forall|k: int| 0 <= k < ii ==> perm@[k] == k,
        decreases ndim - ii,
    {
        if perm[ii] != ii {
            is_id = false;
        }
        ii += 1;
    }
    if ndim <= 1 || is_id || total == 0 {
        proof {
            if total > 0 && total as nat == shape_suffix_prod(orig_shape@, 0)
                && forall|d: int| 0 <= d < orig_shape@.len() ==> orig_shape@[d] >= 1
            {
                assert(forall|d: int| 0 <= d < ndim ==> perm@[d] == d) by {
                    if ndim == 1 {
                        assert(perm@[0] < 1);
                    }
                };
                assert(perm_shape_spec(orig_shape@, perm@) =~= orig_shape@);
                assert(Seq::new(ndim as nat, |d: int| shape_suffix_prod(orig_shape@, perm@[d] as int + 1))
                    =~= Seq::new(ndim as nat, |d: int| shape_suffix_prod(orig_shape@, d + 1)));
                assert forall|j: int| #![trigger perm_to_orig_flat(orig_shape@, perm@, j as nat)] 0 <= j < total implies src@[perm_to_orig_flat(orig_shape@, perm@, j as nat) as int] == src@[j] by {
                    lemma_mixed_radix_reconstruct(j as nat, orig_shape@, 0);
                    vstd::arithmetic::div_mod::lemma_small_mod(j as nat, total as nat);
                    assert(perm_to_orig_flat(orig_shape@, perm@, j as nat) == j as nat);
                };
                assert forall|i: int| 0 <= i < total implies src@[i] == unpermute_u64_spec(src@, orig_shape@, perm@)[i] by {
                    let j = lemma_perm_to_orig_surjective(orig_shape@, perm@, i as nat);
                    assert(src@[i] == src@[j as int]);
                };
            }
        }
        return Ok(src);
    }
    unpermute_u64_checked(src.as_slice(), orig_shape, perm)
}

pub(crate) fn unpermute_u64_checked(
    src: &[u64],
    orig_shape: &[usize],
    perm: &[usize],
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        is_valid_perm(perm@, orig_shape@.len()),
    ensures
        src@.len() == 0 ==> res.is_ok(),
        (src@.len() as nat == shape_suffix_prod(orig_shape@, 0)
            && (forall|d: int| 0 <= d < orig_shape@.len() ==> orig_shape@[d] >= 1)) ==> res.is_ok(),
        match res {
            Ok(dst) => {
                dst@.len() == src@.len()
                && ((src@.len() as nat == shape_suffix_prod(orig_shape@, 0)
                    && (forall|d: int| 0 <= d < orig_shape@.len() ==> orig_shape@[d] >= 1))
                    ==> (dst@ =~= unpermute_u64_spec(src@, orig_shape@, perm@)
                        && forall|j: int| 0 <= j < src@.len() ==>
                            dst@[perm_to_orig_flat(orig_shape@, perm@, j as nat) as int] == src@[j]))
            }
            Err(_) => true,
        },
{
    let ndim = orig_shape.len();
    let total = src.len();
    let mut is_id = true;
    let mut ii: usize = 0;
    while ii < ndim && is_id
        invariant
            0 <= ii <= ndim,
            perm@.len() == ndim,
            is_id ==> forall|k: int| 0 <= k < ii ==> perm@[k] == k,
        decreases ndim - ii,
    {
        if perm[ii] != ii {
            is_id = false;
        }
        ii += 1;
    }
    if ndim <= 1 || is_id || total == 0 {
        let mut copy: Vec<u64> = Vec::with_capacity(total);
        copy.extend_from_slice(src);
        proof {
            if total > 0 && total as nat == shape_suffix_prod(orig_shape@, 0)
                && forall|d: int| 0 <= d < orig_shape@.len() ==> orig_shape@[d] >= 1
            {
                assert(forall|d: int| 0 <= d < ndim ==> perm@[d] == d) by {
                    if ndim == 1 {
                        assert(perm@[0] < 1);
                    }
                };
                assert(perm_shape_spec(orig_shape@, perm@) =~= orig_shape@);
                assert(Seq::new(ndim as nat, |d: int| shape_suffix_prod(orig_shape@, perm@[d] as int + 1))
                    =~= Seq::new(ndim as nat, |d: int| shape_suffix_prod(orig_shape@, d + 1)));
                assert forall|j: int| 0 <= j < total implies copy@[perm_to_orig_flat(orig_shape@, perm@, j as nat) as int] == src@[j] by {
                    lemma_mixed_radix_reconstruct(j as nat, orig_shape@, 0);
                    vstd::arithmetic::div_mod::lemma_small_mod(j as nat, total as nat);
                    assert(perm_to_orig_flat(orig_shape@, perm@, j as nat) == j as nat);
                };
                assert forall|i: int| 0 <= i < total implies copy@[i] == unpermute_u64_spec(src@, orig_shape@, perm@)[i] by {
                    let j = lemma_perm_to_orig_surjective(orig_shape@, perm@, i as nat);
                    assert(copy@[i] == src@[j as int]);
                };
            }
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
            forall|i: int| 0 <= i < ndim ==> orig_strides@[i] as nat == shape_suffix_prod(orig_shape@, i + 1),
            perm_shape@.len() == d,
            perm_dst_strides@.len() == d,
            forall|i: int| 0 <= i < d ==> perm_shape@[i] == orig_shape@[perm@[i] as int],
            forall|i: int| 0 <= i < d ==> perm_dst_strides@[i] as nat == shape_suffix_prod(orig_shape@, perm@[i] as int + 1),
        decreases ndim - d,
    {
        let p = perm[d];
        perm_shape.push(orig_shape[p]);
        perm_dst_strides.push(orig_strides[p]);
        d += 1;
    }

    let mut dst = crate::decoder::make_u64_vec(total, 0);

    let mut coord: Vec<usize> = Vec::with_capacity(ndim);
    let mut ci: usize = 0;
    while ci < ndim
        invariant
            0 <= ci <= ndim,
            coord@.len() == ci,
            forall|i: int| 0 <= i < ci ==> coord@[i] == 0usize,
        decreases ndim - ci,
    {
        coord.push(0);
        ci += 1;
    }

    let ghost pstrides_nat = Seq::new(ndim as nat, |i: int| perm_dst_strides@[i] as nat);
    let ghost valid_prod = total as nat == shape_suffix_prod(orig_shape@, 0)
        && forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1;
    proof {
        assert(perm_shape@ =~= perm_shape_spec(orig_shape@, perm@));
        lemma_perm_shape_prod_eq(orig_shape@, perm@);
        let zeros = Seq::new(ndim as nat, |_i: int| 0nat);
        lemma_dot_from_zeros(ndim as nat, pstrides_nat, 0);
        assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat) =~= zeros);
        if valid_prod {
            assert forall|i: int| 0 <= i < ndim implies coord_at(0nat, perm_shape@, i) == 0nat by {
                lemma_suffix_prod_pos(perm_shape@, i + 1);
                assert(perm_shape@[i] >= 1);
                assert(0nat / shape_suffix_prod(perm_shape@, i + 1) == 0nat);
            };
        }
    }

    let last = perm_shape[ndim - 1];
    let inner_stride = perm_dst_strides[ndim - 1];
    if last >= 2 && total % last == 0 {
        let row_count = total / last;
        proof {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(total as int, last as int);
            assert((row_count as nat) * (last as nat) == total as nat) by (nonlinear_arith)
                requires total as int == (last as int) * (row_count as int) + ((total as int) % (last as int)),
                         total % last == 0;
        }
        let mut dst_idx: usize = 0;
        let mut r: usize = 0;
        let mut row_base: usize = 0;
        while r < row_count
            invariant
                0 <= r <= row_count,
                (row_count as nat) * (last as nat) == total as nat,
                row_base as nat == (r as nat) * (last as nat),
                row_base <= total,
                last >= 2,
                ndim >= 2,
                ndim == orig_shape@.len(),
                is_valid_perm(perm@, orig_shape@.len()),
                total == src@.len(),
                dst@.len() == total,
                coord@.len() == ndim,
                coord@[ndim - 1] == 0usize,
                perm_shape@.len() == ndim,
                perm_dst_strides@.len() == ndim,
                perm_shape@ =~= perm_shape_spec(orig_shape@, perm@),
                last == perm_shape@[ndim - 1],
                inner_stride == perm_dst_strides@[ndim - 1],
                pstrides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(orig_shape@, perm@[i] as int + 1)),
                forall|i: int| 0 <= i < ndim ==> perm_dst_strides@[i] as nat == pstrides_nat[i],
                dst_idx as nat == dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), pstrides_nat, 0),
                valid_prod == (total as nat == shape_suffix_prod(orig_shape@, 0)
                    && forall|d: int| 0 <= d < orig_shape@.len() ==> orig_shape@[d] >= 1),
                valid_prod ==> (
                    total as nat == shape_suffix_prod(orig_shape@, 0)
                    && total as nat == shape_suffix_prod(perm_shape@, 0)
                    && (forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1)
                    && (r < row_count ==> forall|i: int| 0 <= i < ndim ==> coord@[i] < perm_shape@[i] && coord@[i] as nat == coord_at(row_base as nat, perm_shape@, i))
                    && (forall|j: int| 0 <= j < row_base ==> dst@[perm_to_orig_flat(orig_shape@, perm@, j as nat) as int] == src@[j])
                ),
            decreases row_count - r,
        {
            proof {
                assert(((r + 1) as nat) * (last as nat) == (row_base as nat) + (last as nat)
                    && (row_base as nat) + (last as nat) <= (total as nat)
                    && ((r + 1 < row_count) <==> (row_base + last < total))) by (nonlinear_arith)
                    requires r < row_count, (row_count as nat) * (last as nat) == total as nat,
                             row_base as nat == (r as nat) * (last as nat), last >= 2;
            }
            let ghost r_nat: nat = r as nat;
            if inner_stride == 1 {
                if dst_idx > total || last > total - dst_idx {
                    proof {
                        if valid_prod {
                            lemma_coord_at_row_col(perm_shape@, pstrides_nat, r_nat, (last - 1) as nat);
                            assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat)
                                =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, perm_shape@, i)));
                            assert(pstrides_nat[ndim - 1] == 1nat && ((last - 1) as nat) * 1nat == (last - 1) as nat);
                            assert((dst_idx as nat) + ((last - 1) as nat) == perm_to_orig_flat(orig_shape@, perm@, (row_base + last - 1) as nat));
                            lemma_perm_to_orig_bound(orig_shape@, perm@, (row_base + last - 1) as nat);
                            assert(false);
                        }
                    }
                    return Err(LpcodecError::InvalidHeader("unpermute row out of bounds"));
                }
                let mut col: usize = 0;
                while col < last
                    invariant
                        0 <= col <= last,
                        last >= 2,
                        row_base + last <= total,
                        dst_idx + last <= total,
                        total == src@.len(),
                        dst@.len() == total,
                        ndim == orig_shape@.len(),
                        is_valid_perm(perm@, orig_shape@.len()),
                        perm_shape@.len() == ndim,
                        perm_shape@ =~= perm_shape_spec(orig_shape@, perm@),
                        last == perm_shape@[ndim - 1],
                        pstrides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(orig_shape@, perm@[i] as int + 1)),
                        pstrides_nat[ndim - 1] == 1nat,
                        coord@.len() == ndim,
                        dst_idx as nat == dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), pstrides_nat, 0),
                        r_nat * (last as nat) == row_base as nat,
                        valid_prod == (total as nat == shape_suffix_prod(orig_shape@, 0)
                            && forall|d: int| 0 <= d < orig_shape@.len() ==> orig_shape@[d] >= 1),
                        valid_prod ==> (
                            total as nat == shape_suffix_prod(orig_shape@, 0)
                            && total as nat == shape_suffix_prod(perm_shape@, 0)
                            && (forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1)
                            && (forall|i: int| 0 <= i < ndim ==> coord@[i] < perm_shape@[i] && coord@[i] as nat == coord_at(row_base as nat, perm_shape@, i))
                            && (forall|j: int| 0 <= j < row_base + col ==> dst@[perm_to_orig_flat(orig_shape@, perm@, j as nat) as int] == src@[j])
                        ),
                    decreases last - col,
                {
                    let d_pos = dst_idx + col;
                    proof {
                        if valid_prod {
                            lemma_coord_at_row_col(perm_shape@, pstrides_nat, r_nat, col as nat);
                            assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat)
                                =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, perm_shape@, i)));
                            assert(d_pos as nat == perm_to_orig_flat(orig_shape@, perm@, (row_base + col) as nat));
                            assert forall|j: int| #![trigger perm_to_orig_flat(orig_shape@, perm@, j as nat)] 0 <= j < row_base + col implies perm_to_orig_flat(orig_shape@, perm@, j as nat) != d_pos as nat by {
                                if perm_to_orig_flat(orig_shape@, perm@, j as nat) == perm_to_orig_flat(orig_shape@, perm@, (row_base + col) as nat) {
                                    lemma_perm_to_orig_injective(orig_shape@, perm@, j as nat, (row_base + col) as nat);
                                }
                            };
                        }
                    }
                    dst.set(d_pos, src[row_base + col]);
                    col += 1;
                }
            } else {
                let span_m1: usize = match (last - 1).checked_mul(inner_stride) {
                    Some(v) => v,
                    None => {
                        proof {
                            if valid_prod {
                                lemma_coord_at_row_col(perm_shape@, pstrides_nat, r_nat, (last - 1) as nat);
                                assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat)
                                    =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, perm_shape@, i)));
                                assert((dst_idx as nat) + ((last - 1) as nat) * (inner_stride as nat)
                                    == perm_to_orig_flat(orig_shape@, perm@, (row_base + last - 1) as nat));
                                lemma_perm_to_orig_bound(orig_shape@, perm@, (row_base + last - 1) as nat);
                                assert(false);
                            }
                        }
                        return Err(LpcodecError::InvalidHeader("unpermute inner stride overflow"));
                    }
                };
                if dst_idx >= total || span_m1 >= total - dst_idx {
                    proof {
                        if valid_prod {
                            lemma_coord_at_row_col(perm_shape@, pstrides_nat, r_nat, (last - 1) as nat);
                            assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat)
                                =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, perm_shape@, i)));
                            assert((dst_idx as nat) + (span_m1 as nat)
                                == perm_to_orig_flat(orig_shape@, perm@, (row_base + last - 1) as nat));
                            lemma_perm_to_orig_bound(orig_shape@, perm@, (row_base + last - 1) as nat);
                            assert(false);
                        }
                    }
                    return Err(LpcodecError::InvalidHeader("unpermute index out of bounds"));
                }
                let mut cur_d = dst_idx;
                let mut col: usize = 0;
                while col < last
                    invariant
                        0 <= col <= last,
                        last >= 2,
                        row_base + last <= total,
                        total == src@.len(),
                        dst@.len() == total,
                        ndim == orig_shape@.len(),
                        is_valid_perm(perm@, orig_shape@.len()),
                        perm_shape@.len() == ndim,
                        perm_shape@ =~= perm_shape_spec(orig_shape@, perm@),
                        last == perm_shape@[ndim - 1],
                        pstrides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(orig_shape@, perm@[i] as int + 1)),
                        inner_stride as nat == pstrides_nat[ndim - 1],
                        (dst_idx as nat) + ((last - 1) as nat) * (inner_stride as nat) < total as nat,
                        coord@.len() == ndim,
                        dst_idx as nat == dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), pstrides_nat, 0),
                        col < last ==> cur_d as nat == (dst_idx as nat) + (col as nat) * (inner_stride as nat),
                        r_nat * (last as nat) == row_base as nat,
                        valid_prod == (total as nat == shape_suffix_prod(orig_shape@, 0)
                            && forall|d: int| 0 <= d < orig_shape@.len() ==> orig_shape@[d] >= 1),
                        valid_prod ==> (
                            total as nat == shape_suffix_prod(orig_shape@, 0)
                            && total as nat == shape_suffix_prod(perm_shape@, 0)
                            && (forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1)
                            && (forall|i: int| 0 <= i < ndim ==> coord@[i] < perm_shape@[i] && coord@[i] as nat == coord_at(row_base as nat, perm_shape@, i))
                            && (forall|j: int| 0 <= j < row_base + col ==> dst@[perm_to_orig_flat(orig_shape@, perm@, j as nat) as int] == src@[j])
                        ),
                    decreases last - col,
                {
                    proof {
                        assert((cur_d as nat) < total as nat) by (nonlinear_arith)
                            requires col < last,
                                     cur_d as nat == (dst_idx as nat) + (col as nat) * (inner_stride as nat),
                                     (dst_idx as nat) + ((last - 1) as nat) * (inner_stride as nat) < total as nat;
                        if valid_prod {
                            lemma_coord_at_row_col(perm_shape@, pstrides_nat, r_nat, col as nat);
                            assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat)
                                =~= Seq::new(ndim as nat, |i: int| coord_at(row_base as nat, perm_shape@, i)));
                            assert(cur_d as nat == perm_to_orig_flat(orig_shape@, perm@, (row_base + col) as nat));
                            assert forall|j: int| #![trigger perm_to_orig_flat(orig_shape@, perm@, j as nat)] 0 <= j < row_base + col implies perm_to_orig_flat(orig_shape@, perm@, j as nat) != cur_d as nat by {
                                if perm_to_orig_flat(orig_shape@, perm@, j as nat) == perm_to_orig_flat(orig_shape@, perm@, (row_base + col) as nat) {
                                    lemma_perm_to_orig_injective(orig_shape@, perm@, j as nat, (row_base + col) as nat);
                                }
                            };
                        }
                    }
                    dst.set(cur_d, src[row_base + col]);
                    if col + 1 < last {
                        proof {
                            assert(((col + 1) as nat) * (inner_stride as nat)
                                == (col as nat) * (inner_stride as nat) + (inner_stride as nat)
                                && (cur_d as nat) + (inner_stride as nat) < total as nat) by (nonlinear_arith)
                                requires col + 1 < last,
                                         cur_d as nat == (dst_idx as nat) + (col as nat) * (inner_stride as nat),
                                         (dst_idx as nat) + ((last - 1) as nat) * (inner_stride as nat) < total as nat;
                        }
                        cur_d += inner_stride;
                    }
                    col += 1;
                }
            }

            if row_base + last < total {
                let ghost orig_coord = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                let mut k: usize = ndim - 1;
                let mut broke = false;
                while k > 0 && !broke
                    invariant
                        0 <= k <= ndim - 1,
                        ndim >= 2,
                        ndim == orig_shape@.len(),
                        total == src@.len(),
                        is_valid_perm(perm@, orig_shape@.len()),
                        coord@.len() == ndim,
                        coord@[ndim - 1] == 0usize,
                        orig_coord.len() == ndim,
                        orig_coord[ndim - 1] == 0nat,
                        perm_shape@.len() == ndim,
                        perm_dst_strides@.len() == ndim,
                        pstrides_nat.len() == ndim,
                        perm_shape@ =~= perm_shape_spec(orig_shape@, perm@),
                        last == perm_shape@[ndim - 1],
                        pstrides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(orig_shape@, perm@[i] as int + 1)),
                        row_base as nat == r_nat * (last as nat),
                        (r_nat + 1) * (last as nat) == (row_base + last) as nat,
                        row_base + last < total,
                        forall|i: int| 0 <= i < ndim ==> perm_dst_strides@[i] as nat == pstrides_nat[i],
                        dst_idx as nat == dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), pstrides_nat, 0),
                        valid_prod == (total as nat == shape_suffix_prod(orig_shape@, 0)
                            && forall|d: int| 0 <= d < orig_shape@.len() ==> orig_shape@[d] >= 1),
                        valid_prod ==> (
                            total as nat == shape_suffix_prod(orig_shape@, 0)
                            && total as nat == shape_suffix_prod(perm_shape@, 0)
                            && (forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1)
                            && (forall|i: int| 0 <= i < ndim ==> perm_shape@[i] >= 1 && orig_coord[i] < perm_shape@[i] && orig_coord[i] == coord_at(row_base as nat, perm_shape@, i))
                        ),
                        !broke ==> (
                            (forall|i: int| 0 <= i < k ==> coord@[i] as nat == orig_coord[i])
                            && (forall|i: int| k <= i < ndim ==> coord@[i] == 0usize)
                            && (valid_prod ==> (
                                forall|i: int| k <= i < ndim - 1 ==> orig_coord[i] == perm_shape@[i] - 1
                            ))
                        ),
                        broke ==> (valid_prod ==> (
                            forall|i: int| 0 <= i < ndim ==> coord@[i] < perm_shape@[i] && coord@[i] as nat == coord_at((row_base + last) as nat, perm_shape@, i)
                        )),
                    decreases k,
                {
                    k -= 1;
                    if perm_shape[k] > 0 && coord[k] < perm_shape[k] - 1 {
                        let old_c = coord[k];
                        let step = perm_dst_strides[k];
                        let ghost c_before = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                        if dst_idx > usize::MAX - step {
                            proof {
                                if valid_prod {
                                    let c_after = c_before.update(k as int, (old_c + 1) as nat);
                                    lemma_dot_from_update(c_before, pstrides_nat, 0, k as int, (old_c + 1) as nat);
                                    assert(((old_c + 1) as nat) * pstrides_nat[k as int]
                                        == (old_c as nat) * pstrides_nat[k as int] + pstrides_nat[k as int]) by (nonlinear_arith);
                                    assert(orig_coord[k as int] == old_c as nat);
                                    lemma_odometer_next_row(orig_coord, perm_shape@, pstrides_nat, r_nat, k as int);
                                    let expected_c = Seq::new(ndim as nat, |d: int|
                                        if d < k as int { orig_coord[d] } else if d == k as int { orig_coord[k as int] + 1 } else { 0nat });
                                    assert(c_after =~= expected_c);
                                    assert(c_after =~= Seq::new(ndim as nat, |d: int| coord_at((row_base + last) as nat, perm_shape@, d)));
                                    assert((dst_idx as nat) + (step as nat) == perm_to_orig_flat(orig_shape@, perm@, (row_base + last) as nat));
                                    lemma_perm_to_orig_bound(orig_shape@, perm@, (row_base + last) as nat);
                                    assert(false);
                                }
                            }
                            return Err(LpcodecError::InvalidHeader("unpermute offset overflow"));
                        }
                        coord.set(k, old_c + 1);
                        dst_idx += step;
                        broke = true;
                        proof {
                            let c_after = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                            assert(c_after =~= c_before.update(k as int, (old_c + 1) as nat));
                            lemma_dot_from_update(c_before, pstrides_nat, 0, k as int, (old_c + 1) as nat);
                            assert(((old_c + 1) as nat) * pstrides_nat[k as int]
                                == (old_c as nat) * pstrides_nat[k as int] + pstrides_nat[k as int]) by (nonlinear_arith);
                            if valid_prod {
                                assert(orig_coord[k as int] == old_c as nat);
                                lemma_odometer_next_row(orig_coord, perm_shape@, pstrides_nat, r_nat, k as int);
                                let expected_c = Seq::new(ndim as nat, |d: int|
                                    if d < k as int { orig_coord[d] } else if d == k as int { orig_coord[k as int] + 1 } else { 0nat });
                                assert(c_after =~= expected_c);
                                assert forall|i: int| 0 <= i < ndim implies coord@[i] < perm_shape@[i] && coord@[i] as nat == coord_at((row_base + last) as nat, perm_shape@, i) by {
                                    assert(coord@[i] as nat == expected_c[i]);
                                };
                            }
                        }
                    } else {
                        let old_c = coord[k];
                        let step = perm_dst_strides[k];
                        let ghost c_before = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                        let back = if step == 0 || old_c == 0 {
                            0usize
                        } else if old_c > usize::MAX / step {
                            proof {
                                lemma_dot_from_term_le(c_before, pstrides_nat, 0, k as int);
                                assert(c_before[k as int] == old_c as nat);
                                assert(pstrides_nat[k as int] == step as nat);
                                assert((old_c as nat) * (step as nat) > usize::MAX as nat) by (nonlinear_arith)
                                    requires step > 0, old_c > usize::MAX / step;
                                assert(false);
                            }
                            return Err(LpcodecError::InvalidHeader("unpermute rollback overflow"));
                        } else {
                            proof {
                                assert(old_c * step <= usize::MAX) by (nonlinear_arith)
                                    requires step > 0, old_c <= usize::MAX / step;
                            }
                            old_c * step
                        };
                        if back > dst_idx {
                            proof {
                                lemma_dot_from_term_le(c_before, pstrides_nat, 0, k as int);
                                assert(c_before[k as int] == old_c as nat);
                                assert(pstrides_nat[k as int] == step as nat);
                                assert(back as nat == (old_c as nat) * (step as nat)) by (nonlinear_arith)
                                    requires (step == 0 || old_c == 0) ==> back == 0,
                                             (step > 0 && old_c > 0) ==> back == old_c * step;
                                assert(false);
                            }
                            return Err(LpcodecError::InvalidHeader("unpermute offset underflow"));
                        }
                        dst_idx -= back;
                        coord.set(k, 0);
                        proof {
                            let c_after = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                            assert(c_after =~= c_before.update(k as int, 0nat));
                            lemma_dot_from_update(c_before, pstrides_nat, 0, k as int, 0nat);
                            assert(back as nat == (old_c as nat) * pstrides_nat[k as int]) by (nonlinear_arith)
                                requires (step == 0 || old_c == 0) ==> back == 0,
                                         (step > 0 && old_c > 0) ==> back == old_c * step,
                                         pstrides_nat[k as int] == step as nat;
                        }
                    }
                }
                proof {
                    if !broke && valid_prod {
                        let end_coord = orig_coord.update(ndim - 1, (last - 1) as nat);
                        lemma_coord_at_row_col(perm_shape@, pstrides_nat, r_nat, (last - 1) as nat);
                        assert(end_coord =~= Seq::new(ndim as nat, |i: int| coord_at((row_base + last - 1) as nat, perm_shape@, i)));
                        lemma_odometer_tail_max(end_coord, perm_shape@, 0);
                        lemma_mixed_radix_reconstruct((row_base + last - 1) as nat, perm_shape@, 0);
                        vstd::arithmetic::div_mod::lemma_small_mod((row_base + last - 1) as nat, total as nat);
                        assert(false);
                    }
                }
            }
            row_base += last;
            r += 1;
        }
        proof {
            if valid_prod {
                assert forall|i: int| 0 <= i < total implies dst@[i] == unpermute_u64_spec(src@, orig_shape@, perm@)[i] by {
                    let j = lemma_perm_to_orig_surjective(orig_shape@, perm@, i as nat);
                    assert(dst@[perm_to_orig_flat(orig_shape@, perm@, j) as int] == src@[j as int]);
                };
            }
        }
        return Ok(dst);
    }

    let mut dst_idx: usize = 0;
    let mut src_idx: usize = 0;
    while src_idx < total
        invariant
            0 <= src_idx <= total,
            ndim == orig_shape@.len(),
            is_valid_perm(perm@, orig_shape@.len()),
            total == src@.len(),
            dst@.len() == total,
            coord@.len() == ndim,
            perm_shape@.len() == ndim,
            perm_dst_strides@.len() == ndim,
            perm_shape@ =~= perm_shape_spec(orig_shape@, perm@),
            pstrides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(orig_shape@, perm@[i] as int + 1)),
            forall|i: int| 0 <= i < ndim ==> perm_dst_strides@[i] as nat == pstrides_nat[i],
            dst_idx as nat == dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), pstrides_nat, 0),
            valid_prod == (total as nat == shape_suffix_prod(orig_shape@, 0)
                && forall|d: int| 0 <= d < orig_shape@.len() ==> orig_shape@[d] >= 1),
            valid_prod ==> (
                total as nat == shape_suffix_prod(orig_shape@, 0)
                && total as nat == shape_suffix_prod(perm_shape@, 0)
                && (forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1)
                && (src_idx < total ==> forall|i: int| 0 <= i < ndim ==> coord@[i] < perm_shape@[i] && coord@[i] as nat == coord_at(src_idx as nat, perm_shape@, i))
                && (forall|j: int| 0 <= j < src_idx ==> dst@[perm_to_orig_flat(orig_shape@, perm@, j as nat) as int] == src@[j])
            ),
        decreases total - src_idx,
    {
        if dst_idx >= total {
            proof {
                if valid_prod {
                    assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat)
                        =~= Seq::new(ndim as nat, |i: int| coord_at(src_idx as nat, perm_shape@, i)));
                    assert(dst_idx as nat == perm_to_orig_flat(orig_shape@, perm@, src_idx as nat));
                    lemma_perm_to_orig_bound(orig_shape@, perm@, src_idx as nat);
                    assert(false);
                }
            }
            return Err(LpcodecError::InvalidHeader("unpermute index out of bounds"));
        }
        proof {
            if valid_prod {
                assert(Seq::new(ndim as nat, |i: int| coord@[i] as nat)
                    =~= Seq::new(ndim as nat, |i: int| coord_at(src_idx as nat, perm_shape@, i)));
                assert(dst_idx as nat == perm_to_orig_flat(orig_shape@, perm@, src_idx as nat));
                assert forall|j: int| #![trigger perm_to_orig_flat(orig_shape@, perm@, j as nat)] 0 <= j < src_idx implies perm_to_orig_flat(orig_shape@, perm@, j as nat) != dst_idx as nat by {
                    if perm_to_orig_flat(orig_shape@, perm@, j as nat) == perm_to_orig_flat(orig_shape@, perm@, src_idx as nat) {
                        assert((j as nat) < shape_suffix_prod(orig_shape@, 0));
                        lemma_perm_to_orig_injective(orig_shape@, perm@, j as nat, src_idx as nat);
                    }
                };
            }
        }
        dst.set(dst_idx, src[src_idx]);
        if src_idx + 1 < total {
            let ghost orig_coord = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
            let mut k: usize = ndim;
            let mut broke = false;
            while k > 0 && !broke
                invariant
                    0 <= k <= ndim,
                    ndim == orig_shape@.len(),
                    total == src@.len(),
                    is_valid_perm(perm@, orig_shape@.len()),
                    coord@.len() == ndim,
                    orig_coord.len() == ndim,
                    perm_shape@.len() == ndim,
                    perm_dst_strides@.len() == ndim,
                    pstrides_nat.len() == ndim,
                    perm_shape@ =~= perm_shape_spec(orig_shape@, perm@),
                    pstrides_nat =~= Seq::new(ndim as nat, |i: int| shape_suffix_prod(orig_shape@, perm@[i] as int + 1)),
                    src_idx + 1 < total,
                    forall|i: int| 0 <= i < ndim ==> perm_dst_strides@[i] as nat == pstrides_nat[i],
                    dst_idx as nat == dot_from(Seq::new(ndim as nat, |i: int| coord@[i] as nat), pstrides_nat, 0),
                    valid_prod == (total as nat == shape_suffix_prod(orig_shape@, 0)
                        && forall|d: int| 0 <= d < orig_shape@.len() ==> orig_shape@[d] >= 1),
                    valid_prod ==> (
                        total as nat == shape_suffix_prod(orig_shape@, 0)
                        && total as nat == shape_suffix_prod(perm_shape@, 0)
                        && (forall|i: int| 0 <= i < ndim ==> orig_shape@[i] >= 1)
                        && (forall|i: int| 0 <= i < ndim ==> perm_shape@[i] >= 1 && orig_coord[i] < perm_shape@[i] && orig_coord[i] == coord_at(src_idx as nat, perm_shape@, i))
                    ),
                    !broke ==> (
                        (forall|i: int| 0 <= i < k ==> coord@[i] as nat == orig_coord[i])
                        && (forall|i: int| k <= i < ndim ==> coord@[i] == 0usize)
                        && (valid_prod ==> (
                            forall|i: int| k <= i < ndim ==> orig_coord[i] == perm_shape@[i] - 1
                        ))
                    ),
                    broke ==> (valid_prod ==> (
                        forall|i: int| 0 <= i < ndim ==> coord@[i] < perm_shape@[i] && coord@[i] as nat == coord_at((src_idx + 1) as nat, perm_shape@, i)
                    )),
                decreases k,
            {
                k -= 1;
                if perm_shape[k] > 0 && coord[k] < perm_shape[k] - 1 {
                    let old_c = coord[k];
                    let step = perm_dst_strides[k];
                    let ghost c_before = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                    if dst_idx > usize::MAX - step {
                        proof {
                            if valid_prod {
                                let c_after = c_before.update(k as int, (old_c + 1) as nat);
                                assert(c_before[k as int] == old_c as nat);
                                assert(pstrides_nat[k as int] == step as nat);
                                lemma_dot_from_update(c_before, pstrides_nat, 0, k as int, (old_c + 1) as nat);
                                assert(((old_c + 1) as nat) * pstrides_nat[k as int]
                                    == (old_c as nat) * pstrides_nat[k as int] + pstrides_nat[k as int]) by (nonlinear_arith);
                                assert((dst_idx as nat) + (step as nat) == dot_from(c_after, pstrides_nat, 0));
                                assert(orig_coord[k as int] == old_c as nat);
                                lemma_odometer_next(orig_coord, perm_shape@, pstrides_nat, src_idx as nat, k as int);
                                let expected_c = Seq::new(ndim as nat, |d: int|
                                    if d < k as int { orig_coord[d] } else if d == k as int { orig_coord[k as int] + 1 } else { 0nat });
                                assert(c_after =~= expected_c);
                                assert forall|i: int| 0 <= i < ndim implies c_after[i] == coord_at((src_idx + 1) as nat, perm_shape@, i) by {
                                    assert(c_after[i] == expected_c[i]);
                                };
                                assert(c_after =~= Seq::new(ndim as nat, |d: int| coord_at((src_idx + 1) as nat, perm_shape@, d)));
                                assert(dot_from(c_after, pstrides_nat, 0) == perm_to_orig_flat(orig_shape@, perm@, (src_idx + 1) as nat));
                                assert(((src_idx + 1) as nat) < shape_suffix_prod(orig_shape@, 0));
                                lemma_perm_to_orig_bound(orig_shape@, perm@, (src_idx + 1) as nat);
                                assert((dst_idx as nat) + (step as nat) < total as nat);
                                assert((dst_idx as nat) + (step as nat) > usize::MAX as nat);
                                assert(false);
                            }
                        }
                        return Err(LpcodecError::InvalidHeader("unpermute offset overflow"));
                    }
                    coord.set(k, old_c + 1);
                    dst_idx += step;
                    broke = true;
                    proof {
                        let c_after = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                        assert(c_after =~= c_before.update(k as int, (old_c + 1) as nat));
                        lemma_dot_from_update(c_before, pstrides_nat, 0, k as int, (old_c + 1) as nat);
                        assert(((old_c + 1) as nat) * pstrides_nat[k as int]
                            == (old_c as nat) * pstrides_nat[k as int] + pstrides_nat[k as int]) by (nonlinear_arith);
                        if valid_prod {
                            assert(orig_coord[k as int] == old_c as nat);
                            lemma_odometer_next(orig_coord, perm_shape@, pstrides_nat, src_idx as nat, k as int);
                            let expected_c = Seq::new(ndim as nat, |d: int|
                                if d < k as int { orig_coord[d] } else if d == k as int { orig_coord[k as int] + 1 } else { 0nat });
                            assert(c_after =~= expected_c);
                            assert forall|i: int| 0 <= i < ndim implies coord@[i] < perm_shape@[i] && coord@[i] as nat == coord_at((src_idx + 1) as nat, perm_shape@, i) by {
                                assert(coord@[i] as nat == expected_c[i]);
                            };
                        }
                    }
                } else {
                    let old_c = coord[k];
                    let step = perm_dst_strides[k];
                    let ghost c_before = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                    let back = if step == 0 || old_c == 0 {
                        0usize
                    } else if old_c > usize::MAX / step {
                        proof {
                            lemma_dot_from_term_le(c_before, pstrides_nat, 0, k as int);
                            assert(c_before[k as int] == old_c as nat);
                            assert(pstrides_nat[k as int] == step as nat);
                            assert((old_c as nat) * (step as nat) > usize::MAX as nat) by (nonlinear_arith)
                                requires step > 0, old_c > usize::MAX / step;
                            assert(false);
                        }
                        return Err(LpcodecError::InvalidHeader("unpermute rollback overflow"));
                    } else {
                        proof {
                            assert(old_c * step <= usize::MAX) by (nonlinear_arith)
                                requires step > 0, old_c <= usize::MAX / step;
                        }
                        old_c * step
                    };
                    if back > dst_idx {
                        proof {
                            lemma_dot_from_term_le(c_before, pstrides_nat, 0, k as int);
                            assert(c_before[k as int] == old_c as nat);
                            assert(pstrides_nat[k as int] == step as nat);
                            assert(back as nat == (old_c as nat) * (step as nat)) by (nonlinear_arith)
                                requires (step == 0 || old_c == 0) ==> back == 0,
                                         (step > 0 && old_c > 0) ==> back == old_c * step;
                            assert(false);
                        }
                        return Err(LpcodecError::InvalidHeader("unpermute offset underflow"));
                    }
                    dst_idx -= back;
                    coord.set(k, 0);
                    proof {
                        let c_after = Seq::new(ndim as nat, |i: int| coord@[i] as nat);
                        assert(c_after =~= c_before.update(k as int, 0nat));
                        lemma_dot_from_update(c_before, pstrides_nat, 0, k as int, 0nat);
                        assert(back as nat == (old_c as nat) * pstrides_nat[k as int]) by (nonlinear_arith)
                            requires (step == 0 || old_c == 0) ==> back == 0,
                                     (step > 0 && old_c > 0) ==> back == old_c * step,
                                     pstrides_nat[k as int] == step as nat;
                    }
                }
            }
            proof {
                if !broke && valid_prod {
                    lemma_odometer_tail_max(orig_coord, perm_shape@, 0);
                    lemma_mixed_radix_reconstruct(src_idx as nat, perm_shape@, 0);
                    assert(orig_coord =~= Seq::new(ndim as nat, |i: int| coord_at(src_idx as nat, perm_shape@, i)));
                    vstd::arithmetic::div_mod::lemma_small_mod(src_idx as nat, total as nat);
                    assert(false);
                }
            }
        }
        src_idx += 1;
    }
    proof {
        if valid_prod {
            assert forall|i: int| 0 <= i < total implies dst@[i] == unpermute_u64_spec(src@, orig_shape@, perm@)[i] by {
                let j = lemma_perm_to_orig_surjective(orig_shape@, perm@, i as nat);
                assert(dst@[perm_to_orig_flat(orig_shape@, perm@, j) as int] == src@[j as int]);
            };
        }
    }
    Ok(dst)
}

/// **COROLLARY**: `unpermute(permute(src, orig_shape, perm), orig_shape, perm) =~= src`!
pub proof fn lemma_unpermute_permute_roundtrip(
    src: Seq<u64>,
    perm_buf: Seq<u64>,
    unperm_buf: Seq<u64>,
    orig_shape: Seq<usize>,
    perm: Seq<usize>,
)
    requires
        is_valid_perm(perm, orig_shape.len()),
        forall|d: int| 0 <= d < orig_shape.len() ==> orig_shape[d] >= 1,
        src.len() as nat == shape_suffix_prod(orig_shape, 0),
        perm_buf =~= permute_u64_spec(src, orig_shape, perm),
        unperm_buf.len() == src.len(),
        forall|j: int| 0 <= j < src.len() ==>
            unperm_buf[perm_to_orig_flat(orig_shape, perm, j as nat) as int] == perm_buf[j],
    ensures
        unperm_buf =~= src,
{
    assert forall|i: int| 0 <= i < src.len() implies unperm_buf[i] == src[i] by {
        let j: nat = lemma_perm_to_orig_surjective(orig_shape, perm, i as nat);
        assert(unperm_buf[i] == perm_buf[j as int]);
        assert(perm_buf[j as int] == src[i]);
    };
}

/// Compute row-major strides for `shape` with overflow-safe multiplication.
pub fn compute_strides_checked(shape: &[usize]) -> (res: Option<Vec<usize>>)
    ensures
        ((forall|d: int| 0 <= d < shape@.len() ==> shape@[d] >= 1)
            && shape_suffix_prod(shape@, 0) <= usize::MAX as nat) ==> res.is_some(),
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
            proof {
                if (forall|d: int| 0 <= d < shape@.len() ==> shape@[d] >= 1)
                    && shape_suffix_prod(shape@, 0) <= usize::MAX as nat
                {
                    lemma_suffix_prod_le_full(shape@, (i + 1) as int);
                    assert(shape_suffix_prod(shape@, (i + 1) as int) == (next_d as nat) * (next_s as nat));
                    assert((next_d as nat) * (next_s as nat) > usize::MAX as nat) by (nonlinear_arith)
                        requires next_d > 0, next_s > usize::MAX / next_d;
                    assert(false);
                }
            }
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

proof fn lemma_groups_sum_push(groups: Seq<usize>, v: usize, start: int)
    requires
        0 <= start <= groups.len(),
    ensures
        groups_sum(groups.push(v), start) == groups_sum(groups, start) + (v as nat),
    decreases groups.len() - start,
{
    let gp = groups.push(v);
    if start == groups.len() {
        assert(groups_sum(groups, start) == 0nat);
        assert(gp[start] == v);
        assert(groups_sum(gp, start + 1) == 0nat);
    } else {
        assert(gp[start] == groups[start]);
        lemma_groups_sum_push(groups, v, start + 1);
    }
}

fn push_usize_decimal(s: &mut String, n: usize) {
    if n == 0 {
        s.push('0');
        return;
    }
    let mut rev: Vec<u8> = Vec::new();
    let mut v: usize = n;
    while v > 0
        invariant
            forall|k: int| 0 <= k < rev@.len() ==> #[trigger] rev@[k] < 10u8,
        decreases v,
    {
        let d: u8 = (v % 10) as u8;
        rev.push(d);
        v = v / 10;
    }
    let mut j: usize = rev.len();
    while j > 0
        invariant
            0 <= j <= rev@.len(),
            forall|k: int| 0 <= k < rev@.len() ==> #[trigger] rev@[k] < 10u8,
        decreases j,
    {
        j -= 1;
        let ch: char = match rev[j] {
            0 => '0',
            1 => '1',
            2 => '2',
            3 => '3',
            4 => '4',
            5 => '5',
            6 => '6',
            7 => '7',
            8 => '8',
            _ => '9',
        };
        s.push(ch);
    }
}

impl DimPlan {
    /// All `2^(ndim - 1)` contiguous axis flattenings (compositions of `ndim`, for `ndim <= 15`)
    /// under identity order. Returns an empty `Vec` if `ndim > 15`.
    pub fn contiguous_flattenings(ndim: usize) -> (res: Vec<Self>)
        ensures
            ndim > 15 ==> res@.len() == 0,
            ndim <= 15 ==> (
                res@.len() >= 1
                && forall|i: int| 0 <= i < res@.len() ==> (#[trigger] res@[i]).wf(ndim as nat)
            ),
    {
        if ndim == 0 {
            let mut plans: Vec<Self> = Vec::with_capacity(1);
            plans.push(Self::identity(0));
            return plans;
        }
        if ndim > 15 {
            return Vec::new();
        }
        let sh: u32 = (ndim - 1) as u32;
        proof {
            assert(sh <= 14u32 ==> (1usize << sh) >= 1usize && (1usize << sh) <= 16384usize)
                by (bit_vector);
        }
        let num_splits: usize = 1usize << sh;
        let mut plans: Vec<Self> = Vec::with_capacity(num_splits);
        let mut mask: usize = 0;
        while mask < num_splits
            invariant
                1 <= ndim <= 15,
                num_splits >= 1,
                0 <= mask <= num_splits,
                plans@.len() == mask,
                forall|i: int| 0 <= i < plans@.len() ==> (#[trigger] plans@[i]).wf(ndim as nat),
            decreases num_splits - mask,
        {
            let mut groups: Vec<usize> = Vec::new();
            let mut cur: usize = 1;
            let nm1: usize = ndim - 1;
            let mut bit: usize = 0;
            while bit < nm1
                invariant
                    1 <= ndim <= 15,
                    nm1 == ndim - 1,
                    0 <= bit <= nm1,
                    1 <= cur <= bit + 1,
                    forall|k: int| 0 <= k < groups@.len() ==> #[trigger] groups@[k] >= 1usize,
                    groups_sum(groups@, 0) + (cur as nat) == (bit + 1) as nat,
                decreases nm1 - bit,
            {
                let b_sh: u32 = bit as u32;
                proof {
                    assert(b_sh < 15u32) by (nonlinear_arith)
                        requires bit < nm1, nm1 <= 14, b_sh == bit as u32;
                }
                if (mask & (1usize << b_sh)) != 0 {
                    let ghost g_pre = groups@;
                    groups.push(cur);
                    proof {
                        lemma_groups_sum_push(g_pre, cur, 0);
                    }
                    cur = 1;
                } else {
                    cur += 1;
                }
                bit += 1;
            }
            let ghost g_pre = groups@;
            groups.push(cur);
            proof {
                lemma_groups_sum_push(g_pre, cur, 0);
                assert(groups_sum(groups@, 0) == ndim as nat);
            }
            let mut perm: Vec<usize> = Vec::with_capacity(ndim);
            let mut a: usize = 0;
            while a < ndim
                invariant
                    0 <= a <= ndim,
                    perm@.len() == a,
                    forall|k: int| 0 <= k < a ==> #[trigger] perm@[k] == k as usize,
                decreases ndim - a,
            {
                perm.push(a);
                a += 1;
            }
            let plan = Self { perm, groups };
            proof {
                assert(is_valid_perm(plan.perm_spec(), ndim as nat));
                assert(plan.wf(ndim as nat));
            }
            plans.push(plan);
            mask += 1;
        }
        plans
    }

    /// Human-readable label, e.g. `"(0,1,2,3)"` or `"([0*1],2,3)"`.
    pub fn label(&self) -> (res: String) {
        let mut s = String::new();
        s.push('(');
        let ng = self.groups.len();
        let np = self.perm.len();
        let mut gi: usize = 0;
        let mut idx: usize = 0;
        while gi < ng
            invariant
                0 <= gi <= ng,
                ng == self.groups@.len(),
                np == self.perm@.len(),
                0 <= idx <= np,
            decreases ng - gi,
        {
            if gi > 0 {
                s.push(',');
            }
            let g = self.groups[gi];
            if g == 1 {
                if idx < np {
                    push_usize_decimal(&mut s, self.perm[idx]);
                    idx += 1;
                }
            } else {
                s.push('[');
                let mut k: usize = 0;
                while k < g && idx < np
                    invariant
                        0 <= k <= g,
                        0 <= idx <= np,
                        np == self.perm@.len(),
                    decreases g - k,
                {
                    if k > 0 {
                        s.push('*');
                    }
                    push_usize_decimal(&mut s, self.perm[idx]);
                    idx += 1;
                    k += 1;
                }
                s.push(']');
            }
            gi += 1;
        }
        s.push(')');
        s
    }
}

} // verus!

impl DimPlan {
    /// Compute the effective shape after applying `perm` and then flattening according to `groups`.
    pub(crate) fn effective_shape(&self, shape: &[usize]) -> Vec<usize> {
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

    /// All `ndim!` full-ND permutations (for `ndim <= 6`).
    pub(crate) fn all_permutations(ndim: usize) -> Vec<Self> {
        if ndim > 6 {
            return vec![Self::identity(ndim)];
        }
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

/// Compute row-major strides for `shape`.
pub(crate) fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let n = shape.len();
    let mut strides = vec![1usize; n];
    for i in (0..n.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// Permute a C-contiguous buffer of `T` from `src_shape` into axis order `perm` (row-batched).
pub(crate) fn permute_slice<T: Copy + Default>(src: &[T], src_shape: &[usize], perm: &[usize]) -> Vec<T> {
    let ndim = src_shape.len();
    if ndim <= 1 || perm.iter().enumerate().all(|(i, &p)| i == p) {
        return src.to_vec();
    }
    let total = src.len();
    if total == 0 {
        return Vec::new();
    }
    let src_strides = compute_strides(src_shape);
    let dst_shape: Vec<usize> = perm.iter().map(|&p| src_shape[p]).collect();
    let perm_src_strides: Vec<usize> = perm.iter().map(|&p| src_strides[p]).collect();
    let last = dst_shape[ndim - 1];
    let inner_stride = perm_src_strides[ndim - 1];

    if last >= 2 && total % last == 0 {
        let mut dst = Vec::with_capacity(total);
        let row_count = total / last;
        let mut coord = vec![0usize; ndim];
        let mut src_idx = 0usize;
        for _ in 0..row_count {
            if inner_stride == 1 {
                dst.extend_from_slice(&src[src_idx..src_idx + last]);
            } else {
                let mut cur = src_idx;
                for _ in 0..last {
                    dst.push(src[cur]);
                    cur += inner_stride;
                }
            }
            for d in (0..ndim - 1).rev() {
                coord[d] += 1;
                src_idx += perm_src_strides[d];
                if coord[d] < dst_shape[d] {
                    break;
                }
                src_idx -= coord[d] * perm_src_strides[d];
                coord[d] = 0;
            }
        }
        return dst;
    }

    let mut dst = vec![T::default(); total];
    let mut coord = vec![0usize; ndim];
    let mut src_idx = 0usize;
    for dst_idx in 0..total {
        dst[dst_idx] = src[src_idx];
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

/// Inverse of `permute_slice`: map a buffer in `perm` order back to `orig_shape` (row-batched).
pub(crate) fn unpermute_slice<T: Copy + Default>(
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
    if total == 0 {
        return dst;
    }
    let orig_strides = compute_strides(orig_shape);
    let perm_shape: Vec<usize> = perm.iter().map(|&p| orig_shape[p]).collect();
    let perm_dst_strides: Vec<usize> = perm.iter().map(|&p| orig_strides[p]).collect();
    let last = perm_shape[ndim - 1];
    let inner_stride = perm_dst_strides[ndim - 1];

    if last >= 2 && total % last == 0 {
        let row_count = total / last;
        let mut coord = vec![0usize; ndim];
        let mut dst_idx = 0usize;
        for r in 0..row_count {
            let row_src = &src[r * last..(r + 1) * last];
            if inner_stride == 1 {
                dst[dst_idx..dst_idx + last].copy_from_slice(row_src);
            } else {
                let mut cur = dst_idx;
                for &val in row_src {
                    dst[cur] = val;
                    cur += inner_stride;
                }
            }
            for d in (0..ndim - 1).rev() {
                coord[d] += 1;
                dst_idx += perm_dst_strides[d];
                if coord[d] < perm_shape[d] {
                    break;
                }
                dst_idx -= coord[d] * perm_dst_strides[d];
                coord[d] = 0;
            }
        }
        return dst;
    }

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
pub(crate) fn select_order_greedy_corr(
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
        let all_v = valid.iter().all(|&b| b);
        for d in 0..ndim {
            axis_max_len[d] = axis_max_len[d].max(shape[d]);
        }
        if all_v {
            for &v in vals {
                let vf = v as f64;
                total_sum += vf;
                total_sq += vf * vf;
            }
            total_valid += vals.len() as u64;
        } else {
            for (&v, &ok) in vals.iter().zip(valid.iter()) {
                if ok {
                    let vf = v as f64;
                    total_sum += vf;
                    total_sq += vf * vf;
                    total_valid += 1;
                }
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
            if all_v {
                for o in 0..outer {
                    let base = o * block;
                    for t in 1..len {
                        let r0 = &vals[base + (t - 1) * inner..base + t * inner];
                        let r1 = &vals[base + t * inner..base + (t + 1) * inner];
                        for i in 0..inner {
                            let diff = (r1[i] as f64) - (r0[i] as f64);
                            diff_sq_sum[d] += diff * diff;
                        }
                    }
                }
                pair_count[d] += (outer * (len - 1) * inner) as u64;
            } else {
                for o in 0..outer {
                    let base = o * block;
                    for t in 1..len {
                        let r0 = &vals[base + (t - 1) * inner..base + t * inner];
                        let r1 = &vals[base + t * inner..base + (t + 1) * inner];
                        let m0 = &valid[base + (t - 1) * inner..base + t * inner];
                        let m1 = &valid[base + t * inner..base + (t + 1) * inner];
                        for i in 0..inner {
                            if m0[i] && m1[i] {
                                let diff = (r1[i] as f64) - (r0[i] as f64);
                                diff_sq_sum[d] += diff * diff;
                                pair_count[d] += 1;
                            }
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

    // Keep trivial length-1 axes off the first and last positions when >= 2 non-trivial axes exist,
    // so both `FirstAxis` and `LastAxis` per-slice `k` operate on real (>1) axes.
    let (non_trivial, trivial): (Vec<usize>, Vec<usize>) =
        axes.into_iter().partition(|&d| axis_max_len[d] > 1);
    let perm = if non_trivial.len() >= 2 && !trivial.is_empty() {
        let mut p = Vec::with_capacity(ndim);
        p.push(non_trivial[0]);
        p.extend(trivial);
        p.extend_from_slice(&non_trivial[1..]);
        p
    } else {
        let mut p = non_trivial;
        p.extend(trivial);
        p
    };

    DimPlan {
        perm,
        groups: vec![1; ndim],
    }
}
