use crate::error::LpcodecError;
#[cfg(verus_only)]
use vstd::arithmetic::div_mod::*;
#[cfg(verus_only)]
use vstd::arithmetic::mul::*;
#[cfg(verus_only)]
use vstd::arithmetic::power2::*;
#[cfg(verus_only)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// Value of `n` LSB-first bits starting at index `p` in `w`.
pub open spec fn wbits(w: Seq<nat>, p: int, n: nat) -> nat
    decreases n,
{
    if n == 0 {
        0
    } else {
        w[p] + 2 * wbits(w, p + 1, (n - 1) as nat)
    }
}

/// Low `n` bits of `v`, LSB first.
pub open spec fn bits_of(v: nat, n: nat) -> Seq<nat>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        seq![v % 2] + bits_of(v / 2, (n - 1) as nat)
    }
}

/// Bit sequence of a byte slice, LSB first within each byte.
pub open spec fn bytes_bits(s: Seq<u8>) -> Seq<nat>
    decreases s.len(),
{
    if s.len() == 0 {
        Seq::empty()
    } else {
        bits_of(s[0] as nat, 8) + bytes_bits(s.subrange(1, s.len() as int))
    }
}

pub open spec fn is_bits(w: Seq<nat>) -> bool {
    forall|k: int| 0 <= k < w.len() ==> #[trigger] w[k] < 2
}

pub open spec fn ones_seq(n: nat) -> Seq<nat> {
    Seq::new(n, |_i: int| 1nat)
}

pub open spec fn zeros_seq(n: nat) -> Seq<nat> {
    Seq::new(n, |_i: int| 0nat)
}

pub proof fn lemma_wbits_bound(w: Seq<nat>, p: int, n: nat)
    requires
        0 <= p,
        p + n <= w.len(),
        is_bits(w),
    ensures
        wbits(w, p, n) < pow2(n),
    decreases n,
{
    if n == 0 {
        lemma2_to64();
    } else {
        lemma_wbits_bound(w, p + 1, (n - 1) as nat);
        lemma_pow2_unfold(n);
        assert(w[p] < 2);
    }
}

pub proof fn lemma_wbits_split(w: Seq<nat>, p: int, m: nat, n: nat)
    ensures
        wbits(w, p, m + n) == wbits(w, p, m) + pow2(m) * wbits(w, p + m, n),
    decreases m,
{
    if m == 0 {
        lemma2_to64();
        assert(m + n == n);
    } else {
        lemma_wbits_split(w, p + 1, (m - 1) as nat, n);
        assert((m - 1) as nat + n == (m + n - 1) as nat);
        assert(p + 1 + (m - 1) as nat == p + m);
        let x = wbits(w, p + 1, (m - 1) as nat);
        let y = wbits(w, p + m, n);
        let q = pow2((m - 1) as nat);
        lemma_pow2_unfold(m);
        assert(2 * (x + q * y) == 2 * x + (2 * q) * y) by (nonlinear_arith);
    }
}

pub proof fn lemma_wbits_divmod(w: Seq<nat>, p: int, m: nat, n: nat)
    requires
        m <= n,
        0 <= p,
        p + n <= w.len(),
        is_bits(w),
    ensures
        wbits(w, p, n) % pow2(m) == wbits(w, p, m),
        wbits(w, p, n) / pow2(m) == wbits(w, p + m, (n - m) as nat),
{
    lemma_wbits_split(w, p, m, (n - m) as nat);
    assert(m + (n - m) as nat == n);
    lemma_wbits_bound(w, p, m);
    lemma_pow2_pos(m);
    let lo = wbits(w, p, m);
    let hi = wbits(w, p + m, (n - m) as nat);
    assert(wbits(w, p, n) == hi * pow2(m) + lo) by {
        lemma_mul_is_commutative(hi as int, pow2(m) as int);
    }
    lemma_fundamental_div_mod_converse(
        wbits(w, p, n) as int,
        pow2(m) as int,
        hi as int,
        lo as int,
    );
}

pub proof fn lemma_wbits_prefix(w: Seq<nat>, u: Seq<nat>, p: int, n: nat)
    requires
        0 <= p,
        p + n <= w.len(),
    ensures
        wbits(w + u, p, n) == wbits(w, p, n),
    decreases n,
{
    if n > 0 {
        lemma_wbits_prefix(w, u, p + 1, (n - 1) as nat);
    }
}

pub proof fn lemma_wbits_suffix(w: Seq<nat>, u: Seq<nat>, p: int, n: nat)
    requires
        0 <= p,
        p + n <= u.len(),
    ensures
        wbits(w + u, w.len() + p, n) == wbits(u, p, n),
    decreases n,
{
    if n > 0 {
        lemma_wbits_suffix(w, u, p + 1, (n - 1) as nat);
        assert(w.len() + p + 1 == w.len() + (p + 1));
    }
}

pub proof fn lemma_wbits_subrange(w: Seq<nat>, a: int, b: int, p: int, n: nat)
    requires
        0 <= a <= b <= w.len(),
        0 <= p,
        p + n <= b - a,
    ensures
        wbits(w.subrange(a, b), p, n) == wbits(w, a + p, n),
    decreases n,
{
    if n > 0 {
        lemma_wbits_subrange(w, a, b, p + 1, (n - 1) as nat);
        assert(w.subrange(a, b)[p] == w[a + p]);
    }
}

pub proof fn lemma_bits_of(v: nat, n: nat)
    ensures
        bits_of(v, n).len() == n,
        is_bits(bits_of(v, n)),
        wbits(bits_of(v, n), 0, n) == v % pow2(n),
    decreases n,
{
    lemma_pow2_pos(n);
    if n == 0 {
        lemma2_to64();
    } else {
        let t = bits_of(v / 2, (n - 1) as nat);
        lemma_bits_of(v / 2, (n - 1) as nat);
        let s = seq![v % 2] + t;
        assert forall|k: int| 0 <= k < s.len() implies #[trigger] s[k] < 2 by {
            if k > 0 {
                assert(s[k] == t[k - 1]);
            }
        }
        lemma_wbits_suffix(seq![v % 2], t, 0, (n - 1) as nat);
        assert(wbits(s, 1, (n - 1) as nat) == wbits(t, 0, (n - 1) as nat));
        lemma_pow2_unfold(n);
        lemma_pow2_pos((n - 1) as nat);
        lemma_breakdown(v as int, 2, pow2((n - 1) as nat) as int);
    }
}

pub proof fn lemma_wbits_bits_of(bb: Seq<nat>, p: int, v: u64, n: nat)
    requires
        0 <= p,
        p + n <= bb.len(),
        bb.subrange(p, p + n) =~= bits_of(v as nat, n),
    ensures
        wbits(bb, p, n) == (v as nat) % pow2(n),
{
    lemma_bits_of(v as nat, n);
    lemma_wbits_subrange(bb, p, p + n, 0, n);
}

pub proof fn lemma_bits_of_ext(w: Seq<nat>, p: int, n: nat)
    requires
        0 <= p,
        p + n <= w.len(),
        is_bits(w),
    ensures
        bits_of(wbits(w, p, n), n) =~= w.subrange(p, p + n),
    decreases n,
{
    if n > 0 {
        let lo = w[p];
        let hi = wbits(w, p + 1, (n - 1) as nat);
        assert(lo < 2);
        lemma_fundamental_div_mod_converse((lo + 2 * hi) as int, 2, hi as int, lo as int);
        lemma_bits_of_ext(w, p + 1, (n - 1) as nat);
        assert(w.subrange(p, p + n) =~= seq![w[p]] + w.subrange(p + 1, p + n));
    }
}

pub proof fn lemma_bits_of_split(v: nat, m: nat, n: nat)
    ensures
        bits_of(v, m + n) =~= bits_of(v, m) + bits_of(v / pow2(m), n),
    decreases m,
{
    if m == 0 {
        lemma2_to64();
        assert(m + n == n);
        assert(v / 1 == v);
    } else {
        lemma_bits_of_split(v / 2, (m - 1) as nat, n);
        assert((m - 1) as nat + n == (m + n - 1) as nat);
        lemma_pow2_unfold(m);
        lemma_pow2_pos((m - 1) as nat);
        lemma_div_denominator(v as int, 2, pow2((m - 1) as nat) as int);
        assert((v / 2) / pow2((m - 1) as nat) == v / pow2(m));
    }
}

pub proof fn lemma_bits_of_ones(n: nat)
    ensures
        bits_of((pow2(n) - 1) as nat, n) =~= ones_seq(n),
    decreases n,
{
    lemma_pow2_pos(n);
    if n > 0 {
        lemma_pow2_unfold(n);
        lemma_pow2_pos((n - 1) as nat);
        let q = (pow2((n - 1) as nat) - 1) as nat;
        assert((pow2(n) - 1) as nat == 2 * q + 1);
        lemma_fundamental_div_mod_converse((2 * q + 1) as int, 2, q as int, 1);
        lemma_bits_of_ones((n - 1) as nat);
    }
}

pub proof fn lemma_bits_of_zeros(n: nat)
    ensures
        bits_of(0, n) =~= zeros_seq(n),
    decreases n,
{
    if n > 0 {
        lemma_bits_of_zeros((n - 1) as nat);
    }
}

pub proof fn lemma_bytes_bits(s: Seq<u8>)
    ensures
        bytes_bits(s).len() == 8 * s.len(),
        is_bits(bytes_bits(s)),
        forall|i: int| 0 <= i < s.len() ==> #[trigger] wbits(bytes_bits(s), 8 * i, 8) == s[i] as nat,
    decreases s.len(),
{
    if s.len() > 0 {
        let t = s.subrange(1, s.len() as int);
        lemma_bytes_bits(t);
        lemma_bits_of(s[0] as nat, 8);
        lemma2_to64();
        let a = bits_of(s[0] as nat, 8);
        let bt = bytes_bits(t);
        assert(bytes_bits(s) == a + bt);
        assert forall|k: int| 0 <= k < (a + bt).len() implies #[trigger] (a + bt)[k] < 2 by {
            if k >= 8 {
                assert((a + bt)[k] == bt[k - 8]);
            } else {
                assert((a + bt)[k] == a[k]);
            }
        }
        assert forall|i: int| 0 <= i < s.len() implies #[trigger] wbits(bytes_bits(s), 8 * i, 8) == s[i] as nat by {
            if i == 0 {
                lemma_wbits_prefix(a, bt, 0, 8);
                lemma_small_mod(s[0] as nat, 256);
            } else {
                lemma_wbits_suffix(a, bt, 8 * (i - 1), 8);
                assert(8 + 8 * (i - 1) == 8 * i);
                assert(t[i - 1] == s[i]);
            }
        }
    }
}

pub proof fn lemma_bytes_bits_concat(a: Seq<u8>, b: Seq<u8>)
    ensures
        bytes_bits(a + b) =~= bytes_bits(a) + bytes_bits(b),
    decreases a.len(),
{
    if a.len() == 0 {
        assert(a + b =~= b);
    } else {
        let a1 = a.subrange(1, a.len() as int);
        assert((a + b).subrange(1, (a + b).len() as int) =~= a1 + b);
        assert((a + b)[0] == a[0]);
        lemma_bytes_bits_concat(a1, b);
    }
}

pub proof fn lemma_bytes_bits_push(s: Seq<u8>, b: u8)
    ensures
        bytes_bits(s.push(b)) =~= bytes_bits(s) + bits_of(b as nat, 8),
{
    let one = seq![b];
    assert(one.subrange(1, 1) =~= Seq::<u8>::empty());
    assert(bytes_bits(one) =~= bits_of(b as nat, 8) + bytes_bits(Seq::<u8>::empty()));
    assert(s.push(b) =~= s + one);
    lemma_bytes_bits_concat(s, one);
}

pub proof fn lemma_pow2_eq_u64_shift(n: u32)
    requires
        n < 64,
    ensures
        pow2(n as nat) == (1u64 << n) as nat,
    decreases n,
{
    if n == 0 {
        lemma2_to64();
        assert((1u64 << 0u32) == 1u64) by (bit_vector);
    } else {
        lemma_pow2_eq_u64_shift((n - 1) as u32);
        lemma_pow2_unfold(n as nat);
        let prev = (n - 1) as u32;
        assert((1u64 << n) == 2u64 * (1u64 << prev)) by (bit_vector)
            requires 1 <= n < 64, prev == (n - 1) as u32;
    }
}

proof fn lemma_u64_mask_mod(val: u64, n: u32)
    requires
        1 <= n <= 63,
    ensures
        (val & (((1u64 << n) - 1) as u64)) as nat == (val as nat) % pow2(n as nat),
{
    lemma_u64_low_bits_mask_is_mod(val, n as nat);
    lemma_pow2_eq_u64_shift(n);
    lemma_pow2_pos(n as nat);
    let mask = ((1u64 << n) - 1) as u64;
    assert(mask == low_bits_mask(n as nat) as u64) by {
        assert(low_bits_mask(n as nat) == (pow2(n as nat) - 1) as nat);
    }
}

proof fn lemma_u64_or_shift(acc: u64, val: u64, nacc: u32, nbits: u32)
    requires
        nacc < 64,
        nbits <= 64,
        nacc + nbits <= 64,
        (acc as nat) < pow2(nacc as nat),
        (val as nat) < pow2(nbits as nat),
    ensures
        (acc | (val << nacc)) as nat == (acc as nat) + pow2(nacc as nat) * (val as nat),
{
    lemma_pow2_eq_u64_shift(nacc);
    lemma_pow2_adds(nacc as nat, nbits as nat);
    lemma2_to64();
    if nacc + nbits < 64 {
        lemma_pow2_strictly_increases((nacc + nbits) as nat, 64);
    }
    lemma_pow2_pos(nacc as nat);
    assert(((val as nat) + 1) * pow2(nacc as nat) <= pow2((nacc + nbits) as nat)) by (nonlinear_arith)
        requires (val as nat) < pow2(nbits as nat), pow2(nacc as nat) * pow2(nbits as nat) == pow2((nacc + nbits) as nat), pow2(nacc as nat) > 0;
    assert((val as nat) * pow2(nacc as nat) <= u64::MAX as nat) by (nonlinear_arith)
        requires ((val as nat) + 1) * pow2(nacc as nat) <= pow2((nacc + nbits) as nat),
                 pow2(nacc as nat) > 0,
                 pow2((nacc + nbits) as nat) <= 0x1_0000_0000_0000_0000nat;
    lemma_u64_shl_is_mul(val, nacc as u64);
    assert(nacc < 64u32
        ==> (val << nacc) == (val << (nacc as u64))
            && (1u64 << nacc) == (1u64 << (nacc as u64)))
        by (bit_vector);
    let shifted: u64 = val << nacc;
    assert((shifted as nat) == pow2(nacc as nat) * (val as nat)) by (nonlinear_arith)
        requires (shifted as nat) == (val as nat) * pow2(nacc as nat);
    assert((acc as nat) + (shifted as nat) <= u64::MAX as nat) by (nonlinear_arith)
        requires (acc as nat) < pow2(nacc as nat),
                 (shifted as nat) == (val as nat) * pow2(nacc as nat),
                 ((val as nat) + 1) * pow2(nacc as nat) <= pow2((nacc + nbits) as nat),
                 pow2((nacc + nbits) as nat) <= 0x1_0000_0000_0000_0000nat,
                 u64::MAX as nat == 0xffff_ffff_ffff_ffffnat;
    assert(nacc < 64u32 && acc < (1u64 << nacc) && shifted == (val << nacc)
        ==> (acc & shifted) == 0u64 && (acc | shifted) == add(acc, shifted))
        by (bit_vector);
    assert((add(acc, shifted) as nat) == (acc as nat) + (shifted as nat)) by {
        assert(nacc < 64u32 && acc < (1u64 << nacc) && shifted == (val << nacc)
            && ((acc as u128) + (shifted as u128) <= 0xffff_ffff_ffff_ffffu128)
            ==> (add(acc, shifted) as u128) == add(acc as u128, shifted as u128))
            by (bit_vector);
    };
    assert((acc | (val << nacc)) as nat == (acc as nat) + pow2(nacc as nat) * (val as nat));
}

proof fn lemma_u64_shr_div(acc: u64, s: u32)
    requires
        1 <= s <= 63,
    ensures
        (acc >> s) as nat == (acc as nat) / pow2(s as nat),
{
    lemma_u64_shr_is_div(acc, s as u64);
}

/// Proof helper: low 64 bits of `word` equals the 8 LE bytes' bit concatenation.
proof fn lemma_bytes_bits_word64(s: Seq<u8>, word: u64)
    ensures
        ({
            let b0: u8 = (word & 0xffu64) as u8;
            let b1: u8 = ((word >> 8u32) & 0xffu64) as u8;
            let b2: u8 = ((word >> 16u32) & 0xffu64) as u8;
            let b3: u8 = ((word >> 24u32) & 0xffu64) as u8;
            let b4: u8 = ((word >> 32u32) & 0xffu64) as u8;
            let b5: u8 = ((word >> 40u32) & 0xffu64) as u8;
            let b6: u8 = ((word >> 48u32) & 0xffu64) as u8;
            let b7: u8 = ((word >> 56u32) & 0xffu64) as u8;
            let arr = seq![b0, b1, b2, b3, b4, b5, b6, b7];
            bytes_bits(s + arr) =~= bytes_bits(s) + bits_of(word as nat, 64)
        }),
{
    let b0: u8 = (word & 0xffu64) as u8;
    let b1: u8 = ((word >> 8u32) & 0xffu64) as u8;
    let b2: u8 = ((word >> 16u32) & 0xffu64) as u8;
    let b3: u8 = ((word >> 24u32) & 0xffu64) as u8;
    let b4: u8 = ((word >> 32u32) & 0xffu64) as u8;
    let b5: u8 = ((word >> 40u32) & 0xffu64) as u8;
    let b6: u8 = ((word >> 48u32) & 0xffu64) as u8;
    let b7: u8 = ((word >> 56u32) & 0xffu64) as u8;
    let arr = seq![b0, b1, b2, b3, b4, b5, b6, b7];
    lemma_bytes_bits_concat(s, arr);
    lemma_bytes_bits(arr);
    lemma_bits_of(word as nat, 64);
    lemma2_to64();
    let bb = bytes_bits(arr);
    assert(bb.len() == 64);
    assert(is_bits(bb));
    assert(wbits(bb, 8 * 0int, 8) == arr[0] as nat);
    assert(wbits(bb, 8 * 1int, 8) == arr[1] as nat);
    assert(wbits(bb, 8 * 2int, 8) == arr[2] as nat);
    assert(wbits(bb, 8 * 3int, 8) == arr[3] as nat);
    assert(wbits(bb, 8 * 4int, 8) == arr[4] as nat);
    assert(wbits(bb, 8 * 5int, 8) == arr[5] as nat);
    assert(wbits(bb, 8 * 6int, 8) == arr[6] as nat);
    assert(wbits(bb, 8 * 7int, 8) == arr[7] as nat);
    lemma_wbits_split(bb, 0, 8, 56);
    lemma_wbits_split(bb, 8, 8, 48);
    lemma_wbits_split(bb, 16, 8, 40);
    lemma_wbits_split(bb, 24, 8, 32);
    lemma_wbits_split(bb, 32, 8, 24);
    lemma_wbits_split(bb, 40, 8, 16);
    lemma_wbits_split(bb, 48, 8, 8);
    assert(
        (b0 as u64)
        | ((b1 as u64) << 8u32)
        | ((b2 as u64) << 16u32)
        | ((b3 as u64) << 24u32)
        | ((b4 as u64) << 32u32)
        | ((b5 as u64) << 40u32)
        | ((b6 as u64) << 48u32)
        | ((b7 as u64) << 56u32) == word
    ) by (bit_vector)
        requires
            b0 == (word & 0xffu64) as u8,
            b1 == ((word >> 8u32) & 0xffu64) as u8,
            b2 == ((word >> 16u32) & 0xffu64) as u8,
            b3 == ((word >> 24u32) & 0xffu64) as u8,
            b4 == ((word >> 32u32) & 0xffu64) as u8,
            b5 == ((word >> 40u32) & 0xffu64) as u8,
            b6 == ((word >> 48u32) & 0xffu64) as u8,
            b7 == ((word >> 56u32) & 0xffu64) as u8;
    assert(
        (b0 as nat)
        + 0x100nat * ((b1 as nat)
        + 0x100nat * ((b2 as nat)
        + 0x100nat * ((b3 as nat)
        + 0x100nat * ((b4 as nat)
        + 0x100nat * ((b5 as nat)
        + 0x100nat * ((b6 as nat)
        + 0x100nat * (b7 as nat))))))) == word as nat
    ) by {
        assert(
            (b0 as u128)
            + 0x100u128 * ((b1 as u128)
            + 0x100u128 * ((b2 as u128)
            + 0x100u128 * ((b3 as u128)
            + 0x100u128 * ((b4 as u128)
            + 0x100u128 * ((b5 as u128)
            + 0x100u128 * ((b6 as u128)
            + 0x100u128 * (b7 as u128))))))) == word as u128
        ) by (bit_vector)
            requires
                b0 == (word & 0xffu64) as u8,
                b1 == ((word >> 8u32) & 0xffu64) as u8,
                b2 == ((word >> 16u32) & 0xffu64) as u8,
                b3 == ((word >> 24u32) & 0xffu64) as u8,
                b4 == ((word >> 32u32) & 0xffu64) as u8,
                b5 == ((word >> 40u32) & 0xffu64) as u8,
                b6 == ((word >> 48u32) & 0xffu64) as u8,
                b7 == ((word >> 56u32) & 0xffu64) as u8;
    };
    assert(wbits(bb, 0, 64) == word as nat);
    lemma_bits_of_ext(bb, 0, 64);
    assert(bb.subrange(0, 64) =~= bb);
}

/// Proof helper: reading 8 LE bytes from `data[p..p+8]` equals `wbits(bytes_bits(data), 8*p, 64)`.
proof fn lemma_load_u64_le_wbits(data: Seq<u8>, p: int)
    requires
        0 <= p,
        p + 8 <= data.len(),
    ensures
        ({
            let word: u64 = (data[p] as u64)
                | ((data[p + 1] as u64) << 8u32)
                | ((data[p + 2] as u64) << 16u32)
                | ((data[p + 3] as u64) << 24u32)
                | ((data[p + 4] as u64) << 32u32)
                | ((data[p + 5] as u64) << 40u32)
                | ((data[p + 6] as u64) << 48u32)
                | ((data[p + 7] as u64) << 56u32);
            word as nat == wbits(bytes_bits(data), 8 * p, 64)
        }),
{
    let b0 = data[p];
    let b1 = data[p + 1];
    let b2 = data[p + 2];
    let b3 = data[p + 3];
    let b4 = data[p + 4];
    let b5 = data[p + 5];
    let b6 = data[p + 6];
    let b7 = data[p + 7];
    let word: u64 = (b0 as u64)
        | ((b1 as u64) << 8u32)
        | ((b2 as u64) << 16u32)
        | ((b3 as u64) << 24u32)
        | ((b4 as u64) << 32u32)
        | ((b5 as u64) << 40u32)
        | ((b6 as u64) << 48u32)
        | ((b7 as u64) << 56u32);
    let bb = bytes_bits(data);
    lemma_bytes_bits(data);
    lemma2_to64();
    lemma_wbits_split(bb, 8 * p, 8, 56);
    lemma_wbits_split(bb, 8 * p + 8, 8, 48);
    lemma_wbits_split(bb, 8 * p + 16, 8, 40);
    lemma_wbits_split(bb, 8 * p + 24, 8, 32);
    lemma_wbits_split(bb, 8 * p + 32, 8, 24);
    lemma_wbits_split(bb, 8 * p + 40, 8, 16);
    lemma_wbits_split(bb, 8 * p + 48, 8, 8);
    assert(wbits(bb, 8 * p, 8) == b0 as nat);
    assert(wbits(bb, 8 * (p + 1), 8) == b1 as nat);
    assert(wbits(bb, 8 * (p + 2), 8) == b2 as nat);
    assert(wbits(bb, 8 * (p + 3), 8) == b3 as nat);
    assert(wbits(bb, 8 * (p + 4), 8) == b4 as nat);
    assert(wbits(bb, 8 * (p + 5), 8) == b5 as nat);
    assert(wbits(bb, 8 * (p + 6), 8) == b6 as nat);
    assert(wbits(bb, 8 * (p + 7), 8) == b7 as nat);
    assert(
        (b0 as u128)
        + 0x100u128 * ((b1 as u128)
        + 0x100u128 * ((b2 as u128)
        + 0x100u128 * ((b3 as u128)
        + 0x100u128 * ((b4 as u128)
        + 0x100u128 * ((b5 as u128)
        + 0x100u128 * ((b6 as u128)
        + 0x100u128 * (b7 as u128))))))) == word as u128
    ) by (bit_vector)
        requires
            word == (b0 as u64)
                | ((b1 as u64) << 8u32)
                | ((b2 as u64) << 16u32)
                | ((b3 as u64) << 24u32)
                | ((b4 as u64) << 32u32)
                | ((b5 as u64) << 40u32)
                | ((b6 as u64) << 48u32)
                | ((b7 as u64) << 56u32);
}

#[cfg_attr(verus_only, verifier::rlimit(25))]
proof fn lemma_write_bits_flush(
    old_w: Seq<nat>,
    old_out: Seq<u8>,
    old_acc: u64,
    old_nacc: u32,
    value: u64,
    masked: u64,
    nbits: u32,
    word: u64,
    new_acc: u64,
    new_nacc: u32,
    bytes8: Seq<u8>,
)
    requires
        old_nacc < 64,
        1 <= nbits <= 64,
        old_nacc + nbits >= 64,
        new_nacc == old_nacc + nbits - 64,
        old_w.len() == 8 * old_out.len() + old_nacc,
        is_bits(old_w),
        old_acc as nat == wbits(old_w, (8 * old_out.len()) as int, old_nacc as nat),
        old_w.subrange(0, 8 * old_out.len() as int) =~= bytes_bits(old_out),
        masked == (if nbits == 64 { value } else { value & (((1u64 << nbits) - 1) as u64) }),
        word == (old_acc | (masked << old_nacc)),
        new_acc == (if new_nacc == 0 { 0u64 } else { masked >> ((64 - old_nacc) as u32) }),
        bytes8 =~= seq![
            (word & 0xffu64) as u8,
            ((word >> 8u32) & 0xffu64) as u8,
            ((word >> 16u32) & 0xffu64) as u8,
            ((word >> 24u32) & 0xffu64) as u8,
            ((word >> 32u32) & 0xffu64) as u8,
            ((word >> 40u32) & 0xffu64) as u8,
            ((word >> 48u32) & 0xffu64) as u8,
            ((word >> 56u32) & 0xffu64) as u8,
        ],
    ensures
        ({
            let new_w = old_w + bits_of(value as nat, nbits as nat);
            let new_out = old_out + bytes8;
            new_nacc < 64
                && new_w.len() == 8 * new_out.len() + new_nacc
                && is_bits(new_w)
                && new_acc as nat == wbits(new_w, (8 * new_out.len()) as int, new_nacc as nat)
                && new_w.subrange(0, 8 * new_out.len() as int) =~= bytes_bits(new_out)
        }),
{
    let old_out_len: int = old_out.len() as int;
    let appended = bits_of(value as nat, nbits as nat);
    let new_w = old_w + appended;
    let new_out = old_out + bytes8;
    let low_bits: u32 = (64 - old_nacc) as u32;

    lemma2_to64();
    lemma_bits_of(value as nat, nbits as nat);
    if nbits < 64 {
        lemma_u64_mask_mod(value, nbits);
        lemma_pow2_pos(nbits as nat);
    } else {
        lemma_small_mod(value as nat, pow2(64));
    }
    lemma_wbits_bound(old_w, 8 * old_out_len, old_nacc as nat);
    assert(is_bits(new_w)) by {
        assert forall|k: int| 0 <= k < new_w.len() implies #[trigger] new_w[k] < 2 by {
            if k < old_w.len() {
                assert(new_w[k] == old_w[k]);
            } else {
                assert(new_w[k] == appended[k - old_w.len()]);
            }
        };
    };
    assert(appended =~= bits_of(masked as nat, nbits as nat)) by {
        lemma_bits_of(masked as nat, nbits as nat);
        lemma_bits_of_ext(appended, 0, nbits as nat);
        assert(appended.subrange(0, nbits as int) =~= appended);
    };
    assert(appended =~= bits_of(masked as nat, low_bits as nat) + bits_of((masked as nat) / pow2(low_bits as nat), new_nacc as nat)) by {
        lemma_bits_of_split(masked as nat, low_bits as nat, new_nacc as nat);
    };
    assert(wbits(new_w, 8 * old_out_len, 64) == word as nat) by {
        let lo_m: u64 = if low_bits == 64 {
            masked
        } else {
            masked & (((1u64 << low_bits) - 1) as u64)
        };
        assert((old_acc | (masked << old_nacc)) == (old_acc | (lo_m << old_nacc))) by (bit_vector)
            requires
                old_nacc < 64u32,
                low_bits == sub(64u32, old_nacc),
                lo_m == (if low_bits == 64u32 { masked } else { masked & (((1u64 << low_bits) - 1) as u64) });
        if low_bits < 64 {
            lemma_u64_mask_mod(masked, low_bits);
            lemma_pow2_pos(low_bits as nat);
        } else {
            lemma_small_mod(masked as nat, pow2(64));
        }
        lemma_u64_or_shift(old_acc, lo_m, old_nacc, low_bits);
        lemma_wbits_split(new_w, 8 * old_out_len, old_nacc as nat, low_bits as nat);
        lemma_wbits_prefix(old_w, appended, 8 * old_out_len, old_nacc as nat);
        lemma_wbits_suffix(old_w, appended, 0, low_bits as nat);
        lemma_bits_of(masked as nat, low_bits as nat);
        assert(appended.subrange(0, low_bits as int) =~= bits_of(masked as nat, low_bits as nat));
        lemma_wbits_subrange(appended, 0, low_bits as int, 0, low_bits as nat);
    };
    assert(new_w.subrange(0, 8 * new_out.len() as int) =~= bytes_bits(new_out)) by {
        lemma_bytes_bits_word64(old_out, word);
        lemma_bits_of_ext(new_w, 8 * old_out_len, 64);
        assert(new_w.subrange(0, 8 * old_out_len) =~= old_w.subrange(0, 8 * old_out_len));
        assert(new_w.subrange(8 * old_out_len, 8 * old_out_len + 64) =~= bits_of(word as nat, 64));
        assert(new_w.subrange(0, 8 * (old_out_len + 8))
            =~= new_w.subrange(0, 8 * old_out_len) + new_w.subrange(8 * old_out_len, 8 * old_out_len + 64));
    };
    if new_nacc > 0 {
        assert(new_acc as nat == wbits(new_w, (8 * new_out.len()) as int, new_nacc as nat)) by {
            lemma_u64_shr_div(masked, low_bits);
            let hi_bits = bits_of((masked as nat) / pow2(low_bits as nat), new_nacc as nat);
            lemma_bits_of((masked as nat) / pow2(low_bits as nat), new_nacc as nat);
            assert(appended.subrange(low_bits as int, nbits as int) =~= hi_bits);
            lemma_wbits_suffix(old_w, appended, low_bits as int, new_nacc as nat);
            lemma_wbits_subrange(appended, low_bits as int, nbits as int, 0, new_nacc as nat);
            lemma_pow2_adds(low_bits as nat, new_nacc as nat);
            lemma_pow2_pos(low_bits as nat);
            lemma_pow2_pos(new_nacc as nat);
            assert(((masked as nat) / pow2(low_bits as nat)) < pow2(new_nacc as nat)) by (nonlinear_arith)
                requires (masked as nat) < pow2(nbits as nat),
                         pow2(low_bits as nat) * pow2(new_nacc as nat) == pow2(nbits as nat),
                         pow2(low_bits as nat) > 0;
            lemma_small_mod((masked as nat) / pow2(low_bits as nat), pow2(new_nacc as nat));
        };
    }
}

proof fn lemma_append_aligned_bytes(before_w: Seq<nat>, before_out: Seq<u8>, bytes: Seq<u8>)
    requires
        before_w.len() == 8 * before_out.len(),
        is_bits(before_w),
        before_w =~= bytes_bits(before_out),
    ensures
        ({
            let new_w = before_w + bytes_bits(bytes);
            let new_out = before_out + bytes;
            new_w.len() == 8 * new_out.len()
                && is_bits(new_w)
                && new_w =~= bytes_bits(new_out)
                && new_w.subrange(0, 8 * new_out.len() as int) =~= bytes_bits(new_out)
        }),
{
    lemma_bytes_bits(bytes);
    lemma_bytes_bits_concat(before_out, bytes);
    let new_w = before_w + bytes_bits(bytes);
    assert forall|k: int| 0 <= k < new_w.len() implies #[trigger] new_w[k] < 2 by {
        if k < before_w.len() {
            assert(new_w[k] == before_w[k]);
        } else {
            assert(new_w[k] == bytes_bits(bytes)[k - before_w.len()]);
        }
    };
}

/// LSB-first 64-bit buffered bitstream writer with ghost written bit sequence `w`.
#[cfg_attr(verus_only, verifier::allow(autoderive_clone_without_spec))]
#[derive(Clone)]
pub struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    nacc: u32,
    w: Ghost<Seq<nat>>,
}

impl BitWriter {
    pub closed spec fn bits(&self) -> Seq<nat> {
        self.w@
    }

    pub closed spec fn wf(&self) -> bool {
        &&& self.nacc < 64
        &&& self.w@.len() == 8 * self.out@.len() + self.nacc
        &&& is_bits(self.w@)
        &&& self.acc as nat == wbits(self.w@, (8 * self.out@.len()) as int, self.nacc as nat)
        &&& self.w@.subrange(0, 8 * self.out@.len() as int) =~= bytes_bits(self.out@)
    }

    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res.bits() == Seq::<nat>::empty(),
    {
        let res = Self {
            out: Vec::new(),
            acc: 0,
            nacc: 0,
            w: Ghost(Seq::empty()),
        };
        proof {
            assert(res.w@.subrange(0, 0) =~= bytes_bits(res.out@));
        }
        res
    }

    pub fn with_capacity_bytes(cap: usize) -> (res: Self)
        ensures
            res.wf(),
            res.bits() == Seq::<nat>::empty(),
    {
        let res = Self {
            out: Vec::with_capacity(cap),
            acc: 0,
            nacc: 0,
            w: Ghost(Seq::empty()),
        };
        proof {
            assert(res.w@.subrange(0, 0) =~= bytes_bits(res.out@));
        }
        res
    }

    #[inline]
    pub fn bit_len(&self) -> (res: usize)
        requires
            self.wf(),
            self.bits().len() <= usize::MAX,
        ensures
            res as nat == self.bits().len(),
    {
        self.out.len() * 8 + self.nacc as usize
    }

    #[inline]
    pub fn bit_len_saturating(&self) -> (res: usize)
        requires
            self.wf(),
    {
        self.out.len().saturating_mul(8).saturating_add(self.nacc as usize)
    }

    #[inline]
    pub fn byte_len(&self) -> (res: usize)
        requires
            self.wf(),
            self.bits().len() + 7 <= usize::MAX,
        ensures
            res as nat == (self.bits().len() + 7) / 8,
    {
        let bl = self.bit_len();
        (bl + 7) / 8
    }

    #[inline]
    fn flush_full_bytes(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).nacc < 8,
            final(self).bits() == old(self).bits(),
    {
        while self.nacc >= 8
            invariant
                self.wf(),
                self.w@ == old(self).w@,
            decreases self.nacc,
        {
            let byte: u8 = (self.acc & 0xff) as u8;
            let ghost cur_out = self.out@;
            let ghost cur_len: int = cur_out.len() as int;
            let ghost cur_acc = self.acc;
            let ghost cur_nacc = self.nacc;
            let ghost cur_w = self.w@;
            proof {
                lemma_u64_mask_mod(cur_acc, 8);
                lemma_u64_shr_div(cur_acc, 8);
                lemma_wbits_divmod(cur_w, 8 * cur_len, 8, cur_nacc as nat);
                lemma2_to64();
                assert((cur_acc & 0xffu64) == ((cur_acc & (((1u64 << 8u32) - 1) as u64)))) by (bit_vector);
                assert(byte as nat == wbits(cur_w, 8 * cur_len, 8));
                lemma_bits_of_ext(cur_w, 8 * cur_len, 8);
                lemma_bytes_bits_push(cur_out, byte);
                assert(cur_w.subrange(0, 8 * (cur_len + 1))
                    =~= cur_w.subrange(0, 8 * cur_len) + cur_w.subrange(8 * cur_len, 8 * cur_len + 8));
            }
            self.out.push(byte);
            self.acc >>= 8;
            self.nacc -= 8;
        }
    }

    /// Write the low `nbits` (0..=64) of `value`, LSB first, flushing 8-byte words on overflow.
    #[inline]
    pub fn write_bits(&mut self, value: u64, nbits: u32)
        requires
            old(self).wf(),
            nbits <= 64,
        ensures
            final(self).wf(),
            final(self).bits() =~= old(self).bits() + bits_of(value as nat, nbits as nat),
    {
        if nbits == 0 {
            proof {
                assert(old(self).bits() + bits_of(value as nat, 0) =~= old(self).bits());
            }
            return;
        }
        let masked: u64 = if nbits == 64 {
            value
        } else {
            proof {
                lemma_pow2_eq_u64_shift(nbits);
                lemma_pow2_pos(nbits as nat);
            }
            let mask: u64 = (1u64 << nbits) - 1;
            value & mask
        };
        let ghost old_nacc = self.nacc;
        let ghost old_acc = self.acc;
        let ghost old_w = self.w@;
        let ghost old_out = self.out@;
        let ghost old_out_len: int = old_out.len() as int;
        let ghost appended = bits_of(value as nat, nbits as nat);
        let ghost new_w = old_w + appended;

        proof {
            lemma_bits_of(value as nat, nbits as nat);
            lemma2_to64();
            if nbits < 64 {
                lemma_u64_mask_mod(value, nbits);
                lemma_pow2_pos(nbits as nat);
                assert(masked as nat == (value as nat) % pow2(nbits as nat));
                assert((masked as nat) < pow2(nbits as nat));
            } else {
                lemma_small_mod(value as nat, pow2(64));
                assert(masked as nat == (value as nat) % pow2(64));
                assert((masked as nat) < pow2(64));
            }
            lemma_wbits_bound(old_w, 8 * old_out_len, old_nacc as nat);
            assert forall|k: int| 0 <= k < new_w.len() implies #[trigger] new_w[k] < 2 by {
                if k < old_w.len() {
                    assert(new_w[k] == old_w[k]);
                } else {
                    assert(new_w[k] == appended[k - old_w.len()]);
                }
            }
            assert(8 * old_out_len + old_nacc == old_w.len());
            assert(new_w.subrange(0, 8 * old_out_len) =~= old_w.subrange(0, 8 * old_out_len));
        }

        let total_bits: u32 = self.nacc + nbits;
        if total_bits < 64 {
            proof {
                lemma_u64_or_shift(old_acc, masked, old_nacc, nbits);
                lemma_wbits_split(new_w, 8 * old_out_len, old_nacc as nat, nbits as nat);
                lemma_wbits_prefix(old_w, appended, 8 * old_out_len, old_nacc as nat);
                lemma_wbits_suffix(old_w, appended, 0, nbits as nat);
            }
            self.acc |= masked << self.nacc;
            self.nacc = total_bits;
            self.w = Ghost(new_w);
        } else {
            let low_bits: u32 = 64 - self.nacc;
            let new_nacc: u32 = total_bits - 64;
            let word: u64 = self.acc | (masked << self.nacc);
            let new_acc: u64 = if new_nacc == 0 {
                0
            } else {
                masked >> low_bits
            };
            let b0: u8 = (word & 0xff) as u8;
            let b1: u8 = ((word >> 8) & 0xff) as u8;
            let b2: u8 = ((word >> 16) & 0xff) as u8;
            let b3: u8 = ((word >> 24) & 0xff) as u8;
            let b4: u8 = ((word >> 32) & 0xff) as u8;
            let b5: u8 = ((word >> 40) & 0xff) as u8;
            let b6: u8 = ((word >> 48) & 0xff) as u8;
            let b7: u8 = ((word >> 56) & 0xff) as u8;
            let bytes8: [u8; 8] = [b0, b1, b2, b3, b4, b5, b6, b7];
            self.out.extend_from_slice(&bytes8);
            self.acc = new_acc;
            self.nacc = new_nacc;
            self.w = Ghost(new_w);
            proof {
                assert(bytes8@ =~= seq![b0, b1, b2, b3, b4, b5, b6, b7]);
                assert(self.out@ =~= old_out + bytes8@);
                lemma_write_bits_flush(
                    old_w, old_out, old_acc, old_nacc, value, masked, nbits, word, new_acc,
                    new_nacc, bytes8@,
                );
            }
        }
    }

    /// Write `count` consecutive 1-bits.
    #[inline]
    pub fn write_ones(&mut self, count: u32)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).bits() =~= old(self).bits() + ones_seq(count as nat),
    {
        let mut rem = count;
        let ghost orig = self.bits();
        while rem > 0
            invariant
                self.wf(),
                rem <= count,
                self.bits() =~= orig + ones_seq((count - rem) as nat),
            decreases rem,
        {
            let chunk: u32 = if rem < 64 { rem } else { 64 };
            let val: u64 = if chunk == 64 {
                u64::MAX
            } else {
                proof {
                    lemma_pow2_eq_u64_shift(chunk);
                    lemma_pow2_pos(chunk as nat);
                }
                (1u64 << chunk) - 1
            };
            proof {
                lemma2_to64();
                if chunk < 64 {
                    lemma_pow2_eq_u64_shift(chunk);
                    lemma_pow2_pos(chunk as nat);
                }
                lemma_bits_of_ones(chunk as nat);
                assert(ones_seq((count - rem) as nat) + ones_seq(chunk as nat)
                    =~= ones_seq((count - rem + chunk) as nat));
            }
            self.write_bits(val, chunk);
            rem -= chunk;
        }
    }

    /// Write a single bit (`false` => 0, `true` => 1).
    #[inline]
    pub fn write_bit(&mut self, bit: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).bits() =~= old(self).bits().push(if bit { 1nat } else { 0nat }),
    {
        let v: u64 = if bit { 1 } else { 0 };
        self.write_bits(v, 1);
        proof {
            assert(bits_of((v as nat) / 2, 0) =~= Seq::<nat>::empty());
            assert(bits_of(v as nat, 1) =~= seq![if bit { 1nat } else { 0nat }]);
        }
    }

    /// Pad the final partial byte with zero bits and return the encoded buffer.
    pub fn finish(mut self) -> (res: Vec<u8>)
        requires
            self.wf(),
        ensures
            ({
                let pad: nat = if self.bits().len() % 8 == 0 { 0 } else { (8 - self.bits().len() % 8) as nat };
                bytes_bits(res@) =~= self.bits() + zeros_seq(pad)
                    && res@.len() == (self.bits().len() + 7) / 8
            }),
    {
        self.flush_full_bytes();
        if self.nacc > 0 {
            let pad: u32 = 8 - self.nacc;
            self.write_bits(0, pad);
            self.flush_full_bytes();
            proof {
                lemma_bits_of_zeros(pad as nat);
            }
        }
        self.out
    }

    /// Write an aligned byte slice (flushing any partial byte with zero-padding first).
    pub fn write_aligned_bytes(&mut self, bytes: &[u8])
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            ({
                let pad: nat = if old(self).bits().len() % 8 == 0 { 0 } else { (8 - old(self).bits().len() % 8) as nat };
                final(self).bits() =~= old(self).bits() + zeros_seq(pad) + bytes_bits(bytes@)
            }),
    {
        self.flush_full_bytes();
        proof {
            assert(old(self).bits().len() % 8 == self.nacc as nat);
        }
        if self.nacc > 0 {
            let pad: u32 = 8 - self.nacc;
            self.write_bits(0, pad);
            self.flush_full_bytes();
            proof {
                lemma_bits_of_zeros(pad as nat);
                assert(self.nacc == 0);
            }
        }
        let ghost before_w = self.w@;
        let ghost before_out = self.out@;
        self.out.extend_from_slice(bytes);
        let ghost new_w = before_w + bytes_bits(bytes@);
        self.w = Ghost(new_w);
        proof {
            assert(self.out@ =~= before_out + bytes@);
            assert(before_w.subrange(0, 8 * before_out.len() as int) =~= before_w);
            lemma_append_aligned_bytes(before_w, before_out, bytes@);
        }
    }
}

/// Pure spec: the `0..7` alignment padding bits from `pos` up to the next byte boundary
/// (`8 * ((pos + 7) / 8)`) are all `0` (and fit within `bb.len()`).
pub open spec fn align_zero_padded_spec(bb: Seq<nat>, pos: int) -> bool {
    let rem = pos % 8;
    if rem == 0 {
        0 <= pos && pos <= bb.len()
    } else {
        let pad = (8 - rem) as nat;
        0 <= pos && pos + (pad as int) <= bb.len() && wbits(bb, pos, pad) == 0nat
    }
}

/// Pure spec: `pos` ends `bb` cleanly with zero `0..7` trailing padding bits in the final byte
/// and zero extra trailing bytes (`((pos + 7) / 8) * 8 == bb.len()`).
pub open spec fn finish_exact_spec(bb: Seq<nat>, pos: int) -> bool {
    align_zero_padded_spec(bb, pos) && (((pos as nat) + 7) / 8) * 8 == bb.len()
}

proof fn lemma_zeros_seq_wbits_zero(bb: Seq<nat>, p: int, n: nat)
    requires
        0 <= p,
        p + n <= bb.len(),
        bb.subrange(p, p + n) =~= zeros_seq(n),
    ensures
        wbits(bb, p, n) == 0nat,
    decreases n,
{
    if n > 0 {
        assert(bb[p] == bb.subrange(p, p + n)[0]);
        assert(bb[p] == 0nat);
        assert(bb.subrange(p + 1, p + n) =~= zeros_seq((n - 1) as nat)) by {
            assert forall|i: int| 0 <= i < n - 1 implies #[trigger] bb.subrange(p + 1, p + n)[i] == 0nat by {
                assert(bb.subrange(p + 1, p + n)[i] == bb.subrange(p, p + n)[i + 1]);
            };
        };
        lemma_zeros_seq_wbits_zero(bb, p + 1, (n - 1) as nat);
    }
}

/// Helper lemma: any buffer produced by `BitWriter::finish()` satisfies `finish_exact_spec`
/// (and `align_zero_padded_spec`) at `w.len()`.
pub proof fn lemma_finish_bits_exact(bytes: Seq<u8>, w: Seq<nat>)
    requires
        ({
            let pad: nat = if w.len() % 8 == 0 { 0 } else { (8 - w.len() % 8) as nat };
            bytes_bits(bytes) =~= w + zeros_seq(pad) && bytes.len() == (w.len() + 7) / 8
        }),
    ensures
        finish_exact_spec(bytes_bits(bytes), w.len() as int),
        align_zero_padded_spec(bytes_bits(bytes), w.len() as int),
{
    let bb = bytes_bits(bytes);
    lemma_bytes_bits(bytes);
    let pos: int = w.len() as int;
    let rem = pos % 8;
    if rem != 0 {
        let pad: nat = (8 - rem) as nat;
        assert(bb.subrange(pos, pos + (pad as int)) =~= zeros_seq(pad));
        lemma_zeros_seq_wbits_zero(bb, pos, pad);
    }
}

/// Helper lemma: if `hdr` finishes cleanly at `pos` (`finish_exact_spec`), then any byte slice
/// `full` starting with `hdr` satisfies `align_zero_padded_spec` at `pos`.
pub proof fn lemma_align_zero_padded_prefix(hdr: Seq<u8>, full: Seq<u8>, pos: int)
    requires
        finish_exact_spec(bytes_bits(hdr), pos),
        hdr.len() <= full.len(),
        full.subrange(0, hdr.len() as int) =~= hdr,
    ensures
        align_zero_padded_spec(bytes_bits(full), pos),
{
    let bb_h = bytes_bits(hdr);
    let bb_f = bytes_bits(full);
    lemma_bytes_bits(hdr);
    lemma_bytes_bits(full);
    let tail = full.subrange(hdr.len() as int, full.len() as int);
    assert(full =~= hdr + tail);
    lemma_bytes_bits_concat(hdr, tail);
    assert(bb_f.subrange(0, bb_h.len() as int) =~= bb_h);
    let rem = pos % 8;
    if rem != 0 {
        let pad: nat = (8 - rem) as nat;
        assert(bb_f.subrange(pos, pos + (pad as int)) =~= bb_h.subrange(pos, pos + (pad as int)));
        lemma_wbits_subrange(bb_f, pos, pos + (pad as int), 0, pad);
        lemma_wbits_subrange(bb_h, pos, pos + (pad as int), 0, pad);
    }
}

/// Pure specification of `read_unary_ones_capped(bb, p, max_ones)`:
/// returns `Some((u, next_p))` with `u <= max_ones` iff the bits starting at `p` contain a valid
/// truncated unary prefix within `bb.len()`, and `None` iff truncated.
pub open spec fn read_unary_spec(bb: Seq<nat>, p: int, max_ones: u32) -> Option<(u32, int)>
    decreases max_ones,
{
    if max_ones == 0 {
        Some((0u32, p))
    } else if p >= bb.len() {
        None
    } else if bb[p] == 0 {
        Some((0u32, p + 1))
    } else {
        match read_unary_spec(bb, p + 1, (max_ones - 1) as u32) {
            Some((u, end)) => Some(((u + 1) as u32, end)),
            None => None,
        }
    }
}

/// Prefix-free completeness lemma for truncated unary prefixes:
/// 1. `u < max_ones` ones followed by `0` decodes to `Some((u, p + u + 1))`.
/// 2. `max_ones` ones (no trailing `0` needed) decodes to `Some((max_ones, p + max_ones))`.
pub proof fn lemma_read_unary_prefix(bb: Seq<nat>, p: int, u: u32, max_ones: u32)
    requires
        0 <= p,
        u <= max_ones,
        p + u <= bb.len(),
        bb.subrange(p, p + u) == ones_seq(u as nat),
        u < max_ones ==> (p + u < bb.len() && bb[p + u] == 0),
    ensures
        read_unary_spec(bb, p, max_ones) == Some((u, if u < max_ones { p + u + 1 } else { p + u })),
    decreases u,
{
    if u == 0 {
        if max_ones > 0 {
            assert(bb[p] == 0);
        }
    } else {
        assert(bb[p] == bb.subrange(p, p + u)[0]);
        assert(bb[p] == 1);
        assert forall|i: int| 0 <= i < u - 1 implies #[trigger] bb.subrange(p + 1, p + u)[i] == 1nat by {
            assert(bb.subrange(p + 1, p + u)[i] == bb.subrange(p, p + u)[i + 1]);
        }
        assert(bb.subrange(p + 1, p + u) =~= ones_seq((u - 1) as nat));
        lemma_read_unary_prefix(bb, p + 1, (u - 1) as u32, (max_ones - 1) as u32);
    }
}

pub proof fn lemma_read_unary_spec_bound(bb: Seq<nat>, p: int, max_ones: u32)
    ensures
        match read_unary_spec(bb, p, max_ones) {
            Some((u, end)) => u <= max_ones && end >= p,
            None => true,
        },
    decreases max_ones,
{
    if max_ones > 0 && p < bb.len() && bb[p] != 0 {
        lemma_read_unary_spec_bound(bb, p + 1, (max_ones - 1) as u32);
    }
}
#[inline]
pub(crate) fn u64_trailing_ones(x: u64) -> (t: u32)
    ensures
        t <= 64,
        forall|i: u32| #![auto] i < t ==> ((x >> i) & 1u64) == 1u64,
        t < 64 ==> ((x >> t) & 1u64) == 0u64,
{
    let t = x.trailing_ones();
    proof {
        vstd::std_specs::bits::axiom_u64_trailing_ones(x);
        if t < 64 {
            assert(t < 64u32 && ((x >> (t as u64)) & 1u64) == 0u64 ==> ((x >> t) & 1u64) == 0u64)
                by (bit_vector);
        }
        assert forall|i: u32| #![auto] i < t implies ((x >> i) & 1u64) == 1u64 by {
            let iu = i as u64;
            assert((x >> iu) & 1u64 == 1u64);
            assert(i < 64u32 && ((x >> (i as u64)) & 1u64) == 1u64
                ==> ((x >> i) & 1u64) == 1u64)
                by (bit_vector);
        };
    }
    t
}

proof fn lemma_shr_acc_wbits(acc: u64, bb: Seq<nat>, cur_p: int, step: u32, avail: u32)
    requires
        is_bits(bb),
        0 <= cur_p,
        1 <= step <= avail,
        avail < 64,
        cur_p + avail <= bb.len(),
        acc as nat == wbits(bb, cur_p, avail as nat),
    ensures
        (acc >> step) as nat == wbits(bb, cur_p + step, (avail - step) as nat),
{
    lemma_wbits_split(bb, cur_p, step as nat, (avail - step) as nat);
    lemma_wbits_bound(bb, cur_p, step as nat);
    vstd::bits::lemma_u64_shr_is_div(acc, step as u64);
    lemma_pow2_eq_u64_shift(step);
    let a = self_shr_u32_eq_u64(acc, step);
    assert((1u64 << step) >= 1u64) by (bit_vector)
        requires step < 64;
    assert(acc / (1u64 << step) == wbits(bb, cur_p + step, (avail - step) as nat)) by (nonlinear_arith)
        requires
            acc as nat == wbits(bb, cur_p, step as nat) + pow2(step as nat) * wbits(bb, cur_p + step, (avail - step) as nat),
            wbits(bb, cur_p, step as nat) < pow2(step as nat),
            pow2(step as nat) == (1u64 << step) as nat,
            (1u64 << step) >= 1;
    assert((acc >> step) == a);
}

spec fn self_shr_u32_eq_u64_spec(acc: u64, step: u32) -> u64 {
    acc >> step
}

proof fn self_shr_u32_eq_u64(acc: u64, step: u32) -> (r: u64)
    requires
        step < 64,
    ensures
        r == (acc >> step),
        r == (acc >> (step as u64)),
        (1u64 << step) == (1u64 << (step as u64)),
{
    assert(step < 64u32
        ==> (acc >> step) == (acc >> (step as u64))
            && (1u64 << step) == (1u64 << (step as u64)))
        by (bit_vector);
    acc >> step
}

pub(crate) proof fn lemma_wbits_bit_at(w: Seq<nat>, p: int, n: nat, i: u32)
    requires
        0 <= p,
        p + n <= w.len(),
        n <= 63,
        (i as nat) < n,
        is_bits(w),
    ensures
        (((wbits(w, p, n) as u64) >> i) & 1u64) as nat == w[p + i],
    decreases i,
{
    lemma_wbits_bound(w, p, n);
    lemma_pow2_eq_u64_shift(63);
    assert((1u64 << 63u32) == 0x8000_0000_0000_0000u64) by (bit_vector);
    if n < 63 {
        lemma_pow2_strictly_increases(n, 63);
    }
    assert(wbits(w, p, n) < 0x8000_0000_0000_0000nat);
    let lo = w[p];
    let rest = wbits(w, p + 1, (n - 1) as nat);
    lemma_wbits_bound(w, p + 1, (n - 1) as nat);
    lemma_pow2_strictly_increases((n - 1) as nat, 63);
    assert(wbits(w, p, n) == lo + 2 * rest);
    let v: u64 = wbits(w, p, n) as u64;
    let r: u64 = rest as u64;
    if i == 0 {
        assert(((v >> 0u32) & 1u64) == (v % 2)) by (bit_vector);
        assert((v % 2) as nat == lo) by (nonlinear_arith)
            requires v as nat == lo + 2 * (r as nat), lo < 2;
    } else {
        let lo64: u64 = lo as u64;
        assert((v >> 1u32) == r && ((v >> i) & 1u64) == ((r >> ((i - 1) as u32)) & 1u64)) by (bit_vector)
            requires 1 <= i < 64, lo64 < 2u64, r < 0x4000_0000_0000_0000u64, v == lo64 + 2u64 * r;
        lemma_wbits_bit_at(w, p + 1, (n - 1) as nat, (i - 1) as u32);
    }
}

pub(crate) proof fn lemma_read_unary_skip_ones(w: Seq<nat>, p: int, max_ones: u32, skip: u32)
    requires
        0 <= p,
        skip <= max_ones,
        p + skip <= w.len(),
        forall|j: int| p <= j < p + skip ==> w[j] == 1,
    ensures
        match read_unary_spec(w, p + skip, (max_ones - skip) as u32) {
            Some((u, end)) => u <= max_ones - skip && read_unary_spec(w, p, max_ones) == Some(((u + skip) as u32, end)),
            None => read_unary_spec(w, p, max_ones).is_none(),
        },
    decreases skip,
{
    lemma_read_unary_spec_bound(w, p + skip, (max_ones - skip) as u32);
    if skip > 0 {
        assert(w[p] == 1);
        lemma_read_unary_skip_ones(w, p + 1, (max_ones - 1) as u32, (skip - 1) as u32);
        lemma_read_unary_spec_bound(w, p + 1, (max_ones - 1) as u32);
    }
}

#[cfg_attr(verus_only, verifier::allow(autoderive_clone_without_spec))]
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    acc: u64,
    nacc: u32,
    bits_read: usize,
}

impl<'a> BitReader<'a> {
    pub closed spec fn data_spec(&self) -> Seq<u8> {
        self.data@
    }

    pub closed spec fn pos(&self) -> nat {
        self.bits_read as nat
    }

    pub closed spec fn wf(&self) -> bool {
        &&& self.nacc <= 63
        &&& self.byte_pos <= self.data@.len()
        &&& self.data@.len() * 8 <= usize::MAX
        &&& self.bits_read as int + self.nacc as int == 8 * self.byte_pos as int
        &&& self.acc as nat == wbits(bytes_bits(self.data@), self.bits_read as int, self.nacc as nat)
    }

    pub fn new(data: &'a [u8]) -> (res: Self)
        requires
            data@.len() * 8 <= usize::MAX,
        ensures
            res.wf(),
            res.data_spec() == data@,
            res.pos() == 0,
    {
        Self {
            data,
            byte_pos: 0,
            acc: 0,
            nacc: 0,
            bits_read: 0,
        }
    }

    #[inline]
    pub fn bits_read(&self) -> (res: usize)
        requires
            self.wf(),
        ensures
            res as nat == self.pos(),
            self.pos() <= 8 * self.data_spec().len(),
    {
        self.bits_read
    }

    pub proof fn lemma_wf_pos_bound(&self)
        requires
            self.wf(),
        ensures
            self.pos() <= 8 * self.data_spec().len(),
    {}

    #[inline]
    pub fn bits_remaining(&self) -> (res: usize)
        requires
            self.wf(),
        ensures
            res as nat == 8 * self.data_spec().len() - self.pos(),
    {
        self.data.len() * 8 - self.bits_read
    }

    #[cold]
    #[inline(never)]
    fn refill_tail(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).data_spec() == old(self).data_spec(),
            final(self).pos() == old(self).pos(),
            final(self).nacc >= 56 || final(self).byte_pos == final(self).data@.len(),
    {
        while self.nacc <= 55 && self.byte_pos < self.data.len()
            invariant
                self.wf(),
                self.data@ == old(self).data@,
                self.bits_read == old(self).bits_read,
            decreases self.data@.len() - self.byte_pos,
        {
            let b: u64 = self.data[self.byte_pos] as u64;
            let ghost cur_acc = self.acc;
            let ghost cur_nacc = self.nacc;
            let ghost cur_bp = self.byte_pos;
            proof {
                let bb = bytes_bits(self.data@);
                lemma_bytes_bits(self.data@);
                lemma_wbits_bound(bb, self.bits_read as int, cur_nacc as nat);
                lemma2_to64();
                assert((b as nat) < pow2(8));
                lemma_u64_or_shift(cur_acc, b, cur_nacc, 8);
                lemma_wbits_split(bb, self.bits_read as int, cur_nacc as nat, 8);
                assert(self.bits_read as int + cur_nacc as int == 8 * cur_bp as int);
                assert(wbits(bb, 8 * cur_bp as int, 8) == b as nat);
            }
            self.acc |= b << self.nacc;
            self.nacc += 8;
            self.byte_pos += 1;
        }
    }

    #[inline(always)]
    fn refill(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).data_spec() == old(self).data_spec(),
            final(self).pos() == old(self).pos(),
            final(self).nacc >= 56 || final(self).byte_pos == final(self).data@.len(),
    {
        if self.nacc <= 55 && self.data.len() >= 8 && self.byte_pos <= self.data.len() - 8 {
            let p = self.byte_pos;
            let word: u64 = (self.data[p] as u64)
                | ((self.data[p + 1] as u64) << 8)
                | ((self.data[p + 2] as u64) << 16)
                | ((self.data[p + 3] as u64) << 24)
                | ((self.data[p + 4] as u64) << 32)
                | ((self.data[p + 5] as u64) << 40)
                | ((self.data[p + 6] as u64) << 48)
                | ((self.data[p + 7] as u64) << 56);
            let cur_nacc = self.nacc;
            let nbytes: u32 = (63 - cur_nacc) >> 3;
            let nbits: u32 = nbytes << 3;
            proof {
                assert(1u32 <= nbytes && nbytes <= 7u32 && nbits == mul(nbytes, 8u32)
                    && 8u32 <= nbits && nbits <= 56u32
                    && 56u32 <= add(cur_nacc, nbits) && add(cur_nacc, nbits) <= 63u32)
                    by (bit_vector)
                    requires cur_nacc <= 55u32, nbytes == sub(63u32, cur_nacc) >> 3u32, nbits == nbytes << 3u32;
                lemma_pow2_eq_u64_shift(nbits);
                lemma_pow2_pos(nbits as nat);
            }
            let mask: u64 = (1u64 << nbits) - 1;
            let chunk: u64 = word & mask;
            let ghost cur_acc = self.acc;
            proof {
                let bb = bytes_bits(self.data@);
                lemma_bytes_bits(self.data@);
                lemma_load_u64_le_wbits(self.data@, p as int);
                lemma_u64_mask_mod(word, nbits);
                lemma_wbits_divmod(bb, 8 * (p as int), nbits as nat, 64);
                assert(chunk as nat == wbits(bb, 8 * (p as int), nbits as nat));
                lemma_wbits_bound(bb, self.bits_read as int, cur_nacc as nat);
                lemma_wbits_bound(bb, 8 * (p as int), nbits as nat);
                lemma_u64_or_shift(cur_acc, chunk, cur_nacc, nbits);
                lemma_wbits_split(bb, self.bits_read as int, cur_nacc as nat, nbits as nat);
                assert(self.bits_read as int + cur_nacc as int == 8 * (p as int));
            }
            self.acc |= chunk << self.nacc;
            self.nacc += nbits;
            self.byte_pos = p + (nbytes as usize);
            return;
        }
        self.refill_tail();
    }

    #[inline(always)]
    pub(crate) fn ensure_refill(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).data_spec() == old(self).data_spec(),
            final(self).pos() == old(self).pos(),
            final(self).nacc_spec() >= 56 || final(self).pos() + final(self).nacc_spec() == 8 * final(self).data_spec().len(),
    {
        if self.nacc <= 55 {
            self.refill();
        }
    }

    #[inline(always)]
    pub(crate) fn ensure_refill_min(&mut self, min_bits: u32)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).data_spec() == old(self).data_spec(),
            final(self).pos() == old(self).pos(),
    {
        let thresh: u32 = if min_bits <= 56 { min_bits } else { 56 };
        if self.nacc < thresh {
            self.refill();
        }
    }

    pub closed spec fn nacc_spec(&self) -> u32 {
        self.nacc
    }

    #[inline]
    pub(crate) fn peek_bits_avail(&self) -> (res: (u64, u32))
        requires
            self.wf(),
        ensures
            res.1 == self.nacc_spec(),
            res.1 <= 63,
            self.pos() + res.1 <= 8 * self.data_spec().len(),
            res.0 as nat == wbits(bytes_bits(self.data_spec()), self.pos() as int, res.1 as nat),
    {
        (self.acc, self.nacc)
    }

    #[inline]
    pub(crate) fn consume_avail(&mut self, n: u32)
        requires
            old(self).wf(),
            n <= old(self).nacc_spec(),
        ensures
            final(self).wf(),
            final(self).data_spec() == old(self).data_spec(),
            final(self).pos() == old(self).pos() + n,
            final(self).nacc_spec() == old(self).nacc_spec() - n,
    {
        if n > 0 {
            let ghost cur_acc = self.acc;
            let ghost cur_nacc = self.nacc;
            let ghost cur_br = self.bits_read;
            proof {
                let bb = bytes_bits(self.data@);
                lemma_bytes_bits(self.data@);
                lemma_shr_acc_wbits(cur_acc, bb, cur_br as int, n, cur_nacc);
            }
            self.acc >>= n;
            self.nacc -= n;
            self.bits_read += n as usize;
        }
    }

    #[inline]
    fn read_bits_le56(&mut self, nbits: u32) -> (res: Result<u64, LpcodecError>)
        requires
            old(self).wf(),
            nbits <= 56,
        ensures
            final(self).wf(),
            final(self).data_spec() == old(self).data_spec(),
            match res {
                Ok(val) => {
                    old(self).pos() + nbits <= 8 * old(self).data_spec().len()
                        && final(self).pos() == old(self).pos() + nbits
                        && val as nat == wbits(bytes_bits(old(self).data_spec()), old(self).pos() as int, nbits as nat)
                }
                Err(_) => old(self).pos() + nbits > 8 * old(self).data_spec().len(),
            },
    {
        if nbits == 0 {
            return Ok(0);
        }
        if self.nacc < nbits {
            self.refill();
            if self.nacc < nbits {
                return Err(LpcodecError::TruncatedInput);
            }
        }
        proof {
            lemma_pow2_eq_u64_shift(nbits);
            lemma_pow2_pos(nbits as nat);
        }
        let mask: u64 = (1u64 << nbits) - 1;
        let val: u64 = self.acc & mask;
        let ghost cur_acc = self.acc;
        let ghost cur_nacc = self.nacc;
        let ghost cur_br = self.bits_read;
        proof {
            let bb = bytes_bits(self.data@);
            lemma_bytes_bits(self.data@);
            lemma_u64_mask_mod(cur_acc, nbits);
            lemma_u64_shr_div(cur_acc, nbits);
            lemma_wbits_divmod(bb, cur_br as int, nbits as nat, cur_nacc as nat);
        }
        self.acc >>= nbits;
        self.nacc -= nbits;
        self.bits_read += nbits as usize;
        Ok(val)
    }

    /// Read `nbits` (0..=64) LSB-first bits into the low bits of a `u64`.
    #[inline]
    pub fn read_bits(&mut self, nbits: u32) -> (res: Result<u64, LpcodecError>)
        requires
            old(self).wf(),
            nbits <= 64,
        ensures
            final(self).wf(),
            final(self).data_spec() == old(self).data_spec(),
            match res {
                Ok(val) => {
                    old(self).pos() + nbits <= 8 * old(self).data_spec().len()
                        && final(self).pos() == old(self).pos() + nbits
                        && val as nat == wbits(bytes_bits(old(self).data_spec()), old(self).pos() as int, nbits as nat)
                }
                Err(_) => old(self).pos() + nbits > 8 * old(self).data_spec().len(),
            },
    {
        if nbits <= 56 {
            self.read_bits_le56(nbits)
        } else {
            let ghost p0 = self.pos();
            let lo = self.read_bits_le56(32)?;
            let hi = self.read_bits_le56(nbits - 32)?;
            proof {
                let bb = bytes_bits(self.data@);
                lemma_bytes_bits(self.data@);
                lemma_wbits_bound(bb, p0 as int, 32);
                lemma_wbits_bound(bb, (p0 + 32) as int, (nbits - 32) as nat);
                lemma_u64_or_shift(lo, hi, 32, (nbits - 32) as u32);
                lemma_wbits_split(bb, p0 as int, 32, (nbits - 32) as nat);
            }
            Ok(lo | (hi << 32))
        }
    }

    #[inline]
    pub fn read_bit(&mut self) -> (res: Result<bool, LpcodecError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).data_spec() == old(self).data_spec(),
            match res {
                Ok(b) => {
                    old(self).pos() + 1 <= 8 * old(self).data_spec().len()
                        && final(self).pos() == old(self).pos() + 1
                        && (if b { 1nat } else { 0nat }) == bytes_bits(old(self).data_spec())[old(self).pos() as int]
                }
                Err(_) => old(self).pos() + 1 > 8 * old(self).data_spec().len(),
            },
    {
        let v = self.read_bits(1)?;
        proof {
            let bb = bytes_bits(self.data@);
            lemma_bytes_bits(self.data@);
            let p = old(self).pos() as int;
            assert(wbits(bb, p + 1, 0) == 0);
            assert(wbits(bb, p, 1) == bb[p] + 2 * wbits(bb, p + 1, 0));
            assert(bb[p] < 2);
        }
        Ok(v != 0)
    }

    /// Read a truncated unary prefix of at most `max_ones` consecutive 1-bits.
    ///
    /// If fewer than `max_ones` ones are present, consumes the terminating `0` bit.
    /// If `max_ones` ones are read, stops without consuming a trailing `0` bit.
    #[inline]
    pub fn read_unary_ones_capped(&mut self, max_ones: u32) -> (res: Result<u32, LpcodecError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).data_spec() == old(self).data_spec(),
            match read_unary_spec(bytes_bits(old(self).data_spec()), old(self).pos() as int, max_ones) {
                Some((u, end)) => {
                    res == Ok(u)
                        && end >= old(self).pos() as int
                        && final(self).pos() as int == end
                        && u <= max_ones
                }
                None => res.is_err(),
            },
    {
        let mut ones: u32 = 0;
        let ghost p0: int = self.pos() as int;
        let ghost bb = bytes_bits(self.data@);
        proof {
            lemma_bytes_bits(self.data@);
        }
        while ones < max_ones
            invariant
                self.wf(),
                self.data_spec() == old(self).data_spec(),
                bb == bytes_bits(self.data@),
                bb.len() == 8 * self.data@.len(),
                is_bits(bb),
                p0 == old(self).pos() as int,
                ones <= max_ones,
                self.pos() == (p0 + ones) as nat,
                match read_unary_spec(bb, p0, max_ones) {
                    Some((u, end)) => {
                        u >= ones && read_unary_spec(bb, p0 + ones, (max_ones - ones) as u32)
                            == Some(((u - ones) as u32, end))
                    }
                    None => read_unary_spec(bb, p0 + ones, (max_ones - ones) as u32).is_none(),
                },
            decreases max_ones - ones,
        {
            if self.nacc == 0 {
                self.refill();
                if self.nacc == 0 {
                    proof {
                        assert(self.pos() == 8 * self.data@.len());
                        assert(p0 + ones >= bb.len());
                    }
                    return Err(LpcodecError::TruncatedInput);
                }
            }
            let rem_cap: u32 = max_ones - ones;
            let avail: u32 = self.nacc;
            let run: u32 = u64_trailing_ones(self.acc);
            let ghost cur_p: int = p0 + ones;
            if run < avail && run < rem_cap {
                let consume: u32 = run + 1;
                proof {
                    assert forall|j: int| cur_p <= j < cur_p + run implies bb[j] == 1 by {
                        let k: u32 = (j - cur_p) as u32;
                        lemma_wbits_bit_at(bb, cur_p, avail as nat, k);
                        assert(((self.acc >> k) & 1u64) == 1u64);
                    };
                    lemma_wbits_bit_at(bb, cur_p, avail as nat, run);
                    assert(bb[cur_p + run] == 0);
                    lemma_read_unary_skip_ones(bb, cur_p, rem_cap, run);
                    assert(read_unary_spec(bb, cur_p + run, (rem_cap - run) as u32)
                        == Some((0u32, cur_p + run + 1)));
                    lemma_shr_acc_wbits(self.acc, bb, cur_p, consume, avail);
                }
                self.acc >>= consume;
                self.nacc -= consume;
                self.bits_read += consume as usize;
                return Ok(ones + run);
            }
            let step: u32 = if avail < rem_cap { avail } else { rem_cap };
            proof {
                assert(step >= 1 && step <= run && step <= avail && step <= rem_cap);
                assert forall|j: int| cur_p <= j < cur_p + step implies bb[j] == 1 by {
                    let k: u32 = (j - cur_p) as u32;
                    lemma_wbits_bit_at(bb, cur_p, avail as nat, k);
                    assert(((self.acc >> k) & 1u64) == 1u64);
                };
                lemma_read_unary_skip_ones(bb, cur_p, rem_cap, step);
                lemma_shr_acc_wbits(self.acc, bb, cur_p, step, avail);
            }
            self.acc >>= step;
            self.nacc -= step;
            self.bits_read += step as usize;
            ones += step;
        }
        Ok(ones)
    }

    /// Align to the next byte boundary (requiring 0..7 zero padding bits) and return `len` bytes.
    pub fn read_aligned_bytes(&mut self, len: usize) -> (res: Result<&'a [u8], LpcodecError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).data_spec() == old(self).data_spec(),
            match res {
                Ok(slice) => {
                    let start: nat = (old(self).pos() + 7) / 8;
                    align_zero_padded_spec(bytes_bits(old(self).data_spec()), old(self).pos() as int)
                        && start + len <= old(self).data_spec().len()
                        && slice@ =~= old(self).data_spec().subrange(start as int, (start + len) as int)
                        && final(self).pos() == 8 * (start + len)
                }
                Err(_) => {
                    let start: nat = (old(self).pos() + 7) / 8;
                    !align_zero_padded_spec(bytes_bits(old(self).data_spec()), old(self).pos() as int)
                        || start + len > old(self).data_spec().len()
                }
            },
    {
        let start = self.align_to_byte_offset()?;
        let end = match start.checked_add(len) {
            Some(e) => e,
            None => return Err(LpcodecError::TruncatedInput),
        };
        if end > self.data.len() {
            return Err(LpcodecError::TruncatedInput);
        }
        self.byte_pos = end;
        self.acc = 0;
        self.nacc = 0;
        self.bits_read = end * 8;
        Ok(&self.data[start..end])
    }

    /// Align to the next byte boundary, rejecting any non-zero `0..7` padding bits, and return the byte offset.
    pub fn align_to_byte_offset(&mut self) -> (res: Result<usize, LpcodecError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).data_spec() == old(self).data_spec(),
            match res {
                Ok(off) => {
                    align_zero_padded_spec(bytes_bits(old(self).data_spec()), old(self).pos() as int)
                        && off as nat == (old(self).pos() + 7) / 8
                        && off <= old(self).data_spec().len()
                        && final(self).pos() == 8 * off
                }
                Err(_) => !align_zero_padded_spec(bytes_bits(old(self).data_spec()), old(self).pos() as int),
            },
    {
        let ghost bb = bytes_bits(self.data@);
        proof { lemma_bytes_bits(self.data@); }
        let rem_u: usize = self.bits_read % 8;
        if rem_u != 0 {
            let pad_u: usize = 8 - rem_u;
            let pad: u32 = pad_u as u32;
            proof {
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(self.bits_read as int, 8);
                let br = self.bits_read as int;
                let dlen = self.data@.len() as int;
                let q = br / 8;
                assert(br <= 8 * dlen);
                assert(1 <= rem_u <= 7 && br == 8 * q + (rem_u as int));
                assert(q < dlen && 8 * (q + 1) <= 8 * dlen && br + (pad as int) == 8 * (q + 1)) by (nonlinear_arith)
                    requires br == 8 * q + (rem_u as int), 1 <= rem_u <= 7, pad as int == 8 - (rem_u as int), br <= 8 * dlen;
            }
            let pad_bits = self.read_bits(pad)?;
            if pad_bits != 0 {
                return Err(LpcodecError::InvalidHeader("non-zero alignment padding bits"));
            }
        }
        let off: usize = self.bits_read / 8;
        self.byte_pos = off;
        self.acc = 0;
        self.nacc = 0;
        Ok(off)
    }

    /// Require zero-padded alignment to the final byte AND zero trailing bytes (`off == data.len()`).
    pub fn finish_exact(&mut self) -> (res: Result<(), LpcodecError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).data_spec() == old(self).data_spec(),
            res.is_ok() <==> finish_exact_spec(bytes_bits(old(self).data_spec()), old(self).pos() as int),
    {
        let ghost bb = bytes_bits(self.data@);
        proof { lemma_bytes_bits(self.data@); }
        let off = self.align_to_byte_offset()?;
        if off != self.data.len() {
            return Err(LpcodecError::InvalidHeader("trailing bytes in bitstream"));
        }
        Ok(())
    }
}

} // verus!
