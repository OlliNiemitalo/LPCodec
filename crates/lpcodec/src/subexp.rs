use crate::bitstream::{BitReader, BitWriter, u64_trailing_ones};
#[cfg(verus_only)]
use crate::bitstream::{
    bits_of, bytes_bits, is_bits, lemma_bits_of, lemma_bits_of_ones, lemma_bits_of_split,
    lemma_bytes_bits, lemma_pow2_eq_u64_shift, lemma_read_unary_prefix, lemma_read_unary_skip_ones,
    lemma_wbits_bit_at, lemma_wbits_bound, lemma_wbits_divmod, lemma_wbits_prefix,
    lemma_wbits_subrange, lemma_wbits_suffix, ones_seq, read_unary_spec, wbits,
};
use crate::error::LpcodecError;
#[cfg(verus_only)]
use vstd::arithmetic::div_mod::*;
#[cfg(verus_only)]
use vstd::arithmetic::power2::*;
#[cfg(verus_only)]
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// Pure bitvector specification of sign-extending the low `width` (1..=64) bits of `raw`.
pub open spec fn sign_extend_spec(raw: u64, width: u32) -> i64 {
    if width == 64 {
        raw as i64
    } else {
        let shift: u32 = (64 - width) as u32;
        ((raw << shift) as i64) >> shift
    }
}

/// Predicate: `x` is a canonical sign-extended `width`-bit signed integer (`1 <= width <= 64`).
pub open spec fn in_signed_width(x: i64, width: u32) -> bool {
    1 <= width <= 64 && sign_extend_spec(x as u64, width) == x
}

pub open spec fn wrap_add_spec(a: i64, b: i64, width: u32) -> i64 {
    sign_extend_spec(add(a as u64, b as u64), width)
}

pub open spec fn wrap_sub_spec(a: i64, b: i64, width: u32) -> i64 {
    sign_extend_spec(sub(a as u64, b as u64), width)
}

proof fn lemma_wrapping_add_eq_bv(x: u64, y: u64)
    ensures
        (if x + y >= 0x1_0000_0000_0000_0000 { (x + y - 0x1_0000_0000_0000_0000) as u64 } else { (x + y) as u64 }) == add(x, y),
{
    assert(
        (if x + y >= 0x1_0000_0000_0000_0000 { (x + y - 0x1_0000_0000_0000_0000) as u64 } else { (x + y) as u64 }) == add(x, y)
    ) by (bit_vector);
}

proof fn lemma_wrapping_sub_eq_bv(x: u64, y: u64)
    ensures
        (if x >= y { (x - y) as u64 } else { (x - y + 0x1_0000_0000_0000_0000) as u64 }) == sub(x, y),
{
    assert(
        (if x >= y { (x - y) as u64 } else { (x - y + 0x1_0000_0000_0000_0000) as u64 }) == sub(x, y)
    ) by (bit_vector);
}

/// Group inverse property of width-bit wrapping arithmetic (`by (bit_vector)`):
/// for every canonical `width`-bit signed `sample` and arbitrary `pred`,
/// `wrap_add(pred, wrap_sub(sample, pred, width), width) == sample`.
pub proof fn lemma_wrap_add_sub_inverse(sample: i64, pred: i64, width: u32)
    requires
        in_signed_width(sample, width),
    ensures
        wrap_add_spec(pred, wrap_sub_spec(sample, pred, width), width) == sample,
        wrap_add_spec(wrap_sub_spec(sample, pred, width), pred, width) == sample,
{
    if width == 64 {
        assert(
            (add(pred as u64, (sub(sample as u64, pred as u64) as i64) as u64) as i64) == sample
            && (add((sub(sample as u64, pred as u64) as i64) as u64, pred as u64) as i64) == sample
        ) by (bit_vector);
    } else {
        let shift: u32 = (64 - width) as u32;
        assert(1 <= shift <= 63);
        let diff: i64 = wrap_sub_spec(sample, pred, width);
        assert(diff == (((sub(sample as u64, pred as u64) << shift) as i64) >> shift));
        assert(
            ((((sample as u64) << shift) as i64) >> shift) == sample
            ==> (
                ((add(pred as u64, ((((sub(sample as u64, pred as u64) << shift) as i64) >> shift) as u64)) << shift) as i64) >> shift == sample
                && ((add(((((sub(sample as u64, pred as u64) << shift) as i64) >> shift) as u64), pred as u64) << shift) as i64) >> shift == sample
            )
        ) by (bit_vector)
            requires 1 <= shift <= 63;
    }
}

/// Sign-extend the low `width` (1..=64) bits of `raw` to `i64`.
#[inline]
pub fn sign_extend(raw: u64, width: u32) -> (res: i64)
    requires
        1 <= width <= 64,
    ensures
        res == sign_extend_spec(raw, width),
        in_signed_width(res, width),
{
    let shift = 64 - width;
    #[cfg_attr(verus_only, verifier::truncate)]
    let shifted = (raw << shift) as i64;
    let res = shifted >> shift;
    proof {
        assert(((((res as u64) << shift) as i64) >> shift) == res) by (bit_vector)
            requires shift <= 63, res == (((raw << shift) as i64) >> shift);
        if width == 64 {
            assert(res == raw as i64) by (bit_vector)
                requires shift == 0, res == (((raw << shift) as i64) >> shift);
            assert((res as u64) as i64 == res) by (bit_vector);
        }
    }
    res
}

/// Wrapping addition in `width`-bit signed two's complement, sign-extended to `i64`.
#[inline]
pub fn wrap_add(a: i64, b: i64, width: u32) -> (res: i64)
    requires
        1 <= width <= 64,
    ensures
        res == wrap_add_spec(a, b, width),
        in_signed_width(res, width),
{
    #[cfg_attr(verus_only, verifier::truncate)]
    let au = a as u64;
    #[cfg_attr(verus_only, verifier::truncate)]
    let bu = b as u64;
    let sum = au.wrapping_add(bu);
    proof {
        lemma_wrapping_add_eq_bv(au, bu);
    }
    sign_extend(sum, width)
}

/// Wrapping subtraction in `width`-bit signed two's complement, sign-extended to `i64`.
#[inline]
pub fn wrap_sub(a: i64, b: i64, width: u32) -> (res: i64)
    requires
        1 <= width <= 64,
    ensures
        res == wrap_sub_spec(a, b, width),
        in_signed_width(res, width),
{
    #[cfg_attr(verus_only, verifier::truncate)]
    let au = a as u64;
    #[cfg_attr(verus_only, verifier::truncate)]
    let bu = b as u64;
    let diff = au.wrapping_sub(bu);
    proof {
        lemma_wrapping_sub_eq_bv(au, bu);
    }
    sign_extend(diff, width)
}

/// Pure spec of unsigned bit depth: smallest `d in 0..=64` with `n < 2^d`.
pub open spec fn unsigned_bit_depth_spec(n: u64) -> u32
    decreases n,
{
    if n == 0 {
        0
    } else {
        (1 + unsigned_bit_depth_spec((n / 2) as u64)) as u32
    }
}

pub proof fn lemma_unsigned_bit_depth_bounds(n: u64)
    ensures
        unsigned_bit_depth_spec(n) <= 64,
        n == 0 <==> unsigned_bit_depth_spec(n) == 0,
        n > 0 ==> (pow2((unsigned_bit_depth_spec(n) - 1) as nat) <= n as nat
            && (n as nat) < pow2(unsigned_bit_depth_spec(n) as nat)),
    decreases n,
{
    if n == 0 {
        lemma2_to64();
    } else {
        let half: u64 = (n / 2) as u64;
        lemma_unsigned_bit_depth_bounds(half);
        let d_half = unsigned_bit_depth_spec(half);
        if half == 0 {
            assert(n == 1);
            assert(d_half == 0);
            lemma2_to64();
        } else {
            assert(d_half <= 63) by {
                if d_half == 64 {
                    lemma2_to64();
                    lemma_pow2_unfold(64);
                    assert(pow2(63) <= half as nat);
                    assert(2 * (half as nat) <= n as nat);
                    assert((n as nat) < pow2(64));
                    assert(pow2(64) == 2 * pow2(63));
                    assert(false);
                }
            }
            lemma_pow2_unfold(d_half as nat);
            lemma_pow2_unfold((d_half + 1) as nat);
        }
    }
}

#[inline]
fn u64_leading_zeros(n: u64) -> (lz: u32)
    ensures
        n == 0 ==> lz == 64,
        n > 0 ==> (
            lz < 64
            && (1u64 << ((63 - lz) as u32)) <= n
            && (lz == 0 || n < (1u64 << ((64 - lz) as u32)))
        ),
{
    let lz = n.leading_zeros();
    proof {
        vstd::std_specs::bits::axiom_u64_leading_zeros(n);
        if n > 0 {
            assert(lz < 64u32
                && ((n >> sub(63u64, lz as u64)) & 1u64) != 0u64
                && (n >> sub(64u64, lz as u64)) == 0u64
                ==> (1u64 << sub(63u32, lz)) <= n
                    && (lz == 0u32 || n < (1u64 << sub(64u32, lz))))
                by (bit_vector);
        }
    }
    lz
}

/// Bit depth of unsigned `n`: `0` for `n == 0`, else `64 - n.leading_zeros()` (in `1..=64`).
#[inline]
pub fn unsigned_bit_depth(n: u64) -> (d: u32)
    ensures
        d == unsigned_bit_depth_spec(n),
        d <= 64,
        n == 0 <==> d == 0,
        n > 0 ==> (pow2((d - 1) as nat) <= n as nat && (n as nat) < pow2(d as nat)),
{
    if n == 0 {
        proof { lemma_unsigned_bit_depth_bounds(0); }
        0
    } else {
        let lz = u64_leading_zeros(n);
        let d = 64 - lz;
        proof {
            lemma_unsigned_bit_depth_bounds(n);
            let ds = unsigned_bit_depth_spec(n);
            lemma_pow2_eq_u64_shift((d - 1) as u32);
            assert(pow2((d - 1) as nat) <= n as nat);
            if d < 64 {
                lemma_pow2_eq_u64_shift(d);
                assert((n as nat) < pow2(d as nat));
            } else {
                lemma2_to64();
                assert((n as nat) < pow2(64));
            }
            // Uniqueness of `d` satisfying `pow2(d - 1) <= n < pow2(d)`:
            if d < ds {
                if d < ds - 1 {
                    lemma_pow2_strictly_increases(d as nat, (ds - 1) as nat);
                }
                assert(false);
            }
            if ds < d {
                if ds < d - 1 {
                    lemma_pow2_strictly_increases(ds as nat, (d - 1) as nat);
                }
                assert(false);
            }
            assert(d == ds);
        }
        d
    }
}

/// Pure spec of `signed_bit_depth`:
/// `0 -> 0`, `-1 -> 1`, else `1 + unsigned_bit_depth((x ^ (x >> 63)) as u64)` (in `2..=64`).
pub open spec fn signed_bit_depth_spec(x: i64) -> u32 {
    if x == 0 {
        0
    } else if x == -1 {
        1
    } else {
        let folded: u64 = (x ^ (x >> 63i64)) as u64;
        (1 + unsigned_bit_depth_spec(folded)) as u32
    }
}

/// Key two's-complement bitvector theorem:
/// 1. For `x` with `d = signed_bit_depth_spec(x)`: `d <= 64`, `in_signed_width(x, w) ==> d <= w`.
/// 2. If `d <= k` (with `1 <= k <= 64`): `sign_extend(x as u64 & mask(k), k) == x`.
/// 3. If `2 <= d <= 64`: dropping bit `d - 1` and restoring `sign_bit = ((suffix >> (d - 2)) & 1) ^ 1`
///    reconstructs `x` identically!
pub proof fn lemma_signed_bit_depth_props(x: i64, width: u32)
    requires
        in_signed_width(x, width),
    ensures
        signed_bit_depth_spec(x) <= width,
{
    let d = signed_bit_depth_spec(x);
    if x == 0 {
    } else if x == -1 {
    } else {
        let folded: u64 = (x ^ (x >> 63i64)) as u64;
        assert(folded > 0) by (bit_vector) requires x != 0 && x != -1, folded == ((x ^ (x >> 63i64)) as u64);
        lemma_unsigned_bit_depth_bounds(folded);
        if width < 64 {
            let shift: u32 = (64 - width) as u32;
            let w1: u32 = (width - 1) as u32;
            lemma_pow2_eq_u64_shift(w1);
            assert(
                ((((x as u64) << shift) as i64) >> shift) == x
                ==> (((x ^ (x >> 63i64)) as u64) < (1u64 << w1))
            ) by (bit_vector)
                requires 1 <= width < 64, shift == (64 - width) as u32, w1 == (width - 1) as u32;
            let df = unsigned_bit_depth_spec(folded);
            if df > w1 {
                lemma_pow2_strictly_increases(w1 as nat, (df - 1) as nat);
                assert(false);
            }
        } else {
            assert(((x ^ (x >> 63i64)) as u64) < (1u64 << 63u32)) by (bit_vector);
            lemma_pow2_eq_u64_shift(63);
            if unsigned_bit_depth_spec(folded) == 64 {
                assert(false);
            }
        }
    }
}

pub proof fn lemma_signed_subexp_base_reconstruct(x: i64, k: u32)
    requires
        1 <= k <= 64,
        signed_bit_depth_spec(x) <= k,
    ensures
        k < 64 ==> sign_extend_spec(((x as u64) as nat % pow2(k as nat)) as u64, k) == x,
        k == 64 ==> sign_extend_spec(x as u64, 64) == x,
{
    if k == 64 {
        assert(((x as u64) as i64) == x) by (bit_vector);
    } else if x == 0 {
        lemma_pow2_pos(k as nat);
        assert(0nat % pow2(k as nat) == 0nat);
        let shift: u32 = (64 - k) as u32;
        assert((((0u64 << shift) as i64) >> shift) == 0i64) by (bit_vector) requires 1 <= shift <= 63;
    } else if x == -1 {
        lemma_pow2_eq_u64_shift(k);
        lemma_pow2_pos(k as nat);
        lemma_u64_low_bits_mask_is_mod((-1i64) as u64, k as nat);
        let mask: u64 = ((1u64 << k) - 1) as u64;
        assert(low_bits_mask(k as nat) == (pow2(k as nat) - 1) as nat);
        let shift: u32 = (64 - k) as u32;
        assert((((-1i64 as u64 & mask) << shift) as i64) >> shift == -1i64) by (bit_vector)
            requires 1 <= k <= 63, shift == (64 - k) as u32, mask == ((1u64 << k) - 1) as u64;
    } else {
        let folded: u64 = (x ^ (x >> 63i64)) as u64;
        assert(folded > 0) by (bit_vector) requires x != 0 && x != -1, folded == ((x ^ (x >> 63i64)) as u64);
        lemma_unsigned_bit_depth_bounds(folded);
        let df = unsigned_bit_depth_spec(folded);
        let k1: u32 = (k - 1) as u32;
        assert(df <= k1);
        if df < k1 {
            lemma_pow2_strictly_increases(df as nat, k1 as nat);
        }
        lemma_pow2_eq_u64_shift(k1);
        lemma_pow2_eq_u64_shift(k);
        lemma_pow2_pos(k as nat);
        lemma_u64_low_bits_mask_is_mod(x as u64, k as nat);
        assert(low_bits_mask(k as nat) == (pow2(k as nat) - 1) as nat);
        let mask: u64 = ((1u64 << k) - 1) as u64;
        let shift: u32 = (64 - k) as u32;
        assert(
            folded < (1u64 << k1)
            ==> ((((x as u64 & mask) << shift) as i64) >> shift) == x
        ) by (bit_vector)
            requires 1 <= k <= 63, k1 == (k - 1) as u32, shift == (64 - k) as u32,
                     mask == ((1u64 << k) - 1) as u64, folded == ((x ^ (x >> 63i64)) as u64);
    }
}

pub proof fn lemma_signed_subexp_high_reconstruct(x: i64, d: u32)
    requires
        2 <= d <= 64,
        signed_bit_depth_spec(x) == d,
    ensures
        ({
            let suffix: u64 = ((x as u64) as nat % pow2((d - 1) as nat)) as u64;
            let sign_bit: u64 = ((suffix >> ((d - 2) as u32)) & 1u64) ^ 1u64;
            let full: u64 = suffix | (sign_bit << ((d - 1) as u32));
            sign_extend_spec(full, d) == x
        }),
{
    let folded: u64 = (x ^ (x >> 63i64)) as u64;
    assert(x != 0 && x != -1);
    assert(folded > 0) by (bit_vector) requires x != 0 && x != -1, folded == ((x ^ (x >> 63i64)) as u64);
    lemma_unsigned_bit_depth_bounds(folded);
    let d1: u32 = (d - 1) as u32;
    let d2: u32 = (d - 2) as u32;
    assert(unsigned_bit_depth_spec(folded) == d1);
    lemma_pow2_eq_u64_shift(d2);
    lemma_pow2_eq_u64_shift(d1);
    lemma_pow2_pos(d1 as nat);
    lemma_u64_low_bits_mask_is_mod(x as u64, d1 as nat);
    assert(low_bits_mask(d1 as nat) == (pow2(d1 as nat) - 1) as nat);
    let mask: u64 = ((1u64 << d1) - 1) as u64;
    let suffix: u64 = (x as u64) & mask;
    assert(suffix as nat == (x as u64) as nat % pow2(d1 as nat));
    if d == 64 {
        assert(
            ((1u64 << 62u32) <= folded && folded < (1u64 << 63u32))
            ==> ((suffix | ((((suffix >> 62u32) & 1u64) ^ 1u64) << 63u32)) as i64) == x
        ) by (bit_vector)
            requires folded == ((x ^ (x >> 63i64)) as u64),
                     mask == ((1u64 << 63u32) - 1) as u64,
                     suffix == ((x as u64) & mask);
    } else {
        let shift: u32 = (64 - d) as u32;
        assert(
            ((1u64 << d2) <= folded && folded < (1u64 << d1))
            ==> ((((suffix | ((((suffix >> d2) & 1u64) ^ 1u64) << d1)) << shift) as i64) >> shift) == x
        ) by (bit_vector)
            requires 2 <= d <= 63, d1 == (d - 1) as u32, d2 == (d - 2) as u32, shift == (64 - d) as u32,
                     folded == ((x ^ (x >> 63i64)) as u64),
                     mask == ((1u64 << d1) - 1) as u64,
                     suffix == ((x as u64) & mask);
    }
}

/// Minimum signed two's-complement bit depth `d` in `0..=64` for a sign-extended `i64`:
/// - `0` => `0`
/// - `-1` => `1`
/// - `x` in `[-2^(d-1), 2^(d-1) - 1]` for `d >= 2`.
#[inline]
pub fn signed_bit_depth(x: i64) -> (d: u32)
    ensures
        d == signed_bit_depth_spec(x),
        d <= 64,
{
    // The top bit of zigzag(x) selects the signed depth bucket. Force bit zero
    // on so even targets without LZCNT can use a nonzero bit scan.
    let z = zigzag_encode(x) | 1;
    let d = unsigned_bit_depth(z);
    proof {
        assert(z != 0 && z / 2 == (x ^ (x >> 63i64)) as u64
            && ((x == 0 || x == -1) ==> z == 1)) by (bit_vector)
            requires z == ((((x << 1i64) ^ (x >> 63i64)) as u64) | 1u64);
        reveal_with_fuel(unsigned_bit_depth_spec, 2);
    }
    d - (x == 0) as u32
}

/// Codeword length in bits for a signed `width`-bit value with bit depth `d` and parameter `k`.
#[inline]
pub fn signed_subexp_len(d: u32, k: u32, width: u32) -> (len: u32)
    requires
        1 <= width <= 64,
        k < width,
        d <= width,
    ensures
        len <= 2 * width,
{
    if d <= k {
        k + 1
    } else if d == width {
        2 * width - k - 1
    } else {
        2 * d - k
    }
}

/// Pure bit-sequence specification of `write_signed_subexp(value, k, width)`.
pub open spec fn signed_subexp_bits(value: i64, k: u32, width: u32) -> Seq<nat> {
    let d_raw = signed_bit_depth_spec(value);
    let d: u32 = if d_raw <= width { d_raw } else { width };
    if d <= k {
        seq![0nat] + bits_of((value as u64) as nat, k as nat)
    } else if d == width {
        ones_seq((width - k) as nat) + bits_of((value as u64) as nat, (width - 1) as nat)
    } else {
        ones_seq((d - k) as nat) + seq![0nat] + bits_of((value as u64) as nat, (d - 1) as nat)
    }
}

#[inline]
fn low_mask_u64(n: u32) -> (m: u64)
    requires
        n < 64,
    ensures
        m == sub(1u64 << n, 1u64),
        m as nat == low_bits_mask(n as nat),
        (m as nat) + 1 == pow2(n as nat),
{
    proof {
        lemma_pow2_eq_u64_shift(n);
        lemma_pow2_pos(n as nat);
        assert((1u64 << n) >= 1u64 && sub(1u64 << n, 1u64) == ((1u64 << n) - 1) as u64)
            by (bit_vector)
            requires n < 64u32;
    }
    (1u64 << n) - 1
}

proof fn lemma_bits_of_mod_eq(a: nat, b: nat, n: nat)
    requires
        a % pow2(n) == b % pow2(n),
    ensures
        bits_of(a, n) =~= bits_of(b, n),
{
    let ba = bits_of(a, n);
    let bb = bits_of(b, n);
    lemma_bits_of(a, n);
    lemma_bits_of(b, n);
    crate::bitstream::lemma_bits_of_ext(ba, 0, n);
    crate::bitstream::lemma_bits_of_ext(bb, 0, n);
    assert(ba.subrange(0, n as int) =~= ba);
    assert(bb.subrange(0, n as int) =~= bb);
}

/// Proof helper: packing `u` ones + `0` + low `n` bits of `v` into a single `u64` codeword.
proof fn lemma_pack_ones_zero_suffix(u: u32, v: u64, n: u32, cw: u64)
    requires
        u + 1 + n <= 64,
        cw == (if u == 0 {
            v << 1u32
        } else if u + 1 == 64 {
            sub(1u64 << u, 1u64)
        } else {
            sub(1u64 << u, 1u64) | (v << ((u + 1) as u32))
        }),
    ensures
        bits_of(cw as nat, (u + 1 + n) as nat)
            =~= ones_seq(u as nat) + seq![0nat] + bits_of(v as nat, n as nat),
{
    lemma2_to64();
    let u1: u32 = (u + 1) as u32;
    let ones: u64 = sub(1u64 << u, 1u64);
    lemma_pow2_eq_u64_shift(u);
    lemma_pow2_pos(u as nat);
    assert(ones as nat == pow2(u as nat) - 1) by {
        assert((1u64 << u) >= 1u64 && (sub(1u64 << u, 1u64) as u128) + 1u128 == (1u64 << u) as u128)
            by (bit_vector)
            requires u < 64u32;
    };
    if u1 == 64 {
        assert(u == 63 && n == 0);
        assert(cw == ones);
        lemma_bits_of_split(cw as nat, 63, 1);
        lemma_bits_of_ones(63);
        assert((cw as nat) / pow2(63) == 0nat) by (nonlinear_arith)
            requires cw as nat == pow2(63) - 1, pow2(63) > 0;
        assert(bits_of(0nat, 1) =~= seq![0nat] + bits_of(0nat, 0));
        assert(bits_of(0nat, 1) =~= seq![0nat]);
    } else {
        lemma_pow2_eq_u64_shift(u1);
        lemma_pow2_pos(u1 as nat);
        let m_u1: u64 = sub(1u64 << u1, 1u64);
        assert(m_u1 as nat == pow2(u1 as nat) - 1) by {
            assert((1u64 << u1) >= 1u64 && (sub(1u64 << u1, 1u64) as u128) + 1u128 == (1u64 << u1) as u128)
                by (bit_vector)
                requires u1 < 64u32;
        };
        let rem_w: u32 = (64 - u1) as u32;
        let m_rem: u64 = sub(1u64 << rem_w, 1u64);
        lemma_pow2_eq_u64_shift(rem_w);
        lemma_pow2_pos(rem_w as nat);
        assert(m_rem as nat == pow2(rem_w as nat) - 1) by {
            assert((1u64 << rem_w) >= 1u64 && (sub(1u64 << rem_w, 1u64) as u128) + 1u128 == (1u64 << rem_w) as u128)
                by (bit_vector)
                requires rem_w < 64u32;
        };
        lemma_bits_of_split(cw as nat, u1 as nat, n as nat);
        assert((cw & m_u1) == ones && (cw >> u1) == (v & m_rem))
            by (bit_vector)
            requires
                1 <= u1 <= 63,
                u == sub(u1, 1u32),
                rem_w == sub(64u32, u1),
                ones == sub(1u64 << u, 1u64),
                m_u1 == sub(1u64 << u1, 1u64),
                m_rem == sub(1u64 << rem_w, 1u64),
                cw == (if u == 0u32 { v << 1u32 } else { ones | (v << u1) });
        lemma_u64_low_bits_mask_is_mod(cw, u1 as nat);
        assert((cw as nat) % pow2(u1 as nat) == ones as nat);
        lemma_small_mod(ones as nat, pow2(u1 as nat));
        lemma_bits_of_mod_eq(cw as nat, ones as nat, u1 as nat);
        lemma_bits_of_split(ones as nat, u as nat, 1);
        lemma_bits_of_ones(u as nat);
        assert((ones as nat) / pow2(u as nat) == 0nat) by (nonlinear_arith)
            requires ones as nat == pow2(u as nat) - 1, pow2(u as nat) > 0;
        assert(bits_of(0nat, 1) =~= seq![0nat] + bits_of(0nat, 0));
        assert(bits_of(0nat, 1) =~= seq![0nat]);
        assert(bits_of(cw as nat, u1 as nat) =~= ones_seq(u as nat) + seq![0nat]);

        lemma_u64_shr_is_div(cw, u1 as u64);
        assert((cw >> u1) == (cw >> (u1 as u64))) by (bit_vector) requires 1 <= u1 <= 63;
        let hi = (cw >> u1) as u64;
        assert((cw as nat) / pow2(u1 as nat) == hi as nat);
        if n > 0 {
            lemma_u64_low_bits_mask_is_mod(v, rem_w as nat);
            assert(hi as nat == (v as nat) % pow2(rem_w as nat));
            lemma_pow2_adds(n as nat, (rem_w - n) as nat);
            lemma_pow2_pos(n as nat);
            lemma_pow2_pos((rem_w - n) as nat);
            lemma_mod_mod((v as int), pow2(n as nat) as int, pow2((rem_w - n) as nat) as int);
            lemma_bits_of_mod_eq(hi as nat, v as nat, n as nat);
        }
    }
}

/// Proof helper: packing `u` ones + low `n` bits of `v` into a single `u64` codeword.
proof fn lemma_pack_ones_suffix(u: u32, v: u64, n: u32, cw: u64)
    requires
        1 <= u < 64,
        u + n <= 64,
        cw == (sub(1u64 << u, 1u64) | (v << u)),
    ensures
        bits_of(cw as nat, (u + n) as nat) =~= ones_seq(u as nat) + bits_of(v as nat, n as nat),
{
    lemma2_to64();
    let ones: u64 = sub(1u64 << u, 1u64);
    lemma_pow2_eq_u64_shift(u);
    lemma_pow2_pos(u as nat);
    assert(ones as nat == pow2(u as nat) - 1) by {
        assert((1u64 << u) >= 1u64 && (sub(1u64 << u, 1u64) as u128) + 1u128 == (1u64 << u) as u128)
            by (bit_vector)
            requires u < 64u32;
    };
    let rem_w: u32 = (64 - u) as u32;
    let m_rem: u64 = sub(1u64 << rem_w, 1u64);
    lemma_pow2_eq_u64_shift(rem_w);
    lemma_pow2_pos(rem_w as nat);
    assert(m_rem as nat == pow2(rem_w as nat) - 1) by {
        assert((1u64 << rem_w) >= 1u64 && (sub(1u64 << rem_w, 1u64) as u128) + 1u128 == (1u64 << rem_w) as u128)
            by (bit_vector)
            requires rem_w < 64u32;
    };
    lemma_bits_of_split(cw as nat, u as nat, n as nat);
    assert((cw & ones) == ones && (cw >> u) == (v & m_rem))
        by (bit_vector)
        requires
            1 <= u <= 63,
            rem_w == sub(64u32, u),
            ones == sub(1u64 << u, 1u64),
            m_rem == sub(1u64 << rem_w, 1u64),
            cw == (ones | (v << u));
    lemma_u64_low_bits_mask_is_mod(cw, u as nat);
    assert((cw as nat) % pow2(u as nat) == ones as nat);
    lemma_small_mod(ones as nat, pow2(u as nat));
    lemma_bits_of_mod_eq(cw as nat, ones as nat, u as nat);
    lemma_bits_of_ones(u as nat);

    lemma_u64_shr_is_div(cw, u as u64);
    assert((cw >> u) == (cw >> (u as u64))) by (bit_vector) requires 1 <= u <= 63;
    let hi = (cw >> u) as u64;
    assert((cw as nat) / pow2(u as nat) == hi as nat);
    if n > 0 {
        lemma_u64_low_bits_mask_is_mod(v, rem_w as nat);
        assert(hi as nat == (v as nat) % pow2(rem_w as nat));
        lemma_pow2_adds(n as nat, (rem_w - n) as nat);
        lemma_pow2_pos(n as nat);
        lemma_pow2_pos((rem_w - n) as nat);
        lemma_mod_mod((v as int), pow2(n as nat) as int, pow2((rem_w - n) as nat) as int);
        lemma_bits_of_mod_eq(hi as nat, v as nat, n as nat);
    }
}

/// Proof helper: fused unary + suffix extraction directly from `BitReader::peek_bits_avail()`.
proof fn lemma_peek_unary_and_suffix(
    bb: Seq<nat>,
    p: int,
    acc: u64,
    avail: u32,
    max_ones: u32,
    u: u32,
    n: u32,
)
    requires
        is_bits(bb),
        0 <= p,
        avail <= 63,
        p + avail <= bb.len(),
        acc as nat == wbits(bb, p, avail as nat),
        u < max_ones,
        u + 1 + n <= avail,
        forall|i: u32| #![auto] i < u ==> ((acc >> i) & 1u64) == 1u64,
        ((acc >> u) & 1u64) == 0u64,
    ensures
        read_unary_spec(bb, p, max_ones) == Some((u, p + u + 1)),
        n == 0 ==> wbits(bb, p + u + 1, 0) == 0nat,
        n > 0 ==> (((acc >> ((u + 1) as u32)) & sub(1u64 << n, 1u64)) as nat
            == wbits(bb, p + u + 1, n as nat)),
{
    assert forall|j: int| p <= j < p + u implies bb[j] == 1 by {
        let idx: u32 = (j - p) as u32;
        lemma_wbits_bit_at(bb, p, avail as nat, idx);
        assert(((acc >> idx) & 1u64) == 1u64);
    };
    lemma_wbits_bit_at(bb, p, avail as nat, u);
    assert(bb[p + u] == 0);
    lemma_read_unary_skip_ones(bb, p, max_ones, u);
    assert(read_unary_spec(bb, p + u, (max_ones - u) as u32) == Some((0u32, p + u + 1)));

    if n > 0 {
        let u1: u32 = (u + 1) as u32;
        lemma_wbits_divmod(bb, p, u1 as nat, avail as nat);
        lemma_u64_shr_is_div(acc, u1 as u64);
        assert((acc >> u1) == (acc >> (u1 as u64))) by (bit_vector) requires 1 <= u1 <= 63;
        let shifted: u64 = acc >> u1;
        assert(shifted as nat == wbits(bb, p + u1, (avail - u1) as nat));
        lemma_wbits_divmod(bb, p + u1, n as nat, (avail - u1) as nat);
        lemma_u64_low_bits_mask_is_mod(shifted, n as nat);
        lemma_pow2_eq_u64_shift(n);
        lemma_pow2_pos(n as nat);
        assert((1u64 << n) >= 1u64 && (sub(1u64 << n, 1u64) as u128) + 1u128 == (1u64 << n) as u128)
            by (bit_vector)
            requires n < 64u32;
        assert(sub(1u64 << n, 1u64) as nat == low_bits_mask(n as nat));
    }
}

/// Encode a `width`-bit signed integer using bounded signed Howard & Vitter subexponential code.
#[inline]
pub fn write_signed_subexp(writer: &mut BitWriter, value: i64, k: u32, width: u32)
    requires
        old(writer).wf(),
        1 <= width <= 64,
        k < width,
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + signed_subexp_bits(value, k, width),
{
    let d_raw = signed_bit_depth(value);
    let d = if d_raw <= width { d_raw } else { width };
    #[cfg_attr(verus_only, verifier::truncate)]
    let v_u64 = value as u64;
    if d <= k {
        let cw: u64 = v_u64 << 1;
        proof {
            lemma_pack_ones_zero_suffix(0, v_u64, k, cw);
            assert(ones_seq(0nat) + seq![0nat] + bits_of(v_u64 as nat, k as nat)
                =~= seq![0nat] + bits_of(v_u64 as nat, k as nat));
        }
        writer.write_bits(cw, k + 1);
    } else if d == width {
        let u = width - k;
        let suf = width - 1;
        if u < 64 && u + suf <= 64 {
            let cw: u64 = low_mask_u64(u) | (v_u64 << u);
            proof {
                lemma_pack_ones_suffix(u, v_u64, suf, cw);
            }
            writer.write_bits(cw, u + suf);
        } else {
            writer.write_ones(u);
            writer.write_bits(v_u64, suf);
        }
    } else {
        let u = d - k;
        let suf = d - 1;
        if u + 1 + suf <= 64 {
            let cw: u64 = if u + 1 == 64 {
                low_mask_u64(u)
            } else {
                low_mask_u64(u) | (v_u64 << (u + 1))
            };
            proof {
                lemma_pack_ones_zero_suffix(u, v_u64, suf, cw);
            }
            writer.write_bits(cw, u + 1 + suf);
        } else {
            writer.write_ones(u);
            writer.write_bit(false);
            writer.write_bits(v_u64, suf);
        }
    }
}

#[cold]
#[inline(never)]
fn read_signed_subexp_slow(
    reader: &mut BitReader<'_>,
    k: u32,
    width: u32,
) -> (res: Result<i64, LpcodecError>)
    requires
        old(reader).wf(),
        1 <= width <= 64,
        k < width,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match decode_signed_subexp_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int, k, width) {
            Some((v, end)) => res == Ok(v) && final(reader).pos() as int == end && in_signed_width(v, width),
            None => res.is_err(),
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    proof { lemma_bytes_bits(reader.data_spec()); }
    let max_ones = width - k;
    let u = reader.read_unary_ones_capped(max_ones)?;
    if u == 0 {
        if k == 0 {
            proof {
                if width < 64 {
                    let shift: u32 = (64 - width) as u32;
                    assert((((0u64 << shift) as i64) >> shift) == 0i64) by (bit_vector) requires 1 <= shift <= 63;
                }
            }
            return Ok(0);
        }
        let raw = reader.read_bits(k)?;
        let v = sign_extend(raw, k);
        proof {
            lemma_in_signed_width_widen(v, k, width);
            assert(bb.len() == 8 * reader.data_spec().len());
        }
        Ok(v)
    } else {
        let d = k + u;
        if d == 1 {
            proof {
                if width == 64 {
                    assert((((-1i64) as u64) as i64) == -1i64) by (bit_vector);
                } else {
                    let shift: u32 = (64 - width) as u32;
                    assert((((-1i64 as u64) << shift) as i64) >> shift == -1i64) by (bit_vector) requires 1 <= shift <= 63;
                }
            }
            return Ok(-1);
        }
        let suffix = reader.read_bits(d - 1)?;
        let sign_bit = ((suffix >> (d - 2)) & 1) ^ 1;
        let full = suffix | (sign_bit << (d - 1));
        let v = sign_extend(full, d);
        proof {
            lemma_in_signed_width_widen(v, d, width);
            assert(bb.len() == 8 * reader.data_spec().len());
        }
        Ok(v)
    }
}

/// Decode a `width`-bit signed integer encoded with `write_signed_subexp`.
///
/// Panic-free on arbitrary untrusted bitstreams; always returns a canonical `width`-bit signed integer.
#[inline(always)]
pub fn read_signed_subexp(
    reader: &mut BitReader<'_>,
    k: u32,
    width: u32,
) -> (res: Result<i64, LpcodecError>)
    requires
        old(reader).wf(),
        1 <= width <= 64,
        k < width,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match decode_signed_subexp_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int, k, width) {
            Some((v, end)) => res == Ok(v) && final(reader).pos() as int == end && in_signed_width(v, width),
            None => res.is_err(),
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    let ghost p0 = reader.pos() as int;
    proof { lemma_bytes_bits(reader.data_spec()); }
    let max_ones = width - k;

    // Fused lazy-refill fast path (refills only when `nacc < 32` for `k < 28`, avoiding per-symbol refills).
    reader.ensure_refill_min(if k < 28 { 32 } else { k + 5 });
    let (acc, avail) = reader.peek_bits_avail();
    let u_fast = u64_trailing_ones(acc);
    if u_fast == 0 {
        if k + 1 <= avail {
            if k == 0 {
                proof {
                    lemma_peek_unary_and_suffix(bb, p0, acc, avail, max_ones, 0, 0);
                    if width < 64 {
                        let shift: u32 = (64 - width) as u32;
                        assert((((0u64 << shift) as i64) >> shift) == 0i64) by (bit_vector) requires 1 <= shift <= 63;
                    }
                }
                reader.consume_avail(1);
                return Ok(0);
            }
            let raw = (acc >> 1) & low_mask_u64(k);
            let v = sign_extend(raw, k);
            proof {
                lemma_peek_unary_and_suffix(bb, p0, acc, avail, max_ones, 0, k);
                lemma_in_signed_width_widen(v, k, width);
            }
            reader.consume_avail(k + 1);
            return Ok(v);
        }
    } else if u_fast < max_ones {
        let d = k + u_fast;
        if u_fast + d <= avail {
            if d == 1 {
                proof {
                    lemma_peek_unary_and_suffix(bb, p0, acc, avail, max_ones, 1, 0);
                    if width == 64 {
                        assert((((-1i64) as u64) as i64) == -1i64) by (bit_vector);
                    } else {
                        let shift: u32 = (64 - width) as u32;
                        assert((((-1i64 as u64) << shift) as i64) >> shift == -1i64) by (bit_vector) requires 1 <= shift <= 63;
                    }
                }
                reader.consume_avail(2);
                return Ok(-1);
            }
            let suf_bits = d - 1;
            let suffix = (acc >> (u_fast + 1)) & low_mask_u64(suf_bits);
            let sign_bit = ((suffix >> (d - 2)) & 1) ^ 1;
            let full = suffix | (sign_bit << suf_bits);
            let v = sign_extend(full, d);
            proof {
                lemma_peek_unary_and_suffix(bb, p0, acc, avail, max_ones, u_fast, suf_bits);
                lemma_in_signed_width_widen(v, d, width);
            }
            reader.consume_avail(u_fast + d);
            return Ok(v);
        }
    }

    read_signed_subexp_slow(reader, k, width)
}

proof fn lemma_in_signed_width_widen(v: i64, w1: u32, w2: u32)
    requires
        in_signed_width(v, w1),
        w1 <= w2 <= 64,
    ensures
        in_signed_width(v, w2),
{
    if w2 == 64 {
        assert(((v as u64) as i64) == v) by (bit_vector);
    } else if w1 < w2 {
        let s1: u32 = (64 - w1) as u32;
        let s2: u32 = (64 - w2) as u32;
        assert(
            ((((v as u64) << s1) as i64) >> s1) == v
            ==> ((((v as u64) << s2) as i64) >> s2) == v
        ) by (bit_vector)
            requires 1 <= s2 < s1 <= 63;
    }
}

/// Pure bit-sequence specification of `write_unsigned_subexp(n, k, width)`.
pub open spec fn unsigned_subexp_bits(n: u64, k: u32, width: u32) -> Seq<nat> {
    let d_raw = unsigned_bit_depth_spec(n);
    let d: u32 = if d_raw <= width { d_raw } else { width };
    if d <= k {
        seq![0nat] + bits_of(n as nat, k as nat)
    } else if d == width {
        ones_seq((width - k) as nat) + bits_of(n as nat, (width - 1) as nat)
    } else {
        ones_seq((d - k) as nat) + seq![0nat] + bits_of(n as nat, (d - 1) as nat)
    }
}

/// Encode an unsigned `width`-bit integer (0 <= n < 2^width, `1 <= width <= 64`)
/// with Howard & Vitter subexponential parameter `k` (`0 <= k < width`).
#[inline]
pub fn write_unsigned_subexp(writer: &mut BitWriter, n: u64, k: u32, width: u32)
    requires
        old(writer).wf(),
        1 <= width <= 64,
        k < width,
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + unsigned_subexp_bits(n, k, width),
{
    let d_raw = unsigned_bit_depth(n);
    let d = if d_raw <= width { d_raw } else { width };
    if d <= k {
        writer.write_bit(false);
        writer.write_bits(n, k);
    } else if d == width {
        writer.write_ones(width - k);
        writer.write_bits(n, width - 1);
    } else {
        writer.write_ones(d - k);
        writer.write_bit(false);
        writer.write_bits(n, d - 1);
    }
}

/// Decode an unsigned `width`-bit integer encoded with `write_unsigned_subexp`.
#[inline]
pub fn read_unsigned_subexp(
    reader: &mut BitReader<'_>,
    k: u32,
    width: u32,
) -> (res: Result<u64, LpcodecError>)
    requires
        old(reader).wf(),
        1 <= width <= 64,
        k < width,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match decode_unsigned_subexp_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int, k, width) {
            Some((v, end)) => res == Ok(v) && final(reader).pos() as int == end && (v as nat) < pow2(width as nat),
            None => res.is_err(),
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    proof { lemma_bytes_bits(reader.data_spec()); }
    let max_ones = width - k;
    let u = reader.read_unary_ones_capped(max_ones)?;
    if u == 0 {
        let val = reader.read_bits(k)?;
        proof {
            assert(bb.len() == 8 * reader.data_spec().len());
            lemma_wbits_bound(bb, (reader.pos() - k) as int, k as nat);
            lemma_pow2_strictly_increases(k as nat, width as nat);
        }
        Ok(val)
    } else {
        let d = k + u;
        let low = reader.read_bits(d - 1)?;
        let bit: u64 = 1u64 << (d - 1);
        let res = bit | low;
        proof {
            assert(bb.len() == 8 * reader.data_spec().len());
            lemma_wbits_bound(bb, (reader.pos() - (d - 1)) as int, (d - 1) as nat);
            lemma_pow2_eq_u64_shift((d - 1) as u32);
            let d1 = (d - 1) as u32;
            let p: u64 = 1u64 << d1;
            assert((low < p) ==> ((p | low) as u128 == (p as u128) + (low as u128))) by (bit_vector)
                requires d1 < 64, p == (1u64 << d1);
            lemma_pow2_unfold(d as nat);
            if d < width {
                lemma_pow2_strictly_increases(d as nat, width as nat);
            }
        }
        Ok(res)
    }
}

/// Number of bits required to code `k` in `k_min..width` as fixed-width unsigned integer.
pub open spec fn k_header_bits_spec(width: u32, k_min: u32) -> u32 {
    if width <= k_min + 1 {
        0u32
    } else {
        unsigned_bit_depth_spec((width - k_min - 1) as u64)
    }
}

#[inline]
pub fn k_header_bits(width: u32, k_min: u32) -> (bits: u32)
    ensures
        bits == k_header_bits_spec(width, k_min),
        bits <= 32,
        width <= 64 ==> bits <= 6,
        (1 <= width <= 64 && k_min == 0) ==> (width as nat) <= pow2(bits as nat),
{
    let range = width.saturating_sub(k_min);
    if range <= 1 {
        proof {
            lemma2_to64();
            assert(width <= k_min + 1);
            if 1 <= width <= 64 && k_min == 0 {
                assert(width == 1);
            }
        }
        0
    } else {
        let rm1: u64 = (range - 1) as u64;
        let bits = unsigned_bit_depth(rm1);
        proof {
            assert(width > k_min + 1);
            assert(rm1 == (width - k_min - 1) as u64);
            lemma2_to64();
            lemma_pow2_eq_u64_shift(32);
            assert((1u64 << 32u32) == 0x1_0000_0000u64) by (bit_vector);
            assert(rm1 < pow2(32));
            if bits > 32 {
                lemma_pow2_strictly_increases(32, (bits - 1) as nat);
            }
            if width <= 64 {
                lemma_pow2_eq_u64_shift(6);
                assert((1u64 << 6u32) == 64u64) by (bit_vector);
                assert(rm1 < pow2(6));
                if bits > 6 {
                    lemma_pow2_strictly_increases(6, (bits - 1) as nat);
                }
            }
        }
        bits
    }
}

/// Unary escape cap for bounded signed Golomb-Rice coding (`LPCodec1`).
pub const RICE_ESCAPE_CAP: u32 = 16;

pub open spec fn zigzag_encode_spec(x: i64) -> u64 {
    ((x << 1i64) ^ (x >> 63i64)) as u64
}

pub open spec fn zigzag_decode_spec(z: u64) -> i64 {
    ((z >> 1u64) as i64) ^ sub(0i64, (z & 1u64) as i64)
}

/// Exact bitvector bijection theorem for zig-zag encoding (`forall x: i64, z: u64`):
/// 1. `zigzag_decode(zigzag_encode(x)) == x` and `zigzag_encode(zigzag_decode(z)) == z`.
/// 2. `in_signed_width(x, width) <==> (zigzag_encode(x) as nat) < pow2(width as nat)`.
pub proof fn lemma_zigzag_bijection(x: i64, z: u64, width: u32)
    requires
        1 <= width <= 64,
    ensures
        zigzag_decode_spec(zigzag_encode_spec(x)) == x,
        zigzag_encode_spec(zigzag_decode_spec(z)) == z,
        width < 64 ==> (in_signed_width(x, width) <==> zigzag_encode_spec(x) < (1u64 << width)),
        width < 64 ==> (z < (1u64 << width) ==> in_signed_width(zigzag_decode_spec(z), width)),
{
    assert(
        ((((((x << 1i64) ^ (x >> 63i64)) as u64) >> 1u64) as i64)
            ^ sub(0i64, (((((x << 1i64) ^ (x >> 63i64)) as u64) & 1u64) as i64))) == x
    ) by (bit_vector);
    assert(
        ((((((z >> 1u64) as i64) ^ sub(0i64, (z & 1u64) as i64)) << 1i64)
            ^ ((((z >> 1u64) as i64) ^ sub(0i64, (z & 1u64) as i64)) >> 63i64)) as u64) == z
    ) by (bit_vector);
    if width < 64 {
        let shift: u32 = (64 - width) as u32;
        assert(
            (((((x as u64) << shift) as i64) >> shift) == x)
            <==> (((x << 1i64) ^ (x >> 63i64)) as u64) < (1u64 << width)
        ) by (bit_vector)
            requires 1 <= width < 64, shift == (64 - width) as u32;
        assert(
            (z < (1u64 << width))
            ==> (((((((z >> 1u64) as i64) ^ sub(0i64, (z & 1u64) as i64)) as u64) << shift) as i64) >> shift)
                == (((z >> 1u64) as i64) ^ sub(0i64, (z & 1u64) as i64))
        ) by (bit_vector)
            requires 1 <= width < 64, shift == (64 - width) as u32;
    }
}

/// Bijective signed -> unsigned zig-zag map on `W`-bit sign-extended `i64` (`1 <= W <= 64`).
#[inline]
pub const fn zigzag_encode(x: i64) -> (z: u64)
    ensures
        z == zigzag_encode_spec(x),
{
    #[cfg_attr(verus_only, verifier::truncate)]
    let z = ((x << 1) ^ (x >> 63)) as u64;
    z
}

/// Inverse of `zigzag_encode`.
#[inline]
pub const fn zigzag_decode(z: u64) -> (x: i64)
    ensures
        x == zigzag_decode_spec(z),
{
    #[cfg_attr(verus_only, verifier::truncate)]
    let lo: i64 = (z & 1) as i64;
    #[cfg_attr(verus_only, verifier::truncate)]
    let hi: i64 = (z >> 1) as i64;
    proof {
        assert(((z & 1u64) as i64) == 0i64 || ((z & 1u64) as i64) == 1i64) by (bit_vector);
    }
    let neg: i64 = 0i64 - lo;
    proof {
        assert((0i64 - lo) == sub(0i64, lo)) by (bit_vector) requires lo == 0 || lo == 1;
    }
    hi ^ neg
}

/// Pure bit-sequence specification of `write_rice_esc(value, k, width)`.
pub open spec fn rice_esc_bits(value: i64, k: u32, width: u32) -> Seq<nat> {
    let z = zigzag_encode_spec(value);
    let q = z >> (k as u64);
    if q < RICE_ESCAPE_CAP as u64 {
        ones_seq(q as nat) + seq![0nat] + bits_of(z as nat, k as nat)
    } else {
        ones_seq(RICE_ESCAPE_CAP as nat) + bits_of(z as nat, width as nat)
    }
}

#[cold]
#[inline(never)]
fn write_rice_esc_slow(writer: &mut BitWriter, z: u64, q: u64, k: u32, width: u32)
    requires
        old(writer).wf(),
        1 <= width <= 64,
        k < width,
        q == z >> (k as u64),
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + (if q < RICE_ESCAPE_CAP as u64 {
            ones_seq(q as nat) + seq![0nat] + bits_of(z as nat, k as nat)
        } else {
            ones_seq(RICE_ESCAPE_CAP as nat) + bits_of(z as nat, width as nat)
        }),
{
    if q < RICE_ESCAPE_CAP as u64 {
        let q32 = q as u32;
        if q32 > 0 {
            writer.write_ones(q32);
        }
        writer.write_bit(false);
        writer.write_bits(z, k);
    } else if RICE_ESCAPE_CAP + width <= 64 {
        let cw: u64 = low_mask_u64(RICE_ESCAPE_CAP) | (z << RICE_ESCAPE_CAP);
        proof {
            lemma_pack_ones_suffix(RICE_ESCAPE_CAP, z, width, cw);
        }
        writer.write_bits(cw, RICE_ESCAPE_CAP + width);
    } else {
        writer.write_ones(RICE_ESCAPE_CAP);
        writer.write_bits(z, width);
    }
}

/// Encode a `width`-bit signed integer with escape-bounded Golomb-Rice (`k in 0..width`).
#[inline(always)]
pub fn write_rice_esc(writer: &mut BitWriter, value: i64, k: u32, width: u32)
    requires
        old(writer).wf(),
        1 <= width <= 64,
        k < width,
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + rice_esc_bits(value, k, width),
{
    let z = zigzag_encode(value);
    let q = z >> k;
    if q < RICE_ESCAPE_CAP as u64 {
        let q32 = q as u32;
        let nb = q32 + 1 + k;
        if nb <= 64 {
            let m = low_mask_u64(q32);
            let cw: u64 = m | (z << (q32 + 1));
            proof {
                if q32 == 0 {
                    assert(sub(1u64 << 0u32, 1u64) == 0u64 && (0u64 | (z << 1u32)) == (z << 1u32)) by (bit_vector);
                }
                lemma_pack_ones_zero_suffix(q32, z, k, cw);
            }
            writer.write_bits(cw, nb);
            return;
        }
    }
    write_rice_esc_slow(writer, z, q, k, width);
}

#[cold]
#[inline(never)]
fn read_rice_esc_slow(
    reader: &mut BitReader<'_>,
    k: u32,
    width: u32,
) -> (res: Result<i64, LpcodecError>)
    requires
        old(reader).wf(),
        1 <= width <= 64,
        k < width,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match decode_rice_esc_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int, k, width) {
            Some((v, end)) => res == Ok(v) && final(reader).pos() as int == end && in_signed_width(v, width),
            None => res.is_err(),
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    proof { lemma_bytes_bits(reader.data_spec()); }
    let u = reader.read_unary_ones_capped(RICE_ESCAPE_CAP)?;
    let z = if u < RICE_ESCAPE_CAP {
        let rem = reader.read_bits(k)?;
        let z = ((u as u64) << k) | rem;
        if width < 64 && z >= (1u64 << width) {
            proof { assert(bb.len() == 8 * reader.data_spec().len()); }
            return Err(LpcodecError::InvalidHeader("rice value exceeds width"));
        }
        z
    } else {
        let z = reader.read_bits(width)?;
        proof {
            assert(bb.len() == 8 * reader.data_spec().len());
            if width < 64 {
                lemma_wbits_bound(bb, (reader.pos() - width) as int, width as nat);
                lemma_pow2_eq_u64_shift(width);
            }
        }
        z
    };
    let v = zigzag_decode(z);
    proof {
        assert(bb.len() == 8 * reader.data_spec().len());
        lemma_zigzag_bijection(v, z, width);
        if width == 64 {
            assert(((v as u64) as i64) == v) by (bit_vector);
        }
    }
    Ok(v)
}

/// Decode a `width`-bit signed integer encoded with `write_rice_esc`.
///
/// Panic-free on arbitrary untrusted bitstreams; always returns a canonical `width`-bit signed integer.
#[inline(always)]
pub fn read_rice_esc(
    reader: &mut BitReader<'_>,
    k: u32,
    width: u32,
) -> (res: Result<i64, LpcodecError>)
    requires
        old(reader).wf(),
        1 <= width <= 64,
        k < width,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match decode_rice_esc_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int, k, width) {
            Some((v, end)) => res == Ok(v) && final(reader).pos() as int == end && in_signed_width(v, width),
            None => res.is_err(),
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    let ghost p0 = reader.pos() as int;
    proof { lemma_bytes_bits(reader.data_spec()); }

    // Fused lazy-refill fast path for non-escaped Rice symbols.
    reader.ensure_refill_min(if k < 28 { 32 } else { k + 5 });
    let (acc, avail) = reader.peek_bits_avail();
    let u_fast = u64_trailing_ones(acc);
    if u_fast < RICE_ESCAPE_CAP && u_fast + 1 + k <= avail {
        let rem = if k == 0 {
            0u64
        } else {
            (acc >> (u_fast + 1)) & low_mask_u64(k)
        };
        let z = ((u_fast as u64) << k) | rem;
        proof {
            lemma_peek_unary_and_suffix(bb, p0, acc, avail, RICE_ESCAPE_CAP, u_fast, k);
        }
        if width < 64 && z >= (1u64 << width) {
            return Err(LpcodecError::InvalidHeader("rice value exceeds width"));
        }
        reader.consume_avail(u_fast + 1 + k);
        let v = zigzag_decode(z);
        proof {
            lemma_zigzag_bijection(v, z, width);
            if width == 64 {
                assert(((v as u64) as i64) == v) by (bit_vector);
            }
        }
        return Ok(v);
    }

    read_rice_esc_slow(reader, k, width)
}

/// Exact bit length of `write_rice_esc(value, k, width)`.
#[inline]
pub const fn rice_esc_len(value: i64, k: u32, width: u32) -> (len: u64)
    requires
        1 <= width <= 64,
        k < width,
    ensures
        len <= RICE_ESCAPE_CAP as u64 + width as u64,
{
    let q = zigzag_encode(value) >> k;
    if q < RICE_ESCAPE_CAP as u64 {
        q + 1 + k as u64
    } else {
        RICE_ESCAPE_CAP as u64 + width as u64
    }
}

/// Pure decoder spec for bounded signed Howard & Vitter subexponential code.
pub open spec fn decode_signed_subexp_spec(
    bb: Seq<nat>,
    p: int,
    k: u32,
    width: u32,
) -> Option<(i64, int)> {
    match read_unary_spec(bb, p, (width - k) as u32) {
        None => None,
        Some((u, p1)) => {
            if u == 0 {
                if k == 0 {
                    Some((0i64, p1))
                } else if p1 + k <= bb.len() {
                    let raw = wbits(bb, p1, k as nat) as u64;
                    Some((sign_extend_spec(raw, k), p1 + k))
                } else {
                    None
                }
            } else {
                let d: u32 = (k + u) as u32;
                if d == 1 {
                    Some((-1i64, p1))
                } else if p1 + (d - 1) <= bb.len() {
                    let suffix = wbits(bb, p1, (d - 1) as nat) as u64;
                    let sign_bit = ((suffix >> ((d - 2) as u32)) & 1u64) ^ 1u64;
                    let full = suffix | (sign_bit << ((d - 1) as u32));
                    Some((sign_extend_spec(full, d), p1 + d - 1))
                } else {
                    None
                }
            }
        }
    }
}

/// Pure decoder spec for bounded unsigned Howard & Vitter subexponential code.
pub open spec fn decode_unsigned_subexp_spec(
    bb: Seq<nat>,
    p: int,
    k: u32,
    width: u32,
) -> Option<(u64, int)> {
    match read_unary_spec(bb, p, (width - k) as u32) {
        None => None,
        Some((u, p1)) => {
            if u == 0 {
                if p1 + k <= bb.len() {
                    Some((wbits(bb, p1, k as nat) as u64, p1 + k))
                } else {
                    None
                }
            } else {
                let d: u32 = (k + u) as u32;
                if p1 + (d - 1) <= bb.len() {
                    let low = wbits(bb, p1, (d - 1) as nat) as u64;
                    Some(((1u64 << ((d - 1) as u32)) | low, p1 + d - 1))
                } else {
                    None
                }
            }
        }
    }
}

/// Pure decoder spec for escape-bounded signed Golomb-Rice (`RICE_ESCAPE_CAP = 16`).
pub open spec fn decode_rice_esc_spec(
    bb: Seq<nat>,
    p: int,
    k: u32,
    width: u32,
) -> Option<(i64, int)> {
    match read_unary_spec(bb, p, RICE_ESCAPE_CAP) {
        None => None,
        Some((u, p1)) => {
            if u < RICE_ESCAPE_CAP {
                if p1 + k <= bb.len() {
                    let rem = wbits(bb, p1, k as nat) as u64;
                    let z = ((u as u64) << k) | rem;
                    if width < 64 && z >= (1u64 << width) {
                        None
                    } else {
                        Some((zigzag_decode_spec(z), p1 + k))
                    }
                } else {
                    None
                }
            } else if p1 + width <= bb.len() {
                let z = wbits(bb, p1, width as nat) as u64;
                Some((zigzag_decode_spec(z), p1 + width))
            } else {
                None
            }
        }
    }
}

/// Prefix-free round-trip theorem for signed Howard & Vitter subexponential code (`1 <= width <= 64, k < width`).
#[cfg_attr(verus_only, verifier::rlimit(30))]
pub proof fn lemma_signed_subexp_prefix_roundtrip(
    bb: Seq<nat>,
    p: int,
    x: i64,
    k: u32,
    width: u32,
)
    requires
        1 <= width <= 64,
        k < width,
        in_signed_width(x, width),
        0 <= p,
        p + signed_subexp_bits(x, k, width).len() <= bb.len(),
        bb.subrange(p, p + signed_subexp_bits(x, k, width).len()) == signed_subexp_bits(x, k, width),
    ensures
        decode_signed_subexp_spec(bb, p, k, width)
            == Some((x, p + signed_subexp_bits(x, k, width).len())),
{
    lemma_signed_bit_depth_props(x, width);
    let d = signed_bit_depth_spec(x);
    let cw = signed_subexp_bits(x, k, width);
    let max_ones = (width - k) as u32;
    assert(d <= width);
    if x != 0 && x != -1 {
        let folded: u64 = (x ^ (x >> 63i64)) as u64;
        assert(folded > 0) by (bit_vector) requires x != 0 && x != -1, folded == ((x ^ (x >> 63i64)) as u64);
        lemma_unsigned_bit_depth_bounds(folded);
        assert(d >= 2);
    }
    if d <= k {
        lemma_bits_of((x as u64) as nat, k as nat);
        assert(cw == seq![0nat] + bits_of((x as u64) as nat, k as nat));
        assert(bb[p] == cw[0]);
        assert(bb.subrange(p, p) =~= ones_seq(0nat));
        lemma_read_unary_prefix(bb, p, 0u32, max_ones);
        if k == 0 {
            assert(d == 0);
            assert(x == 0);
        } else {
            lemma_wbits_subrange(bb, p, p + cw.len(), 1, k as nat);
            lemma_wbits_suffix(seq![0nat], bits_of((x as u64) as nat, k as nat), 0, k as nat);
            assert(wbits(bb, p + 1, k as nat) == (x as u64) as nat % pow2(k as nat));
            lemma_signed_subexp_base_reconstruct(x, k);
            assert(k < 64);
        }
    } else if d == width {
        lemma_bits_of((x as u64) as nat, (width - 1) as nat);
        assert(cw == ones_seq(max_ones as nat) + bits_of((x as u64) as nat, (width - 1) as nat));
        assert(bb.subrange(p, p + max_ones) =~= ones_seq(max_ones as nat));
        lemma_read_unary_prefix(bb, p, max_ones, max_ones);
        if width == 1 {
            assert(d == 1);
            assert(x == -1);
        } else {
            lemma_wbits_subrange(bb, p, p + cw.len(), max_ones as int, (width - 1) as nat);
            lemma_wbits_suffix(ones_seq(max_ones as nat), bits_of((x as u64) as nat, (width - 1) as nat), 0, (width - 1) as nat);
            assert(wbits(bb, p + max_ones, (width - 1) as nat) == (x as u64) as nat % pow2((width - 1) as nat));
            lemma_signed_subexp_high_reconstruct(x, width);
        }
    } else {
        let u = (d - k) as u32;
        lemma_bits_of((x as u64) as nat, (d - 1) as nat);
        assert(cw == ones_seq(u as nat) + seq![0nat] + bits_of((x as u64) as nat, (d - 1) as nat));
        assert(bb.subrange(p, p + u) =~= ones_seq(u as nat));
        assert(bb[p + u] == cw[u as int]);
        assert(bb[p + u] == 0);
        lemma_read_unary_prefix(bb, p, u, max_ones);
        if d == 1 {
            assert(x == -1);
        } else {
            lemma_wbits_subrange(bb, p, p + cw.len(), (u + 1) as int, (d - 1) as nat);
            lemma_wbits_suffix(ones_seq(u as nat) + seq![0nat], bits_of((x as u64) as nat, (d - 1) as nat), 0, (d - 1) as nat);
            assert(wbits(bb, p + u + 1, (d - 1) as nat) == (x as u64) as nat % pow2((d - 1) as nat));
            lemma_signed_subexp_high_reconstruct(x, d);
        }
    }
}

/// Prefix-free round-trip theorem for unsigned Howard & Vitter subexponential code (`n < 2^width`).
#[cfg_attr(verus_only, verifier::rlimit(30))]
pub proof fn lemma_unsigned_subexp_prefix_roundtrip(
    bb: Seq<nat>,
    p: int,
    n: u64,
    k: u32,
    width: u32,
)
    requires
        1 <= width <= 64,
        k < width,
        (n as nat) < pow2(width as nat),
        0 <= p,
        p + unsigned_subexp_bits(n, k, width).len() <= bb.len(),
        bb.subrange(p, p + unsigned_subexp_bits(n, k, width).len()) == unsigned_subexp_bits(n, k, width),
    ensures
        decode_unsigned_subexp_spec(bb, p, k, width)
            == Some((n, p + unsigned_subexp_bits(n, k, width).len())),
{
    lemma_unsigned_bit_depth_bounds(n);
    let d = unsigned_bit_depth_spec(n);
    let cw = unsigned_subexp_bits(n, k, width);
    let max_ones = (width - k) as u32;
    assert(d <= width) by {
        if d > width {
            if width < (d - 1) {
                lemma_pow2_strictly_increases(width as nat, (d - 1) as nat);
            }
            assert(false);
        }
    }
    if d <= k {
        lemma_bits_of(n as nat, k as nat);
        assert(cw == seq![0nat] + bits_of(n as nat, k as nat));
        assert(bb[p] == cw[0]);
        assert(bb.subrange(p, p) =~= ones_seq(0nat));
        lemma_read_unary_prefix(bb, p, 0u32, max_ones);
        lemma_wbits_subrange(bb, p, p + cw.len(), 1, k as nat);
        lemma_wbits_suffix(seq![0nat], bits_of(n as nat, k as nat), 0, k as nat);
        lemma_pow2_pos(k as nat);
        if d > 0 && d < k {
            lemma_pow2_strictly_increases(d as nat, k as nat);
        }
        assert((n as nat) < pow2(k as nat));
        lemma_small_mod(n as nat, pow2(k as nat));
        assert(wbits(bb, p + 1, k as nat) == n as nat);
    } else if d == width {
        lemma_bits_of(n as nat, (width - 1) as nat);
        assert(cw == ones_seq(max_ones as nat) + bits_of(n as nat, (width - 1) as nat));
        assert(bb.subrange(p, p + max_ones) =~= ones_seq(max_ones as nat));
        lemma_read_unary_prefix(bb, p, max_ones, max_ones);
        lemma_wbits_subrange(bb, p, p + cw.len(), max_ones as int, (width - 1) as nat);
        lemma_wbits_suffix(ones_seq(max_ones as nat), bits_of(n as nat, (width - 1) as nat), 0, (width - 1) as nat);
        let w1 = (width - 1) as u32;
        lemma_pow2_eq_u64_shift(w1);
        lemma_pow2_unfold(width as nat);
        lemma_u64_low_bits_mask_is_mod(n, w1 as nat);
        assert(low_bits_mask(w1 as nat) == (pow2(w1 as nat) - 1) as nat);
        let mask: u64 = ((1u64 << w1) - 1) as u64;
        assert(wbits(bb, p + max_ones, w1 as nat) as u64 == (n & mask));
        if width < 64 {
            lemma_pow2_eq_u64_shift(width);
        }
        assert(
            ((1u64 << w1) <= n && (width == 64 || n < (1u64 << width)))
            ==> ((1u64 << w1) | (n & mask)) == n
        ) by (bit_vector)
            requires 1 <= width <= 64, w1 == (width - 1) as u32, mask == ((1u64 << w1) - 1) as u64;
    } else {
        let u = (d - k) as u32;
        lemma_bits_of(n as nat, (d - 1) as nat);
        assert(cw == ones_seq(u as nat) + seq![0nat] + bits_of(n as nat, (d - 1) as nat));
        assert(bb.subrange(p, p + u) =~= ones_seq(u as nat));
        assert(bb[p + u] == cw[u as int]);
        lemma_read_unary_prefix(bb, p, u, max_ones);
        lemma_wbits_subrange(bb, p, p + cw.len(), (u + 1) as int, (d - 1) as nat);
        assert((ones_seq(u as nat) + seq![0nat]).len() == u + 1);
        lemma_wbits_suffix(ones_seq(u as nat) + seq![0nat], bits_of(n as nat, (d - 1) as nat), 0, (d - 1) as nat);
        let d1 = (d - 1) as u32;
        lemma_pow2_pos(d1 as nat);
        lemma_pow2_eq_u64_shift(d1);
        lemma_pow2_eq_u64_shift(d);
        lemma_u64_low_bits_mask_is_mod(n, d1 as nat);
        assert(low_bits_mask(d1 as nat) == (pow2(d1 as nat) - 1) as nat);
        let mask: u64 = ((1u64 << d1) - 1) as u64;
        assert(wbits(bb, p + u + 1, d1 as nat) == (n as nat) % pow2(d1 as nat));
        assert(wbits(bb, p + u + 1, d1 as nat) as u64 == (n & mask));
        assert(
            ((1u64 << d1) <= n && n < (1u64 << d))
            ==> ((1u64 << d1) | (n & mask)) == n
        ) by (bit_vector)
            requires 1 <= d < 64, d1 == (d - 1) as u32, mask == ((1u64 << d1) - 1) as u64;
    }
}

/// Prefix-free round-trip theorem for escape-bounded signed Golomb-Rice (`RICE_ESCAPE_CAP = 16`).
#[cfg_attr(verus_only, verifier::rlimit(30))]
pub proof fn lemma_rice_esc_prefix_roundtrip(
    bb: Seq<nat>,
    p: int,
    x: i64,
    k: u32,
    width: u32,
)
    requires
        1 <= width <= 64,
        k < width,
        in_signed_width(x, width),
        0 <= p,
        p + rice_esc_bits(x, k, width).len() <= bb.len(),
        bb.subrange(p, p + rice_esc_bits(x, k, width).len()) == rice_esc_bits(x, k, width),
    ensures
        decode_rice_esc_spec(bb, p, k, width)
            == Some((x, p + rice_esc_bits(x, k, width).len())),
{
    let z = zigzag_encode_spec(x);
    let q = z >> (k as u64);
    let cw = rice_esc_bits(x, k, width);
    lemma_zigzag_bijection(x, z, width);
    if q < RICE_ESCAPE_CAP as u64 {
        let u = q as u32;
        lemma_bits_of(z as nat, k as nat);
        assert(cw == ones_seq(u as nat) + seq![0nat] + bits_of(z as nat, k as nat));
        assert(bb.subrange(p, p + u) =~= ones_seq(u as nat));
        assert(bb[p + u] == cw[u as int]);
        lemma_read_unary_prefix(bb, p, u, RICE_ESCAPE_CAP);
        lemma_wbits_subrange(bb, p, p + cw.len(), (u + 1) as int, k as nat);
        assert((ones_seq(u as nat) + seq![0nat]).len() == u + 1);
        lemma_wbits_suffix(ones_seq(u as nat) + seq![0nat], bits_of(z as nat, k as nat), 0, k as nat);
        assert(wbits(bb, p + u + 1, k as nat) == (z as nat) % pow2(k as nat));
        assert(u as u64 == q);
        if k == 0 {
            lemma2_to64();
            assert(wbits(bb, p + u + 1, 0) == 0);
            assert((((z >> 0u64) << 0u32) | 0u64) == z) by (bit_vector);
        } else {
            lemma_pow2_pos(k as nat);
            lemma_pow2_eq_u64_shift(k);
            lemma_u64_low_bits_mask_is_mod(z, k as nat);
            assert(low_bits_mask(k as nat) == (pow2(k as nat) - 1) as nat);
            let mask: u64 = ((1u64 << k) - 1) as u64;
            assert(wbits(bb, p + u + 1, k as nat) as u64 == (z & mask));
            assert((((z >> (k as u64)) << k) | (z & mask)) == z) by (bit_vector)
                requires 1 <= k <= 63, mask == ((1u64 << k) - 1) as u64;
        }
    } else {
        lemma_bits_of(z as nat, width as nat);
        assert(cw == ones_seq(RICE_ESCAPE_CAP as nat) + bits_of(z as nat, width as nat));
        assert(bb.subrange(p, p + RICE_ESCAPE_CAP) =~= ones_seq(RICE_ESCAPE_CAP as nat));
        lemma_read_unary_prefix(bb, p, RICE_ESCAPE_CAP, RICE_ESCAPE_CAP);
        lemma_wbits_subrange(bb, p, p + cw.len(), RICE_ESCAPE_CAP as int, width as nat);
        lemma_wbits_suffix(ones_seq(RICE_ESCAPE_CAP as nat), bits_of(z as nat, width as nat), 0, width as nat);
        if width < 64 {
            lemma_pow2_eq_u64_shift(width);
            lemma_small_mod(z as nat, pow2(width as nat));
        } else {
            lemma2_to64();
            lemma_small_mod(z as nat, pow2(64));
        }
        assert(wbits(bb, p + RICE_ESCAPE_CAP, width as nat) as u64 == z);
    }
}

} // verus!

/// Exact O(width - k_min) convex minimization for optimal signed subexponential parameter `k`.
///
/// `counts` must have length `>= (width + 1) as usize`, where `counts[d]` is the count of
/// symbols with exact `signed_bit_depth(x).min(width) == d`.
/// Returns `(best_k, best_total_bits)`.
pub(crate) fn best_signed_subexp_k(counts: &[u64], width: u32, k_min: u32) -> (u32, u64) {
    debug_assert!((1..=64).contains(&width));
    let k_min = k_min.min(width - 1);
    let mut total: u64 = 0;
    let mut d = 0usize;
    while d <= width as usize {
        total += counts[d];
        d += 1;
    }
    if total == 0 {
        return (k_min, 0);
    }

    // Start at k = width - 1, where every symbol takes `width` bits.
    let mut k = width - 1;
    let mut cur_bits = (width as u64) * total;
    let mut best_k = k;
    let mut best_bits = cur_bits;
    // tail_above = sum_{b = k + 1}^{width} counts[b]
    let mut tail_above = counts[width as usize];

    while k > k_min {
        // Recurrence: B(k - 1) - B(k) = A_k + A_{k-1} - M, where A_{k-1} = A_k + counts[k].
        let a_prev = tail_above + counts[k as usize];
        let next_bits = (cur_bits as i128 + tail_above as i128 + a_prev as i128 - total as i128) as u64;
        if next_bits <= best_bits {
            best_bits = next_bits;
            best_k = k - 1;
        } else {
            break;
        }
        cur_bits = next_bits;
        tail_above = a_prev;
        k -= 1;
    }

    (best_k, best_bits)
}

/// Optimal parameter `k` for unsigned subexponential code (same convex recurrence).
pub(crate) fn best_unsigned_subexp_k(counts: &[u64], width: u32, k_min: u32) -> (u32, u64) {
    best_signed_subexp_k(counts, width, k_min)
}

/// Maximum bin count of the exact `(exponent, 3-bit mantissa)` histogram (`W <= 64`: `8 + 61*8 = 496`).
pub(crate) const MANTISSA_HIST_MAX_BINS: usize = 496;

/// Active bin count for effective word width `width` (`1..=64`).
#[inline]
pub(crate) const fn mantissa_hist_len(width: u32) -> usize {
    if width <= 3 {
        1usize << width
    } else {
        (width as usize - 2) << 3
    }
}

/// Map unsigned `z` (`0 <= z < 2^W`) to its exact `(exponent, 3-bit mantissa)` bin index:
/// - `z < 8` => `z`
/// - `z >= 8` (`b = floor(log2(z)) >= 3`) => `((b - 2) << 3) | ((z >> (b - 3)) & 7)`.
#[inline(always)]
pub(crate) const fn mantissa_bin(z: u64) -> usize {
    let shift = 60 - (z | 8).leading_zeros();
    ((shift as usize) << 3) + ((z >> shift) as usize)
}

/// Unified single-pass `(exponent, 3-bit mantissa)` histogram yielding **100% exact** optimal `k`
/// and exact total bit counts for **both** `Subexp(k)` and `Rice(k)+Esc` (`cap = 16`) across all
/// `k in 0..width`, with zero second pass over the residual array.
pub(crate) struct DualEntropyHist {
    bins: [u64; MANTISSA_HIST_MAX_BINS],
    active_len: usize,
    max_bin: usize,
    width: u32,
    total: u64,
}

impl DualEntropyHist {
    #[inline]
    pub(crate) fn new(width: u32) -> Self {
        Self {
            bins: [0u64; MANTISSA_HIST_MAX_BINS],
            active_len: mantissa_hist_len(width),
            max_bin: 0,
            width,
            total: 0,
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self, width: u32) {
        let mut i = 0;
        let end = self.max_bin;
        while i <= end {
            self.bins[i] = 0;
            i += 1;
        }
        self.active_len = mantissa_hist_len(width);
        self.max_bin = 0;
        self.width = width;
        self.total = 0;
    }

    #[inline]
    pub(crate) fn push(&mut self, value: i64) {
        let z = zigzag_encode(value);
        let bin = mantissa_bin(z);
        debug_assert!(bin < self.active_len);
        self.bins[bin] += 1;
        if bin > self.max_bin {
            self.max_bin = bin;
        }
        self.total += 1;
    }

    #[inline]
    pub(crate) fn push_slice(&mut self, slice: &[i64]) {
        let n = slice.len();
        if n == 0 {
            return;
        }
        let mut max_b = self.max_bin;
        let chunks = slice.chunks_exact(8);
        let rem = chunks.remainder();
        for ch in chunks {
            let mut zs = [0u64; 8];
            for l in 0..8 {
                zs[l] = zigzag_encode(ch[l]);
            }
            let mut bs = [0usize; 8];
            for l in 0..8 {
                bs[l] = mantissa_bin(zs[l]);
            }
            let mut local_max = max_b;
            for l in 0..8 {
                let b = bs[l];
                debug_assert!(b < self.active_len);
                self.bins[b] += 1;
                if b > local_max {
                    local_max = b;
                }
            }
            max_b = local_max;
        }
        for &v in rem {
            let b = mantissa_bin(zigzag_encode(v));
            debug_assert!(b < self.active_len);
            self.bins[b] += 1;
            if b > max_b {
                max_b = b;
            }
        }
        self.max_bin = max_b;
        self.total += n as u64;
    }

    #[inline]
    pub(crate) fn merge_from_slice(&mut self, bins: &[u64], max_bin: usize, total: u64) {
        if total == 0 {
            return;
        }
        let end = max_bin;
        let mut i = 0;
        while i <= end {
            self.bins[i] += bins[i];
            i += 1;
        }
        if end > self.max_bin {
            self.max_bin = end;
        }
        self.total += total;
    }

    #[inline]
    pub(crate) fn total(&self) -> u64 {
        self.total
    }

    #[inline]
    pub(crate) fn merge_from(&mut self, other: &Self) {
        self.merge_from_slice(&other.bins, other.max_bin, other.total);
    }

    /// Compute exact `((subexp_k, subexp_bits), (rice_k, rice_bits))` over all `k in 0..width`
    /// purely from the accumulated histogram (O(max_d) time, independent of sample count).
    pub(crate) fn solve_both(&self) -> ((u32, u64), (u32, u64)) {
        Self::solve_both_bins(&self.bins, self.width, self.max_bin, self.total)
    }

    pub(crate) fn solve_both_bins(
        bins: &[u64],
        w: u32,
        max_bin: usize,
        m: u64,
    ) -> ((u32, u64), (u32, u64)) {
        if m == 0 || w == 0 {
            return ((0, 0), (0, 0));
        }

        let wu = w as usize;
        let max_d = if max_bin == 0 {
            0usize
        } else if max_bin == 1 {
            1
        } else if max_bin < 4 {
            2
        } else if max_bin < 8 {
            3
        } else {
            ((max_bin >> 3) + 3).min(wu)
        };

        // 1. Collapse sub-bins up to `max_d` into exact bit-depth counts `dcounts` and
        //    weighted quotient sums `s2, s4, s8` for O(1)-per-k Rice evaluation.
        let mut dcounts = [0u64; 65];
        let mut s2 = [0u64; 64];
        let mut s4 = [0u64; 64];
        let mut s8 = [0u64; 64];

        dcounts[0] = bins[0];
        if max_d >= 1 {
            dcounts[1] = bins[1];
        }
        if max_d >= 2 {
            dcounts[2] = bins[2] + bins[3];
            s2[1] = 2 * bins[2] + 3 * bins[3];
        }
        if max_d >= 3 {
            let c4 = bins[4];
            let c5 = bins[5];
            let c6 = bins[6];
            let c7 = bins[7];
            dcounts[3] = c4 + c5 + c6 + c7;
            s2[2] = 2 * (c4 + c5) + 3 * (c6 + c7);
            s4[2] = 4 * c4 + 5 * c5 + 6 * c6 + 7 * c7;
        }
        let mut b = 3usize;
        while b < max_d {
            let base = (b - 2) << 3;
            let c0 = bins[base];
            let c1 = bins[base + 1];
            let c2 = bins[base + 2];
            let c3 = bins[base + 3];
            let c4 = bins[base + 4];
            let c5 = bins[base + 5];
            let c6 = bins[base + 6];
            let c7 = bins[base + 7];
            let lo4 = c0 + c1 + c2 + c3;
            let hi4 = c4 + c5 + c6 + c7;
            dcounts[b + 1] = lo4 + hi4;
            s2[b] = 2 * lo4 + 3 * hi4;
            s4[b] = 4 * (c0 + c1) + 5 * (c2 + c3) + 6 * (c4 + c5) + 7 * (c6 + c7);
            s8[b] = 8 * c0 + 9 * c1 + 10 * c2 + 11 * c3 + 12 * c4 + 13 * c5 + 14 * c6 + 15 * c7;
            b += 1;
        }

        // Exact O(W) convex Subexp(k) minimization.
        let sub_res = best_signed_subexp_k(&dcounts, w, 0);

        // 2. Prefix sums over bit depths up to `max_d` for O(1) below/above counts in Rice(k)+Esc.
        let mut pref = [0u64; 66];
        let mut d = 0usize;
        while d <= max_d {
            pref[d + 1] = pref[d] + dcounts[d];
            d += 1;
        }
        // For k >= max_d, every sample has z < 2^k (q = 0) so cost = m*(1+k) strictly increases.
        let k_limit = if max_d < wu { max_d + 1 } else { wu };

        let esc_len = RICE_ESCAPE_CAP as u64 + w as u64;
        let mut best_rk = 0u32;
        let mut best_rbits = u64::MAX;

        let mut k = 0usize;
        while k < k_limit {
            let mut sum_q = dcounts[k + 1];
            if k + 1 < max_d {
                sum_q += s2[k + 1];
            }
            if k + 2 < max_d {
                sum_q += s4[k + 2];
            }
            if k + 3 < max_d {
                sum_q += s8[k + 3];
            }
            let non_esc_idx = if k + 4 <= max_d { k + 4 } else { max_d };
            let n_non_esc = pref[non_esc_idx + 1];
            let n_esc = m - n_non_esc;
            let bits = sum_q + n_non_esc * ((k as u64) + 1) + n_esc * esc_len;
            if bits < best_rbits {
                best_rbits = bits;
                best_rk = k as u32;
            }
            k += 1;
        }

        (sub_res, (best_rk, best_rbits))
    }
}
