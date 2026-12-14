//! Formally verified `Threefry-4x32-12` Counter-Based RNG (Salmon et al., SC 2011),
//! hierarchical 128-bit key/counter splitting, and FPU-free subtractive dithering sub-chunk
//! codec (`SC_TAG_DITHERED = 0xA6`) for `LPCodec1`.
//!
//! Key properties proved in Verus:
//! 1. **100% FPU-free, panic-free, overflow-free, total decoder**: `decode_dithered_subchunk_verified`
//!    is sound AND complete (`Ok <==> Some`, `Err <==> None`) against `spec_decode_dithered_subchunk_seq`
//!    for arbitrary untrusted input bytes.
//! 2. **Unpermuted `i_local in 0..N` counter addressing**: `Threefry-4x32-12` evaluates 128-bit counters
//!    `[blk_lo, blk_hi, 0, 0]` (`blk = i_local >> 1`, `lane = i_local & 1`) in unpermuted sub-chunk
//!    raster order, guaranteeing zero post-selection bias under `Effort::Best`, Effort-invariance,
//!    and bit-exact intra-subchunk thread/SIMD partitioning.
//! 3. **PRNG-agnostic per-element accuracy**: every element emitted by the encoder is verified in
//!    pure-integer `u128`/`i128` arithmetic inside `verus!` against `int_abs_elem_ok`,
//!    `float_abs_elem_ok`, and `float_rel_elem_ok` (preserving `nodata`, `NaN` payloads, `±Inf`,
//!    exact `0` / `±0.0` per policy, unsigned rails, and `exact_special_bits`).

use crate::dtype::{
    Dtype, NodataValue, int_raw_to_signed, int_signed_to_raw, read_raw_element, write_raw_element,
};
#[cfg(verus_only)]
use crate::dtype::{
    int_raw_to_signed_spec, le_bytes_to_u64_spec, shape_prod_spec,
};
use crate::error::LpcodecError;
use crate::float_map::soft_ieee_mul_i64;
#[cfg(verus_only)]
use crate::float_map::soft_ieee_mul_i64_spec;
use crate::order::DimPlan;
use vstd::prelude::*;

/// Pseudorandom subtractive dithering configuration for bounded-error (`Tolerance`) modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DitherMode {
    /// Disable subtractive dithering (deterministic uniform / mantissa rounding).
    None,
    /// Default: 128-bit `Threefry-4x32-12` subtractive RPDF dithering on `Tolerance::Absolute`
    /// (leaving `Relative` trailing-zero clean unless `AutoWithRelative` is chosen), generating
    /// a fresh 128-bit chunk key via OS CSPRNG + atomic chunk nonce + fast input digest.
    Auto,
    /// Deterministic 128-bit base key `[u32; 4]` on `Tolerance::Absolute` (reproducible pipelines/tests).
    Seeded([u32; 4]),
    /// Enable `Auto` 128-bit subtractive dithering on BOTH `Tolerance::Absolute` and `Tolerance::Relative*`.
    AutoWithRelative,
    /// Deterministic 128-bit base key `[u32; 4]` on BOTH `Tolerance::Absolute` and `Tolerance::Relative*`.
    SeededWithRelative([u32; 4]),
}

impl Default for DitherMode {
    #[inline]
    fn default() -> Self {
        Self::auto()
    }
}

fn auto_dither_key_outside(data: &[u8]) -> [u32; 4] {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    static BASE_KEY: OnceLock<[u64; 2]> = OnceLock::new();
    static CHUNK_NONCE: AtomicU64 = AtomicU64::new(1);

    let base = *BASE_KEY.get_or_init(|| {
        let s0 = RandomState::new();
        let s1 = RandomState::new();
        let mut h0 = s0.build_hasher();
        h0.write_u64(0x517C_C1B7_2722_0A95);
        let mut h1 = s1.build_hasher();
        h1.write_u64(0x9E37_79B9_7F4A_7C15);
        [h0.finish(), h1.finish()]
    });
    let nonce = CHUNK_NONCE.fetch_add(1, Ordering::Relaxed);

    let mut digest: u64 = (data.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    if !data.is_empty() {
        let step = (data.len() / 16).max(1);
        let mut idx = 0usize;
        let mut count = 0usize;
        while idx < data.len() && count < 16 {
            digest = (digest ^ (data[idx] as u64)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            idx = idx.saturating_add(step);
            count += 1;
        }
    }

    let k_in = [
        base[0] as u32,
        (base[0] >> 32) as u32,
        base[1] as u32,
        (base[1] >> 32) as u32,
    ];
    let ctr = [
        nonce as u32,
        (nonce >> 32) as u32,
        digest as u32,
        (digest >> 32) as u32,
    ];
    threefry4x32_12(k_in, ctr)
}

verus! {

#[cfg_attr(verus_only, verifier::external_type_specification)]
#[allow(dead_code)]
pub struct ExDitherMode(DitherMode);

impl DitherMode {
    #[inline]
    pub const fn none() -> (res: Self)
        ensures
            res == DitherMode::None,
    {
        Self::None
    }

    #[inline]
    pub const fn auto() -> (res: Self)
        ensures
            res == DitherMode::Auto,
    {
        Self::Auto
    }

    #[inline]
    pub const fn seeded_u64(seed_lo: u64, seed_hi: u64) -> (res: Self)
        ensures
            res == DitherMode::Seeded([
                #[cfg_attr(verus_only, verifier::truncate)] (seed_lo as u32),
                #[cfg_attr(verus_only, verifier::truncate)] ((seed_lo >> 32u32) as u32),
                #[cfg_attr(verus_only, verifier::truncate)] (seed_hi as u32),
                #[cfg_attr(verus_only, verifier::truncate)] ((seed_hi >> 32u32) as u32),
            ]),
    {
        Self::Seeded([
            #[cfg_attr(verus_only, verifier::truncate)]
            (seed_lo as u32),
            #[cfg_attr(verus_only, verifier::truncate)]
            ((seed_lo >> 32) as u32),
            #[cfg_attr(verus_only, verifier::truncate)]
            (seed_hi as u32),
            #[cfg_attr(verus_only, verifier::truncate)]
            ((seed_hi >> 32) as u32),
        ])
    }

    #[inline]
    pub const fn seeded_u128(seed: u128) -> (res: Self)
        ensures
            res == DitherMode::Seeded([
                #[cfg_attr(verus_only, verifier::truncate)] (seed as u32),
                #[cfg_attr(verus_only, verifier::truncate)] ((seed >> 32u32) as u32),
                #[cfg_attr(verus_only, verifier::truncate)] ((seed >> 64u32) as u32),
                #[cfg_attr(verus_only, verifier::truncate)] ((seed >> 96u32) as u32),
            ]),
    {
        Self::Seeded([
            #[cfg_attr(verus_only, verifier::truncate)]
            (seed as u32),
            #[cfg_attr(verus_only, verifier::truncate)]
            ((seed >> 32) as u32),
            #[cfg_attr(verus_only, verifier::truncate)]
            ((seed >> 64) as u32),
            #[cfg_attr(verus_only, verifier::truncate)]
            ((seed >> 96) as u32),
        ])
    }

    #[inline]
    pub const fn seeded_with_relative_u128(seed: u128) -> (res: Self)
        ensures
            res == DitherMode::SeededWithRelative([
                #[cfg_attr(verus_only, verifier::truncate)] (seed as u32),
                #[cfg_attr(verus_only, verifier::truncate)] ((seed >> 32u32) as u32),
                #[cfg_attr(verus_only, verifier::truncate)] ((seed >> 64u32) as u32),
                #[cfg_attr(verus_only, verifier::truncate)] ((seed >> 96u32) as u32),
            ]),
    {
        Self::SeededWithRelative([
            #[cfg_attr(verus_only, verifier::truncate)]
            (seed as u32),
            #[cfg_attr(verus_only, verifier::truncate)]
            ((seed >> 32) as u32),
            #[cfg_attr(verus_only, verifier::truncate)]
            ((seed >> 64) as u32),
            #[cfg_attr(verus_only, verifier::truncate)]
            ((seed >> 96) as u32),
        ])
    }
}

/// Per-subchunk dither replay directive extracted from an `LPCodec1` chunk directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubchunkDither {
    /// Replay exact 128-bit `Threefry-4x32-12` sub-chunk key `sc_key` from an `0xA6` header.
    Key([u32; 4]),
    /// Sub-chunk was not `0xA6` inside a dithered chunk (or tiny `<= 36 B` chunk): re-encode
    /// losslessly (`recon == raw`) so off-lattice dithered remainder samples never shift.
    LosslessPassthrough,
    /// Sub-chunk was undithered (`DitherMode::None` or `lpcodec-micro`): re-encode with
    /// deterministic undithered quantization at the target `Tolerance`.
    Undithered,
}

/// Pack a 4-lane `[u32; 4]` dither key into a little-endian `u128` integer.
#[inline]
pub const fn pack_key_u128(k: [u32; 4]) -> (res: u128)
    ensures
        res == ((k[0] as u128)
            | ((k[1] as u128) << 32u32)
            | ((k[2] as u128) << 64u32)
            | ((k[3] as u128) << 96u32)),
{
    (k[0] as u128)
        | ((k[1] as u128) << 32)
        | ((k[2] as u128) << 64)
        | ((k[3] as u128) << 96)
}

#[inline]
pub(crate) fn resolve_tile_dither(
    dither_key_opt: Option<[u32; 4]>,
    sc_plan: Option<&[SubchunkDither]>,
    tile_idx: usize,
) -> (res: SubchunkDither)
    ensures
        sc_plan.is_none() ==> match dither_key_opt {
            Some(ck) => res == SubchunkDither::Key(derive_subchunk_key_spec(ck, tile_idx as u64)),
            None => res == SubchunkDither::Undithered,
        },
{
    match sc_plan {
        Some(plan) => {
            if tile_idx < plan.len() {
                plan[tile_idx]
            } else {
                SubchunkDither::LosslessPassthrough
            }
        }
        None => match dither_key_opt {
            Some(ck) => SubchunkDither::Key(derive_subchunk_key(ck, tile_idx as u64)),
            None => SubchunkDither::Undithered,
        },
    }
}

/// Sub-chunk outer tag (`0xA6`, `(0x29 << 2) | SC_MODE_RAW`), strictly disjoint from `SC_MODE_ALL_NODATA` (`0`),
/// `SC_MODE_CONSTANT` (`1`), `SC_MODE_RAW` (`0x02`), `SC_MODE_LP` (`3`), and invalid padding bytes like `0x06`.
pub const SC_TAG_DITHERED: u8 = 0xA6;

pub const DITHER_KIND_INT_ABS: u8 = 0;
pub const DITHER_KIND_FLOAT_ABS: u8 = 1;
pub const DITHER_KIND_FLOAT_REL: u8 = 2;

pub const DITHER_HEADER_BYTES: usize = 36;
pub const DOMAIN_SUBCHUNK_SPLIT: u32 = 0x4C50_4431; // "LPD1"
pub const DOMAIN_CHUNK_COORD: u32 = 0x4C50_434B; // "LPCK"

/// Untrusted OS CSPRNG + atomic chunk-nonce + fast sample digest hint for `DitherMode::Auto`.
/// Carries ZERO postconditions (`!ensures && !returns`): Verus soundness holds for ANY `[u32; 4]`.
#[cfg_attr(verus_only, verifier::external_body)]
pub(crate) fn auto_dither_key_hint(data: &[u8]) -> [u32; 4] {
    auto_dither_key_outside(data)
}

// =========================================================================
// 1. Formally Verified `Threefry-4x32-12` CBRNG (Zero Multiplications, Pure ARX)
// =========================================================================

pub open spec fn rotl32_spec(x: u32, r: u32) -> u32 {
    (x << r) | (x >> sub(32u32, r))
}

#[inline]
fn rotl32(x: u32, r: u32) -> (res: u32)
    requires
        1 <= r < 32,
    ensures
        res == rotl32_spec(x, r),
{
    let sh = 32 - r;
    (x << r) | (x >> sh)
}

#[inline]
fn add32(a: u32, b: u32) -> (res: u32)
    ensures
        res == add(a, b),
{
    let r = a.wrapping_add(b);
    proof {
        assert(a.wrapping_add(b) == add(a, b)) by (bit_vector);
    }
    r
}

/// Opaque scalar-word core of `Threefry-4x32-12` (so any `[u32; 4]` with equal elements reduces
/// definitionally to the exact same `threefry4x32_12_words_spec(...)` term without array axioms).
#[verifier::opaque]
pub open spec fn threefry4x32_12_words_spec(
    ks0: u32,
    ks1: u32,
    ks2: u32,
    ks3: u32,
    c0_in: u32,
    c1_in: u32,
    c2_in: u32,
    c3_in: u32,
) -> [u32; 4] {
    let ks4: u32 = ks0 ^ ks1 ^ ks2 ^ ks3 ^ 0x1BD1_1BDAu32;

    let x0_0 = add(c0_in, ks0);
    let x1_0 = add(c1_in, ks1);
    let x2_0 = add(c2_in, ks2);
    let x3_0 = add(c3_in, ks3);

    // Rounds 0..3: (10,26), (11,21), (13,27), (23,5) + InjectKey(1)
    let a0 = add(x0_0, x1_0); let b0 = rotl32_spec(x1_0, 10) ^ a0;
    let c0 = add(x2_0, x3_0); let d0 = rotl32_spec(x3_0, 26) ^ c0;
    let a1 = add(a0, d0);     let d1 = rotl32_spec(d0, 11) ^ a1;
    let c1 = add(c0, b0);     let b1 = rotl32_spec(b0, 21) ^ c1;
    let a2 = add(a1, b1);     let b2 = rotl32_spec(b1, 13) ^ a2;
    let c2 = add(c1, d1);     let d2 = rotl32_spec(d1, 27) ^ c2;
    let a3 = add(a2, d2);     let d3 = rotl32_spec(d2, 23) ^ a3;
    let c3 = add(c2, b2);     let b3 = rotl32_spec(b2, 5) ^ c3;
    let x0_4 = add(a3, ks1);
    let x1_4 = add(b3, ks2);
    let x2_4 = add(c3, ks3);
    let x3_4 = add(add(d3, ks4), 1u32);

    // Rounds 4..7: (6,20), (17,11), (25,10), (18,20) + InjectKey(2)
    let a4 = add(x0_4, x1_4); let b4 = rotl32_spec(x1_4, 6) ^ a4;
    let c4 = add(x2_4, x3_4); let d4 = rotl32_spec(x3_4, 20) ^ c4;
    let a5 = add(a4, d4);     let d5 = rotl32_spec(d4, 17) ^ a5;
    let c5 = add(c4, b4);     let b5 = rotl32_spec(b4, 11) ^ c5;
    let a6 = add(a5, b5);     let b6 = rotl32_spec(b5, 25) ^ a6;
    let c6 = add(c5, d5);     let d6 = rotl32_spec(d5, 10) ^ c6;
    let a7 = add(a6, d6);     let d7 = rotl32_spec(d6, 18) ^ a7;
    let c7 = add(c6, b6);     let b7 = rotl32_spec(b6, 20) ^ c7;
    let x0_8 = add(a7, ks2);
    let x1_8 = add(b7, ks3);
    let x2_8 = add(c7, ks4);
    let x3_8 = add(add(d7, ks0), 2u32);

    // Rounds 8..11: (10,26), (11,21), (13,27), (23,5) + InjectKey(3)
    let a8 = add(x0_8, x1_8);  let b8 = rotl32_spec(x1_8, 10) ^ a8;
    let c8 = add(x2_8, x3_8);  let d8 = rotl32_spec(x3_8, 26) ^ c8;
    let a9 = add(a8, d8);      let d9 = rotl32_spec(d8, 11) ^ a9;
    let c9 = add(c8, b8);      let b9 = rotl32_spec(b8, 21) ^ c9;
    let a10 = add(a9, b9);     let b10 = rotl32_spec(b9, 13) ^ a10;
    let c10 = add(c9, d9);     let d10 = rotl32_spec(d9, 27) ^ c10;
    let a11 = add(a10, d10);   let d11 = rotl32_spec(d10, 23) ^ a11;
    let c11 = add(c10, b10);   let b11 = rotl32_spec(b10, 5) ^ c11;
    let out0 = add(a11, ks3);
    let out1 = add(b11, ks4);
    let out2 = add(c11, ks0);
    let out3 = add(add(d11, ks1), 3u32);

    [out0, out1, out2, out3]
}

/// Pure mathematical specification of `Threefry-4x32-12` (Salmon et al., SC 2011 / Random123 `R_32x4`).
pub open spec fn threefry4x32_12_spec(key: [u32; 4], ctr: [u32; 4]) -> [u32; 4] {
    threefry4x32_12_words_spec(key[0], key[1], key[2], key[3], ctr[0], ctr[1], ctr[2], ctr[3])
}

/// Inverse of one `Threefry` ARX mix step `(a' = add(x, y), b' = rotl32(y, r) ^ a')`.
pub open spec fn unmix_spec(a_out: u32, b_out: u32, r: u32) -> (u32, u32) {
    let y = rotl32_spec(b_out ^ a_out, sub(32u32, r));
    let x = sub(a_out, y);
    (x, y)
}

proof fn lemma_mix_unmix_inverse(x: u32, y: u32, r: u32)
    requires
        1 <= r < 32,
    ensures
        ({
            let a_out = add(x, y);
            let b_out = rotl32_spec(y, r) ^ a_out;
            unmix_spec(a_out, b_out, r) == (x, y)
        }),
{
    assert({
        let a_out = add(x, y);
        let b_out = rotl32_spec(y, r) ^ a_out;
        let y_rec = rotl32_spec(b_out ^ a_out, sub(32u32, r));
        let x_rec = sub(a_out, y_rec);
        x_rec == x && y_rec == y
    }) by (bit_vector)
        requires 1u32 <= r && r < 32u32;
}

proof fn lemma_sub_add32_cancel(a: u32, b: u32)
    ensures
        sub(add(a, b), b) == a,
{
    assert(sub(add(a, b), b) == a) by (bit_vector);
}

/// Exact inverse block cipher of `threefry4x32_12_words_spec` (used to deductively prove
/// 128-bit permutation bijectivity and 0% intra-chunk key/counter collisions).
#[verifier::opaque]
pub open spec fn threefry4x32_12_inv_words_spec(
    ks0: u32,
    ks1: u32,
    ks2: u32,
    ks3: u32,
    out0: u32,
    out1: u32,
    out2: u32,
    out3: u32,
) -> [u32; 4] {
    let ks4: u32 = ks0 ^ ks1 ^ ks2 ^ ks3 ^ 0x1BD1_1BDAu32;

    // Invert InjectKey(3) + Rounds 11..8: (23,5), (13,27), (11,21), (10,26)
    let a11 = sub(out0, ks3);
    let b11 = sub(out1, ks4);
    let c11 = sub(out2, ks0);
    let d11 = sub(sub(out3, 3u32), ks1);
    let (a10, d10) = unmix_spec(a11, d11, 23);
    let (c10, b10) = unmix_spec(c11, b11, 5);
    let (a9, b9) = unmix_spec(a10, b10, 13);
    let (c9, d9) = unmix_spec(c10, d10, 27);
    let (a8, d8) = unmix_spec(a9, d9, 11);
    let (c8, b8) = unmix_spec(c9, b9, 21);
    let (x0_8, x1_8) = unmix_spec(a8, b8, 10);
    let (x2_8, x3_8) = unmix_spec(c8, d8, 26);

    // Invert InjectKey(2) + Rounds 7..4: (18,20), (25,10), (17,11), (6,20)
    let a7 = sub(x0_8, ks2);
    let b7 = sub(x1_8, ks3);
    let c7 = sub(x2_8, ks4);
    let d7 = sub(sub(x3_8, 2u32), ks0);
    let (a6, d6) = unmix_spec(a7, d7, 18);
    let (c6, b6) = unmix_spec(c7, b7, 20);
    let (a5, b5) = unmix_spec(a6, b6, 25);
    let (c5, d5) = unmix_spec(c6, d6, 10);
    let (a4, d4) = unmix_spec(a5, d5, 17);
    let (c4, b4) = unmix_spec(c5, b5, 11);
    let (x0_4, x1_4) = unmix_spec(a4, b4, 6);
    let (x2_4, x3_4) = unmix_spec(c4, d4, 20);

    // Invert InjectKey(1) + Rounds 3..0: (23,5), (13,27), (11,21), (10,26) + InjectKey(0)
    let a3 = sub(x0_4, ks1);
    let b3 = sub(x1_4, ks2);
    let c3 = sub(x2_4, ks3);
    let d3 = sub(sub(x3_4, 1u32), ks4);
    let (a2, d2) = unmix_spec(a3, d3, 23);
    let (c2, b2) = unmix_spec(c3, b3, 5);
    let (a1, b1) = unmix_spec(a2, b2, 13);
    let (c1, d1) = unmix_spec(c2, d2, 27);
    let (a0, d0) = unmix_spec(a1, d1, 11);
    let (c0, b0) = unmix_spec(c1, b1, 21);
    let (x0_0, x1_0) = unmix_spec(a0, b0, 10);
    let (x2_0, x3_0) = unmix_spec(c0, d0, 26);

    [sub(x0_0, ks0), sub(x1_0, ks1), sub(x2_0, ks2), sub(x3_0, ks3)]
}

pub open spec fn threefry4x32_12_inv_spec(key: [u32; 4], out: [u32; 4]) -> [u32; 4] {
    threefry4x32_12_inv_words_spec(key[0], key[1], key[2], key[3], out[0], out[1], out[2], out[3])
}

/// Proxy 4 (Core Permutation Theorem): `Threefry-4x32-12(key, .)` has an exact left inverse on all
/// 128-bit counters, proving it is a bijection on `[u32; 4]`.
pub proof fn lemma_threefry4x32_12_inv_of_fwd(key: [u32; 4], ctr: [u32; 4])
    ensures
        threefry4x32_12_inv_spec(key, threefry4x32_12_spec(key, ctr)) == ctr,
{
    reveal(threefry4x32_12_words_spec);
    reveal(threefry4x32_12_inv_words_spec);
    let (ks0, ks1, ks2, ks3) = (key[0], key[1], key[2], key[3]);
    let ks4: u32 = ks0 ^ ks1 ^ ks2 ^ ks3 ^ 0x1BD1_1BDAu32;

    let x0_0 = add(ctr[0], ks0);
    let x1_0 = add(ctr[1], ks1);
    let x2_0 = add(ctr[2], ks2);
    let x3_0 = add(ctr[3], ks3);

    let a0 = add(x0_0, x1_0); let b0 = rotl32_spec(x1_0, 10) ^ a0;
    let c0 = add(x2_0, x3_0); let d0 = rotl32_spec(x3_0, 26) ^ c0;
    let a1 = add(a0, d0);     let d1 = rotl32_spec(d0, 11) ^ a1;
    let c1 = add(c0, b0);     let b1 = rotl32_spec(b0, 21) ^ c1;
    let a2 = add(a1, b1);     let b2 = rotl32_spec(b1, 13) ^ a2;
    let c2 = add(c1, d1);     let d2 = rotl32_spec(d1, 27) ^ c2;
    let a3 = add(a2, d2);     let d3 = rotl32_spec(d2, 23) ^ a3;
    let c3 = add(c2, b2);     let b3 = rotl32_spec(b2, 5) ^ c3;
    let x0_4 = add(a3, ks1);
    let x1_4 = add(b3, ks2);
    let x2_4 = add(c3, ks3);
    let x3_4 = add(add(d3, ks4), 1u32);

    let a4 = add(x0_4, x1_4); let b4 = rotl32_spec(x1_4, 6) ^ a4;
    let c4 = add(x2_4, x3_4); let d4 = rotl32_spec(x3_4, 20) ^ c4;
    let a5 = add(a4, d4);     let d5 = rotl32_spec(d4, 17) ^ a5;
    let c5 = add(c4, b4);     let b5 = rotl32_spec(b4, 11) ^ c5;
    let a6 = add(a5, b5);     let b6 = rotl32_spec(b5, 25) ^ a6;
    let c6 = add(c5, d5);     let d6 = rotl32_spec(d5, 10) ^ c6;
    let a7 = add(a6, d6);     let d7 = rotl32_spec(d6, 18) ^ a7;
    let c7 = add(c6, b6);     let b7 = rotl32_spec(b6, 20) ^ c7;
    let x0_8 = add(a7, ks2);
    let x1_8 = add(b7, ks3);
    let x2_8 = add(c7, ks4);
    let x3_8 = add(add(d7, ks0), 2u32);

    let a8 = add(x0_8, x1_8);  let b8 = rotl32_spec(x1_8, 10) ^ a8;
    let c8 = add(x2_8, x3_8);  let d8 = rotl32_spec(x3_8, 26) ^ c8;
    let a9 = add(a8, d8);      let d9 = rotl32_spec(d8, 11) ^ a9;
    let c9 = add(c8, b8);      let b9 = rotl32_spec(b8, 21) ^ c9;
    let a10 = add(a9, b9);     let b10 = rotl32_spec(b9, 13) ^ a10;
    let c10 = add(c9, d9);     let d10 = rotl32_spec(d9, 27) ^ c10;

    lemma_sub_add32_cancel(add(a10, d10), ks3);
    lemma_sub_add32_cancel(rotl32_spec(b10, 5) ^ add(c10, b10), ks4);
    lemma_sub_add32_cancel(add(c10, b10), ks0);
    lemma_sub_add32_cancel(add(rotl32_spec(d10, 23) ^ add(a10, d10), ks1), 3u32);
    lemma_sub_add32_cancel(rotl32_spec(d10, 23) ^ add(a10, d10), ks1);
    lemma_mix_unmix_inverse(a10, d10, 23);
    lemma_mix_unmix_inverse(c10, b10, 5);
    lemma_mix_unmix_inverse(a9, b9, 13);
    lemma_mix_unmix_inverse(c9, d9, 27);
    lemma_mix_unmix_inverse(a8, d8, 11);
    lemma_mix_unmix_inverse(c8, b8, 21);
    lemma_mix_unmix_inverse(x0_8, x1_8, 10);
    lemma_mix_unmix_inverse(x2_8, x3_8, 26);

    lemma_sub_add32_cancel(a7, ks2);
    lemma_sub_add32_cancel(b7, ks3);
    lemma_sub_add32_cancel(c7, ks4);
    lemma_sub_add32_cancel(add(d7, ks0), 2u32);
    lemma_sub_add32_cancel(d7, ks0);
    lemma_mix_unmix_inverse(a6, d6, 18);
    lemma_mix_unmix_inverse(c6, b6, 20);
    lemma_mix_unmix_inverse(a5, b5, 25);
    lemma_mix_unmix_inverse(c5, d5, 10);
    lemma_mix_unmix_inverse(a4, d4, 17);
    lemma_mix_unmix_inverse(c4, b4, 11);
    lemma_mix_unmix_inverse(x0_4, x1_4, 6);
    lemma_mix_unmix_inverse(x2_4, x3_4, 20);

    lemma_sub_add32_cancel(a3, ks1);
    lemma_sub_add32_cancel(b3, ks2);
    lemma_sub_add32_cancel(c3, ks3);
    lemma_sub_add32_cancel(add(d3, ks4), 1u32);
    lemma_sub_add32_cancel(d3, ks4);
    lemma_mix_unmix_inverse(a2, d2, 23);
    lemma_mix_unmix_inverse(c2, b2, 5);
    lemma_mix_unmix_inverse(a1, b1, 13);
    lemma_mix_unmix_inverse(c1, d1, 27);
    lemma_mix_unmix_inverse(a0, d0, 11);
    lemma_mix_unmix_inverse(c0, b0, 21);
    lemma_mix_unmix_inverse(x0_0, x1_0, 10);
    lemma_mix_unmix_inverse(x2_0, x3_0, 26);

    lemma_sub_add32_cancel(ctr[0], ks0);
    lemma_sub_add32_cancel(ctr[1], ks1);
    lemma_sub_add32_cancel(ctr[2], ks2);
    lemma_sub_add32_cancel(ctr[3], ks3);
}

pub proof fn lemma_threefry4x32_12_injective(key: [u32; 4], c1: [u32; 4], c2: [u32; 4])
    requires
        c1 != c2,
    ensures
        threefry4x32_12_spec(key, c1) != threefry4x32_12_spec(key, c2),
{
    if threefry4x32_12_spec(key, c1) == threefry4x32_12_spec(key, c2) {
        lemma_threefry4x32_12_inv_of_fwd(key, c1);
        lemma_threefry4x32_12_inv_of_fwd(key, c2);
    }
}

/// Proxy 4 (Intra-Chunk Subchunk Key Injectivity): distinct `tile_id`s in a chunk NEVER share an `sc_key`.
pub proof fn lemma_derive_subchunk_key_injective(chunk_key: [u32; 4], t1: u64, t2: u64)
    requires
        t1 != t2,
    ensures
        derive_subchunk_key_spec(chunk_key, t1) != derive_subchunk_key_spec(chunk_key, t2),
{
    assert(t1 != t2 ==> ((t1 as u32) != (t2 as u32) || ((t1 >> 32u64) as u32) != ((t2 >> 32u64) as u32)))
        by (bit_vector);
    let c1 = [t1 as u32, (t1 >> 32u64) as u32, DOMAIN_SUBCHUNK_SPLIT, 0u32];
    let c2 = [t2 as u32, (t2 >> 32u64) as u32, DOMAIN_SUBCHUNK_SPLIT, 0u32];
    assert(c1 != c2);
    lemma_threefry4x32_12_injective(chunk_key, c1, c2);
}

/// Verified FPU-free `Threefry-4x32-12` block function (zero `requires`, safe for all `[u32; 4]`).
#[inline]
pub fn threefry4x32_12(key: [u32; 4], ctr: [u32; 4]) -> (out: [u32; 4])
    ensures
        out == threefry4x32_12_spec(key, ctr),
{
    proof { reveal(threefry4x32_12_words_spec); }
    let ks0 = key[0];
    let ks1 = key[1];
    let ks2 = key[2];
    let ks3 = key[3];
    let ks4: u32 = ks0 ^ ks1 ^ ks2 ^ ks3 ^ 0x1BD1_1BDAu32;

    let mut x0 = add32(ctr[0], ks0);
    let mut x1 = add32(ctr[1], ks1);
    let mut x2 = add32(ctr[2], ks2);
    let mut x3 = add32(ctr[3], ks3);

    // Rounds 0..3
    x0 = add32(x0, x1); x1 = rotl32(x1, 10) ^ x0;
    x2 = add32(x2, x3); x3 = rotl32(x3, 26) ^ x2;
    x0 = add32(x0, x3); x3 = rotl32(x3, 11) ^ x0;
    x2 = add32(x2, x1); x1 = rotl32(x1, 21) ^ x2;
    x0 = add32(x0, x1); x1 = rotl32(x1, 13) ^ x0;
    x2 = add32(x2, x3); x3 = rotl32(x3, 27) ^ x2;
    x0 = add32(x0, x3); x3 = rotl32(x3, 23) ^ x0;
    x2 = add32(x2, x1); x1 = rotl32(x1, 5) ^ x2;
    x0 = add32(x0, ks1);
    x1 = add32(x1, ks2);
    x2 = add32(x2, ks3);
    x3 = add32(add32(x3, ks4), 1);

    // Rounds 4..7
    x0 = add32(x0, x1); x1 = rotl32(x1, 6) ^ x0;
    x2 = add32(x2, x3); x3 = rotl32(x3, 20) ^ x2;
    x0 = add32(x0, x3); x3 = rotl32(x3, 17) ^ x0;
    x2 = add32(x2, x1); x1 = rotl32(x1, 11) ^ x2;
    x0 = add32(x0, x1); x1 = rotl32(x1, 25) ^ x0;
    x2 = add32(x2, x3); x3 = rotl32(x3, 10) ^ x2;
    x0 = add32(x0, x3); x3 = rotl32(x3, 18) ^ x0;
    x2 = add32(x2, x1); x1 = rotl32(x1, 20) ^ x2;
    x0 = add32(x0, ks2);
    x1 = add32(x1, ks3);
    x2 = add32(x2, ks4);
    x3 = add32(add32(x3, ks0), 2);

    // Rounds 8..11
    x0 = add32(x0, x1); x1 = rotl32(x1, 10) ^ x0;
    x2 = add32(x2, x3); x3 = rotl32(x3, 26) ^ x2;
    x0 = add32(x0, x3); x3 = rotl32(x3, 11) ^ x0;
    x2 = add32(x2, x1); x1 = rotl32(x1, 21) ^ x2;
    x0 = add32(x0, x1); x1 = rotl32(x1, 13) ^ x0;
    x2 = add32(x2, x3); x3 = rotl32(x3, 27) ^ x2;
    x0 = add32(x0, x3); x3 = rotl32(x3, 23) ^ x0;
    x2 = add32(x2, x1); x1 = rotl32(x1, 5) ^ x2;
    x0 = add32(x0, ks3);
    x1 = add32(x1, ks4);
    x2 = add32(x2, ks0);
    x3 = add32(add32(x3, ks1), 3);

    [x0, x1, x2, x3]
}

/// Derive a deterministic, collision-resistant 128-bit Zarr chunk key from `(dataset_seed, chunk_coords)`
/// via `Threefry-4x32-12` domain-separated folding (zero `requires`, safe for arbitrary ND chunk grids).
/// Using `DitherMode::Seeded(derive_chunk_key(seed, &coords))` gives 100% reproducible dither across
/// parallel/distributed Zarr workers while guaranteeing independent keys even on identical constant chunks!
pub fn derive_chunk_key(dataset_seed: u128, chunk_coords: &[u64]) -> (chunk_key: u128) {
    #[cfg_attr(verus_only, verifier::truncate)]
    let k0 = dataset_seed as u32;
    #[cfg_attr(verus_only, verifier::truncate)]
    let k1 = (dataset_seed >> 32u128) as u32;
    #[cfg_attr(verus_only, verifier::truncate)]
    let k2 = (dataset_seed >> 64u128) as u32;
    #[cfg_attr(verus_only, verifier::truncate)]
    let k3 = (dataset_seed >> 96u128) as u32;
    #[cfg_attr(verus_only, verifier::truncate)]
    let ndim_u32 = chunk_coords.len() as u32;
    let mut state = threefry4x32_12([k0, k1, k2, k3], [ndim_u32, 0u32, DOMAIN_CHUNK_COORD, 0u32]);
    let mut d: usize = 0;
    while d < chunk_coords.len()
        invariant
            0 <= d <= chunk_coords@.len(),
        decreases chunk_coords@.len() - d,
    {
        let c = chunk_coords[d];
        #[cfg_attr(verus_only, verifier::truncate)]
        let c_lo = c as u32;
        #[cfg_attr(verus_only, verifier::truncate)]
        let c_hi = (c >> 32u64) as u32;
        #[cfg_attr(verus_only, verifier::truncate)]
        let axis_u32 = d as u32;
        state = threefry4x32_12(state, [c_lo, c_hi, DOMAIN_CHUNK_COORD, axis_u32.wrapping_add(1u32)]);
        d += 1;
    }
    (state[0] as u128)
        | ((state[1] as u128) << 32u128)
        | ((state[2] as u128) << 64u128)
        | ((state[3] as u128) << 96u128)
}

/// Pure spec for `derive_subchunk_key(chunk_key, tile_id)`.
pub open spec fn derive_subchunk_key_spec(chunk_key: [u32; 4], tile_id: u64) -> [u32; 4] {
    threefry4x32_12_spec(
        chunk_key,
        [tile_id as u32, (tile_id >> 32u64) as u32, DOMAIN_SUBCHUNK_SPLIT, 0u32],
    )
}

/// Derive a unique 128-bit sub-chunk key from `(chunk_key, tile_id)` via `Threefry-4x32-12`.
/// Because `Threefry-4x32-12(chunk_key, .)` is a bijection on 128-bit counters, distinct `tile_id`s
/// within a chunk are mathematically guaranteed to have distinct 128-bit sub-chunk keys!
#[inline]
pub fn derive_subchunk_key(chunk_key: [u32; 4], tile_id: u64) -> (sc_key: [u32; 4])
    ensures
        sc_key == derive_subchunk_key_spec(chunk_key, tile_id),
        sc_key == threefry4x32_12_spec(
            chunk_key,
            [tile_id as u32, (tile_id >> 32u64) as u32, DOMAIN_SUBCHUNK_SPLIT, 0u32],
        ),
{
    #[cfg_attr(verus_only, verifier::truncate)]
    let t_lo = tile_id as u32;
    #[cfg_attr(verus_only, verifier::truncate)]
    let t_hi = (tile_id >> 32u64) as u32;
    threefry4x32_12(chunk_key, [t_lo, t_hi, DOMAIN_SUBCHUNK_SPLIT, 0u32])
}

/// Pure spec: 64-bit pseudorandom word for unpermuted sub-chunk element `idx` (`2` elements per
/// `Threefry-4x32-12` block, `16` elements per `x8` SIMD batch).
pub open spec fn dither_u64_at_spec(sc_key: [u32; 4], idx: nat) -> u64 {
    let idx_u64: u64 = idx as u64;
    let blk: u64 = idx_u64 >> 1u64;
    let blk_lo: u32 = blk as u32;
    let blk_hi: u32 = (blk >> 32u64) as u32;
    let out = threefry4x32_12_spec(sc_key, [blk_lo, blk_hi, 0u32, 0u32]);
    if (idx_u64 & 1u64) == 0u64 {
        (out[0] as u64) | ((out[1] as u64) << 32u64)
    } else {
        (out[2] as u64) | ((out[3] as u64) << 32u64)
    }
}

#[inline]
pub(crate) fn dither_u64_at(sc_key: [u32; 4], idx: usize) -> (res: u64)
    ensures
        res == dither_u64_at_spec(sc_key, idx as nat),
{
    let idx_u64: u64 = idx as u64;
    let blk: u64 = idx_u64 >> 1;
    #[cfg_attr(verus_only, verifier::truncate)]
    let blk_lo: u32 = blk as u32;
    #[cfg_attr(verus_only, verifier::truncate)]
    let blk_hi: u32 = (blk >> 32) as u32;
    let out = threefry4x32_12(sc_key, [blk_lo, blk_hi, 0, 0]);
    if (idx_u64 & 1) == 0 {
        (out[0] as u64) | ((out[1] as u64) << 32)
    } else {
        (out[2] as u64) | ((out[3] as u64) << 32)
    }
}

/// Vectorizable 8-lane SoA `Threefry-4x32-12` mix step (`a += b; b = rotl(b, r) ^ a`).
#[inline]
fn mix_x8(a: &mut [u32; 8], b: &mut [u32; 8], r: u32)
    requires
        1 <= r < 32,
    ensures
        forall|l: int| 0 <= l < 8 ==> (
            final(a)@[l] == add(old(a)@[l], old(b)@[l])
            && final(b)@[l] == (rotl32_spec(old(b)@[l], r) ^ final(a)@[l])
        ),
{
    let mut l: usize = 0;
    while l < 8
        invariant
            0 <= l <= 8,
            1 <= r < 32,
            forall|j: int| 0 <= j < l ==> (
                a@[j] == add(old(a)@[j], old(b)@[j])
                && b@[j] == (rotl32_spec(old(b)@[j], r) ^ a@[j])
            ),
            forall|j: int| l <= j < 8 ==> a@[j] == old(a)@[j] && b@[j] == old(b)@[j],
        decreases 8 - l,
    {
        let ai = add32(a[l], b[l]);
        let bi = rotl32(b[l], r) ^ ai;
        a[l] = ai;
        b[l] = bi;
        l += 1;
    }
}

#[inline]
fn add_key_x8(x: &mut [u32; 8], k: u32)
    ensures
        forall|l: int| 0 <= l < 8 ==> final(x)@[l] == add(old(x)@[l], k),
{
    let mut l: usize = 0;
    while l < 8
        invariant
            0 <= l <= 8,
            forall|j: int| 0 <= j < l ==> x@[j] == add(old(x)@[j], k),
            forall|j: int| l <= j < 8 ==> x@[j] == old(x)@[j],
        decreases 8 - l,
    {
        x[l] = add32(x[l], k);
        l += 1;
    }
}

/// Verified SIMD/AVX2-vectorizable 8-block (`16`-element) `Threefry-4x32-12` keystream batch.
/// Proved bit-for-bit identical lane-by-lane to `dither_u64_at_spec(sc_key, base_idx + j)` for all `j in 0..16`!
#[inline]
pub(crate) fn dither_u64_x16(sc_key: [u32; 4], base_idx: usize) -> (out16: [u64; 16])
    requires
        (base_idx & 15usize) == 0usize,
        (base_idx as nat) + 16 <= usize::MAX as nat,
    ensures
        forall|j: int| 0 <= j < 16 ==> #[trigger] out16@[j] == dither_u64_at_spec(sc_key, (base_idx as nat) + (j as nat)),
{
    let ks0 = sc_key[0];
    let ks1 = sc_key[1];
    let ks2 = sc_key[2];
    let ks3 = sc_key[3];
    let ks4: u32 = ks0 ^ ks1 ^ ks2 ^ ks3 ^ 0x1BD1_1BDAu32;

    let blk0: u64 = (base_idx as u64) >> 1;
    let mut x0: [u32; 8] = [0u32; 8];
    let mut x1: [u32; 8] = [0u32; 8];
    let mut x2: [u32; 8] = [ks2; 8];
    let mut x3: [u32; 8] = [ks3; 8];
    let mut l: usize = 0;
    while l < 8
        invariant
            0 <= l <= 8,
            (base_idx & 15usize) == 0usize,
            (base_idx as nat) + 16 <= usize::MAX as nat,
            blk0 == ((base_idx as u64) >> 1u64),
            forall|j: int| #![trigger x0@[j]] #![trigger x1@[j]] 0 <= j < l ==> ({
                let bj: u64 = (blk0 + (j as u64)) as u64;
                x0@[j] == add(bj as u32, ks0)
                && x1@[j] == add((bj >> 32u64) as u32, ks1)
            }),
            forall|j: int| 0 <= j < 8 ==> x2@[j] == ks2 && x3@[j] == ks3,
        decreases 8 - l,
    {
        proof {
            assert((blk0 as nat) + (l as nat) < u64::MAX as nat) by (bit_vector)
                requires blk0 == ((base_idx as u64) >> 1u64), (l as u64) < 8u64;
        }
        let b: u64 = blk0 + (l as u64);
        #[cfg_attr(verus_only, verifier::truncate)]
        let b_lo: u32 = b as u32;
        #[cfg_attr(verus_only, verifier::truncate)]
        let b_hi: u32 = (b >> 32) as u32;
        x0[l] = add32(b_lo, ks0);
        x1[l] = add32(b_hi, ks1);
        l += 1;
    }

    // Rounds 0..3
    mix_x8(&mut x0, &mut x1, 10);
    mix_x8(&mut x2, &mut x3, 26);
    mix_x8(&mut x0, &mut x3, 11);
    mix_x8(&mut x2, &mut x1, 21);
    mix_x8(&mut x0, &mut x1, 13);
    mix_x8(&mut x2, &mut x3, 27);
    mix_x8(&mut x0, &mut x3, 23);
    mix_x8(&mut x2, &mut x1, 5);
    add_key_x8(&mut x0, ks1);
    add_key_x8(&mut x1, ks2);
    add_key_x8(&mut x2, ks3);
    add_key_x8(&mut x3, ks4);
    add_key_x8(&mut x3, 1);

    // Rounds 4..7
    mix_x8(&mut x0, &mut x1, 6);
    mix_x8(&mut x2, &mut x3, 20);
    mix_x8(&mut x0, &mut x3, 17);
    mix_x8(&mut x2, &mut x1, 11);
    mix_x8(&mut x0, &mut x1, 25);
    mix_x8(&mut x2, &mut x3, 10);
    mix_x8(&mut x0, &mut x3, 18);
    mix_x8(&mut x2, &mut x1, 20);
    add_key_x8(&mut x0, ks2);
    add_key_x8(&mut x1, ks3);
    add_key_x8(&mut x2, ks4);
    add_key_x8(&mut x3, ks0);
    add_key_x8(&mut x3, 2);

    // Rounds 8..11
    mix_x8(&mut x0, &mut x1, 10);
    mix_x8(&mut x2, &mut x3, 26);
    mix_x8(&mut x0, &mut x3, 11);
    mix_x8(&mut x2, &mut x1, 21);
    mix_x8(&mut x0, &mut x1, 13);
    mix_x8(&mut x2, &mut x3, 27);
    mix_x8(&mut x0, &mut x3, 23);
    mix_x8(&mut x2, &mut x1, 5);
    add_key_x8(&mut x0, ks3);
    add_key_x8(&mut x1, ks4);
    add_key_x8(&mut x2, ks0);
    add_key_x8(&mut x3, ks1);
    add_key_x8(&mut x3, 3);

    proof {
        reveal(threefry4x32_12_words_spec);
        assert forall|lane: int| #![trigger x0@[lane]] 0 <= lane < 8 implies ({
            let bj: u64 = (blk0 + (lane as u64)) as u64;
            let sp = threefry4x32_12_spec(sc_key, [bj as u32, (bj >> 32u64) as u32, 0u32, 0u32]);
            x0@[lane] == sp[0] && x1@[lane] == sp[1] && x2@[lane] == sp[2] && x3@[lane] == sp[3]
        }) by {
            assert(add(0u32, ks2) == ks2 && add(0u32, ks3) == ks3) by (bit_vector);
        };
    }

    let mut out16: [u64; 16] = [0u64; 16];
    let mut p: usize = 0;
    while p < 8
        invariant
            0 <= p <= 8,
            (base_idx & 15usize) == 0usize,
            (base_idx as nat) + 16 <= usize::MAX as nat,
            blk0 == ((base_idx as u64) >> 1u64),
            forall|lane: int| #![trigger x0@[lane]] 0 <= lane < 8 ==> ({
                let bj: u64 = (blk0 + (lane as u64)) as u64;
                let sp = threefry4x32_12_spec(sc_key, [bj as u32, (bj >> 32u64) as u32, 0u32, 0u32]);
                x0@[lane] == sp[0] && x1@[lane] == sp[1] && x2@[lane] == sp[2] && x3@[lane] == sp[3]
            }),
            forall|j: int| 0 <= j < 2 * (p as int) ==>
                #[trigger] out16@[j] == dither_u64_at_spec(sc_key, (base_idx as nat) + (j as nat)),
        decreases 8 - p,
    {
        let w_even: u64 = (x0[p] as u64) | ((x1[p] as u64) << 32);
        let w_odd: u64 = (x2[p] as u64) | ((x3[p] as u64) << 32);
        out16[2 * p] = w_even;
        out16[2 * p + 1] = w_odd;
        proof {
            let b_u64 = base_idx as u64;
            let p_u64 = p as u64;
            let i_even: u64 = add(b_u64, mul(2u64, p_u64));
            let i_odd: u64 = add(i_even, 1u64);
            assert(
                (i_even >> 1u64) == add(blk0, p_u64)
                && (i_even & 1u64) == 0u64
                && (i_odd >> 1u64) == add(blk0, p_u64)
                && (i_odd & 1u64) == 1u64
            ) by (bit_vector)
                requires (b_u64 & 15u64) == 0u64, b_u64 <= 0xFFFF_FFFF_FFFF_FFEFu64,
                         blk0 == (b_u64 >> 1u64), p_u64 < 8u64,
                         i_even == add(b_u64, mul(2u64, p_u64)), i_odd == add(i_even, 1u64);
        }
        p += 1;
    }
    out16
}

/// 16-element (`x8` `Threefry-4x32-12`) buffered dither keystream cache for encode/decode loops.
struct DitherStream16 {
    sc_key: [u32; 4],
    buf: [u64; 16],
    base: usize,
    loaded: bool,
}

impl DitherStream16 {
    closed spec fn wf(&self, key: [u32; 4]) -> bool {
        self.sc_key == key
        && (self.loaded ==> (
            (self.base & 15usize) == 0usize
            && forall|j: int| 0 <= j < 16 ==> #[trigger] self.buf@[j] == dither_u64_at_spec(key, (self.base as nat) + (j as nat))
        ))
    }

    #[inline]
    fn new(sc_key: [u32; 4]) -> (res: Self)
        ensures
            res.wf(sc_key),
    {
        Self {
            sc_key,
            buf: [0u64; 16],
            base: 0,
            loaded: false,
        }
    }

    #[inline]
    fn get(&mut self, idx: usize) -> (r64: u64)
        requires
            old(self).wf(old(self).sc_key),
        ensures
            final(self).sc_key == old(self).sc_key,
            final(self).wf(old(self).sc_key),
            r64 == dither_u64_at_spec(old(self).sc_key, idx as nat),
    {
        let blk_base: usize = idx & !15usize;
        let lane: usize = idx & 15usize;
        proof {
            assert(
                (blk_base & 15usize) == 0usize
                && lane < 16usize
                && (blk_base as nat) + (lane as nat) == (idx as nat)
            ) by (bit_vector)
                requires blk_base == (idx & !15usize), lane == (idx & 15usize);
        }
        if blk_base <= usize::MAX - 16 {
            if !self.loaded || self.base != blk_base {
                self.buf = dither_u64_x16(self.sc_key, blk_base);
                self.base = blk_base;
                self.loaded = true;
            }
            self.buf[lane]
        } else {
            dither_u64_at(self.sc_key, idx)
        }
    }
}

// =========================================================================
// 2. Pure-Integer FPU-Free Dither Samplers & Dequantizers (Spec + Exec)
// =========================================================================

/// Branchless, division-free, loop-free odd-step integer dither in `[-k, +k]` (`step = 2k + 1 >= 3`).
pub open spec fn dither_int_mulhi64_spec(r64: u64, step: u64) -> i64 {
    let u: u64 = (mul(r64 as u128, step as u128) >> 64u128) as u64;
    ((u as int) - ((step / 2u64) as int)) as i64
}

#[inline]
pub(crate) fn dither_int_mulhi64(r64: u64, step: u64) -> (d: i64)
    requires
        3u64 <= step,
    ensures
        d == dither_int_mulhi64_spec(r64, step),
        -((step / 2u64) as int) <= (d as int) && (d as int) <= ((step / 2u64) as int),
{
    proof {
        assert((r64 as nat) <= 0xFFFF_FFFF_FFFF_FFFFnat && (step as nat) <= 0xFFFF_FFFF_FFFF_FFFFnat);
        assert((r64 as nat) * (step as nat) < 0x1_0000_0000_0000_0000nat * (step as nat))
            by (nonlinear_arith)
            requires (r64 as nat) < 0x1_0000_0000_0000_0000nat, (step as nat) >= 3nat;
        assert(0xFFFF_FFFF_FFFF_FFFFnat * 0xFFFF_FFFF_FFFF_FFFFnat
            <= 0xFFFF_FFFF_FFFF_FFFE_0000_0000_0000_0001nat)
            by (nonlinear_arith);
    }
    let prod: u128 = (r64 as u128) * (step as u128);
    let u_128: u128 = prod >> 64u128;
    proof {
        assert((prod >> 64u128) as nat == (prod as nat) / 0x1_0000_0000_0000_0000nat)
            by (bit_vector);
        assert(prod == mul(r64 as u128, step as u128)) by {
            assert(((r64 as u128) * (step as u128)) as int == (r64 as int) * (step as int));
            // Both `prod` and `mul` equal the non-overflowing product:
            vstd::arithmetic::mul::lemma_mul_nonnegative(r64 as int, step as int);
        };
        assert((u_128 as nat) < (step as nat)) by (nonlinear_arith)
            requires (u_128 as nat) == (prod as nat) / 0x1_0000_0000_0000_0000nat,
                     (prod as nat) == (r64 as nat) * (step as nat),
                     (r64 as nat) * (step as nat) < 0x1_0000_0000_0000_0000nat * (step as nat),
                     (step as nat) >= 3nat;
    }
    let u: u64 = u_128 as u64;
    let half: u64 = step / 2;
    proof {
        assert((u_128 as u64) == ((mul(r64 as u128, step as u128) >> 64u128) as u64)) by {
            assert((prod as nat) < 0x1_0000_0000_0000_0000_0000_0000_0000_0000nat);
        };
        assert(u < step && half == step / 2u64
            ==> (if u >= half {
                    ((u - half) as i64 as int) == (u as int) - (half as int)
                    && (u - half) <= half
                } else {
                    (sub(0i64, ((half - u) as u64) as i64) as int) == (u as int) - (half as int)
                    && (half - u) <= half
                }))
            by (bit_vector)
            requires step >= 3u64;
    }
    if u >= half {
        (u - half) as i64
    } else {
        0i64.wrapping_sub((half - u) as i64)
    }
}

/// Exact zero-mean dyadic odd numerator `2 * d + 1 - 2^b_bits in [-(2^b - 1), +(2^b - 1)]`.
pub open spec fn dither_dyadic_odd_spec(r64: u64, b_bits: u32) -> i64 {
    let mask: u64 = sub(1u64 << b_bits, 1u64);
    let d: i64 = (r64 & mask) as i64;
    sub(add(mul(2i64, d), 1i64), 1i64 << b_bits)
}

#[inline]
pub(crate) fn dither_dyadic_odd(r64: u64, b_bits: u32) -> (u_odd: i64)
    requires
        1 <= b_bits <= 12,
    ensures
        u_odd == dither_dyadic_odd_spec(r64, b_bits),
        -4095i64 <= u_odd && u_odd <= 4095i64,
{
    let sh_u: u64 = 1u64 << b_bits;
    proof {
        assert(1u32 <= b_bits && b_bits <= 12u32 && sh_u == (1u64 << b_bits)
            ==> 2u64 <= sh_u && sh_u <= 4096u64
                && (r64 & sub(sh_u, 1u64)) < 4096u64)
            by (bit_vector);
    }
    let mask: u64 = sh_u - 1;
    let d_u64: u64 = r64 & mask;
    let d: i64 = d_u64 as i64;
    let two_b: i64 = sh_u as i64;
    proof {
        assert(1u32 <= b_bits && b_bits <= 12u32
            && mask == sub(1u64 << b_bits, 1u64)
            && d_u64 == (r64 & mask)
            && d == (d_u64 as i64)
            && two_b == ((1u64 << b_bits) as i64)
            ==> two_b == (1i64 << b_bits)
                && 0i64 <= d && d < 4096i64
                && 2i64 * d + 1i64 - two_b == sub(add(mul(2i64, d), 1i64), 1i64 << b_bits)
                && -4095i64 <= sub(add(mul(2i64, d), 1i64), 1i64 << b_bits)
                && sub(add(mul(2i64, d), 1i64), 1i64 << b_bits) <= 4095i64)
            by (bit_vector);
    }
    2 * d + 1 - two_b
}

pub open spec fn q_dtype_from_id_spec(q_id: u8) -> Option<Dtype> {
    match q_id {
        0 => Some(Dtype::I8),
        1 => Some(Dtype::I16),
        2 => Some(Dtype::I32),
        3 => Some(Dtype::I64),
        _ => None,
    }
}

#[inline]
fn q_dtype_from_id(q_id: u8) -> (res: Option<Dtype>)
    ensures
        res == q_dtype_from_id_spec(q_id),
        match res {
            Some(dt) => !dt.is_float_spec() && !dt.is_unsigned_int_spec(),
            None => true,
        },
{
    match q_id {
        0 => Some(Dtype::I8),
        1 => Some(Dtype::I16),
        2 => Some(Dtype::I32),
        3 => Some(Dtype::I64),
        _ => None,
    }
}

pub open spec fn min_sentinel_raw_spec(q_dtype: Dtype) -> u64 {
    match q_dtype {
        Dtype::I8 => 0x80u64,
        Dtype::I16 => 0x8000u64,
        Dtype::I32 => 0x8000_0000u64,
        _ => 0x8000_0000_0000_0000u64,
    }
}

#[inline]
fn min_sentinel_raw(q_dtype: Dtype) -> (res: u64)
    requires
        matches!(q_dtype, Dtype::I8 | Dtype::I16 | Dtype::I32 | Dtype::I64),
    ensures
        res == min_sentinel_raw_spec(q_dtype),
        (res & q_dtype.width_mask_spec()) == res,
{
    match q_dtype {
        Dtype::I8 => {
            proof { assert((0x80u64 & 0xFFu64) == 0x80u64) by (bit_vector); }
            0x80u64
        }
        Dtype::I16 => {
            proof { assert((0x8000u64 & 0xFFFFu64) == 0x8000u64) by (bit_vector); }
            0x8000u64
        }
        Dtype::I32 => {
            proof { assert((0x8000_0000u64 & 0xFFFF_FFFFu64) == 0x8000_0000u64) by (bit_vector); }
            0x8000_0000u64
        }
        _ => {
            proof { assert((0x8000_0000_0000_0000u64 & 0xFFFF_FFFF_FFFF_FFFFu64) == 0x8000_0000_0000_0000u64) by (bit_vector); }
            0x8000_0000_0000_0000u64
        }
    }
}

/// Pure-integer spec for integer odd-step subtractive dither reconstruction:
/// - Signed `dtype`: `clamp(q * step - d, -2^(W-1), 2^(W-1) - 1)`
/// - Unsigned `dtype`: `mid = ((U_max + step / 2) / step) / 2`, `clamp((q + mid) * step - d, 0, U_max)`.
pub open spec fn int_dither_recon_spec(dtype: Dtype, q: i64, step: u64, d: i64) -> u64 {
    let w = dtype.bit_width_spec();
    let s: int = step as int;
    if dtype.is_unsigned_int_spec() {
        let max_u: int = crate::quant::dtype_max_u128_spec(w) as int;
        let max_qu: int = (max_u + (s / 2)) / s;
        let mid: int = max_qu / 2;
        let qu_raw: int = (q as int) + mid;
        let qu_cap: int = max_qu + 2;
        let qu: int = if qu_raw < -2 {
            -2
        } else if qu_raw > qu_cap {
            qu_cap
        } else {
            qu_raw
        };
        let v: int = qu * s - (d as int);
        let clamped: u64 = if v <= 0 {
            0u64
        } else if v >= max_u {
            max_u as u64
        } else {
            v as u64
        };
        clamped
    } else {
        let half: int = crate::quant::dtype_half_u128_spec(w) as int;
        let min_s: int = -half;
        let max_s: int = half - 1;
        let q_cap: int = (half / s) + 2;
        let qc: int = if (q as int) < -q_cap {
            -q_cap
        } else if (q as int) > q_cap {
            q_cap
        } else {
            q as int
        };
        let v: int = qc * s - (d as int);
        let clamped: i64 = if v < min_s {
            min_s as i64
        } else if v > max_s {
            max_s as i64
        } else {
            v as i64
        };
        crate::dtype::int_signed_to_raw_spec(dtype, clamped)
    }
}

#[inline]
pub(crate) fn int_dither_recon(dtype: Dtype, q: i64, step: u64, d: i64) -> (res: u64)
    requires
        !dtype.is_float_spec(),
        3u64 <= step && step <= dtype.width_mask_spec(),
        -((step / 2u64) as int) <= (d as int) && (d as int) <= ((step / 2u64) as int),
    ensures
        res == int_dither_recon_spec(dtype, q, step, d),
        (res & dtype.width_mask_spec()) == res,
{
    let w = dtype.bit_width();
    let wm = dtype.width_mask();
    if dtype.is_unsigned_int() {
        let max_u_u128: u128 = match w {
            8 => 0xFFu128,
            16 => 0xFFFFu128,
            32 => 0xFFFF_FFFFu128,
            _ => 0xFFFF_FFFF_FFFF_FFFFu128,
        };
        let s_u128: u128 = step as u128;
        let max_qu_u128: u128 = (max_u_u128 + (s_u128 / 2)) / s_u128;
        proof {
            assert(max_qu_u128 <= max_u_u128) by (nonlinear_arith)
                requires s_u128 >= 3, max_u_u128 <= 0xFFFF_FFFF_FFFF_FFFFu128,
                         max_qu_u128 == (max_u_u128 + (s_u128 / 2)) / (s_u128 as int);
            assert((max_qu_u128 as int) * (s_u128 as int) <= (max_u_u128 as int) + ((s_u128 / 2) as int))
                by (nonlinear_arith)
                requires s_u128 >= 3,
                         max_qu_u128 == (max_u_u128 + (s_u128 / 2)) / (s_u128 as int);
        }
        let mid: i128 = (max_qu_u128 / 2) as i128;
        let qu_raw: i128 = (q as i128) + mid;
        let qu_cap: i128 = (max_qu_u128 as i128) + 2;
        let qu: i128 = if qu_raw < -2 {
            -2
        } else if qu_raw > qu_cap {
            qu_cap
        } else {
            qu_raw
        };
        let s_i128: i128 = step as i128;
        let d_i128: i128 = d as i128;
        proof {
            assert(-2 * (s_i128 as int) >= -0x2_0000_0000_0000_0000int
                && ((qu_cap as int) * (s_i128 as int)) <= 0x4_0000_0000_0000_0000int)
                by (nonlinear_arith)
                requires 3 <= s_i128 && s_i128 <= 0xFFFF_FFFF_FFFF_FFFFi128,
                         qu_cap == (max_qu_u128 as int) + 2,
                         (max_qu_u128 as int) * (s_i128 as int) <= (max_u_u128 as int) + (s_i128 as int),
                         max_u_u128 <= 0xFFFF_FFFF_FFFF_FFFFu128;
            assert(-0x3_0000_0000_0000_0000int <= (qu as int) * (s_i128 as int) - (d_i128 as int)
                && (qu as int) * (s_i128 as int) - (d_i128 as int) <= 0x5_0000_0000_0000_0000int)
                by (nonlinear_arith)
                requires -2 <= qu && qu <= qu_cap,
                         3 <= s_i128 && s_i128 <= 0xFFFF_FFFF_FFFF_FFFFi128,
                         -2 * (s_i128 as int) >= -0x2_0000_0000_0000_0000int,
                         ((qu_cap as int) * (s_i128 as int)) <= 0x4_0000_0000_0000_0000int,
                         -0x8000_0000_0000_0000i128 <= d_i128 && d_i128 <= 0x7FFF_FFFF_FFFF_FFFFi128;
        }
        let v: i128 = (qu * s_i128) - d_i128;
        let max_i: i128 = max_u_u128 as i128;
        let clamped: u64 = if v <= 0 {
            0u64
        } else if v >= max_i {
            max_u_u128 as u64
        } else {
            v as u64
        };
        proof {
            assert((clamped & wm) == clamped) by (bit_vector)
                requires clamped <= wm,
                         wm == 0xFFu64 || wm == 0xFFFFu64 || wm == 0xFFFF_FFFFu64 || wm == 0xFFFF_FFFF_FFFF_FFFFu64;
        }
        clamped
    } else {
        let half: i128 = match w {
            8 => 0x80i128,
            16 => 0x8000i128,
            32 => 0x8000_0000i128,
            _ => 0x8000_0000_0000_0000i128,
        };
        let min_s: i128 = -half;
        let max_s: i128 = half - 1;
        let qi_raw: i128 = q as i128;
        let si: i128 = step as i128;
        let q_cap: i128 = (half / si) + 2;
        let qi: i128 = if qi_raw < -q_cap {
            -q_cap
        } else if qi_raw > q_cap {
            q_cap
        } else {
            qi_raw
        };
        let di: i128 = d as i128;
        proof {
            assert(((half / si) as int) * (si as int) <= (half as int)) by (nonlinear_arith)
                requires si >= 3, half >= 0x80i128;
            assert(-0x4_0000_0000_0000_0000int <= (qi as int) * (si as int) - (di as int)
                && (qi as int) * (si as int) - (di as int) <= 0x4_0000_0000_0000_0000int)
                by (nonlinear_arith)
                requires -q_cap <= qi && qi <= q_cap,
                         q_cap == (half / si) + 2,
                         ((half / si) as int) * (si as int) <= (half as int),
                         half <= 0x8000_0000_0000_0000i128,
                         3 <= si && si <= 0xFFFF_FFFF_FFFF_FFFFi128,
                         -0x8000_0000_0000_0000i128 <= di && di <= 0x7FFF_FFFF_FFFF_FFFFi128;
        }
        let v: i128 = (qi * si) - di;
        let clamped: i64 = if v < min_s {
            min_s as i64
        } else if v > max_s {
            max_s as i64
        } else {
            v as i64
        };
        let res = int_signed_to_raw(dtype, clamped);
        proof {
            assert((res & wm) == res) by (bit_vector)
                requires (w == 8 && wm == 0xFFu64 && res <= 0xFFu64)
                      || (w == 16 && wm == 0xFFFFu64 && res <= 0xFFFFu64)
                      || (w == 32 && wm == 0xFFFF_FFFFu64 && res <= 0xFFFF_FFFFu64)
                      || (w == 64 && wm == 0xFFFF_FFFF_FFFF_FFFFu64);
        }
        res
    }
}

/// Pure-integer spec for float `Absolute` dyadic dither reconstruction:
/// clamps `q` to `[-2^48, +2^48]` so `(q << (b_bits + 1)) - u_odd` never overflows `i64` for `b_bits <= 12`.
pub open spec fn float_abs_dither_recon_spec(
    dtype: Dtype,
    q: i64,
    scale_sub_bits: u64,
    b_bits: u32,
    r64: u64,
) -> u64 {
    let lim: i64 = 0x0001_0000_0000_0000i64;
    let neg_lim: i64 = -0x0001_0000_0000_0000i64;
    let qc: i64 = if q < neg_lim {
        neg_lim
    } else if q > lim {
        lim
    } else {
        q
    };
    let sh: u32 = add(b_bits, 1u32);
    let u_odd: i64 = dither_dyadic_odd_spec(r64, b_bits);
    let num: i64 = sub(qc << sh, u_odd);
    soft_ieee_mul_i64_spec(num, scale_sub_bits, dtype)
}

#[inline]
pub(crate) fn float_abs_dither_recon(
    dtype: Dtype,
    q: i64,
    scale_sub_bits: u64,
    b_bits: u32,
    r64: u64,
) -> (res: u64)
    requires
        dtype.is_float_spec(),
        1 <= b_bits <= 12,
    ensures
        res == float_abs_dither_recon_spec(dtype, q, scale_sub_bits, b_bits, r64),
        (res & dtype.width_mask_spec()) == res,
{
    let lim: i64 = 0x0001_0000_0000_0000i64;
    let qc: i64 = if q < -lim {
        -lim
    } else if q > lim {
        lim
    } else {
        q
    };
    let sh: u32 = b_bits + 1;
    let u_odd: i64 = dither_dyadic_odd(r64, b_bits);
    proof {
        assert(-0x0001_0000_0000_0000i64 <= qc && qc <= 0x0001_0000_0000_0000i64
            && 2u32 <= sh && sh <= 13u32
            && -4095i64 <= u_odd && u_odd <= 4095i64
            ==> -0x2000_0000_0000_0000i64 <= (qc << sh)
                && (qc << sh) <= 0x2000_0000_0000_0000i64
                && ((qc << sh) - u_odd) == sub(qc << sh, u_odd))
            by (bit_vector);
    }
    let num: i64 = (qc << sh) - u_odd;
    soft_ieee_mul_i64(num, scale_sub_bits, dtype)
}

/// Pure-integer spec for float `Relative` significand subtractive dither reconstruction:
/// applies zero-mean dither only when `2 <= exp <= exp_mask - 2` and `!nodata`, shifting cleanly
/// into `exp - 1` if `s_hat < (1 << m)` (zero octave-carry ambiguity!).
pub open spec fn float_rel_dither_recon_spec(
    dtype: Dtype,
    nodata: NodataValue,
    wire_raw: u64,
    drop_dith: u32,
    r64: u64,
) -> u64 {
    let w = dtype.bit_width_spec();
    let m = crate::quant::float_mant_bits_spec(dtype);
    let exp_mask = crate::quant::float_exp_mask_spec(dtype);
    let mant_mask = crate::quant::float_mant_mask_spec(dtype);
    let raw_c = wire_raw & dtype.width_mask_spec();
    if nodata.is_nodata_raw_spec(dtype, raw_c) {
        raw_c
    } else {
        let exp: u64 = (raw_c >> m) & exp_mask;
        if exp < 2u64 || exp + 1u64 >= exp_mask {
            raw_c
        } else {
            let sign: u64 = raw_c & (1u64 << sub(w, 1u32));
            let w_mant: u64 = raw_c & mant_mask;
            let d_mask: u64 = sub(1u64 << drop_dith, 1u64);
            let d: u64 = r64 & d_mask;
            let half: u64 = 1u64 << sub(drop_dith, 1u32);
            let tie_b: u64 = (r64 >> 56u32) & 1u64;
            let s_wire: u64 = add(1u64 << m, w_mant);
            let s_hat: u64 = sub(add(s_wire, half), add(d, tie_b));
            if s_hat < (1u64 << m) {
                let s_lo: u64 = (s_hat << 1u32) & mant_mask;
                sign | (sub(exp, 1u64) << m) | s_lo
            } else if s_hat >= (1u64 << add(m, 1u32)) {
                sign | (add(exp, 1u64) << m) | ((s_hat >> 1u32) & mant_mask)
            } else {
                sign | (exp << m) | (s_hat & mant_mask)
            }
        }
    }
}

#[inline]
pub(crate) fn float_rel_dither_recon(
    dtype: Dtype,
    nodata: NodataValue,
    wire_raw: u64,
    drop_dith: u32,
    r64: u64,
) -> (res: u64)
    requires
        dtype.is_float_spec(),
        1 <= drop_dith < crate::quant::float_mant_bits_spec(dtype),
    ensures
        res == float_rel_dither_recon_spec(dtype, nodata, wire_raw, drop_dith, r64),
        (res & dtype.width_mask_spec()) == res,
{
    let w = dtype.bit_width();
    let wm = dtype.width_mask();
    let m = match dtype {
        Dtype::F16 => 10u32,
        Dtype::BF16 => 7u32,
        Dtype::F32 => 23u32,
        _ => 52u32,
    };
    let exp_mask: u64 = match dtype {
        Dtype::F16 => 0x1Fu64,
        Dtype::BF16 | Dtype::F32 => 0xFFu64,
        _ => 0x7FFu64,
    };
    let mant_mask: u64 = match dtype {
        Dtype::F16 => 0x3FFu64,
        Dtype::BF16 => 0x7Fu64,
        Dtype::F32 => 0x7F_FFFFu64,
        _ => 0x000F_FFFF_FFFF_FFFFu64,
    };
    let raw_c = wire_raw & wm;
    proof {
        assert(((wire_raw & wm) & wm) == (wire_raw & wm)) by (bit_vector);
    }
    if nodata.is_nodata_raw(dtype, raw_c) {
        return raw_c;
    }
    let exp: u64 = (raw_c >> m) & exp_mask;
    proof {
        assert(exp <= exp_mask && exp_mask <= 0x7FFu64) by (bit_vector)
            requires exp == ((raw_c >> m) & exp_mask),
                     exp_mask == 0x1Fu64 || exp_mask == 0xFFu64 || exp_mask == 0x7FFu64;
    }
    if exp < 2 || exp + 1 >= exp_mask {
        return raw_c;
    }
    let sign: u64 = raw_c & (1u64 << (w - 1));
    let w_mant: u64 = raw_c & mant_mask;
    proof {
        assert(1u32 <= drop_dith && drop_dith < 53u32 ==> (1u64 << drop_dith) >= 2u64)
            by (bit_vector);
    }
    let d_mask: u64 = (1u64 << drop_dith) - 1;
    let d: u64 = r64 & d_mask;
    let half: u64 = 1u64 << (drop_dith - 1);
    let tie_b: u64 = (r64 >> 56) & 1;
    proof {
        assert(1u32 <= drop_dith && drop_dith < m
            && d_mask == sub(1u64 << drop_dith, 1u64)
            && d == (r64 & d_mask)
            && half == (1u64 << sub(drop_dith, 1u32))
            && tie_b == ((r64 >> 56u32) & 1u64)
            && w_mant == (raw_c & mant_mask)
            && ((w == 16u32 && m == 10u32 && mant_mask == 0x3FFu64 && exp_mask == 0x1Fu64 && wm == 0xFFFFu64)
                || (w == 16u32 && m == 7u32 && mant_mask == 0x7Fu64 && exp_mask == 0xFFu64 && wm == 0xFFFFu64)
                || (w == 32u32 && m == 23u32 && mant_mask == 0x7F_FFFFu64 && exp_mask == 0xFFu64 && wm == 0xFFFF_FFFFu64)
                || (w == 64u32 && m == 52u32 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64 && exp_mask == 0x7FFu64 && wm == 0xFFFF_FFFF_FFFF_FFFFu64))
            ==> (1u64 << m) + w_mant == add(1u64 << m, w_mant)
                && d + tie_b == add(d, tie_b)
                && add(1u64 << m, w_mant) + half == add(add(1u64 << m, w_mant), half)
                && add(d, tie_b) <= (1u64 << drop_dith)
                && (1u64 << drop_dith) <= (1u64 << m)
                && add(add(1u64 << m, w_mant), half) >= add(d, tie_b)
                && add(add(1u64 << m, w_mant), half) - add(d, tie_b) == sub(add(add(1u64 << m, w_mant), half), add(d, tie_b)))
            by (bit_vector);
    }
    let s_wire: u64 = (1u64 << m) + w_mant;
    let s_hat: u64 = (s_wire + half) - (d + tie_b);
    let res: u64 = if s_hat < (1u64 << m) {
        let s_lo: u64 = (s_hat << 1) & mant_mask;
        sign | ((exp - 1) << m) | s_lo
    } else if s_hat >= (1u64 << (m + 1)) {
        sign | ((exp + 1) << m) | ((s_hat >> 1) & mant_mask)
    } else {
        sign | (exp << m) | (s_hat & mant_mask)
    };
    proof {
        assert(2u64 <= exp && exp + 1u64 < exp_mask
            && sign == (raw_c & (1u64 << sub(w, 1u32)))
            && ((w == 16u32 && m == 10u32 && mant_mask == 0x3FFu64 && exp_mask == 0x1Fu64 && wm == 0xFFFFu64)
                || (w == 16u32 && m == 7u32 && mant_mask == 0x7Fu64 && exp_mask == 0xFFu64 && wm == 0xFFFFu64)
                || (w == 32u32 && m == 23u32 && mant_mask == 0x7F_FFFFu64 && exp_mask == 0xFFu64 && wm == 0xFFFF_FFFFu64)
                || (w == 64u32 && m == 52u32 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64 && exp_mask == 0x7FFu64 && wm == 0xFFFF_FFFF_FFFF_FFFFu64))
            ==> (((sign | (sub(exp, 1u64) << m) | ((s_hat << 1u32) & mant_mask)) & wm)
                    == (sign | (sub(exp, 1u64) << m) | ((s_hat << 1u32) & mant_mask)))
                && (((sign | (add(exp, 1u64) << m) | ((s_hat >> 1u32) & mant_mask)) & wm)
                    == (sign | (add(exp, 1u64) << m) | ((s_hat >> 1u32) & mant_mask)))
                && (((sign | (exp << m) | (s_hat & mant_mask)) & wm)
                    == (sign | (exp << m) | (s_hat & mant_mask))))
            by (bit_vector);
    }
    res
}

// =========================================================================
// 3. Little-Endian Header Helpers & Pure `spec_decode_dithered_subchunk_seq`
// =========================================================================

pub open spec fn le_u32_at_spec(bytes: Seq<u8>, off: int) -> u32 {
    (bytes[off] as u32)
        | ((bytes[off + 1] as u32) << 8u32)
        | ((bytes[off + 2] as u32) << 16u32)
        | ((bytes[off + 3] as u32) << 24u32)
}

pub open spec fn le_u64_at_spec(bytes: Seq<u8>, off: int) -> u64 {
    (bytes[off] as u64)
        | ((bytes[off + 1] as u64) << 8u64)
        | ((bytes[off + 2] as u64) << 16u64)
        | ((bytes[off + 3] as u64) << 24u64)
        | ((bytes[off + 4] as u64) << 32u64)
        | ((bytes[off + 5] as u64) << 40u64)
        | ((bytes[off + 6] as u64) << 48u64)
        | ((bytes[off + 7] as u64) << 56u64)
}

#[inline]
fn read_le_u32_at(bytes: &[u8], off: usize) -> (res: u32)
    requires
        off + 4 <= bytes@.len(),
    ensures
        res == le_u32_at_spec(bytes@, off as int),
{
    (bytes[off] as u32)
        | ((bytes[off + 1] as u32) << 8)
        | ((bytes[off + 2] as u32) << 16)
        | ((bytes[off + 3] as u32) << 24)
}

#[inline]
fn read_le_u64_at(bytes: &[u8], off: usize) -> (res: u64)
    requires
        off + 8 <= bytes@.len(),
    ensures
        res == le_u64_at_spec(bytes@, off as int),
{
    (bytes[off] as u64)
        | ((bytes[off + 1] as u64) << 8)
        | ((bytes[off + 2] as u64) << 16)
        | ((bytes[off + 3] as u64) << 24)
        | ((bytes[off + 4] as u64) << 32)
        | ((bytes[off + 5] as u64) << 40)
        | ((bytes[off + 6] as u64) << 48)
        | ((bytes[off + 7] as u64) << 56)
}

pub open spec fn count_eq_from_spec(vals: Seq<u64>, target: u64, idx: int) -> nat
    decreases vals.len() - idx,
{
    if idx < 0 || idx >= vals.len() {
        0nat
    } else {
        (if vals[idx] == target { 1nat } else { 0nat }) + count_eq_from_spec(vals, target, idx + 1)
    }
}

pub open spec fn valid_float_scale_sub_bits_spec(dtype: Dtype, sbits: u64) -> bool {
    let w = dtype.bit_width_spec();
    let m = crate::quant::float_mant_bits_spec(dtype);
    let exp_mask = crate::quant::float_exp_mask_spec(dtype);
    let s_exp = (sbits >> m) & exp_mask;
    (sbits & dtype.width_mask_spec()) == sbits
        && ((sbits >> sub(w, 1u32)) & 1u64) == 0u64
        && 1u64 <= s_exp && s_exp < exp_mask
}

#[inline]
fn check_valid_float_scale_sub_bits(dtype: Dtype, sbits: u64) -> (ok: bool)
    requires
        dtype.is_float_spec(),
    ensures
        ok == valid_float_scale_sub_bits_spec(dtype, sbits),
{
    let w = dtype.bit_width();
    let wm = dtype.width_mask();
    let m = match dtype {
        Dtype::F16 => 10u32,
        Dtype::BF16 => 7u32,
        Dtype::F32 => 23u32,
        _ => 52u32,
    };
    let exp_mask: u64 = match dtype {
        Dtype::F16 => 0x1Fu64,
        Dtype::BF16 | Dtype::F32 => 0xFFu64,
        _ => 0x7FFu64,
    };
    let s_exp = (sbits >> m) & exp_mask;
    (sbits & wm) == sbits && ((sbits >> (w - 1)) & 1) == 0 && 1 <= s_exp && s_exp < exp_mask
}

/// Tail-recursive spec reconstructing `n` unpermuted elements from `q_raw_orig` + passthrough slice.
#[verifier::opaque]
pub open spec fn reconstruct_q_dither_loop_spec(
    acc: Seq<u64>,
    q_raw_orig: Seq<u64>,
    q_dtype: Dtype,
    sent_raw: u64,
    dtype: Dtype,
    kind: u8,
    sc_key: [u32; 4],
    param_u64: u64,
    b_bits: u32,
    pt_mode: u8,
    pt_default: u64,
    pt_slice: Seq<u8>,
    pt_idx: nat,
    i: int,
) -> Option<Seq<u64>>
    decreases q_raw_orig.len() - i,
{
    let bw = dtype.byte_width_spec() as int;
    if i < 0 || i >= q_raw_orig.len() {
        if pt_mode == 1u8 && (pt_idx as int) * bw != pt_slice.len() {
            None
        } else {
            Some(acc)
        }
    } else if q_raw_orig[i] == sent_raw {
        if pt_mode == 0u8 {
            reconstruct_q_dither_loop_spec(
                acc.push(pt_default),
                q_raw_orig, q_dtype, sent_raw, dtype, kind, sc_key, param_u64, b_bits,
                pt_mode, pt_default, pt_slice, pt_idx, i + 1,
            )
        } else if ((pt_idx as int) + 1) * bw > pt_slice.len() {
            None
        } else {
            let v = le_bytes_to_u64_spec(pt_slice, dtype, (pt_idx as int) * bw);
            reconstruct_q_dither_loop_spec(
                acc.push(v),
                q_raw_orig, q_dtype, sent_raw, dtype, kind, sc_key, param_u64, b_bits,
                pt_mode, pt_default, pt_slice, pt_idx + 1, i + 1,
            )
        }
    } else {
        let q_i = int_raw_to_signed_spec(q_dtype, q_raw_orig[i]);
        let r64 = dither_u64_at_spec(sc_key, i as nat);
        let v = if kind == DITHER_KIND_INT_ABS {
            let d_i = dither_int_mulhi64_spec(r64, param_u64);
            int_dither_recon_spec(dtype, q_i, param_u64, d_i)
        } else {
            float_abs_dither_recon_spec(dtype, q_i, param_u64, b_bits, r64)
        };
        reconstruct_q_dither_loop_spec(
            acc.push(v),
            q_raw_orig, q_dtype, sent_raw, dtype, kind, sc_key, param_u64, b_bits,
            pt_mode, pt_default, pt_slice, pt_idx, i + 1,
        )
    }
}

/// Complete, pure, total, FPU-free mathematical specification of `SC_TAG_DITHERED` (`0xA6`) sub-chunks!
#[verifier::opaque]
pub open spec fn spec_decode_dithered_subchunk_seq(
    sc_bytes: Seq<u8>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    groups: Seq<usize>,
    dtype: Dtype,
    nodata: NodataValue,
    default_nodata_bits: u64,
) -> Option<Seq<u64>> {
    let n_prod = shape_prod_spec(clipped, clipped.len() as int);
    if sc_bytes.len() > (usize::MAX / 8) as nat
        || n_prod > ((isize::MAX as usize) / 8) as nat
        || sc_bytes.len() < DITHER_HEADER_BYTES as nat
        || sc_bytes[0] != SC_TAG_DITHERED
    {
        None
    } else {
        let kind = sc_bytes[1];
        let aux = sc_bytes[2];
        let pt_mode = sc_bytes[3];
        let sc_key = [
            le_u32_at_spec(sc_bytes, 4),
            le_u32_at_spec(sc_bytes, 8),
            le_u32_at_spec(sc_bytes, 12),
            le_u32_at_spec(sc_bytes, 16),
        ];
        let param_u64 = le_u64_at_spec(sc_bytes, 20);
        let pt_hdr = le_u64_at_spec(sc_bytes, 28);
        let bw = dtype.byte_width_spec();

        if kind == DITHER_KIND_INT_ABS || kind == DITHER_KIND_FLOAT_ABS {
            let (q_id, b_bits, hdr_ok): (u8, u32, bool) = if kind == DITHER_KIND_INT_ABS {
                (
                    aux,
                    0u32,
                    !dtype.is_float_spec()
                        && 3u64 <= param_u64
                        && param_u64 <= dtype.width_mask_spec()
                        && (param_u64 & 1u64) == 1u64,
                )
            } else {
                let bb_v: u32 = (aux & 0x0Fu8) as u32;
                let qi_v: u8 = aux >> 4u8;
                (
                    qi_v,
                    bb_v,
                    dtype.is_float_spec()
                        && 1u32 <= bb_v && bb_v <= 12u32
                        && valid_float_scale_sub_bits_spec(dtype, param_u64),
                )
            };
            match q_dtype_from_id_spec(q_id) {
                None => None,
                Some(q_dtype) => {
                    if !hdr_ok || pt_mode > 1u8 {
                        None
                    } else {
                        let (pt_default, pt_bytes_len, pt_hdr_ok): (u64, nat, bool) = if pt_mode == 0u8 {
                            (pt_hdr & dtype.width_mask_spec(), 0nat, (pt_hdr & dtype.width_mask_spec()) == pt_hdr)
                        } else {
                            (
                                0u64,
                                (pt_hdr as nat) * (bw as nat),
                                (pt_hdr as nat) <= n_prod
                                    && (DITHER_HEADER_BYTES as nat) + (pt_hdr as nat) * (bw as nat) < sc_bytes.len(),
                            )
                        };
                        if !pt_hdr_ok || (DITHER_HEADER_BYTES as nat) + pt_bytes_len >= sc_bytes.len() {
                            None
                        } else {
                            let inner_off: int = (DITHER_HEADER_BYTES as int) + (pt_bytes_len as int);
                            let pt_slice = sc_bytes.subrange(DITHER_HEADER_BYTES as int, inner_off);
                            let inner_slice = sc_bytes.subrange(inner_off, sc_bytes.len() as int);
                            let sent_raw = min_sentinel_raw_spec(q_dtype);
                            let q_nd = NodataValue::Bits(sent_raw);
                            match crate::lp_decode::spec_decode_core_subchunk_seq(
                                inner_slice, clipped, perm, groups, q_dtype, q_nd, sent_raw,
                            ) {
                                None => None,
                                Some(q_raw_orig) => {
                                    reconstruct_q_dither_loop_spec(
                                        Seq::empty(),
                                        q_raw_orig,
                                        q_dtype,
                                        sent_raw,
                                        dtype,
                                        kind,
                                        sc_key,
                                        param_u64,
                                        b_bits,
                                        pt_mode,
                                        pt_default,
                                        pt_slice,
                                        0nat,
                                        0int,
                                    )
                                }
                            }
                        }
                    }
                }
            }
        } else if kind == DITHER_KIND_FLOAT_REL {
            let drop_dith = aux as u32;
            let m = crate::quant::float_mant_bits_spec(dtype);
            if !dtype.is_float_spec()
                || drop_dith < 1u32
                || drop_dith >= m
                || pt_mode != 0u8
                || param_u64 != 0u64
                || pt_hdr != 0u64
                || (DITHER_HEADER_BYTES as nat) >= sc_bytes.len()
            {
                None
            } else {
                let inner_slice = sc_bytes.subrange(DITHER_HEADER_BYTES as int, sc_bytes.len() as int);
                match crate::lp_decode::spec_decode_core_subchunk_seq(
                    inner_slice, clipped, perm, groups, dtype, nodata, default_nodata_bits,
                ) {
                    None => None,
                    Some(wire_orig) => {
                        Some(Seq::new(wire_orig.len(), |i: int| {
                            float_rel_dither_recon_spec(
                                dtype,
                                nodata,
                                wire_orig[i],
                                drop_dith,
                                dither_u64_at_spec(sc_key, i as nat),
                            )
                        }))
                    }
                }
            }
        } else {
            None
        }
    }
}

proof fn lemma_reconstruct_q_dither_loop_len(
    acc: Seq<u64>,
    q_raw_orig: Seq<u64>,
    q_dtype: Dtype,
    sent_raw: u64,
    dtype: Dtype,
    kind: u8,
    sc_key: [u32; 4],
    param_u64: u64,
    b_bits: u32,
    pt_mode: u8,
    pt_default: u64,
    pt_slice: Seq<u8>,
    pt_idx: nat,
    i: int,
    out: Seq<u64>,
)
    requires
        0 <= i <= q_raw_orig.len(),
        acc.len() == i,
        reconstruct_q_dither_loop_spec(
            acc, q_raw_orig, q_dtype, sent_raw, dtype, kind, sc_key, param_u64, b_bits,
            pt_mode, pt_default, pt_slice, pt_idx, i,
        ) == Some(out),
    ensures
        out.len() == q_raw_orig.len(),
    decreases q_raw_orig.len() - i,
{
    reveal(reconstruct_q_dither_loop_spec);
    if i < q_raw_orig.len() {
        if q_raw_orig[i] == sent_raw {
            if pt_mode == 0u8 {
                lemma_reconstruct_q_dither_loop_len(
                    acc.push(pt_default), q_raw_orig, q_dtype, sent_raw, dtype, kind, sc_key,
                    param_u64, b_bits, pt_mode, pt_default, pt_slice, pt_idx, i + 1, out,
                );
            } else {
                let bw = dtype.byte_width_spec() as int;
                let v = le_bytes_to_u64_spec(pt_slice, dtype, (pt_idx as int) * bw);
                lemma_reconstruct_q_dither_loop_len(
                    acc.push(v), q_raw_orig, q_dtype, sent_raw, dtype, kind, sc_key,
                    param_u64, b_bits, pt_mode, pt_default, pt_slice, pt_idx + 1, i + 1, out,
                );
            }
        } else {
            let q_i = int_raw_to_signed_spec(q_dtype, q_raw_orig[i]);
            let r64 = dither_u64_at_spec(sc_key, i as nat);
            let v = if kind == DITHER_KIND_INT_ABS {
                let d_i = dither_int_mulhi64_spec(r64, param_u64);
                int_dither_recon_spec(dtype, q_i, param_u64, d_i)
            } else {
                float_abs_dither_recon_spec(dtype, q_i, param_u64, b_bits, r64)
            };
            lemma_reconstruct_q_dither_loop_len(
                acc.push(v), q_raw_orig, q_dtype, sent_raw, dtype, kind, sc_key,
                param_u64, b_bits, pt_mode, pt_default, pt_slice, pt_idx, i + 1, out,
            );
        }
    }
}

pub(crate) proof fn lemma_spec_decode_dithered_subchunk_len(
    sc_bytes: Seq<u8>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    groups: Seq<usize>,
    dtype: Dtype,
    nodata: NodataValue,
    default_nodata_bits: u64,
    out: Seq<u64>,
)
    requires
        spec_decode_dithered_subchunk_seq(
            sc_bytes, clipped, perm, groups, dtype, nodata, default_nodata_bits,
        ) == Some(out),
    ensures
        out.len() == shape_prod_spec(clipped, clipped.len() as int),
{
    reveal(spec_decode_dithered_subchunk_seq);
    let kind = sc_bytes[1];
    let aux = sc_bytes[2];
    let pt_mode = sc_bytes[3];
    let sc_key = [
        le_u32_at_spec(sc_bytes, 4),
        le_u32_at_spec(sc_bytes, 8),
        le_u32_at_spec(sc_bytes, 12),
        le_u32_at_spec(sc_bytes, 16),
    ];
    let param_u64 = le_u64_at_spec(sc_bytes, 20);
    let pt_hdr = le_u64_at_spec(sc_bytes, 28);
    let bw = dtype.byte_width_spec();
    if kind == DITHER_KIND_INT_ABS || kind == DITHER_KIND_FLOAT_ABS {
        let q_id: u8 = if kind == DITHER_KIND_INT_ABS { aux } else { aux >> 4u8 };
        let b_bits: u32 = if kind == DITHER_KIND_INT_ABS { 0u32 } else { (aux & 0x0Fu8) as u32 };
        let q_dtype = q_dtype_from_id_spec(q_id).unwrap();
        let pt_default = if pt_mode == 0u8 { pt_hdr & dtype.width_mask_spec() } else { 0u64 };
        let pt_bytes_len: nat = if pt_mode == 0u8 { 0nat } else { (pt_hdr as nat) * (bw as nat) };
        let inner_off: int = (DITHER_HEADER_BYTES as int) + (pt_bytes_len as int);
        let pt_slice = sc_bytes.subrange(DITHER_HEADER_BYTES as int, inner_off);
        let inner_slice = sc_bytes.subrange(inner_off, sc_bytes.len() as int);
        let sent_raw = min_sentinel_raw_spec(q_dtype);
        let q_raw_orig = crate::lp_decode::spec_decode_core_subchunk_seq(
            inner_slice, clipped, perm, groups, q_dtype, NodataValue::Bits(sent_raw), sent_raw,
        ).unwrap();
        crate::decoder::lemma_spec_decode_core_subchunk_len(
            inner_slice, clipped, perm, groups, q_dtype, NodataValue::Bits(sent_raw), sent_raw, q_raw_orig,
        );
        lemma_reconstruct_q_dither_loop_len(
            Seq::empty(), q_raw_orig, q_dtype, sent_raw, dtype, kind, sc_key,
            param_u64, b_bits, pt_mode, pt_default, pt_slice, 0nat, 0int, out,
        );
    } else {
        let inner_slice = sc_bytes.subrange(DITHER_HEADER_BYTES as int, sc_bytes.len() as int);
        let wire_orig = crate::lp_decode::spec_decode_core_subchunk_seq(
            inner_slice, clipped, perm, groups, dtype, nodata, default_nodata_bits,
        ).unwrap();
        crate::decoder::lemma_spec_decode_core_subchunk_len(
            inner_slice, clipped, perm, groups, dtype, nodata, default_nodata_bits, wire_orig,
        );
    }
}

// =========================================================================
// 4. Verified FPU-Free Decoder (`decode_dithered_subchunk_verified`)
// =========================================================================

#[cfg_attr(verus_only, verifier::rlimit(35))]
pub(crate) fn decode_dithered_subchunk_verified(
    sc_bytes: &[u8],
    clipped: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    default_nodata_bits: u64,
    n: usize,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        plan.wf(clipped@.len()),
        sc_bytes@.len() <= usize::MAX / 8,
        sc_bytes@.len() >= 1 && sc_bytes@[0] == SC_TAG_DITHERED,
        n as nat == shape_prod_spec(clipped@, clipped@.len() as int),
        n <= (isize::MAX as usize) / 8,
    ensures
        match res {
            Ok(out) => {
                out@.len() == n
                && spec_decode_dithered_subchunk_seq(
                    sc_bytes@, clipped@, plan.perm_spec(), plan.groups_spec(),
                    dtype, nodata, default_nodata_bits,
                ) == Some(out@)
            }
            Err(_) => {
                spec_decode_dithered_subchunk_seq(
                    sc_bytes@, clipped@, plan.perm_spec(), plan.groups_spec(),
                    dtype, nodata, default_nodata_bits,
                ).is_none()
            }
        },
{
    proof { reveal(spec_decode_dithered_subchunk_seq); }
    if sc_bytes.len() < DITHER_HEADER_BYTES {
        return Err(LpcodecError::TruncatedInput);
    }
    let kind = sc_bytes[1];
    let aux = sc_bytes[2];
    let pt_mode = sc_bytes[3];
    let sc_key = [
        read_le_u32_at(sc_bytes, 4),
        read_le_u32_at(sc_bytes, 8),
        read_le_u32_at(sc_bytes, 12),
        read_le_u32_at(sc_bytes, 16),
    ];
    let param_u64 = read_le_u64_at(sc_bytes, 20);
    let pt_hdr = read_le_u64_at(sc_bytes, 28);
    let bw = dtype.byte_width();
    let wm = dtype.width_mask();

    if kind == DITHER_KIND_INT_ABS || kind == DITHER_KIND_FLOAT_ABS {
        let (q_id, b_bits, hdr_ok): (u8, u32, bool) = if kind == DITHER_KIND_INT_ABS {
            (
                aux,
                0u32,
                !dtype.is_float()
                    && 3 <= param_u64
                    && param_u64 <= wm
                    && (param_u64 & 1) == 1,
            )
        } else {
            let bb_v: u32 = (aux & 0x0F) as u32;
            let qi_v: u8 = aux >> 4;
            (
                qi_v,
                bb_v,
                dtype.is_float()
                    && 1 <= bb_v && bb_v <= 12
                    && check_valid_float_scale_sub_bits(dtype, param_u64),
            )
        };
        let q_dtype = match q_dtype_from_id(q_id) {
            Some(dt) => dt,
            None => return Err(LpcodecError::InvalidHeader("invalid dither q_dtype")),
        };
        if !hdr_ok || pt_mode > 1 {
            return Err(LpcodecError::InvalidHeader("invalid dither header"));
        }
        let (pt_default, pt_bytes_len): (u64, usize) = if pt_mode == 0 {
            if (pt_hdr & wm) != pt_hdr {
                return Err(LpcodecError::InvalidHeader("non-canonical pt_default bits"));
            }
            (pt_hdr, 0usize)
        } else {
            if pt_hdr > (n as u64) {
                return Err(LpcodecError::InvalidHeader("passthrough count exceeds n"));
            }
            let pt_cnt = pt_hdr as usize;
            proof {
                assert((pt_cnt as nat) * (bw as nat) <= (isize::MAX as nat)) by (nonlinear_arith)
                    requires pt_cnt <= n, n <= (isize::MAX as usize) / 8, bw <= 8;
            }
            let pbl = pt_cnt * bw;
            if pbl >= sc_bytes.len() - DITHER_HEADER_BYTES {
                return Err(LpcodecError::TruncatedInput);
            }
            (0u64, pbl)
        };
        if DITHER_HEADER_BYTES + pt_bytes_len >= sc_bytes.len() {
            return Err(LpcodecError::TruncatedInput);
        }
        let inner_off = DITHER_HEADER_BYTES + pt_bytes_len;
        let pt_slice = &sc_bytes[DITHER_HEADER_BYTES..inner_off];
        let inner_slice = &sc_bytes[inner_off..];
        let sent_raw = min_sentinel_raw(q_dtype);
        let q_nd = NodataValue::Bits(sent_raw);
        let q_raw_orig = crate::lp_decode::decode_core_subchunk_verified(
            inner_slice, clipped, plan, q_dtype, q_nd, sent_raw,
        )?;

        let pt_total: usize = if pt_mode == 1 { pt_hdr as usize } else { 0 };
        let ghost target_opt = reconstruct_q_dither_loop_spec(
            Seq::empty(), q_raw_orig@, q_dtype, sent_raw, dtype, kind, sc_key,
            param_u64, b_bits, pt_mode, pt_default, pt_slice@, 0nat, 0int,
        );
        let mut out: Vec<u64> = Vec::with_capacity(n);
        let mut pt_idx: usize = 0;
        let mut i: usize = 0;
        let mut dstream = DitherStream16::new(sc_key);
        proof {
            assert(out@ =~= Seq::<u64>::empty());
            assert(spec_decode_dithered_subchunk_seq(
                sc_bytes@, clipped@, plan.perm_spec(), plan.groups_spec(),
                dtype, nodata, default_nodata_bits,
            ) == target_opt);
        }
        while i < n
            invariant
                0 <= i <= n,
                q_raw_orig@.len() == n,
                out@.len() == i,
                dstream.sc_key == sc_key,
                dstream.wf(sc_key),
                pt_mode <= 1,
                bw == dtype.byte_width_spec(),
                pt_mode == 1 ==> pt_slice@.len() == (pt_total as nat) * (bw as nat),
                pt_mode == 1 ==> pt_idx <= pt_total,
                matches!(q_dtype, Dtype::I8 | Dtype::I16 | Dtype::I32 | Dtype::I64),
                kind == DITHER_KIND_INT_ABS || kind == DITHER_KIND_FLOAT_ABS,
                kind == DITHER_KIND_INT_ABS ==> (!dtype.is_float_spec() && 3u64 <= param_u64 && param_u64 <= dtype.width_mask_spec()),
                kind == DITHER_KIND_FLOAT_ABS ==> (dtype.is_float_spec() && 1 <= b_bits <= 12),
                spec_decode_dithered_subchunk_seq(
                    sc_bytes@, clipped@, plan.perm_spec(), plan.groups_spec(),
                    dtype, nodata, default_nodata_bits,
                ) == target_opt,
                target_opt == reconstruct_q_dither_loop_spec(
                    out@, q_raw_orig@, q_dtype, sent_raw, dtype, kind, sc_key,
                    param_u64, b_bits, pt_mode, pt_default, pt_slice@, pt_idx as nat, i as int,
                ),
            decreases n - i,
        {
            proof { reveal(reconstruct_q_dither_loop_spec); }
            let ghost pre_out = out@;
            let qr = q_raw_orig[i];
            if qr == sent_raw {
                if pt_mode == 0 {
                    out.push(pt_default);
                    proof { assert(out@ =~= pre_out.push(pt_default)); }
                } else {
                    if pt_idx >= pt_total {
                        proof {
                            assert(((pt_idx as int) + 1) * (bw as int) > pt_slice@.len()) by (nonlinear_arith)
                                requires pt_slice@.len() == (pt_total as nat) * (bw as nat),
                                         pt_idx >= pt_total, bw >= 1;
                            assert(target_opt.is_none());
                        }
                        return Err(LpcodecError::InvalidHeader("passthrough word underflow"));
                    }
                    proof {
                        assert(pt_mode == 1u8);
                        assert(pt_slice@.len() == (pt_total as nat) * (bw as nat));
                        assert((pt_idx as nat) * (bw as nat) + (bw as nat) <= pt_slice@.len()
                            && ((pt_idx as int) + 1) * (bw as int) <= pt_slice@.len()
                            && ((pt_idx * bw) as int) == (pt_idx as int) * (bw as int))
                            by (nonlinear_arith)
                            requires pt_slice@.len() == (pt_total as nat) * (bw as nat),
                                     pt_idx < pt_total, bw >= 1;
                    }
                    let v = read_raw_element(pt_slice, dtype, pt_idx);
                    out.push(v);
                    proof { assert(out@ =~= pre_out.push(v)); }
                    pt_idx += 1;
                }
            } else {
                let q_i = int_raw_to_signed(q_dtype, qr);
                let r64 = dstream.get(i);
                let v = if kind == DITHER_KIND_INT_ABS {
                    let d_i = dither_int_mulhi64(r64, param_u64);
                    int_dither_recon(dtype, q_i, param_u64, d_i)
                } else {
                    float_abs_dither_recon(dtype, q_i, param_u64, b_bits, r64)
                };
                out.push(v);
                proof { assert(out@ =~= pre_out.push(v)); }
            }
            i += 1;
        }
        proof { reveal(reconstruct_q_dither_loop_spec); }
        if pt_mode == 1 && pt_idx != pt_total {
            proof {
                assert(((pt_idx as int) * (bw as int)) != (pt_slice@.len() as int)) by (nonlinear_arith)
                    requires pt_slice@.len() == (pt_total as nat) * (bw as nat),
                             pt_idx != pt_total, bw >= 1;
                assert(target_opt.is_none());
            }
            return Err(LpcodecError::InvalidHeader("trailing passthrough words"));
        }
        proof {
            if pt_mode == 1 {
                assert(((pt_idx as int) * (bw as int)) == (pt_slice@.len() as int)) by (nonlinear_arith)
                    requires pt_slice@.len() == (pt_total as nat) * (bw as nat),
                             pt_idx == pt_total;
            }
        }
        Ok(out)
    } else if kind == DITHER_KIND_FLOAT_REL {
        let drop_dith = aux as u32;
        let m = match dtype {
            Dtype::F16 => 10u32,
            Dtype::BF16 => 7u32,
            Dtype::F32 => 23u32,
            Dtype::F64 => 52u32,
            _ => 0u32,
        };
        if !dtype.is_float()
            || drop_dith < 1
            || drop_dith >= m
            || pt_mode != 0
            || param_u64 != 0
            || pt_hdr != 0
            || DITHER_HEADER_BYTES >= sc_bytes.len()
        {
            return Err(LpcodecError::InvalidHeader("invalid FloatRel dither header"));
        }
        let inner_slice = &sc_bytes[DITHER_HEADER_BYTES..];
        let wire_orig = crate::lp_decode::decode_core_subchunk_verified(
            inner_slice, clipped, plan, dtype, nodata, default_nodata_bits,
        )?;
        let mut out: Vec<u64> = Vec::with_capacity(n);
        let mut i: usize = 0;
        let mut dstream = DitherStream16::new(sc_key);
        while i < n
            invariant
                0 <= i <= n,
                wire_orig@.len() == n,
                out@.len() == i,
                dstream.sc_key == sc_key,
                dstream.wf(sc_key),
                dtype.is_float_spec(),
                1 <= drop_dith < crate::quant::float_mant_bits_spec(dtype),
                forall|j: int| #![trigger out@[j]] 0 <= j < i ==>
                    out@[j] == float_rel_dither_recon_spec(
                        dtype, nodata, wire_orig@[j], drop_dith, dither_u64_at_spec(sc_key, j as nat),
                    ),
            decreases n - i,
        {
            let r64 = dstream.get(i);
            let v = float_rel_dither_recon(dtype, nodata, wire_orig[i], drop_dith, r64);
            out.push(v);
            i += 1;
        }
        proof {
            assert(out@ =~= Seq::new(wire_orig@.len(), |j: int| {
                float_rel_dither_recon_spec(
                    dtype, nodata, wire_orig@[j], drop_dith, dither_u64_at_spec(sc_key, j as nat),
                )
            }));
        }
        Ok(out)
    } else {
        Err(LpcodecError::InvalidHeader("unknown dither kind"))
    }
}

// =========================================================================
// 5. Verified Dither Sub-Chunk Frame Builder (`assemble_dither_q_subchunk`)
// =========================================================================

#[inline]
fn push_le_u32(buf: &mut Vec<u8>, v: u32)
    ensures
        final(buf)@.len() == old(buf)@.len() + 4,
        forall|k: int| 0 <= k < old(buf)@.len() ==> #[trigger] final(buf)@[k] == old(buf)@[k],
        le_u32_at_spec(final(buf)@, old(buf)@.len() as int) == v,
{
    let ghost pre = buf@;
    let b0 = (v & 0xFF) as u8;
    let b1 = ((v >> 8) & 0xFF) as u8;
    let b2 = ((v >> 16) & 0xFF) as u8;
    let b3 = ((v >> 24) & 0xFF) as u8;
    buf.push(b0);
    buf.push(b1);
    buf.push(b2);
    buf.push(b3);
    proof {
        let off = pre.len() as int;
        assert(buf@[off] == b0 && buf@[off + 1] == b1 && buf@[off + 2] == b2 && buf@[off + 3] == b3);
        assert((((v & 0xFFu32) as u8 as u32)
            | ((((v >> 8u32) & 0xFFu32) as u8 as u32) << 8u32)
            | ((((v >> 16u32) & 0xFFu32) as u8 as u32) << 16u32)
            | ((((v >> 24u32) & 0xFFu32) as u8 as u32) << 24u32)) == v)
            by (bit_vector);
    }
}

#[inline]
fn push_le_u64(buf: &mut Vec<u8>, v: u64)
    ensures
        final(buf)@.len() == old(buf)@.len() + 8,
        forall|k: int| 0 <= k < old(buf)@.len() ==> #[trigger] final(buf)@[k] == old(buf)@[k],
        le_u64_at_spec(final(buf)@, old(buf)@.len() as int) == v,
{
    let ghost pre = buf@;
    let b0 = (v & 0xFF) as u8;
    let b1 = ((v >> 8) & 0xFF) as u8;
    let b2 = ((v >> 16) & 0xFF) as u8;
    let b3 = ((v >> 24) & 0xFF) as u8;
    let b4 = ((v >> 32) & 0xFF) as u8;
    let b5 = ((v >> 40) & 0xFF) as u8;
    let b6 = ((v >> 48) & 0xFF) as u8;
    let b7 = ((v >> 56) & 0xFF) as u8;
    buf.push(b0);
    buf.push(b1);
    buf.push(b2);
    buf.push(b3);
    buf.push(b4);
    buf.push(b5);
    buf.push(b6);
    buf.push(b7);
    proof {
        let off = pre.len() as int;
        assert(buf@[off] == b0 && buf@[off + 1] == b1 && buf@[off + 2] == b2 && buf@[off + 3] == b3
            && buf@[off + 4] == b4 && buf@[off + 5] == b5 && buf@[off + 6] == b6 && buf@[off + 7] == b7);
        assert((((v & 0xFFu64) as u8 as u64)
            | ((((v >> 8u64) & 0xFFu64) as u8 as u64) << 8u64)
            | ((((v >> 16u64) & 0xFFu64) as u8 as u64) << 16u64)
            | ((((v >> 24u64) & 0xFFu64) as u8 as u64) << 24u64)
            | ((((v >> 32u64) & 0xFFu64) as u8 as u64) << 32u64)
            | ((((v >> 40u64) & 0xFFu64) as u8 as u64) << 40u64)
            | ((((v >> 48u64) & 0xFFu64) as u8 as u64) << 48u64)
            | ((((v >> 56u64) & 0xFFu64) as u8 as u64) << 56u64)) == v)
            by (bit_vector);
    }
}

proof fn lemma_reconstruct_q_dither_loop_step_eq(
    acc: Seq<u64>,
    q_raw_orig: Seq<u64>,
    eff_raw_orig: Seq<u64>,
    q_dtype: Dtype,
    sent_raw: u64,
    dtype: Dtype,
    kind: u8,
    sc_key: [u32; 4],
    param_u64: u64,
    b_bits: u32,
    pt_mode: u8,
    pt_default: u64,
    pt_slice: Seq<u8>,
    pt_words: Seq<u64>,
    pt_idx: nat,
    i: int,
)
    requires
        0 <= i <= q_raw_orig.len(),
        eff_raw_orig.len() == q_raw_orig.len(),
        acc =~= eff_raw_orig.subrange(0, i),
        pt_mode <= 1u8,
        pt_mode == 1u8 ==> pt_slice.len() == pt_words.len() * (dtype.byte_width_spec() as nat),
        pt_mode == 1u8 ==> pt_idx <= pt_words.len(),
        pt_mode == 1u8 ==> (pt_words.len() - pt_idx) == count_eq_from_spec(q_raw_orig, sent_raw, i),
        pt_mode == 1u8 ==> forall|p: int| #![trigger pt_words[p]] 0 <= p < pt_words.len() ==>
            le_bytes_to_u64_spec(pt_slice, dtype, p * (dtype.byte_width_spec() as int)) == pt_words[p],
        forall|k: int| #![trigger q_raw_orig[k]] i <= k < q_raw_orig.len() ==> (
            (q_raw_orig[k] == sent_raw && pt_mode == 0u8 ==> eff_raw_orig[k] == pt_default)
            && (q_raw_orig[k] == sent_raw && pt_mode == 1u8 ==> ({
                let off_p = pt_idx + count_eq_from_spec(q_raw_orig, sent_raw, i) - count_eq_from_spec(q_raw_orig, sent_raw, k);
                off_p < pt_words.len() && eff_raw_orig[k] == pt_words[off_p as int]
            }))
            && (q_raw_orig[k] != sent_raw ==> eff_raw_orig[k] == ({
                let q_k = int_raw_to_signed_spec(q_dtype, q_raw_orig[k]);
                let r64 = dither_u64_at_spec(sc_key, k as nat);
                if kind == DITHER_KIND_INT_ABS {
                    int_dither_recon_spec(dtype, q_k, param_u64, dither_int_mulhi64_spec(r64, param_u64))
                } else {
                    float_abs_dither_recon_spec(dtype, q_k, param_u64, b_bits, r64)
                }
            }))
        ),
    ensures
        reconstruct_q_dither_loop_spec(
            acc, q_raw_orig, q_dtype, sent_raw, dtype, kind, sc_key, param_u64, b_bits,
            pt_mode, pt_default, pt_slice, pt_idx, i,
        ) == Some(eff_raw_orig),
    decreases q_raw_orig.len() - i,
{
    reveal(reconstruct_q_dither_loop_spec);
    let bw = dtype.byte_width_spec() as int;
    if i == q_raw_orig.len() {
        assert(eff_raw_orig.subrange(0, i) =~= eff_raw_orig);
        if pt_mode == 1u8 {
            assert(count_eq_from_spec(q_raw_orig, sent_raw, i) == 0nat);
            assert(pt_idx == pt_words.len());
            assert((pt_idx as int) * bw == pt_slice.len());
        }
    } else {
        let next_acc = acc.push(eff_raw_orig[i]);
        assert(next_acc =~= eff_raw_orig.subrange(0, i + 1));
        if q_raw_orig[i] == sent_raw {
            assert(count_eq_from_spec(q_raw_orig, sent_raw, i) == 1nat + count_eq_from_spec(q_raw_orig, sent_raw, i + 1));
            if pt_mode == 0u8 {
                assert(eff_raw_orig[i] == pt_default);
                lemma_reconstruct_q_dither_loop_step_eq(
                    next_acc, q_raw_orig, eff_raw_orig, q_dtype, sent_raw, dtype, kind, sc_key,
                    param_u64, b_bits, pt_mode, pt_default, pt_slice, pt_words, pt_idx, i + 1,
                );
            } else {
                let _ = q_raw_orig[i];
                assert(pt_idx < pt_words.len());
                assert(((pt_idx as int) + 1) * bw <= pt_slice.len()) by (nonlinear_arith)
                    requires pt_idx < pt_words.len(),
                             pt_slice.len() == (pt_words.len() as int) * bw,
                             bw >= 1;
                assert(eff_raw_orig[i] == pt_words[pt_idx as int]);
                assert(le_bytes_to_u64_spec(pt_slice, dtype, (pt_idx as int) * bw) == pt_words[pt_idx as int]);
                assert forall|k: int| #![trigger q_raw_orig[k]] (i + 1) <= k < q_raw_orig.len() && q_raw_orig[k] == sent_raw
                implies ({
                    let off_p = (pt_idx + 1) + count_eq_from_spec(q_raw_orig, sent_raw, i + 1) - count_eq_from_spec(q_raw_orig, sent_raw, k);
                    off_p < pt_words.len() && eff_raw_orig[k] == pt_words[off_p as int]
                }) by {};
                lemma_reconstruct_q_dither_loop_step_eq(
                    next_acc, q_raw_orig, eff_raw_orig, q_dtype, sent_raw, dtype, kind, sc_key,
                    param_u64, b_bits, pt_mode, pt_default, pt_slice, pt_words, pt_idx + 1, i + 1,
                );
            }
        } else {
            assert(count_eq_from_spec(q_raw_orig, sent_raw, i) == count_eq_from_spec(q_raw_orig, sent_raw, i + 1));
            let _ = q_raw_orig[i];
            lemma_reconstruct_q_dither_loop_step_eq(
                next_acc, q_raw_orig, eff_raw_orig, q_dtype, sent_raw, dtype, kind, sc_key,
                param_u64, b_bits, pt_mode, pt_default, pt_slice, pt_words, pt_idx, i + 1,
            );
        }
    }
}

fn build_dither_header_36(
    kind: u8,
    aux: u8,
    pt_mode: u8,
    sc_key: [u32; 4],
    param_u64: u64,
    pt_hdr: u64,
    cap: usize,
) -> (out: Vec<u8>)
    ensures
        out@.len() == 36,
        out@[0] == SC_TAG_DITHERED,
        out@[1] == kind,
        out@[2] == aux,
        out@[3] == pt_mode,
        le_u32_at_spec(out@, 4) == sc_key[0],
        le_u32_at_spec(out@, 8) == sc_key[1],
        le_u32_at_spec(out@, 12) == sc_key[2],
        le_u32_at_spec(out@, 16) == sc_key[3],
        le_u64_at_spec(out@, 20) == param_u64,
        le_u64_at_spec(out@, 28) == pt_hdr,
{
    let mut out: Vec<u8> = Vec::with_capacity(if cap >= 36 { cap } else { 36 });
    out.push(SC_TAG_DITHERED);
    let ghost s1 = out@;
    out.push(kind);
    let ghost s2 = out@;
    out.push(aux);
    let ghost s3 = out@;
    out.push(pt_mode);
    let ghost s4 = out@;
    proof {
        assert(s4[0] == s3[0] && s3[0] == s2[0] && s2[0] == s1[0] && s1[0] == SC_TAG_DITHERED);
        assert(s4[1] == s3[1] && s3[1] == s2[1] && s2[1] == kind);
        assert(s4[2] == s3[2] && s3[2] == aux);
        assert(s4[3] == pt_mode);
    }
    push_le_u32(&mut out, sc_key[0]);
    let ghost s8 = out@;
    push_le_u32(&mut out, sc_key[1]);
    let ghost s12 = out@;
    push_le_u32(&mut out, sc_key[2]);
    let ghost s16 = out@;
    push_le_u32(&mut out, sc_key[3]);
    let ghost s20 = out@;
    push_le_u64(&mut out, param_u64);
    let ghost s28 = out@;
    push_le_u64(&mut out, pt_hdr);
    proof {
        assert forall|bi: int| 0 <= bi < 4 implies out@[bi] == s4[bi] by {
            assert(out@[bi] == s28[bi] && s28[bi] == s20[bi] && s20[bi] == s16[bi] && s16[bi] == s12[bi] && s12[bi] == s8[bi] && s8[bi] == s4[bi]);
        };
        assert forall|bi: int| 4 <= bi < 8 implies out@[bi] == s8[bi] by {
            assert(out@[bi] == s28[bi] && s28[bi] == s20[bi] && s20[bi] == s16[bi] && s16[bi] == s12[bi] && s12[bi] == s8[bi]);
        };
        assert forall|bi: int| 8 <= bi < 12 implies out@[bi] == s12[bi] by {
            assert(out@[bi] == s28[bi] && s28[bi] == s20[bi] && s20[bi] == s16[bi] && s16[bi] == s12[bi]);
        };
        assert forall|bi: int| 12 <= bi < 16 implies out@[bi] == s16[bi] by {
            assert(out@[bi] == s28[bi] && s28[bi] == s20[bi] && s20[bi] == s16[bi]);
        };
        assert forall|bi: int| 16 <= bi < 20 implies out@[bi] == s20[bi] by {
            assert(out@[bi] == s28[bi] && s28[bi] == s20[bi]);
        };
        assert forall|bi: int| 20 <= bi < 28 implies out@[bi] == s28[bi] by {};
        assert(le_u32_at_spec(out@, 4) == le_u32_at_spec(s8, 4));
        assert(le_u32_at_spec(out@, 8) == le_u32_at_spec(s12, 8));
        assert(le_u32_at_spec(out@, 12) == le_u32_at_spec(s16, 12));
        assert(le_u32_at_spec(out@, 16) == le_u32_at_spec(s20, 16));
        assert(le_u64_at_spec(out@, 20) == le_u64_at_spec(s28, 20));
    }
    out
}

/// Assemble and verify a `0xA6` (`IntAbs` or `FloatAbs`) dithered sub-chunk buffer if it fits within
/// `raw_byte_len`, proving `spec_decode_dithered_subchunk_seq(bytes@) == Some(eff_raw_orig@)`!
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_assemble_q_dither_subchunk(
    kind: u8,
    q_id: u8,
    b_bits: u32,
    sc_key: [u32; 4],
    param_u64: u64,
    q_raw_orig: &[u64],
    eff_raw_orig: &[u64],
    pt_words: &[u64],
    all_pt_same: bool,
    pt_default: u64,
    sc_shape: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    enable_rice: bool,
    enable_slice_k: bool,
    enable_sparse_bg: bool,
    raw_byte_len: usize,
) -> (res: Option<Vec<u8>>)
    requires
        raw_byte_len <= usize::MAX / 8,
        q_raw_orig@.len() >= 1,
        q_raw_orig@.len() == eff_raw_orig@.len(),
        q_raw_orig@.len() as nat == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
        q_raw_orig@.len() <= (isize::MAX as usize) / 8,
        q_id <= 3u8,
        1 + q_raw_orig@.len() * (q_dtype_from_id_spec(q_id).unwrap().byte_width_spec() as nat) <= (usize::MAX / 8) as nat,
        plan.wf(sc_shape@.len()),
        forall|d: int| 0 <= d < sc_shape@.len() ==> #[trigger] sc_shape@[d] >= 1,
        kind == DITHER_KIND_INT_ABS || kind == DITHER_KIND_FLOAT_ABS,
        kind == DITHER_KIND_INT_ABS ==> (
            !dtype.is_float_spec() && b_bits == 0u32
            && 3u64 <= param_u64 && param_u64 <= dtype.width_mask_spec() && (param_u64 & 1u64) == 1u64
        ),
        kind == DITHER_KIND_FLOAT_ABS ==> (
            dtype.is_float_spec() && 1u32 <= b_bits && b_bits <= 12u32
            && valid_float_scale_sub_bits_spec(dtype, param_u64)
        ),
        (pt_default & dtype.width_mask_spec()) == pt_default,
        forall|p: int| #![trigger pt_words@[p]] 0 <= p < pt_words@.len() ==>
            (pt_words@[p] & dtype.width_mask_spec()) == pt_words@[p],
        ({
            let q_dtype = q_dtype_from_id_spec(q_id).unwrap();
            let sent_raw = min_sentinel_raw_spec(q_dtype);
            (forall|k: int| #![trigger q_raw_orig@[k]] 0 <= k < q_raw_orig@.len() ==>
                (q_raw_orig@[k] & q_dtype.width_mask_spec()) == q_raw_orig@[k])
            && (!all_pt_same ==> pt_words@.len() == count_eq_from_spec(q_raw_orig@, sent_raw, 0))
            && (pt_words@.len() <= q_raw_orig@.len())
            && forall|k: int| #![trigger q_raw_orig@[k]] 0 <= k < q_raw_orig@.len() ==> (
                (q_raw_orig@[k] == sent_raw && all_pt_same ==> eff_raw_orig@[k] == pt_default)
                && (q_raw_orig@[k] == sent_raw && !all_pt_same ==> ({
                    let off_p: int = (count_eq_from_spec(q_raw_orig@, sent_raw, 0) as int)
                        - (count_eq_from_spec(q_raw_orig@, sent_raw, k) as int);
                    0 <= off_p < pt_words@.len() && eff_raw_orig@[k] == pt_words@[off_p]
                }))
                && (q_raw_orig@[k] != sent_raw ==> eff_raw_orig@[k] == ({
                    let q_k = int_raw_to_signed_spec(q_dtype, q_raw_orig@[k]);
                    let r64 = dither_u64_at_spec(sc_key, k as nat);
                    if kind == DITHER_KIND_INT_ABS {
                        int_dither_recon_spec(dtype, q_k, param_u64, dither_int_mulhi64_spec(r64, param_u64))
                    } else {
                        float_abs_dither_recon_spec(dtype, q_k, param_u64, b_bits, r64)
                    }
                }))
            )
        }),
    ensures
        match res {
            Some(bytes) => {
                1 <= bytes@.len() <= raw_byte_len
                && bytes@[0] == SC_TAG_DITHERED
                && spec_decode_dithered_subchunk_seq(
                    bytes@,
                    sc_shape@,
                    plan.perm_spec(),
                    plan.groups_spec(),
                    dtype,
                    nodata,
                    crate::lp_encode::default_nodata_bits_spec(dtype, nodata),
                ) == Some(eff_raw_orig@)
            }
            None => true,
        },
{
    let q_dtype = q_dtype_from_id(q_id).unwrap();
    let sent_raw = min_sentinel_raw(q_dtype);
    let q_nd = NodataValue::Bits(sent_raw);
    let (_imode, inner_bytes) = crate::lp_encode::encode_one_subchunk_lossless(
        q_raw_orig,
        sc_shape,
        plan,
        q_dtype,
        q_nd,
        false,
        0,
        enable_rice,
        enable_slice_k,
        enable_sparse_bg,
    );
    let bw = dtype.byte_width();
    let pt_mode: u8 = if all_pt_same { 0u8 } else { 1u8 };
    let pt_bytes_len: usize = if all_pt_same {
        0usize
    } else {
        proof {
            assert((pt_words@.len() as nat) * (bw as nat) <= (isize::MAX as nat)) by (nonlinear_arith)
                requires pt_words@.len() <= q_raw_orig@.len(),
                         q_raw_orig@.len() <= (isize::MAX as usize) / 8,
                         bw <= 8;
        }
        pt_words.len() * bw
    };
    if inner_bytes.is_empty()
        || inner_bytes[0] == SC_TAG_DITHERED
        || DITHER_HEADER_BYTES > raw_byte_len
        || pt_bytes_len > raw_byte_len - DITHER_HEADER_BYTES
        || inner_bytes.len() > raw_byte_len - DITHER_HEADER_BYTES - pt_bytes_len
    {
        return None;
    }

    let aux: u8 = if kind == DITHER_KIND_INT_ABS {
        q_id
    } else {
        let b_u8 = b_bits as u8;
        let q_sh = q_id << 4;
        let a = q_sh | b_u8;
        proof {
            assert(q_id <= 3u8 && 1u32 <= b_bits && b_bits <= 12u32 && b_u8 == (b_bits as u8)
                && a == ((q_id << 4u8) | b_u8)
                ==> (a >> 4u8) == q_id && ((a & 0x0Fu8) as u32) == b_bits)
                by (bit_vector);
        }
        a
    };
    let pt_hdr: u64 = if all_pt_same {
        pt_default
    } else {
        pt_words.len() as u64
    };

    let total_len = DITHER_HEADER_BYTES + pt_bytes_len + inner_bytes.len();
    let mut out: Vec<u8> =
        build_dither_header_36(kind, aux, pt_mode, sc_key, param_u64, pt_hdr, total_len);
    let ghost hdr_seq = out@;

    let mut pt_buf: Vec<u8> = if !all_pt_same {
        let mut pb = crate::decoder::make_u8_zeros(pt_bytes_len);
        let mut pi: usize = 0;
        let pn = pt_words.len();
        while pi < pn
            invariant
                0 <= pi <= pn,
                pn == pt_words@.len(),
                bw == dtype.byte_width_spec(),
                pb@.len() == pn * bw,
                forall|p: int| #![trigger pt_words@[p]] 0 <= p < pn ==>
                    (pt_words@[p] & dtype.width_mask_spec()) == pt_words@[p],
                forall|p: int| #![trigger pt_words@[p]] 0 <= p < pi ==>
                    le_bytes_to_u64_spec(pb@, dtype, p * (bw as int)) == pt_words@[p],
            decreases pn - pi,
        {
            proof {
                assert((pi as nat) * (bw as nat) + (bw as nat) <= (pn as nat) * (bw as nat)) by (nonlinear_arith)
                    requires pi < pn, bw >= 1;
            }
            let ghost pre_pb = pb@;
            write_raw_element(&mut pb, dtype, pi, pt_words[pi]);
            proof {
                assert forall|p: int| #![trigger pt_words@[p]] 0 <= p < pi implies
                    le_bytes_to_u64_spec(pb@, dtype, p * (bw as int)) == pt_words@[p]
                by {
                    assert(p * (bw as int) + (bw as int) <= (pi as int) * (bw as int)) by (nonlinear_arith)
                        requires 0 <= p < pi, bw >= 1;
                    let off_p = p * (bw as int);
                    assert forall|bi: int| off_p <= bi < off_p + (bw as int) implies pb@[bi] == pre_pb[bi] by {};
                    assert(le_bytes_to_u64_spec(pb@, dtype, off_p) == le_bytes_to_u64_spec(pre_pb, dtype, off_p));
                };
            }
            pi += 1;
        }
        pb
    } else {
        Vec::new()
    };

    let mut bi: usize = 0;
    while bi < pt_buf.len()
        invariant
            0 <= bi <= pt_buf@.len(),
            out@.len() == 36 + bi,
            out@.subrange(0, 36) =~= hdr_seq,
            out@.subrange(36, 36 + (bi as int)) =~= pt_buf@.subrange(0, bi as int),
        decreases pt_buf@.len() - bi,
    {
        let b = pt_buf[bi];
        let ghost pre_o = out@;
        out.push(b);
        proof {
            assert(out@.subrange(0, 36) =~= pre_o.subrange(0, 36));
            assert(out@.subrange(36, 36 + (bi as int) + 1) =~= pt_buf@.subrange(0, (bi as int) + 1));
        }
        bi += 1;
    }
    let _ = &mut pt_buf;

    let inner_start = out.len();
    let mut ii: usize = 0;
    while ii < inner_bytes.len()
        invariant
            0 <= ii <= inner_bytes@.len(),
            inner_start == 36 + pt_buf@.len(),
            out@.len() == inner_start + ii,
            out@.subrange(0, 36) =~= hdr_seq,
            out@.subrange(36, inner_start as int) =~= pt_buf@,
            out@.subrange(inner_start as int, (inner_start + ii) as int) =~= inner_bytes@.subrange(0, ii as int),
        decreases inner_bytes@.len() - ii,
    {
        let b = inner_bytes[ii];
        let ghost pre_o = out@;
        out.push(b);
        proof {
            assert(out@.subrange(0, 36) =~= pre_o.subrange(0, 36));
            assert(out@.subrange(36, inner_start as int) =~= pre_o.subrange(36, inner_start as int));
            assert(out@.subrange(inner_start as int, (inner_start + ii + 1) as int)
                =~= inner_bytes@.subrange(0, (ii + 1) as int));
        }
        ii += 1;
    }

    proof {
        reveal(spec_decode_dithered_subchunk_seq);
        assert forall|hbi: int| 0 <= hbi < 36 implies out@[hbi] == hdr_seq[hbi] by {
            assert(out@.subrange(0, 36)[hbi] == hdr_seq[hbi]);
        };
        assert(out@.subrange(inner_start as int, out@.len() as int) =~= inner_bytes@);
        assert(out@[0] == hdr_seq[0] && out@[1] == hdr_seq[1] && out@[2] == hdr_seq[2] && out@[3] == hdr_seq[3]);
        assert(le_u32_at_spec(out@, 4) == le_u32_at_spec(hdr_seq, 4));
        assert(le_u32_at_spec(out@, 8) == le_u32_at_spec(hdr_seq, 8));
        assert(le_u32_at_spec(out@, 12) == le_u32_at_spec(hdr_seq, 12));
        assert(le_u32_at_spec(out@, 16) == le_u32_at_spec(hdr_seq, 16));
        assert(le_u64_at_spec(out@, 20) == le_u64_at_spec(hdr_seq, 20));
        assert(le_u64_at_spec(out@, 28) == le_u64_at_spec(hdr_seq, 28));
        assert(crate::lp_encode::default_nodata_bits_spec(q_dtype, q_nd) == sent_raw);
        crate::lp_decode::lemma_core_eq_one_subchunk_non_dithered(
            inner_bytes@, sc_shape@, plan.perm_spec(), plan.groups_spec(), q_dtype, q_nd, sent_raw,
        );
        assert(crate::lp_decode::spec_decode_core_subchunk_seq(
            inner_bytes@, sc_shape@, plan.perm_spec(), plan.groups_spec(), q_dtype, q_nd, sent_raw,
        ) == Some(q_raw_orig@));
        let dec_sc_key = [
            le_u32_at_spec(out@, 4),
            le_u32_at_spec(out@, 8),
            le_u32_at_spec(out@, 12),
            le_u32_at_spec(out@, 16),
        ];
        assert forall|k: int| #![trigger q_raw_orig@[k]] 0 <= k < q_raw_orig@.len()
        implies dither_u64_at_spec(dec_sc_key, k as nat) == dither_u64_at_spec(sc_key, k as nat)
        by {};
        lemma_reconstruct_q_dither_loop_step_eq(
            Seq::empty(),
            q_raw_orig@,
            eff_raw_orig@,
            q_dtype,
            sent_raw,
            dtype,
            kind,
            dec_sc_key,
            param_u64,
            b_bits,
            pt_mode,
            if all_pt_same { pt_default } else { 0u64 },
            pt_buf@,
            pt_words@,
            0nat,
            0int,
        );
    }
    Some(out)
}

/// Assemble and verify a `0xA6` `FloatRel` dithered sub-chunk buffer if it fits within `raw_byte_len`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_assemble_float_rel_dither_subchunk(
    drop_dith: u32,
    sc_key: [u32; 4],
    wire_orig: &[u64],
    eff_raw_orig: &[u64],
    sc_shape: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    enable_decimal: bool,
    sign_mag_mode: u8,
    enable_rice: bool,
    enable_slice_k: bool,
    enable_sparse_bg: bool,
    raw_byte_len: usize,
) -> (res: Option<Vec<u8>>)
    requires
        dtype.is_float_spec(),
        nodata.wf_for_dtype_spec(dtype),
        1 <= drop_dith < crate::quant::float_mant_bits_spec(dtype),
        raw_byte_len <= usize::MAX / 8,
        wire_orig@.len() >= 1,
        wire_orig@.len() == eff_raw_orig@.len(),
        wire_orig@.len() as nat == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
        wire_orig@.len() <= (isize::MAX as usize) / 8,
        1 + wire_orig@.len() * (dtype.byte_width_spec() as nat) <= (usize::MAX / 8) as nat,
        plan.wf(sc_shape@.len()),
        forall|d: int| 0 <= d < sc_shape@.len() ==> #[trigger] sc_shape@[d] >= 1,
        forall|k: int| #![trigger wire_orig@[k]] 0 <= k < wire_orig@.len() ==> (
            (wire_orig@[k] & dtype.width_mask_spec()) == wire_orig@[k]
            && eff_raw_orig@[k] == float_rel_dither_recon_spec(
                dtype, nodata, wire_orig@[k], drop_dith, dither_u64_at_spec(sc_key, k as nat),
            )
        ),
    ensures
        match res {
            Some(bytes) => {
                1 <= bytes@.len() <= raw_byte_len
                && bytes@[0] == SC_TAG_DITHERED
                && spec_decode_dithered_subchunk_seq(
                    bytes@,
                    sc_shape@,
                    plan.perm_spec(),
                    plan.groups_spec(),
                    dtype,
                    nodata,
                    crate::lp_encode::default_nodata_bits_spec(dtype, nodata),
                ) == Some(eff_raw_orig@)
            }
            None => true,
        },
{
    let (_imode, inner_bytes) = crate::lp_encode::encode_one_subchunk_lossless(
        wire_orig,
        sc_shape,
        plan,
        dtype,
        nodata,
        enable_decimal,
        sign_mag_mode,
        enable_rice,
        enable_slice_k,
        enable_sparse_bg,
    );
    if inner_bytes.is_empty()
        || inner_bytes[0] == SC_TAG_DITHERED
        || DITHER_HEADER_BYTES > raw_byte_len
        || inner_bytes.len() > raw_byte_len - DITHER_HEADER_BYTES
    {
        return None;
    }
    let mut out: Vec<u8> = build_dither_header_36(
        DITHER_KIND_FLOAT_REL,
        drop_dith as u8,
        0u8,
        sc_key,
        0u64,
        0u64,
        DITHER_HEADER_BYTES + inner_bytes.len(),
    );
    let ghost hdr_seq = out@;
    let mut ii: usize = 0;
    while ii < inner_bytes.len()
        invariant
            0 <= ii <= inner_bytes@.len(),
            out@.len() == 36 + ii,
            out@.subrange(0, 36) =~= hdr_seq,
            out@.subrange(36, 36 + (ii as int)) =~= inner_bytes@.subrange(0, ii as int),
        decreases inner_bytes@.len() - ii,
    {
        let b = inner_bytes[ii];
        let ghost pre_o = out@;
        out.push(b);
        proof {
            assert(out@.subrange(0, 36) =~= pre_o.subrange(0, 36));
            assert(out@.subrange(36, 36 + (ii as int) + 1) =~= inner_bytes@.subrange(0, (ii as int) + 1));
        }
        ii += 1;
    }
    proof {
        reveal(spec_decode_dithered_subchunk_seq);
        assert forall|hbi: int| 0 <= hbi < 36 implies out@[hbi] == hdr_seq[hbi] by {
            assert(out@.subrange(0, 36)[hbi] == hdr_seq[hbi]);
        };
        assert(1u32 <= drop_dith && drop_dith < 52u32 ==> ((drop_dith as u8) as u32) == drop_dith)
            by (bit_vector);
        assert(out@.subrange(36, out@.len() as int) =~= inner_bytes@);
        assert(out@[0] == hdr_seq[0] && out@[1] == hdr_seq[1] && out@[2] == hdr_seq[2] && out@[3] == hdr_seq[3]);
        assert(le_u32_at_spec(out@, 4) == sc_key[0]);
        assert(le_u32_at_spec(out@, 8) == sc_key[1]);
        assert(le_u32_at_spec(out@, 12) == sc_key[2]);
        assert(le_u32_at_spec(out@, 16) == sc_key[3]);
        assert(le_u64_at_spec(out@, 20) == 0u64);
        assert(le_u64_at_spec(out@, 28) == 0u64);
        let def_nd = crate::lp_encode::default_nodata_bits_spec(dtype, nodata);
        crate::lp_decode::lemma_core_eq_one_subchunk_non_dithered(
            inner_bytes@, sc_shape@, plan.perm_spec(), plan.groups_spec(), dtype, nodata, def_nd,
        );
        assert(eff_raw_orig@ =~= Seq::new(wire_orig@.len(), |j: int| {
            float_rel_dither_recon_spec(
                dtype, nodata, wire_orig@[j], drop_dith, dither_u64_at_spec(sc_key, j as nat),
            )
        }));
    }
    Some(out)
}

// =========================================================================
// 6. Verified Sub-Chunk Dither Encoders (`IntAbs`, `FloatAbs`, `FloatRel`)
// =========================================================================

proof fn lemma_count_eq_push(s: Seq<u64>, target: u64, x: u64, k: int)
    requires
        0 <= k <= s.len(),
    ensures
        count_eq_from_spec(s.push(x), target, k)
            == count_eq_from_spec(s, target, k) + (if x == target { 1nat } else { 0nat }),
    decreases s.len() - k,
{
    let sp = s.push(x);
    if k == s.len() {
        assert(count_eq_from_spec(s, target, k) == 0nat);
        assert(sp[k] == x);
        assert(count_eq_from_spec(sp, target, k + 1) == 0nat);
    } else {
        assert(sp[k] == s[k]);
        lemma_count_eq_push(s, target, x, k + 1);
    }
}

proof fn lemma_count_eq_bounds(s: Seq<u64>, target: u64, i: int, k: int)
    requires
        0 <= i <= k <= s.len(),
    ensures
        count_eq_from_spec(s, target, k) <= count_eq_from_spec(s, target, i),
        (k < s.len() && s[k] == target) ==> (
            count_eq_from_spec(s, target, k) >= 1nat
            && count_eq_from_spec(s, target, k) <= count_eq_from_spec(s, target, i)
        ),
    decreases k - i,
{
    if i < k {
        lemma_count_eq_bounds(s, target, i + 1, k);
    } else if k < s.len() && s[k] == target {
        assert(count_eq_from_spec(s, target, k) == 1nat + count_eq_from_spec(s, target, k + 1));
    }
}

#[inline]
fn round_div_signed_i128_exec(num: i128, den: i128) -> (q: i128)
    requires
        3 <= den <= 0xFFFF_FFFF_FFFF_FFFFi128,
        -0x1_8000_0000_0000_0000i128 <= num <= 0x1_8000_0000_0000_0000i128,
    ensures
        -0x1_0000_0000_0000_0000i128 <= q && q <= 0x1_0000_0000_0000_0000i128,
{
    let half = den / 2;
    let res: i128 = if num >= 0 {
        (num + half) / den
    } else {
        -((-num + half) / den)
    };
    proof {
        assert(-0x1_0000_0000_0000_0000i128 <= res && res <= 0x1_0000_0000_0000_0000i128)
            by (nonlinear_arith)
            requires 3 <= den <= 0xFFFF_FFFF_FFFF_FFFFi128,
                     half == (den as int) / 2,
                     -0x1_8000_0000_0000_0000i128 <= num <= 0x1_8000_0000_0000_0000i128,
                     num >= 0 ==> (res as int) == ((num as int) + (half as int)) / (den as int),
                     num < 0 ==> (res as int) == -((-(num as int) + (half as int)) / (den as int));
    }
    res
}

/// Coset-dither integrity predicate for integer `Tolerance::Absolute`:
/// element `local_idx` is either zero-error exact passthrough (`recon == raw`) or reconstructed
/// by the `LPCodec1` `Threefry-4x32-12` subtractive-dither operator (`int_dither_recon_spec`) on
/// an odd step `>= 3` at `(sc_key, local_idx)` (never undithered lossy quantization).
pub open spec fn int_elem_dither_or_exact_spec(
    dtype: Dtype,
    raw: u64,
    recon: u64,
    sc_key: [u32; 4],
    local_idx: nat,
) -> bool {
    recon == raw
    || exists|step: u64, q: i64|
        #![trigger int_dither_recon_spec(dtype, q, step, dither_int_mulhi64_spec(dither_u64_at_spec(sc_key, local_idx), step))]
        3u64 <= step && step <= dtype.width_mask_spec() && (step & 1u64) == 1u64
        && recon == int_dither_recon_spec(
            dtype,
            q,
            step,
            dither_int_mulhi64_spec(dither_u64_at_spec(sc_key, local_idx), step),
        )
}

/// Coset-dither integrity predicate for float `Tolerance::Absolute`:
/// element `local_idx` is either zero-error exact passthrough (`recon == raw`, or `-0.0 -> +0.0`
/// when `!keep_signed_zero`) or reconstructed by `float_abs_dither_recon_spec` (`soft_ieee_mul_i64`
/// on `(q << (B + 1)) - u_odd` with strictly odd `u_odd`, never undithered `DecimalScale`).
pub open spec fn float_abs_elem_dither_or_exact_spec(
    dtype: Dtype,
    raw: u64,
    recon: u64,
    keep_signed_zero: bool,
    sc_key: [u32; 4],
    local_idx: nat,
) -> bool {
    recon == raw
    || (!keep_signed_zero && crate::quant::float_is_zero_spec(dtype, raw) && recon == 0u64)
    || exists|scale_sub_bits: u64, b_bits: u32, q: i64|
        #![trigger float_abs_dither_recon_spec(dtype, q, scale_sub_bits, b_bits, dither_u64_at_spec(sc_key, local_idx))]
        valid_float_scale_sub_bits_spec(dtype, scale_sub_bits)
        && 1u32 <= b_bits && b_bits <= 12u32
        && recon == float_abs_dither_recon_spec(
            dtype,
            q,
            scale_sub_bits,
            b_bits,
            dither_u64_at_spec(sc_key, local_idx),
        )
}

/// Active `drop_dith` for `FloatRel` (`keepbits + 2 <= M`):
/// `(M - keepbits) - 1` for `keepbits >= 1` (`p_wire = keepbits + 1`), and `M - 2` at `keepbits == 0`
/// (`p_wire = 2`), guaranteeing `p_wire >= 2` (`2^drop_dith <= 2^(M - 2)`) so even the top normal
/// ditherable octave `exp == exp_mask - 2` stays strictly inside `w_exp <= exp_mask - 2` without
/// ever carrying into the decoder's `exp_mask - 1` passthrough rail!
pub open spec fn float_rel_drop_dith_spec(m: u32, keepbits: u32) -> u32 {
    if keepbits == 0u32 {
        sub(m, 2u32)
    } else {
        sub(sub(m, keepbits), 1u32)
    }
}

/// Active coset-dither predicate for float `Tolerance::Relative { keepbits }`:
/// `keepbits + 2 <= M`, `drop_dith = float_rel_drop_dith_spec(M, keepbits)`, and `recon` is
/// reconstructed by `float_rel_dither_recon_spec` at `(sc_key, local_idx)` from a quantized `wire_r`
/// whose low `drop_dith` mantissa bits are strictly `0` AND whose exponent lies strictly inside
/// `2 <= w_exp <= exp_mask - 2` (forbidding `w_exp == exp_mask - 1` rail-pinning!).
pub open spec fn float_rel_elem_dither_active_spec(
    dtype: Dtype,
    nodata: NodataValue,
    recon: u64,
    keepbits: u32,
    sc_key: [u32; 4],
    local_idx: nat,
) -> bool {
    let m = crate::quant::float_mant_bits_spec(dtype);
    let exp_mask = crate::quant::float_exp_mask_spec(dtype);
    keepbits <= 50u32 && add(keepbits, 2u32) <= m
    && ({
        let drop_dith: u32 = float_rel_drop_dith_spec(m, keepbits);
        let d_mask: u64 = sub(1u64 << drop_dith, 1u64);
        exists|wire_r: u64|
            #![trigger float_rel_dither_recon_spec(dtype, nodata, wire_r, drop_dith, dither_u64_at_spec(sc_key, local_idx))]
            (wire_r & dtype.width_mask_spec()) == wire_r
            && (wire_r & d_mask) == 0u64
            && !nodata.is_nodata_raw_spec(dtype, wire_r)
            && 2u64 <= crate::quant::float_exp_spec(dtype, wire_r)
            && add(crate::quant::float_exp_spec(dtype, wire_r), 1u64) < exp_mask
            && recon == float_rel_dither_recon_spec(
                dtype,
                nodata,
                wire_r,
                drop_dith,
                dither_u64_at_spec(sc_key, local_idx),
            )
    })
}

/// Whether `r` is in the active `FloatRel` dither exponent domain:
/// ALL normal octaves `2 <= exp <= exp_mask - 2` across ALL `0 <= keepbits <= M - 2`!
pub open spec fn float_rel_in_active_octave_spec(dtype: Dtype, r: u64, keepbits: u32) -> bool {
    let m = crate::quant::float_mant_bits_spec(dtype);
    let exp_mask = crate::quant::float_exp_mask_spec(dtype);
    let exp = crate::quant::float_exp_spec(dtype, r);
    keepbits <= 50u32
    && add(keepbits, 2u32) <= m
    && 2u64 <= exp
    && add(exp, 1u64) < exp_mask
}

/// Proxy 2 (Context-Independent Single-Element Purity):
/// Pure single-sample mathematical function mapping `(raw, r64)` -> `recon` for `FloatRel`
/// (`nodata in {None, FloatNaN}`, `exact_special_bits == None`), taking ZERO neighbor/tile arguments!
#[verifier::opaque]
pub open spec fn float_rel_dither_pure_elem_spec(
    dtype: Dtype,
    nodata: NodataValue,
    raw: u64,
    keepbits: u32,
    keep_signed_zero: bool,
    r64: u64,
) -> u64 {
    let w = dtype.bit_width_spec();
    let m = crate::quant::float_mant_bits_spec(dtype);
    let exp_mask = crate::quant::float_exp_mask_spec(dtype);
    let mant_mask = crate::quant::float_mant_mask_spec(dtype);
    let r_in: u64 = if !nodata.is_nodata_raw_spec(dtype, raw) && !keep_signed_zero {
        crate::quant::canonicalize_float_zero_raw_spec(dtype, raw)
    } else {
        raw
    };
    if keepbits > 50u32 || add(keepbits, 2u32) > m || nodata.is_nodata_raw_spec(dtype, r_in) {
        r_in
    } else {
        let exp0: u64 = (r_in >> m) & exp_mask;
        if exp0 < 2u64 || add(exp0, 1u64) >= exp_mask {
            r_in
        } else {
            let drop_dith: u32 = float_rel_drop_dith_spec(m, keepbits);
            let p_wire: u32 = sub(m, drop_dith);
            let d: u64 = r64 & sub(1u64 << drop_dith, 1u64);
            let sign: u64 = r_in & (1u64 << sub(w, 1u32));
            let mant0: u64 = r_in & mant_mask;
            let q_raw_loc: u64 = add(mant0, d) >> drop_dith;
            let wire_r: u64 = if q_raw_loc >= (1u64 << p_wire) {
                if add(exp0, 2u64) < exp_mask {
                    sign | (add(exp0, 1u64) << m)
                } else {
                    sign | (exp0 << m) | (sub(1u64 << p_wire, 1u64) << drop_dith)
                }
            } else {
                sign | (exp0 << m) | (q_raw_loc << drop_dith)
            };
            float_rel_dither_recon_spec(dtype, nodata, wire_r, drop_dith, r64)
        }
    }
}

/// Count how many of the 4 Klein-orbit realizations `{r, r ^ h, !r, (!r) ^ h}` equal `target`.
pub open spec fn klein4_orbit_count_eq_spec(
    f0: u64,
    f_h: u64,
    f_not: u64,
    f_not_h: u64,
    target: u64,
) -> nat {
    (if f0 == target { 1nat } else { 0nat })
        + (if f_h == target { 1nat } else { 0nat })
        + (if f_not == target { 1nat } else { 0nat })
        + (if f_not_h == target { 1nat } else { 0nat })
}

/// Proxy 1 (Klein 4-Group Orbit Min-Entropy Theorem):
/// If every point in a 4-element Klein orbit `{r, r ^ h, !r, (!r) ^ h}` differs from at least one
/// of its two generators (`^ h` or `!`), then NO output value `target` can appear more than
/// 2 times out of 4 (`Pr[Q_x(R) == target] <= 1/2`, Rényi min-entropy `H_inf >= 1 bit`).
pub proof fn lemma_klein4_orbit_multiplicity_le_2(
    f0: u64,
    f_h: u64,
    f_not: u64,
    f_not_h: u64,
    target: u64,
)
    requires
        f0 != f_h || f0 != f_not,
        f_h != f0 || f_h != f_not_h,
        f_not != f_not_h || f_not != f0,
        f_not_h != f_not || f_not_h != f_h,
    ensures
        klein4_orbit_count_eq_spec(f0, f_h, f_not, f_not_h, target) <= 2nat,
{
}

/// Second Klein 4-group generator for `FloatRel`:
/// - When `drop_dith >= 2` (`keepbits + 3 <= M`): quarter-step MSB-1 `1 << (drop_dith - 2)` (`Δ / 4` macro phase flip!),
/// - When `drop_dith == 1` (`keepbits + 2 == M`): tie bit `1 << 56`.
pub open spec fn float_rel_klein_g2_spec(drop_dith: u32) -> u64 {
    if drop_dith >= 2u32 {
        1u64 << sub(drop_dith, 2u32)
    } else {
        1u64 << 56u32
    }
}

pub proof fn lemma_klein4_commuting_distinct_and_closed(r: u64, g1: u64, g2: u64)
    requires
        g1 != 0u64,
        g2 != 0u64,
        g1 != g2,
    ensures
        ({
            let r1 = r ^ g1;
            let r2 = r ^ g2;
            let r12 = r ^ g1 ^ g2;
            r != r1 && r != r2 && r != r12 && r1 != r2 && r1 != r12 && r2 != r12
            && (r1 ^ g1) == r && (r1 ^ g2) == r12
            && (r2 ^ g1) == r12 && (r2 ^ g2) == r
            && (r12 ^ g1) == r2 && (r12 ^ g2) == r1
        }),
{
    assert({
        let r1 = r ^ g1;
        let r2 = r ^ g2;
        let r12 = r ^ g1 ^ g2;
        r != r1 && r != r2 && r != r12 && r1 != r2 && r1 != r12 && r2 != r12
        && (r1 ^ g1) == r && (r1 ^ g2) == r12
        && (r2 ^ g1) == r12 && (r2 ^ g2) == r
        && (r12 ^ g1) == r2 && (r12 ^ g2) == r1
    }) by (bit_vector)
        requires g1 != 0u64, g2 != 0u64, g1 != g2;
}

/// Proxy 3 (Antithetic Involution Symmetry `r64 <-> !r64`):
/// Proves exact zero-sum perturbation symmetry for `FloatAbs` (`u_odd(r) + u_odd(!r) == 0`)
/// and `FloatRel` (`(d(r) + tie(r) - half) + (d(!r) + tie(!r) - half) == 0`).
pub proof fn lemma_dither_antithetic_involution(r64: u64, b_bits: u32, drop_dith: u32)
    ensures
        (1u32 <= b_bits && b_bits <= 12u32) ==> (
            (dither_dyadic_odd_spec(r64, b_bits) as int)
                + (dither_dyadic_odd_spec(!r64, b_bits) as int) == 0
        ),
        (1u32 <= drop_dith && drop_dith <= 51u32) ==> ({
            let dm: u64 = sub(1u64 << drop_dith, 1u64);
            let t0: int = ((r64 & dm) as int) + (((r64 >> 56u32) & 1u64) as int);
            let t1: int = (((!r64) & dm) as int) + ((((!r64) >> 56u32) & 1u64) as int);
            t0 + t1 == ((1u64 << drop_dith) as int)
        }),
{
    if 1u32 <= b_bits && b_bits <= 12u32 {
        assert({
            let u0 = dither_dyadic_odd_spec(r64, b_bits);
            let u1 = dither_dyadic_odd_spec(!r64, b_bits);
            add(u0, u1) == 0i64 && -4095i64 <= u0 && u0 <= 4095i64 && -4095i64 <= u1 && u1 <= 4095i64
        }) by (bit_vector)
            requires 1u32 <= b_bits && b_bits <= 12u32;
        assert({
            let u0 = dither_dyadic_odd_spec(r64, b_bits);
            let u1 = dither_dyadic_odd_spec(!r64, b_bits);
            -4095i64 <= u0 && u0 <= 4095i64 && -4095i64 <= u1 && u1 <= 4095i64
            ==> (add(u0, u1) as int) == (u0 as int) + (u1 as int)
        }) by (bit_vector);
    }
    if 1u32 <= drop_dith && drop_dith <= 51u32 {
        assert({
            let dm: u64 = sub(1u64 << drop_dith, 1u64);
            let a0: u64 = r64 & dm;
            let b0: u64 = (r64 >> 56u32) & 1u64;
            let a1: u64 = (!r64) & dm;
            let b1: u64 = ((!r64) >> 56u32) & 1u64;
            a0 <= dm && a1 <= dm && b0 <= 1u64 && b1 <= 1u64
            && dm < 0x0010_0000_0000_0000u64
            && add(add(a0, b0), add(a1, b1)) == (1u64 << drop_dith)
            && (add(a0, b0) as nat) == (a0 as nat) + (b0 as nat)
            && (add(a1, b1) as nat) == (a1 as nat) + (b1 as nat)
            && (add(add(a0, b0), add(a1, b1)) as nat) == (add(a0, b0) as nat) + (add(a1, b1) as nat)
        }) by (bit_vector)
            requires 1u32 <= drop_dith && drop_dith <= 51u32;
    }
}

/// Coset-dither integrity predicate for float `Tolerance::Relative` / `RelativeUnsignedZero`:
/// element `local_idx` is either zero-error exact passthrough (`recon == raw`, or `-0.0 -> +0.0`
/// under `RelativeUnsignedZero`) or actively coset-dithered via `float_rel_elem_dither_active_spec`
/// (never undithered `bitround_raw`).
pub open spec fn float_rel_elem_dither_or_exact_spec(
    dtype: Dtype,
    nodata: NodataValue,
    raw: u64,
    recon: u64,
    keepbits: u32,
    keep_signed_zero: bool,
    sc_key: [u32; 4],
    local_idx: nat,
) -> bool {
    recon == raw
    || (!keep_signed_zero && crate::quant::float_is_zero_spec(dtype, raw) && recon == 0u64)
    || float_rel_elem_dither_active_spec(dtype, nodata, recon, keepbits, sc_key, local_idx)
}

pub open spec fn tile_int_abs_dither_integrity_spec(
    dtype: Dtype,
    orig_tile: Seq<u64>,
    dec_tile: Seq<u64>,
    dither_key_opt: Option<[u32; 4]>,
    sc_plan_is_none: bool,
    tile_idx: nat,
) -> bool {
    !(sc_plan_is_none && dither_key_opt.is_some())
    || ({
        let sc_key = derive_subchunk_key_spec(dither_key_opt.unwrap(), tile_idx as u64);
        forall|j: int| #![trigger dec_tile[j]] 0 <= j < dec_tile.len() ==>
            int_elem_dither_or_exact_spec(dtype, orig_tile[j], dec_tile[j], sc_key, j as nat)
    })
}

pub open spec fn tile_float_abs_dither_integrity_spec(
    dtype: Dtype,
    orig_tile: Seq<u64>,
    dec_tile: Seq<u64>,
    keep_signed_zero: bool,
    dither_key_opt: Option<[u32; 4]>,
    sc_plan_is_none: bool,
    tile_idx: nat,
) -> bool {
    !(sc_plan_is_none && dither_key_opt.is_some())
    || ({
        let sc_key = derive_subchunk_key_spec(dither_key_opt.unwrap(), tile_idx as u64);
        forall|j: int| #![trigger dec_tile[j]] 0 <= j < dec_tile.len() ==>
            float_abs_elem_dither_or_exact_spec(
                dtype, orig_tile[j], dec_tile[j], keep_signed_zero, sc_key, j as nat,
            )
    })
}

pub open spec fn tile_float_rel_dither_integrity_spec(
    dtype: Dtype,
    nodata: NodataValue,
    orig_tile: Seq<u64>,
    dec_tile: Seq<u64>,
    keepbits: u32,
    exact_special_bits: Option<u64>,
    dither_key_opt: Option<[u32; 4]>,
    sc_plan_is_none: bool,
    tile_idx: nat,
) -> bool {
    !(sc_plan_is_none && dither_key_opt.is_some())
    || ({
        let sc_key = derive_subchunk_key_spec(dither_key_opt.unwrap(), tile_idx as u64);
        forall|j: int| #![trigger dec_tile[j]] 0 <= j < dec_tile.len() ==> (
            float_rel_elem_dither_or_exact_spec(
                dtype, nodata, orig_tile[j], dec_tile[j], keepbits, true, sc_key, j as nat,
            )
            && ((keepbits <= 50u32
                && add(keepbits, 2u32) <= crate::quant::float_mant_bits_spec(dtype)
                && matches!(nodata, NodataValue::None | NodataValue::FloatNaN)
                && exact_special_bits.is_none())
                ==> (
                    dec_tile[j] == float_rel_dither_pure_elem_spec(
                        dtype, nodata, orig_tile[j], keepbits, true, dither_u64_at_spec(sc_key, j as nat),
                    )
                    && ((!nodata.is_nodata_raw_spec(dtype, orig_tile[j])
                        && float_rel_in_active_octave_spec(dtype, orig_tile[j], keepbits))
                        ==> float_rel_elem_dither_active_spec(
                            dtype, nodata, dec_tile[j], keepbits, sc_key, j as nat,
                        ))
                ))
        )
    })
}

/// Chunk-level coset-dither integrity predicate across all `num_elems` elements for `Absolute` /
/// heteroscedastic maps when `dither != DitherMode::None`.
pub open spec fn chunk_abs_dither_integrity_spec(
    data: Seq<u8>,
    dec_bytes: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    sc_shape: Seq<usize>,
    dither: DitherMode,
    preserve_signed_zero: Option<bool>,
    dither_chunk_key: Option<[u32; 4]>,
) -> bool {
    let num_elems = shape_prod_spec(shape, shape.len() as int);
    if num_elems == 0 || matches!(dither, DitherMode::None) {
        true
    } else {
        dither_chunk_key.is_some()
        && (match dither {
            DitherMode::Seeded(k) | DitherMode::SeededWithRelative(k) => dither_chunk_key == Some(k),
            _ => true,
        })
        && ({
            let ck = dither_chunk_key.unwrap();
            let bw = dtype.byte_width_spec() as int;
            let grid_seq = crate::tile_proof::grid_dims_spec(shape, sc_shape);
            let csc_seq = crate::tile_proof::clamped_sc_spec(shape, sc_shape);
            let keep_sz: bool = match preserve_signed_zero {
                Some(b) => b,
                None => true,
            };
            forall|i: int| #![trigger le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                0 <= i < num_elems as int ==> ({
                    let r0 = le_bytes_to_u64_spec(data, dtype, i * bw);
                    let r1 = le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                    let tid = crate::tile_proof::elem_tile_id_spec(shape, grid_seq, csc_seq, i as nat);
                    let orig = crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tid);
                    let clip = crate::tile_proof::grid_tile_clipped_spec(shape, grid_seq, csc_seq, tid);
                    let loc = crate::tile_proof::tile_local_idx_spec(shape, orig, clip, i as nat);
                    let sc_key = derive_subchunk_key_spec(ck, tid as u64);
                    if dtype.is_float_spec() {
                        float_abs_elem_dither_or_exact_spec(dtype, r0, r1, keep_sz, sc_key, loc)
                    } else {
                        int_elem_dither_or_exact_spec(dtype, r0, r1, sc_key, loc)
                    }
                })
        })
    }
}

/// Chunk-level coset-dither + active-octave non-degeneracy predicate for `Relative` / `RelativeUnsignedZero`
/// when `dither` is `AutoWithRelative` or `SeededWithRelative`.
pub open spec fn chunk_rel_dither_integrity_spec(
    data: Seq<u8>,
    dec_bytes: Seq<u8>,
    dtype: Dtype,
    nodata: NodataValue,
    shape: Seq<usize>,
    sc_shape: Seq<usize>,
    keepbits: u32,
    keep_signed_zero: bool,
    exact_special_bits: Option<u64>,
    dither: DitherMode,
    dither_chunk_key: Option<[u32; 4]>,
) -> bool {
    let num_elems = shape_prod_spec(shape, shape.len() as int);
    if num_elems == 0
        || !matches!(dither, DitherMode::AutoWithRelative | DitherMode::SeededWithRelative(_))
    {
        true
    } else {
        dither_chunk_key.is_some()
        && (match dither {
            DitherMode::SeededWithRelative(k) => dither_chunk_key == Some(k),
            _ => true,
        })
        && ({
            let ck = dither_chunk_key.unwrap();
            let bw = dtype.byte_width_spec() as int;
            let grid_seq = crate::tile_proof::grid_dims_spec(shape, sc_shape);
            let csc_seq = crate::tile_proof::clamped_sc_spec(shape, sc_shape);
            forall|i: int| #![trigger le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                0 <= i < num_elems as int ==> ({
                    let r0 = le_bytes_to_u64_spec(data, dtype, i * bw);
                    let r1 = le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                    let tid = crate::tile_proof::elem_tile_id_spec(shape, grid_seq, csc_seq, i as nat);
                    let orig = crate::tile_proof::grid_tile_origin_spec(grid_seq, csc_seq, tid);
                    let clip = crate::tile_proof::grid_tile_clipped_spec(shape, grid_seq, csc_seq, tid);
                    let loc = crate::tile_proof::tile_local_idx_spec(shape, orig, clip, i as nat);
                    let sc_key = derive_subchunk_key_spec(ck, tid as u64);
                    float_rel_elem_dither_or_exact_spec(
                        dtype, nodata, r0, r1, keepbits, keep_signed_zero, sc_key, loc,
                    )
                    && ((keepbits <= 50u32
                        && add(keepbits, 2u32) <= crate::quant::float_mant_bits_spec(dtype)
                        && matches!(nodata, NodataValue::None | NodataValue::FloatNaN)
                        && exact_special_bits.is_none())
                        ==> (
                            r1 == float_rel_dither_pure_elem_spec(
                                dtype, nodata, r0, keepbits, keep_signed_zero, dither_u64_at_spec(sc_key, loc),
                            )
                            && ((!nodata.is_nodata_raw_spec(dtype, r0)
                                && float_rel_in_active_octave_spec(dtype, r0, keepbits))
                                ==> float_rel_elem_dither_active_spec(
                                    dtype, nodata, r1, keepbits, sc_key, loc,
                                ))
                        ))
                })
        })
    }
}

/// Verified integer `Tolerance::Absolute` dithered sub-chunk encoder:
/// preserves `nodata`, exact `0 -> 0` (`SUBTRACTIVE_DITHER_2`), unsigned `[0, U_max]` rails within `step / 2`,
/// and optional `exact_special_bits`, checking every active element via `int_abs_elem_check_exec`!
#[cfg_attr(verus_only, verifier::rlimit(35))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_one_subchunk_int_dither_verified(
    raw_orig: &[u64],
    sc_shape: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    int_step: u64,
    sc_key: [u32; 4],
    exact_special_bits: Option<u64>,
    enable_rice: bool,
    enable_slice_k: bool,
    enable_sparse_bg: bool,
) -> (res: (u64, Vec<u8>, Ghost<Seq<u64>>))
    requires
        raw_orig@.len() >= 1,
        !dtype.is_float_spec(),
        crate::quant::int_step_valid_for_dtype_spec(dtype, int_step),
        3u64 <= int_step && int_step <= dtype.width_mask_spec() && (int_step & 1u64) == 1u64,
        plan.wf(sc_shape@.len()),
        forall|d: int| 0 <= d < sc_shape@.len() ==> #[trigger] sc_shape@[d] >= 1,
        raw_orig@.len() == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
        raw_orig@.len() <= ((isize::MAX as usize) / 8) as nat,
        1 + raw_orig@.len() * (dtype.byte_width_spec() as nat) <= (usize::MAX / 8) as nat,
        nodata.wf_for_dtype_spec(dtype),
        forall|i: int| #![trigger raw_orig@[i]] 0 <= i < raw_orig@.len() ==>
            (raw_orig@[i] & dtype.width_mask_spec()) == raw_orig@[i],
    ensures
        1 <= res.1@.len() <= 1 + raw_orig@.len() * dtype.byte_width_spec(),
        res.2@.len() == raw_orig@.len(),
        crate::lp_decode::spec_decode_one_subchunk(
            res.1@,
            sc_shape@,
            *plan,
            dtype,
            nodata,
            crate::lp_encode::default_nodata_bits_spec(dtype, nodata),
        ) == Some(res.2@),
        forall|i: int| #![trigger raw_orig@[i]] #![trigger res.2@[i]] 0 <= i < raw_orig@.len() ==> (
            crate::quant::int_abs_elem_ok(dtype, nodata, raw_orig@[i], res.2@[i], int_step)
            && int_elem_dither_or_exact_spec(dtype, raw_orig@[i], res.2@[i], sc_key, i as nat)
        ),
{
    let n = raw_orig.len();
    let bw = dtype.byte_width();
    let wm = dtype.width_mask();
    let w = dtype.bit_width();
    let raw_byte_len: usize = 1 + n * bw;
    let q_id: u8 = if w == 8 {
        0u8
    } else if w == 16 {
        1u8
    } else if w == 32 {
        2u8
    } else {
        3u8
    };
    let q_dtype = q_dtype_from_id(q_id).unwrap();
    let sent_raw = min_sentinel_raw(q_dtype);
    let q_wm = q_dtype.width_mask();
    let half_step: u64 = int_step / 2;
    let mid_u: i128 = if dtype.is_unsigned_int() {
        let s128 = int_step as u128;
        let max_qu = (wm as u128 + s128 / 2) / s128;
        proof {
            assert(max_qu <= wm as u128) by (nonlinear_arith)
                requires s128 >= 3, wm <= 0xFFFF_FFFF_FFFF_FFFFu64,
                         max_qu == ((wm as u128) + s128 / 2) / (s128 as int);
        }
        (max_qu / 2) as i128
    } else {
        0i128
    };

    let mut q_raw_orig: Vec<u64> = Vec::with_capacity(n);
    let mut eff_raw_orig: Vec<u64> = Vec::with_capacity(n);
    let mut pt_words: Vec<u64> = Vec::new();
    let mut all_pt_same = true;
    let mut pt_default: u64 = 0u64;
    let mut dstream = DitherStream16::new(sc_key);
    proof {
        assert((0u64 & wm) == 0u64) by (bit_vector);
    }

    let mut idx: usize = 0;
    while idx < n
        invariant
            0 <= idx <= n,
            n == raw_orig@.len(),
            dstream.sc_key == sc_key,
            dstream.wf(sc_key),
            !dtype.is_float_spec(),
            3u64 <= int_step && int_step <= wm && wm == dtype.width_mask_spec(),
            q_id <= 3u8,
            q_dtype == q_dtype_from_id_spec(q_id).unwrap(),
            q_wm == q_dtype.width_mask_spec(),
            sent_raw == min_sentinel_raw_spec(q_dtype),
            (sent_raw & q_wm) == sent_raw,
            (pt_default & wm) == pt_default,
            half_step == int_step / 2u64,
            0 <= mid_u && mid_u <= 0x7FFF_FFFF_FFFF_FFFFi128,
            q_raw_orig@.len() == idx,
            eff_raw_orig@.len() == idx,
            pt_words@.len() == count_eq_from_spec(q_raw_orig@, sent_raw, 0),
            pt_words@.len() <= idx,
            forall|j: int| #![trigger raw_orig@[j]] 0 <= j < n ==> (raw_orig@[j] & wm) == raw_orig@[j],
            forall|p: int| #![trigger pt_words@[p]] 0 <= p < pt_words@.len() ==> (pt_words@[p] & wm) == pt_words@[p],
            all_pt_same ==> forall|p: int| #![trigger pt_words@[p]] 0 <= p < pt_words@.len() ==> pt_words@[p] == pt_default,
            forall|k: int| #![trigger q_raw_orig@[k]] #![trigger eff_raw_orig@[k]] 0 <= k < idx ==> (
                (q_raw_orig@[k] & q_wm) == q_raw_orig@[k]
                && (eff_raw_orig@[k] & wm) == eff_raw_orig@[k]
                && crate::quant::int_abs_elem_ok(dtype, nodata, raw_orig@[k], eff_raw_orig@[k], int_step)
                && (q_raw_orig@[k] == sent_raw ==> ({
                    let off_p: int = (count_eq_from_spec(q_raw_orig@, sent_raw, 0) as int)
                        - (count_eq_from_spec(q_raw_orig@, sent_raw, k) as int);
                    0 <= off_p < pt_words@.len()
                        && eff_raw_orig@[k] == pt_words@[off_p]
                        && eff_raw_orig@[k] == raw_orig@[k]
                        && (all_pt_same ==> eff_raw_orig@[k] == pt_default)
                }))
                && (q_raw_orig@[k] != sent_raw ==> eff_raw_orig@[k] == int_dither_recon_spec(
                    dtype,
                    int_raw_to_signed_spec(q_dtype, q_raw_orig@[k]),
                    int_step,
                    dither_int_mulhi64_spec(dither_u64_at_spec(sc_key, k as nat), int_step),
                ))
            ),
        decreases n - idx,
    {
        let r = raw_orig[idx];
        let is_special = match exact_special_bits {
            Some(sb) => r == (sb & wm),
            None => false,
        };
        let is_rail_u = dtype.is_unsigned_int() && (r <= half_step || r >= wm - half_step);
        let skip = nodata.is_nodata_raw(dtype, r) || r == 0 || is_special || is_rail_u;

        let mut used_active = false;
        let mut active_qr = 0u64;
        let mut active_recon = 0u64;

        if !skip {
            let r64 = dstream.get(idx);
            let d_i = dither_int_mulhi64(r64, int_step);
            let x_i128: i128 = if dtype.is_unsigned_int() {
                r as i128
            } else {
                int_raw_to_signed(dtype, r) as i128
            };
            proof {
                assert(-0x8000_0000_0000_0000i128 <= x_i128 && x_i128 <= 0xFFFF_FFFF_FFFF_FFFFi128);
                assert(-0x8000_0000_0000_0000i128 <= (d_i as i128) && (d_i as i128) <= 0x7FFF_FFFF_FFFF_FFFFi128);
            }
            let qu = round_div_signed_i128_exec(x_i128 + (d_i as i128), int_step as i128) as i128;
            let q_diff = qu - mid_u;
            let q_cand: i64 = if q_diff < (i64::MIN as i128) {
                i64::MIN
            } else if q_diff > (i64::MAX as i128) {
                i64::MAX
            } else {
                q_diff as i64
            };
            let qr = int_signed_to_raw(q_dtype, q_cand);
            proof {
                assert((qr & q_wm) == qr) by (bit_vector)
                    requires (q_wm == 0xFFu64 && qr <= 0xFFu64)
                          || (q_wm == 0xFFFFu64 && qr <= 0xFFFFu64)
                          || (q_wm == 0xFFFF_FFFFu64 && qr <= 0xFFFF_FFFFu64)
                          || (q_wm == 0xFFFF_FFFF_FFFF_FFFFu64);
            }
            if qr != sent_raw {
                let q_dec = int_raw_to_signed(q_dtype, qr);
                let recon = int_dither_recon(dtype, q_dec, int_step, d_i);
                if crate::quant::int_abs_elem_check_exec(dtype, nodata, r, recon, int_step) {
                    used_active = true;
                    active_qr = qr;
                    active_recon = recon;
                }
            }
        }

        let ghost pre_q = q_raw_orig@;
        let ghost pre_e = eff_raw_orig@;
        let ghost pre_pt = pt_words@;
        if used_active {
            q_raw_orig.push(active_qr);
            eff_raw_orig.push(active_recon);
            proof {
                lemma_count_eq_push(pre_q, sent_raw, active_qr, 0);
                assert forall|k: int| #![trigger q_raw_orig@[k]] 0 <= k < idx && q_raw_orig@[k] == sent_raw
                implies ({
                    let off_p: int = (count_eq_from_spec(q_raw_orig@, sent_raw, 0) as int)
                        - (count_eq_from_spec(q_raw_orig@, sent_raw, k) as int);
                    0 <= off_p < pt_words@.len() && eff_raw_orig@[k] == pt_words@[off_p]
                }) by {
                    assert(q_raw_orig@[k] == pre_q[k]);
                    lemma_count_eq_push(pre_q, sent_raw, active_qr, k);
                    lemma_count_eq_bounds(pre_q, sent_raw, 0, k);
                };
            }
        } else {
            if pt_words.is_empty() {
                pt_default = r;
            } else if r != pt_default {
                all_pt_same = false;
            }
            q_raw_orig.push(sent_raw);
            eff_raw_orig.push(r);
            pt_words.push(r);
            proof {
                lemma_count_eq_push(pre_q, sent_raw, sent_raw, 0);
                lemma_count_eq_push(pre_q, sent_raw, sent_raw, idx as int);
                assert(count_eq_from_spec(pre_q, sent_raw, idx as int) == 0nat);
                assert(q_raw_orig@[idx as int] == sent_raw);
                assert(pt_words@[pre_pt.len() as int] == r);
                assert forall|k: int| #![trigger q_raw_orig@[k]] 0 <= k < idx && q_raw_orig@[k] == sent_raw
                implies ({
                    let off_p: int = (count_eq_from_spec(q_raw_orig@, sent_raw, 0) as int)
                        - (count_eq_from_spec(q_raw_orig@, sent_raw, k) as int);
                    0 <= off_p < pt_words@.len() && eff_raw_orig@[k] == pt_words@[off_p]
                }) by {
                    assert(q_raw_orig@[k] == pre_q[k]);
                    lemma_count_eq_push(pre_q, sent_raw, sent_raw, k);
                    lemma_count_eq_bounds(pre_q, sent_raw, 0, k);
                    let off_old: int = (count_eq_from_spec(pre_q, sent_raw, 0) as int)
                        - (count_eq_from_spec(pre_q, sent_raw, k) as int);
                    assert(pt_words@[off_old] == pre_pt[off_old]);
                };
            }
        }
        idx += 1;
    }
    proof {
        assert forall|k: int| #![trigger raw_orig@[k]] #![trigger eff_raw_orig@[k]] 0 <= k < n
        implies int_elem_dither_or_exact_spec(dtype, raw_orig@[k], eff_raw_orig@[k], sc_key, k as nat)
        by {
            if q_raw_orig@[k] != sent_raw {
                let qk = int_raw_to_signed_spec(q_dtype, q_raw_orig@[k]);
                assert(eff_raw_orig@[k] == int_dither_recon_spec(
                    dtype,
                    qk,
                    int_step,
                    dither_int_mulhi64_spec(dither_u64_at_spec(sc_key, k as nat), int_step),
                ));
            }
        };
    }

    if let Some(bytes) = try_assemble_q_dither_subchunk(
        DITHER_KIND_INT_ABS,
        q_id,
        0u32,
        sc_key,
        int_step,
        q_raw_orig.as_slice(),
        eff_raw_orig.as_slice(),
        pt_words.as_slice(),
        all_pt_same,
        pt_default,
        sc_shape,
        plan,
        dtype,
        nodata,
        enable_rice,
        enable_slice_k,
        enable_sparse_bg,
        raw_byte_len,
    ) {
        proof {
            crate::order::lemma_shape_prod_eq_suffix_prod(sc_shape@);
        }
        let _eff_s = plan.effective_shape_checked_wf(sc_shape).unwrap();
        proof {
            reveal(crate::lp_decode::spec_decode_one_subchunk_seq);
            let bb = crate::bitstream::bytes_bits(bytes@);
            crate::bitstream::lemma_bytes_bits(bytes@);
            assert(crate::bitstream::wbits(bb, 8 * 0int, 8) == 166nat);
            assert(crate::bitstream::wbits(bb, 0, 8) == 166nat);
            crate::bitstream::lemma_wbits_split(bb, 0, 2, 6);
            crate::bitstream::lemma_wbits_bound(bb, 0, 2);
            vstd::arithmetic::power2::lemma2_to64();
            assert(crate::bitstream::wbits(bb, 0, 2) == 2nat) by (nonlinear_arith)
                requires crate::bitstream::wbits(bb, 0, 8) == 166nat,
                         crate::bitstream::wbits(bb, 0, 8) == crate::bitstream::wbits(bb, 0, 2) + 4nat * crate::bitstream::wbits(bb, 2, 6),
                         crate::bitstream::wbits(bb, 0, 2) < 4nat;
        }
        return (crate::decoder::SC_MODE_LP, bytes, Ghost(eff_raw_orig@));
    }

    let (fb_mode, fb_bytes) = crate::lp_encode::encode_one_subchunk_lossless(
        eff_raw_orig.as_slice(),
        sc_shape,
        plan,
        dtype,
        nodata,
        false,
        0,
        enable_rice,
        enable_slice_k,
        enable_sparse_bg,
    );
    (fb_mode, fb_bytes, Ghost(eff_raw_orig@))
}

/// Verified float `Tolerance::Absolute` dithered sub-chunk encoder (`Threefry-4x32-12` + `soft_ieee_mul_i64`
/// + passthrough isolation for `nodata`, `NaN`, `±Inf`, exact `0`/`±0.0`, `exact_special_bits`, and star outliers).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_one_subchunk_float_abs_dither_verified(
    raw_orig: &[u64],
    sc_shape: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    max_err_f64_bits: u64,
    sc_key: [u32; 4],
    scale_sub_bits_try: u64,
    b_bits_try: u32,
    q_id_try: u8,
    q_cands: &[i64],
    preserve_signed_zero: bool,
    preserve_zero_in_lossy: bool,
    exact_special_bits: Option<u64>,
    enable_rice: bool,
    enable_slice_k: bool,
    enable_sparse_bg: bool,
) -> (res: Option<(u64, Vec<u8>, Ghost<Seq<u64>>)>)
    requires
        raw_orig@.len() >= 1,
        dtype.is_float_spec(),
        crate::quant::float_is_finite_spec(Dtype::F64, max_err_f64_bits),
        !crate::quant::float_sign_bit_spec(Dtype::F64, max_err_f64_bits),
        plan.wf(sc_shape@.len()),
        forall|d: int| 0 <= d < sc_shape@.len() ==> #[trigger] sc_shape@[d] >= 1,
        raw_orig@.len() == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
        raw_orig@.len() <= ((isize::MAX as usize) / 8) as nat,
        1 + raw_orig@.len() * (dtype.byte_width_spec() as nat) <= (usize::MAX / 8) as nat,
        nodata.wf_for_dtype_spec(dtype),
        forall|i: int| #![trigger raw_orig@[i]] 0 <= i < raw_orig@.len() ==>
            (raw_orig@[i] & dtype.width_mask_spec()) == raw_orig@[i],
    ensures
        match res {
            Some((_mode, bytes, dec_g)) => {
                1 <= bytes@.len() <= 1 + raw_orig@.len() * dtype.byte_width_spec()
                && dec_g@.len() == raw_orig@.len()
                && crate::lp_decode::spec_decode_one_subchunk(
                    bytes@,
                    sc_shape@,
                    *plan,
                    dtype,
                    nodata,
                    crate::lp_encode::default_nodata_bits_spec(dtype, nodata),
                ) == Some(dec_g@)
                && forall|i: int| #![trigger raw_orig@[i]] #![trigger dec_g@[i]] 0 <= i < raw_orig@.len() ==> (
                    crate::quant::float_abs_elem_ok(dtype, nodata, raw_orig@[i], dec_g@[i], max_err_f64_bits)
                    && float_abs_elem_dither_or_exact_spec(
                        dtype, raw_orig@[i], dec_g@[i], preserve_signed_zero, sc_key, i as nat,
                    )
                )
            }
            None => true,
        },
{
    let n = raw_orig.len();
    let wm = dtype.width_mask();
    let bw = dtype.byte_width();
    let raw_byte_len = 1 + n * bw;
    let scale_sub_bits = scale_sub_bits_try & wm;
    let max_q_id: u8 = if bw == 2 {
        1u8
    } else if bw == 4 {
        2u8
    } else {
        3u8
    };
    proof {
        assert(((scale_sub_bits_try & wm) & wm) == (scale_sub_bits_try & wm)) by (bit_vector);
    }
    if q_cands.len() != n
        || q_id_try > max_q_id
        || b_bits_try < 1
        || b_bits_try > 12
        || !check_valid_float_scale_sub_bits(dtype, scale_sub_bits)
    {
        return None;
    }

    let q_dtype = q_dtype_from_id(q_id_try).unwrap();
    proof {
        assert(q_dtype.byte_width_spec() <= bw);
        assert((n as nat) * (q_dtype.byte_width_spec() as nat) <= (n as nat) * (bw as nat))
            by (nonlinear_arith)
            requires q_dtype.byte_width_spec() <= bw;
    }
    let sent_raw = min_sentinel_raw(q_dtype);
    let q_wm = q_dtype.width_mask();
    let m = match dtype {
        Dtype::F16 => 10u32,
        Dtype::BF16 => 7u32,
        Dtype::F32 => 23u32,
        _ => 52u32,
    };
    let exp_mask: u64 = match dtype {
        Dtype::F16 => 0x1Fu64,
        Dtype::BF16 | Dtype::F32 => 0xFFu64,
        _ => 0x7FFu64,
    };
    let mag_mask: u64 = match dtype {
        Dtype::F16 | Dtype::BF16 => 0x7FFFu64,
        Dtype::F32 => 0x7FFF_FFFFu64,
        _ => 0x7FFF_FFFF_FFFF_FFFFu64,
    };

    let mut q_raw_orig: Vec<u64> = Vec::with_capacity(n);
    let mut eff_raw_orig: Vec<u64> = Vec::with_capacity(n);
    let mut pt_words: Vec<u64> = Vec::new();
    let mut all_pt_same = true;
    let mut pt_default: u64 = 0u64;
    proof {
        assert((0u64 & wm) == 0u64) by (bit_vector);
    }

    let mut dstream = DitherStream16::new(sc_key);
    let mut idx: usize = 0;
    while idx < n
        invariant
            0 <= idx <= n,
            n == raw_orig@.len(),
            dstream.sc_key == sc_key,
            dstream.wf(sc_key),
            q_cands@.len() == n,
            dtype.is_float_spec(),
            crate::quant::float_is_finite_spec(Dtype::F64, max_err_f64_bits),
            !crate::quant::float_sign_bit_spec(Dtype::F64, max_err_f64_bits),
            wm == dtype.width_mask_spec(),
            m == crate::quant::float_mant_bits_spec(dtype),
            exp_mask == crate::quant::float_exp_mask_spec(dtype),
            q_id_try <= 3u8,
            1 <= b_bits_try <= 12,
            q_dtype == q_dtype_from_id_spec(q_id_try).unwrap(),
            q_wm == q_dtype.width_mask_spec(),
            sent_raw == min_sentinel_raw_spec(q_dtype),
            (sent_raw & q_wm) == sent_raw,
            (pt_default & wm) == pt_default,
            q_raw_orig@.len() == idx,
            eff_raw_orig@.len() == idx,
            pt_words@.len() == count_eq_from_spec(q_raw_orig@, sent_raw, 0),
            pt_words@.len() <= idx,
            forall|j: int| #![trigger raw_orig@[j]] 0 <= j < n ==> (raw_orig@[j] & wm) == raw_orig@[j],
            forall|p: int| #![trigger pt_words@[p]] 0 <= p < pt_words@.len() ==> (pt_words@[p] & wm) == pt_words@[p],
            all_pt_same ==> forall|p: int| #![trigger pt_words@[p]] 0 <= p < pt_words@.len() ==> pt_words@[p] == pt_default,
            forall|k: int| #![trigger q_raw_orig@[k]] #![trigger eff_raw_orig@[k]] 0 <= k < idx ==> (
                (q_raw_orig@[k] & q_wm) == q_raw_orig@[k]
                && (eff_raw_orig@[k] & wm) == eff_raw_orig@[k]
                && crate::quant::float_abs_elem_ok(dtype, nodata, raw_orig@[k], eff_raw_orig@[k], max_err_f64_bits)
                && (q_raw_orig@[k] == sent_raw ==> ({
                    let off_p: int = (count_eq_from_spec(q_raw_orig@, sent_raw, 0) as int)
                        - (count_eq_from_spec(q_raw_orig@, sent_raw, k) as int);
                    0 <= off_p < pt_words@.len()
                        && eff_raw_orig@[k] == pt_words@[off_p]
                        && (eff_raw_orig@[k] == raw_orig@[k]
                            || (!preserve_signed_zero
                                && crate::quant::float_is_zero_spec(dtype, raw_orig@[k])
                                && eff_raw_orig@[k] == 0u64))
                        && (all_pt_same ==> eff_raw_orig@[k] == pt_default)
                }))
                && (q_raw_orig@[k] != sent_raw ==> eff_raw_orig@[k] == float_abs_dither_recon_spec(
                    dtype,
                    int_raw_to_signed_spec(q_dtype, q_raw_orig@[k]),
                    scale_sub_bits,
                    b_bits_try,
                    dither_u64_at_spec(sc_key, k as nat),
                ))
            ),
        decreases n - idx,
    {
        let r = raw_orig[idx];
        let is_nd = nodata.is_nodata_raw(dtype, r);
        let is_nonfinite = ((r >> m) & exp_mask) == exp_mask;
        let is_zero = (r & mag_mask) == 0;
        let is_special = match exact_special_bits {
            Some(sb) => r == (sb & wm),
            None => false,
        };
        let skip = is_nd || is_nonfinite || is_special || (preserve_zero_in_lossy && is_zero);

        let mut used_active = false;
        let mut active_qr = 0u64;
        let mut active_recon = 0u64;

        if !skip {
            let qr = int_signed_to_raw(q_dtype, q_cands[idx]);
            proof {
                assert((qr & q_wm) == qr) by (bit_vector)
                    requires (q_wm == 0xFFu64 && qr <= 0xFFu64)
                          || (q_wm == 0xFFFFu64 && qr <= 0xFFFFu64)
                          || (q_wm == 0xFFFF_FFFFu64 && qr <= 0xFFFF_FFFFu64)
                          || (q_wm == 0xFFFF_FFFF_FFFF_FFFFu64);
            }
            if qr != sent_raw {
                let q_dec = int_raw_to_signed(q_dtype, qr);
                let r64 = dstream.get(idx);
                let recon = float_abs_dither_recon(dtype, q_dec, scale_sub_bits, b_bits_try, r64);
                if crate::quant::float_abs_error_check_exec(dtype, r, recon, max_err_f64_bits) {
                    used_active = true;
                    active_qr = qr;
                    active_recon = recon;
                }
            }
        }

        let ghost pre_q = q_raw_orig@;
        let ghost pre_pt = pt_words@;
        if used_active {
            q_raw_orig.push(active_qr);
            eff_raw_orig.push(active_recon);
            proof {
                lemma_count_eq_push(pre_q, sent_raw, active_qr, 0);
                assert forall|k: int| #![trigger q_raw_orig@[k]] 0 <= k < idx && q_raw_orig@[k] == sent_raw
                implies ({
                    let off_p: int = (count_eq_from_spec(q_raw_orig@, sent_raw, 0) as int)
                        - (count_eq_from_spec(q_raw_orig@, sent_raw, k) as int);
                    0 <= off_p < pt_words@.len() && eff_raw_orig@[k] == pt_words@[off_p]
                }) by {
                    assert(q_raw_orig@[k] == pre_q[k]);
                    lemma_count_eq_push(pre_q, sent_raw, active_qr, k);
                    lemma_count_eq_bounds(pre_q, sent_raw, 0, k);
                };
            }
        } else {
            let pt_val = if !is_nd && !is_special && !preserve_signed_zero {
                crate::quant::canonicalize_float_zero_raw(dtype, r)
            } else {
                r
            };
            proof {
                assert(crate::quant::float_scaled_int_spec(Dtype::F64, max_err_f64_bits) >= 0);
            }
            if pt_words.is_empty() {
                pt_default = pt_val;
            } else if pt_val != pt_default {
                all_pt_same = false;
            }
            q_raw_orig.push(sent_raw);
            eff_raw_orig.push(pt_val);
            pt_words.push(pt_val);
            proof {
                lemma_count_eq_push(pre_q, sent_raw, sent_raw, 0);
                lemma_count_eq_push(pre_q, sent_raw, sent_raw, idx as int);
                assert(count_eq_from_spec(pre_q, sent_raw, idx as int) == 0nat);
                assert(q_raw_orig@[idx as int] == sent_raw);
                assert(pt_words@[pre_pt.len() as int] == pt_val);
                assert forall|k: int| #![trigger q_raw_orig@[k]] 0 <= k < idx && q_raw_orig@[k] == sent_raw
                implies ({
                    let off_p: int = (count_eq_from_spec(q_raw_orig@, sent_raw, 0) as int)
                        - (count_eq_from_spec(q_raw_orig@, sent_raw, k) as int);
                    0 <= off_p < pt_words@.len() && eff_raw_orig@[k] == pt_words@[off_p]
                }) by {
                    assert(q_raw_orig@[k] == pre_q[k]);
                    lemma_count_eq_push(pre_q, sent_raw, sent_raw, k);
                    lemma_count_eq_bounds(pre_q, sent_raw, 0, k);
                    let off_old: int = (count_eq_from_spec(pre_q, sent_raw, 0) as int)
                        - (count_eq_from_spec(pre_q, sent_raw, k) as int);
                    assert(pt_words@[off_old] == pre_pt[off_old]);
                };
            }
        }
        idx += 1;
    }
    proof {
        assert forall|k: int| #![trigger raw_orig@[k]] #![trigger eff_raw_orig@[k]] 0 <= k < n
        implies float_abs_elem_dither_or_exact_spec(
            dtype, raw_orig@[k], eff_raw_orig@[k], preserve_signed_zero, sc_key, k as nat,
        ) by {
            if q_raw_orig@[k] != sent_raw {
                let qk = int_raw_to_signed_spec(q_dtype, q_raw_orig@[k]);
                assert(eff_raw_orig@[k] == float_abs_dither_recon_spec(
                    dtype,
                    qk,
                    scale_sub_bits,
                    b_bits_try,
                    dither_u64_at_spec(sc_key, k as nat),
                ));
            }
        };
    }

    if let Some(bytes) = try_assemble_q_dither_subchunk(
        DITHER_KIND_FLOAT_ABS,
        q_id_try,
        b_bits_try,
        sc_key,
        scale_sub_bits,
        q_raw_orig.as_slice(),
        eff_raw_orig.as_slice(),
        pt_words.as_slice(),
        all_pt_same,
        pt_default,
        sc_shape,
        plan,
        dtype,
        nodata,
        enable_rice,
        enable_slice_k,
        enable_sparse_bg,
        raw_byte_len,
    ) {
        proof {
            crate::order::lemma_shape_prod_eq_suffix_prod(sc_shape@);
        }
        let _eff_s = plan.effective_shape_checked_wf(sc_shape).unwrap();
        proof {
            reveal(crate::lp_decode::spec_decode_one_subchunk_seq);
            let bb = crate::bitstream::bytes_bits(bytes@);
            crate::bitstream::lemma_bytes_bits(bytes@);
            assert(crate::bitstream::wbits(bb, 8 * 0int, 8) == 166nat);
            assert(crate::bitstream::wbits(bb, 0, 8) == 166nat);
            crate::bitstream::lemma_wbits_split(bb, 0, 2, 6);
            crate::bitstream::lemma_wbits_bound(bb, 0, 2);
            vstd::arithmetic::power2::lemma2_to64();
            assert(crate::bitstream::wbits(bb, 0, 2) == 2nat) by (nonlinear_arith)
                requires crate::bitstream::wbits(bb, 0, 8) == 166nat,
                         crate::bitstream::wbits(bb, 0, 8) == crate::bitstream::wbits(bb, 0, 2) + 4nat * crate::bitstream::wbits(bb, 2, 6),
                         crate::bitstream::wbits(bb, 0, 2) < 4nat;
        }
        return Some((crate::decoder::SC_MODE_LP, bytes, Ghost(eff_raw_orig@)));
    }

    let (fb_mode, fb_bytes) = crate::lp_encode::encode_one_subchunk_lossless(
        eff_raw_orig.as_slice(),
        sc_shape,
        plan,
        dtype,
        nodata,
        true,
        1,
        enable_rice,
        enable_slice_k,
        enable_sparse_bg,
    );
    Some((fb_mode, fb_bytes, Ghost(eff_raw_orig@)))
}

/// Pure bit-vector core for `FloatRel` subtractive dithering at `drop_dith = (m - keepbits) - 1`
/// across downward octave borrow (`e0 == e1 + 1`), in-octave (`e1 == e0`), top-of-octave carry
/// (`e1 == e0 + 1` or borrow back to `e1 == e0`), `exp == exp_mask - 2` in-octave clamp for
/// `keepbits >= 1` (`w_exp < exp_mask - 1`), AND Klein 4-group orbit non-degeneracy (`H_inf >= 1 bit`)!
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(100))]
#[allow(clippy::too_many_arguments)]
proof fn lemma_float_rel_dither_bv(
    w: u32,
    m: u32,
    wm: u64,
    exp_mask: u64,
    mant_mask: u64,
    r: u64,
    keepbits: u32,
    r64: u64,
)
    requires
        (w == 16u32 && m == 10u32 && mant_mask == 0x3FFu64 && exp_mask == 0x1Fu64 && wm == 0xFFFFu64)
            || (w == 16u32 && m == 7u32 && mant_mask == 0x7Fu64 && exp_mask == 0xFFu64 && wm == 0xFFFFu64)
            || (w == 32u32 && m == 23u32 && mant_mask == 0x7F_FFFFu64 && exp_mask == 0xFFu64 && wm == 0xFFFF_FFFFu64)
            || (w == 64u32 && m == 52u32 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64 && exp_mask == 0x7FFu64 && wm == 0xFFFF_FFFF_FFFF_FFFFu64),
        (r & wm) == r,
        keepbits <= 50u32,
        add(keepbits, 2u32) <= m,
        2u64 <= ((r >> m) & exp_mask),
        add((r >> m) & exp_mask, 1u64) < exp_mask,
    ensures
        ({
            let drop_dith: u32 = if keepbits == 0u32 { sub(m, 2u32) } else { sub(sub(m, keepbits), 1u32) };
            let p_wire: u32 = sub(m, drop_dith);
            let d_mask: u64 = sub(1u64 << drop_dith, 1u64);
            let half: u64 = 1u64 << sub(drop_dith, 1u32);
            let d: u64 = r64 & d_mask;
            let sign: u64 = r & (1u64 << sub(w, 1u32));
            let exp0: u64 = (r >> m) & exp_mask;
            let mant0: u64 = r & mant_mask;
            let q_raw_loc: u64 = add(mant0, d) >> drop_dith;
            let wire_r: u64 = if q_raw_loc >= (1u64 << p_wire) {
                if add(exp0, 2u64) < exp_mask {
                    sign | (add(exp0, 1u64) << m)
                } else {
                    sign | (exp0 << m) | (sub(1u64 << p_wire, 1u64) << drop_dith)
                }
            } else {
                sign | (exp0 << m) | (q_raw_loc << drop_dith)
            };
            let w_exp: u64 = (wire_r >> m) & exp_mask;
            let w_mant: u64 = wire_r & mant_mask;
            let recon: u64 = if w_exp < 2u64 || add(w_exp, 1u64) >= exp_mask {
                wire_r
            } else {
                let w_sign: u64 = wire_r & (1u64 << sub(w, 1u32));
                let tie_b: u64 = (r64 >> 56u32) & 1u64;
                let s_wire: u64 = add(1u64 << m, w_mant);
                let s_hat: u64 = sub(add(s_wire, half), add(d, tie_b));
                if s_hat < (1u64 << m) {
                    w_sign | (sub(w_exp, 1u64) << m) | ((s_hat << 1u32) & mant_mask)
                } else if s_hat >= (1u64 << add(m, 1u32)) {
                    w_sign | (add(w_exp, 1u64) << m) | ((s_hat >> 1u32) & mant_mask)
                } else {
                    w_sign | (w_exp << m) | (s_hat & mant_mask)
                }
            };
            let exp1: u64 = (recon >> m) & exp_mask;
            let mant1: u64 = recon & mant_mask;
            let s0: u64 = add(1u64 << m, mant0);
            let s1: u64 = add(1u64 << m, mant1);
            let e0: u64 = sub(exp0, 1u64);
            let e1: u64 = sub(exp1, 1u64);
            let v0: u64 = if e0 == add(e1, 1u64) { mul(2u64, s0) } else { s0 };
            let v1: u64 = if e1 == add(e0, 1u64) { mul(2u64, s1) } else { s1 };
            let diff: u64 = if v1 >= v0 { sub(v1, v0) } else { sub(v0, v1) };
            let p_dd: u64 = 1u64 << drop_dith;
            let pm: u64 = 1u64 << m;
            (wire_r & wm) == wire_r
            && (wire_r & d_mask) == 0u64
            && 2u64 <= w_exp && w_exp < exp_mask && add(w_exp, 1u64) < exp_mask
            && (recon & wm) == recon
            && 1u64 <= exp1 && exp1 < exp_mask
            && (recon & (1u64 << sub(w, 1u32))) == sign
            && (e1 == e0 || e1 == add(e0, 1u64) || e0 == add(e1, 1u64))
            && p_dd <= (pm >> 2u32)
            && diff <= pm
            && (
                (diff <= p_dd && v0 >= mul(2u64, pm))
                || (mul(2u64, diff) <= p_dd && v0 >= pm)
                || (v0 < mul(2u64, pm)
                    && sub(mul(2u64, pm), v0) >= 1u64
                    && add(diff, sub(mul(2u64, pm), v0)) <= p_dd)
                || (v0 < mul(2u64, pm)
                    && add(v0, diff) == mul(2u64, pm)
                    && diff < p_dd)
                || (v0 < mul(2u64, pm)
                    && add(mul(2u64, diff), mul(4u64, pm)) <= add(mul(2u64, v0), mul(3u64, p_dd)))
            )
        }),
{
    assert({
        let drop_dith: u32 = if keepbits == 0u32 { sub(m, 2u32) } else { sub(sub(m, keepbits), 1u32) };
        let p_wire: u32 = sub(m, drop_dith);
        let d_mask: u64 = sub(1u64 << drop_dith, 1u64);
        let half: u64 = 1u64 << sub(drop_dith, 1u32);
        let d: u64 = r64 & d_mask;
        let sign: u64 = r & (1u64 << sub(w, 1u32));
        let exp0: u64 = (r >> m) & exp_mask;
        let mant0: u64 = r & mant_mask;
        let q_raw_loc: u64 = add(mant0, d) >> drop_dith;
        let wire_r: u64 = if q_raw_loc >= (1u64 << p_wire) {
            if add(exp0, 2u64) < exp_mask {
                sign | (add(exp0, 1u64) << m)
            } else {
                sign | (exp0 << m) | (sub(1u64 << p_wire, 1u64) << drop_dith)
            }
        } else {
            sign | (exp0 << m) | (q_raw_loc << drop_dith)
        };
        let w_exp: u64 = (wire_r >> m) & exp_mask;
        let w_mant: u64 = wire_r & mant_mask;
        let recon: u64 = if w_exp < 2u64 || add(w_exp, 1u64) >= exp_mask {
            wire_r
        } else {
            let w_sign: u64 = wire_r & (1u64 << sub(w, 1u32));
            let tie_b: u64 = (r64 >> 56u32) & 1u64;
            let s_wire: u64 = add(1u64 << m, w_mant);
            let s_hat: u64 = sub(add(s_wire, half), add(d, tie_b));
            if s_hat < (1u64 << m) {
                w_sign | (sub(w_exp, 1u64) << m) | ((s_hat << 1u32) & mant_mask)
            } else if s_hat >= (1u64 << add(m, 1u32)) {
                w_sign | (add(w_exp, 1u64) << m) | ((s_hat >> 1u32) & mant_mask)
            } else {
                w_sign | (w_exp << m) | (s_hat & mant_mask)
            }
        };
        let exp1: u64 = (recon >> m) & exp_mask;
        let mant1: u64 = recon & mant_mask;
        let s0: u64 = add(1u64 << m, mant0);
        let s1: u64 = add(1u64 << m, mant1);
        let e0: u64 = sub(exp0, 1u64);
        let e1: u64 = sub(exp1, 1u64);
        let v0: u64 = if e0 == add(e1, 1u64) { mul(2u64, s0) } else { s0 };
        let v1: u64 = if e1 == add(e0, 1u64) { mul(2u64, s1) } else { s1 };
        let diff: u64 = if v1 >= v0 { sub(v1, v0) } else { sub(v0, v1) };
        let p_dd: u64 = 1u64 << drop_dith;
        let pm: u64 = 1u64 << m;
        (wire_r & wm) == wire_r
        && (wire_r & d_mask) == 0u64
        && 2u64 <= w_exp && w_exp < exp_mask && add(w_exp, 1u64) < exp_mask
        && (recon & wm) == recon
        && 1u64 <= exp1 && exp1 < exp_mask
        && (recon & (1u64 << sub(w, 1u32))) == sign
        && (e1 == e0 || e1 == add(e0, 1u64) || e0 == add(e1, 1u64))
        && p_dd <= (pm >> 2u32)
        && diff <= pm
        && (
            (diff <= p_dd && v0 >= mul(2u64, pm))
            || (mul(2u64, diff) <= p_dd && v0 >= pm)
            || (v0 < mul(2u64, pm)
                && sub(mul(2u64, pm), v0) >= 1u64
                && add(diff, sub(mul(2u64, pm), v0)) <= p_dd)
            || (v0 < mul(2u64, pm)
                && add(v0, diff) == mul(2u64, pm)
                && diff < p_dd)
            || (v0 < mul(2u64, pm)
                && add(mul(2u64, diff), mul(4u64, pm)) <= add(mul(2u64, v0), mul(3u64, p_dd)))
        )
    }) by (bit_vector)
        requires
            (w == 16u32 && m == 10u32 && mant_mask == 0x3FFu64 && exp_mask == 0x1Fu64 && wm == 0xFFFFu64)
                || (w == 16u32 && m == 7u32 && mant_mask == 0x7Fu64 && exp_mask == 0xFFu64 && wm == 0xFFFFu64)
                || (w == 32u32 && m == 23u32 && mant_mask == 0x7F_FFFFu64 && exp_mask == 0xFFu64 && wm == 0xFFFF_FFFFu64)
                || (w == 64u32 && m == 52u32 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64 && exp_mask == 0x7FFu64 && wm == 0xFFFF_FFFF_FFFF_FFFFu64),
            (r & wm) == r,
            keepbits <= 50u32,
            add(keepbits, 2u32) <= m,
            2u64 <= ((r >> m) & exp_mask),
            add((r >> m) & exp_mask, 1u64) < exp_mask;
}

spec fn float_rel_active_eval_spec(
    w: u32,
    m: u32,
    exp_mask: u64,
    mant_mask: u64,
    r: u64,
    keepbits: u32,
    rk: u64,
) -> u64 {
    let drop_dith: u32 = float_rel_drop_dith_spec(m, keepbits);
    let p_wire: u32 = sub(m, drop_dith);
    let d_mask: u64 = sub(1u64 << drop_dith, 1u64);
    let half: u64 = 1u64 << sub(drop_dith, 1u32);
    let sign: u64 = r & (1u64 << sub(w, 1u32));
    let exp0: u64 = (r >> m) & exp_mask;
    let mant0: u64 = r & mant_mask;
    let dk: u64 = rk & d_mask;
    let qk: u64 = add(mant0, dk) >> drop_dith;
    let wk: u64 = if qk >= (1u64 << p_wire) {
        if add(exp0, 2u64) < exp_mask {
            sign | (add(exp0, 1u64) << m)
        } else {
            sign | (exp0 << m) | (sub(1u64 << p_wire, 1u64) << drop_dith)
        }
    } else {
        sign | (exp0 << m) | (qk << drop_dith)
    };
    let we: u64 = (wk >> m) & exp_mask;
    let wm0: u64 = wk & mant_mask;
    let sh: u64 = sub(add(add(1u64 << m, wm0), half), add(dk, (rk >> 56u32) & 1u64));
    if sh < (1u64 << m) {
        sign | (sub(we, 1u64) << m) | ((sh << 1u32) & mant_mask)
    } else if sh >= (1u64 << add(m, 1u32)) {
        sign | (add(we, 1u64) << m) | ((sh >> 1u32) & mant_mask)
    } else {
        sign | (we << m) | (sh & mant_mask)
    }
}

/// Separate BV lemma proving `(eval(r64) != eval(r64 ^ g1) || eval(r64) != eval(r64 ^ g2))`!
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
proof fn lemma_float_rel_dither_klein_pair_bv(
    dtype: Dtype,
    r: u64,
    keepbits: u32,
    r64: u64,
)
    requires
        dtype.is_float_spec(),
        (r & dtype.width_mask_spec()) == r,
        keepbits <= 50u32,
        add(keepbits, 2u32) <= crate::quant::float_mant_bits_spec(dtype),
        2u64 <= crate::quant::float_exp_spec(dtype, r),
        add(crate::quant::float_exp_spec(dtype, r), 1u64) < crate::quant::float_exp_mask_spec(dtype),
    ensures
        ({
            let w = dtype.bit_width_spec();
            let m = crate::quant::float_mant_bits_spec(dtype);
            let exp_mask = crate::quant::float_exp_mask_spec(dtype);
            let mant_mask = crate::quant::float_mant_mask_spec(dtype);
            let drop_dith: u32 = float_rel_drop_dith_spec(m, keepbits);
            let half: u64 = 1u64 << sub(drop_dith, 1u32);
            let g2: u64 = float_rel_klein_g2_spec(drop_dith);
            float_rel_active_eval_spec(w, m, exp_mask, mant_mask, r, keepbits, r64)
                != float_rel_active_eval_spec(w, m, exp_mask, mant_mask, r, keepbits, r64 ^ half)
            || float_rel_active_eval_spec(w, m, exp_mask, mant_mask, r, keepbits, r64)
                != float_rel_active_eval_spec(w, m, exp_mask, mant_mask, r, keepbits, r64 ^ g2)
        }),
{
    let w = dtype.bit_width_spec();
    let m = crate::quant::float_mant_bits_spec(dtype);
    let wm = dtype.width_mask_spec();
    let exp_mask = crate::quant::float_exp_mask_spec(dtype);
    let mant_mask = crate::quant::float_mant_mask_spec(dtype);
    assert({
        let drop_dith: u32 = if keepbits == 0u32 { sub(m, 2u32) } else { sub(sub(m, keepbits), 1u32) };
        let p_wire: u32 = sub(m, drop_dith);
        let d_mask: u64 = sub(1u64 << drop_dith, 1u64);
        let half: u64 = 1u64 << sub(drop_dith, 1u32);
        let g2: u64 = if drop_dith >= 2u32 { 1u64 << sub(drop_dith, 2u32) } else { 1u64 << 56u32 };
        let sign: u64 = r & (1u64 << sub(w, 1u32));
        let exp0: u64 = (r >> m) & exp_mask;
        let mant0: u64 = r & mant_mask;

        let d0: u64 = r64 & d_mask;
        let q0: u64 = add(mant0, d0) >> drop_dith;
        let w0: u64 = if q0 >= (1u64 << p_wire) { if add(exp0, 2u64) < exp_mask { sign | (add(exp0, 1u64) << m) } else { sign | (exp0 << m) | (sub(1u64 << p_wire, 1u64) << drop_dith) } } else { sign | (exp0 << m) | (q0 << drop_dith) };
        let sh0: u64 = sub(add(add(1u64 << m, w0 & mant_mask), half), add(d0, (r64 >> 56u32) & 1u64));
        let y0: u64 = if sh0 < (1u64 << m) { sign | (sub((w0 >> m) & exp_mask, 1u64) << m) | ((sh0 << 1u32) & mant_mask) } else if sh0 >= (1u64 << add(m, 1u32)) { sign | (add((w0 >> m) & exp_mask, 1u64) << m) | ((sh0 >> 1u32) & mant_mask) } else { sign | (((w0 >> m) & exp_mask) << m) | (sh0 & mant_mask) };

        let r1: u64 = r64 ^ half;
        let d1: u64 = r1 & d_mask;
        let q1: u64 = add(mant0, d1) >> drop_dith;
        let w1: u64 = if q1 >= (1u64 << p_wire) { if add(exp0, 2u64) < exp_mask { sign | (add(exp0, 1u64) << m) } else { sign | (exp0 << m) | (sub(1u64 << p_wire, 1u64) << drop_dith) } } else { sign | (exp0 << m) | (q1 << drop_dith) };
        let sh1: u64 = sub(add(add(1u64 << m, w1 & mant_mask), half), add(d1, (r1 >> 56u32) & 1u64));
        let y1: u64 = if sh1 < (1u64 << m) { sign | (sub((w1 >> m) & exp_mask, 1u64) << m) | ((sh1 << 1u32) & mant_mask) } else if sh1 >= (1u64 << add(m, 1u32)) { sign | (add((w1 >> m) & exp_mask, 1u64) << m) | ((sh1 >> 1u32) & mant_mask) } else { sign | (((w1 >> m) & exp_mask) << m) | (sh1 & mant_mask) };

        let r2: u64 = r64 ^ g2;
        let d2: u64 = r2 & d_mask;
        let q2: u64 = add(mant0, d2) >> drop_dith;
        let w2: u64 = if q2 >= (1u64 << p_wire) { if add(exp0, 2u64) < exp_mask { sign | (add(exp0, 1u64) << m) } else { sign | (exp0 << m) | (sub(1u64 << p_wire, 1u64) << drop_dith) } } else { sign | (exp0 << m) | (q2 << drop_dith) };
        let sh2: u64 = sub(add(add(1u64 << m, w2 & mant_mask), half), add(d2, (r2 >> 56u32) & 1u64));
        let y2: u64 = if sh2 < (1u64 << m) { sign | (sub((w2 >> m) & exp_mask, 1u64) << m) | ((sh2 << 1u32) & mant_mask) } else if sh2 >= (1u64 << add(m, 1u32)) { sign | (add((w2 >> m) & exp_mask, 1u64) << m) | ((sh2 >> 1u32) & mant_mask) } else { sign | (((w2 >> m) & exp_mask) << m) | (sh2 & mant_mask) };

        y0 != y1 || y0 != y2
    }) by (bit_vector)
        requires
            (w == 16u32 && m == 10u32 && mant_mask == 0x3FFu64 && exp_mask == 0x1Fu64 && wm == 0xFFFFu64)
                || (w == 16u32 && m == 7u32 && mant_mask == 0x7Fu64 && exp_mask == 0xFFu64 && wm == 0xFFFFu64)
                || (w == 32u32 && m == 23u32 && mant_mask == 0x7F_FFFFu64 && exp_mask == 0xFFu64 && wm == 0xFFFF_FFFFu64)
                || (w == 64u32 && m == 52u32 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64 && exp_mask == 0x7FFu64 && wm == 0xFFFF_FFFF_FFFF_FFFFu64),
            (r & wm) == r,
            keepbits <= 50u32,
            add(keepbits, 2u32) <= m,
            2u64 <= ((r >> m) & exp_mask),
            add((r >> m) & exp_mask, 1u64) < exp_mask;
}

proof fn lemma_pure_elem_eq_active_eval(
    dtype: Dtype,
    nodata: NodataValue,
    r: u64,
    keepbits: u32,
    keep_signed_zero: bool,
    rk: u64,
)
    requires
        dtype.is_float_spec(),
        matches!(nodata, NodataValue::None | NodataValue::FloatNaN),
        (r & dtype.width_mask_spec()) == r,
        !nodata.is_nodata_raw_spec(dtype, r),
        float_rel_in_active_octave_spec(dtype, r, keepbits),
    ensures
        float_rel_dither_pure_elem_spec(dtype, nodata, r, keepbits, keep_signed_zero, rk)
            == float_rel_active_eval_spec(
                dtype.bit_width_spec(),
                crate::quant::float_mant_bits_spec(dtype),
                crate::quant::float_exp_mask_spec(dtype),
                crate::quant::float_mant_mask_spec(dtype),
                r,
                keepbits,
                rk,
            ),
{
    reveal(float_rel_dither_pure_elem_spec);
    let w = dtype.bit_width_spec();
    let m = crate::quant::float_mant_bits_spec(dtype);
    let wm = dtype.width_mask_spec();
    let exp_mask = crate::quant::float_exp_mask_spec(dtype);
    let mant_mask = crate::quant::float_mant_mask_spec(dtype);
    assert(2u64 <= ((r >> m) & exp_mask)
        && ((w == 16u32 && m == 10u32 && mant_mask == 0x3FFu64 && exp_mask == 0x1Fu64 && wm == 0xFFFFu64)
            || (w == 16u32 && m == 7u32 && mant_mask == 0x7Fu64 && exp_mask == 0xFFu64 && wm == 0xFFFFu64)
            || (w == 32u32 && m == 23u32 && mant_mask == 0x7F_FFFFu64 && exp_mask == 0xFFu64 && wm == 0xFFFF_FFFFu64)
            || (w == 64u32 && m == 52u32 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64 && exp_mask == 0x7FFu64 && wm == 0xFFFF_FFFF_FFFF_FFFFu64))
        ==> (r & sub(1u64 << sub(w, 1u32), 1u64)) != 0u64)
        by (bit_vector);
    assert(crate::quant::canonicalize_float_zero_raw_spec(dtype, r) == r);
    lemma_float_rel_dither_bv(w, m, wm, exp_mask, mant_mask, r, keepbits, rk);
    let drop_dith: u32 = float_rel_drop_dith_spec(m, keepbits);
    let p_wire: u32 = sub(m, drop_dith);
    let d_mask: u64 = sub(1u64 << drop_dith, 1u64);
    let sign: u64 = r & (1u64 << sub(w, 1u32));
    let exp0: u64 = (r >> m) & exp_mask;
    let mant0: u64 = r & mant_mask;
    let dk: u64 = rk & d_mask;
    let qk: u64 = add(mant0, dk) >> drop_dith;
    let wk: u64 = if qk >= (1u64 << p_wire) {
        if add(exp0, 2u64) < exp_mask {
            sign | (add(exp0, 1u64) << m)
        } else {
            sign | (exp0 << m) | (sub(1u64 << p_wire, 1u64) << drop_dith)
        }
    } else {
        sign | (exp0 << m) | (qk << drop_dith)
    };
    let we: u64 = (wk >> m) & exp_mask;
    assert(we <= 0x7FFu64 && (add(we, 1u64) < exp_mask ==> we + 1u64 < exp_mask)
        && ((wk & sign) == sign))
        by (bit_vector)
        requires we == ((wk >> m) & exp_mask), exp_mask <= 0x7FFu64,
                 sign == (r & (1u64 << sub(w, 1u32))),
                 (w == 16u32 && m == 10u32 && mant_mask == 0x3FFu64 && exp_mask == 0x1Fu64)
                     || (w == 16u32 && m == 7u32 && mant_mask == 0x7Fu64 && exp_mask == 0xFFu64)
                     || (w == 32u32 && m == 23u32 && mant_mask == 0x7F_FFFFu64 && exp_mask == 0xFFu64)
                     || (w == 64u32 && m == 52u32 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64 && exp_mask == 0x7FFu64),
                 wk == (if qk >= (1u64 << p_wire) {
                     if add(exp0, 2u64) < exp_mask {
                         sign | (add(exp0, 1u64) << m)
                     } else {
                         sign | (exp0 << m) | (sub(1u64 << p_wire, 1u64) << drop_dith)
                     }
                 } else {
                     sign | (exp0 << m) | (qk << drop_dith)
                 });
    assert((wk & (1u64 << sub(w, 1u32))) == sign) by (bit_vector)
        requires sign == (r & (1u64 << sub(w, 1u32))),
                 exp0 == ((r >> m) & exp_mask),
                 mant0 == (r & mant_mask),
                 dk == (rk & sub(1u64 << drop_dith, 1u64)),
                 qk == (add(mant0, dk) >> drop_dith),
                 (w == 16u32 && m == 10u32 && mant_mask == 0x3FFu64 && exp_mask == 0x1Fu64)
                     || (w == 16u32 && m == 7u32 && mant_mask == 0x7Fu64 && exp_mask == 0xFFu64)
                     || (w == 32u32 && m == 23u32 && mant_mask == 0x7F_FFFFu64 && exp_mask == 0xFFu64)
                     || (w == 64u32 && m == 52u32 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64 && exp_mask == 0x7FFu64),
                 add(keepbits, 2u32) <= m, keepbits <= 50u32,
                 drop_dith == (if keepbits == 0u32 { sub(m, 2u32) } else { sub(sub(m, keepbits), 1u32) }),
                 p_wire == sub(m, drop_dith),
                 2u64 <= exp0, add(exp0, 1u64) < exp_mask,
                 wk == (if qk >= (1u64 << p_wire) {
                     if add(exp0, 2u64) < exp_mask {
                         sign | (add(exp0, 1u64) << m)
                     } else {
                         sign | (exp0 << m) | (sub(1u64 << p_wire, 1u64) << drop_dith)
                     }
                 } else {
                     sign | (exp0 << m) | (qk << drop_dith)
                 });
    match dtype {
        Dtype::F16 => { assert((((wk >> 10u32) & 0x1Fu64) < 0x1Fu64) ==> (wk & 0x7C00u64) != 0x7C00u64) by (bit_vector); }
        Dtype::BF16 => { assert((((wk >> 7u32) & 0xFFu64) < 0xFFu64) ==> (wk & 0x7F80u64) != 0x7F80u64) by (bit_vector); }
        Dtype::F32 => { assert((((wk >> 23u32) & 0xFFu64) < 0xFFu64) ==> (wk & 0x7F80_0000u64) != 0x7F80_0000u64) by (bit_vector); }
        _ => { assert((((wk >> 52u32) & 0x7FFu64) < 0x7FFu64) ==> (wk & 0x7FF0_0000_0000_0000u64) != 0x7FF0_0000_0000_0000u64) by (bit_vector); }
    }
    assert(!nodata.is_nodata_raw_spec(dtype, wk));
}

/// Deductive soundness & non-degeneracy proof for one active `FloatRel` dither sample (`2 <= exp <= exp_mask - 2`):
/// proves `float_rel_elem_ok(dtype, nodata, r, recon, keepbits)` for ALL 64-bit `Threefry` words `r64`!
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(50))]
proof fn lemma_float_rel_dither_step_ok(
    dtype: Dtype,
    nodata: NodataValue,
    r: u64,
    keepbits: u32,
    r64: u64,
)
    requires
        dtype.is_float_spec(),
        (r & dtype.width_mask_spec()) == r,
        !nodata.is_nodata_raw_spec(dtype, r),
        keepbits <= 50u32,
        add(keepbits, 2u32) <= crate::quant::float_mant_bits_spec(dtype),
        2u64 <= crate::quant::float_exp_spec(dtype, r),
        add(crate::quant::float_exp_spec(dtype, r), 1u64) < crate::quant::float_exp_mask_spec(dtype),
        ({
            let w = dtype.bit_width_spec();
            let m = crate::quant::float_mant_bits_spec(dtype);
            let exp_mask = crate::quant::float_exp_mask_spec(dtype);
            let mant_mask = crate::quant::float_mant_mask_spec(dtype);
            let drop_dith: u32 = float_rel_drop_dith_spec(m, keepbits);
            let p_wire: u32 = sub(m, drop_dith);
            let d: u64 = r64 & sub(1u64 << drop_dith, 1u64);
            let sign: u64 = r & (1u64 << sub(w, 1u32));
            let exp0: u64 = (r >> m) & exp_mask;
            let mant0: u64 = r & mant_mask;
            let q_raw_loc: u64 = add(mant0, d) >> drop_dith;
            let wire_r: u64 = if q_raw_loc >= (1u64 << p_wire) {
                if add(exp0, 2u64) < exp_mask {
                    sign | (add(exp0, 1u64) << m)
                } else {
                    sign | (exp0 << m) | (sub(1u64 << p_wire, 1u64) << drop_dith)
                }
            } else {
                sign | (exp0 << m) | (q_raw_loc << drop_dith)
            };
            !nodata.is_nodata_raw_spec(dtype, wire_r)
        }),
    ensures
        ({
            let w = dtype.bit_width_spec();
            let m = crate::quant::float_mant_bits_spec(dtype);
            let exp_mask = crate::quant::float_exp_mask_spec(dtype);
            let mant_mask = crate::quant::float_mant_mask_spec(dtype);
            let drop_dith: u32 = float_rel_drop_dith_spec(m, keepbits);
            let p_wire: u32 = sub(m, drop_dith);
            let d_mask: u64 = sub(1u64 << drop_dith, 1u64);
            let d: u64 = r64 & d_mask;
            let sign: u64 = r & (1u64 << sub(w, 1u32));
            let exp0: u64 = (r >> m) & exp_mask;
            let mant0: u64 = r & mant_mask;
            let q_raw_loc: u64 = add(mant0, d) >> drop_dith;
            let wire_r: u64 = if q_raw_loc >= (1u64 << p_wire) {
                if add(exp0, 2u64) < exp_mask {
                    sign | (add(exp0, 1u64) << m)
                } else {
                    sign | (exp0 << m) | (sub(1u64 << p_wire, 1u64) << drop_dith)
                }
            } else {
                sign | (exp0 << m) | (q_raw_loc << drop_dith)
            };
            let recon = float_rel_dither_recon_spec(dtype, nodata, wire_r, drop_dith, r64);
            (wire_r & dtype.width_mask_spec()) == wire_r
            && (wire_r & d_mask) == 0u64
            && 2u64 <= crate::quant::float_exp_spec(dtype, wire_r)
            && add(crate::quant::float_exp_spec(dtype, wire_r), 1u64) < exp_mask
            && (recon & dtype.width_mask_spec()) == recon
            && crate::quant::float_rel_elem_ok(dtype, nodata, r, recon, keepbits)
        }),
{
    let w = dtype.bit_width_spec();
    let m = crate::quant::float_mant_bits_spec(dtype);
    let wm = dtype.width_mask_spec();
    let exp_mask = crate::quant::float_exp_mask_spec(dtype);
    let mant_mask = crate::quant::float_mant_mask_spec(dtype);
    lemma_float_rel_dither_bv(w, m, wm, exp_mask, mant_mask, r, keepbits, r64);

    let drop_dith: u32 = float_rel_drop_dith_spec(m, keepbits);
    let p_wire: u32 = sub(m, drop_dith);
    let kp1: u32 = add(keepbits, 1u32);
    assert(drop_dith <= 51u32 && kp1 <= 51u32 && p_wire <= 52u32
        && (drop_dith as nat) + (p_wire as nat) == (m as nat)
        && (keepbits >= 1u32 ==> p_wire == kp1)
        && (keepbits == 0u32 ==> p_wire == 2u32 && kp1 == 1u32))
        by (bit_vector)
        requires keepbits <= 50u32, add(keepbits, 2u32) <= m,
                 (m == 7u32 || m == 10u32 || m == 23u32 || m == 52u32),
                 drop_dith == (if keepbits == 0u32 { sub(m, 2u32) } else { sub(sub(m, keepbits), 1u32) }),
                 p_wire == sub(m, drop_dith),
                 kp1 == add(keepbits, 1u32);
    crate::bitstream::lemma_pow2_eq_u64_shift(m);
    crate::bitstream::lemma_pow2_eq_u64_shift(drop_dith);
    crate::bitstream::lemma_pow2_eq_u64_shift(kp1);
    crate::bitstream::lemma_pow2_eq_u64_shift(p_wire);
    vstd::arithmetic::power2::lemma_pow2_adds(drop_dith as nat, p_wire as nat);
    vstd::arithmetic::power2::lemma_pow2_pos(kp1 as nat);

    let d_mask: u64 = sub(1u64 << drop_dith, 1u64);
    let d: u64 = r64 & d_mask;
    let sign: u64 = r & (1u64 << sub(w, 1u32));
    let exp0: u64 = (r >> m) & exp_mask;
    let mant0: u64 = r & mant_mask;
    let q_raw_loc: u64 = add(mant0, d) >> drop_dith;
    let wire_r: u64 = if q_raw_loc >= (1u64 << p_wire) {
        if add(exp0, 2u64) < exp_mask {
            sign | (add(exp0, 1u64) << m)
        } else {
            sign | (exp0 << m) | (sub(1u64 << p_wire, 1u64) << drop_dith)
        }
    } else {
        sign | (exp0 << m) | (q_raw_loc << drop_dith)
    };
    let w_exp: u64 = (wire_r >> m) & exp_mask;
    assert(w_exp <= 0x7FFu64 && (add(w_exp, 1u64) < exp_mask ==> w_exp + 1u64 < exp_mask))
        by (bit_vector)
        requires w_exp == ((wire_r >> m) & exp_mask), exp_mask <= 0x7FFu64;
    let recon = float_rel_dither_recon_spec(dtype, nodata, wire_r, drop_dith, r64);
    assert(((w - 1) as u32) == sub(w, 1u32)) by (bit_vector)
        requires w == 16u32 || w == 32u32 || w == 64u32;
    assert((r & (1u64 << ((w - 1) as u32))) == sign && (recon & (1u64 << ((w - 1) as u32))) == sign);

    let exp1: u64 = (recon >> m) & exp_mask;
    let mant1: u64 = recon & mant_mask;
    let pm_u64: u64 = 1u64 << m;
    let p_dd_u64: u64 = 1u64 << drop_dith;
    let p_kp1_u64: u64 = 1u64 << kp1;
    let p_pw_u64: u64 = 1u64 << p_wire;
    assert((mant0 < pm_u64 && mant1 < pm_u64 && pm_u64 == 0x10_0000_0000_0000u64)
        || (mant0 < pm_u64 && mant1 < pm_u64 && pm_u64 <= 0x80_0000u64))
        by (bit_vector)
        requires mant0 == (r & mant_mask), mant1 == (recon & mant_mask), pm_u64 == (1u64 << m),
                 (m == 7u32 && mant_mask == 0x7Fu64)
                     || (m == 10u32 && mant_mask == 0x3FFu64)
                     || (m == 23u32 && mant_mask == 0x7F_FFFFu64)
                     || (m == 52u32 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64);
    assert(add(pm_u64, mant0) == pm_u64 + mant0
        && add(pm_u64, mant1) == pm_u64 + mant1)
        by (bit_vector)
        requires pm_u64 <= 0x10_0000_0000_0000u64, mant0 < pm_u64, mant1 < pm_u64;

    let s0_u: u64 = add(pm_u64, mant0);
    let s1_u: u64 = add(pm_u64, mant1);
    let e0_u: u64 = sub(exp0, 1u64);
    let e1_u: u64 = sub(exp1, 1u64);
    assert(sub(exp0, 1u64) == exp0 - 1 && sub(exp1, 1u64) == exp1 - 1)
        by (bit_vector)
        requires 2u64 <= exp0, exp0 <= 0x7FFu64, 1u64 <= exp1, exp1 <= 0x7FFu64;
    assert((e0_u == add(e1_u, 1u64)) == ((e0_u as nat) == (e1_u as nat) + 1nat)
        && (e1_u == add(e0_u, 1u64)) == ((e1_u as nat) == (e0_u as nat) + 1nat))
        by (bit_vector)
        requires e0_u <= 0x7FFu64, e1_u <= 0x7FFu64;
    assert(mul(2u64, s0_u) as nat == 2nat * (s0_u as nat)
        && mul(2u64, s1_u) as nat == 2nat * (s1_u as nat)
        && mul(2u64, pm_u64) as nat == 2nat * (pm_u64 as nat)
        && (pm_u64 >> 2u32) as nat == (pm_u64 as nat) / 4nat)
        by (bit_vector)
        requires pm_u64 == (1u64 << m), (m == 7u32 || m == 10u32 || m == 23u32 || m == 52u32),
                 s0_u == add(pm_u64, mant0), s1_u == add(pm_u64, mant1),
                 mant0 < pm_u64, mant1 < pm_u64;

    let v0_u: u64 = if e0_u == add(e1_u, 1u64) { mul(2u64, s0_u) } else { s0_u };
    let v1_u: u64 = if e1_u == add(e0_u, 1u64) { mul(2u64, s1_u) } else { s1_u };
    let diff_u: u64 = if v1_u >= v0_u { sub(v1_u, v0_u) } else { sub(v0_u, v1_u) };
    assert((v1_u >= v0_u ==> sub(v1_u, v0_u) == v1_u - v0_u)
        && (v1_u < v0_u ==> sub(v0_u, v1_u) == v0_u - v1_u))
        by (bit_vector);

    let pm: nat = pm_u64 as nat;
    let p_dd: nat = p_dd_u64 as nat;
    let p_kp1: nat = p_kp1_u64 as nat;
    let p_pw: nat = p_pw_u64 as nat;
    let v0: nat = v0_u as nat;
    let diff: nat = diff_u as nat;
    assert(p_dd * p_pw == pm);
    assert(p_kp1 <= p_pw) by {
        if keepbits == 0u32 {
            assert((1u64 << 1u32) == 2u64 && (1u64 << 2u32) == 4u64) by (bit_vector);
        }
    };
    assert(p_dd * p_kp1 <= pm && 4 * p_dd <= pm) by (nonlinear_arith)
        requires p_dd * p_pw == pm, p_kp1 <= p_pw, p_dd <= pm / 4;
    assert(mul(2u64, diff_u) == 2 * diff_u) by (bit_vector)
        requires diff_u <= 0x40_0000_0000_0000u64;

    if diff <= p_dd && v0 >= 2 * pm {
        assert(diff * (p_kp1 + 1) <= v0) by (nonlinear_arith)
            requires diff <= p_dd, p_dd * p_kp1 <= pm, 4 * p_dd <= pm, v0 >= 2 * pm, p_kp1 >= 1;
    } else if 2 * diff <= p_dd && v0 >= pm {
        assert(diff * (p_kp1 + 1) <= v0) by (nonlinear_arith)
            requires 2 * diff <= p_dd, p_dd * p_kp1 <= pm, 4 * p_dd <= pm, v0 >= pm, p_kp1 >= 1;
    } else if v0_u < mul(2u64, pm_u64) && add(v0_u, diff_u) == mul(2u64, pm_u64) && diff_u < p_dd_u64 {
        assert(add(v0_u, diff_u) == v0_u + diff_u) by (bit_vector)
            requires v0_u <= 0x20_0000_0000_0000u64, diff_u <= 0x10_0000_0000_0000u64;
        assert(v0 + diff == 2 * pm && diff < p_dd);
        assert(diff * (p_kp1 + 1) <= v0) by (nonlinear_arith)
            requires v0 + diff == 2 * pm, diff < p_dd, p_dd * p_kp1 <= pm, 4 * p_dd <= pm, p_kp1 >= 1;
    } else if v0_u < mul(2u64, pm_u64)
        && add(mul(2u64, diff_u), mul(4u64, pm_u64)) <= add(mul(2u64, v0_u), mul(3u64, p_dd_u64))
    {
        assert(mul(4u64, pm_u64) as nat == 4nat * (pm_u64 as nat)
            && mul(3u64, p_dd_u64) as nat == 3nat * (p_dd_u64 as nat)
            && add(mul(2u64, diff_u), mul(4u64, pm_u64)) as nat == 2nat * (diff_u as nat) + 4nat * (pm_u64 as nat)
            && add(mul(2u64, v0_u), mul(3u64, p_dd_u64)) as nat == 2nat * (v0_u as nat) + 3nat * (p_dd_u64 as nat))
            by (bit_vector)
            requires pm_u64 == (1u64 << m), (m == 7u32 || m == 10u32 || m == 23u32 || m == 52u32),
                     p_dd_u64 <= (pm_u64 >> 2u32),
                     v0_u < mul(2u64, pm_u64),
                     diff_u <= pm_u64,
                     add(mul(2u64, diff_u), mul(4u64, pm_u64)) <= add(mul(2u64, v0_u), mul(3u64, p_dd_u64));
        assert(pm_u64 >= 128u64) by (bit_vector)
            requires pm_u64 == (1u64 << m), (m == 7u32 || m == 10u32 || m == 23u32 || m == 52u32);
        assert(p_pw >= 4nat && p_dd >= 1nat) by (nonlinear_arith)
            requires p_dd * p_pw == pm, 4 * p_dd <= pm, pm >= 128;
        assert(diff * (p_pw + 1) <= v0) by (nonlinear_arith)
            requires 2 * diff + 4 * pm <= 2 * v0 + 3 * p_dd,
                     v0 + 1 <= 2 * pm,
                     pm == p_dd * p_pw,
                     p_pw >= 4,
                     p_dd >= 1;
        assert(diff * (p_kp1 + 1) <= diff * (p_pw + 1)) by (nonlinear_arith)
            requires p_kp1 <= p_pw, diff >= 0;
    } else {
        let c_u: u64 = sub(mul(2u64, pm_u64), v0_u);
        assert(c_u == mul(2u64, pm_u64) - v0_u && add(diff_u, c_u) == diff_u + c_u)
            by (bit_vector)
            requires v0_u < mul(2u64, pm_u64), pm_u64 <= 0x10_0000_0000_0000u64,
                     c_u == sub(mul(2u64, pm_u64), v0_u), diff_u <= 0x10_0000_0000_0000u64;
        let c: nat = c_u as nat;
        assert(c >= 1 && diff + c <= p_dd && v0 + c == 2 * pm);
        assert(diff * (p_kp1 + 1) <= v0) by (nonlinear_arith)
            requires c >= 1, diff + c <= p_dd, v0 + c == 2 * pm,
                     p_dd * p_kp1 <= pm, 4 * p_dd <= pm, p_kp1 >= 1;
    }
}

/// Proxy 1 (Klein 4-Group Macro-Phase Orbit Min-Entropy `H_inf >= 1 bit` on `FloatRel`):
/// For EVERY float `r` in `float_rel_in_active_octave_spec(dtype, r, keepbits)` (`2 <= exp <= exp_mask - 2`, `!is_nd`),
/// EVERY `r64: u64`, and EVERY `target: u64`, the 4 distinct Klein-orbit realizations
/// `{r64, r64 ^ g1, r64 ^ g2, r64 ^ g1 ^ g2}` (with half-step `g1 = 1 << (drop_dith - 1)` and
/// quarter-step `g2 = 1 << (drop_dith - 2)` when `drop_dith >= 2`, else `1 << 56`) match `target`
/// at most 2 times out of 4 (`<= 50%`)!
#[cfg_attr(verus_only, verifier::rlimit(60))]
pub proof fn lemma_float_rel_pure_elem_klein4_min_entropy(
    dtype: Dtype,
    nodata: NodataValue,
    r: u64,
    keepbits: u32,
    keep_signed_zero: bool,
    r64: u64,
    target: u64,
)
    requires
        dtype.is_float_spec(),
        matches!(nodata, NodataValue::None | NodataValue::FloatNaN),
        (r & dtype.width_mask_spec()) == r,
        !nodata.is_nodata_raw_spec(dtype, r),
        float_rel_in_active_octave_spec(dtype, r, keepbits),
    ensures
        ({
            let m = crate::quant::float_mant_bits_spec(dtype);
            let drop_dith: u32 = float_rel_drop_dith_spec(m, keepbits);
            let g1: u64 = 1u64 << sub(drop_dith, 1u32);
            let g2: u64 = float_rel_klein_g2_spec(drop_dith);
            let r1 = r64 ^ g1;
            let r2 = r64 ^ g2;
            let r12 = r64 ^ g1 ^ g2;
            let y0 = float_rel_dither_pure_elem_spec(dtype, nodata, r, keepbits, keep_signed_zero, r64);
            let y1 = float_rel_dither_pure_elem_spec(dtype, nodata, r, keepbits, keep_signed_zero, r1);
            let y2 = float_rel_dither_pure_elem_spec(dtype, nodata, r, keepbits, keep_signed_zero, r2);
            let y12 = float_rel_dither_pure_elem_spec(dtype, nodata, r, keepbits, keep_signed_zero, r12);
            r64 != r1 && r64 != r2 && r64 != r12 && r1 != r2 && r1 != r12 && r2 != r12
            && klein4_orbit_count_eq_spec(y0, y1, y2, y12, target) <= 2nat
        }),
{
    let m = crate::quant::float_mant_bits_spec(dtype);
    let drop_dith: u32 = float_rel_drop_dith_spec(m, keepbits);
    let g1: u64 = 1u64 << sub(drop_dith, 1u32);
    let g2: u64 = float_rel_klein_g2_spec(drop_dith);
    assert(keepbits <= 50u32 && add(keepbits, 2u32) <= m
        && (m == 7u32 || m == 10u32 || m == 23u32 || m == 52u32)
        && drop_dith == (if keepbits == 0u32 { sub(m, 2u32) } else { sub(sub(m, keepbits), 1u32) })
        && g1 == (1u64 << sub(drop_dith, 1u32))
        && g2 == (if drop_dith >= 2u32 { 1u64 << sub(drop_dith, 2u32) } else { 1u64 << 56u32 })
        ==> 1u32 <= drop_dith && drop_dith <= 51u32
            && g1 != 0u64 && g2 != 0u64 && g1 != g2)
        by (bit_vector);
    lemma_klein4_commuting_distinct_and_closed(r64, g1, g2);

    let r1 = r64 ^ g1;
    let r2 = r64 ^ g2;
    let r12 = r64 ^ g1 ^ g2;

    lemma_pure_elem_eq_active_eval(dtype, nodata, r, keepbits, keep_signed_zero, r64);
    lemma_pure_elem_eq_active_eval(dtype, nodata, r, keepbits, keep_signed_zero, r1);
    lemma_pure_elem_eq_active_eval(dtype, nodata, r, keepbits, keep_signed_zero, r2);
    lemma_pure_elem_eq_active_eval(dtype, nodata, r, keepbits, keep_signed_zero, r12);
    lemma_float_rel_dither_klein_pair_bv(dtype, r, keepbits, r64);
    lemma_float_rel_dither_klein_pair_bv(dtype, r, keepbits, r1);
    lemma_float_rel_dither_klein_pair_bv(dtype, r, keepbits, r2);
    lemma_float_rel_dither_klein_pair_bv(dtype, r, keepbits, r12);

    let y0 = float_rel_dither_pure_elem_spec(dtype, nodata, r, keepbits, keep_signed_zero, r64);
    let y1 = float_rel_dither_pure_elem_spec(dtype, nodata, r, keepbits, keep_signed_zero, r1);
    let y2 = float_rel_dither_pure_elem_spec(dtype, nodata, r, keepbits, keep_signed_zero, r2);
    let y12 = float_rel_dither_pure_elem_spec(dtype, nodata, r, keepbits, keep_signed_zero, r12);

    lemma_klein4_orbit_multiplicity_le_2(y0, y1, y2, y12, target);
}

pub(crate) proof fn lemma_float_rel_pure_elem_unsigned_zero_eq(
    dtype: Dtype,
    nodata: NodataValue,
    r0: u64,
    rc: u64,
    keepbits: u32,
    r64: u64,
)
    requires
        dtype.is_float_spec(),
        matches!(nodata, NodataValue::None | NodataValue::FloatNaN),
        rc == (if nodata.is_nodata_raw_spec(dtype, r0) {
            r0
        } else {
            crate::quant::canonicalize_float_zero_raw_spec(dtype, r0)
        }),
    ensures
        float_rel_dither_pure_elem_spec(dtype, nodata, rc, keepbits, true, r64)
            == float_rel_dither_pure_elem_spec(dtype, nodata, r0, keepbits, false, r64),
{
    reveal(float_rel_dither_pure_elem_spec);
    if !nodata.is_nodata_raw_spec(dtype, r0) && crate::quant::float_is_zero_spec(dtype, r0) {
        assert(rc == 0u64);
        match dtype {
            Dtype::F16 => { assert((0u64 & 0x7C00u64) != 0x7C00u64) by (bit_vector); }
            Dtype::BF16 => { assert((0u64 & 0x7F80u64) != 0x7F80u64) by (bit_vector); }
            Dtype::F32 => { assert((0u64 & 0x7F80_0000u64) != 0x7F80_0000u64) by (bit_vector); }
            _ => { assert((0u64 & 0x7FF0_0000_0000_0000u64) != 0x7FF0_0000_0000_0000u64) by (bit_vector); }
        }
        assert(!nodata.is_nodata_raw_spec(dtype, rc));
    }
}

/// Verified float `Tolerance::Relative` dithered sub-chunk encoder (`drop_dith = (m - keepbits) - 1`
/// when `keepbits + 2 <= m`, saving `1 bit/sample` over `m - keepbits - 2` while proving 100%
/// active coset dithering across all normal octaves `2 <= exp <= exp_mask - 2` with zero octave-borrow
/// fallbacks!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_one_subchunk_float_rel_dither_verified(
    raw_orig: &[u64],
    sc_shape: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    keepbits: u32,
    sc_key: [u32; 4],
    exact_special_bits: Option<u64>,
    enable_decimal: bool,
    sign_mag_mode: u8,
    enable_rice: bool,
    enable_slice_k: bool,
    enable_sparse_bg: bool,
) -> (res: Option<(u64, Vec<u8>, Ghost<Seq<u64>>)>)
    requires
        raw_orig@.len() >= 1,
        dtype.is_float_spec(),
        plan.wf(sc_shape@.len()),
        forall|d: int| 0 <= d < sc_shape@.len() ==> #[trigger] sc_shape@[d] >= 1,
        raw_orig@.len() == shape_prod_spec(sc_shape@, sc_shape@.len() as int),
        raw_orig@.len() <= ((isize::MAX as usize) / 8) as nat,
        1 + raw_orig@.len() * (dtype.byte_width_spec() as nat) <= (usize::MAX / 8) as nat,
        nodata.wf_for_dtype_spec(dtype),
        forall|i: int| #![trigger raw_orig@[i]] 0 <= i < raw_orig@.len() ==>
            (raw_orig@[i] & dtype.width_mask_spec()) == raw_orig@[i],
    ensures
        (keepbits <= 50u32
            && add(keepbits, 2u32) <= crate::quant::float_mant_bits_spec(dtype)
            && matches!(nodata, NodataValue::None | NodataValue::FloatNaN)
            && exact_special_bits.is_none()) ==> res.is_some(),
        match res {
            Some((_mode, bytes, dec_g)) => {
                1 <= bytes@.len() <= 1 + raw_orig@.len() * dtype.byte_width_spec()
                && dec_g@.len() == raw_orig@.len()
                && crate::lp_decode::spec_decode_one_subchunk(
                    bytes@,
                    sc_shape@,
                    *plan,
                    dtype,
                    nodata,
                    crate::lp_encode::default_nodata_bits_spec(dtype, nodata),
                ) == Some(dec_g@)
                && forall|i: int| #![trigger raw_orig@[i]] #![trigger dec_g@[i]] 0 <= i < raw_orig@.len() ==> (
                    crate::quant::float_rel_elem_ok(dtype, nodata, raw_orig@[i], dec_g@[i], keepbits)
                    && float_rel_elem_dither_or_exact_spec(
                        dtype, nodata, raw_orig@[i], dec_g@[i], keepbits, true, sc_key, i as nat,
                    )
                && ((keepbits <= 50u32
                    && add(keepbits, 2u32) <= crate::quant::float_mant_bits_spec(dtype)
                    && matches!(nodata, NodataValue::None | NodataValue::FloatNaN)
                    && exact_special_bits.is_none())
                    ==> (
                        dec_g@[i] == float_rel_dither_pure_elem_spec(
                            dtype, nodata, raw_orig@[i], keepbits, true, dither_u64_at_spec(sc_key, i as nat),
                        )
                        && ((!nodata.is_nodata_raw_spec(dtype, raw_orig@[i])
                            && float_rel_in_active_octave_spec(dtype, raw_orig@[i], keepbits))
                            ==> float_rel_elem_dither_active_spec(
                                dtype, nodata, dec_g@[i], keepbits, sc_key, i as nat,
                            ))
                    ))
                )
            }
            None => true,
        },
{
    let m = match dtype {
        Dtype::F16 => 10u32,
        Dtype::BF16 => 7u32,
        Dtype::F32 => 23u32,
        _ => 52u32,
    };
    if keepbits > 50 || keepbits + 2 > m {
        return None;
    }
    let drop_dith: u32 = if keepbits == 0 {
        m - 2
    } else {
        (m - keepbits) - 1
    };
    let p_wire: u32 = m - drop_dith;
    let w = dtype.bit_width();
    let wm = dtype.width_mask();
    let bw = dtype.byte_width();
    let raw_byte_len = 1 + raw_orig.len() * bw;
    let exp_mask: u64 = match dtype {
        Dtype::F16 => 0x1Fu64,
        Dtype::BF16 | Dtype::F32 => 0xFFu64,
        _ => 0x7FFu64,
    };
    let mant_mask: u64 = match dtype {
        Dtype::F16 => 0x3FFu64,
        Dtype::BF16 => 0x7Fu64,
        Dtype::F32 => 0x7F_FFFFu64,
        _ => 0x000F_FFFF_FFFF_FFFFu64,
    };
    proof {
        assert(add(keepbits, 2u32) == keepbits + 2) by (bit_vector) requires keepbits <= 50u32;
        assert(keepbits == 0u32 ==> sub(m, 2u32) == m - 2)
            by (bit_vector)
            requires add(keepbits, 2u32) <= m, m <= 52u32;
        assert(keepbits != 0u32 ==> sub(sub(m, keepbits), 1u32) == (m - keepbits) - 1)
            by (bit_vector)
            requires keepbits <= 50u32, add(keepbits, 2u32) <= m, m <= 52u32;
        assert(sub(m, drop_dith) == m - drop_dith)
            by (bit_vector)
            requires 1u32 <= drop_dith, drop_dith < m, m <= 52u32;
        assert((1u64 << drop_dith) >= 2u64)
            by (bit_vector)
            requires 1u32 <= drop_dith, drop_dith <= 51u32;
    }
    let d_mask: u64 = (1u64 << drop_dith) - 1;

    let n = raw_orig.len();
    let mut wire_orig: Vec<u64> = Vec::with_capacity(n);
    let mut eff_raw_orig: Vec<u64> = Vec::with_capacity(n);
    let mut dstream = DitherStream16::new(sc_key);
    let mut idx: usize = 0;
    while idx < n
        invariant
            0 <= idx <= n,
            n == raw_orig@.len(),
            dstream.sc_key == sc_key,
            dstream.wf(sc_key),
            dtype.is_float_spec(),
            keepbits <= 50u32,
            add(keepbits, 2u32) <= m,
            drop_dith == float_rel_drop_dith_spec(m, keepbits),
            1 <= drop_dith < crate::quant::float_mant_bits_spec(dtype),
            p_wire == sub(m, drop_dith),
            1 <= p_wire <= m,
            d_mask == sub(1u64 << drop_dith, 1u64),
            w == dtype.bit_width_spec(),
            wm == dtype.width_mask_spec(),
            m == crate::quant::float_mant_bits_spec(dtype),
            exp_mask == crate::quant::float_exp_mask_spec(dtype),
            mant_mask == crate::quant::float_mant_mask_spec(dtype),
            wire_orig@.len() == idx,
            eff_raw_orig@.len() == idx,
            forall|j: int| #![trigger raw_orig@[j]] 0 <= j < n ==> (raw_orig@[j] & wm) == raw_orig@[j],
            forall|k: int| #![trigger wire_orig@[k]] #![trigger eff_raw_orig@[k]] 0 <= k < idx ==> (
                (wire_orig@[k] & wm) == wire_orig@[k]
                && eff_raw_orig@[k] == float_rel_dither_recon_spec(
                    dtype, nodata, wire_orig@[k], drop_dith, dither_u64_at_spec(sc_key, k as nat),
                )
                && crate::quant::float_rel_elem_ok(dtype, nodata, raw_orig@[k], eff_raw_orig@[k], keepbits)
                && float_rel_elem_dither_or_exact_spec(
                    dtype, nodata, raw_orig@[k], eff_raw_orig@[k], keepbits, true, sc_key, k as nat,
                )
                && ((matches!(nodata, NodataValue::None | NodataValue::FloatNaN)
                    && exact_special_bits.is_none())
                    ==> (
                        eff_raw_orig@[k] == float_rel_dither_pure_elem_spec(
                            dtype, nodata, raw_orig@[k], keepbits, true, dither_u64_at_spec(sc_key, k as nat),
                        )
                        && ((!nodata.is_nodata_raw_spec(dtype, raw_orig@[k])
                            && float_rel_in_active_octave_spec(dtype, raw_orig@[k], keepbits))
                            ==> float_rel_elem_dither_active_spec(
                                dtype, nodata, eff_raw_orig@[k], keepbits, sc_key, k as nat,
                            ))
                    ))
            ),
        decreases n - idx,
    {
        let r = raw_orig[idx];
        let is_nd = nodata.is_nodata_raw(dtype, r);
        let is_special = match exact_special_bits {
            Some(sb) => r == (sb & wm),
            None => false,
        };
        let exp = (r >> m) & exp_mask;
        proof {
            assert(exp <= exp_mask && exp_mask <= 0x7FFu64) by (bit_vector)
                requires exp == ((r >> m) & exp_mask),
                         exp_mask == 0x1Fu64 || exp_mask == 0xFFu64 || exp_mask == 0x7FFu64;
        }
        let r64 = dstream.get(idx);
        if is_nd || is_special || exp < 2 || exp + 1 >= exp_mask {
            let wire_r: u64 = r;
            let recon = float_rel_dither_recon(dtype, nodata, wire_r, drop_dith, r64);
            if recon != r {
                proof {
                    // `recon != r` can only happen when `is_special && !is_nd && 2 <= exp && exp + 1 < exp_mask`,
                    // which requires `exact_special_bits.is_some()`!
                    assert(exact_special_bits.is_some());
                }
                return None;
            }
            proof {
                if matches!(nodata, NodataValue::None | NodataValue::FloatNaN) && exact_special_bits.is_none() {
                    reveal(float_rel_dither_pure_elem_spec);
                    assert((exp + 1 >= exp_mask) == (add(exp, 1u64) >= exp_mask)) by (bit_vector)
                        requires exp <= 0x7FFu64, exp_mask <= 0x7FFu64;
                }
                if !is_nd && exp < exp_mask && !(exp == 0 && (r & mant_mask) == 0) {
                    let s0_n = crate::quant::float_sig_spec(dtype, r);
                    assert(0nat * (vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1nat) == 0nat)
                        by (nonlinear_arith);
                    assert(0nat <= s0_n);
                }
            }
            wire_orig.push(wire_r);
            eff_raw_orig.push(recon);
        } else {
            let sign = r & (1u64 << (w - 1));
            let mant = r & mant_mask;
            let d = r64 & d_mask;
            proof {
                assert(1u32 <= drop_dith && drop_dith < m && p_wire == sub(m, drop_dith)
                    && 1u32 <= p_wire && p_wire <= m
                    && mant == (r & mant_mask) && d == (r64 & sub(1u64 << drop_dith, 1u64))
                    && sign == (r & (1u64 << sub(w, 1u32)))
                    && 2u64 <= exp && exp + 1u64 < exp_mask
                    && ((w == 16u32 && m == 10u32 && mant_mask == 0x3FFu64 && exp_mask == 0x1Fu64 && wm == 0xFFFFu64)
                        || (w == 16u32 && m == 7u32 && mant_mask == 0x7Fu64 && exp_mask == 0xFFu64 && wm == 0xFFFFu64)
                        || (w == 32u32 && m == 23u32 && mant_mask == 0x7F_FFFFu64 && exp_mask == 0xFFu64 && wm == 0xFFFF_FFFFu64)
                        || (w == 64u32 && m == 52u32 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64 && exp_mask == 0x7FFu64 && wm == 0xFFFF_FFFF_FFFF_FFFFu64))
                    ==> mant + d == add(mant, d)
                        && exp + 1u64 == add(exp, 1u64)
                        && exp + 2u64 == add(exp, 2u64)
                        && (1u64 << p_wire) >= 2u64
                        && (1u64 << p_wire) - 1u64 == sub(1u64 << p_wire, 1u64)
                        && (((if (add(mant, d) >> drop_dith) >= (1u64 << p_wire) {
                                if add(exp, 2u64) < exp_mask {
                                    sign | (add(exp, 1u64) << m)
                                } else {
                                    sign | (exp << m) | (sub(1u64 << p_wire, 1u64) << drop_dith)
                                }
                            } else {
                                sign | (exp << m) | ((add(mant, d) >> drop_dith) << drop_dith)
                            }) & wm)
                            == (if (add(mant, d) >> drop_dith) >= (1u64 << p_wire) {
                                if add(exp, 2u64) < exp_mask {
                                    sign | (add(exp, 1u64) << m)
                                } else {
                                    sign | (exp << m) | (sub(1u64 << p_wire, 1u64) << drop_dith)
                                }
                            } else {
                                sign | (exp << m) | ((add(mant, d) >> drop_dith) << drop_dith)
                            })))
                    by (bit_vector);
            }
            let q_raw_loc = (mant + d) >> drop_dith;
            let mut wire_r: u64 = if q_raw_loc >= (1u64 << p_wire) {
                if exp + 2 < exp_mask {
                    sign | ((exp + 1) << m)
                } else {
                    sign | (exp << m) | (((1u64 << p_wire) - 1) << drop_dith)
                }
            } else {
                sign | (exp << m) | (q_raw_loc << drop_dith)
            };
            if nodata.is_nodata_raw(dtype, wire_r) {
                proof {
                    assert(exp + 1 < exp_mask ==> add(exp, 1u64) < exp_mask) by (bit_vector)
                        requires exp <= 0x7FFu64, exp_mask <= 0x7FFu64;
                    assert((exp + 2 < exp_mask) == (add(exp, 2u64) < exp_mask)) by (bit_vector)
                        requires exp <= 0x7FFu64, exp_mask <= 0x7FFu64;
                    lemma_float_rel_dither_bv(w, m, wm, exp_mask, mant_mask, r, keepbits, r64);
                    match dtype {
                        Dtype::F16 => {
                            assert((((wire_r >> 10u32) & 0x1Fu64) < 0x1Fu64) ==> (wire_r & 0x7C00u64) != 0x7C00u64)
                                by (bit_vector);
                        }
                        Dtype::BF16 => {
                            assert((((wire_r >> 7u32) & 0xFFu64) < 0xFFu64) ==> (wire_r & 0x7F80u64) != 0x7F80u64)
                                by (bit_vector);
                        }
                        Dtype::F32 => {
                            assert((((wire_r >> 23u32) & 0xFFu64) < 0xFFu64) ==> (wire_r & 0x7F80_0000u64) != 0x7F80_0000u64)
                                by (bit_vector);
                        }
                        _ => {
                            assert((((wire_r >> 52u32) & 0x7FFu64) < 0x7FFu64)
                                ==> (wire_r & 0x7FF0_0000_0000_0000u64) != 0x7FF0_0000_0000_0000u64)
                                by (bit_vector);
                        }
                    }
                    assert(!matches!(nodata, NodataValue::None | NodataValue::FloatNaN));
                }
                let q_alt: u64 = if q_raw_loc >= (1u64 << p_wire) {
                    (1u64 << p_wire) - 1
                } else {
                    q_raw_loc ^ 1u64
                };
                let wire_alt = sign | (exp << m) | (q_alt << drop_dith);
                proof {
                    assert(q_alt < (1u64 << p_wire)
                        && (wire_alt & wm) == wire_alt
                        && (wire_alt & d_mask) == 0u64
                        && ((wire_alt >> m) & exp_mask) == exp)
                        by (bit_vector)
                        requires 1u32 <= p_wire && p_wire <= m,
                                 drop_dith == (if keepbits == 0u32 { sub(m, 2u32) } else { sub(sub(m, keepbits), 1u32) }),
                                 p_wire == sub(m, drop_dith),
                                 sign == (r & (1u64 << sub(w, 1u32))),
                                 2u64 <= exp && exp < exp_mask,
                                 d_mask == sub(1u64 << drop_dith, 1u64),
                                 q_alt == (if q_raw_loc >= (1u64 << p_wire) {
                                     sub(1u64 << p_wire, 1u64)
                                 } else {
                                     q_raw_loc ^ 1u64
                                 }),
                                 wire_alt == (sign | (exp << m) | (q_alt << drop_dith)),
                                 ((w == 16u32 && m == 10u32 && mant_mask == 0x3FFu64 && exp_mask == 0x1Fu64 && wm == 0xFFFFu64)
                                     || (w == 16u32 && m == 7u32 && mant_mask == 0x7Fu64 && exp_mask == 0xFFu64 && wm == 0xFFFFu64)
                                     || (w == 32u32 && m == 23u32 && mant_mask == 0x7F_FFFFu64 && exp_mask == 0xFFu64 && wm == 0xFFFF_FFFFu64)
                                     || (w == 64u32 && m == 52u32 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64 && exp_mask == 0x7FFu64 && wm == 0xFFFF_FFFF_FFFF_FFFFu64));
                }
                if nodata.is_nodata_raw(dtype, wire_alt) {
                    return None;
                }
                let recon_alt = float_rel_dither_recon(dtype, nodata, wire_alt, drop_dith, r64);
                if !crate::quant::float_rel_bound_check_exec(dtype, r, recon_alt, keepbits) {
                    return None;
                }
                wire_r = wire_alt;
                let recon = recon_alt;
                proof {
                    assert(crate::quant::float_exp_spec(dtype, wire_r) == exp);
                    assert(2u64 <= crate::quant::float_exp_spec(dtype, wire_r));
                    assert(exp + 1 < exp_mask ==> add(exp, 1u64) < exp_mask) by (bit_vector)
                        requires exp <= 0x7FFu64, exp_mask <= 0x7FFu64;
                    assert(add(crate::quant::float_exp_spec(dtype, wire_r), 1u64) < exp_mask);
                    assert(!nodata.is_nodata_raw_spec(dtype, wire_r));
                    assert((wire_r & wm) == wire_r && (wire_r & d_mask) == 0u64);
                    assert(recon == float_rel_dither_recon_spec(dtype, nodata, wire_r, drop_dith, dither_u64_at_spec(sc_key, idx as nat)));
                    assert(float_rel_elem_dither_active_spec(dtype, nodata, recon, keepbits, sc_key, idx as nat));
                }
                wire_orig.push(wire_r);
                eff_raw_orig.push(recon);
            } else {
                let recon = float_rel_dither_recon(dtype, nodata, wire_r, drop_dith, r64);
                proof {
                    assert(exp + 1 < exp_mask ==> add(exp, 1u64) < exp_mask) by (bit_vector)
                        requires exp <= 0x7FFu64, exp_mask <= 0x7FFu64;
                    assert((exp + 2 < exp_mask) == (add(exp, 2u64) < exp_mask)) by (bit_vector)
                        requires exp <= 0x7FFu64, exp_mask <= 0x7FFu64;
                    lemma_float_rel_dither_step_ok(dtype, nodata, r, keepbits, r64);
                    assert(recon == float_rel_dither_recon_spec(dtype, nodata, wire_r, drop_dith, dither_u64_at_spec(sc_key, idx as nat)));
                    assert(float_rel_elem_dither_active_spec(dtype, nodata, recon, keepbits, sc_key, idx as nat));
                    if matches!(nodata, NodataValue::None | NodataValue::FloatNaN) && exact_special_bits.is_none() {
                        reveal(float_rel_dither_pure_elem_spec);
                        assert((exp + 1u64 < exp_mask) ==> !(add(exp, 1u64) >= exp_mask)) by (bit_vector)
                            requires exp <= 0x7FFu64, exp_mask <= 0x7FFu64;
                    }
                }
                wire_orig.push(wire_r);
                eff_raw_orig.push(recon);
            }
        }
        idx += 1;
    }

    if let Some(bytes) = try_assemble_float_rel_dither_subchunk(
        drop_dith,
        sc_key,
        wire_orig.as_slice(),
        eff_raw_orig.as_slice(),
        sc_shape,
        plan,
        dtype,
        nodata,
        enable_decimal,
        sign_mag_mode,
        enable_rice,
        enable_slice_k,
        enable_sparse_bg,
        raw_byte_len,
    ) {
        proof {
            crate::order::lemma_shape_prod_eq_suffix_prod(sc_shape@);
        }
        let _eff_s = plan.effective_shape_checked_wf(sc_shape).unwrap();
        proof {
            reveal(crate::lp_decode::spec_decode_one_subchunk_seq);
            let bb = crate::bitstream::bytes_bits(bytes@);
            crate::bitstream::lemma_bytes_bits(bytes@);
            assert(crate::bitstream::wbits(bb, 8 * 0int, 8) == 166nat);
            assert(crate::bitstream::wbits(bb, 0, 8) == 166nat);
            crate::bitstream::lemma_wbits_split(bb, 0, 2, 6);
            crate::bitstream::lemma_wbits_bound(bb, 0, 2);
            vstd::arithmetic::power2::lemma2_to64();
            assert(crate::bitstream::wbits(bb, 0, 2) == 2nat) by (nonlinear_arith)
                requires crate::bitstream::wbits(bb, 0, 8) == 166nat,
                         crate::bitstream::wbits(bb, 0, 8) == crate::bitstream::wbits(bb, 0, 2) + 4nat * crate::bitstream::wbits(bb, 2, 6),
                         crate::bitstream::wbits(bb, 0, 2) < 4nat;
        }
        return Some((crate::decoder::SC_MODE_LP, bytes, Ghost(eff_raw_orig@)));
    }

    let (fb_mode, fb_bytes) = crate::lp_encode::encode_one_subchunk_lossless(
        eff_raw_orig.as_slice(),
        sc_shape,
        plan,
        dtype,
        nodata,
        enable_decimal,
        sign_mag_mode,
        enable_rice,
        enable_slice_k,
        enable_sparse_bg,
    );
    Some((fb_mode, fb_bytes, Ghost(eff_raw_orig@)))
}

fn u64_slices_eq_dith(a: &[u64], b: &[u64]) -> (eq: bool)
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

fn all_u64_masked_dith(s: &[u64], wm: u64) -> (ok: bool)
    ensures
        ok ==> forall|k: int| #![trigger s@[k]] 0 <= k < s@.len() ==> (s@[k] & wm) == s@[k],
{
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            forall|k: int| #![trigger s@[k]] 0 <= k < i ==> (s@[k] & wm) == s@[k],
        decreases s@.len() - i,
    {
        if (s[i] & wm) != s[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Transcode an existing `SC_TAG_DITHERED` (`0xA6`) sub-chunk directly from `old_plan` to `new_plan`
/// by decoding its inner quantized `q_raw_orig` / `wire_orig` array and re-encoding that inner array
/// losslessly under `new_plan` while keeping the 36-byte `0xA6` header (`kind`, `sc_key`, `param_u64`,
/// `b_bits`, and `pt_slice`) untouched — deductively proving `spec_decode_one_subchunk == Some(raw_orig@)`
/// (`0` additional error, even on heteroscedastic sub-chunks without needing `Tolerance` or `sigma`!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_transcode_dithered_subchunk_verified(
    old_sc_bytes: &[u8],
    raw_orig: &[u64],
    clipped: &[usize],
    old_plan: &DimPlan,
    new_plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
    enable_decimal: bool,
    sign_mag_mode: u8,
    enable_rice: bool,
    enable_slice_k: bool,
    enable_sparse_bg: bool,
) -> (res: Option<(u64, Vec<u8>)>)
    requires
        raw_orig@.len() >= 1,
        old_plan.wf(clipped@.len()),
        new_plan.wf(clipped@.len()),
        forall|d: int| 0 <= d < clipped@.len() ==> #[trigger] clipped@[d] >= 1,
        raw_orig@.len() == shape_prod_spec(clipped@, clipped@.len() as int),
        raw_orig@.len() <= ((isize::MAX as usize) / 8) as nat,
        1 + raw_orig@.len() * dtype.byte_width_spec() <= (usize::MAX / 8) as nat,
        nodata.wf_for_dtype_spec(dtype),
    ensures
        match res {
            Some((_mode, bytes)) => {
                1 <= bytes@.len() <= 1 + raw_orig@.len() * dtype.byte_width_spec()
                && bytes@.len() <= (usize::MAX / 8) as nat
                && crate::lp_decode::spec_decode_one_subchunk(
                    bytes@,
                    clipped@,
                    *new_plan,
                    dtype,
                    nodata,
                    crate::lp_encode::default_nodata_bits_spec(dtype, nodata),
                ) == Some(raw_orig@)
            }
            None => true,
        },
{
    if old_sc_bytes.len() < DITHER_HEADER_BYTES
        || old_sc_bytes.len() > usize::MAX / 8
        || old_sc_bytes[0] != SC_TAG_DITHERED
    {
        return None;
    }
    let n = raw_orig.len();
    let bw = dtype.byte_width();
    proof {
        assert(1 + (n as nat) * (bw as nat) <= (usize::MAX / 8) as nat);
    }
    let raw_byte_len: usize = 1 + n * bw;
    let def_nd: u64 = match nodata {
        NodataValue::Bits(b) => b,
        NodataValue::FloatNaN => crate::float_map::canonical_nan_bits(dtype),
        NodataValue::None => 0u64,
    };

    let kind = old_sc_bytes[1];
    let aux = old_sc_bytes[2];
    let pt_mode = old_sc_bytes[3];
    let pt_hdr = read_le_u64_at(old_sc_bytes, 28);

    let (inner_off, new_inner): (usize, Vec<u8>) = if kind == DITHER_KIND_INT_ABS || kind == DITHER_KIND_FLOAT_ABS {
        let q_id: u8 = if kind == DITHER_KIND_INT_ABS { aux } else { aux >> 4 };
        let q_dtype = match q_dtype_from_id(q_id) {
            Some(dt) => dt,
            None => return None,
        };
        if pt_mode > 1 {
            return None;
        }
        let pt_bytes_len: usize = if pt_mode == 0 {
            0usize
        } else {
            if pt_hdr > (n as u64) {
                return None;
            }
            let pt_cnt = pt_hdr as usize;
            proof {
                assert((pt_cnt as nat) * (bw as nat) <= (isize::MAX as nat)) by (nonlinear_arith)
                    requires pt_cnt <= n, n <= (isize::MAX as usize) / 8, bw <= 8;
            }
            let pbl = pt_cnt * bw;
            if pbl >= old_sc_bytes.len() - DITHER_HEADER_BYTES {
                return None;
            }
            pbl
        };
        let ioff = DITHER_HEADER_BYTES + pt_bytes_len;
        let sent_raw = min_sentinel_raw(q_dtype);
        let q_nd = NodataValue::Bits(sent_raw);
        let q_raw_orig = match crate::lp_decode::decode_core_subchunk_verified(
            &old_sc_bytes[ioff..], clipped, old_plan, q_dtype, q_nd, sent_raw,
        ) {
            Ok(v) => v,
            Err(_) => return None,
        };
        if !all_u64_masked_dith(q_raw_orig.as_slice(), q_dtype.width_mask()) {
            return None;
        }
        let qbw = q_dtype.byte_width();
        let max_q_n: usize = (usize::MAX / 8 - 1) / qbw;
        if n > max_q_n {
            return None;
        }
        proof {
            assert((max_q_n as nat) * (qbw as nat) <= ((usize::MAX / 8 - 1) as nat)) by (nonlinear_arith)
                requires max_q_n == ((usize::MAX / 8 - 1) as nat) / (qbw as nat), qbw >= 1;
            assert(1 + (n as nat) * (qbw as nat) <= (usize::MAX / 8) as nat) by (nonlinear_arith)
                requires n <= max_q_n, (max_q_n as nat) * (qbw as nat) <= ((usize::MAX / 8 - 1) as nat), qbw >= 1;
            assert(1 + (q_raw_orig@.len() as nat) * (q_dtype.byte_width_spec() as nat) <= (usize::MAX / 8) as nat);
            assert((sent_raw & q_dtype.width_mask_spec()) == sent_raw) by {
                match q_dtype {
                    Dtype::I8 => assert((0x80u64 & 0xFFu64) == 0x80u64) by (bit_vector),
                    Dtype::I16 => assert((0x8000u64 & 0xFFFFu64) == 0x8000u64) by (bit_vector),
                    Dtype::I32 => assert((0x8000_0000u64 & 0xFFFF_FFFFu64) == 0x8000_0000u64) by (bit_vector),
                    _ => assert((0x8000_0000_0000_0000u64 & 0xFFFF_FFFF_FFFF_FFFFu64) == 0x8000_0000_0000_0000u64) by (bit_vector),
                }
            };
        }
        let (_im, nib) = crate::lp_encode::encode_one_subchunk_lossless(
            q_raw_orig.as_slice(),
            clipped,
            new_plan,
            q_dtype,
            q_nd,
            false,
            0,
            enable_rice,
            enable_slice_k,
            enable_sparse_bg,
        );
        (ioff, nib)
    } else if kind == DITHER_KIND_FLOAT_REL {
        if DITHER_HEADER_BYTES >= old_sc_bytes.len() {
            return None;
        }
        let wire_orig = match crate::lp_decode::decode_core_subchunk_verified(
            &old_sc_bytes[DITHER_HEADER_BYTES..], clipped, old_plan, dtype, nodata, def_nd,
        ) {
            Ok(v) => v,
            Err(_) => return None,
        };
        if !all_u64_masked_dith(wire_orig.as_slice(), dtype.width_mask()) {
            return None;
        }
        let (_im, nib) = crate::lp_encode::encode_one_subchunk_lossless(
            wire_orig.as_slice(),
            clipped,
            new_plan,
            dtype,
            nodata,
            enable_decimal,
            sign_mag_mode,
            enable_rice,
            enable_slice_k,
            enable_sparse_bg,
        );
        (DITHER_HEADER_BYTES, nib)
    } else {
        return None;
    };

    if new_inner.is_empty()
        || inner_off > raw_byte_len
        || new_inner.len() > raw_byte_len - inner_off
    {
        return None;
    }

    let mut cand_sc: Vec<u8> = Vec::with_capacity(inner_off + new_inner.len());
    let mut hi: usize = 0;
    while hi < inner_off
        invariant
            0 <= hi <= inner_off,
            inner_off <= old_sc_bytes@.len(),
            old_sc_bytes@[0] == SC_TAG_DITHERED,
            cand_sc@.len() == hi,
            hi > 0 ==> cand_sc@[0] == SC_TAG_DITHERED,
        decreases inner_off - hi,
    {
        let b = old_sc_bytes[hi];
        let ghost pre = cand_sc@;
        cand_sc.push(b);
        proof {
            if hi == 0 {
                assert(cand_sc@[0] == SC_TAG_DITHERED);
            } else {
                assert(cand_sc@[0] == pre[0]);
            }
        }
        hi += 1;
    }
    let mut ii: usize = 0;
    while ii < new_inner.len()
        invariant
            0 <= ii <= new_inner@.len(),
            inner_off >= DITHER_HEADER_BYTES,
            cand_sc@.len() == inner_off + ii,
            cand_sc@[0] == SC_TAG_DITHERED,
        decreases new_inner@.len() - ii,
    {
        let b = new_inner[ii];
        let ghost pre = cand_sc@;
        cand_sc.push(b);
        proof {
            assert(cand_sc@[0] == pre[0]);
        }
        ii += 1;
    }

    let dec_check = match decode_dithered_subchunk_verified(
        cand_sc.as_slice(), clipped, new_plan, dtype, nodata, def_nd, n,
    ) {
        Ok(v) => v,
        Err(_) => return None,
    };
    if !u64_slices_eq_dith(dec_check.as_slice(), raw_orig) {
        return None;
    }
    proof {
        crate::order::lemma_shape_prod_eq_suffix_prod(clipped@);
    }
    let _eff_s = new_plan.effective_shape_checked_wf(clipped).unwrap();
    proof {
        reveal(crate::lp_decode::spec_decode_one_subchunk_seq);
        let bb = crate::bitstream::bytes_bits(cand_sc@);
        crate::bitstream::lemma_bytes_bits(cand_sc@);
        assert(crate::bitstream::wbits(bb, 8 * 0int, 8) == 166nat);
        assert(crate::bitstream::wbits(bb, 0, 8) == 166nat);
        crate::bitstream::lemma_wbits_split(bb, 0, 2, 6);
        crate::bitstream::lemma_wbits_bound(bb, 0, 2);
        vstd::arithmetic::power2::lemma2_to64();
        assert(crate::bitstream::wbits(bb, 0, 2) == 2nat) by (nonlinear_arith)
            requires crate::bitstream::wbits(bb, 0, 8) == 166nat,
                     crate::bitstream::wbits(bb, 0, 8) == crate::bitstream::wbits(bb, 0, 2) + 4nat * crate::bitstream::wbits(bb, 2, 6),
                     crate::bitstream::wbits(bb, 0, 2) < 4nat;
        assert(dec_check@ == raw_orig@);
    }
    Some((crate::decoder::SC_MODE_LP, cand_sc))
}

} // verus!
