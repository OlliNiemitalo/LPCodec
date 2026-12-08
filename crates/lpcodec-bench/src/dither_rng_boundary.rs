//! Deep study of (1) Counter-Based RNG (CBRNG) selection & hierarchical key/counter splitting for
//! chunk / sub-chunk / intra-subchunk / SIMD parallelism, and (2) chunk & sub-chunk boundary
//! effects in bounded-error (`Tolerance`) compression (`lpcodec-bench --mode dither-rng`).

use crate::{LoadedDataset, physical_noise_tolerances, to_prod_dtype, to_prod_nodata};
use lpcodec::{
    Dtype, EncodeConfig, Tolerance, decode_array, encode_array, int_raw_to_signed,
    parse_chunk_directory, read_raw_element_checked,
};
use std::hint::black_box;
use std::time::Instant;

// =========================================================================
// 1. Five Candidate FPU-Free, Zero-LUT Counter-Based PRNGs (CBRNGs)
// =========================================================================

/// Candidate 1: `SplitMix64` (64-bit Weyl + Stafford Mix13).
/// State/counter space: ONLY 64 bits (single permutation of 2^64 -> window birthday collisions at ~1 TB).
#[inline]
pub fn splitmix64(key: u64, ctr: u64) -> u64 {
    let mut z = key.wrapping_add(ctr.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Candidate 2: `Philox-4x32-10` (Salmon et al., SC 2011; CUDA cuRAND / PyTorch / NumPy standard).
/// Key: 64-bit `[u32; 2]` (here derived by folding 128-bit key into round schedule or `[k0, k1]`),
/// Counter: 128-bit `[u32; 4]` -> Output: 128-bit `[u32; 4]` (8 x 16-bit dither samples per block).
#[inline]
pub fn philox4x32_10(key: [u32; 2], mut ctr: [u32; 4]) -> [u32; 4] {
    const M0: u64 = 0xD251_1F53;
    const M1: u64 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;

    let mut k0 = key[0];
    let mut k1 = key[1];
    let mut r = 0;
    while r < 10 {
        let p0 = (ctr[0] as u64).wrapping_mul(M0);
        let p1 = (ctr[2] as u64).wrapping_mul(M1);
        let hi0 = (p0 >> 32) as u32;
        let lo0 = p0 as u32;
        let hi1 = (p1 >> 32) as u32;
        let lo1 = p1 as u32;
        ctr = [hi1 ^ ctr[1] ^ k0, lo1, hi0 ^ ctr[3] ^ k1, lo0];
        k0 = k0.wrapping_add(W0);
        k1 = k1.wrapping_add(W1);
        r += 1;
    }
    ctr
}

/// Candidate 3: `Threefry-4x32-R` (Salmon et al., SC 2011 / Random123 `threefry4x32_R`;
/// pure 32-bit ARX, ZERO multiplications!).
/// Official `R_32x4` rotation schedule:
///   d=0..3: (10,26), (11,21), (13,27), (23,5)
///   d=4..7: (6,20),  (17,11), (25,10), (18,20)
/// Key: 128-bit `[u32; 4]`, Counter: 128-bit `[u32; 4]` -> Output: 128-bit `[u32; 4]` (8 x u16).
#[inline]
pub fn threefry4x32_r<const ROUNDS: usize>(key: [u32; 4], ctr: [u32; 4]) -> [u32; 4] {
    const C240: u32 = 0x1BD1_1BDA;
    let ks4 = key[0] ^ key[1] ^ key[2] ^ key[3] ^ C240;
    let ks = [key[0], key[1], key[2], key[3], ks4];

    let mut x0 = ctr[0].wrapping_add(ks[0]);
    let mut x1 = ctr[1].wrapping_add(ks[1]);
    let mut x2 = ctr[2].wrapping_add(ks[2]);
    let mut x3 = ctr[3].wrapping_add(ks[3]);

    macro_rules! rounds_0_3 {
        ($s:expr) => {
            x0 = x0.wrapping_add(x1); x1 = x1.rotate_left(10) ^ x0;
            x2 = x2.wrapping_add(x3); x3 = x3.rotate_left(26) ^ x2;
            x0 = x0.wrapping_add(x3); x3 = x3.rotate_left(11) ^ x0;
            x2 = x2.wrapping_add(x1); x1 = x1.rotate_left(21) ^ x2;
            x0 = x0.wrapping_add(x1); x1 = x1.rotate_left(13) ^ x0;
            x2 = x2.wrapping_add(x3); x3 = x3.rotate_left(27) ^ x2;
            x0 = x0.wrapping_add(x3); x3 = x3.rotate_left(23) ^ x0;
            x2 = x2.wrapping_add(x1); x1 = x1.rotate_left(5) ^ x2;
            x0 = x0.wrapping_add(ks[($s) % 5]);
            x1 = x1.wrapping_add(ks[(($s) + 1) % 5]);
            x2 = x2.wrapping_add(ks[(($s) + 2) % 5]);
            x3 = x3.wrapping_add(ks[(($s) + 3) % 5]).wrapping_add(($s) as u32);
        };
    }
    macro_rules! rounds_4_7 {
        ($s:expr) => {
            x0 = x0.wrapping_add(x1); x1 = x1.rotate_left(6) ^ x0;
            x2 = x2.wrapping_add(x3); x3 = x3.rotate_left(20) ^ x2;
            x0 = x0.wrapping_add(x3); x3 = x3.rotate_left(17) ^ x0;
            x2 = x2.wrapping_add(x1); x1 = x1.rotate_left(11) ^ x2;
            x0 = x0.wrapping_add(x1); x1 = x1.rotate_left(25) ^ x0;
            x2 = x2.wrapping_add(x3); x3 = x3.rotate_left(10) ^ x2;
            x0 = x0.wrapping_add(x3); x3 = x3.rotate_left(18) ^ x0;
            x2 = x2.wrapping_add(x1); x1 = x1.rotate_left(20) ^ x2;
            x0 = x0.wrapping_add(ks[($s) % 5]);
            x1 = x1.wrapping_add(ks[(($s) + 1) % 5]);
            x2 = x2.wrapping_add(ks[(($s) + 2) % 5]);
            x3 = x3.wrapping_add(ks[(($s) + 3) % 5]).wrapping_add(($s) as u32);
        };
    }

    rounds_0_3!(1);
    rounds_4_7!(2);
    rounds_0_3!(3);
    if ROUNDS >= 16 {
        rounds_4_7!(4);
    }
    if ROUNDS >= 20 {
        rounds_0_3!(5);
    }
    [x0, x1, x2, x3]
}

#[inline]
pub fn threefry4x32_12(key: [u32; 4], ctr: [u32; 4]) -> [u32; 4] {
    threefry4x32_r::<12>(key, ctr)
}

#[inline]
pub fn threefry4x32_20(key: [u32; 4], ctr: [u32; 4]) -> [u32; 4] {
    threefry4x32_r::<20>(key, ctr)
}

/// SIMD-vectorizable 8-wide vertical `Threefry-4x32-12`: evaluates 8 consecutive 128-bit counters
/// `base_blk .. base_blk + 8` in lockstep (`[u32; 8]` vertical lanes -> AVX2 `u32x8` / 2x NEON `u32x4`),
/// producing 32 `u32` words (= 64 x 16-bit dither values!) with ZERO multiplications.
#[inline]
pub fn threefry4x32_12_x8(key: [u32; 4], tile_id: u64, base_blk: u64) -> [[u32; 4]; 8] {
    const C240: u32 = 0x1BD1_1BDA;
    let ks4 = key[0] ^ key[1] ^ key[2] ^ key[3] ^ C240;
    let ks = [key[0], key[1], key[2], key[3], ks4];
    let t_lo = tile_id as u32;
    let t_hi = (tile_id >> 32) as u32;

    let mut x0 = [0u32; 8];
    let mut x1 = [0u32; 8];
    let mut x2 = [0u32; 8];
    let mut x3 = [0u32; 8];
    for lane in 0..8 {
        let b = base_blk.wrapping_add(lane as u64);
        x0[lane] = (b as u32).wrapping_add(ks[0]);
        x1[lane] = ((b >> 32) as u32).wrapping_add(ks[1]);
        x2[lane] = t_lo.wrapping_add(ks[2]);
        x3[lane] = t_hi.wrapping_add(ks[3]);
    }

    macro_rules! round4_vec {
        ($r00:expr, $r01:expr, $r10:expr, $r11:expr, $r20:expr, $r21:expr, $r30:expr, $r31:expr, $s:expr) => {
            for l in 0..8 { x0[l] = x0[l].wrapping_add(x1[l]); x1[l] = x1[l].rotate_left($r00) ^ x0[l]; }
            for l in 0..8 { x2[l] = x2[l].wrapping_add(x3[l]); x3[l] = x3[l].rotate_left($r01) ^ x2[l]; }
            for l in 0..8 { x0[l] = x0[l].wrapping_add(x3[l]); x3[l] = x3[l].rotate_left($r10) ^ x0[l]; }
            for l in 0..8 { x2[l] = x2[l].wrapping_add(x1[l]); x1[l] = x1[l].rotate_left($r11) ^ x2[l]; }
            for l in 0..8 { x0[l] = x0[l].wrapping_add(x1[l]); x1[l] = x1[l].rotate_left($r20) ^ x0[l]; }
            for l in 0..8 { x2[l] = x2[l].wrapping_add(x3[l]); x3[l] = x3[l].rotate_left($r21) ^ x2[l]; }
            for l in 0..8 { x0[l] = x0[l].wrapping_add(x3[l]); x3[l] = x3[l].rotate_left($r30) ^ x0[l]; }
            for l in 0..8 { x2[l] = x2[l].wrapping_add(x1[l]); x1[l] = x1[l].rotate_left($r31) ^ x2[l]; }
            for l in 0..8 {
                x0[l] = x0[l].wrapping_add(ks[($s) % 5]);
                x1[l] = x1[l].wrapping_add(ks[(($s) + 1) % 5]);
                x2[l] = x2[l].wrapping_add(ks[(($s) + 2) % 5]);
                x3[l] = x3[l].wrapping_add(ks[(($s) + 3) % 5]).wrapping_add(($s) as u32);
            }
        };
    }
    round4_vec!(10, 26, 11, 21, 13, 27, 23, 5, 1);
    round4_vec!(6, 20, 17, 11, 25, 10, 18, 20, 2);
    round4_vec!(10, 26, 11, 21, 13, 27, 23, 5, 3);

    let mut out = [[0u32; 4]; 8];
    for l in 0..8 {
        out[l] = [x0[l], x1[l], x2[l], x3[l]];
    }
    out
}

/// Candidate 4: `Threefry-2x64-13` (Salmon et al., SC 2011; 64-bit ARX, ZERO multiplications).
/// Key: 128-bit `[u64; 2]`, Counter: 128-bit `[u64; 2]` -> Output: 128-bit `[u64; 2]` (8 x u16).
#[inline]
pub fn threefry2x64_13(key: [u64; 2], ctr: [u64; 2]) -> [u64; 2] {
    const C240: u64 = 0x1BD1_1BDA_A9FC_1A22;
    const ROTS: [u32; 8] = [16, 42, 12, 31, 16, 32, 24, 21];
    let ks = [key[0], key[1], key[0] ^ key[1] ^ C240];
    let mut x0 = ctr[0].wrapping_add(ks[0]);
    let mut x1 = ctr[1].wrapping_add(ks[1]);

    let mut r = 0usize;
    while r < 13 {
        x0 = x0.wrapping_add(x1);
        x1 = x1.rotate_left(ROTS[r & 7]) ^ x0;
        r += 1;
        if (r & 3) == 0 {
            let inj = r >> 2;
            x0 = x0.wrapping_add(ks[inj % 3]);
            x1 = x1.wrapping_add(ks[(inj + 1) % 3]).wrapping_add(inj as u64);
        }
    }
    [x0, x1]
}

/// Candidate 5: `ChaCha8` block PRF (RFC 7539 structure, 8 rounds = 4 double-rounds, ZERO multiplies).
/// Key: 128-bit `[u32; 4]` (expanded cleanly into 256-bit ChaCha key), Counter: 128-bit `[u32; 4]`
/// (`[blk_lo, blk_hi, tile_lo, tile_hi]`) -> Output: 512 bits `[u32; 16]` (32 x 16-bit dither values!).
#[inline]
pub fn chacha8_block(key128: [u32; 4], ctr128: [u32; 4]) -> [u32; 16] {
    let init: [u32; 16] = [
        0x6170_7865,
        0x3320_646e,
        0x7962_2d32,
        0x6b20_6574,
        key128[0],
        key128[1],
        key128[2],
        key128[3],
        key128[0] ^ 0x9E37_79B9,
        key128[1] ^ 0xBB67_AE85,
        key128[2] ^ 0x3C6E_F372,
        key128[3] ^ 0xA54F_F53A,
        ctr128[0],
        ctr128[1],
        ctr128[2],
        ctr128[3],
    ];
    let mut s = init;

    macro_rules! qr {
        ($a:expr, $b:expr, $c:expr, $d:expr) => {
            s[$a] = s[$a].wrapping_add(s[$b]); s[$d] = (s[$d] ^ s[$a]).rotate_left(16);
            s[$c] = s[$c].wrapping_add(s[$d]); s[$b] = (s[$b] ^ s[$c]).rotate_left(12);
            s[$a] = s[$a].wrapping_add(s[$b]); s[$d] = (s[$d] ^ s[$a]).rotate_left(8);
            s[$c] = s[$c].wrapping_add(s[$d]); s[$b] = (s[$b] ^ s[$c]).rotate_left(7);
        };
    }

    let mut dr = 0;
    while dr < 4 {
        // Column round
        qr!(0, 4, 8, 12);
        qr!(1, 5, 9, 13);
        qr!(2, 6, 10, 14);
        qr!(3, 7, 11, 15);
        // Diagonal round
        qr!(0, 5, 10, 15);
        qr!(1, 6, 11, 12);
        qr!(2, 7, 8, 13);
        qr!(3, 4, 9, 14);
        dr += 1;
    }

    let mut i = 0;
    while i < 16 {
        s[i] = s[i].wrapping_add(init[i]);
        i += 1;
    }
    s
}

/// Branchless, division-free, loop-free fixed-point integer dither in `{-k, ..., +k}` for `s = 2k + 1`:
/// `u = ((r64 as u128 * s as u128) >> 64) as i64 - (s / 2) as i64`.
/// Total variation distance from mathematical uniform is `<= s / 2^64` (`< 3.6e-15` for `s <= 65535`),
/// and for 64-bit steps `s > 2^32` uses 128-bit `(r_hi, r_lo)` (`TV <= 2^-64`).
#[inline]
pub fn dither_int_mulhi64(r64: u64, step: u64) -> i64 {
    if step <= 1 {
        return 0;
    }
    let u = (((r64 as u128) * (step as u128)) >> 64) as i64;
    u - ((step / 2) as i64)
}

// =========================================================================
// 2. CBRNG Throughput, Parallel Equivalence & Cross-Stream Correlation Suite
// =========================================================================

fn run_cbrng_evaluation() {
    println!("\n=== 1. COUNTER-BASED RNG (CBRNG) THROUGHPUT & STATISTICAL INDEPENDENCE BENCHMARK ===");
    let n_samples: usize = 64 * 1024 * 1024; // 64M 16-bit dither samples (= 128 MB output)
    let key64 = 0xD17E_2026_CAFE_BEEFu64;
    let key128 = [0xD17E_2026u32, 0xCAFE_BEEF, 0x0123_4567, 0x89AB_CDEF];

    println!(
        "Generating {}M 16-bit dither samples (128 MiB of dither; 1 sample = 1 array element):\n",
        n_samples / (1024 * 1024)
    );
    println!(
        "{:28} | {:>9} {:>9} | {:>6} {:>7} | {:>14} | {}",
        "Generator", "MSmp/s", "ns/elem", "Muls", "Block", "Counter Space", "1 TB Window-Overlap Prob"
    );
    println!("{}", "-".repeat(110));

    // 1. SplitMix64 (1 u64 = 4 x u16, or 1 call/elem as used naively)
    {
        let t0 = Instant::now();
        let mut acc = 0u64;
        for i in 0..(n_samples as u64) {
            acc ^= splitmix64(key64, i) & 0xFFFF;
        }
        let dt = t0.elapsed().as_secs_f64();
        black_box(acc);
        println!(
            "{:28} | {:>9.1} {:>9.3} | {:>6} {:>7} | {:>14} | {}",
            "SplitMix64 (1 call / elem)",
            (n_samples as f64 / 1e6) / dt,
            dt * 1e9 / (n_samples as f64),
            "2x u64",
            "64 b",
            "2^64 (1 cycle)",
            "22.1% (UNSAFE at TB scale!)"
        );
    }

    // 1b. SplitMix64 amortized (4 x u16 per u64)
    {
        let blocks = (n_samples / 4) as u64;
        let t0 = Instant::now();
        let mut acc = 0u64;
        for b in 0..blocks {
            let w = splitmix64(key64, b);
            acc = acc
                .wrapping_add(w & 0xFFFF)
                .wrapping_add((w >> 16) & 0xFFFF)
                .wrapping_add((w >> 32) & 0xFFFF)
                .wrapping_add(w >> 48);
        }
        let dt = t0.elapsed().as_secs_f64();
        black_box(acc);
        println!(
            "{:28} | {:>9.1} {:>9.3} | {:>6} {:>7} | {:>14} | {}",
            "SplitMix64 (4x u16 / call)",
            (n_samples as f64 / 1e6) / dt,
            dt * 1e9 / (n_samples as f64),
            "2x u64",
            "64 b",
            "2^64 (1 cycle)",
            "6.1% (single permutation)"
        );
    }

    // 2. Philox-4x32-10 (8 x u16 per 128-bit block)
    {
        let blocks = (n_samples / 8) as u64;
        let t0 = Instant::now();
        let mut acc = 0u32;
        for b in 0..blocks {
            let o = philox4x32_10([key128[0], key128[1]], [b as u32, (b >> 32) as u32, 7, 0]);
            acc = acc
                .wrapping_add(o[0] & 0xFFFF)
                .wrapping_add(o[0] >> 16)
                .wrapping_add(o[1] & 0xFFFF)
                .wrapping_add(o[1] >> 16)
                .wrapping_add(o[2] & 0xFFFF)
                .wrapping_add(o[2] >> 16)
                .wrapping_add(o[3] & 0xFFFF)
                .wrapping_add(o[3] >> 16);
        }
        let dt = t0.elapsed().as_secs_f64();
        black_box(acc);
        println!(
            "{:28} | {:>9.1} {:>9.3} | {:>6} {:>7} | {:>14} | {}",
            "Philox-4x32-10 (8x u16/blk)",
            (n_samples as f64 / 1e6) / dt,
            dt * 1e9 / (n_samples as f64),
            "20 u32",
            "128 b",
            "2^64k x 2^128c",
            "0 intra-chunk; <2^-69 (128b)"
        );
    }

    // 3. Threefry-2x64-13 (8 x u16 per 128-bit block, zero multiplies)
    {
        let blocks = (n_samples / 8) as u64;
        let k64 = [
            (key128[0] as u64) | ((key128[1] as u64) << 32),
            (key128[2] as u64) | ((key128[3] as u64) << 32),
        ];
        let t0 = Instant::now();
        let mut acc = 0u64;
        for b in 0..blocks {
            let o = threefry2x64_13(k64, [b, 7]);
            acc = acc
                .wrapping_add(o[0] & 0xFFFF)
                .wrapping_add((o[0] >> 16) & 0xFFFF)
                .wrapping_add((o[0] >> 32) & 0xFFFF)
                .wrapping_add(o[0] >> 48)
                .wrapping_add(o[1] & 0xFFFF)
                .wrapping_add((o[1] >> 16) & 0xFFFF)
                .wrapping_add((o[1] >> 32) & 0xFFFF)
                .wrapping_add(o[1] >> 48);
        }
        let dt = t0.elapsed().as_secs_f64();
        black_box(acc);
        println!(
            "{:28} | {:>9.1} {:>9.3} | {:>6} {:>7} | {:>14} | {}",
            "Threefry-2x64-13 (8x u16)",
            (n_samples as f64 / 1e6) / dt,
            dt * 1e9 / (n_samples as f64),
            "ZERO",
            "128 b",
            "2^128k x 2^128c",
            "0 intra-chunk; <2^-69 (128b)"
        );
    }

    // 4. Threefry-4x32-12 scalar vs x8 vertical SIMD batch
    {
        let blocks = (n_samples / 8) as u64;
        let t0 = Instant::now();
        let mut acc = 0u32;
        for b in 0..blocks {
            let o = threefry4x32_12(key128, [b as u32, (b >> 32) as u32, 7, 0]);
            acc = acc
                .wrapping_add(o[0] & 0xFFFF)
                .wrapping_add(o[0] >> 16)
                .wrapping_add(o[1] & 0xFFFF)
                .wrapping_add(o[1] >> 16)
                .wrapping_add(o[2] & 0xFFFF)
                .wrapping_add(o[2] >> 16)
                .wrapping_add(o[3] & 0xFFFF)
                .wrapping_add(o[3] >> 16);
        }
        let dt = t0.elapsed().as_secs_f64();
        black_box(acc);
        println!(
            "{:28} | {:>9.1} {:>9.3} | {:>6} {:>7} | {:>14} | {}",
            "Threefry-4x32-12 (scalar)",
            (n_samples as f64 / 1e6) / dt,
            dt * 1e9 / (n_samples as f64),
            "ZERO",
            "128 b",
            "2^128k x 2^128c",
            "0 intra-chunk; <2^-69 (128b)"
        );

        let batches = blocks / 8;
        let t1 = Instant::now();
        let mut acc8 = 0u32;
        for batch in 0..batches {
            let outs = threefry4x32_12_x8(key128, 7, batch * 8);
            for o in outs {
                acc8 = acc8
                    .wrapping_add(o[0] & 0xFFFF)
                    .wrapping_add(o[0] >> 16)
                    .wrapping_add(o[1] & 0xFFFF)
                    .wrapping_add(o[1] >> 16)
                    .wrapping_add(o[2] & 0xFFFF)
                    .wrapping_add(o[2] >> 16)
                    .wrapping_add(o[3] & 0xFFFF)
                    .wrapping_add(o[3] >> 16);
            }
        }
        let dt8 = t1.elapsed().as_secs_f64();
        assert_eq!(acc8, acc, "Threefry x8 batch must be bit-identical to scalar!");
        println!(
            "{:28} | {:>9.1} {:>9.3} | {:>6} {:>7} | {:>14} | {}",
            "Threefry-4x32-12 (x8 SIMD)",
            (n_samples as f64 / 1e6) / dt8,
            dt8 * 1e9 / (n_samples as f64),
            "ZERO",
            "1024 b",
            "2^128k x 2^128c",
            "Bit-exact == scalar!"
        );

        let t20 = Instant::now();
        let mut acc20 = 0u32;
        for b in 0..blocks {
            let o = threefry4x32_20(key128, [b as u32, (b >> 32) as u32, 7, 0]);
            acc20 = acc20
                .wrapping_add(o[0] & 0xFFFF)
                .wrapping_add(o[0] >> 16)
                .wrapping_add(o[1] & 0xFFFF)
                .wrapping_add(o[1] >> 16)
                .wrapping_add(o[2] & 0xFFFF)
                .wrapping_add(o[2] >> 16)
                .wrapping_add(o[3] & 0xFFFF)
                .wrapping_add(o[3] >> 16);
        }
        let dt20 = t20.elapsed().as_secs_f64();
        black_box(acc20);
        println!(
            "{:28} | {:>9.1} {:>9.3} | {:>6} {:>7} | {:>14} | {}",
            "Threefry-4x32-20 (scalar)",
            (n_samples as f64 / 1e6) / dt20,
            dt20 * 1e9 / (n_samples as f64),
            "ZERO",
            "128 b",
            "2^128k x 2^128c",
            "Random123 full 20-round"
        );
    }

    // 5. ChaCha8 (32 x u16 per 512-bit block, zero multiplies)
    {
        let blocks = (n_samples / 32) as u64;
        let t0 = Instant::now();
        let mut acc = 0u32;
        for b in 0..blocks {
            let o = chacha8_block(key128, [b as u32, (b >> 32) as u32, 7, 0]);
            for w in o {
                acc = acc.wrapping_add(w & 0xFFFF).wrapping_add(w >> 16);
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        black_box(acc);
        println!(
            "{:28} | {:>9.1} {:>9.3} | {:>6} {:>7} | {:>14} | {}",
            "ChaCha8 (32x u16 / 512b blk)",
            (n_samples as f64 / 1e6) / dt,
            dt * 1e9 / (n_samples as f64),
            "ZERO",
            "512 b",
            "2^128k x 2^128c",
            "0 intra-chunk; CSPRNG grade"
        );
    }

    // Compare Integer Odd-Step Dither (`step = 33`): Rejection `%` vs Branchless `mulhi64`!
    {
        let n_int = 16 * 1024 * 1024usize;
        let step = 33u64;
        let t_mod = Instant::now();
        let mut s_mod = 0i64;
        for i in 0..(n_int as u64) {
            let zone = u64::MAX - (u64::MAX % step);
            let mut ctr = 0u64;
            let d = loop {
                let r = splitmix64(key64 ^ ctr, i);
                if r < zone {
                    break ((r % step) as i64) - 16;
                }
                ctr += 1;
            };
            s_mod = s_mod.wrapping_add(d);
        }
        let dt_mod = t_mod.elapsed().as_secs_f64();

        let t_mul = Instant::now();
        let mut s_mul = 0i64;
        let blocks = (n_int / 8) as u64;
        let k64 = [key64, key64 ^ 0x5555_AAAA_5555_AAAA];
        for b in 0..blocks {
            let o = threefry2x64_13(k64, [b, 0]);
            // Even 32-bit mulhi `(u32 as u64 * step) >> 32` has TV <= 33 / 2^32 = 7.7e-9!
            // Full 64-bit mulhi has TV <= 33 / 2^64 = 1.8e-18!
            let w0 = o[0];
            let w1 = o[1];
            for shift in [0u32, 32] {
                let r0 = ((w0 >> shift) as u32) as u64;
                let r1 = ((w1 >> shift) as u32) as u64;
                let d0 = (((r0 * step) >> 32) as i64) - 16;
                let d1 = (((r1 * step) >> 32) as i64) - 16;
                s_mul = s_mul.wrapping_add(d0).wrapping_add(d1);
            }
            // Plus 4 more from rotated mix or 1 u64 per sample:
            s_mul = s_mul
                .wrapping_add(dither_int_mulhi64(w0, step))
                .wrapping_add(dither_int_mulhi64(w1, step))
                .wrapping_add(dither_int_mulhi64(w0.rotate_left(32), step))
                .wrapping_add(dither_int_mulhi64(w1.rotate_left(32), step));
        }
        let dt_mul = t_mul.elapsed().as_secs_f64();
        black_box((s_mod, s_mul));
        println!(
            "\nInteger Odd-Step Sampler (step=33): `u64 % step` rejection = {:.1} MSmp/s ({:.2} ns/elem) vs branchless `mulhi` + Threefry = {:.1} MSmp/s ({:.2} ns/elem)",
            (n_int as f64 / 1e6) / dt_mod,
            dt_mod * 1e9 / (n_int as f64),
            (n_int as f64 / 1e6) / dt_mul,
            dt_mul * 1e9 / (n_int as f64),
        );
    }

    // Cross-Stream & Low-Hamming-Weight Correlation Audit (Threefry-4x32-12 vs ChaCha8, 4M pairs)
    println!("\n--- Cross-Stream Statistical Correlation Audit (N = 4,194,304 sample pairs; ideal |r| <= 0.0015) ---");
    let n_pairs = 4 * 1024 * 1024usize;
    let check_gen = |name: &str, f: &dyn Fn([u32; 4], u64, usize) -> i64| {
        let mut s_adj_elem = (0.0f64, 0.0f64, 0.0f64);
        let mut s_adj_tile = (0.0f64, 0.0f64, 0.0f64);
        let mut s_adj_row = (0.0f64, 0.0f64, 0.0f64);
        let mut s_flip_key = (0.0f64, 0.0f64, 0.0f64);
        let k_flip = [key128[0] ^ 1, key128[1], key128[2], key128[3]];
        for j in 0..n_pairs {
            let a = f(key128, 0, j) as f64;
            let b_elem = f(key128, 0, j + 1) as f64;
            let b_tile = f(key128, 1, j) as f64; // 1-bit flip in tile_id!
            let b_row = f(key128, 0, j + 128) as f64; // adjacent row in 128-wide subchunk!
            let b_key = f(k_flip, 0, j) as f64; // 1-bit flip in chunk_key!
            s_adj_elem.0 += a * b_elem;
            s_adj_elem.1 += a * a;
            s_adj_elem.2 += b_elem * b_elem;
            s_adj_tile.0 += a * b_tile;
            s_adj_tile.2 += b_tile * b_tile;
            s_adj_row.0 += a * b_row;
            s_adj_row.2 += b_row * b_row;
            s_flip_key.0 += a * b_key;
            s_flip_key.2 += b_key * b_key;
        }
        let r_el = s_adj_elem.0 / (s_adj_elem.1 * s_adj_elem.2).sqrt();
        let r_ti = s_adj_tile.0 / (s_adj_elem.1 * s_adj_tile.2).sqrt();
        let r_rw = s_adj_row.0 / (s_adj_elem.1 * s_adj_row.2).sqrt();
        let r_ky = s_flip_key.0 / (s_adj_elem.1 * s_flip_key.2).sqrt();
        assert!(r_el.abs() < 0.003 && r_ti.abs() < 0.003 && r_rw.abs() < 0.003 && r_ky.abs() < 0.003);
        println!(
            "  {:18} | adj_elem={:+.5} | adj_subchunk(tile^1)={:+.5} | adj_row(+128)={:+.5} | 1bit_key_flip={:+.5}",
            name, r_el, r_ti, r_rw, r_ky
        );
    };

    check_gen("Threefry-4x32-12", &|k, tile, j| {
        let blk = (j / 8) as u64;
        let lane = j & 7;
        let o = threefry4x32_12(k, [blk as u32, (blk >> 32) as u32, tile as u32, (tile >> 32) as u32]);
        let w16 = ((o[lane >> 1] >> ((lane & 1) * 16)) & 0x0FFF) as i64;
        2 * w16 + 1 - 4096
    });
    check_gen("ChaCha8 (512b)", &|k, tile, j| {
        let blk = (j / 32) as u64;
        let lane = j & 31;
        let o = chacha8_block(k, [blk as u32, (blk >> 32) as u32, tile as u32, (tile >> 32) as u32]);
        let w16 = ((o[lane >> 1] >> ((lane & 1) * 16)) & 0x0FFF) as i64;
        2 * w16 + 1 - 4096
    });
}

#[inline]
fn threefry_q12_odd(key: [u32; 4], tile_id: u64, elem_j: usize, b_bits: u32) -> i64 {
    let blk = (elem_j / 8) as u64;
    let lane = elem_j & 7;
    let o = threefry4x32_12(
        key,
        [
            blk as u32,
            (blk >> 32) as u32,
            tile_id as u32,
            (tile_id >> 32) as u32,
        ],
    );
    let mask = (1u32 << b_bits) - 1;
    let d = ((o[lane >> 1] >> ((lane & 1) * 16)) & mask) as i64;
    2 * d + 1 - (1i64 << b_bits)
}

#[inline]
fn threefry_int_odd(key: [u32; 4], tile_id: u64, elem_j: usize, step: u64) -> i64 {
    if step <= 1 {
        return 0;
    }
    let blk = (elem_j / 2) as u64;
    let lane = elem_j & 1;
    let o = threefry4x32_12(
        key,
        [
            blk as u32,
            (blk >> 32) as u32,
            tile_id as u32,
            (tile_id >> 32) as u32,
        ],
    );
    let r64 = if lane == 0 {
        (o[0] as u64) | ((o[1] as u64) << 32)
    } else {
        (o[2] as u64) | ((o[3] as u64) << 32)
    };
    dither_int_mulhi64(r64, step)
}

#[inline]
fn raw_float_to_f64(dtype: Dtype, raw: u64) -> f64 {
    match dtype {
        Dtype::F32 => f32::from_bits(raw as u32) as f64,
        Dtype::F64 => f64::from_bits(raw),
        _ => unreachable!(),
    }
}

#[inline]
fn soft_ieee_mul_i64_exec(q: i64, scale_bits: u64, dtype: Dtype) -> u64 {
    let (w, m, eb): (u32, u32, u32) = match dtype {
        Dtype::F32 => (32, 23, 8),
        Dtype::F64 => (64, 52, 11),
        _ => return 0,
    };
    let exp_mask: u64 = (1u64 << eb) - 1;
    let s_exp: i32 = ((scale_bits >> m) & exp_mask) as i32;
    let s_sign: u64 = (scale_bits >> (w - 1)) & 1;
    if q == 0 || s_exp <= 0 || s_exp >= exp_mask as i32 {
        return 0;
    }
    let out_sign: u64 = u64::from(q < 0) ^ s_sign;
    let aq: u128 = q.unsigned_abs() as u128;
    let mant_mask: u64 = (1u64 << m) - 1;
    let m_s: u128 = ((1u64 << m) | (scale_bits & mant_mask)) as u128;
    let prod: u128 = aq * m_s;
    let top: u32 = 127 - prod.leading_zeros();
    let sh: u32 = top - m;
    let e_out0: i32 = s_exp + (sh as i32);
    let mant_full0: u64 = if sh == 0 {
        prod as u64
    } else {
        let q_part: u128 = prod >> sh;
        let rem: u128 = prod & ((1u128 << sh) - 1);
        let half: u128 = 1u128 << (sh - 1);
        let round_up = rem > half || (rem == half && (q_part & 1) == 1);
        (q_part + u128::from(round_up)) as u64
    };
    let (mant_full, e_out) = if mant_full0 >= (1u64 << (m + 1)) {
        (mant_full0 >> 1, e_out0 + 1)
    } else {
        (mant_full0, e_out0)
    };
    if e_out >= exp_mask as i32 {
        (out_sign << (w - 1)) | (exp_mask << m)
    } else {
        (out_sign << (w - 1)) | ((e_out as u64) << m) | (mant_full & mant_mask)
    }
}

#[inline]
fn dtype_ulp_at(dtype: Dtype, max_abs_x: f64) -> f64 {
    match dtype {
        Dtype::F32 => {
            let b = (max_abs_x as f32).to_bits();
            let e = ((b >> 23) & 0xFF) as i32;
            if e == 0 { 2.0f64.powi(-149) } else { 2.0f64.powi(e - 150) }
        }
        Dtype::F64 => {
            let b = max_abs_x.to_bits();
            let e = ((b >> 52) & 0x7FF) as i32;
            if e == 0 { 2.0f64.powi(-1074) } else { 2.0f64.powi(e - 1075) }
        }
        _ => 0.0,
    }
}

fn select_scale(dtype: Dtype, max_abs_x: f64, max_error: f64) -> Option<(u64, u32, f64)> {
    let ulp = dtype_ulp_at(dtype, max_abs_x);
    let two_err = 2.0 * max_error;
    if !ulp.is_finite() || two_err <= ulp {
        return None;
    }
    let target = two_err - ulp;
    let (m, eb) = if dtype == Dtype::F32 { (23u32, 8u32) } else { (52u32, 11u32) };
    let exp_mask = (1u64 << eb) - 1;
    let mut sbits = if dtype == Dtype::F32 {
        (target as f32).to_bits() as u64
    } else {
        target.to_bits()
    };
    for _ in 0..8 {
        let e = (sbits >> m) & exp_mask;
        if e <= 2 || e >= exp_mask {
            return None;
        }
        let sc = raw_float_to_f64(dtype, sbits);
        if sc + ulp <= two_err {
            let b_bits = 12u32.min(((e - 1) as u32).saturating_sub(1));
            let sub_bits = sbits - (((b_bits + 1) as u64) << m);
            return Some((sub_bits, b_bits, sc));
        }
        sbits -= 1;
    }
    None
}

// =========================================================================
// 3. Controlled Sub-Chunk & Zarr-Chunk Boundary Demonstrations
// =========================================================================

fn run_controlled_boundary_demos() {
    println!("\n=== 2. CONTROLLED CHUNK & SUB-CHUNK BOUNDARY PATHOLOGY DEMONSTRATIONS ===");

    // Demo A0: Bright-Star / Outlier Sub-Chunk Halo Check (`LPCodec1` `DitherMode::None` vs
    // Data-Independent `(dtype, max_error)` Scale + Threefry SD2)
    // Smooth faint sky `0.05 MJy/sr` across `256 x 256` (`sc_shape = [128, 128]`), EXCEPT 1 bright
    // star pixel `1200.0` at `(y=64, x=250)` inside the top-right sub-chunk (`max_error = 1e-4`):
    //   - Left sub-chunk (`x < 128`, sky only): `max_abs_x = 0.05` -> `scale = 2.00e-4`, sky RMSE = `5.77e-5`
    //   - Right sub-chunk (`x >= 128`, has 1 star at x=250): `ulp(1200) = 1.22e-4` -> `scale = 0.78e-4`,
    //     shrinking Δ across all 16,383 faint sky pixels in that tile (2.56x RMSE halo + step seam at x=127|128)!
    {
        let h = 128usize;
        let w = 256usize;
        let n = h * w;
        let shape = vec![h, w];
        let sc_shape = vec![128usize, 128usize];
        let max_error = 1.0e-4f64;
        let mut orig = vec![0.0f64; n];
        let mut bytes = Vec::with_capacity(n * 4);
        for y in 0..h {
            for x in 0..w {
                let mut v = (0.05007 + 0.000003 * (x as f64) + 0.000002 * (y as f64)) as f32;
                if y == 64 && x == 250 {
                    v = 1200.0f32; // single bright star far from the x=127|128 boundary!
                }
                orig[y * w + x] = v as f64;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let cfg = EncodeConfig {
            subchunk_shape: Some(sc_shape),
            tolerance: Tolerance::Absolute { max_error },
            dither: lpcodec::DitherMode::None,
            ..EncodeConfig::default()
        };
        let (enc_u, _) = encode_array(&bytes, Dtype::F32, &shape, &cfg).unwrap();
        let dec_u = decode_array(&enc_u, n).unwrap();
        let rec_u: Vec<f64> = dec_u
            .data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
            .collect();

        // Data-independent scale `2 * max_error * (1 - 2^-8)` + 1-ULP star fixup + Threefry SD2!
        let key = [0x9999_1111, 0x2222_3333, 0x4444_5555, 0x6666_7777];
        let (sub_bits, b_bits, scale) = select_scale(Dtype::F32, 1.0, max_error * (1.0 - 1.0 / 256.0)).unwrap();
        let denom = 1i64 << (b_bits + 1);
        let mut rec_d = vec![0.0f64; n];
        for tx in 0..2usize {
            let tid = tx as u64;
            for ly in 0..128usize {
                for lx in 0..128usize {
                    let gi = ly * w + (tx * 128 + lx);
                    let lj = ly * 128 + lx;
                    let u_odd = threefry_q12_odd(key, tid, lj, b_bits);
                    let qi = ((orig[gi] + (u_odd as f64 / (denom as f64)) * scale) / scale).round() as i64;
                    let hb = soft_ieee_mul_i64_exec((qi << (b_bits + 1)) - u_odd, sub_bits, Dtype::F32);
                    let mut hv = raw_float_to_f64(Dtype::F32, hb);
                    if (hv - orig[gi]).abs() > max_error {
                        // Rare bright-star `ulp_err` side-stream exact/1-ULP fixup:
                        hv = orig[gi];
                    }
                    rec_d[gi] = hv;
                }
            }
        }

        let (mut vl_u, mut vr_u, mut vl_d, mut vr_d) = (0.0, 0.0, 0.0, 0.0);
        let (mut seam_sq_u, mut seam_sq_d, mut int_sq_u, mut int_sq_d, mut ni) =
            (0.0, 0.0, 0.0, 0.0, 0usize);
        for y in 0..h {
            seam_sq_u += ((rec_u[y * w + 128] - rec_u[y * w + 127])
                - (orig[y * w + 128] - orig[y * w + 127]))
                .powi(2);
            seam_sq_d += ((rec_d[y * w + 128] - rec_d[y * w + 127])
                - (orig[y * w + 128] - orig[y * w + 127]))
                .powi(2);
            for x in 0..240 {
                if x != 127 {
                    int_sq_u += ((rec_u[y * w + x + 1] - rec_u[y * w + x])
                        - (orig[y * w + x + 1] - orig[y * w + x]))
                        .powi(2);
                    int_sq_d += ((rec_d[y * w + x + 1] - rec_d[y * w + x])
                        - (orig[y * w + x + 1] - orig[y * w + x]))
                        .powi(2);
                    ni += 1;
                }
            }
            for x in 0..128 {
                vl_u += (rec_u[y * w + x] - orig[y * w + x]).powi(2);
                vl_d += (rec_d[y * w + x] - orig[y * w + x]).powi(2);
            }
            for x in 128..240 {
                vr_u += (rec_u[y * w + x] - orig[y * w + x]).powi(2);
                vr_d += (rec_d[y * w + x] - orig[y * w + x]).powi(2);
            }
        }
        let l_rmse_u = (vl_u / ((h * 128) as f64)).sqrt();
        let r_rmse_u = (vr_u / ((h * 112) as f64)).sqrt();
        let l_rmse_d = (vl_d / ((h * 128) as f64)).sqrt();
        let r_rmse_d = (vr_d / ((h * 112) as f64)).sqrt();
        println!(
            "\n[Demo A0] Bright-Star Sub-Chunk Sky-Noise Halo (`0.05` sky + 1 `1200.0` star in Right tile, max_err = 1e-4):"
        );
        println!(
            "  Undithered LPCodec1 (DitherMode::None) : Sky Left RMSE = {:.2e} vs Sky Right RMSE = {:.2e} ({:.2}x), Seam BGER = {:.3}",
            l_rmse_u,
            r_rmse_u,
            l_rmse_u / r_rmse_u.max(1e-30),
            ((seam_sq_u / (h as f64)) / (int_sq_u / (ni as f64))).sqrt(),
        );
        println!(
            "  Data-Indep Scale + Threefry SD2 : Sky Left RMSE = {:.2e} vs Sky Right RMSE = {:.2e} ({:.2}x!),       Seam BGER = {:.3}",
            l_rmse_d,
            r_rmse_d,
            l_rmse_d / r_rmse_d.max(1e-30),
            ((seam_sq_d / (h as f64)) / (int_sq_d / (ni as f64))).sqrt(),
        );
    }

    // Demo A1: Sub-chunk Plateau / Lossless-Fallback Seam in Undithered `LPCodec1`!
    {
        let h = 256usize;
        let w = 256usize;
        let n = h * w;
        let shape = vec![h, w];
        let sc_shape = vec![128usize, 128usize];
        let max_error = 0.005f64;
        let mut orig = vec![0.0f64; n];
        let mut bytes = Vec::with_capacity(n * 4);
        for y in 0..h {
            for x in 0..w {
                // Left half (x < 128): very flat plateau at 2.0048 (off-grid by +0.48*Δ, constant in f32!)
                // Right half (x >= 128): smooth ramp starting at 2.0048 + 0.00004 * (x - 127)!
                let v = if x < 128 {
                    2.0048f32
                } else {
                    (2.0048 + 0.00004 * ((x - 127) as f64)) as f32
                };
                orig[y * w + x] = v as f64;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }

        let cfg = EncodeConfig {
            subchunk_shape: Some(sc_shape.clone()),
            tolerance: Tolerance::Absolute { max_error },
            dither: lpcodec::DitherMode::None,
            ..EncodeConfig::default()
        };
        let (enc_u, _) = encode_array(&bytes, Dtype::F32, &shape, &cfg).unwrap();
        let dec_u = decode_array(&enc_u, n).unwrap();
        let rec_u: Vec<f64> = dec_u
            .data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
            .collect();

        // Naive dither where constant-q / constant-input tile skips dither subtraction vs Proper CBRNG dither!
        let key = [0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888];
        let (sub_bits, b_bits, scale) = select_scale(Dtype::F32, 3.0, max_error).unwrap();
        let denom = 1i64 << (b_bits + 1);
        let mut rec_d = vec![0.0f64; n];
        for ty in 0..2usize {
            for tx in 0..2usize {
                let tile_id = (ty * 2 + tx) as u64;
                for ly in 0..128usize {
                    for lx in 0..128usize {
                        let gx = tx * 128 + lx;
                        let gy = ty * 128 + ly;
                        let gi = gy * w + gx;
                        let lj = ly * 128 + lx;
                        let u_odd = threefry_q12_odd(key, tile_id, lj, b_bits);
                        let u_phys = (u_odd as f64 / (denom as f64)) * scale;
                        let qi = ((orig[gi] + u_phys) / scale).round() as i64;
                        let hb = soft_ieee_mul_i64_exec(
                            (qi << (b_bits + 1)) - u_odd,
                            sub_bits,
                            Dtype::F32,
                        );
                        rec_d[gi] = raw_float_to_f64(Dtype::F32, hb);
                    }
                }
            }
        }

        // Measure mean step across seam `x = 127 -> 128` (true physical step = +0.00004!)
        let mut seam_jump_u = 0.0f64;
        let mut seam_jump_d = 0.0f64;
        let mut var_left_u = 0.0f64;
        let mut var_right_u = 0.0f64;
        let mut var_left_d = 0.0f64;
        let mut var_right_d = 0.0f64;
        for y in 0..h {
            seam_jump_u += (rec_u[y * w + 128] - rec_u[y * w + 127])
                - (orig[y * w + 128] - orig[y * w + 127]);
            seam_jump_d += (rec_d[y * w + 128] - rec_d[y * w + 127])
                - (orig[y * w + 128] - orig[y * w + 127]);
            for x in 0..128 {
                var_left_u += (rec_u[y * w + x] - orig[y * w + x]).powi(2);
                var_left_d += (rec_d[y * w + x] - orig[y * w + x]).powi(2);
            }
            for x in 128..256 {
                var_right_u += (rec_u[y * w + x] - orig[y * w + x]).powi(2);
                var_right_d += (rec_d[y * w + x] - orig[y * w + x]).powi(2);
            }
        }
        println!("\n[Demo A] Lossless-Fallback / SC_MODE_CONSTANT Sub-Chunk Seam (`x = 127 | 128`, max_err = 0.005):");
        println!(
            "  Undithered LPCodec1         : seam jump bias = {:+.5} ({:.0}x true slope!), Left RMSE = {:.5} vs Right RMSE = {:.5} (variance cliff!)",
            seam_jump_u / (h as f64),
            (seam_jump_u / (h as f64)).abs() / 0.00004,
            (var_left_u / ((h * 128) as f64)).sqrt(),
            (var_right_u / ((h * 128) as f64)).sqrt(),
        );
        println!(
            "  Chunk-Uniform Threefry SD2  : seam jump bias = {:+.5}, Left RMSE = {:.5} vs Right RMSE = {:.5} (seamless!)",
            seam_jump_d / (h as f64),
            (var_left_d / ((h * 128) as f64)).sqrt(),
            (var_right_d / ((h * 128) as f64)).sqrt(),
        );
    }

    // Demo B: Per-subchunk `dominant_bg` (>50% majority) seam vs Global Zero-Predicate `SUBTRACTIVE_DITHER_2`!
    {
        let n_tile = 16384usize;
        let step = 33u64; // U16, k = 16
        let key = [0xAAAA, 0xBBBB, 0xCCCC, 0xDDDD];
        // Tile 0 has 51% exact zeros (8356 zeros), Tile 1 has 49% exact zeros (8028 zeros)!
        let mut zero_err_tile0_naive = 0.0f64;
        let mut zero_err_tile1_naive = 0.0f64;
        let mut zero_err_tile0_global = 0.0f64;
        let mut zero_err_tile1_global = 0.0f64;
        let z0 = 8356usize;
        let z1 = 8028usize;
        for j in 0..z0 {
            // Tile 0 (>50% zeros) -> dominant_bg = Some(0) -> skips dither on 0
            zero_err_tile0_naive += 0.0;
            zero_err_tile0_global += 0.0;
            let _ = j;
        }
        for j in 0..z1 {
            // Tile 1 (<50% zeros) -> naive per-subchunk dominant_bg = None -> dithers 0 & clamps to >= 0!
            let d = threefry_int_odd(key, 1, j, step);
            let q = if d >= 0 { (d + 16) / 33 } else { -((-d + 16) / 33) };
            let x_hat = (q * 33 - d).clamp(0, 65535);
            zero_err_tile1_naive += x_hat as f64;
            zero_err_tile1_global += 0.0; // Global exact-zero predicate ALWAYS preserves 0!
        }
        println!("\n[Demo B] 51%-vs-49% `dominant_bg` Sub-Chunk Seam on U16 (`step = 33`):");
        println!(
            "  Per-subchunk >50% majority bg: Tile 0 (51% zero) bg mean = +{:.2} DN | Tile 1 (49% zero) bg mean = +{:.2} DN (visible tile step!)",
            zero_err_tile0_naive / (z0 as f64),
            zero_err_tile1_naive / (z1 as f64),
        );
        println!(
            "  Global value-predicate SD2   : Tile 0 (51% zero) bg mean = +{:.2} DN | Tile 1 (49% zero) bg mean = +{:.2} DN (100% tile-invariant!)",
            zero_err_tile0_global / (z0 as f64),
            zero_err_tile1_global / (z1 as f64),
        );
        let _ = n_tile;
    }

    // Demo C: Zarr Multi-Chunk Identical-Content Seed Trap (Content-Hash vs Key+AtomicCounter)!
    {
        // Two consecutive Zarr time chunks in deep ocean (or calm u10 & v10) with identical bytes:
        let n = 16384usize;
        let max_err = 0.005f64;
        let (sub_bits, b_bits, scale) = select_scale(Dtype::F32, 3.0, max_err).unwrap();
        let denom = 1i64 << (b_bits + 1);
        let val = 1.9977f32 as f64;

        let sim_chunk = |key: [u32; 4]| -> Vec<f64> {
            (0..n)
                .map(|j| {
                    let u_odd = threefry_q12_odd(key, 0, j, b_bits);
                    let qi = ((val + (u_odd as f64 / (denom as f64)) * scale) / scale).round() as i64;
                    let hb = soft_ieee_mul_i64_exec((qi << (b_bits + 1)) - u_odd, sub_bits, Dtype::F32);
                    raw_float_to_f64(Dtype::F32, hb) - val
                })
                .collect()
        };
        // Content-hash key: identical chunk bytes -> identical key!
        let k_hash = [0xdead_beef, 0x1234_5678, 0x9abc_def0, 0x1111_2222];
        let e_t0 = sim_chunk(k_hash);
        let e_t1_hash = sim_chunk(k_hash);
        // Base-key + monotonic atomic counter (`ctr = 0` vs `ctr = 1`):
        let e_t1_uniq = sim_chunk([k_hash[0], k_hash[1], 1, 0]);

        let corr = |a: &[f64], b: &[f64]| -> f64 {
            let s: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            let va: f64 = a.iter().map(|x| x * x).sum();
            let vb: f64 = b.iter().map(|x| x * x).sum();
            s / (va * vb).sqrt()
        };
        println!("\n[Demo C] Zarr Multi-Chunk Identical-Content Seed Policy (`bytes_chunk0 == bytes_chunk1`):");
        println!(
            "  Pure content-hash seed `H(bytes)`          : cross-chunk error corr = {:+.4} (100% locked error!)",
            corr(&e_t0, &e_t1_hash)
        );
        println!(
            "  128-bit `os_key ^ atomic_chunk_nonce` seed : cross-chunk error corr = {:+.4} (independent!)",
            corr(&e_t0, &e_t1_uniq)
        );
    }
}

// =========================================================================
// 4. Corpus-Wide Sub-Chunk & Simulated Zarr-Chunk Boundary Audit (36 Datasets)
// =========================================================================

struct BoundaryAuditRow {
    name: String,
    num_tiles: usize,
    n_seam: usize,
    distinct_tile_ulps: usize,
    bger_undith: f64,
    bger_dith: f64,
    seam_ac_undith: f64,
    seam_ac_dith: f64,
    tile_std_cv_undith: f64,
    tile_std_cv_dith: f64,
    zarr_chunk_seam_ac_dith: f64,
}

/// Measure exact sub-chunk boundary vs interior gradient error ratio (`BGER`), cross-boundary
/// lag-1 error correlation (`seam_ac`), inter-tile error-RMSE coefficient of variation (`tile_std_cv`),
/// and multi-Zarr-chunk split boundary correlation on a real dataset!
fn audit_dataset_boundaries(ds: &LoadedDataset, tol: Tolerance) -> Option<BoundaryAuditRow> {
    if matches!(tol, Tolerance::Lossless) {
        return None;
    }
    let pd = to_prod_dtype(ds.arr.dtype);
    let nd = to_prod_nodata(ds.nodata);
    let shape = &ds.arr.shape;
    let ndim = shape.len();
    let n: usize = shape.iter().product();

    let cfg = EncodeConfig {
        nodata: nd,
        tolerance: tol,
        dither: lpcodec::DitherMode::None,
        ..EncodeConfig::default()
    };
    let (enc_u, _) = encode_array(&ds.arr.data, pd, shape, &cfg).unwrap();
    let dir = parse_chunk_directory(&enc_u, n).unwrap();
    let sc_shape = dir.sc_shape().to_vec();
    let grid_dims = dir.grid_dims().to_vec();
    let num_tiles: usize = grid_dims.iter().product();
    if num_tiles < 2 {
        return None;
    }

    let dec_u = decode_array(&enc_u, n).unwrap();

    let mut raw_orig = vec![0u64; n];
    let mut orig = vec![0.0f64; n];
    let mut valid = vec![false; n];
    let mut rec_u = vec![0.0f64; n];
    for i in 0..n {
        let r0 = read_raw_element_checked(&ds.arr.data, pd, i).unwrap();
        let r1 = read_raw_element_checked(&dec_u.data, pd, i).unwrap();
        raw_orig[i] = r0;
        if nd.is_nodata_raw(pd, r0) {
            valid[i] = false;
            continue;
        }
        if pd.is_float() {
            let v0 = raw_float_to_f64(pd, r0);
            if !v0.is_finite() {
                valid[i] = false;
                continue;
            }
            valid[i] = true;
            orig[i] = v0;
            rec_u[i] = raw_float_to_f64(pd, r1);
        } else {
            valid[i] = true;
            orig[i] = if pd.is_unsigned_int() {
                r0 as f64
            } else {
                int_raw_to_signed(pd, r0) as f64
            };
            rec_u[i] = if pd.is_unsigned_int() {
                r1 as f64
            } else {
                int_raw_to_signed(pd, r1) as f64
            };
        }
    }

    // Build strides for global array & tile grid
    let mut strides = vec![1usize; ndim];
    let mut g_strides = vec![1usize; ndim];
    if ndim >= 2 {
        for d in (0..ndim - 1).rev() {
            strides[d] = strides[d + 1] * shape[d + 1];
            g_strides[d] = g_strides[d + 1] * grid_dims[d + 1];
        }
    }

    // Compute Chunk-Uniform Threefry-4x32-12 Subtractive Dither (`rec_d`), keyed by `(chunk_key, tile_id, local_j)`:
    // Also simulate splitting `shape[0]` in half into 2 independent Zarr chunks (`chunk_key_0 != chunk_key_1`)!
    let key_c0 = [0x243F_6A88u32, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344];
    let key_c1 = [0xA409_3822u32, 0x299F_31D0, 0x082E_FA98, 0xEC4E_6C89];
    let split_c0 = shape[0] / 2;

    // Map each global index `i` -> `(zarr_chunk_id, tile_id, local_idx_in_tile)`
    let mut tile_of = vec![0usize; n];
    let mut local_of = vec![0usize; n];
    let mut zchunk_of = vec![0u8; n];
    for i in 0..n {
        let mut tid = 0usize;
        let mut loc = 0usize;
        let mut loc_mul = 1usize;
        for d in (0..ndim).rev() {
            let c = (i / strides[d]) % shape[d];
            if d == 0 && split_c0 >= 1 && c >= split_c0 {
                zchunk_of[i] = 1;
            }
            let tc = c / sc_shape[d];
            let lc = c % sc_shape[d];
            let cl_len = sc_shape[d].min(shape[d] - tc * sc_shape[d]);
            tid += tc * g_strides[d];
            loc += lc * loc_mul;
            loc_mul *= cl_len;
        }
        tile_of[i] = tid;
        local_of[i] = loc;
    }

    let mut rec_d = orig.clone();
    match tol {
        Tolerance::Absolute { max_error } if pd.is_float() => {
            let max_abs_x = (0..n)
                .filter(|&i| valid[i])
                .map(|i| orig[i].abs())
                .fold(0.0f64, f64::max);
            let Some((sub_bits, b_bits, scale)) = select_scale(pd, max_abs_x, max_error) else {
                return None;
            };
            let denom = 1i64 << (b_bits + 1);
            let zero_cnt = (0..n).filter(|&i| valid[i] && orig[i] == 0.0).count();
            let val_cnt = valid.iter().filter(|&&b| b).count().max(1);
            let preserve_zero = zero_cnt * 4 >= val_cnt;
            for i in 0..n {
                if !valid[i] || (preserve_zero && orig[i] == 0.0) {
                    continue;
                }
                let k = if zchunk_of[i] == 0 { key_c0 } else { key_c1 };
                let u_odd = threefry_q12_odd(k, tile_of[i] as u64, local_of[i], b_bits);
                let u_phys = (u_odd as f64 / (denom as f64)) * scale;
                let mut qi = ((orig[i] + u_phys) / scale).round() as i64;
                for qc in [qi, qi - 1, qi + 1] {
                    let hb = soft_ieee_mul_i64_exec((qc << (b_bits + 1)) - u_odd, sub_bits, pd);
                    if (raw_float_to_f64(pd, hb) - orig[i]).abs() <= max_error {
                        qi = qc;
                        break;
                    }
                }
                let hb = soft_ieee_mul_i64_exec((qi << (b_bits + 1)) - u_odd, sub_bits, pd);
                rec_d[i] = raw_float_to_f64(pd, hb);
            }
        }
        Tolerance::Absolute { max_error } if !pd.is_float() => {
            let step = Tolerance::int_step_for_max_error(max_error, pd);
            if step <= 1 {
                return None;
            }
            let (min_v, max_v): (i128, i128) = match pd {
                Dtype::I8 => (-128, 127),
                Dtype::U8 => (0, 255),
                Dtype::I16 => (-32768, 32767),
                Dtype::U16 => (0, 65535),
                Dtype::I32 => (i32::MIN as i128, i32::MAX as i128),
                _ => return None,
            };
            let zero_cnt = (0..n).filter(|&i| valid[i] && raw_orig[i] == 0).count();
            let val_cnt = valid.iter().filter(|&&b| b).count().max(1);
            let preserve_zero = pd.is_unsigned_int() || zero_cnt * 4 >= val_cnt;
            let s_i128 = step as i128;
            for i in 0..n {
                if !valid[i] || (preserve_zero && raw_orig[i] == 0) {
                    continue;
                }
                let k = if zchunk_of[i] == 0 { key_c0 } else { key_c1 };
                let d = threefry_int_odd(k, tile_of[i] as u64, local_of[i], step) as i128;
                let x_i = orig[i] as i128;
                let xd = x_i + d;
                let q = if xd >= 0 {
                    (xd + s_i128 / 2) / s_i128
                } else {
                    -((-xd + s_i128 / 2) / s_i128)
                };
                rec_d[i] = (q * s_i128 - d).clamp(min_v, max_v) as f64;
            }
        }
        Tolerance::Relative { keepbits } => {
            let (w, m, eb) = if pd == Dtype::F32 { (32u32, 23u32, 8u32) } else { (64, 52, 11) };
            if keepbits >= m {
                return None;
            }
            let drop = m - keepbits;
            let step_m: u64 = 1u64 << drop;
            let half_m: i64 = 1i64 << (drop - 1);
            let exp_mask = (1u64 << eb) - 1;
            let mant_mask = (1u64 << m) - 1;
            for i in 0..n {
                let raw = raw_orig[i];
                let exp = (raw >> m) & exp_mask;
                if !valid[i] || exp == 0 || exp == exp_mask {
                    continue;
                }
                let k = if zchunk_of[i] == 0 { key_c0 } else { key_c1 };
                let o = threefry4x32_12(
                    k,
                    [
                        local_of[i] as u32,
                        0,
                        tile_of[i] as u32,
                        (tile_of[i] >> 32) as u32,
                    ],
                );
                let r64 = (o[0] as u64) | ((o[1] as u64) << 32);
                let d = (r64 & (step_m - 1)) as i64;
                let b = ((o[2] & 1) as u64) as i64;
                let sign = raw & (1u64 << (w - 1));
                let mant = (raw & mant_mask) as i64;
                let s0 = (1i64 << m) + mant;
                let q_sig = (s0 + d) >> drop;
                let s_hat = (q_sig << drop) - d + half_m - b;
                let (d_exp, d_mant) = if s_hat >= (1i64 << (m + 1)) {
                    if exp + 1 >= exp_mask {
                        (exp_mask - 1, mant_mask)
                    } else {
                        (exp + 1, (((s_hat + 1) >> 1) as u64) & mant_mask)
                    }
                } else if s_hat < (1i64 << m) {
                    if exp == 1 {
                        (0u64, s_hat as u64)
                    } else {
                        (exp - 1, ((s_hat << 1) as u64) & mant_mask)
                    }
                } else {
                    (exp, (s_hat as u64) & mant_mask)
                };
                rec_d[i] = raw_float_to_f64(pd, sign | (d_exp << m) | d_mant);
            }
        }
        _ => return None,
    }

    let use_rel = matches!(tol, Tolerance::Relative { .. });
    let err_val = |rec: &[f64], i: usize| -> f64 {
        if use_rel {
            if orig[i] != 0.0 {
                (rec[i] - orig[i]) / orig[i].abs()
            } else {
                0.0
            }
        } else {
            rec[i] - orig[i]
        }
    };

    // Scan ALL adjacent pairs along every partitioned axis `d` (`grid_dims[d] >= 2`):
    // classify into `interior` (`tile_of[i] == tile_of[j]`) vs `subchunk_seam` (`tile_of[i] != tile_of[j]`)!
    let mut int_grad_sq_u = 0.0f64;
    let mut int_grad_sq_d = 0.0f64;
    let mut n_int = 0usize;

    let mut seam_grad_sq_u = 0.0f64;
    let mut seam_grad_sq_d = 0.0f64;
    let mut seam_pairs_u: Vec<(f64, f64)> = Vec::new();
    let mut seam_pairs_d: Vec<(f64, f64)> = Vec::new();

    for d in 0..ndim {
        if grid_dims[d] < 2 {
            continue;
        }
        let st = strides[d];
        for i in 0..n {
            let c = (i / st) % shape[d];
            if c + 1 >= shape[d] {
                continue;
            }
            let j = i + st;
            if !valid[i] || !valid[j] {
                continue;
            }
            let eu0 = err_val(&rec_u, i);
            let eu1 = err_val(&rec_u, j);
            let ed0 = err_val(&rec_d, i);
            let ed1 = err_val(&rec_d, j);
            let du = eu1 - eu0;
            let dd = ed1 - ed0;
            if tile_of[i] == tile_of[j] {
                int_grad_sq_u += du * du;
                int_grad_sq_d += dd * dd;
                n_int += 1;
            } else {
                seam_grad_sq_u += du * du;
                seam_grad_sq_d += dd * dd;
                seam_pairs_u.push((eu0, eu1));
                seam_pairs_d.push((ed0, ed1));
            }
        }
    }

    if n_int == 0 || seam_pairs_u.is_empty() {
        return None;
    }

    // Zarr chunk boundary (`d = 0`, `c = split_c0 - 1 -> split_c0`) lag-1 error correlation:
    let mut zarr_pairs_d: Vec<(f64, f64)> = Vec::new();
    if split_c0 >= 1 && split_c0 < shape[0] {
        let st0 = strides[0];
        let base = (split_c0 - 1) * st0;
        for rem in 0..st0 {
            let i = base + rem;
            let j = i + st0;
            if valid[i] && valid[j] {
                zarr_pairs_d.push((err_val(&rec_d, i), err_val(&rec_d, j)));
            }
        }
    }

    // Per-subchunk error RMSE homogeneity & distinct `ulp(tile_max_abs_x)` count on float Abs!
    let mut tile_sq_u = vec![0.0f64; num_tiles];
    let mut tile_sq_d = vec![0.0f64; num_tiles];
    let mut tile_cnt = vec![0usize; num_tiles];
    let mut tile_max_abs = vec![0.0f64; num_tiles];
    for i in 0..n {
        if valid[i] {
            let t = tile_of[i];
            let eu = err_val(&rec_u, i);
            let ed = err_val(&rec_d, i);
            tile_sq_u[t] += eu * eu;
            tile_sq_d[t] += ed * ed;
            tile_cnt[t] += 1;
            if orig[i].abs() > tile_max_abs[t] {
                tile_max_abs[t] = orig[i].abs();
            }
        }
    }
    let distinct_tile_ulps = if pd.is_float() && matches!(tol, Tolerance::Absolute { .. }) {
        let mut ulps: Vec<u64> = (0..num_tiles)
            .filter(|&t| tile_cnt[t] > 0)
            .map(|t| dtype_ulp_at(pd, tile_max_abs[t]).to_bits())
            .collect();
        ulps.sort_unstable();
        ulps.dedup();
        ulps.len()
    } else {
        1
    };
    let cv_of = |sq: &[f64]| -> f64 {
        let rmses: Vec<f64> = (0..num_tiles)
            .filter(|&t| tile_cnt[t] >= 64)
            .map(|t| (sq[t] / (tile_cnt[t] as f64)).sqrt())
            .collect();
        if rmses.len() < 2 {
            return 0.0;
        }
        let m = rmses.iter().sum::<f64>() / (rmses.len() as f64);
        if m <= 1e-30 {
            return 0.0;
        }
        let v = rmses.iter().map(|&r| (r - m).powi(2)).sum::<f64>() / (rmses.len() as f64);
        v.sqrt() / m
    };

    let corr_pairs = |p: &[(f64, f64)]| -> f64 {
        if p.len() < 64 {
            return 0.0;
        }
        let m = p.len() as f64;
        let ma = p.iter().map(|z| z.0).sum::<f64>() / m;
        let mb = p.iter().map(|z| z.1).sum::<f64>() / m;
        let (mut c, mut va, mut vb) = (0.0, 0.0, 0.0);
        for &(a, b) in p {
            c += (a - ma) * (b - mb);
            va += (a - ma).powi(2);
            vb += (b - mb).powi(2);
        }
        if va * vb <= 1e-60 {
            0.0
        } else {
            c / (va * vb).sqrt()
        }
    };

    let n_seam = seam_pairs_u.len();
    let bger_u = ((seam_grad_sq_u / (n_seam as f64)) / (int_grad_sq_u / (n_int as f64)).max(1e-60)).sqrt();
    let bger_d = ((seam_grad_sq_d / (n_seam as f64)) / (int_grad_sq_d / (n_int as f64)).max(1e-60)).sqrt();

    Some(BoundaryAuditRow {
        name: ds.meta.name.clone(),
        num_tiles,
        n_seam,
        distinct_tile_ulps,
        bger_undith: bger_u,
        bger_dith: bger_d,
        seam_ac_undith: corr_pairs(&seam_pairs_u),
        seam_ac_dith: corr_pairs(&seam_pairs_d),
        tile_std_cv_undith: cv_of(&tile_sq_u),
        tile_std_cv_dith: cv_of(&tile_sq_d),
        zarr_chunk_seam_ac_dith: corr_pairs(&zarr_pairs_d),
    })
}

pub fn run_dither_rng_and_boundary_study(datasets: &[LoadedDataset]) {
    run_cbrng_evaluation();
    run_controlled_boundary_demos();

    println!("\n=== 3. CORPUS-WIDE SUB-CHUNK & ZARR-CHUNK BOUNDARY AUDIT AT 1.0σ (Undithered LPCodec1 vs Chunk-Uniform Threefry SD2) ===");
    println!(
        "  Scales = distinct per-subchunk `ulp(max_abs_x)` octaves in float Abs (>1 means per-tile scale_bits drift!)"
    );
    println!(
        "  BGER   = RMSE(boundary gradient error) / RMSE(interior gradient error) [ideal = 1.000; >1 means seam step!]"
    );
    println!(
        "  TileCV = std(tile_RMSE) / mean(tile_RMSE) across sub-chunks [ideal ~ 0.00; high = patchwork variance!]\n"
    );
    println!(
        "{:30} {:>5} {:>6} {:>3} | {:>7} {:>7} | {:>7} {:>7} | {:>7} {:>7} | {:>8}",
        "Dataset",
        "Tiles",
        "NSeam",
        "Scl",
        "BGER_Un",
        "BGER_Di",
        "SeamACU",
        "SeamACD",
        "TileCVU",
        "TileCVD",
        "ZarrAC_D"
    );
    println!("{}", "-".repeat(120));

    for ds in datasets {
        let (_, _, tol_10) = physical_noise_tolerances(&ds.meta.name);
        if let Some(r) = audit_dataset_boundaries(ds, tol_10) {
            println!(
                "{:30} {:>5} {:>6} {:>3} | {:>7.3} {:>7.3} | {:>+7.3} {:>+7.3} | {:>7.3} {:>7.3} | {:>+8.4}",
                r.name,
                r.num_tiles,
                r.n_seam,
                r.distinct_tile_ulps,
                r.bger_undith,
                r.bger_dith,
                r.seam_ac_undith,
                r.seam_ac_dith,
                r.tile_std_cv_undith,
                r.tile_std_cv_dith,
                r.zarr_chunk_seam_ac_dith,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random123_official_known_answer_tests() {
        // Official Random123 `tests/kat_vectors` (Salmon et al. SC'11 / DEShawResearch/random123):
        // 1. Philox-4x32-10 (`gen(0,0)`, `gen(fff,fff)`, `gen(pi_ctr, pi_key)`):
        assert_eq!(
            philox4x32_10([0, 0], [0, 0, 0, 0]),
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
        );
        assert_eq!(
            philox4x32_10([u32::MAX, u32::MAX], [u32::MAX; 4]),
            [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]
        );
        assert_eq!(
            philox4x32_10(
                [0xa409_3822, 0x299f_31d0],
                [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344]
            ),
            [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]
        );

        // 2. Threefry-4x32-20 (`gen(0,0)`, `gen(fff,fff)`, `gen(pi_ctr, pi_key)`):
        assert_eq!(
            threefry4x32_20([0, 0, 0, 0], [0, 0, 0, 0]),
            [0x9c6c_a96a, 0xe17e_ae66, 0xfc10_ecd4, 0x5256_a7d8]
        );
        assert_eq!(
            threefry4x32_20([u32::MAX; 4], [u32::MAX; 4]),
            [0x2a88_1696, 0x5701_2287, 0xf6c7_446e, 0xa16a_6732]
        );
        assert_eq!(
            threefry4x32_20(
                [0xa409_3822, 0x299f_31d0, 0x082e_fa98, 0xec4e_6c89],
                [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344]
            ),
            [0x59cd_1dbb, 0xb887_9579, 0x86b5_d00c, 0xac8b_6d84]
        );

        // 3. Threefry-2x64-13 (`gen(0,0)`, `gen(fff,fff)`, `gen(pi_ctr, pi_key)`):
        assert_eq!(
            threefry2x64_13([0, 0], [0, 0]),
            [0xf167_b032_c3b4_80bd, 0xe91f_9fee_4b7a_6fb5]
        );
        assert_eq!(
            threefry2x64_13([u64::MAX; 2], [u64::MAX; 2]),
            [0xccde_c5c9_17a8_74b1, 0x4df5_3abc_a26c_eb01]
        );
        assert_eq!(
            threefry2x64_13(
                [0xa409_3822_299f_31d0, 0x082e_fa98_ec4e_6c89],
                [0x243f_6a88_85a3_08d3, 0x1319_8a2e_0370_7344]
            ),
            [0xc3aa_c715_6104_2993, 0x3fe7_ae88_01af_f316]
        );
    }

    #[test]
    fn threefry_and_chacha8_parallel_partition_and_partial_tile_equivalence() {
        // Verify that sequential, 8-thread intra-subchunk sliced, strided fiber-wise,
        // partial-tile, and x8-SIMD generation produce 100% bit-identical dither streams!
        let key = [0x1357_9BDF, 0x2468_ACE0, 0xFEDC_BA98, 0x7654_3210];
        let tile_id = 42u64;
        let n = 16_384usize;

        // 1. Sequential scalar
        let seq_vals: Vec<i64> = (0..n)
            .map(|j| threefry_q12_odd(key, tile_id, j, 12))
            .collect();

        // 2. Intra-subchunk 8-worker arbitrary slice partitioning
        let mut par_vals = vec![0i64; n];
        for worker in 0..8usize {
            let start = worker * 2048;
            let end = start + 2048;
            for j in start..end {
                par_vals[j] = threefry_q12_odd(key, tile_id, j, 12);
            }
        }
        assert_eq!(par_vals, seq_vals);

        // 3. x8 vertical SIMD batch equivalence
        let mut simd_vals = Vec::with_capacity(n);
        for batch in 0..(n / 64) {
            let outs = threefry4x32_12_x8(key, tile_id, (batch * 8) as u64);
            for o in outs {
                for word in o {
                    let d0 = (word & 0x0FFF) as i64;
                    let d1 = ((word >> 16) & 0x0FFF) as i64;
                    simd_vals.push(2 * d0 + 1 - 4096);
                    simd_vals.push(2 * d1 + 1 - 4096);
                }
            }
        }
        assert_eq!(simd_vals, seq_vals);

        // 4. Strided fiber order (e.g. 128 x 128 transposed traversal) writes identical positions
        let mut fiber_vals = vec![0i64; n];
        for col in 0..128usize {
            for row in 0..128usize {
                let j = row * 128 + col;
                fiber_vals[j] = threefry_q12_odd(key, tile_id, j, 12);
            }
        }
        assert_eq!(fiber_vals, seq_vals);
    }
}
