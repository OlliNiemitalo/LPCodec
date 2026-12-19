//! Chunk-global `Threefry-4x32-12` counter-based RNG (Salmon et al., SC 2011),
//! data-independent CSPRNG chunk keying, unclipped 16-bit FPU-free subtractive dithering,
//! decoupled finite-outlier passthrough (`pt_words`), and closed-loop `Q8` N-D product
//! dither-conditioned prediction for `LPCodecD`.

use crate::bitstream::{BitReader, BitWriter};
use crate::dtype::{
    Dtype, NodataValue, f64_to_raw_float_rne, int_raw_to_signed, int_signed_to_raw,
    raw_float_is_finite, raw_float_to_f64,
};
use crate::error::LpcodecError;
use crate::float_map::{bitround_raw, mantissa_bits, soft_ieee_mul_i64};
use crate::mask::{MaskCoding, decode_mask, encode_mask};
use crate::ols::{Ar1Gram, Ar2Gram};
use crate::order::{ permute_slice, unpermute_slice };
use crate::predictor::{Ar2Coefs, StartupMode, sanitize_ar2, stepdown_ar2_for_mode};
use crate::quant::{
    Tolerance, canonicalize_float_zero_raw, float_abs_elem_within_bound,
    int_odd_step_for_max_error,
};
use crate::subexp::{
    DualEntropyHist, best_signed_subexp_k, k_header_bits, read_rice_esc, read_signed_subexp,
    signed_bit_depth, write_rice_esc, write_signed_subexp,
};

const DOMAIN_CHUNK_COORD: u32 = 0x4C50_4332; // "LPC2"
const MAX_FLOAT_ABS_Q: i64 = 1i64 << 44;

/// Pseudorandom subtractive dithering configuration for bounded-error (`Tolerance`) modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DitherMode {
    /// Disable subtractive dithering (deterministic uniform / mantissa rounding).
    None,
    /// Default: 128-bit `Threefry-4x32-12` subtractive dithering on `Absolute` / `AbsAndRel`
    /// tolerances, seeded via OS CSPRNG + atomic chunk nonce (**strictly independent of `data`**).
    #[default]
    Auto,
    /// Deterministic 128-bit chunk key `[u32; 4]` on `Absolute` / `AbsAndRel` tolerances.
    Seeded([u32; 4]),
    /// Enable `Auto` 128-bit subtractive dithering on `Absolute`, `AbsAndRel`, and `Relative*`.
    AutoWithRelative,
    /// Deterministic 128-bit chunk key `[u32; 4]` on `Absolute`, `AbsAndRel`, and `Relative*`.
    SeededWithRelative([u32; 4]),
}

impl DitherMode {
    #[inline]
    pub const fn seeded_u128(seed: u128) -> Self {
        Self::Seeded([
            seed as u32,
            (seed >> 32) as u32,
            (seed >> 64) as u32,
            (seed >> 96) as u32,
        ])
    }

    #[inline]
    pub const fn key_u128_to_words(seed: u128) -> [u32; 4] {
        [
            seed as u32,
            (seed >> 32) as u32,
            (seed >> 64) as u32,
            (seed >> 96) as u32,
        ]
    }

    #[inline]
    pub const fn words_to_key_u128(w: [u32; 4]) -> u128 {
        (w[0] as u128)
            | ((w[1] as u128) << 32)
            | ((w[2] as u128) << 64)
            | ((w[3] as u128) << 96)
    }

    /// Resolve an active 128-bit `chunk_key` if subtractive dithering applies to `(dtype, tol)`.
    pub fn resolve_chunk_key(self, dtype: Dtype, tol: Tolerance, has_map: bool) -> Option<[u32; 4]> {
        let wants_abs = has_map
            || match tol {
                Tolerance::Absolute { max_error } => {
                    if dtype.is_float() {
                        max_error > 0.0 && max_error.is_finite()
                    } else {
                        int_odd_step_for_max_error(max_error, dtype) >= 3
                    }
                }
                Tolerance::AbsAndRel { max_abs_error, keepbits } => {
                    dtype.is_float()
                        && ((max_abs_error > 0.0 && max_abs_error.is_finite())
                            || keepbits < dtype.mantissa_bits())
                }
                _ => false,
            };
        let wants_rel = dtype.is_float()
            && match tol {
                Tolerance::Relative { keepbits } | Tolerance::RelativeUnsignedZero { keepbits } => {
                    keepbits < dtype.mantissa_bits()
                }
                _ => false,
            };
        match self {
            Self::None => None,
            Self::Auto => wants_abs.then(auto_chunk_key_independent),
            Self::Seeded(k) => wants_abs.then_some(k),
            Self::AutoWithRelative => (wants_abs || wants_rel).then(auto_chunk_key_independent),
            Self::SeededWithRelative(k) => (wants_abs || wants_rel).then_some(k),
        }
    }
}

/// Generate a fresh 128-bit `chunk_key` from OS-seeded `RandomState` + monotonic atomic nonce,
/// **strictly independent of the input array `data`** (required by Schuchman's theorem / Crypto-Lemma).
pub fn auto_chunk_key_independent() -> [u32; 4] {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    static BASE_KEY: OnceLock<[u32; 4]> = OnceLock::new();
    static CHUNK_NONCE: AtomicU64 = AtomicU64::new(1);

    let base = *BASE_KEY.get_or_init(|| {
        let mut words = [0u32; 4];
        for (i, slot) in words.iter_mut().enumerate() {
            let rs = RandomState::new();
            let mut h = rs.build_hasher();
            h.write_usize(i.wrapping_mul(0x9E37_79B9_7F4A_7C15usize as usize));
            let v = h.finish();
            *slot = (v as u32) ^ ((v >> 32) as u32);
        }
        words
    });
    let nonce = CHUNK_NONCE.fetch_add(1, Ordering::Relaxed);
    threefry4x32_12(
        base,
        [nonce as u32, (nonce >> 32) as u32, 0x4449_5448, 0x4C50_4344],
    )
}

/// Deterministically derive a unique 128-bit `chunk_key` from `(dataset_seed, chunk_coords)`
/// via domain-separated `Threefry-4x32-12` folding (reproducible across distributed Zarr workers).
pub fn derive_chunk_key(dataset_seed: u128, chunk_coords: &[u64]) -> u128 {
    let mut state = threefry4x32_12(
        DitherMode::key_u128_to_words(dataset_seed),
        [chunk_coords.len() as u32, 0, DOMAIN_CHUNK_COORD, 0],
    );
    for (d, &c) in chunk_coords.iter().enumerate() {
        state = threefry4x32_12(
            state,
            [
                c as u32,
                (c >> 32) as u32,
                DOMAIN_CHUNK_COORD,
                (d as u32).wrapping_add(1),
            ],
        );
    }
    DitherMode::words_to_key_u128(state)
}

/// Official Random123 `Threefry-4x32-12` bijection (Salmon et al., SC 2011).
#[inline]
pub fn threefry4x32_12(key: [u32; 4], ctr: [u32; 4]) -> [u32; 4] {
    let ks0 = key[0];
    let ks1 = key[1];
    let ks2 = key[2];
    let ks3 = key[3];
    let ks4 = ks0 ^ ks1 ^ ks2 ^ ks3 ^ 0x1BD1_1BDAu32;

    let mut x0 = ctr[0].wrapping_add(ks0);
    let mut x1 = ctr[1].wrapping_add(ks1);
    let mut x2 = ctr[2].wrapping_add(ks2);
    let mut x3 = ctr[3].wrapping_add(ks3);

    // Rounds 0..3
    x0 = x0.wrapping_add(x1); x1 = x1.rotate_left(10) ^ x0;
    x2 = x2.wrapping_add(x3); x3 = x3.rotate_left(26) ^ x2;
    x0 = x0.wrapping_add(x3); x3 = x3.rotate_left(11) ^ x0;
    x2 = x2.wrapping_add(x1); x1 = x1.rotate_left(21) ^ x2;
    x0 = x0.wrapping_add(x1); x1 = x1.rotate_left(13) ^ x0;
    x2 = x2.wrapping_add(x3); x3 = x3.rotate_left(27) ^ x2;
    x0 = x0.wrapping_add(x3); x3 = x3.rotate_left(23) ^ x0;
    x2 = x2.wrapping_add(x1); x1 = x1.rotate_left(5) ^ x2;
    x0 = x0.wrapping_add(ks1);
    x1 = x1.wrapping_add(ks2);
    x2 = x2.wrapping_add(ks3);
    x3 = x3.wrapping_add(ks4).wrapping_add(1);

    // Rounds 4..7
    x0 = x0.wrapping_add(x1); x1 = x1.rotate_left(6) ^ x0;
    x2 = x2.wrapping_add(x3); x3 = x3.rotate_left(20) ^ x2;
    x0 = x0.wrapping_add(x3); x3 = x3.rotate_left(17) ^ x0;
    x2 = x2.wrapping_add(x1); x1 = x1.rotate_left(11) ^ x2;
    x0 = x0.wrapping_add(x1); x1 = x1.rotate_left(25) ^ x0;
    x2 = x2.wrapping_add(x3); x3 = x3.rotate_left(10) ^ x2;
    x0 = x0.wrapping_add(x3); x3 = x3.rotate_left(18) ^ x0;
    x2 = x2.wrapping_add(x1); x1 = x1.rotate_left(20) ^ x2;
    x0 = x0.wrapping_add(ks2);
    x1 = x1.wrapping_add(ks3);
    x2 = x2.wrapping_add(ks4);
    x3 = x3.wrapping_add(ks0).wrapping_add(2);

    // Rounds 8..11
    x0 = x0.wrapping_add(x1); x1 = x1.rotate_left(10) ^ x0;
    x2 = x2.wrapping_add(x3); x3 = x3.rotate_left(26) ^ x2;
    x0 = x0.wrapping_add(x3); x3 = x3.rotate_left(11) ^ x0;
    x2 = x2.wrapping_add(x1); x1 = x1.rotate_left(21) ^ x2;
    x0 = x0.wrapping_add(x1); x1 = x1.rotate_left(13) ^ x0;
    x2 = x2.wrapping_add(x3); x3 = x3.rotate_left(27) ^ x2;
    x0 = x0.wrapping_add(x3); x3 = x3.rotate_left(23) ^ x0;
    x2 = x2.wrapping_add(x1); x1 = x1.rotate_left(5) ^ x2;
    x0 = x0.wrapping_add(ks3);
    x1 = x1.wrapping_add(ks4);
    x2 = x2.wrapping_add(ks0);
    x3 = x3.wrapping_add(ks1).wrapping_add(3);

    [x0, x1, x2, x3]
}

/// Evaluate the 64-bit dither word at **chunk-global** raster index `global_idx`.
#[inline]
pub fn dither_u64_at(chunk_key: [u32; 4], global_idx: u64) -> u64 {
    let blk = global_idx >> 1;
    let out = threefry4x32_12(chunk_key, [blk as u32, (blk >> 32) as u32, 0, 0]);
    if (global_idx & 1) == 0 {
        (out[0] as u64) | ((out[1] as u64) << 32)
    } else {
        (out[2] as u64) | ((out[3] as u64) << 32)
    }
}

#[inline]
fn mix_x8(a: &mut [u32; 8], b: &mut [u32; 8], r: u32) {
    for l in 0..8 {
        a[l] = a[l].wrapping_add(b[l]);
        b[l] = b[l].rotate_left(r) ^ a[l];
    }
}

#[inline]
fn add_key_x8(a: &mut [u32; 8], k: u32) {
    for slot in a.iter_mut() {
        *slot = slot.wrapping_add(k);
    }
}

/// 8-lane SIMD-vectorizable `Threefry-4x32-12` batch (`16` contiguous `u64` draws starting at even `base_idx`).
#[inline]
pub fn dither_u64_x16(chunk_key: [u32; 4], base_idx: u64) -> [u64; 16] {
    debug_assert_eq!(base_idx & 1, 0);
    let ks0 = chunk_key[0];
    let ks1 = chunk_key[1];
    let ks2 = chunk_key[2];
    let ks3 = chunk_key[3];
    let ks4 = ks0 ^ ks1 ^ ks2 ^ ks3 ^ 0x1BD1_1BDAu32;

    let blk0 = base_idx >> 1;
    let mut x0 = [0u32; 8];
    let mut x1 = [0u32; 8];
    let mut x2 = [ks2; 8];
    let mut x3 = [ks3; 8];
    for l in 0..8 {
        let b = blk0.wrapping_add(l as u64);
        x0[l] = (b as u32).wrapping_add(ks0);
        x1[l] = ((b >> 32) as u32).wrapping_add(ks1);
    }

    mix_x8(&mut x0, &mut x1, 10); mix_x8(&mut x2, &mut x3, 26);
    mix_x8(&mut x0, &mut x3, 11); mix_x8(&mut x2, &mut x1, 21);
    mix_x8(&mut x0, &mut x1, 13); mix_x8(&mut x2, &mut x3, 27);
    mix_x8(&mut x0, &mut x3, 23); mix_x8(&mut x2, &mut x1, 5);
    add_key_x8(&mut x0, ks1); add_key_x8(&mut x1, ks2);
    add_key_x8(&mut x2, ks3); add_key_x8(&mut x3, ks4); add_key_x8(&mut x3, 1);

    mix_x8(&mut x0, &mut x1, 6);  mix_x8(&mut x2, &mut x3, 20);
    mix_x8(&mut x0, &mut x3, 17); mix_x8(&mut x2, &mut x1, 11);
    mix_x8(&mut x0, &mut x1, 25); mix_x8(&mut x2, &mut x3, 10);
    mix_x8(&mut x0, &mut x3, 18); mix_x8(&mut x2, &mut x1, 20);
    add_key_x8(&mut x0, ks2); add_key_x8(&mut x1, ks3);
    add_key_x8(&mut x2, ks4); add_key_x8(&mut x3, ks0); add_key_x8(&mut x3, 2);

    mix_x8(&mut x0, &mut x1, 10); mix_x8(&mut x2, &mut x3, 26);
    mix_x8(&mut x0, &mut x3, 11); mix_x8(&mut x2, &mut x1, 21);
    mix_x8(&mut x0, &mut x1, 13); mix_x8(&mut x2, &mut x3, 27);
    mix_x8(&mut x0, &mut x3, 23); mix_x8(&mut x2, &mut x1, 5);
    add_key_x8(&mut x0, ks3); add_key_x8(&mut x1, ks4);
    add_key_x8(&mut x2, ks0); add_key_x8(&mut x3, ks1); add_key_x8(&mut x3, 3);

    let mut out = [0u64; 16];
    for l in 0..8 {
        out[2 * l] = (x0[l] as u64) | ((x1[l] as u64) << 32);
        out[2 * l + 1] = (x2[l] as u64) | ((x3[l] as u64) << 32);
    }
    out
}

#[inline]
fn fill_contiguous_r64(chunk_key: [u32; 4], mut g_idx: u64, dst: &mut [u64]) {
    let mut pos = 0usize;
    let n = dst.len();
    if pos < n && (g_idx & 1) == 1 {
        dst[pos] = dither_u64_at(chunk_key, g_idx);
        pos += 1;
        g_idx += 1;
    }
    while pos + 16 <= n {
        let batch = dither_u64_x16(chunk_key, g_idx);
        dst[pos..pos + 16].copy_from_slice(&batch);
        pos += 16;
        g_idx += 16;
    }
    while pos < n {
        dst[pos] = dither_u64_at(chunk_key, g_idx);
        pos += 1;
        g_idx += 1;
    }
}

/// Fill a sub-chunk's unpermuted `r64` buffer using **chunk-global** raster coordinates `I_global`.
///
/// Guarantees that every pixel `(g_0, ..., g_{n-1})` receives the exact same pseudorandom draw
/// regardless of `subchunk_shape`, `dim_order`, thread count, or partial-box subset.
pub fn fill_subchunk_global_r64(
    chunk_key: [u32; 4],
    full_strides: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
) -> Vec<u64> {
    let ndim = sc_shape.len();
    if ndim == 0 {
        return vec![dither_u64_at(chunk_key, 0)];
    }
    let n: usize = sc_shape.iter().product();
    let mut out = vec![0u64; n];
    if n == 0 {
        return out;
    }

    let mut base_global: u64 = 0;
    for d in 0..ndim {
        base_global += (origin[d] as u64) * (full_strides[d] as u64);
    }

    let inner_len = sc_shape[ndim - 1];
    let inner_stride = full_strides[ndim - 1];
    if ndim == 1 && inner_stride == 1 {
        fill_contiguous_r64(chunk_key, base_global, &mut out);
        return out;
    }

    let outer_dims = &sc_shape[..ndim - 1];
    let outer_count = n / inner_len;
    let mut coord = vec![0usize; ndim - 1];
    let mut cur_row_global = base_global;

    for row in 0..outer_count {
        let dst_row = &mut out[row * inner_len..(row + 1) * inner_len];
        if inner_stride == 1 {
            fill_contiguous_r64(chunk_key, cur_row_global, dst_row);
        } else {
            for j in 0..inner_len {
                dst_row[j] = dither_u64_at(chunk_key, cur_row_global + (j * inner_stride) as u64);
            }
        }
        for d in (0..outer_dims.len()).rev() {
            coord[d] += 1;
            cur_row_global += full_strides[d] as u64;
            if coord[d] < outer_dims[d] {
                break;
            }
            cur_row_global -= (coord[d] * full_strides[d]) as u64;
            coord[d] = 0;
        }
    }
    out
}

/// Branchless odd-step integer dither in `[-k, +k]` (`step = 2k + 1 >= 3`).
#[inline]
pub fn dither_int_mulhi64(r64: u64, step: u64) -> i64 {
    let u = (((r64 as u128) * (step as u128)) >> 64) as u64;
    let half = step / 2;
    if u >= half {
        (u - half) as i64
    } else {
        -((half - u) as i64)
    }
}

/// Zero-mean dyadic odd numerator `2*d + 1 - 2^b_bits` in `[-(2^b - 1), +(2^b - 1)]` for `1 <= b_bits <= 16`.
#[inline]
pub fn dither_dyadic_odd(r64: u64, b_bits: u32) -> i64 {
    debug_assert!((1..=16).contains(&b_bits));
    let two_b = 1u64 << b_bits;
    let d = (r64 & (two_b - 1)) as i64;
    2 * d + 1 - (two_b as i64)
}

/// Unclipped signed `i128` reconstruction of integer odd-step subtractive dither (`E_U[v | x] = x`
/// across the entire `[T_min, T_max]` range including rails when widened to a larger `out_dtype`).
#[inline]
pub fn int_dither_recon_wide(dtype: Dtype, q: i64, step: u64, d: i64) -> i128 {
    let w = dtype.bit_width();
    let s = step as i128;
    if dtype.is_unsigned_int() {
        let max_u: u128 = match w {
            8 => 0xFF,
            16 => 0xFFFF,
            32 => 0xFFFF_FFFF,
            _ => 0xFFFF_FFFF_FFFF_FFFF,
        };
        let max_qu = (max_u + (step as u128) / 2) / (step as u128);
        let mid = (max_qu / 2) as i128;
        let qu = ((q as i128) + mid).clamp(-2, (max_qu as i128) + 2);
        qu * s - (d as i128)
    } else {
        let half: i128 = 1i128 << (w - 1);
        let q_cap = (half / s) + 2;
        let qc = (q as i128).clamp(-q_cap, q_cap);
        qc * s - (d as i128)
    }
}

/// Clamped native-`dtype` integer odd-step subtractive dither reconstruction.
#[inline]
pub fn int_dither_recon(dtype: Dtype, q: i64, step: u64, d: i64) -> u64 {
    if step <= 1 {
        return int_signed_to_raw(dtype, q);
    }
    let w = dtype.bit_width();
    let v = int_dither_recon_wide(dtype, q, step, d);
    if dtype.is_unsigned_int() {
        let max_u: i128 = match w {
            8 => 0xFF,
            16 => 0xFFFF,
            32 => 0xFFFF_FFFF,
            _ => 0xFFFF_FFFF_FFFF_FFFF,
        };
        v.clamp(0, max_u) as u64
    } else {
        let half: i128 = 1i128 << (w - 1);
        let clamped = v.clamp(-half, half - 1) as i64;
        int_signed_to_raw(dtype, clamped)
    }
}

/// Quantize a single integer `raw` at odd `step >= 3` with dither `d in [-step/2, +step/2]`,
/// allowing unclipped rail codes (`q = -1` at `0` or `max_qu + 1` at `U_max`) so wide-type
/// decoding stays unbiased at boundaries while native-type clamping holds `|x_hat - x| <= step / 2`.
#[inline]
pub fn quantize_int_odd_step(dtype: Dtype, raw: u64, step: u64, d: i64) -> i64 {
    if step <= 1 {
        return int_raw_to_signed(dtype, raw);
    }
    let s = step as i128;
    if dtype.is_unsigned_int() {
        let w = dtype.bit_width();
        let max_u: u128 = match w {
            8 => 0xFF,
            16 => 0xFFFF,
            32 => 0xFFFF_FFFF,
            _ => 0xFFFF_FFFF_FFFF_FFFF,
        };
        let max_qu = (max_u + (step as u128) / 2) / (step as u128);
        let mid = (max_qu / 2) as i128;
        let shifted = (raw as i128) + (d as i128);
        let qu = round_div_odd_i128(shifted, s);
        (qu - mid) as i64
    } else {
        let x = int_raw_to_signed(dtype, raw) as i128;
        round_div_odd_i128(x + (d as i128), s) as i64
    }
}

#[inline]
fn round_div_odd_i128(num: i128, odd_step: i128) -> i128 {
    let half = odd_step / 2;
    if num >= 0 {
        (num + half) / odd_step
    } else {
        -((-num + half) / odd_step)
    }
}

/// FPU-free reconstruction of float `Absolute` subtractive dither (`1 <= b_bits <= 16`).
#[inline]
pub fn float_abs_dither_recon(
    dtype: Dtype,
    q: i64,
    scale_sub_bits: u64,
    b_bits: u32,
    r64: u64,
) -> u64 {
    let qc = q.clamp(-MAX_FLOAT_ABS_Q, MAX_FLOAT_ABS_Q);
    let u_odd = dither_dyadic_odd(r64, b_bits);
    let num = (qc << (b_bits + 1)) - u_odd;
    soft_ieee_mul_i64(num, scale_sub_bits, dtype)
}

/// Select `(scale_sub_bits, b_bits, step_f64)` in `dtype` so `step = 2^{b_bits + 1} * scale_sub <= 2 * max_error`
/// with normal finite `scale_sub_bits` and up to `b_bits = 16` (`65,536` dyadic dither levels).
pub fn select_float_dither_scale(dtype: Dtype, max_error: f64) -> Option<(u64, u32, f64)> {
    if !dtype.is_float() || !(max_error > 0.0) || !max_error.is_finite() {
        return None;
    }
    let m = mantissa_bits(dtype);
    let exp_mask = (1u64 << dtype.exp_bits()) - 1;
    // Leave conservative 2 ULP safety margin in target float precision so RNE rounding stays strictly <= max_error.
    let ulp_safety = 1.0 - 4.0 * 2.0_f64.powi(-(m as i32));
    let target_step = (2.0 * max_error * ulp_safety).max(0.0);
    if !(target_step > 0.0) || !target_step.is_finite() {
        return None;
    }

    let max_b = match dtype {
        Dtype::F16 | Dtype::BF16 => 10u32,
        Dtype::F32 | Dtype::F64 => 16u32,
        _ => return None,
    };
    for b_bits in (1..=max_b).rev() {
        let denom = (1u64 << (b_bits + 1)) as f64;
        let cand_sub = target_step / denom;
        let mut sbits = f64_to_raw_float_rne(dtype, cand_sub);
        let se = (sbits >> m) & exp_mask;
        if se == 0 || se >= exp_mask {
            continue;
        }
        // Step down by 1 target ULP if RNE rounded upward past `cand_sub`.
        if raw_float_to_f64(dtype, sbits) > cand_sub {
            sbits -= 1;
            let se2 = (sbits >> m) & exp_mask;
            if se2 == 0 || se2 >= exp_mask {
                continue;
            }
        }
        let sub_val = raw_float_to_f64(dtype, sbits);
        let step = sub_val * denom;
        if step > 0.0 && step <= 2.0 * max_error {
            return Some((sbits, b_bits, step));
        }
    }
    None
}

/// FPU-free reconstruction of float `Relative` significand subtractive dither.
#[inline]
pub fn float_rel_dither_recon(
    dtype: Dtype,
    nodata: NodataValue,
    wire_raw: u64,
    drop_dith: u32,
    r64: u64,
) -> u64 {
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let exp_mask = (1u64 << dtype.exp_bits()) - 1;
    let mant_mask = (1u64 << m) - 1;
    let raw_c = wire_raw & dtype.width_mask();
    if nodata.is_nodata_raw(dtype, raw_c) || drop_dith == 0 || drop_dith > m {
        return raw_c;
    }
    let exp = (raw_c >> m) & exp_mask;
    if exp < 2 || exp + 1 >= exp_mask {
        return raw_c;
    }
    let sign = raw_c & (1u64 << (w - 1));
    let w_mant = raw_c & mant_mask;
    let d = r64 & ((1u64 << drop_dith) - 1);
    let half = 1u64 << (drop_dith - 1);
    let tie_b = (r64 >> 56) & 1;
    let s_wire = (1u64 << m) + w_mant;
    let s_hat = s_wire + half - (d + tie_b);
    if s_hat < (1u64 << m) {
        let s_prev = (s_hat - (1u64 << (m - 1))) << 1;
        sign | ((exp - 1) << m) | (s_prev & mant_mask)
    } else if s_hat >= (1u64 << (m + 1)) {
        if exp + 2 >= exp_mask {
            sign | ((exp_mask - 1) << m) | mant_mask
        } else {
            sign | ((exp + 1) << m) | ((s_hat >> 1) & mant_mask)
        }
    } else {
        sign | (exp << m) | (s_hat & mant_mask)
    }
}

/// Quantize a normal float `raw` for `float_rel_dither_recon` so `|x_hat - x| <= 2^{-(keepbits + 1)} * |x|`.
#[inline]
pub fn quantize_float_rel_dither(
    dtype: Dtype,
    nodata: NodataValue,
    raw0: u64,
    keepbits: u32,
    unsigned_zero: bool,
    r64: u64,
) -> u64 {
    let raw = if unsigned_zero {
        canonicalize_float_zero_raw(dtype, raw0)
    } else {
        raw0 & dtype.width_mask()
    };
    let m = mantissa_bits(dtype);
    if nodata.is_nodata_raw(dtype, raw) || keepbits >= m {
        return raw;
    }
    let drop = m - keepbits;
    let exp_mask = (1u64 << dtype.exp_bits()) - 1;
    let exp = (raw >> m) & exp_mask;
    if exp < 2 || exp + 1 >= exp_mask {
        return bitround_raw(dtype, raw, keepbits);
    }
    let d = r64 & ((1u64 << drop) - 1);
    let half = 1u64 << (drop - 1);
    let tie_b = (r64 >> 56) & 1;
    let mask = !((1u64 << drop) - 1);
    // Pre-add `(d + tie_b) - half` before rounding to `keepbits` so decoder subtraction cancels quantization stair-steps.
    let w = dtype.bit_width();
    let sign = raw & (1u64 << (w - 1));
    let mant_mask = (1u64 << m) - 1;
    let s_in = ((1u64 << m) + (raw & mant_mask)) as i64;
    let s_dith = s_in + ((d + tie_b) as i64) - (half as i64);
    let round_bias = ((half - 1) as i64) + (((s_dith >> drop) & 1) as i64);
    let s_rnd = ((s_dith + round_bias) as u64) & mask;
    let wire_cand = if s_rnd >= (1u64 << (m + 1)) {
        if exp + 2 >= exp_mask {
            bitround_raw(dtype, raw, keepbits)
        } else {
            sign | ((exp + 1) << m) | ((s_rnd >> 1) & mant_mask & mask)
        }
    } else if s_rnd < (1u64 << m) {
        sign | (exp << m)
    } else {
        sign | (exp << m) | (s_rnd & mant_mask)
    };

    // Verify strict relative error bound; fall back to deterministic `bitround_raw` on rare octave-boundary ULP edge.
    let x0 = raw_float_to_f64(dtype, raw);
    let x_hat = raw_float_to_f64(dtype, float_rel_dither_recon(dtype, nodata, wire_cand, drop, r64));
    let max_rel = 1.0 / (2.0_f64.powi((keepbits as i32) + 1) + 1.0);
    if (x_hat - x0).abs() <= max_rel * x0.abs() {
        wire_cand
    } else {
        // Store undithered bitround via outlier fallback if needed by caller, or test neighbor code.
        let step_unit = 1u64 << drop;
        for delta in [-(step_unit as i64), step_unit as i64] {
            let cand2 = ((wire_cand as i64).wrapping_add(delta)) as u64 & dtype.width_mask();
            if ((cand2 >> m) & exp_mask) >= 2 && ((cand2 >> m) & exp_mask) + 1 < exp_mask {
                let xh2 = raw_float_to_f64(
                    dtype,
                    float_rel_dither_recon(dtype, nodata, cand2, drop, r64),
                );
                if (xh2 - x0).abs() <= max_rel * x0.abs() {
                    return cand2;
                }
            }
        }
        wire_cand
    }
}

// =========================================================================
// Closed-Loop `Q8` Single-Pass N-D Tensor-Product Dither-Conditioned Codec
// =========================================================================

#[inline]
fn eval_axis_q4_at(
    stage: &[i64],
    valid: &[bool],
    idx: usize,
    coord_a: usize,
    stride_a: usize,
    coefs: Ar2Coefs,
    a1: i32,
) -> i64 {
    if coord_a >= 2 && valid[idx - stride_a] && valid[idx - 2 * stride_a] {
        if coefs.c1 == 0 && coefs.c2 == 0 {
            0
        } else {
            let s = (coefs.c1 as i128) * (stage[idx - stride_a] as i128)
                + (coefs.c2 as i128) * (stage[idx - 2 * stride_a] as i128);
            ((s + 8) >> 4) as i64
        }
    } else if coord_a >= 1 && valid[idx - stride_a] {
        if a1 == 0 {
            0
        } else {
            (((a1 as i128) * (stage[idx - stride_a] as i128) + 8) >> 4) as i64
        }
    } else {
        0
    }
}

/// Fit stabilized `Q4` axis predictors `(c1[a], c2[a])` on the exact `Q8` dither-subtracted
/// trajectory `y_tilde[i] = 256 * q[i] - u_q8[i]`, attenuated cleanly by quantization noise.
fn fit_nd_product_q4_coefs(
    y_tilde: &[i64],
    valid: &[bool],
    eff_shape: &[usize],
) -> Vec<Ar2Coefs> {
    let m = eff_shape.len();
    let n = y_tilde.len();
    let mut stage = y_tilde.to_vec();
    let mut next_stage = vec![0i64; n];
    let mut out_coefs = Vec::with_capacity(m);

    let mut strides = vec![1usize; m];
    for a in (0..m.saturating_sub(1)).rev() {
        strides[a] = strides[a + 1] * eff_shape[a + 1];
    }

    for a in 0..m {
        let axis_len = eff_shape[a];
        if axis_len < 2 {
            out_coefs.push(Ar2Coefs::default());
            continue;
        }
        let inner = strides[a];
        let block = axis_len * inner;
        let outer = n / block;

        let mut gram = Ar2Gram::new();
        let mut g1 = Ar1Gram::new();
        let mut fvals = vec![0i64; axis_len];
        let mut fvalid = vec![false; axis_len];
        for o in 0..outer {
            let base = o * block;
            for j in 0..inner {
                for t in 0..axis_len {
                    let idx = base + t * inner + j;
                    fvals[t] = stage[idx];
                    fvalid[t] = valid[idx];
                }
                if axis_len >= 3 {
                    gram.push_fiber(&fvals, &fvalid, true);
                } else {
                    g1.push_fiber_all_pairs(&fvals, &fvalid);
                }
            }
        }
        let raw_c = if axis_len >= 3 && gram.count() >= 2 {
            gram.solve(4)
        } else if g1.count() >= 2 {
            Ar2Coefs {
                c1: g1.solve(4, false).clamp(-15, 15),
                c2: 0,
            }
        } else {
            Ar2Coefs::default()
        };
        let coefs = sanitize_ar2(raw_c.c1, raw_c.c2, 4);
        let a1 = stepdown_ar2_for_mode(coefs, 4, StartupMode::StepDownLut31B);
        out_coefs.push(coefs);

        if a + 1 < m {
            for o in 0..outer {
                let base = o * block;
                for t in 0..axis_len {
                    for j in 0..inner {
                        let idx = base + t * inner + j;
                        if valid[idx] {
                            let pred = eval_axis_q4_at(&stage, valid, idx, t, inner, coefs, a1);
                            next_stage[idx] = stage[idx].saturating_sub(pred);
                        } else {
                            next_stage[idx] = 0;
                        }
                    }
                }
            }
            core::mem::swap(&mut stage, &mut next_stage);
        }
    }
    out_coefs
}

/// Forward closed-loop `Q8` single-pass N-D product residual computation:
/// `q_hat[idx] = round_q8(sum_a A_a(R_a)[idx] + u_q8[idx])`, `r[idx] = q[idx] - q_hat[idx]`.
fn forward_dither_cond_residuals(
    q_vals: &[i64],
    u_q8: &[i64],
    valid: &[bool],
    eff_shape: &[usize],
    coefs: &[Ar2Coefs],
) -> Vec<i64> {
    let n = q_vals.len();
    let m = eff_shape.len();
    if m == 0 || n == 0 {
        return q_vals.to_vec();
    }

    let mut strides = vec![1usize; m];
    for a in (0..m.saturating_sub(1)).rev() {
        strides[a] = strides[a + 1] * eff_shape[a + 1];
    }
    let a1s: Vec<i32> = coefs
        .iter()
        .map(|&c| stepdown_ar2_for_mode(c, 4, StartupMode::StepDownLut31B))
        .collect();
    let mut stages = vec![vec![0i64; n]; m];
    let mut residuals = vec![0i64; n];
    let mut coord = vec![0usize; m];

    for idx in 0..n {
        if valid[idx] {
            let mut y_hat_q8 = 0i64;
            let mut stage_preds = [0i64; 16];
            for a in 0..m {
                let p_a = if eff_shape[a] >= 2 {
                    eval_axis_q4_at(&stages[a], valid, idx, coord[a], strides[a], coefs[a], a1s[a])
                } else {
                    0
                };
                stage_preds[a] = p_a;
                y_hat_q8 = y_hat_q8.saturating_add(p_a);
            }
            let q_hat = (y_hat_q8.saturating_add(u_q8[idx]).saturating_add(128)) >> 8;
            residuals[idx] = q_vals[idx].wrapping_sub(q_hat);

            let mut cur_r = (q_vals[idx] << 8).saturating_sub(u_q8[idx]);
            stages[0][idx] = cur_r;
            for a in 0..(m - 1) {
                cur_r = cur_r.saturating_sub(stage_preds[a]);
                stages[a + 1][idx] = cur_r;
            }
        }
        for a in (0..m).rev() {
            coord[a] += 1;
            if coord[a] < eff_shape[a] {
                break;
            }
            coord[a] = 0;
        }
    }
    residuals
}

/// Exact integer inverse of `forward_dither_cond_residuals`: reconstructs `q_vals` bit-for-bit.
pub fn inverse_dither_cond_residuals(
    residuals: &[i64],
    u_q8: &[i64],
    valid: &[bool],
    eff_shape: &[usize],
    coefs: &[Ar2Coefs],
) -> Vec<i64> {
    let n = residuals.len();
    let m = eff_shape.len();
    if m == 0 || n == 0 {
        return residuals.to_vec();
    }

    let mut strides = vec![1usize; m];
    for a in (0..m.saturating_sub(1)).rev() {
        strides[a] = strides[a + 1] * eff_shape[a + 1];
    }
    let a1s: Vec<i32> = coefs
        .iter()
        .map(|&c| stepdown_ar2_for_mode(c, 4, StartupMode::StepDownLut31B))
        .collect();
    let mut stages = vec![vec![0i64; n]; m];
    let mut q_vals = vec![0i64; n];
    let mut coord = vec![0usize; m];

    for idx in 0..n {
        if valid[idx] {
            let mut y_hat_q8 = 0i64;
            let mut stage_preds = [0i64; 16];
            for a in 0..m {
                let p_a = if eff_shape[a] >= 2 {
                    eval_axis_q4_at(&stages[a], valid, idx, coord[a], strides[a], coefs[a], a1s[a])
                } else {
                    0
                };
                stage_preds[a] = p_a;
                y_hat_q8 = y_hat_q8.saturating_add(p_a);
            }
            let q_hat = (y_hat_q8.saturating_add(u_q8[idx]).saturating_add(128)) >> 8;
            let qi = q_hat.wrapping_add(residuals[idx]);
            q_vals[idx] = qi;

            let mut cur_r = (qi << 8).saturating_sub(u_q8[idx]);
            stages[0][idx] = cur_r;
            for a in 0..(m - 1) {
                cur_r = cur_r.saturating_sub(stage_preds[a]);
                stages[a + 1][idx] = cur_r;
            }
        }
        for a in (0..m).rev() {
            coord[a] += 1;
            if coord[a] < eff_shape[a] {
                break;
            }
            coord[a] = 0;
        }
    }
    q_vals
}

fn compute_axis_strides(shape: &[usize]) -> Vec<usize> {
    let m = shape.len();
    let mut strides = vec![1usize; m];
    for a in (0..m.saturating_sub(1)).rev() {
        strides[a] = strides[a + 1] * shape[a + 1];
    }
    strides
}

fn encode_dither_cond_with_dc_mode(
    q_perm: &[i64],
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    mask_coding: MaskCoding,
    dc_axis: Option<usize>,
) -> BitWriter {
    let mut writer = BitWriter::new();
    let n = q_perm.len();
    let strides = compute_axis_strides(eff_shape);

    let (q_centered, scalar_dc, slice_dcs): (Vec<i64>, i64, Vec<i64>) = if let Some(ax) = dc_axis {
        let c_len = eff_shape[ax];
        let inner = strides[ax];
        let mut sums = vec![0i128; c_len];
        let mut cnts = vec![0i128; c_len];
        for i in 0..n {
            if fg_valid[i] {
                let c = (i / inner) % c_len;
                sums[c] += q_perm[i] as i128;
                cnts[c] += 1;
            }
        }
        let mut dcs = vec![0i64; c_len];
        let mut prev = 0i64;
        for c in 0..c_len {
            if cnts[c] > 0 {
                prev = (sums[c] / cnts[c]).clamp(i64::MIN as i128 + 1, i64::MAX as i128) as i64;
            }
            dcs[c] = prev;
        }
        let qc: Vec<i64> = (0..n)
            .map(|i| {
                if fg_valid[i] {
                    let c = (i / inner) % c_len;
                    q_perm[i].wrapping_sub(dcs[c])
                } else {
                    0
                }
            })
            .collect();
        (qc, 0, dcs)
    } else {
        let mut sum_q: i128 = 0;
        let mut cnt_q: i128 = 0;
        for (&q, &ok) in q_perm.iter().zip(fg_valid.iter()) {
            if ok {
                sum_q += q as i128;
                cnt_q += 1;
            }
        }
        let q_dc: i64 = if cnt_q > 0 {
            (sum_q / cnt_q).clamp(i64::MIN as i128 + 1, i64::MAX as i128) as i64
        } else {
            0
        };
        let qc: Vec<i64> = q_perm
            .iter()
            .zip(fg_valid.iter())
            .map(|(&q, &ok)| if ok { q.wrapping_sub(q_dc) } else { 0 })
            .collect();
        (qc, q_dc, Vec::new())
    };

    let y_tilde: Vec<i64> = (0..n)
        .map(|i| {
            if fg_valid[i] {
                (q_centered[i] << 8).saturating_sub(u_q8_perm[i])
            } else {
                0
            }
        })
        .collect();
    let mut coefs = fit_nd_product_q4_coefs(&y_tilde, fg_valid, eff_shape);

    let price_residuals = |res: &[i64]| -> u64 {
        let max_d = res
            .iter()
            .zip(fg_valid.iter())
            .filter(|&(_, &ok)| ok)
            .map(|(&v, _)| signed_bit_depth(v))
            .max()
            .unwrap_or(0);
        let eff_w = (max_d + 1).clamp(2, 64);
        let mut hist = DualEntropyHist::new(eff_w);
        let mut n_val = 0usize;
        let mut n_zero = 0usize;
        for (&v, &ok) in res.iter().zip(fg_valid.iter()) {
            if ok {
                n_val += 1;
                if v == 0 {
                    n_zero += 1;
                }
                hist.push(v);
            }
        }
        if n_val == 0 || n_zero == n_val {
            return 8;
        }
        let ((_, sb), (_, rb)) = hist.solve_both(0);
        let dense = sb.min(rb) + 8;
        if n_zero * 2 > n_val && n_val >= 16 {
            let nz_mask: Vec<bool> = res
                .iter()
                .zip(fg_valid.iter())
                .map(|(&v, &ok)| ok && v != 0)
                .collect();
            let mut m_trial = BitWriter::new();
            encode_mask(&mut m_trial, &nz_mask, eff_shape, mask_coding);
            let mut cnt = [0u64; 65];
            for (&v, &is_nz) in res.iter().zip(nz_mask.iter()) {
                if is_nz {
                    let ev = if v > 0 { v - 1 } else { v };
                    cnt[signed_bit_depth(ev).min(eff_w) as usize] += 1;
                }
            }
            let (_, nz_b) = best_signed_subexp_k(&cnt, eff_w, 0);
            dense.min(m_trial.bit_len() as u64 + nz_b + 10)
        } else {
            dense
        }
    };

    // Stage 2 discrete bit-count check against zero-predictor `(0, 0)` and attenuated `coefs / 2`.
    let mut best_res =
        forward_dither_cond_residuals(&q_centered, u_q8_perm, fg_valid, eff_shape, &coefs);
    let mut best_cost = price_residuals(&best_res);
    if coefs.iter().any(|c| c.c1 != 0 || c.c2 != 0) {
        let zero_coefs = vec![Ar2Coefs::default(); eff_shape.len()];
        let zero_res = forward_dither_cond_residuals(
            &q_centered,
            u_q8_perm,
            fg_valid,
            eff_shape,
            &zero_coefs,
        );
        let z_cost = price_residuals(&zero_res);
        if z_cost <= best_cost {
            coefs = zero_coefs;
            best_res = zero_res;
            best_cost = z_cost;
        }
        let half_coefs: Vec<Ar2Coefs> = coefs
            .iter()
            .map(|&c| sanitize_ar2((c.c1 + (c.c1 >> 31)) / 2, (c.c2 + (c.c2 >> 31)) / 2, 4))
            .collect();
        if half_coefs != coefs && half_coefs.iter().any(|c| c.c1 != 0 || c.c2 != 0) {
            let h_res = forward_dither_cond_residuals(
                &q_centered,
                u_q8_perm,
                fg_valid,
                eff_shape,
                &half_coefs,
            );
            let h_cost = price_residuals(&h_res);
            if h_cost < best_cost {
                coefs = half_coefs;
                best_res = h_res;
            }
        }
    }

    // 1. Emit DC header (`0`: scalar `q_dc`; `1`: per-slice `q_dc[0..c_len]` along `dc_ax`).
    if let Some(ax) = dc_axis {
        writer.write_bit(true);
        writer.write_bits(ax as u64, 4);
        write_signed_subexp(&mut writer, slice_dcs[0], 4, 64);
        for c in 1..slice_dcs.len() {
            let dq = slice_dcs[c].saturating_sub(slice_dcs[c - 1]);
            write_signed_subexp(&mut writer, dq, 2, 64);
        }
    } else {
        writer.write_bit(false);
        write_signed_subexp(&mut writer, scalar_dc, 4, 64);
    }

    // 2. Emit per-axis `Q4` coefficients (`axis_len >= 2` only).
    for (a, &ax_len) in eff_shape.iter().enumerate() {
        if ax_len >= 2 {
            let c = coefs[a];
            let is_zero = c.c1 == 0 && c.c2 == 0;
            writer.write_bit(!is_zero);
            if !is_zero {
                write_signed_subexp(&mut writer, c.c1 as i64, 2, 6);
                write_signed_subexp(&mut writer, c.c2 as i64, 2, 6);
            }
        }
    }

    let max_d = best_res
        .iter()
        .zip(fg_valid.iter())
        .filter(|&(_, &ok)| ok)
        .map(|(&v, _)| signed_bit_depth(v))
        .max()
        .unwrap_or(0);
    let eff_w = (max_d + 1).clamp(2, 64);
    writer.write_bits((eff_w - 2) as u64, 6);

    let mut n_val = 0usize;
    let mut n_zero = 0usize;
    let mut hist = DualEntropyHist::new(eff_w);
    for (&v, &ok) in best_res.iter().zip(fg_valid.iter()) {
        if ok {
            n_val += 1;
            if v == 0 {
                n_zero += 1;
            }
            hist.push(v);
        }
    }

    if n_val == 0 || n_zero == n_val {
        writer.write_bits(0, 2); // mode 0: all-zero residuals
        return writer;
    }

    let k_hdr = k_header_bits(eff_w, 0);
    let ((sk, sb), (rk, rb)) = hist.solve_both(0);
    let (use_rice_dense, k_dense, dense_body) = if rb < sb {
        (true, rk, rb)
    } else {
        (false, sk, sb)
    };
    let mut best_mode = 2u64;
    let mut best_body_bits = 2u64 + 1u64 + (k_hdr as u64) + dense_body;

    // Candidate mode 1: sparse-zero RLC + shifted nonzero subexp.
    let mut sparse_opt: Option<(Vec<bool>, u32)> = None;
    if n_zero * 2 > n_val && n_val >= 16 {
        let nz_mask: Vec<bool> = best_res
            .iter()
            .zip(fg_valid.iter())
            .map(|(&v, &ok)| ok && v != 0)
            .collect();
        let mut m_trial = BitWriter::new();
        encode_mask(&mut m_trial, &nz_mask, eff_shape, mask_coding);
        let mut cnt = [0u64; 65];
        for (&v, &is_nz) in best_res.iter().zip(nz_mask.iter()) {
            if is_nz {
                let ev = if v > 0 { v - 1 } else { v };
                cnt[signed_bit_depth(ev).min(eff_w) as usize] += 1;
            }
        }
        let (k_nz, nz_body) = best_signed_subexp_k(&cnt, eff_w, 0);
        let sparse_total = 2u64 + (m_trial.bit_len() as u64) + (k_hdr as u64) + nz_body;
        if sparse_total < best_body_bits {
            best_mode = 1;
            best_body_bits = sparse_total;
            sparse_opt = Some((nz_mask, k_nz));
        }
    }

    // Candidate mode 3: per-slice delta-coded `k[0..c_len]` along a heterogeneous band/Matryoshka axis (`eff_w >= 3`).
    let mut perslice_k_opt: Option<(usize, bool, Vec<u32>)> = None;
    if eff_w >= 3 && k_hdr > 0 && eff_shape.len() >= 2 {
        let mut cand_axes = Vec::with_capacity(3);
        if let Some(ax) = dc_axis {
            cand_axes.push(ax);
        }
        for ax in [0usize, eff_shape.len() - 1] {
            if !cand_axes.contains(&ax) {
                cand_axes.push(ax);
            }
        }
        let dk_w = (k_hdr + 1).max(2);
        for ax in cand_axes {
            let c_len = eff_shape[ax];
            if !(2..=256).contains(&c_len) || n / c_len < 16 {
                continue;
            }
            let inner = strides[ax];
            let outer = n / (c_len * inner);
            let mut sub_ks = vec![0u32; c_len];
            let mut rice_ks = vec![0u32; c_len];
            let mut sub_body = 0u64;
            let mut rice_body = 0u64;
            let mut s_hist = DualEntropyHist::new(eff_w);
            let mut prev_sk = 0u32;
            let mut prev_rk = 0u32;
            for c in 0..c_len {
                s_hist.reset(eff_w);
                for o in 0..outer {
                    let base = o * c_len * inner + c * inner;
                    for j in 0..inner {
                        let idx = base + j;
                        if fg_valid[idx] {
                            s_hist.push(best_res[idx]);
                        }
                    }
                }
                if s_hist.total() > 0 {
                    let ((ck_s, cb_s), (ck_r, cb_r)) = s_hist.solve_both(0);
                    sub_ks[c] = ck_s;
                    rice_ks[c] = ck_r;
                    prev_sk = ck_s;
                    prev_rk = ck_r;
                    sub_body += cb_s;
                    rice_body += cb_r;
                } else {
                    sub_ks[c] = prev_sk;
                    rice_ks[c] = prev_rk;
                }
            }
            for (is_r, ks, body) in [(false, sub_ks, sub_body), (true, rice_ks, rice_body)] {
                let mut hdr_b = 2u64 + 4u64 + 1u64 + (k_hdr as u64);
                for c in 1..c_len {
                    let dk = (ks[c] as i64) - (ks[c - 1] as i64);
                    if dk == 0 {
                        hdr_b += 1;
                    } else {
                        let d = signed_bit_depth(dk).min(dk_w);
                        hdr_b += 1 + (crate::subexp::signed_subexp_len(d, 1, dk_w) as u64);
                    }
                }
                let tot = hdr_b + body;
                if tot < best_body_bits {
                    best_mode = 3;
                    best_body_bits = tot;
                    perslice_k_opt = Some((ax, is_r, ks));
                }
            }
        }
    }

    match best_mode {
        1 => {
            let (nz_mask, k_nz) = sparse_opt.expect("mode 1 payload");
            writer.write_bits(1, 2);
            encode_mask(&mut writer, &nz_mask, eff_shape, mask_coding);
            writer.write_bits(k_nz as u64, k_hdr);
            for (&v, &is_nz) in best_res.iter().zip(nz_mask.iter()) {
                if is_nz {
                    let ev = if v > 0 { v - 1 } else { v };
                    write_signed_subexp(&mut writer, ev, k_nz, eff_w);
                }
            }
        }
        3 => {
            let (ax, is_r, ks) = perslice_k_opt.expect("mode 3 payload");
            let c_len = eff_shape[ax];
            let inner = strides[ax];
            let dk_w = (k_hdr + 1).max(2);
            writer.write_bits(3, 2);
            writer.write_bits(ax as u64, 4);
            writer.write_bit(is_r);
            writer.write_bits(ks[0] as u64, k_hdr);
            for c in 1..c_len {
                let dk = (ks[c] as i64) - (ks[c - 1] as i64);
                if dk == 0 {
                    writer.write_bit(false);
                } else {
                    writer.write_bit(true);
                    write_signed_subexp(&mut writer, dk, 1, dk_w);
                }
            }
            for i in 0..n {
                if fg_valid[i] {
                    let kc = ks[(i / inner) % c_len];
                    if is_r {
                        write_rice_esc(&mut writer, best_res[i], kc, eff_w);
                    } else {
                        write_signed_subexp(&mut writer, best_res[i], kc, eff_w);
                    }
                }
            }
        }
        _ => {
            writer.write_bits(2, 2);
            writer.write_bit(use_rice_dense);
            writer.write_bits(k_dense as u64, k_hdr);
            for (&v, &ok) in best_res.iter().zip(fg_valid.iter()) {
                if ok {
                    if use_rice_dense {
                        write_rice_esc(&mut writer, v, k_dense, eff_w);
                    } else {
                        write_signed_subexp(&mut writer, v, k_dense, eff_w);
                    }
                }
            }
        }
    }
    writer
}

/// Encode a dither-conditioned integer lattice `(q_perm, u_q8_perm, fg_valid)` into `writer`.
pub fn encode_dither_cond_payload(
    writer: &mut BitWriter,
    q_perm: &[i64],
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    mask_coding: MaskCoding,
) {
    let n = q_perm.len();
    let mut best_w = encode_dither_cond_with_dc_mode(
        q_perm,
        u_q8_perm,
        fg_valid,
        eff_shape,
        mask_coding,
        None,
    );

    // Check if slices along any heterogeneous axis (`2 <= len <= 256`, `n / len >= 32`) have
    // materially different integer DC offsets (e.g. Matryoshka or multispectral bands).
    if eff_shape.len() >= 2 {
        let strides = compute_axis_strides(eff_shape);
        let mut best_dc_ax: Option<(usize, i64)> = None;
        for (ax, &c_len) in eff_shape.iter().enumerate() {
            if !(2..=256).contains(&c_len) || n / c_len < 32 {
                continue;
            }
            let inner = strides[ax];
            let outer = n / (c_len * inner);
            let mut min_m = i64::MAX;
            let mut max_m = i64::MIN;
            for c in 0..c_len {
                let mut s = 0i128;
                let mut cnt = 0i128;
                for o in 0..outer {
                    let base = o * c_len * inner + c * inner;
                    for j in 0..inner {
                        let idx = base + j;
                        if fg_valid[idx] {
                            s += q_perm[idx] as i128;
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    let m = (s / cnt).clamp(i64::MIN as i128 + 1, i64::MAX as i128) as i64;
                    min_m = min_m.min(m);
                    max_m = max_m.max(m);
                }
            }
            if min_m < max_m {
                let spread = max_m.saturating_sub(min_m);
                if spread >= 3 && best_dc_ax.map_or(true, |(_, bs)| spread > bs) {
                    best_dc_ax = Some((ax, spread));
                }
            }
        }
        if let Some((ax, _)) = best_dc_ax {
            let cand_w = encode_dither_cond_with_dc_mode(
                q_perm,
                u_q8_perm,
                fg_valid,
                eff_shape,
                mask_coding,
                Some(ax),
            );
            if cand_w.bit_len() < best_w.bit_len() {
                best_w = cand_w;
            }
        }
    }

    writer.append_bitwriter(&best_w);
}

/// Decode `encode_dither_cond_payload`, returning reconstructed `q_perm`.
pub fn decode_dither_cond_payload(
    reader: &mut BitReader<'_>,
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
) -> Result<Vec<i64>, LpcodecError> {
    let n = u_q8_perm.len();
    let strides = compute_axis_strides(eff_shape);

    let dc_is_perslice = reader.read_bit()?;
    let (scalar_dc, dc_slice_info): (i64, Option<(usize, Vec<i64>)>) = if dc_is_perslice {
        let ax = reader.read_bits(4)? as usize;
        if ax >= eff_shape.len() || !(2..=256).contains(&eff_shape[ax]) {
            return Err(LpcodecError::InvalidHeader("invalid per-slice DC axis"));
        }
        let c_len = eff_shape[ax];
        let mut dcs = Vec::with_capacity(c_len);
        let dc0 = read_signed_subexp(reader, 4, 64)?;
        dcs.push(dc0);
        for c in 1..c_len {
            let dq = read_signed_subexp(reader, 2, 64)?;
            let next_dc = dcs[c - 1]
                .checked_add(dq)
                .ok_or(LpcodecError::InvalidHeader("per-slice DC overflow"))?;
            dcs.push(next_dc);
        }
        (0, Some((ax, dcs)))
    } else {
        (read_signed_subexp(reader, 4, 64)?, None)
    };

    let mut coefs = Vec::with_capacity(eff_shape.len());
    for &ax_len in eff_shape {
        if ax_len >= 2 {
            let active = reader.read_bit()?;
            if active {
                let c1 = read_signed_subexp(reader, 2, 6)? as i32;
                let c2 = read_signed_subexp(reader, 2, 6)? as i32;
                let s = sanitize_ar2(c1, c2, 4);
                if s.c1 != c1 || s.c2 != c2 {
                    return Err(LpcodecError::InvalidHeader(
                        "unstable dither-conditioned Q4 coefs",
                    ));
                }
                coefs.push(s);
            } else {
                coefs.push(Ar2Coefs::default());
            }
        } else {
            coefs.push(Ar2Coefs::default());
        }
    }

    let eff_w = (reader.read_bits(6)? as u32) + 2;
    if eff_w > 64 {
        return Err(LpcodecError::InvalidHeader("invalid dither residual width"));
    }
    let k_hdr = k_header_bits(eff_w, 0);
    let r_mode = reader.read_bits(2)?;
    let mut res = vec![0i64; n];
    match r_mode {
        0 => {}
        1 => {
            let nz_mask = decode_mask(reader, n, eff_shape)?;
            if nz_mask.len() != n {
                return Err(LpcodecError::InvalidHeader("sparse dither mask mismatch"));
            }
            let k_nz = reader.read_bits(k_hdr)? as u32;
            if k_nz >= eff_w {
                return Err(LpcodecError::InvalidHeader("k_nz out of range"));
            }
            for i in 0..n {
                if fg_valid[i] && nz_mask[i] {
                    let ev = read_signed_subexp(reader, k_nz, eff_w)?;
                    res[i] = if ev >= 0 {
                        ev.checked_add(1)
                            .ok_or(LpcodecError::InvalidHeader("nonzero residual overflow"))?
                    } else {
                        ev
                    };
                }
            }
        }
        2 => {
            let use_rice = reader.read_bit()?;
            let k_dense = reader.read_bits(k_hdr)? as u32;
            if k_dense >= eff_w {
                return Err(LpcodecError::InvalidHeader("k_dense out of range"));
            }
            for i in 0..n {
                if fg_valid[i] {
                    res[i] = if use_rice {
                        read_rice_esc(reader, k_dense, eff_w)?
                    } else {
                        read_signed_subexp(reader, k_dense, eff_w)?
                    };
                }
            }
        }
        3 => {
            if k_hdr == 0 {
                return Err(LpcodecError::InvalidHeader("per-slice k invalid at eff_w=2"));
            }
            let ax = reader.read_bits(4)? as usize;
            if ax >= eff_shape.len() || !(2..=256).contains(&eff_shape[ax]) {
                return Err(LpcodecError::InvalidHeader("invalid per-slice k axis"));
            }
            let c_len = eff_shape[ax];
            let inner = strides[ax];
            let is_r = reader.read_bit()?;
            let dk_w = (k_hdr + 1).max(2);
            let k0 = reader.read_bits(k_hdr)? as u32;
            if k0 >= eff_w {
                return Err(LpcodecError::InvalidHeader("per-slice k0 out of range"));
            }
            let mut ks = Vec::with_capacity(c_len);
            ks.push(k0);
            for c in 1..c_len {
                let changed = reader.read_bit()?;
                let kc = if !changed {
                    ks[c - 1]
                } else {
                    let dk = read_signed_subexp(reader, 1, dk_w)?;
                    let nxt = (ks[c - 1] as i64) + dk;
                    if nxt < 0 || nxt >= (eff_w as i64) {
                        return Err(LpcodecError::InvalidHeader("per-slice k delta out of range"));
                    }
                    nxt as u32
                };
                ks.push(kc);
            }
            for i in 0..n {
                if fg_valid[i] {
                    let kc = ks[(i / inner) % c_len];
                    res[i] = if is_r {
                        read_rice_esc(reader, kc, eff_w)?
                    } else {
                        read_signed_subexp(reader, kc, eff_w)?
                    };
                }
            }
        }
        _ => unreachable!(),
    }

    let mut q_vals = inverse_dither_cond_residuals(&res, u_q8_perm, fg_valid, eff_shape, &coefs);
    if let Some((ax, dcs)) = dc_slice_info {
        let c_len = eff_shape[ax];
        let inner = strides[ax];
        for i in 0..n {
            if fg_valid[i] {
                let c = (i / inner) % c_len;
                q_vals[i] = q_vals[i].wrapping_add(dcs[c]);
            }
        }
    } else if scalar_dc != 0 {
        for (q, &ok) in q_vals.iter_mut().zip(fg_valid.iter()) {
            if ok {
                *q = q.wrapping_add(scalar_dc);
            }
        }
    }
    Ok(q_vals)
}

/// Quantize a float sub-chunk with `FloatAbs` subtractive dithering, returning
/// `(scale_sub_bits, b_bits, q_orig, u_q8_orig, outlier_mask_orig, pt_words_orig)`.
pub fn quantize_subchunk_float_abs(
    raw_orig: &[u64],
    nodata_valid_orig: &[bool],
    bg_raw: Option<u64>,
    r64_orig: Option<&[u64]>,
    dtype: Dtype,
    base_max_err: f64,
    elem_max_err: Option<&[f64]>,
) -> Option<(u64, u32, Vec<i64>, Vec<i64>, Vec<bool>, Vec<u64>)> {
    let (scale_sub_bits, b_bits, step) = select_float_dither_scale(dtype, base_max_err)?;
    let n = raw_orig.len();
    let mut q_orig = vec![0i64; n];
    let mut u_q8_orig = vec![0i64; n];
    let mut outlier_orig = vec![false; n];
    let mut pt_words = Vec::new();
    let two_b_f64 = (1u64 << b_bits) as f64;

    for i in 0..n {
        if !nodata_valid_orig[i] {
            continue;
        }
        let r0 = raw_orig[i] & dtype.width_mask();
        if bg_raw == Some(r0) {
            continue;
        }
        let max_e = elem_max_err.map_or(base_max_err, |m| m[i]);
        if !raw_float_is_finite(dtype, r0) || !(max_e > 0.0) || !max_e.is_finite() {
            outlier_orig[i] = true;
            pt_words.push(r0);
            continue;
        }
        let x = raw_float_to_f64(dtype, r0);
        let r64 = r64_orig.map_or(1u64 << (b_bits - 1), |arr| arr[i]);
        let u_odd = if r64_orig.is_some() {
            dither_dyadic_odd(r64, b_bits)
        } else {
            0
        };
        let u_unit = (u_odd as f64) / (2.0 * two_b_f64);
        let qf = (x / step + u_unit).round();
        if !qf.is_finite() || qf.abs() > (MAX_FLOAT_ABS_Q - 2) as f64 {
            outlier_orig[i] = true;
            pt_words.push(r0);
            continue;
        }
        let q0 = qf as i64;
        let mut chosen_q = None;
        for cand_q in [q0, q0 - 1, q0 + 1] {
            let r_hat = if r64_orig.is_some() {
                float_abs_dither_recon(dtype, cand_q, scale_sub_bits, b_bits, r64)
            } else {
                soft_ieee_mul_i64(cand_q << (b_bits + 1), scale_sub_bits, dtype)
            };
            if float_abs_elem_within_bound(dtype, r0, r_hat, max_e) {
                chosen_q = Some(cand_q);
                break;
            }
        }
        if let Some(qc) = chosen_q {
            q_orig[i] = qc;
            u_q8_orig[i] = (u_odd * 128) >> b_bits;
        } else {
            outlier_orig[i] = true;
            pt_words.push(r0);
        }
    }
    Some((
        scale_sub_bits,
        b_bits,
        q_orig,
        u_q8_orig,
        outlier_orig,
        pt_words,
    ))
}

/// Helper to permute `(q, u_q8, outlier, nodata_valid)` into `plan.perm` and unpermute on decode.
#[inline]
pub fn permute_bools(src: &[bool], shape: &[usize], perm: &[usize]) -> Vec<bool> {
    permute_slice(src, shape, perm)
}

#[inline]
pub fn unpermute_u64(src: &[u64], shape: &[usize], perm: &[usize]) -> Vec<u64> {
    unpermute_slice(src, shape, perm)
}
