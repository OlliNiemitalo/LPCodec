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
use crate::nd::Effort;
use crate::ols::{Ar1Gram, Ar2Gram};
use crate::order::{ permute_slice, unpermute_slice };
use crate::predictor::{Ar2Coefs, StartupMode, sanitize_ar2, stepdown_ar2_for_mode};
use crate::quant::{
    Tolerance, canonicalize_float_zero_raw, float_abs_elem_within_bound,
    int_odd_step_for_max_error,
};
use crate::subexp::{
    DualEntropyHist, best_signed_subexp_k, best_unsigned_subexp_k, k_header_bits, read_rice_esc,
    read_signed_subexp, read_unsigned_subexp, signed_bit_depth, unsigned_bit_depth, write_rice_esc,
    write_signed_subexp, write_unsigned_subexp,
};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// Accumulated diagnostic comparison of `LPCodecD` (`PIPE`/dense/sparse) residual coding against
/// causal 16-bucket Krichevsky–Trofimov (`KT`) adaptive range coding and oracle conditional entropy.
#[derive(Debug, Clone, Copy, Default)]
pub struct PipeEntropyAudit {
    pub subchunks: u64,
    pub valid_elems: u64,
    pub pipe_chosen_tiles: u64,
    pub kt_won_tiles: u64,
    pub actual_payload_bits: u64,
    pub actual_res_bits: u64,
    /// Exact 1-bit-gated hybrid (`min(LPCodecD_res, KT_Rng16) + 1` bit per coarse tile).
    pub gated_kt_res_bits: f64,
    /// Unreachable 1-bit-gated oracle 16-bucket conditional Shannon entropy `min(LPCodecD_res, Oracle_Cond16)`.
    pub gated_oracle_res_bits: f64,
    /// Unconditioned per-tile scalar Shannon entropy `H(R)`.
    pub uncond_shannon_res_bits: f64,
}

static PIPE_AUDIT_ENABLED: AtomicBool = AtomicBool::new(false);
static PIPE_AUDIT_ACC: Mutex<PipeEntropyAudit> = Mutex::new(PipeEntropyAudit {
    subchunks: 0,
    valid_elems: 0,
    pipe_chosen_tiles: 0,
    kt_won_tiles: 0,
    actual_payload_bits: 0,
    actual_res_bits: 0,
    gated_kt_res_bits: 0.0,
    gated_oracle_res_bits: 0.0,
    uncond_shannon_res_bits: 0.0,
});

/// Run `f` while accumulating exact per-tile `PIPE` vs. 16-bucket range-coding conditional entropy bounds.
pub fn with_pipe_entropy_audit<R>(f: impl FnOnce() -> R) -> (R, PipeEntropyAudit) {
    if let Ok(mut g) = PIPE_AUDIT_ACC.lock() {
        *g = PipeEntropyAudit::default();
    }
    PIPE_AUDIT_ENABLED.store(true, Ordering::SeqCst);
    let out = f();
    PIPE_AUDIT_ENABLED.store(false, Ordering::SeqCst);
    let audit = PIPE_AUDIT_ACC.lock().map(|g| *g).unwrap_or_default();
    (out, audit)
}

#[derive(Clone, Copy, Default)]
struct PipeTileAudit {
    valid_elems: u64,
    chose_pipe: bool,
    kt_won: bool,
    payload_bits: u64,
    res_bits: u64,
    gated_kt_bits: f64,
    gated_oracle_bits: f64,
    uncond_bits: f64,
}

fn compute_tile_pipe_audit(
    res: &[i64],
    d_bound: &[u8],
    flip_neg: &[bool],
    fg_valid: &[bool],
    eff_w: u32,
    payload_bits: u64,
    hdr_bits: u64,
    chose_pipe: bool,
) -> PipeTileAudit {
    // 9-symbol alphabet per bucket: `r_ori in -3..=4` mapped to `0..=7`, plus `8 = escape` (paying optimal Subexp tail).
    const ALPHA: usize = 9;
    let mut bucket_cnt = [[0u64; ALPHA]; 16];
    let mut bucket_tot = [0u64; 16];
    let mut esc_dcnt = [0u64; 65];
    let mut n_esc = 0u64;
    let mut uncond_map = std::collections::BTreeMap::<i64, u64>::new();
    let mut valid_elems = 0u64;
    let mut kt_bits = 0.0f64;

    for i in 0..res.len() {
        if !fg_valid[i] {
            continue;
        }
        valid_elems += 1;
        let r = res[i];
        *uncond_map.entry(r).or_insert(0) += 1;
        let b = (d_bound[i].min(127) >> 3) as usize;
        let r_ori = if flip_neg[i] { r.wrapping_neg() } else { r };
        let sym = if (-3..=4).contains(&r_ori) {
            (r_ori + 3) as usize
        } else {
            esc_dcnt[signed_bit_depth(r_ori).min(eff_w) as usize] += 1;
            n_esc += 1;
            8usize
        };
        let num = (bucket_cnt[b][sym] as f64) + 0.5;
        let den = (bucket_tot[b] as f64) + (ALPHA as f64) * 0.5;
        kt_bits -= (num / den).log2();
        bucket_cnt[b][sym] += 1;
        bucket_tot[b] += 1;
    }

    let escape_extra_bits = if n_esc > 0 {
        let (_, eb) = best_signed_subexp_k(&esc_dcnt, eff_w, 0);
        (k_header_bits(eff_w, 0) as f64) + (eb as f64)
    } else {
        0.0
    };

    if valid_elems > 0 {
        kt_bits += 16.0 + escape_extra_bits; // 2-byte range-coder state flush + escape suffixes
    }

    let mut oracle_cond = escape_extra_bits;
    for b in 0..16 {
        let tot = bucket_tot[b];
        if tot == 0 {
            continue;
        }
        let tf = tot as f64;
        for s in 0..ALPHA {
            let c = bucket_cnt[b][s];
            if c > 0 {
                let cf = c as f64;
                oracle_cond -= cf * (cf / tf).log2();
            }
        }
    }

    let mut uncond_b = 0.0f64;
    if valid_elems > 0 {
        let vf = valid_elems as f64;
        for &c in uncond_map.values() {
            let cf = c as f64;
            uncond_b -= cf * (cf / vf).log2();
        }
    }

    let res_bits = payload_bits.saturating_sub(hdr_bits);
    let gate_bit = if eff_w <= 5 && valid_elems >= 32 { 1.0 } else { 0.0 };
    let (gated_kt_bits, kt_won) = if gate_bit > 0.0 && (kt_bits + 1.0) < (res_bits as f64) {
        (kt_bits + 1.0, true)
    } else {
        ((res_bits as f64) + gate_bit, false)
    };
    let gated_oracle_bits = (res_bits as f64).min(oracle_cond);

    PipeTileAudit {
        valid_elems,
        chose_pipe,
        kt_won,
        payload_bits,
        res_bits,
        gated_kt_bits,
        gated_oracle_bits,
        uncond_bits: uncond_b,
    }
}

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
#[inline(always)]
pub fn int_dither_recon_wide(dtype: Dtype, q: i64, step: u64, d: i64) -> i128 {
    let w = dtype.bit_width();
    if w <= 60 && step >= 1 && step <= (1u64 << 60) {
        let s = step as i64;
        if dtype.is_unsigned_int() {
            let max_u = dtype.width_mask();
            let max_qu = (max_u + step / 2) / step;
            let mid = (max_qu / 2) as i64;
            let qu = q.saturating_add(mid).clamp(-2, (max_qu as i64) + 2);
            return (qu as i128) * (s as i128) - (d as i128);
        } else {
            let half = 1u64 << (w - 1);
            let q_cap = ((half / step) as i64) + 2;
            let qc = q.clamp(-q_cap, q_cap);
            return (qc as i128) * (s as i128) - (d as i128);
        }
    }
    let s = step as i128;
    if dtype.is_unsigned_int() {
        let max_u = dtype.width_mask() as u128;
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

/// Clamped native-`dtype` integer odd-step subtractive dither reconstruction (`1 <= W <= 64`).
#[inline(always)]
pub fn int_dither_recon(dtype: Dtype, q: i64, step: u64, d: i64) -> u64 {
    if step <= 1 {
        return int_signed_to_raw(dtype, q);
    }
    let w = dtype.bit_width();
    if w <= 32 && step <= (1u64 << 32) {
        let s = step as i64;
        if dtype.is_unsigned_int() {
            let max_u = dtype.width_mask();
            let max_qu = (max_u + step / 2) / step;
            let mid = (max_qu / 2) as i64;
            let qu = q.saturating_add(mid).clamp(-2, (max_qu as i64) + 2);
            let v = qu.saturating_mul(s).saturating_sub(d);
            return v.clamp(0, max_u as i64) as u64;
        } else {
            let half = 1i64 << (w - 1);
            let q_cap = (((half as u64) / step) as i64) + 2;
            let qc = q.clamp(-q_cap, q_cap);
            let v = qc.saturating_mul(s).saturating_sub(d);
            return int_signed_to_raw(dtype, v.clamp(-half, half - 1));
        }
    }
    let v = int_dither_recon_wide(dtype, q, step, d);
    if dtype.is_unsigned_int() {
        let max_u = dtype.width_mask() as i128;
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
#[inline(always)]
pub fn quantize_int_odd_step(dtype: Dtype, raw: u64, step: u64, d: i64) -> i64 {
    if step <= 1 {
        return int_raw_to_signed(dtype, raw);
    }
    let w = dtype.bit_width();
    if w <= 60 && step <= (1u64 << 60) {
        let s = step as i64;
        let half = s >> 1;
        if dtype.is_unsigned_int() {
            let max_u = dtype.width_mask();
            let max_qu = (max_u + step / 2) / step;
            let mid = (max_qu / 2) as i64;
            let shifted = ((raw & max_u) as i64) + d;
            let qu = if shifted >= 0 {
                (shifted + half) / s
            } else {
                -((-shifted + half) / s)
            };
            return qu - mid;
        } else {
            let x = int_raw_to_signed(dtype, raw) + d;
            return if x >= 0 {
                (x + half) / s
            } else {
                -((-x + half) / s)
            };
        }
    }
    let s = step as i128;
    if dtype.is_unsigned_int() {
        let max_u = dtype.width_mask() as u128;
        let max_qu = (max_u + (step as u128) / 2) / (step as u128);
        let mid = (max_qu / 2) as i128;
        let shifted = ((raw & dtype.width_mask()) as i128) + (d as i128);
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
// (Track B: `AR(2)` + Shift-Add `EMA(1..3)` + Stage-2 Bit-Count Polish;
//  Track C: Zero-Table `PIPE` 3-Band Dither-Distance RLC + Sign Orientation;
//  Track A: Common-Scale `64`-Element Micro-Block Step Support)
// =========================================================================

const PIPE_RUN_WIDTH: u32 = 20;

/// Per-axis closed-loop dither-conditioned predictor mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DitherAxisPred {
    #[default]
    Zero,
    /// Stabilized `Q4` 2-tap `AR(2)` with `StepDownLut31B` 1-lag boundary startup.
    Ar2(Ar2Coefs),
    /// 1-register shift-add `IMA(1,1)` / steady-state Kalman exponential moving average
    /// (`m_shift in 1..=3`, smoothing window `~3..15` noisy samples with `0` multiplies).
    Ema(u8),
}

/// Scale model mapping quantized indices `q[i]` to common physical `Q8` predictor units and back.
#[derive(Clone, Copy)]
pub enum DitherScaleModel<'a> {
    /// Uniform or per-band `Q8` grid (`y_tilde = (q << 8) - u_q8`).
    UniformQ8,
    /// Float `64`-element half-octave micro-blocks (`shifts[i >> 6] in 0..=15`,
    /// `step_b / base_step ≈ 2^{s_b / 2}` via integer `181/128` odd half-octaves, centered by `fine_dc`).
    FloatMicroblock { shifts: &'a [u8], fine_dc: i64 },
    /// Integer `64`-element micro-blocks (`steps[i >> 6] >= 1`, `d_vec[i]` integer dither, `W <= 48`).
    IntMicroblock {
        dtype: Dtype,
        steps: &'a [u64],
        d_vec: &'a [i64],
        x_dc: i64,
    },
}

struct DitherCondWorkspace {
    stages: Vec<i64>,
    res: Vec<i64>,
    d_bound: Vec<u8>,
    flip_neg: Vec<bool>,
    row_outer_sum: Vec<i64>,
    row_cur: Vec<i64>,
    row_sp: Vec<i64>,
}

impl DitherCondWorkspace {
    fn new(n: usize, eff_shape: &[usize]) -> Self {
        let ndim = eff_shape.len();
        let outer_m = ndim.saturating_sub(1);
        let row_len = eff_shape.last().copied().unwrap_or(1).max(1);
        Self {
            stages: vec![0i64; n * outer_m],
            res: vec![0i64; n],
            d_bound: vec![128u8; n],
            flip_neg: vec![false; n],
            row_outer_sum: vec![0i64; row_len],
            row_cur: vec![0i64; row_len],
            row_sp: vec![0i64; row_len * outer_m.max(1)],
        }
    }
}

#[inline(always)]
fn eval_q4_pair_fast(s1: i64, s2: i64, c1: i32, c2: i32) -> i64 {
    if s1.unsigned_abs() < (1u64 << 52) && s2.unsigned_abs() < (1u64 << 52) {
        ((c1 as i64) * s1 + (c2 as i64) * s2 + 8) >> 4
    } else {
        (((c1 as i128) * (s1 as i128) + (c2 as i128) * (s2 as i128) + 8) >> 4) as i64
    }
}

#[inline(always)]
fn eval_q4_1lag_fast(s1: i64, a1: i32) -> i64 {
    if s1.unsigned_abs() < (1u64 << 52) {
        ((a1 as i64) * s1 + 8) >> 4
    } else {
        (((a1 as i128) * (s1 as i128) + 8) >> 4) as i64
    }
}

#[inline(always)]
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
            eval_q4_pair_fast(
                stage[idx - stride_a],
                stage[idx - 2 * stride_a],
                coefs.c1,
                coefs.c2,
            )
        }
    } else if coord_a >= 1 && valid[idx - stride_a] {
        if a1 == 0 {
            0
        } else {
            eval_q4_1lag_fast(stage[idx - stride_a], a1)
        }
    } else {
        0
    }
}

#[inline]
fn int_microblock_recon_math(dtype: Dtype, qi: i64, step: u64, d: i64) -> i64 {
    if step <= 1 {
        if dtype.is_unsigned_int() {
            int_signed_to_raw(dtype, qi) as i64
        } else {
            qi
        }
    } else {
        let r = int_dither_recon(dtype, qi, step, d);
        if dtype.is_unsigned_int() {
            r as i64
        } else {
            int_raw_to_signed(dtype, r)
        }
    }
}

#[inline(always)]
fn int_microblock_predict_q(
    dtype: Dtype,
    y_hat_q8: i64,
    x_dc: i64,
    step: u64,
    d: i64,
) -> (i64, u8, bool) {
    let w = dtype.bit_width();
    if w <= 48 && step <= (1u64 << 48) {
        let x_cont_q8 = x_dc.saturating_mul(256).saturating_add(y_hat_q8);
        let (dom_lo, dom_hi) = if dtype.is_unsigned_int() {
            (0i64, dtype.width_mask() as i64)
        } else {
            let half = 1i64 << (w - 1);
            (-half, half - 1)
        };
        let x_hat = (x_cont_q8.saturating_add(128) >> 8).clamp(dom_lo, dom_hi);
        let raw_pred = if dtype.is_unsigned_int() {
            x_hat as u64
        } else {
            int_signed_to_raw(dtype, x_hat)
        };
        let q_hat = quantize_int_odd_step(dtype, raw_pred, step, d);
        if step <= 1 {
            return (q_hat, 128, false);
        }
        let center_math = int_dither_recon_wide(dtype, q_hat, step, d) as i64;
        let diff_q8 = x_cont_q8.saturating_sub(center_math.saturating_mul(256));
        let f_q8 = (diff_q8 / (step as i64)).clamp(-128, 127);
        let d_b = (128 - f_q8.abs()) as u8;
        return (q_hat, d_b, f_q8 < 0);
    }
    let x_cont_q8 = (x_dc as i128) * 256 + (y_hat_q8 as i128);
    let (dom_lo, dom_hi): (i128, i128) = if dtype.is_unsigned_int() {
        (0, dtype.width_mask() as i128)
    } else {
        let half = 1i128 << (w - 1);
        (-half, half - 1)
    };
    let x_hat = ((x_cont_q8 + 128) >> 8).clamp(dom_lo, dom_hi);
    let raw_pred = if dtype.is_unsigned_int() {
        x_hat as u64
    } else {
        int_signed_to_raw(dtype, x_hat as i64)
    };
    let q_hat = quantize_int_odd_step(dtype, raw_pred, step, d);
    if step <= 1 {
        return (q_hat, 128, false);
    }
    let center_math = int_dither_recon_wide(dtype, q_hat, step, d);
    let diff_q8 = x_cont_q8 - center_math * 256;
    let f_q8 = (diff_q8 / (step as i128)).clamp(-128, 127) as i64;
    let d_b = (128 - f_q8.abs()) as u8;
    (q_hat, d_b, f_q8 < 0)
}

#[inline]
fn half_octave_mul_q7(sb: u8) -> i128 {
    // `sb = 2*k` -> `128 << k`; `sb = 2*k + 1` -> `181 << k` (`181 / 128 = 1.4140625 ≈ √2`).
    let k = (sb >> 1) as u32;
    let base: i128 = if (sb & 1) == 0 { 128 } else { 181 };
    base << k
}

#[inline]
fn eval_scale_predict_q(
    scale: DitherScaleModel<'_>,
    idx: usize,
    y_hat_q8: i64,
    u_q8_i: i64,
) -> (i64, u8, bool) {
    match scale {
        DitherScaleModel::UniformQ8 => {
            let s_q8 = y_hat_q8.saturating_add(u_q8_i);
            let q_hat = s_q8.saturating_add(128) >> 8;
            let f_q8 = (s_q8 - (q_hat << 8)).clamp(-128, 127);
            ((q_hat), (128 - f_q8.abs()) as u8, f_q8 < 0)
        }
        DitherScaleModel::FloatMicroblock { shifts, fine_dc } => {
            let sb = shifts[idx >> 6];
            let k = (sb >> 1) as u32;
            let fine_q8 = (fine_dc as i128) * 256 + (y_hat_q8 as i128);
            let y_loc = if (sb & 1) == 0 {
                // Exact power-of-two shift (`mul_q7 = 128 << k`) — zero division!
                if k == 0 {
                    fine_q8
                } else if fine_q8 >= 0 {
                    (fine_q8 + (1i128 << (k - 1))) >> k
                } else {
                    -((-fine_q8 + (1i128 << (k - 1))) >> k)
                }
            } else {
                let mul_q7 = 181i128 << k;
                let num = fine_q8 * 128;
                if num >= 0 {
                    (num + mul_q7 / 2) / mul_q7
                } else {
                    -((-num + mul_q7 / 2) / mul_q7)
                }
            }
            .clamp(i64::MIN as i128 / 2, i64::MAX as i128 / 2) as i64;
            let s_q8 = y_loc.saturating_add(u_q8_i);
            let q_hat = s_q8.saturating_add(128) >> 8;
            let f_q8 = (s_q8 - (q_hat << 8)).clamp(-128, 127);
            (q_hat, (128 - f_q8.abs()) as u8, f_q8 < 0)
        }
        DitherScaleModel::IntMicroblock {
            dtype,
            steps,
            d_vec,
            x_dc,
        } => int_microblock_predict_q(dtype, y_hat_q8, x_dc, steps[idx >> 6], d_vec[idx]),
    }
}

#[inline]
fn eval_scale_recon_y_q8(scale: DitherScaleModel<'_>, idx: usize, qi: i64, u_q8_i: i64) -> i64 {
    match scale {
        DitherScaleModel::UniformQ8 => (qi << 8).saturating_sub(u_q8_i),
        DitherScaleModel::FloatMicroblock { shifts, fine_dc } => {
            let mul_q7 = half_octave_mul_q7(shifts[idx >> 6]);
            let loc_q8 = ((qi as i128) * 256) - (u_q8_i as i128);
            let fine_q8 = ((loc_q8 * mul_q7) >> 7) - (fine_dc as i128) * 256;
            fine_q8.clamp(i64::MIN as i128 / 2, i64::MAX as i128 / 2) as i64
        }
        DitherScaleModel::IntMicroblock {
            dtype,
            steps,
            d_vec,
            x_dc,
        } => {
            let xm = int_microblock_recon_math(dtype, qi, steps[idx >> 6], d_vec[idx]);
            xm.saturating_sub(x_dc).saturating_mul(256)
        }
    }
}

/// Fit stabilized `Q4` axis predictors `(c1[a], c2[a])` on the exact `Q8` dither-subtracted
/// trajectory `y_tilde[i]`.
fn fit_nd_product_q4_coefs(
    y_tilde: &[i64],
    valid: &[bool],
    eff_shape: &[usize],
) -> Vec<DitherAxisPred> {
    let m = eff_shape.len();
    let n = y_tilde.len();
    let mut stage = y_tilde.to_vec();
    let mut next_stage = vec![0i64; n];
    let mut out_preds = Vec::with_capacity(m);
    let all_valid = valid.iter().all(|&v| v);

    let strides = compute_axis_strides(eff_shape);

    for a in 0..m {
        let axis_len = eff_shape[a];
        if axis_len < 2 {
            out_preds.push(DitherAxisPred::Zero);
            continue;
        }
        let inner = strides[a];
        let block = axis_len * inner;
        let outer = n / block;

        let mut gram = Ar2Gram::new();
        let mut g1 = Ar1Gram::new();
        if all_valid && axis_len >= 3 {
            for o in 0..outer {
                gram.push_block_all_valid(&stage, o * block, axis_len, inner, false);
            }
        } else {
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
        out_preds.push(if coefs.c1 == 0 && coefs.c2 == 0 {
            DitherAxisPred::Zero
        } else {
            DitherAxisPred::Ar2(coefs)
        });

        if a + 1 < m {
            if all_valid {
                for o in 0..outer {
                    let base = o * block;
                    next_stage[base..base + inner].copy_from_slice(&stage[base..base + inner]);
                    if axis_len >= 2 {
                        for j in 0..inner {
                            let idx = base + inner + j;
                            let pred = eval_q4_1lag_fast(stage[base + j], a1);
                            next_stage[idx] = stage[idx].saturating_sub(pred);
                        }
                    }
                    for t in 2..axis_len {
                        let r2 = &stage[base + (t - 2) * inner..base + (t - 1) * inner];
                        let r1 = &stage[base + (t - 1) * inner..base + t * inner];
                        let r0 = &stage[base + t * inner..base + (t + 1) * inner];
                        let dst = &mut next_stage[base + t * inner..base + (t + 1) * inner];
                        for j in 0..inner {
                            dst[j] = r0[j].saturating_sub(eval_q4_pair_fast(
                                r1[j], r2[j], coefs.c1, coefs.c2,
                            ));
                        }
                    }
                }
            } else {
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
            }
            core::mem::swap(&mut stage, &mut next_stage);
        }
    }
    out_preds
}

/// Forward closed-loop `Q8` single-pass N-D product residual computation into reusable `ws`.
fn forward_dither_cond_ws(
    q_vals: &[i64],
    u_q8: &[i64],
    valid: &[bool],
    eff_shape: &[usize],
    preds: &[DitherAxisPred],
    scale: DitherScaleModel<'_>,
    all_valid: bool,
    ws: &mut DitherCondWorkspace,
) {
    let n = q_vals.len();
    let m = eff_shape.len();
    if m == 0 || n == 0 {
        ws.res.copy_from_slice(q_vals);
        return;
    }

    let strides = compute_axis_strides(eff_shape);
    let mut a1s = [0i32; 16];
    for (a, &pr) in preds.iter().enumerate() {
        if let DitherAxisPred::Ar2(c) = pr {
            a1s[a] = stepdown_ar2_for_mode(c, 4, StartupMode::StepDownLut31B);
        }
    }

    // Row-batched outer stages + register-resident inner loop (all `scale` models; per-row fast path when `!all_valid`):
    let row_len = eff_shape[m - 1];
    let outer_rows = n / row_len;
    let outer_m = m - 1;
    let last_pred = preds[m - 1];
    let last_a1 = a1s[m - 1];
    let is_uniform = matches!(scale, DitherScaleModel::UniformQ8);
    let mut outer_coord = [0usize; 16];

    for r_idx in 0..outer_rows {
        let row_base = r_idx * row_len;
        let mut row_fast = all_valid;
        if !row_fast && valid[row_base] && valid[row_base..row_base + row_len].iter().all(|&v| v) {
            let mut lags_ok = true;
            for a in 0..outer_m {
                let ca = outer_coord[a];
                if eff_shape[a] < 2 || ca == 0 || preds[a] == DitherAxisPred::Zero {
                    continue;
                }
                let st_a = strides[a];
                if !valid[row_base - st_a..row_base - st_a + row_len].iter().all(|&v| v) {
                    lags_ok = false;
                    break;
                }
                if ca >= 2
                    && matches!(preds[a], DitherAxisPred::Ar2(_))
                    && !valid[row_base - 2 * st_a..row_base - 2 * st_a + row_len]
                        .iter()
                        .all(|&v| v)
                {
                    lags_ok = false;
                    break;
                }
            }
            row_fast = lags_ok;
        }

        if row_fast {
            ws.row_outer_sum[..row_len].fill(0);

            for a in 0..outer_m {
                let ca = outer_coord[a];
                let sp_a = &mut ws.row_sp[a * row_len..(a + 1) * row_len];
                if eff_shape[a] < 2 || ca == 0 || preds[a] == DitherAxisPred::Zero {
                    sp_a.fill(0);
                    continue;
                }
                let a_off = a * n;
                let st_a = strides[a];
                match preds[a] {
                    DitherAxisPred::Zero => sp_a.fill(0),
                    DitherAxisPred::Ema(_) => {
                        let prev =
                            &ws.stages[a_off + row_base - st_a..a_off + row_base - st_a + row_len];
                        for c in 0..row_len {
                            let p = prev[c];
                            sp_a[c] = p;
                            ws.row_outer_sum[c] = ws.row_outer_sum[c].saturating_add(p);
                        }
                    }
                    DitherAxisPred::Ar2(coefs) => {
                        if ca == 1 {
                            let a1 = a1s[a];
                            if a1 == 0 {
                                sp_a.fill(0);
                            } else {
                                let s1 = &ws.stages
                                    [a_off + row_base - st_a..a_off + row_base - st_a + row_len];
                                for c in 0..row_len {
                                    let p = eval_q4_1lag_fast(s1[c], a1);
                                    sp_a[c] = p;
                                    ws.row_outer_sum[c] = ws.row_outer_sum[c].saturating_add(p);
                                }
                            }
                        } else if coefs.c1 == 0 && coefs.c2 == 0 {
                            sp_a.fill(0);
                        } else {
                            let s1 = &ws.stages
                                [a_off + row_base - st_a..a_off + row_base - st_a + row_len];
                            let s2 = &ws.stages[a_off + row_base - 2 * st_a
                                ..a_off + row_base - 2 * st_a + row_len];
                            for c in 0..row_len {
                                let p = eval_q4_pair_fast(s1[c], s2[c], coefs.c1, coefs.c2);
                                sp_a[c] = p;
                                ws.row_outer_sum[c] = ws.row_outer_sum[c].saturating_add(p);
                            }
                        }
                    }
                }
            }

            let mut last_s1 = 0i64;
            let mut last_s2 = 0i64;
            if is_uniform {
                for c in 0..row_len {
                    let idx = row_base + c;
                    let out_s = ws.row_outer_sum[c];
                    let p_last = if row_len < 2 {
                        0
                    } else {
                        match last_pred {
                            DitherAxisPred::Zero => 0,
                            DitherAxisPred::Ema(_) => if c >= 1 { last_s1 } else { 0 },
                            DitherAxisPred::Ar2(lc) => {
                                if c >= 2 {
                                    eval_q4_pair_fast(last_s1, last_s2, lc.c1, lc.c2)
                                } else if c == 1 {
                                    eval_q4_1lag_fast(last_s1, last_a1)
                                } else {
                                    0
                                }
                            }
                        }
                    };
                    let s_q8 = out_s.saturating_add(p_last).saturating_add(u_q8[idx]);
                    let q_hat = s_q8.saturating_add(128) >> 8;
                    let f_q8 = (s_q8 - (q_hat << 8)).clamp(-128, 127);
                    let qi = q_vals[idx];
                    ws.res[idx] = qi.wrapping_sub(q_hat);
                    ws.d_bound[idx] = (128 - f_q8.abs()) as u8;
                    ws.flip_neg[idx] = f_q8 < 0;

                    let cur0 = (qi << 8).saturating_sub(u_q8[idx]);
                    ws.row_cur[c] = cur0;
                    let cur_last = cur0.saturating_sub(out_s);
                    let next_s1 = match last_pred {
                        DitherAxisPred::Ema(m_sh) if c >= 1 => {
                            let round_half = 1i64 << (m_sh - 1);
                            last_s1.saturating_add(
                                cur_last.saturating_sub(last_s1).saturating_add(round_half) >> m_sh,
                            )
                        }
                        _ => cur_last,
                    };
                    last_s2 = last_s1;
                    last_s1 = next_s1;
                }
            } else {
                for c in 0..row_len {
                    let idx = row_base + c;
                    let out_s = ws.row_outer_sum[c];
                    let p_last = if row_len < 2 {
                        0
                    } else {
                        match last_pred {
                            DitherAxisPred::Zero => 0,
                            DitherAxisPred::Ema(_) => if c >= 1 { last_s1 } else { 0 },
                            DitherAxisPred::Ar2(lc) => {
                                if c >= 2 {
                                    eval_q4_pair_fast(last_s1, last_s2, lc.c1, lc.c2)
                                } else if c == 1 {
                                    eval_q4_1lag_fast(last_s1, last_a1)
                                } else {
                                    0
                                }
                            }
                        }
                    };
                    let y_hat_q8 = out_s.saturating_add(p_last);
                    let (q_hat, d_b, fn_b) = eval_scale_predict_q(scale, idx, y_hat_q8, u_q8[idx]);
                    let qi = q_vals[idx];
                    ws.res[idx] = qi.wrapping_sub(q_hat);
                    ws.d_bound[idx] = d_b;
                    ws.flip_neg[idx] = fn_b;

                    let cur0 = eval_scale_recon_y_q8(scale, idx, qi, u_q8[idx]);
                    ws.row_cur[c] = cur0;
                    let cur_last = cur0.saturating_sub(out_s);
                    let next_s1 = match last_pred {
                        DitherAxisPred::Ema(m_sh) if c >= 1 => {
                            let round_half = 1i64 << (m_sh - 1);
                            last_s1.saturating_add(
                                cur_last.saturating_sub(last_s1).saturating_add(round_half) >> m_sh,
                            )
                        }
                        _ => cur_last,
                    };
                    last_s2 = last_s1;
                    last_s1 = next_s1;
                }
            }

            for a in 0..outer_m {
                let a_off = a * n + row_base;
                let sp_a = &ws.row_sp[a * row_len..(a + 1) * row_len];
                match preds[a] {
                    DitherAxisPred::Ema(m_sh) if outer_coord[a] >= 1 => {
                        let round_half = 1i64 << (m_sh - 1);
                        let dst = &mut ws.stages[a_off..a_off + row_len];
                        for c in 0..row_len {
                            let prev_s = sp_a[c];
                            dst[c] = prev_s.saturating_add(
                                ws.row_cur[c].saturating_sub(prev_s).saturating_add(round_half)
                                    >> m_sh,
                            );
                        }
                    }
                    _ => {
                        ws.stages[a_off..a_off + row_len].copy_from_slice(&ws.row_cur[..row_len]);
                    }
                }
                if a + 1 < outer_m {
                    for c in 0..row_len {
                        ws.row_cur[c] = ws.row_cur[c].saturating_sub(sp_a[c]);
                    }
                }
            }
        } else {
            let mut last_s1 = 0i64;
            let mut last_s2 = 0i64;
            let mut last_v1 = false;
            let mut last_v2 = false;
            for c in 0..row_len {
                let idx = row_base + c;
                if valid[idx] {
                    let mut out_s = 0i64;
                    let mut stage_preds = [0i64; 16];
                    for a in 0..outer_m {
                        let p_a = if eff_shape[a] < 2 {
                            0
                        } else {
                            let a_off = a * n;
                            match preds[a] {
                                DitherAxisPred::Zero => 0,
                                DitherAxisPred::Ar2(coef) => eval_axis_q4_at(
                                    &ws.stages[a_off..a_off + n],
                                    valid,
                                    idx,
                                    outer_coord[a],
                                    strides[a],
                                    coef,
                                    a1s[a],
                                ),
                                DitherAxisPred::Ema(_) => {
                                    if outer_coord[a] >= 1 && valid[idx - strides[a]] {
                                        ws.stages[a_off + idx - strides[a]]
                                    } else {
                                        0
                                    }
                                }
                            }
                        };
                        stage_preds[a] = p_a;
                        out_s = out_s.saturating_add(p_a);
                    }
                    let p_last = if row_len < 2 {
                        0
                    } else {
                        match last_pred {
                            DitherAxisPred::Zero => 0,
                            DitherAxisPred::Ema(_) => if last_v1 { last_s1 } else { 0 },
                            DitherAxisPred::Ar2(lc) => {
                                if last_v1 && last_v2 {
                                    eval_q4_pair_fast(last_s1, last_s2, lc.c1, lc.c2)
                                } else if last_v1 {
                                    eval_q4_1lag_fast(last_s1, last_a1)
                                } else {
                                    0
                                }
                            }
                        }
                    };
                    let y_hat_q8 = out_s.saturating_add(p_last);
                    let (q_hat, d_b, fn_b) = eval_scale_predict_q(scale, idx, y_hat_q8, u_q8[idx]);
                    ws.res[idx] = q_vals[idx].wrapping_sub(q_hat);
                    ws.d_bound[idx] = d_b;
                    ws.flip_neg[idx] = fn_b;

                    let mut cur_r = eval_scale_recon_y_q8(scale, idx, q_vals[idx], u_q8[idx]);
                    for a in 0..outer_m {
                        let a_off = a * n;
                        ws.stages[a_off + idx] = match preds[a] {
                            DitherAxisPred::Ema(m_sh)
                                if outer_coord[a] >= 1 && valid[idx - strides[a]] =>
                            {
                                let prev_s = stage_preds[a];
                                let round_half = 1i64 << (m_sh - 1);
                                prev_s.saturating_add(
                                    cur_r.saturating_sub(prev_s).saturating_add(round_half) >> m_sh,
                                )
                            }
                            _ => cur_r,
                        };
                        cur_r = cur_r.saturating_sub(stage_preds[a]);
                    }
                    let next_s1 = match last_pred {
                        DitherAxisPred::Ema(m_sh) if last_v1 => {
                            let round_half = 1i64 << (m_sh - 1);
                            last_s1.saturating_add(
                                cur_r.saturating_sub(last_s1).saturating_add(round_half) >> m_sh,
                            )
                        }
                        _ => cur_r,
                    };
                    last_s2 = last_s1;
                    last_s1 = next_s1;
                    last_v2 = last_v1;
                    last_v1 = true;
                } else {
                    ws.res[idx] = 0;
                    ws.d_bound[idx] = 128;
                    ws.flip_neg[idx] = false;
                    for a in 0..outer_m {
                        ws.stages[a * n + idx] = 0;
                    }
                    last_s2 = last_s1;
                    last_s1 = 0;
                    last_v2 = last_v1;
                    last_v1 = false;
                }
            }
        }

        for a in (0..outer_m).rev() {
            outer_coord[a] += 1;
            if outer_coord[a] < eff_shape[a] {
                break;
            }
            outer_coord[a] = 0;
        }
    }
}

/// Public exact integer inverse of `forward_dither_cond_ws` for `AR(2)` coefficients (`UniformQ8`).
pub fn inverse_dither_cond_residuals(
    residuals: &[i64],
    u_q8: &[i64],
    valid: &[bool],
    eff_shape: &[usize],
    coefs: &[Ar2Coefs],
) -> Vec<i64> {
    let preds: Vec<DitherAxisPred> = coefs
        .iter()
        .map(|&c| {
            if c.c1 == 0 && c.c2 == 0 {
                DitherAxisPred::Zero
            } else {
                DitherAxisPred::Ar2(c)
            }
        })
        .collect();
    inverse_dither_cond_with_preds(
        u_q8,
        valid,
        eff_shape,
        &preds,
        DitherScaleModel::UniformQ8,
        |idx, _, _| Ok(residuals[idx]),
    )
    .unwrap_or_default()
}

fn inverse_dither_cond_with_preds(
    u_q8: &[i64],
    valid: &[bool],
    eff_shape: &[usize],
    preds: &[DitherAxisPred],
    scale: DitherScaleModel<'_>,
    mut next_residual: impl FnMut(usize, u8, bool) -> Result<i64, LpcodecError>,
) -> Result<Vec<i64>, LpcodecError> {
    let n = u_q8.len();
    let m = eff_shape.len();
    if m == 0 || n == 0 {
        let mut out = vec![0i64; n];
        for (idx, v) in out.iter_mut().enumerate() {
            if valid[idx] {
                *v = next_residual(idx, 128, false)?;
            }
        }
        return Ok(out);
    }

    let strides = compute_axis_strides(eff_shape);
    let mut a1s = [0i32; 16];
    for (a, &pr) in preds.iter().enumerate() {
        if let DitherAxisPred::Ar2(c) = pr {
            a1s[a] = stepdown_ar2_for_mode(c, 4, StartupMode::StepDownLut31B);
        }
    }
    let mut q_vals = vec![0i64; n];

    // Fast unit-stride row-batched outer stages + register-resident inner loop on `all_valid` (all `scale` models):
    if valid.iter().all(|&v| v) {
        let row_len = eff_shape[m - 1];
        let outer_rows = n / row_len;
        let outer_m = m - 1;
        let last_pred = preds[m - 1];
        let last_a1 = a1s[m - 1];
        let is_uniform = matches!(scale, DitherScaleModel::UniformQ8);
        let mut stages = vec![0i64; n * outer_m];
        let mut row_outer_sum = vec![0i64; row_len];
        let mut row_cur = vec![0i64; row_len];
        let mut row_sp = vec![0i64; row_len * outer_m.max(1)];
        let mut outer_coord = [0usize; 16];

        for r_idx in 0..outer_rows {
            let row_base = r_idx * row_len;
            row_outer_sum.fill(0);

            for a in 0..outer_m {
                let ca = outer_coord[a];
                let sp_a = &mut row_sp[a * row_len..(a + 1) * row_len];
                if eff_shape[a] < 2 || ca == 0 || preds[a] == DitherAxisPred::Zero {
                    sp_a.fill(0);
                    continue;
                }
                let a_off = a * n;
                let st_a = strides[a];
                match preds[a] {
                    DitherAxisPred::Zero => sp_a.fill(0),
                    DitherAxisPred::Ema(_) => {
                        let prev =
                            &stages[a_off + row_base - st_a..a_off + row_base - st_a + row_len];
                        for c in 0..row_len {
                            let p = prev[c];
                            sp_a[c] = p;
                            row_outer_sum[c] = row_outer_sum[c].saturating_add(p);
                        }
                    }
                    DitherAxisPred::Ar2(coefs) => {
                        if ca == 1 {
                            let a1 = a1s[a];
                            if a1 == 0 {
                                sp_a.fill(0);
                            } else {
                                let s1 = &stages
                                    [a_off + row_base - st_a..a_off + row_base - st_a + row_len];
                                for c in 0..row_len {
                                    let p = eval_q4_1lag_fast(s1[c], a1);
                                    sp_a[c] = p;
                                    row_outer_sum[c] = row_outer_sum[c].saturating_add(p);
                                }
                            }
                        } else if coefs.c1 == 0 && coefs.c2 == 0 {
                            sp_a.fill(0);
                        } else {
                            let s1 = &stages
                                [a_off + row_base - st_a..a_off + row_base - st_a + row_len];
                            let s2 = &stages[a_off + row_base - 2 * st_a
                                ..a_off + row_base - 2 * st_a + row_len];
                            for c in 0..row_len {
                                let p = eval_q4_pair_fast(s1[c], s2[c], coefs.c1, coefs.c2);
                                sp_a[c] = p;
                                row_outer_sum[c] = row_outer_sum[c].saturating_add(p);
                            }
                        }
                    }
                }
            }

            let mut last_s1 = 0i64;
            let mut last_s2 = 0i64;
            for c in 0..row_len {
                let idx = row_base + c;
                let out_s = row_outer_sum[c];
                let p_last = if row_len < 2 {
                    0
                } else {
                    match last_pred {
                        DitherAxisPred::Zero => 0,
                        DitherAxisPred::Ema(_) => if c >= 1 { last_s1 } else { 0 },
                        DitherAxisPred::Ar2(lc) => {
                            if c >= 2 {
                                eval_q4_pair_fast(last_s1, last_s2, lc.c1, lc.c2)
                            } else if c == 1 {
                                eval_q4_1lag_fast(last_s1, last_a1)
                            } else {
                                0
                            }
                        }
                    }
                };
                let (qi, cur0) = if is_uniform {
                    let s_q8 = out_s.saturating_add(p_last).saturating_add(u_q8[idx]);
                    let q_hat = s_q8.saturating_add(128) >> 8;
                    let f_q8 = (s_q8 - (q_hat << 8)).clamp(-128, 127);
                    let r_i = next_residual(idx, (128 - f_q8.abs()) as u8, f_q8 < 0)?;
                    let qi = q_hat.wrapping_add(r_i);
                    (qi, (qi << 8).saturating_sub(u_q8[idx]))
                } else {
                    let y_hat_q8 = out_s.saturating_add(p_last);
                    let (q_hat, d_b, fn_b) = eval_scale_predict_q(scale, idx, y_hat_q8, u_q8[idx]);
                    let r_i = next_residual(idx, d_b, fn_b)?;
                    let qi = q_hat.wrapping_add(r_i);
                    (qi, eval_scale_recon_y_q8(scale, idx, qi, u_q8[idx]))
                };
                q_vals[idx] = qi;
                row_cur[c] = cur0;
                let cur_last = cur0.saturating_sub(out_s);
                let next_s1 = match last_pred {
                    DitherAxisPred::Ema(m_sh) if c >= 1 => {
                        let round_half = 1i64 << (m_sh - 1);
                        last_s1.saturating_add(
                            cur_last.saturating_sub(last_s1).saturating_add(round_half) >> m_sh,
                        )
                    }
                    _ => cur_last,
                };
                last_s2 = last_s1;
                last_s1 = next_s1;
            }

            for a in 0..outer_m {
                let a_off = a * n + row_base;
                let sp_a = &row_sp[a * row_len..(a + 1) * row_len];
                match preds[a] {
                    DitherAxisPred::Ema(m_sh) if outer_coord[a] >= 1 => {
                        let round_half = 1i64 << (m_sh - 1);
                        let dst = &mut stages[a_off..a_off + row_len];
                        for c in 0..row_len {
                            let prev_s = sp_a[c];
                            dst[c] = prev_s.saturating_add(
                                row_cur[c].saturating_sub(prev_s).saturating_add(round_half)
                                    >> m_sh,
                            );
                        }
                    }
                    _ => {
                        stages[a_off..a_off + row_len].copy_from_slice(&row_cur[..row_len]);
                    }
                }
                if a + 1 < outer_m {
                    for c in 0..row_len {
                        row_cur[c] = row_cur[c].saturating_sub(sp_a[c]);
                    }
                }
            }

            for a in (0..outer_m).rev() {
                outer_coord[a] += 1;
                if outer_coord[a] < eff_shape[a] {
                    break;
                }
                outer_coord[a] = 0;
            }
        }
        return Ok(q_vals);
    }

    let mut stages = vec![0i64; n * m];

    let mut coord = [0usize; 16];

    for idx in 0..n {
        if valid[idx] {
            let mut y_hat_q8 = 0i64;
            let mut stage_preds = [0i64; 16];
            for a in 0..m {
                let a_off = a * n;
                let p_a = if eff_shape[a] < 2 {
                    0
                } else {
                    match preds[a] {
                        DitherAxisPred::Zero => 0,
                        DitherAxisPred::Ar2(c) => eval_axis_q4_at(
                            &stages[a_off..a_off + n],
                            valid,
                            idx,
                            coord[a],
                            strides[a],
                            c,
                            a1s[a],
                        ),
                        DitherAxisPred::Ema(_) => {
                            if coord[a] >= 1 && valid[idx - strides[a]] {
                                stages[a_off + idx - strides[a]]
                            } else {
                                0
                            }
                        }
                    }
                };
                stage_preds[a] = p_a;
                y_hat_q8 = y_hat_q8.saturating_add(p_a);
            }
            let (q_hat, d_b, fn_b) = eval_scale_predict_q(scale, idx, y_hat_q8, u_q8[idx]);
            let r_i = next_residual(idx, d_b, fn_b)?;
            let qi = q_hat.wrapping_add(r_i);
            q_vals[idx] = qi;

            let mut cur_r = eval_scale_recon_y_q8(scale, idx, qi, u_q8[idx]);
            for a in 0..m {
                let a_off = a * n;
                stages[a_off + idx] = match preds[a] {
                    DitherAxisPred::Ema(m_sh) if coord[a] >= 1 && valid[idx - strides[a]] => {
                        let prev_s = stage_preds[a];
                        let round_half = 1i64 << (m_sh - 1);
                        prev_s.saturating_add(
                            cur_r.saturating_sub(prev_s).saturating_add(round_half) >> m_sh,
                        )
                    }
                    _ => cur_r,
                };
                if a + 1 < m {
                    cur_r = cur_r.saturating_sub(stage_preds[a]);
                }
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
    Ok(q_vals)
}

fn compute_axis_strides(shape: &[usize]) -> Vec<usize> {
    let m = shape.len();
    let mut strides = vec![1usize; m];
    for a in (0..m.saturating_sub(1)).rev() {
        strides[a] = strides[a + 1] * shape[a + 1];
    }
    strides
}

#[inline]
fn pipe_band_index(d_bound: u8) -> usize {
    if d_bound <= 8 {
        0
    } else if d_bound <= 32 {
        1
    } else {
        2
    }
}

/// Encode one `PIPE` distance-band sequence of boundary-oriented residuals (`+1` dominant).
/// Returns an empty `BitWriter` (`0` bits!) when all residuals in this band are zero.
fn encode_pipe_band_stream(vals: &[i64], orig_vals: &[i64], eff_w: u32, k_hdr: u32) -> BitWriter {
    if vals.is_empty() || vals.iter().all(|&v| v == 0) {
        return BitWriter::new();
    }

    // Candidate A: Run-length sparse (`is_rlc = true`):
    // `num_nz - 1` (`Subexp(3, 24)`) + `k_run` (`5` bits) + `all_plus_one` (`1` bit) + runs & nonzeros.
    let mut runs_and_nz: Vec<(u64, i64)> = Vec::new();
    let mut cur_run = 0u64;
    let mut all_plus_one = true;
    let max_run = (1u64 << PIPE_RUN_WIDTH) - 1;
    let mut rlc_valid = true;
    for &v in vals {
        if v == 0 {
            cur_run += 1;
        } else {
            if cur_run > max_run {
                rlc_valid = false;
                break;
            }
            if v != 1 {
                all_plus_one = false;
            }
            runs_and_nz.push((cur_run, v));
            cur_run = 0;
        }
    }

    let mut best_w: Option<BitWriter> = None;
    if rlc_valid && !runs_and_nz.is_empty() {
        let mut rcnt = [0u64; (PIPE_RUN_WIDTH as usize) + 1];
        let mut mcnt = [0u64; 65];
        for &(rn, v) in &runs_and_nz {
            rcnt[unsigned_bit_depth(rn).min(PIPE_RUN_WIDTH) as usize] += 1;
            if !all_plus_one {
                let ev = if v > 0 { v - 1 } else { v };
                mcnt[signed_bit_depth(ev).min(eff_w) as usize] += 1;
            }
        }
        let (k_run, _) = best_unsigned_subexp_k(&rcnt, PIPE_RUN_WIDTH, 0);
        let (k_mag, _) = if all_plus_one {
            (0, 0)
        } else {
            best_signed_subexp_k(&mcnt, eff_w, 0)
        };
        let mut wr = BitWriter::new();
        wr.write_bit(true); // is_rlc = 1
        write_unsigned_subexp(&mut wr, (runs_and_nz.len() - 1) as u64, 3, 24);
        wr.write_bits(k_run as u64, 5);
        wr.write_bit(all_plus_one);
        if !all_plus_one {
            wr.write_bits(k_mag as u64, k_hdr);
        }
        for &(rn, v) in &runs_and_nz {
            write_unsigned_subexp(&mut wr, rn, k_run, PIPE_RUN_WIDTH);
            if !all_plus_one {
                let ev = if v > 0 { v - 1 } else { v };
                write_signed_subexp(&mut wr, ev, k_mag, eff_w);
            }
        }
        best_w = Some(wr);
    }

    // Candidate B: Dense (`is_rlc = false`), choosing between oriented (`vals`) and unoriented (`orig_vals`).
    for (orient, src) in [(true, vals), (false, orig_vals)] {
        let mut hist = DualEntropyHist::new(eff_w);
        for &v in src {
            hist.push(v);
        }
        let ((sk, sb), (rk, rb)) = hist.solve_both(0);
        let (use_r, kd) = if rb < sb { (true, rk) } else { (false, sk) };
        let mut wd = BitWriter::new();
        wd.write_bit(false); // is_rlc = 0
        wd.write_bit(orient);
        wd.write_bit(use_r);
        wd.write_bits(kd as u64, k_hdr);
        for &v in src {
            if use_r {
                write_rice_esc(&mut wd, v, kd, eff_w);
            } else {
                write_signed_subexp(&mut wd, v, kd, eff_w);
            }
        }
        if best_w.as_ref().is_none_or(|b| wd.bit_len() < b.bit_len()) {
            best_w = Some(wd);
        }
    }

    best_w.unwrap_or_default()
}

fn extract_substream_bytes(
    reader: &mut BitReader<'_>,
    bit_len: usize,
) -> Result<Vec<u8>, LpcodecError> {
    if bit_len == 0 {
        return Ok(Vec::new());
    }
    if bit_len > reader.bits_remaining() {
        return Err(LpcodecError::TruncatedInput);
    }
    let mut bw = BitWriter::with_capacity_bytes(bit_len.div_ceil(8));
    let mut rem = bit_len;
    while rem >= 32 {
        bw.write_bits(reader.read_bits(32)?, 32);
        rem -= 32;
    }
    if rem > 0 {
        bw.write_bits(reader.read_bits(rem as u32)?, rem as u32);
    }
    Ok(bw.finish())
}

enum PipeBandDecoder<'a> {
    AllZero,
    Rlc {
        reader: BitReader<'a>,
        bit_limit: usize,
        rem_after_pending: usize,
        zero_rem: u64,
        has_pending: bool,
        pending_nz: i64,
        k_run: u32,
        all_plus_one: bool,
        k_mag: u32,
        eff_w: u32,
    },
    Dense {
        reader: BitReader<'a>,
        bit_limit: usize,
        orient: bool,
        use_rice: bool,
        k_dense: u32,
        eff_w: u32,
    },
}

impl<'a> PipeBandDecoder<'a> {
    fn new(slice: &'a [u8], bit_limit: usize, eff_w: u32, k_hdr: u32) -> Result<Self, LpcodecError> {
        if bit_limit == 0 {
            return Ok(Self::AllZero);
        }
        let mut reader = BitReader::new(slice);
        let is_rlc = reader.read_bit()?;
        if is_rlc {
            let num_nz_m1 = read_unsigned_subexp(&mut reader, 3, 24)? as usize;
            let k_run = reader.read_bits(5)? as u32;
            if k_run >= PIPE_RUN_WIDTH {
                return Err(LpcodecError::InvalidHeader("pipe k_run out of range"));
            }
            let all_plus_one = reader.read_bit()?;
            let k_mag = if all_plus_one {
                0
            } else {
                let km = reader.read_bits(k_hdr)? as u32;
                if km >= eff_w {
                    return Err(LpcodecError::InvalidHeader("pipe k_mag out of range"));
                }
                km
            };
            let first_run = read_unsigned_subexp(&mut reader, k_run, PIPE_RUN_WIDTH)?;
            let first_val = if all_plus_one {
                1
            } else {
                let ev = read_signed_subexp(&mut reader, k_mag, eff_w)?;
                if ev >= 0 {
                    ev.checked_add(1)
                        .ok_or(LpcodecError::InvalidHeader("pipe nonzero overflow"))?
                } else {
                    ev
                }
            };
            if reader.bits_read() > bit_limit {
                return Err(LpcodecError::TruncatedInput);
            }
            Ok(Self::Rlc {
                reader,
                bit_limit,
                rem_after_pending: num_nz_m1,
                zero_rem: first_run,
                has_pending: true,
                pending_nz: first_val,
                k_run,
                all_plus_one,
                k_mag,
                eff_w,
            })
        } else {
            let orient = reader.read_bit()?;
            let use_rice = reader.read_bit()?;
            let k_dense = reader.read_bits(k_hdr)? as u32;
            if k_dense >= eff_w {
                return Err(LpcodecError::InvalidHeader("pipe k_dense out of range"));
            }
            if reader.bits_read() > bit_limit {
                return Err(LpcodecError::TruncatedInput);
            }
            Ok(Self::Dense {
                reader,
                bit_limit,
                orient,
                use_rice,
                k_dense,
                eff_w,
            })
        }
    }

    #[inline]
    fn next_residual(&mut self, flip_neg: bool) -> Result<i64, LpcodecError> {
        match self {
            Self::AllZero => Ok(0),
            Self::Rlc {
                reader,
                bit_limit,
                rem_after_pending,
                zero_rem,
                has_pending,
                pending_nz,
                k_run,
                all_plus_one,
                k_mag,
                eff_w,
            } => {
                if !*has_pending {
                    return Ok(0);
                }
                if *zero_rem > 0 {
                    *zero_rem -= 1;
                    return Ok(0);
                }
                let v_ori = *pending_nz;
                if *rem_after_pending > 0 {
                    *rem_after_pending -= 1;
                    *zero_rem = read_unsigned_subexp(reader, *k_run, PIPE_RUN_WIDTH)?;
                    *pending_nz = if *all_plus_one {
                        1
                    } else {
                        let ev = read_signed_subexp(reader, *k_mag, *eff_w)?;
                        if ev >= 0 {
                            ev.checked_add(1)
                                .ok_or(LpcodecError::InvalidHeader("pipe nonzero overflow"))?
                        } else {
                            ev
                        }
                    };
                    if reader.bits_read() > *bit_limit {
                        return Err(LpcodecError::TruncatedInput);
                    }
                } else {
                    *has_pending = false;
                }
                Ok(if flip_neg {
                    v_ori.wrapping_neg()
                } else {
                    v_ori
                })
            }
            Self::Dense {
                reader,
                bit_limit,
                orient,
                use_rice,
                k_dense,
                eff_w,
            } => {
                let v = if *use_rice {
                    read_rice_esc(reader, *k_dense, *eff_w)?
                } else {
                    read_signed_subexp(reader, *k_dense, *eff_w)?
                };
                if reader.bits_read() > *bit_limit {
                    return Err(LpcodecError::TruncatedInput);
                }
                Ok(if *orient && flip_neg {
                    v.wrapping_neg()
                } else {
                    v
                })
            }
        }
    }

    fn finish_exact(self) -> Result<(), LpcodecError> {
        match self {
            Self::AllZero => Ok(()),
            Self::Rlc {
                reader,
                bit_limit,
                rem_after_pending,
                zero_rem,
                has_pending,
                ..
            } => {
                if has_pending || rem_after_pending != 0 || zero_rem != 0 {
                    return Err(LpcodecError::InvalidHeader(
                        "unconsumed non-zero symbols in PIPE band stream",
                    ));
                }
                if reader.bits_read() != bit_limit {
                    return Err(LpcodecError::InvalidHeader(
                        "trailing bits in PIPE RLC band stream",
                    ));
                }
                Ok(())
            }
            Self::Dense {
                reader, bit_limit, ..
            } => {
                if reader.bits_read() != bit_limit {
                    return Err(LpcodecError::InvalidHeader(
                        "trailing bits in PIPE dense band stream",
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Exact fast zero-allocation bit-cost evaluator used during Stage-2 predictor selection.
fn price_dither_candidate(
    ws: &DitherCondWorkspace,
    fg_valid: &[bool],
    all_valid: bool,
    preds: &[DitherAxisPred],
) -> (u64, u32) {
    let has_ema = preds.iter().any(|p| matches!(p, DitherAxisPred::Ema(_)));
    let mut hdr_bits = 17u64;
    for &p in preds {
        hdr_bits += match p {
            DitherAxisPred::Zero => 1,
            DitherAxisPred::Ar2(_) => if has_ema { 10 } else { 9 },
            DitherAxisPred::Ema(_) => 4,
        };
    }

    let mut max_d = 0u32;
    let mut n_val = 0usize;
    let mut n_zero = 0usize;
    let mut tau = 0u8;
    if all_valid {
        n_val = ws.res.len();
        for i in 0..n_val {
            let v = ws.res[i];
            if v == 0 {
                n_zero += 1;
            } else {
                max_d = max_d.max(signed_bit_depth(v));
                tau = tau.max(ws.d_bound[i]);
            }
        }
    } else {
        for (i, &ok) in fg_valid.iter().enumerate() {
            if ok {
                n_val += 1;
                let v = ws.res[i];
                if v == 0 {
                    n_zero += 1;
                } else {
                    max_d = max_d.max(signed_bit_depth(v));
                    tau = tau.max(ws.d_bound[i]);
                }
            }
        }
    }
    if n_val == 0 || n_zero == n_val {
        return (hdr_bits + 2, 0);
    }
    let eff_w = (max_d + 1).clamp(2, 64);
    let mut hist = DualEntropyHist::new(eff_w);
    if all_valid {
        for &v in &ws.res {
            hist.push(v);
        }
    } else {
        for (i, &ok) in fg_valid.iter().enumerate() {
            if ok {
                hist.push(ws.res[i]);
            }
        }
    }
    let ((_, sb), (_, rb)) = hist.solve_both(0);
    let mut best = hdr_bits + 8 + sb.min(rb);

    if n_zero * 2 > n_val && n_val >= 16 {
        let mut cnt = [0u64; 65];
        let mut runs = 1u64;
        let mut prev_nz = false;
        for (i, &ok) in fg_valid.iter().enumerate() {
            let is_nz = ok && ws.res[i] != 0;
            if is_nz != prev_nz {
                runs += 1;
                prev_nz = is_nz;
            }
            if is_nz {
                let v = ws.res[i];
                let ev = if v > 0 { v - 1 } else { v };
                cnt[signed_bit_depth(ev).min(eff_w) as usize] += 1;
            }
        }
        let avg_run = (ws.res.len() as u64) / runs.max(1);
        let mask_est = 16 + runs * ((unsigned_bit_depth(avg_run) + 1) as u64);
        let (_, nz_b) = best_signed_subexp_k(&cnt, eff_w, 0);
        best = best.min(hdr_bits + 11 + mask_est.min(ws.res.len() as u64) + nz_b);
    }

    if n_val >= 32 && (tau < 120 || n_zero * 5 > n_val * 2) {
        let mut b_hists = [
            DualEntropyHist::new(eff_w),
            DualEntropyHist::new(eff_w),
            DualEntropyHist::new(eff_w),
        ];
        let mut b_nz = [0u64; 3];
        let mut b_all_p1 = [true; 3];
        let mut b_mcnt = [[0u64; 65]; 3];
        for (i, &ok) in fg_valid.iter().enumerate() {
            if ok {
                let db = ws.d_bound[i];
                if db <= tau {
                    let bi = pipe_band_index(db);
                    let r = ws.res[i];
                    let r_ori = if ws.flip_neg[i] { r.wrapping_neg() } else { r };
                    b_hists[bi].push(r_ori);
                    if r_ori != 0 {
                        b_nz[bi] += 1;
                        if r_ori != 1 {
                            b_all_p1[bi] = false;
                        }
                        let ev = if r_ori > 0 { r_ori - 1 } else { r_ori };
                        b_mcnt[bi][signed_bit_depth(ev).min(eff_w) as usize] += 1;
                    }
                }
            }
        }
        let mut pipe_est = hdr_bits + 34;
        for bi in 0..3 {
            let tot = b_hists[bi].total();
            let nz = b_nz[bi];
            if nz == 0 {
                continue;
            }
            let ((_, b_sb), (_, b_rb)) = b_hists[bi].solve_both(0);
            let dense_b = 8 + b_sb.min(b_rb);
            let avg_run = (tot - nz) / nz;
            let run_b = (unsigned_bit_depth(avg_run) + 1) as u64;
            let mag_b = if b_all_p1[bi] {
                0
            } else {
                best_signed_subexp_k(&b_mcnt[bi], eff_w, 0).1
            };
            let rlc_b = 18 + nz * run_b + mag_b;
            pipe_est += dense_b.min(rlc_b);
        }
        best = best.min(pipe_est);
    }

    (best, max_d)
}

fn encode_dither_cond_core(
    q_perm: &[i64],
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    mask_coding: MaskCoding,
    dc_axis: Option<usize>,
    effort: Effort,
    scale_kind: Option<(&[u8], Option<(Dtype, &[u64], &[i64])>)>,
) -> (BitWriter, Option<PipeTileAudit>) {
    let mut writer = BitWriter::new();
    let n = q_perm.len();
    let m = eff_shape.len();
    let strides = compute_axis_strides(eff_shape);

    // Determine DC centering:
    // - For `IntMicroblock` / `FloatMicroblock`: compute scalar `dc` in common fine physical units
    //   so non-zero signal means never jump across micro-block shift boundaries!
    // - For `UniformQ8`: compute scalar `q_dc` or per-slice `slice_dcs`.
    let (q_centered, scalar_dc, slice_dcs, scale): (Vec<i64>, i64, Vec<i64>, DitherScaleModel<'_>) =
        if let Some((_, Some((dt, steps, d_vec)))) = scale_kind {
            let mut sum_x: i128 = 0;
            let mut cnt_x: i128 = 0;
            for i in 0..n {
                if fg_valid[i] {
                    sum_x += int_microblock_recon_math(dt, q_perm[i], steps[i >> 6], d_vec[i]) as i128;
                    cnt_x += 1;
                }
            }
            let x_dc = if cnt_x > 0 {
                (sum_x / cnt_x).clamp(i64::MIN as i128 + 1, i64::MAX as i128) as i64
            } else {
                0
            };
            (
                q_perm.to_vec(),
                x_dc,
                Vec::new(),
                DitherScaleModel::IntMicroblock {
                    dtype: dt,
                    steps,
                    d_vec,
                    x_dc,
                },
            )
        } else if let Some((shifts, None)) = scale_kind {
            let mut sum_f: i128 = 0;
            let mut cnt_f: i128 = 0;
            for i in 0..n {
                if fg_valid[i] {
                    let mul_q7 = half_octave_mul_q7(shifts[i >> 6]);
                    let loc_q8 = ((q_perm[i] as i128) * 256) - (u_q8_perm[i] as i128);
                    sum_f += ((loc_q8 * mul_q7) >> 7) >> 8;
                    cnt_f += 1;
                }
            }
            let fine_dc = if cnt_f > 0 {
                (sum_f / cnt_f).clamp(i64::MIN as i128 / 512, i64::MAX as i128 / 512) as i64
            } else {
                0
            };
            (
                q_perm.to_vec(),
                fine_dc,
                Vec::new(),
                DitherScaleModel::FloatMicroblock { shifts, fine_dc },
            )
        } else if let Some(ax) = dc_axis {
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
            (qc, 0, dcs, DitherScaleModel::UniformQ8)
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
            (qc, q_dc, Vec::new(), DitherScaleModel::UniformQ8)
        };

    let y_tilde: Vec<i64> = (0..n)
        .map(|i| {
            if fg_valid[i] {
                eval_scale_recon_y_q8(scale, i, q_centered[i], u_q8_perm[i])
            } else {
                0
            }
        })
        .collect();
    let mut best_preds = fit_nd_product_q4_coefs(&y_tilde, fg_valid, eff_shape);
    let all_valid = fg_valid.iter().all(|&v| v);

    let mut ws = DitherCondWorkspace::new(n, eff_shape);
    let mut best_ws = DitherCondWorkspace::new(n, eff_shape);
    forward_dither_cond_ws(
        &q_centered,
        u_q8_perm,
        fg_valid,
        eff_shape,
        &best_preds,
        scale,
        all_valid,
        &mut best_ws,
    );
    let (mut best_proxy, init_max_d) =
        price_dither_candidate(&best_ws, fg_valid, all_valid, &best_preds);

    let init_preds = best_preds.clone();
    let eval_cand = |cand: Vec<DitherAxisPred>,
                     best_p: &mut Vec<DitherAxisPred>,
                         best_pr: &mut u64,
                         b_ws: &mut DitherCondWorkspace,
                         tmp_ws: &mut DitherCondWorkspace| {
        if cand == *best_p {
            return;
        }
        forward_dither_cond_ws(
            &q_centered,
            u_q8_perm,
            fg_valid,
            eff_shape,
            &cand,
            scale,
            all_valid,
            tmp_ws,
        );
        let (cost, _) = price_dither_candidate(tmp_ws, fg_valid, all_valid, &cand);
        let wins = if cand.iter().all(|&p| p == DitherAxisPred::Zero) {
            cost <= *best_pr
        } else {
            cost < *best_pr
        };
        if wins {
            *best_p = cand;
            *best_pr = cost;
            core::mem::swap(b_ws, tmp_ws);
        }
    };

    // Stage 2 (Track B): compare against Zero, attenuated `AR(2)/2`, shift-add `EMA(2)` (`α=1/4`,
    // gated to coarse steps `init_max_d <= 5`), and `c1 ± 1` discrete bit-count polish.
    if init_preds.iter().any(|&p| p != DitherAxisPred::Zero) {
        eval_cand(
            vec![DitherAxisPred::Zero; m],
            &mut best_preds,
            &mut best_proxy,
            &mut best_ws,
            &mut ws,
        );
        if init_max_d <= 6 {
            let half_preds: Vec<DitherAxisPred> = init_preds
                .iter()
                .map(|&p| match p {
                    DitherAxisPred::Ar2(c) => {
                            let hc =
                                sanitize_ar2((c.c1 + (c.c1 >> 31)) / 2, (c.c2 + (c.c2 >> 31)) / 2, 4);
                            if hc.c1 == 0 && hc.c2 == 0 {
                                DitherAxisPred::Zero
                            } else {
                                DitherAxisPred::Ar2(hc)
                            }
                    }
                    other => other,
                })
                .collect();
            eval_cand(
                half_preds,
                &mut best_preds,
                &mut best_proxy,
                &mut best_ws,
                &mut ws,
            );
        }
    }

    // Test shift-add `EMA(2)` (`α = 1/4`, 7-sample smoothing) on coarse/moderate SNR tiles (`init_max_d <= 5`):
    if effort != Effort::Fast && init_max_d <= 5 && eff_shape.iter().any(|&l| l >= 4) {
        let ema2_preds: Vec<DitherAxisPred> = eff_shape
            .iter()
            .zip(init_preds.iter())
            .map(|(&l, &cur)| {
                if l >= 4 && cur != DitherAxisPred::Zero {
                    DitherAxisPred::Ema(2)
                } else {
                    cur
                }
            })
            .collect();
        eval_cand(
            ema2_preds,
            &mut best_preds,
            &mut best_proxy,
            &mut best_ws,
            &mut ws,
        );

        // If `EMA(2)` won, also check `EMA(1)` (`α = 1/2`) and `EMA(3)` (`α = 1/8`):
        if best_preds.contains(&DitherAxisPred::Ema(2)) {
            let snap = best_preds.clone();
            for m_sh in [1u8, 3u8] {
                let ema_m: Vec<DitherAxisPred> = snap
                    .iter()
                    .map(|&p| {
                        if p == DitherAxisPred::Ema(2) {
                            DitherAxisPred::Ema(m_sh)
                        } else {
                            p
                        }
                    })
                    .collect();
                eval_cand(
                    ema_m,
                    &mut best_preds,
                    &mut best_proxy,
                    &mut best_ws,
                    &mut ws,
                );
            }
        }
    }

    // Coordinate `c1 ± 1` bit-count polish on the longest `Ar2` axis (exhaustive under `Best`, or small tiles `n <= 4096` under `Default`):
    if effort == Effort::Best || (effort == Effort::Default && n <= 4096) {
        let dom_opt = eff_shape
            .iter()
            .enumerate()
            .filter(|&(a, &l)| l >= 4 && matches!(best_preds[a], DitherAxisPred::Ar2(_)))
            .max_by_key(|&(_, &l)| l)
            .map(|(a, _)| (a, best_preds[a]));
        if let Some((dom_ax, DitherAxisPred::Ar2(dom_c))) = dom_opt {
            let base_p = best_preds.clone();
            for dc1 in [-1i32, 1i32] {
                let nc = sanitize_ar2(dom_c.c1 + dc1, dom_c.c2, 4);
                if nc != dom_c {
                    let mut cand = base_p.clone();
                    cand[dom_ax] = if nc.c1 == 0 && nc.c2 == 0 {
                        DitherAxisPred::Zero
                    } else {
                        DitherAxisPred::Ar2(nc)
                    };
                    eval_cand(
                        cand,
                        &mut best_preds,
                        &mut best_proxy,
                        &mut best_ws,
                        &mut ws,
                    );
                }
            }
        }
    }

    // 1. Emit DC header (`0`: scalar `q_dc`; `1`: per-slice `q_dc[0..c_len]` along `dc_ax`).
    if let Some(ax) = dc_axis
        && !slice_dcs.is_empty()
    {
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

    // 2. Emit per-axis predictors (`axis_len >= 2` only), gated by 1-bit `has_any_ema`:
    let has_any_ema = best_preds.iter().any(|p| matches!(p, DitherAxisPred::Ema(_)));
    writer.write_bit(has_any_ema);
    for (a, &ax_len) in eff_shape.iter().enumerate() {
        if ax_len >= 2 {
            match best_preds[a] {
                DitherAxisPred::Zero => writer.write_bit(false),
                DitherAxisPred::Ar2(c) => {
                    writer.write_bit(true);
                    if has_any_ema {
                        writer.write_bit(false);
                    }
                    write_signed_subexp(&mut writer, c.c1 as i64, 2, 6);
                    write_signed_subexp(&mut writer, c.c2 as i64, 2, 6);
                }
                DitherAxisPred::Ema(m_sh) => {
                    writer.write_bit(true);
                    writer.write_bit(true);
                    writer.write_bits((m_sh - 1) as u64, 2);
                }
            }
        }
    }

    let best_res = &best_ws.res;
    let max_d = best_res
        .iter()
        .zip(fg_valid.iter())
        .filter(|&(_, &ok)| ok)
        .map(|(&v, _)| signed_bit_depth(v))
        .max()
        .unwrap_or(0);
    let eff_w = (max_d + 1).clamp(2, 64);
    writer.write_bits((eff_w - 2) as u64, 6);
    let hdr_prefix_bits = writer.bit_len() as u64;
    let mut chose_pipe = false;

    let mut n_val = 0usize;
    let mut n_zero = 0usize;
    let mut hist = DualEntropyHist::new(eff_w);
    let mut tau_max = 0u8;
    for (i, &ok) in fg_valid.iter().enumerate() {
        if ok {
            let v = best_res[i];
            n_val += 1;
            if v == 0 {
                n_zero += 1;
            } else {
                tau_max = tau_max.max(best_ws.d_bound[i]);
            }
            hist.push(v);
        }
    }

    if n_val == 0 || n_zero == n_val {
        writer.write_bits(0, 2); // mode 0: all-zero residuals
        let audit = if PIPE_AUDIT_ENABLED.load(Ordering::Relaxed) {
            Some(compute_tile_pipe_audit(
                best_res,
                &best_ws.d_bound,
                &best_ws.flip_neg,
                fg_valid,
                eff_w,
                writer.bit_len() as u64,
                hdr_prefix_bits,
                false,
            ))
        } else {
            None
        };
        return (writer, audit);
    }

    let k_hdr = k_header_bits(eff_w, 0);
    let ((sk, sb), (rk, rb)) = hist.solve_both(0);
    let (use_rice_dense, k_dense) = if rb < sb { (true, rk) } else { (false, sk) };

    // Build Candidate Mode 2 (dense Subexp / Rice+Esc16):
    let mut w_dense = writer.clone();
    w_dense.write_bits(2, 2);
    w_dense.write_bit(use_rice_dense);
    w_dense.write_bits(k_dense as u64, k_hdr);
    for (&v, &ok) in best_res.iter().zip(fg_valid.iter()) {
        if ok {
            if use_rice_dense {
                write_rice_esc(&mut w_dense, v, k_dense, eff_w);
            } else {
                write_signed_subexp(&mut w_dense, v, k_dense, eff_w);
            }
        }
    }
    let mut best_out = w_dense;

    // Candidate Mode 1a (`1` + `0`): classic N-D `encode_mask` sparse-zero + shifted nonzero Subexp.
    if n_zero * 2 > n_val && n_val >= 16 {
        let nz_mask: Vec<bool> = best_res
            .iter()
            .zip(fg_valid.iter())
            .map(|(&v, &ok)| ok && v != 0)
            .collect();
        let mut cnt = [0u64; 65];
        for (&v, &is_nz) in best_res.iter().zip(nz_mask.iter()) {
            if is_nz {
                let ev = if v > 0 { v - 1 } else { v };
                cnt[signed_bit_depth(ev).min(eff_w) as usize] += 1;
            }
        }
        let (k_nz, _) = best_signed_subexp_k(&cnt, eff_w, 0);
        let mut w_sp = writer.clone();
        w_sp.write_bits(1, 2);
        w_sp.write_bit(false); // submode 0 = classic N-D mask sparse-zero
        encode_mask(&mut w_sp, &nz_mask, eff_shape, mask_coding);
        w_sp.write_bits(k_nz as u64, k_hdr);
        for (&v, &is_nz) in best_res.iter().zip(nz_mask.iter()) {
            if is_nz {
                let ev = if v > 0 { v - 1 } else { v };
                write_signed_subexp(&mut w_sp, ev, k_nz, eff_w);
            }
        }
        if w_sp.bit_len() < best_out.bit_len() {
            best_out = w_sp;
        }
    }

    // Candidate Mode 1b (`1` + `1`): Track C zero-table `PIPE` 3-band dither-distance conditional
    // coder (`tau` zero-skip gate + nearest-boundary sign orientation + 3 byte-framed band streams).
    if n_val >= 32 && (tau_max < 120 || n_zero * 5 > n_val * 2) {
        let mut band_ori = [Vec::new(), Vec::new(), Vec::new()];
        let mut band_raw = [Vec::new(), Vec::new(), Vec::new()];
        let mut max_ori_d = 0u32;
        for i in 0..n {
            if fg_valid[i] {
                let db = best_ws.d_bound[i];
                if db <= tau_max {
                    let bi = pipe_band_index(db);
                    let r = best_res[i];
                    let r_ori = if best_ws.flip_neg[i] {
                        r.wrapping_neg()
                    } else {
                        r
                    };
                    max_ori_d = max_ori_d.max(signed_bit_depth(r_ori));
                    band_ori[bi].push(r_ori);
                    band_raw[bi].push(r);
                }
            }
        }
        let pipe_eff_w = eff_w.max((max_ori_d + 1).clamp(2, 64));
        let pipe_khdr = k_header_bits(pipe_eff_w, 0);
        let b0 = encode_pipe_band_stream(&band_ori[0], &band_raw[0], pipe_eff_w, pipe_khdr);
        let b1 = encode_pipe_band_stream(&band_ori[1], &band_raw[1], pipe_eff_w, pipe_khdr);
        let b2 = encode_pipe_band_stream(&band_ori[2], &band_raw[2], pipe_eff_w, pipe_khdr);

        let mut w_pipe = writer.clone();
        w_pipe.write_bits(1, 2);
        w_pipe.write_bit(true); // submode 1 = PIPE 3-band dither-distance conditional coder
        if pipe_eff_w != eff_w {
            w_pipe.write_bit(true);
            w_pipe.write_bits((pipe_eff_w - 2) as u64, 6);
        } else {
            w_pipe.write_bit(false);
        }
        w_pipe.write_bits(tau_max as u64, 8);
        write_unsigned_subexp(&mut w_pipe, b0.bit_len() as u64, 6, 28);
        write_unsigned_subexp(&mut w_pipe, b1.bit_len() as u64, 6, 28);
        write_unsigned_subexp(&mut w_pipe, b2.bit_len() as u64, 6, 28);
        w_pipe.append_bitwriter(&b0);
        w_pipe.append_bitwriter(&b1);
        w_pipe.append_bitwriter(&b2);
        if w_pipe.bit_len() < best_out.bit_len() {
            best_out = w_pipe;
            chose_pipe = true;
        }
    }

    // Candidate Mode 3: per-slice delta-coded `k[0..c_len]` along a heterogeneous band/Matryoshka axis (`eff_w >= 3`).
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
        let mut best_ps: Option<(usize, bool, Vec<u32>, u64)> = None;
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
                if best_ps.as_ref().is_none_or(|b| tot < b.3) {
                    best_ps = Some((ax, is_r, ks, tot));
                }
            }
        }
        if let Some((ax, is_r, ks, tot)) = best_ps
            && (writer.bit_len() as u64 + tot) < (best_out.bit_len() as u64)
        {
            let c_len = eff_shape[ax];
            let inner = strides[ax];
            let dk_w = (k_hdr + 1).max(2);
            let mut w_ps = writer;
            w_ps.write_bits(3, 2);
            w_ps.write_bits(ax as u64, 4);
            w_ps.write_bit(is_r);
            w_ps.write_bits(ks[0] as u64, k_hdr);
            for c in 1..c_len {
                let dk = (ks[c] as i64) - (ks[c - 1] as i64);
                if dk == 0 {
                    w_ps.write_bit(false);
                } else {
                    w_ps.write_bit(true);
                    write_signed_subexp(&mut w_ps, dk, 1, dk_w);
                }
            }
            for i in 0..n {
                if fg_valid[i] {
                    let kc = ks[(i / inner) % c_len];
                    if is_r {
                        write_rice_esc(&mut w_ps, best_res[i], kc, eff_w);
                    } else {
                        write_signed_subexp(&mut w_ps, best_res[i], kc, eff_w);
                    }
                }
            }
            if w_ps.bit_len() < best_out.bit_len() {
                best_out = w_ps;
                chose_pipe = false;
            }
        }
    }

    let audit = if PIPE_AUDIT_ENABLED.load(Ordering::Relaxed) {
        Some(compute_tile_pipe_audit(
            best_res,
            &best_ws.d_bound,
            &best_ws.flip_neg,
            fg_valid,
            eff_w,
            best_out.bit_len() as u64,
            hdr_prefix_bits,
            chose_pipe,
        ))
    } else {
        None
    };

    (best_out, audit)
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
    encode_dither_cond_payload_scaled(
        writer,
        q_perm,
        u_q8_perm,
        fg_valid,
        eff_shape,
        mask_coding,
        Effort::Default,
        None,
    );
}

/// Encode a dither-conditioned integer lattice with optional 64-element micro-block scale shifts.
#[allow(clippy::too_many_arguments)]
pub fn encode_dither_cond_payload_scaled(
    writer: &mut BitWriter,
    q_perm: &[i64],
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    mask_coding: MaskCoding,
    effort: Effort,
    scale_kind: Option<(&[u8], Option<(Dtype, &[u64], &[i64])>)>,
) {
    let n = q_perm.len();
    let (mut best_w, mut best_audit) = encode_dither_cond_core(
        q_perm,
        u_q8_perm,
        fg_valid,
        eff_shape,
        mask_coding,
        None,
        effort,
        scale_kind,
    );

    // Check if slices along any heterogeneous axis (`2 <= len <= 256`, `n / len >= 32`) have
    // materially different integer DC offsets (for `UniformQ8`).
    let allow_slice_dc = scale_kind.is_none() && effort != Effort::Fast;
    if allow_slice_dc && eff_shape.len() >= 2 {
        let strides = compute_axis_strides(eff_shape);
        let mut best_dc_ax: Option<(usize, i64)> = None;
        for (ax, &c_len) in eff_shape.iter().enumerate() {
            if !(2..=256).contains(&c_len) || n / c_len < 32 {
                continue;
            }
            let inner = strides[ax];
            let outer = n / (c_len * inner);
            let mut prev_m: Option<i64> = None;
            let mut max_adj_jump = 0i64;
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
                    if let Some(pm) = prev_m {
                        max_adj_jump = max_adj_jump.max(m.saturating_sub(pm).abs());
                    }
                    prev_m = Some(m);
                }
            }
            if max_adj_jump >= 3 && best_dc_ax.is_none_or(|(_, bj)| max_adj_jump > bj) {
                best_dc_ax = Some((ax, max_adj_jump));
            }
        }
        if let Some((ax, _)) = best_dc_ax {
            let (cand_w, cand_audit) = encode_dither_cond_core(
                q_perm,
                u_q8_perm,
                fg_valid,
                eff_shape,
                mask_coding,
                Some(ax),
                effort,
                scale_kind,
            );
            if cand_w.bit_len() < best_w.bit_len() {
                best_w = cand_w;
                best_audit = cand_audit;
            }
        }
    }

    if let Some(a) = best_audit
        && let Ok(mut g) = PIPE_AUDIT_ACC.lock()
    {
        g.subchunks += 1;
        g.valid_elems += a.valid_elems;
        if a.chose_pipe {
            g.pipe_chosen_tiles += 1;
        }
        if a.kt_won {
            g.kt_won_tiles += 1;
        }
        g.actual_payload_bits += a.payload_bits;
        g.actual_res_bits += a.res_bits;
        g.gated_kt_res_bits += a.gated_kt_bits;
        g.gated_oracle_res_bits += a.gated_oracle_bits;
        g.uncond_shannon_res_bits += a.uncond_bits;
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
    decode_dither_cond_payload_scaled(reader, u_q8_perm, fg_valid, eff_shape, None)
}

/// Decode `encode_dither_cond_payload_scaled` with optional 64-element micro-block scale shifts.
pub fn decode_dither_cond_payload_scaled(
    reader: &mut BitReader<'_>,
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    scale_kind: Option<(&[u8], Option<(Dtype, &[u64], &[i64])>)>,
) -> Result<Vec<i64>, LpcodecError> {
    let n = u_q8_perm.len();
    let strides = compute_axis_strides(eff_shape);

    let dc_is_perslice = reader.read_bit()?;
    let (scalar_dc, dc_slice_info): (i64, Option<(usize, Vec<i64>)>) = if dc_is_perslice {
        if scale_kind.is_some() {
            return Err(LpcodecError::InvalidHeader(
                "per-slice DC invalid on micro-block scale",
            ));
        }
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

    let has_any_ema = reader.read_bit()?;
    let mut preds = Vec::with_capacity(eff_shape.len());
    for &ax_len in eff_shape {
        if ax_len >= 2 {
            let active = reader.read_bit()?;
            if active {
                let is_ema = if has_any_ema {
                    reader.read_bit()?
                } else {
                    false
                };
                if is_ema {
                    let m_sh = (reader.read_bits(2)? as u8) + 1;
                    if m_sh > 3 {
                        return Err(LpcodecError::InvalidHeader("invalid EMA shift"));
                    }
                    preds.push(DitherAxisPred::Ema(m_sh));
                } else {
                    let c1 = read_signed_subexp(reader, 2, 6)? as i32;
                    let c2 = read_signed_subexp(reader, 2, 6)? as i32;
                    let s = sanitize_ar2(c1, c2, 4);
                    if s.c1 != c1 || s.c2 != c2 {
                        return Err(LpcodecError::InvalidHeader(
                            "unstable dither-conditioned Q4 coefs",
                        ));
                    }
                    preds.push(DitherAxisPred::Ar2(s));
                }
            } else {
                preds.push(DitherAxisPred::Zero);
            }
        } else {
            preds.push(DitherAxisPred::Zero);
        }
    }

    let eff_w = (reader.read_bits(6)? as u32) + 2;
    if eff_w > 64 {
        return Err(LpcodecError::InvalidHeader("invalid dither residual width"));
    }
    let k_hdr = k_header_bits(eff_w, 0);
    let r_mode = reader.read_bits(2)?;

    let (scale, is_microblock) = match scale_kind {
        Some((_, Some((dt, steps, d_vec)))) => (
            DitherScaleModel::IntMicroblock {
                dtype: dt,
                steps,
                d_vec,
                x_dc: scalar_dc,
            },
            true,
        ),
        Some((shifts, None)) => (
            DitherScaleModel::FloatMicroblock {
                shifts,
                fine_dc: scalar_dc,
            },
            true,
        ),
        None => (DitherScaleModel::UniformQ8, false),
    };

    let mut q_vals = if r_mode == 1 && reader.read_bit()? {
        // Submode 1b: causal 3-band `PIPE` dither-distance conditional decoder!
        let has_override_w = reader.read_bit()?;
        let pipe_eff_w = if has_override_w {
            let pw = (reader.read_bits(6)? as u32) + 2;
            if pw > 64 {
                return Err(LpcodecError::InvalidHeader("invalid PIPE eff_w"));
            }
            pw
        } else {
            eff_w
        };
        let pipe_khdr = k_header_bits(pipe_eff_w, 0);
        let tau = reader.read_bits(8)? as u8;
        if tau > 128 {
            return Err(LpcodecError::InvalidHeader("PIPE tau > 128"));
        }
        let bit_len0 = read_unsigned_subexp(reader, 6, 28)? as usize;
        let bit_len1 = read_unsigned_subexp(reader, 6, 28)? as usize;
        let bit_len2 = read_unsigned_subexp(reader, 6, 28)? as usize;
        let s0 = extract_substream_bytes(reader, bit_len0)?;
        let s1 = extract_substream_bytes(reader, bit_len1)?;
        let s2 = extract_substream_bytes(reader, bit_len2)?;
        let mut decs = [
            PipeBandDecoder::new(&s0, bit_len0, pipe_eff_w, pipe_khdr)?,
            PipeBandDecoder::new(&s1, bit_len1, pipe_eff_w, pipe_khdr)?,
            PipeBandDecoder::new(&s2, bit_len2, pipe_eff_w, pipe_khdr)?,
        ];
        let qv = inverse_dither_cond_with_preds(
            u_q8_perm,
            fg_valid,
            eff_shape,
            &preds,
            scale,
            |_idx, d_b, fn_b| {
                if d_b > tau {
                    Ok(0)
                } else {
                    decs[pipe_band_index(d_b)].next_residual(fn_b)
                }
            },
        )?;
        let [d0, d1, d2] = decs;
        d0.finish_exact()?;
        d1.finish_exact()?;
        d2.finish_exact()?;
        qv
    } else {
        let mut res = vec![0i64; n];
        match r_mode {
            0 => {}
            1 => {
                // Note: the `0` submode bit (`is_pipe == false`) was already consumed above!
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
                            return Err(LpcodecError::InvalidHeader(
                                "per-slice k delta out of range",
                            ));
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
        inverse_dither_cond_with_preds(u_q8_perm, fg_valid, eff_shape, &preds, scale, |idx, _, _| {
            Ok(res[idx])
        })?
    };

    if !is_microblock {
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
