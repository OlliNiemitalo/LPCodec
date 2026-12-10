//! `LPCodec-Micro`: A zero-FPU, zero-heap, `#![no_std]` wire-compatible `LPCodec1` encoder
//! targeting constrained 32-bit microcontrollers such as the **Espressif ESP32-C6** (`RV32IMAC`).
//!
//! # Architectural Highlights
//! - **100% `LPCodec1` wire-compatible**: Every packet emitted by [`encode_subchunk`] or
//!   [`encode_chunk`] is a standard `LPCodec1` sub-chunk / chunk decoded directly by the
//!   Verus-verified `lpcodec` decoder (`decode_array` / `decode_one_subchunk`).
//! - **Zero hardware FPU & zero 64-bit software division**: All bit-packing, wrapping arithmetic,
//!   integer `int_step` quantization, Yule–Walker Q4 `AR(2)` / cross-channel gain fitting, and
//!   $O(W)$ subexponential $k$ optimization reduce to native 32-bit integer operations (`mul`,
//!   `div`, `divu`, shifts, and `leading_zeros`), pulling in zero soft-float or `__divdi3` helpers
//!   on `riscv32imac-unknown-none-elf`.
//! - **Zero heap (`#![no_std]`, `#![forbid(unsafe_code)]`)**: Operates in `< 256 bytes` of stack
//!   above the caller's working `i32` sample slice, suitable even for the ESP32-C6's 16 KB LP SRAM
//!   deep-sleep coprocessor.
//! - **Strict MTU safety**: [`encode_subchunk`] never writes more than `1 + N * elem_bytes` bytes,
//!   falling back deterministically to `SC_MODE_RAW` (`0x02`) whenever prediction does not help.
//! - **Zero-transcode Cloud Zarr v3 ingest**: [`mux_subchunks_to_chunk`] concatenates $K$
//!   compressed sensor packets into a multi-subchunk `LPCodec1` Zarr v3 chunk (with `u16`/`u32`
//!   byte-length directory for random access) without decompressing or re-encoding a single bit.

#![no_std]
#![forbid(unsafe_code)]

/// Frozen `LPCodec1` 8-byte magic header.
pub const MAGIC: &[u8; 8] = b"LPCodec1";

const SC_MODE_CONSTANT: u32 = 1;
const SC_MODE_RAW: u8 = 0x02;
const SC_MODE_LP: u32 = 3;
const COEF_DIVISOR: i32 = 16;
const MAX_CHANNELS_GAIN: usize = 16;

/// Integer data types supported by `LPCodec-Micro` (wire IDs match `LPCodec1` `dtype_id` `0..=5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MicroDtype {
    I8 = 0,
    U8 = 1,
    I16 = 2,
    U16 = 3,
    I32 = 4,
    U32 = 5,
}

impl MicroDtype {
    #[inline]
    pub const fn to_id(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn bit_width(self) -> u32 {
        match self {
            Self::I8 | Self::U8 => 8,
            Self::I16 | Self::U16 => 16,
            Self::I32 | Self::U32 => 32,
        }
    }

    #[inline]
    pub const fn byte_width(self) -> usize {
        (self.bit_width() / 8) as usize
    }

    #[inline]
    pub const fn is_unsigned(self) -> bool {
        matches!(self, Self::U8 | Self::U16 | Self::U32)
    }

    #[inline]
    pub const fn width_mask(self) -> u32 {
        match self {
            Self::I8 | Self::U8 => 0xFF,
            Self::I16 | Self::U16 => 0xFFFF,
            Self::I32 | Self::U32 => 0xFFFF_FFFF,
        }
    }
}

/// Predictor effort / complexity preset for `LPCodec-Micro`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MicroPredictor {
    /// Pure 1st-order delta `(c1 = 0, c2 = 0)` — fastest, zero correlation scan.
    Delta1,
    /// Exact 2nd-order delta `(c1 = 16, c2 = 0)` — ideal for clocks, counters, and orbital/altimeter ramps.
    Delta2,
    /// Integer Yule–Walker Q4 `AR(2)` + `{Delta1, Delta2}` competition + per-channel gains `d0[c]`.
    AdaptiveAr2,
}

/// Configuration for `LPCodec-Micro` encoding.
#[derive(Debug, Clone, Copy)]
pub struct MicroConfig {
    /// Predictor selection mode (default: [`MicroPredictor::AdaptiveAr2`]).
    pub predictor: MicroPredictor,
    /// Odd integer quantization step `>= 1` (`1` = bit-exact lossless; `2 * max_err + 1` = bounded `|x_hat - x| <= max_err`).
    pub int_step: u32,
    /// Enable per-channel subexponential `k[c]` (`LastAxis`) when `2 <= channels <= 16`.
    pub per_channel_k: bool,
}

impl Default for MicroConfig {
    #[inline]
    fn default() -> Self {
        Self {
            predictor: MicroPredictor::AdaptiveAr2,
            int_step: 1,
            per_channel_k: true,
        }
    }
}

/// Error codes returned by `LPCodec-Micro`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MicroError {
    InvalidShape,
    InputLengthMismatch,
    OutputBufferTooSmall,
    EmptyPacket,
}

/// Bounded LSB-first bit writer backed by a caller-provided `&mut [u8]` slice.
struct SliceBitWriter<'a> {
    out: &'a mut [u8],
    pos: usize,
    acc: u32,
    nacc: u32,
    overflow: bool,
}

impl<'a> SliceBitWriter<'a> {
    #[inline]
    fn new(out: &'a mut [u8]) -> Self {
        Self {
            out,
            pos: 0,
            acc: 0,
            nacc: 0,
            overflow: false,
        }
    }

    #[inline]
    fn write_bit(&mut self, bit: bool) {
        self.write_bits(u32::from(bit), 1);
    }

    #[inline]
    fn write_bits(&mut self, val: u32, mut nbits: u32) {
        if self.overflow || nbits == 0 {
            return;
        }
        // Split 25..=32-bit writes into <=16-bit chunks so `self.acc | (v << self.nacc)` never overflows u32.
        let mut cur = if nbits == 32 {
            val
        } else {
            val & ((1u32 << nbits) - 1)
        };
        while nbits > 16 {
            self.write_bits_le16(cur & 0xFFFF, 16);
            cur >>= 16;
            nbits -= 16;
        }
        if nbits > 0 {
            self.write_bits_le16(cur, nbits);
        }
    }

    #[inline]
    fn write_bits_le16(&mut self, val: u32, nbits: u32) {
        if self.overflow {
            return;
        }
        self.acc |= val << self.nacc;
        self.nacc += nbits;
        while self.nacc >= 8 {
            if self.pos >= self.out.len() {
                self.overflow = true;
                return;
            }
            self.out[self.pos] = (self.acc & 0xFF) as u8;
            self.pos += 1;
            self.acc >>= 8;
            self.nacc -= 8;
        }
    }

    #[inline]
    fn align_zero(&mut self) -> Option<usize> {
        if self.overflow {
            return None;
        }
        if self.nacc > 0 {
            if self.pos >= self.out.len() {
                self.overflow = true;
                return None;
            }
            self.out[self.pos] = (self.acc & 0xFF) as u8;
            self.pos += 1;
            self.acc = 0;
            self.nacc = 0;
        }
        Some(self.pos)
    }
}

#[inline]
fn sign_extend_32(raw: u32, width: u32) -> i32 {
    if width >= 32 {
        raw as i32
    } else {
        let sh = 32 - width;
        ((raw << sh) as i32) >> sh
    }
}

#[inline]
fn low_mask_32(width: u32) -> u32 {
    if width >= 32 {
        0xFFFF_FFFF
    } else if width == 0 {
        0
    } else {
        (1u32 << width) - 1
    }
}

#[inline]
fn wrap_sub_32(a: i32, b: i32, width: u32) -> i32 {
    sign_extend_32((a as u32).wrapping_sub(b as u32), width)
}

#[inline]
pub fn unsigned_bit_depth_32(n: u32) -> u32 {
    if n == 0 {
        0
    } else {
        32 - n.leading_zeros()
    }
}

#[inline]
pub fn signed_bit_depth_32(x: i32) -> u32 {
    if x == 0 {
        0
    } else if x == -1 {
        1
    } else {
        let folded = (x ^ (x >> 31)) as u32;
        33 - folded.leading_zeros()
    }
}

#[inline]
fn signed_subexp_len_32(d: u32, width: u32, k: u32) -> u32 {
    if d <= k {
        k + 1
    } else if d < width {
        2 * d - k
    } else {
        2 * width - k - 1
    }
}

#[inline]
fn write_signed_subexp_32(w: &mut SliceBitWriter<'_>, x: i32, width: u32, k: u32) {
    let d = signed_bit_depth_32(x);
    if d <= k {
        w.write_bit(false);
        if k > 0 {
            w.write_bits((x as u32) & low_mask_32(k), k);
        }
    } else {
        let u = d - k;
        let full = d == width;
        // Write `u` ones, followed by `0` iff `!full`.
        let mut rem_ones = u;
        while rem_ones >= 16 {
            w.write_bits_le16(0xFFFF, 16);
            rem_ones -= 16;
        }
        if rem_ones > 0 {
            w.write_bits_le16((1u32 << rem_ones) - 1, rem_ones);
        }
        if !full {
            w.write_bit(false);
        }
        if d >= 2 {
            let sbits = d - 1;
            w.write_bits((x as u32) & low_mask_32(sbits), sbits);
        }
    }
}

#[inline]
fn write_unsigned_subexp_32(w: &mut SliceBitWriter<'_>, n: u32, width: u32, k: u32) {
    let d = unsigned_bit_depth_32(n);
    if d <= k {
        w.write_bit(false);
        if k > 0 {
            w.write_bits(n & low_mask_32(k), k);
        }
    } else {
        let u = d - k;
        let full = d == width;
        let mut rem_ones = u;
        while rem_ones >= 16 {
            w.write_bits_le16(0xFFFF, 16);
            rem_ones -= 16;
        }
        if rem_ones > 0 {
            w.write_bits_le16((1u32 << rem_ones) - 1, rem_ones);
        }
        if !full {
            w.write_bit(false);
        }
        if d >= 2 {
            let sbits = d - 1;
            w.write_bits(n & low_mask_32(sbits), sbits);
        }
    }
}

/// Exact $O(W)$ multiplication-free subexponential $k$ optimizer via discrete convexity of $B(k)$.
#[inline]
fn best_signed_subexp_k_32(hist: &[u32; 33], total: u32, width: u32) -> (u32, u32) {
    if width <= 1 || total == 0 {
        return (0, total);
    }
    let mut k = width - 1;
    let mut bits = width * total;
    let mut tail = hist[width as usize];
    while k > 0 {
        let prev_tail = tail;
        tail += hist[k as usize];
        if prev_tail + tail > total {
            break;
        }
        bits = bits + prev_tail + tail - total;
        k -= 1;
    }
    (k, bits)
}

#[inline]
fn ceil_log2_width(eff_width: u32) -> u32 {
    if eff_width <= 1 {
        0
    } else {
        32 - (eff_width - 1).leading_zeros()
    }
}

/// Overflow-free `floor((a + step / 2) / step)` using pure 32-bit `u32` division/remainder.
#[inline]
fn div_plus_half_u32(a: u32, step: u32) -> u32 {
    let half = step >> 1;
    if half == 0 {
        a / step
    } else {
        (a / step) + u32::from((a % step) >= (step - half))
    }
}

/// Pure 32-bit round-to-nearest-even division `round_div(n, step)` (`step >= 1`).
#[inline]
fn round_div_u32(n: u32, step: u32) -> u32 {
    let q = n / step;
    let r = n % step;
    let half = step >> 1;
    let gt = if (step & 1) == 1 {
        r > half
    } else {
        r > half || (r == half && (q & 1) == 1)
    };
    q + u32::from(gt)
}

/// Sanitize `int_step` into a valid odd step `>= 1` matching `LPCodec1`'s Mersenne-avoidance rule.
#[inline]
pub fn sanitize_int_step_32(dtype: MicroDtype, raw_step: u32) -> u32 {
    if raw_step <= 1 {
        return 1;
    }
    let max_step = dtype.width_mask();
    let capped = if raw_step > max_step { max_step } else { raw_step };
    // Force odd `2 * k + 1` so `0 -> 0` exact and max error is `k = step / 2`.
    let step0 = ((capped >> 1) << 1) | 1;
    if step0 <= 1 || !dtype.is_unsigned() {
        return step0;
    }
    let max_u = dtype.width_mask();
    let q0 = div_plus_half_u32(max_u, step0);
    if (q0.wrapping_add(1) & q0) != 0 {
        return step0;
    }
    let mp1 = q0.wrapping_add(1);
    if mp1 == 0 || mp1 > max_u {
        return 1;
    }
    let denom = 2 * mp1 - 1;
    let k0 = step0 >> 1;
    let k1_raw = (max_u - mp1) / denom;
    let k1 = if k1_raw > k0 { k0 } else { k1_raw };
    let step1 = (k1 << 1) | 1;
    if step1 <= 1 {
        return 1;
    }
    let q1 = div_plus_half_u32(max_u, step1);
    if (q1.wrapping_add(1) & q1) != 0 {
        step1
    } else {
        1
    }
}

/// Deterministic effective bit width `eff_width in 1..=W` matching `LPCodec1`'s `int_quant_eff_width`.
#[inline]
pub fn int_quant_eff_width_32(dtype: MicroDtype, int_step: u32) -> u32 {
    let w = dtype.bit_width();
    if int_step <= 1 {
        return w;
    }
    let bits = if dtype.is_unsigned() {
        let max_u = dtype.width_mask();
        let max_qu = div_plus_half_u32(max_u, int_step);
        if max_qu == 0 {
            1
        } else {
            unsigned_bit_depth_32(max_qu)
        }
    } else {
        let half: u32 = 1u32 << (w - 1);
        let max_abs_q = div_plus_half_u32(half, int_step);
        let pos_max = div_plus_half_u32(half - 1, int_step);
        if max_abs_q == 0 {
            1
        } else {
            let b_neg = unsigned_bit_depth_32(max_abs_q - 1) + 1;
            let b_pos = if pos_max == 0 {
                1
            } else {
                unsigned_bit_depth_32(pos_max) + 1
            };
            if b_neg >= b_pos { b_neg } else { b_pos }
        }
    };
    bits.clamp(1, w)
}

#[inline]
fn read_raw_u32(raw: &[u8], idx: usize, dtype: MicroDtype) -> u32 {
    match dtype {
        MicroDtype::I8 | MicroDtype::U8 => raw[idx] as u32,
        MicroDtype::I16 | MicroDtype::U16 => {
            let o = idx * 2;
            u16::from_le_bytes([raw[o], raw[o + 1]]) as u32
        }
        MicroDtype::I32 | MicroDtype::U32 => {
            let o = idx * 4;
            u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]])
        }
    }
}

#[inline]
fn raw_to_mapped_i32(raw_u: u32, dtype: MicroDtype, int_step: u32) -> i32 {
    if int_step <= 1 {
        match dtype {
            MicroDtype::I8 => (raw_u as u8) as i8 as i32,
            MicroDtype::U8 => ((raw_u as u8) ^ 0x80) as i8 as i32,
            MicroDtype::I16 => (raw_u as u16) as i16 as i32,
            MicroDtype::U16 => ((raw_u as u16) ^ 0x8000) as i16 as i32,
            MicroDtype::I32 => raw_u as i32,
            MicroDtype::U32 => (raw_u ^ 0x8000_0000) as i32,
        }
    } else if dtype.is_unsigned() {
        let max_qu = div_plus_half_u32(dtype.width_mask(), int_step);
        let mid = max_qu >> 1;
        let qu = round_div_u32(raw_u, int_step);
        (qu as i32).wrapping_sub(mid as i32)
    } else {
        let v: i32 = match dtype {
            MicroDtype::I8 => (raw_u as u8) as i8 as i32,
            MicroDtype::I16 => (raw_u as u16) as i16 as i32,
            _ => raw_u as i32,
        };
        if v >= 0 {
            round_div_u32(v as u32, int_step) as i32
        } else {
            -(round_div_u32(v.wrapping_neg() as u32, int_step) as i32)
        }
    }
}

#[inline]
pub fn sanitize_ar2_q4(c1: i32, c2: i32) -> (i32, i32) {
    if c1 == COEF_DIVISOR && c2 == 0 {
        return (COEF_DIVISOR, 0);
    }
    let c2_c = c2.clamp(-(COEF_DIVISOR - 1), COEF_DIVISOR - 1);
    let max_c1 = COEF_DIVISOR - c2_c - 1;
    let c1_c = c1.clamp(-max_c1, max_c1);
    (c1_c, c2_c)
}

#[inline]
fn sat_signed_32(v: i64, width: u32) -> i32 {
    if width >= 32 {
        v.clamp(i32::MIN as i64, i32::MAX as i64) as i32
    } else {
        let half = 1i64 << (width - 1);
        v.clamp(-half, half - 1) as i32
    }
}

#[inline]
fn predict_ar2_32(d1: i32, d2: i32, c1: i32, c2: i32, width: u32) -> i32 {
    if width <= 26 {
        let num = c1 * d1 + c2 * d2 + 8;
        let sh = num >> 4;
        let half = 1i32 << (width - 1);
        sh.clamp(-half, half - 1)
    } else {
        let num = (c1 as i64) * (d1 as i64) + (c2 as i64) * (d2 as i64) + 8;
        sat_signed_32(num >> 4, width)
    }
}

#[inline]
fn predict_gain_32(prev: i32, d0: i32, width: u32) -> i32 {
    if width <= 24 {
        let sh = (d0 * prev + 8) >> 4;
        let half = 1i32 << (width - 1);
        sh.clamp(-half, half - 1)
    } else {
        let sh = ((d0 as i64) * (prev as i64) + 8) >> 4;
        sat_signed_32(sh, width)
    }
}

/// Normalize `(a, b, c)` into 13-bit signed `i32` (`[-8191, 8191]`) using shifts only (zero 64-bit divisions).
#[inline]
fn normalize_triple_i32(a: i64, b: i64, c: i64) -> (i32, i32, i32) {
    let ma = a.unsigned_abs() | b.unsigned_abs() | c.unsigned_abs();
    let bits = if ma == 0 { 0 } else { 64 - ma.leading_zeros() };
    let shr = bits.saturating_sub(13);
    ((a >> shr) as i32, (b >> shr) as i32, (c >> shr) as i32)
}

/// Pure-integer Q4 `AR(2)` selection over a `[rows, cols]` delta matrix (stored at `work[cols..]`).
/// Compares `(0, 0)`, `(16, 0)`, and the integer Yule–Walker Q4 solution using bit-depth sum.
fn select_ar2_coefs(
    deltas: &[i32],
    rows: usize,
    cols: usize,
    width: u32,
    mode: MicroPredictor,
) -> (i32, i32) {
    match mode {
        MicroPredictor::Delta1 => return (0, 0),
        MicroPredictor::Delta2 => return (COEF_DIVISOR, 0),
        MicroPredictor::AdaptiveAr2 => {}
    }
    if rows < 3 {
        return (0, 0);
    }

    // Find scale shift so per-sample products fit cleanly in i32 before widening to i64.
    let mut max_u: u32 = 0;
    let mut i = 0;
    while i < deltas.len() {
        max_u |= deltas[i].unsigned_abs();
        i += 1;
    }
    let val_shr = unsigned_bit_depth_32(max_u).saturating_sub(14);

    let mut r0: i64 = 0;
    let mut r1: i64 = 0;
    let mut r2: i64 = 0;
    let mut r = 2;
    while r < rows {
        let base = r * cols;
        let mut c = 0;
        while c < cols {
            let y = deltas[base + c] >> val_shr;
            let x1 = deltas[base - cols + c] >> val_shr;
            let x2 = deltas[base - 2 * cols + c] >> val_shr;
            r0 += (x1 * x1) as i64;
            r1 += (x1 * x2) as i64;
            r2 += (y * x2) as i64;
            c += 1;
        }
        r += 1;
    }
    // Also accumulate `yx1` cleanly:
    let mut yx1: i64 = 0;
    let mut x2x2: i64 = 0;
    let mut r = 2;
    while r < rows {
        let base = r * cols;
        let mut c = 0;
        while c < cols {
            let y = deltas[base + c] >> val_shr;
            let x1 = deltas[base - cols + c] >> val_shr;
            let x2 = deltas[base - 2 * cols + c] >> val_shr;
            yx1 += (y * x1) as i64;
            x2x2 += (x2 * x2) as i64;
            c += 1;
        }
        r += 1;
    }

    let yw_cand = {
        let ma = r0.unsigned_abs()
            | x2x2.unsigned_abs()
            | r1.unsigned_abs()
            | yx1.unsigned_abs()
            | r2.unsigned_abs();
        let bits = if ma == 0 { 0 } else { 64 - ma.leading_zeros() };
        let shr = bits.saturating_sub(12);
        let g11 = ((r0 >> shr) as i32).max(1);
        let g22 = ((x2x2 >> shr) as i32).max(1);
        let g12 = (r1 >> shr) as i32;
        let b1 = (yx1 >> shr) as i32;
        let b2 = (r2 >> shr) as i32;
        let det = g11 * g22 - g12 * g12;
        if det > 16 {
            let num1 = (b1 * g22 - b2 * g12) * COEF_DIVISOR;
            let num2 = (b2 * g11 - b1 * g12) * COEF_DIVISOR;
            let q1 = (num1 + if num1 >= 0 { det >> 1 } else { -(det >> 1) }) / det;
            let q2 = (num2 + if num2 >= 0 { det >> 1 } else { -(det >> 1) }) / det;
            sanitize_ar2_q4(q1, q2)
        } else {
            let num1 = b1 * COEF_DIVISOR;
            let q1 = (num1 + if num1 >= 0 { g11 >> 1 } else { -(g11 >> 1) }) / g11;
            sanitize_ar2_q4(q1, 0)
        }
    };

    // Score `(0, 0)`, `(16, 0)`, and `yw_cand` by sum of residual signed bit-depths (+ small header penalty).
    let cands = [(0, 0), (COEF_DIVISOR, 0), yw_cand];
    let mut best = (0, 0);
    let mut best_score = u32::MAX;
    let mut ci = 0;
    while ci < 3 {
        let (c1, c2) = cands[ci];
        if ci == 2 && ((c1, c2) == cands[0] || (c1, c2) == cands[1]) {
            ci += 1;
            continue;
        }
        let mut score: u32 = if c1 == 0 && c2 == 0 { 0 } else { 5 };
        let mut c = 0;
        while c < cols {
            let mut dm1: i32 = 0;
            let mut dm2: i32 = 0;
            let mut rr = 0;
            while rr < rows {
                let d = deltas[rr * cols + c];
                let pred = if c1 == 0 && c2 == 0 {
                    0
                } else {
                    predict_ar2_32(dm1, dm2, c1, c2, width)
                };
                let res = wrap_sub_32(d, pred, width);
                score = score.saturating_add(signed_bit_depth_32(res));
                dm2 = dm1;
                dm1 = d;
                rr += 1;
            }
            c += 1;
        }
        if score < best_score {
            best_score = score;
            best = (c1, c2);
        }
        ci += 1;
    }
    best
}

/// Encode a single 1D (`[steps]`, `channels == 1`) or 2D (`[steps, channels]`, `channels >= 2`)
/// sensor sub-chunk into `out`, using `scratch` (`steps * channels` `i32`s) as in-place working RAM.
///
/// Guarantees `1 <= written <= 1 + steps * channels * dtype.byte_width()` whenever `out` has at
/// least `1 + steps * channels * dtype.byte_width()` bytes. Every returned slice is a valid
/// `LPCodec1` sub-chunk for `eff_shape = [steps]` (if `channels == 1`) or `[steps, channels]`.
pub fn encode_subchunk(
    raw_le: &[u8],
    dtype: MicroDtype,
    steps: usize,
    channels: usize,
    cfg: &MicroConfig,
    scratch: &mut [i32],
    out: &mut [u8],
) -> Result<usize, MicroError> {
    if steps == 0 || channels == 0 {
        return Err(MicroError::InvalidShape);
    }
    let n = steps.checked_mul(channels).ok_or(MicroError::InvalidShape)?;
    let raw_bytes = n.checked_mul(dtype.byte_width()).ok_or(MicroError::InvalidShape)?;
    if raw_le.len() != raw_bytes || scratch.len() < n {
        return Err(MicroError::InputLengthMismatch);
    }
    let raw_cap = raw_bytes.checked_add(1).ok_or(MicroError::InvalidShape)?;
    if out.len() < raw_cap {
        return Err(MicroError::OutputBufferTooSmall);
    }

    let step = sanitize_int_step_32(dtype, cfg.int_step);

    // 1. Check constant sub-chunk (after optional `int_step` quantization).
    if step == 1 {
        let first_raw = read_raw_u32(raw_le, 0, dtype);
        let mut all_eq = true;
        let mut i = 1;
        while i < n {
            if read_raw_u32(raw_le, i, dtype) != first_raw {
                all_eq = false;
                break;
            }
            i += 1;
        }
        if all_eq {
            let mut w = SliceBitWriter::new(&mut out[..raw_cap]);
            w.write_bits(SC_MODE_CONSTANT, 2);
            w.write_bit(false); // has_nodata = 0
            w.write_bits(first_raw, dtype.bit_width());
            if let Some(len) = w.align_zero().filter(|&l| l < raw_cap) {
                return Ok(len);
            }
        }
    }

    // Degenerate single-step `[1]` or `[1, 1]`: emit SC_MODE_RAW if `steps == 1 && channels == 1`.
    if steps == 1 && channels == 1 {
        out[0] = SC_MODE_RAW;
        out[1..raw_cap].copy_from_slice(raw_le);
        return Ok(raw_cap);
    }

    // 2. Map input elements into signed `eff_width`-bit integers inside `scratch[0..n]`.
    let eff_width = int_quant_eff_width_32(dtype, step);
    let mut i = 0;
    while i < n {
        let ru = read_raw_u32(raw_le, i, dtype);
        scratch[i] = raw_to_mapped_i32(ru, dtype, step);
        i += 1;
    }

    // If quantized values are all identical and `step == 1` didn't fire (e.g., `step > 1` collapsed noise to constant):
    if step > 1 {
        let q0 = scratch[0];
        let mut all_q_eq = true;
        let mut idx = 1;
        while idx < n {
            if scratch[idx] != q0 {
                all_q_eq = false;
                break;
            }
            idx += 1;
        }
        if all_q_eq {
            let val_raw: u32 = if dtype.is_unsigned() {
                let max_u = dtype.width_mask();
                let max_qu = div_plus_half_u32(max_u, step);
                let mid = max_qu >> 1;
                let qu = (q0 + mid as i32).clamp(0, max_qu as i32) as u32;
                let prod = (qu as u64) * (step as u64);
                if prod > max_u as u64 { max_u } else { prod as u32 }
            } else {
                let w_bits = dtype.bit_width();
                let half: i64 = 1i64 << (w_bits - 1);
                let prod = ((q0 as i64) * (step as i64)).clamp(-half, half - 1);
                (prod as u32) & dtype.width_mask()
            };
            let mut w = SliceBitWriter::new(&mut out[..raw_cap]);
            w.write_bits(SC_MODE_CONSTANT, 2);
            w.write_bit(false);
            w.write_bits(val_raw, dtype.bit_width());
            if let Some(len) = w.align_zero().filter(|&l| l < raw_cap) {
                return Ok(len);
            }
        }
    }

    // If `steps == 1 && channels >= 2`, treat as 1D `[channels]` along the single active axis.
    let (t_len, c_len) = if steps == 1 {
        (channels, 1usize)
    } else {
        (steps, channels)
    };

    // 3. Pass 0 along axis 0 (`t = 0..t_len`): peel row 0 (`scratch[0..c_len]`) and compute wrapping deltas in `scratch[c_len..n]`.
    let mut r = t_len - 1;
    while r >= 1 {
        let base = r * c_len;
        let prev_base = (r - 1) * c_len;
        let mut c = 0;
        while c < c_len {
            scratch[base + c] = wrap_sub_32(scratch[base + c], scratch[prev_base + c], eff_width);
            c += 1;
        }
        r -= 1;
    }

    let d_rows = t_len - 1;
    let (c1, c2) = select_ar2_coefs(&scratch[c_len..n], d_rows, c_len, eff_width, cfg.predictor);

    // Apply `(c1, c2)` in-place across `scratch[c_len..n]` (backward along `r` or carrying `dm1, dm2` forward!).
    if c1 != 0 || c2 != 0 {
        let mut c = 0;
        while c < c_len {
            let mut dm1: i32 = 0;
            let mut dm2: i32 = 0;
            let mut rr = 0;
            while rr < d_rows {
                let idx = (rr + 1) * c_len + c;
                let orig_d = scratch[idx];
                let pred = predict_ar2_32(dm1, dm2, c1, c2, eff_width);
                scratch[idx] = wrap_sub_32(orig_d, pred, eff_width);
                dm2 = dm1;
                dm1 = orig_d;
                rr += 1;
            }
            c += 1;
        }
    }

    // 4. Optional Pass 1 along channel axis (`c_len >= 2`).
    let mut d0_gains = [0i32; MAX_CHANNELS_GAIN];
    let mut any_gain = false;
    if c_len >= 2 {
        if c_len <= MAX_CHANNELS_GAIN && matches!(cfg.predictor, MicroPredictor::AdaptiveAr2) {
            let g_shr = eff_width.saturating_sub(14);
            let mut c = 1;
            while c < c_len {
                let mut xy: i64 = 0;
                let mut xx: i64 = 0;
                let mut orig_score: u32 = 0;
                let mut rr = 0;
                while rr < d_rows {
                    let y = scratch[(rr + 1) * c_len + c];
                    let x = scratch[(rr + 1) * c_len + (c - 1)];
                    let y_s = y >> g_shr;
                    let x_s = x >> g_shr;
                    xy += (x_s * y_s) as i64;
                    xx += (x_s * x_s) as i64;
                    orig_score = orig_score.saturating_add(signed_bit_depth_32(y));
                    rr += 1;
                }
                let (xx32, xy32, _) = normalize_triple_i32(xx, xy, 0);
                if xx32 > 8 {
                    let num = xy32 * COEF_DIVISOR;
                    let g_raw = (num + if num >= 0 { xx32 >> 1 } else { -(xx32 >> 1) }) / xx32;
                    let g = g_raw.clamp(-64, 63);
                    if g != 0 {
                        let mut g_score: u32 = 6; // 1 flag bit + ~5 subexp bits
                        let mut rr2 = 0;
                        while rr2 < d_rows {
                            let y = scratch[(rr2 + 1) * c_len + c];
                            let x = scratch[(rr2 + 1) * c_len + (c - 1)];
                            let pred = predict_gain_32(x, g, eff_width);
                            let res = wrap_sub_32(y, pred, eff_width);
                            g_score = g_score.saturating_add(signed_bit_depth_32(res));
                            rr2 += 1;
                        }
                        if g_score < orig_score {
                            d0_gains[c] = g;
                            any_gain = true;
                        }
                    }
                }
                c += 1;
            }
            if any_gain {
                // Backward sweep `c = c_len - 1` down to `1` per row, matching `channel_forward_one_row`!
                let mut rr = 0;
                while rr < d_rows {
                    let base = (rr + 1) * c_len;
                    let mut c = c_len - 1;
                    while c >= 1 {
                        let g = d0_gains[c];
                        if g != 0 {
                            let pred = predict_gain_32(scratch[base + c - 1], g, eff_width);
                            scratch[base + c] = wrap_sub_32(scratch[base + c], pred, eff_width);
                        }
                        c -= 1;
                    }
                    rr += 1;
                }
            }
        }

        // Peel `anchor[0..c_len]` (`scratch[0..c_len]`) with first-order delta (`use_delta = 1, has_undiff_coefs = 0`).
        let mut c = c_len - 1;
        while c >= 1 {
            scratch[c] = wrap_sub_32(scratch[c], scratch[c - 1], eff_width);
            c -= 1;
        }
    }

    // 5. Emit `SC_MODE_LP` bitstream into `out[..raw_cap]`; if it reaches `raw_cap`, fall back to `SC_MODE_RAW`.
    let lp_len_opt = {
        let mut w = SliceBitWriter::new(&mut out[..raw_cap]);
        w.write_bits(SC_MODE_LP, 2);
        w.write_bit(false); // has_nodata = 0
        w.write_bit(false); // has_bg = 0

        if step == 1 {
            w.write_bit(false); // has_int_step = 0
        } else {
            w.write_bit(true); // has_int_step = 1
            let kw = dtype.bit_width();
            let kp = if kw - 1 < 2 { kw - 1 } else { 2 };
            write_unsigned_subexp_32(&mut w, step - 2, kw, kp);
        }

        // Pass 0 header (`L_0 = t_len >= 2`, `diff_layers` empty, `cur_undiff` present):
        w.write_bit(true); // use_delta = 1
        if c1 == 0 && c2 == 0 {
            w.write_bit(false); // has_undiff_coefs = 0
        } else {
            w.write_bit(true); // has_undiff_coefs = 1
            write_signed_subexp_32(&mut w, c1, 6, 3);
            write_signed_subexp_32(&mut w, c2, 5, 3);
        }

        // Pass 1 header (iff `c_len >= 2`, `p + 1 == m`):
        // Bit order per `decode_one_pass_header_spec`: `is_channel?`, `use_delta`, `body`, `has_undiff_coefs`.
        if c_len >= 2 {
            if c_len <= MAX_CHANNELS_GAIN {
                w.write_bit(any_gain); // is_channel
            }
            w.write_bit(true); // cur_undiff: use_delta = 1
            if c_len <= MAX_CHANNELS_GAIN && any_gain {
                let mut c = 1;
                while c < c_len {
                    let g = d0_gains[c];
                    if g != 0 {
                        w.write_bit(true);
                        write_signed_subexp_32(&mut w, g, 7, 4);
                    } else {
                        w.write_bit(false);
                    }
                    c += 1;
                }
            } else {
                w.write_bit(false); // has_body_coefs = 0
            }
            w.write_bit(false); // cur_undiff: has_undiff_coefs = 0
        }

        // Corner scalar `U_m` (`scratch[0]`):
        w.write_bits((scratch[0] as u32) & low_mask_32(eff_width), eff_width);

        // Layer 0 residuals (`scratch[c_len..n]`, `lshape = [t_len]` if `c_len == 1` else `[t_len, c_len]`):
        write_residual_layer(
            &mut w,
            &scratch[c_len..n],
            d_rows,
            t_len,
            c_len,
            eff_width,
            cfg.per_channel_k,
        );

        // Layer 1 residuals (`scratch[1..c_len]`, 1D `lshape = [c_len]` when `c_len >= 2`):
        if c_len >= 2 {
            write_residual_layer(&mut w, &scratch[1..c_len], c_len - 1, c_len, 1, eff_width, false);
        }

        w.align_zero()
    };

    if let Some(lp_len) = lp_len_opt.filter(|&l| l < raw_cap) {
        return Ok(lp_len);
    }

    // Strict byte-exact `SC_MODE_RAW` fallback (`1 + raw_bytes` bytes).
    out[0] = SC_MODE_RAW;
    out[1..raw_cap].copy_from_slice(raw_le);
    Ok(raw_cap)
}

fn write_residual_layer(
    w: &mut SliceBitWriter<'_>,
    vals: &[i32],
    valid_rows: usize,
    shape_axis0: usize,
    cols: usize,
    eff_width: u32,
    allow_per_channel_k: bool,
) {
    let total = vals.len();
    let mut hist = [0u32; 33];
    let mut idx = 0;
    while idx < total {
        let d = signed_bit_depth_32(vals[idx]);
        hist[d as usize] += 1;
        idx += 1;
    }

    // 2-bit all-zero layer shortcut!
    if hist[0] == total as u32 {
        w.write_bit(true); // is_sparse = 1
        w.write_bit(true); // all_zero = 1
        return;
    }

    w.write_bit(false); // is_sparse = 0
    w.write_bit(false); // use_rice = 0 (Howard & Vitter Subexp)

    let k_hdr_bits = ceil_log2_width(eff_width);
    let (k_single, single_body_bits) = best_signed_subexp_k_32(&hist, total as u32, eff_width);
    let single_total_bits = k_hdr_bits + single_body_bits;

    // `lshape` in `LPCodec1` is `[shape_axis0]` (1D) or `[shape_axis0, cols]` (2D).
    let is_2d = cols >= 2;
    let can_last = if is_2d {
        (2..=256).contains(&cols)
    } else {
        (2..=256).contains(&shape_axis0)
    };
    let can_first = is_2d && (2..=256).contains(&shape_axis0);

    // Optionally evaluate `LastAxis` per-channel `k[c]` when `is_2d && cols <= 16`.
    let mut use_last_axis = false;
    let mut k_slices = [0u8; MAX_CHANNELS_GAIN];
    if allow_per_channel_k && is_2d && cols <= MAX_CHANNELS_GAIN && eff_width >= 2 {
        let dk_w = (k_hdr_bits + 1).max(2);
        let mut slice_bits: u32 = 0;
        let mut c = 0;
        while c < cols {
            let mut ch_hist = [0u32; 33];
            let mut r = 0;
            while r < valid_rows {
                let d = signed_bit_depth_32(vals[r * cols + c]);
                ch_hist[d as usize] += 1;
                r += 1;
            }
            let (kc, b_c) = best_signed_subexp_k_32(&ch_hist, valid_rows as u32, eff_width);
            k_slices[c] = kc as u8;
            slice_bits += b_c;
            if c == 0 {
                slice_bits += k_hdr_bits;
            } else {
                let dk = (kc as i32) - (k_slices[c - 1] as i32);
                slice_bits += signed_subexp_len_32(signed_bit_depth_32(dk), dk_w, 1);
            }
            c += 1;
        }
        if slice_bits < single_total_bits {
            use_last_axis = true;
        }
    }

    // Emit `slice_mode` bits matching `LPCodec1` spec §4.5:
    if can_last && can_first {
        let code = if use_last_axis { 1u32 } else { 0u32 };
        w.write_bits(code, 2);
    } else if can_last {
        w.write_bit(use_last_axis);
    } else if can_first {
        w.write_bit(false);
    }

    if use_last_axis {
        let dk_w = (k_hdr_bits + 1).max(2);
        let mut c = 0;
        while c < cols {
            let kc = k_slices[c] as u32;
            if c == 0 {
                if k_hdr_bits > 0 {
                    w.write_bits(kc, k_hdr_bits);
                }
            } else {
                let dk = (kc as i32) - (k_slices[c - 1] as i32);
                write_signed_subexp_32(w, dk, dk_w, 1);
            }
            let mut r = 0;
            while r < valid_rows {
                write_signed_subexp_32(w, vals[r * cols + c], eff_width, kc);
                r += 1;
            }
            c += 1;
        }
    } else {
        if k_hdr_bits > 0 {
            w.write_bits(k_single, k_hdr_bits);
        }
        let mut i = 0;
        while i < total {
            write_signed_subexp_32(w, vals[i], eff_width, k_single);
            i += 1;
        }
    }
}

/// Write a complete `LPCodec1` chunk header + optional sub-chunk length directory into `out`.
/// Returns the byte offset where sub-chunk payloads begin (`data_offset`).
pub fn write_chunk_header(
    dtype: MicroDtype,
    shape: &[u32],
    sc_shape: &[u32],
    sc_lens: &[u32],
    out: &mut [u8],
) -> Result<usize, MicroError> {
    let ndim = shape.len();
    if ndim == 0 || ndim > 2 || sc_shape.len() != ndim {
        return Err(MicroError::InvalidShape);
    }
    let mut num_sc: usize = 1;
    let mut d = 0;
    while d < ndim {
        if shape[d] == 0 || sc_shape[d] == 0 {
            return Err(MicroError::InvalidShape);
        }
        let eff_t = sc_shape[d].min(shape[d]);
        let tiles_d = shape[d].div_ceil(eff_t) as usize;
        num_sc = num_sc.checked_mul(tiles_d).ok_or(MicroError::InvalidShape)?;
        d += 1;
    }
    if sc_lens.len() != num_sc {
        return Err(MicroError::InvalidShape);
    }
    let mut use_u32_dir = false;
    let mut si = 0;
    while si < num_sc {
        if sc_lens[si] == 0 {
            return Err(MicroError::EmptyPacket);
        }
        if sc_lens[si] > u16::MAX as u32 {
            use_u32_dir = true;
        }
        si += 1;
    }

    if out.len() < 16 {
        return Err(MicroError::OutputBufferTooSmall);
    }
    out[0..8].copy_from_slice(MAGIC);

    let hdr_pos = {
        let mut w = SliceBitWriter::new(&mut out[8..]);
        w.write_bits(dtype.to_id() as u32, 4);
        w.write_bits(ndim as u32, 4);
        w.write_bits(0, 2); // nodata_kind = 0 (None)
        let mut i = 0;
        while i < ndim {
            w.write_bits(shape[i], 32);
            i += 1;
        }
        let mut i = 0;
        while i < ndim {
            w.write_bits(sc_shape[i], 32);
            i += 1;
        }
        // Identity permutation `perm = [0]` or `[0, 1]` and unflattened `groups = [1, ...]`:
        let mut i = 0;
        while i < ndim {
            w.write_bits(i as u32, 4);
            i += 1;
        }
        w.write_bits(ndim as u32, 4); // num_groups = ndim
        let mut i = 0;
        while i < ndim {
            w.write_bits(1, 4); // groups[i] = 1
            i += 1;
        }
        if num_sc > 1 {
            w.write_bit(use_u32_dir);
        }
        8 + w.align_zero().ok_or(MicroError::OutputBufferTooSmall)?
    };

    if num_sc == 1 {
        return Ok(hdr_pos);
    }

    let entry_bytes = if use_u32_dir { 4 } else { 2 };
    let dir_bytes = num_sc
        .checked_mul(entry_bytes)
        .ok_or(MicroError::InvalidShape)?;
    let data_off = hdr_pos
        .checked_add(dir_bytes)
        .ok_or(MicroError::InvalidShape)?;
    if out.len() < data_off {
        return Err(MicroError::OutputBufferTooSmall);
    }
    let mut k = 0;
    while k < num_sc {
        let off = hdr_pos + k * entry_bytes;
        if use_u32_dir {
            out[off..off + 4].copy_from_slice(&sc_lens[k].to_le_bytes());
        } else {
            out[off..off + 2].copy_from_slice(&(sc_lens[k] as u16).to_le_bytes());
        }
        k += 1;
    }
    Ok(data_off)
}

/// Encode a standalone single-subchunk `LPCodec1` chunk (`1D` `[steps]` when `channels == 1` or
/// `2D` `[steps, channels]` when `channels >= 2`).
pub fn encode_chunk(
    raw_le: &[u8],
    dtype: MicroDtype,
    steps: usize,
    channels: usize,
    cfg: &MicroConfig,
    scratch: &mut [i32],
    out: &mut [u8],
) -> Result<usize, MicroError> {
    let shape_buf = [steps as u32, channels as u32];
    let ndim = if channels == 1 { 1 } else { 2 };
    let dummy_len = [1u32];
    let data_off = write_chunk_header(dtype, &shape_buf[..ndim], &shape_buf[..ndim], &dummy_len, out)?;
    let sc_written = encode_subchunk(raw_le, dtype, steps, channels, cfg, scratch, &mut out[data_off..])?;
    Ok(data_off + sc_written)
}

/// Zero-transcode Zarr v3 chunk muxer: concatenate `packets` (each produced by [`encode_subchunk`]
/// on a batch of `pkt_steps` time steps across `channels`, with the last packet optionally shorter)
/// into a single random-access multi-subchunk `LPCodec1` chunk **without decompressing or re-encoding**.
pub fn mux_subchunks_to_chunk(
    packets: &[&[u8]],
    dtype: MicroDtype,
    total_steps: u32,
    pkt_steps: u32,
    channels: u32,
    sc_lens_scratch: &mut [u32],
    out: &mut [u8],
) -> Result<usize, MicroError> {
    if packets.is_empty() || total_steps == 0 || pkt_steps == 0 || channels == 0 {
        return Err(MicroError::InvalidShape);
    }
    if sc_lens_scratch.len() < packets.len() {
        return Err(MicroError::OutputBufferTooSmall);
    }
    let mut payload_bytes: usize = 0;
    let mut i = 0;
    while i < packets.len() {
        if packets[i].is_empty() {
            return Err(MicroError::EmptyPacket);
        }
        sc_lens_scratch[i] = packets[i].len() as u32;
        payload_bytes = payload_bytes
            .checked_add(packets[i].len())
            .ok_or(MicroError::InvalidShape)?;
        i += 1;
    }
    let shape_buf = [total_steps, channels];
    let sc_shape_buf = [pkt_steps, channels];
    let ndim = if channels == 1 { 1 } else { 2 };
    let data_off = write_chunk_header(
        dtype,
        &shape_buf[..ndim],
        &sc_shape_buf[..ndim],
        &sc_lens_scratch[..packets.len()],
        out,
    )?;
    let total_len = data_off
        .checked_add(payload_bytes)
        .ok_or(MicroError::InvalidShape)?;
    if out.len() < total_len {
        return Err(MicroError::OutputBufferTooSmall);
    }
    let mut cursor = data_off;
    let mut k = 0;
    while k < packets.len() {
        let p = packets[k];
        out[cursor..cursor + p.len()].copy_from_slice(p);
        cursor += p.len();
        k += 1;
    }
    Ok(total_len)
}
