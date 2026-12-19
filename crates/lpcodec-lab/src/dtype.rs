use crate::error::LpcodecError;

/// Supported element data types (all 12 integer and IEEE 754 floating-point widths).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
    F16,
    BF16,
}

impl Dtype {
    #[inline]
    pub const fn bit_width(self) -> u32 {
        match self {
            Self::I8 | Self::U8 => 8,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 32,
            Self::I64 | Self::U64 | Self::F64 => 64,
        }
    }

    #[inline]
    pub const fn byte_width(self) -> usize {
        (self.bit_width() / 8) as usize
    }

    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::BF16 | Self::F32 | Self::F64)
    }

    #[inline]
    pub const fn is_unsigned_int(self) -> bool {
        matches!(self, Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }

    #[inline]
    pub const fn width_mask(self) -> u64 {
        match self {
            Self::I8 | Self::U8 => 0xFF,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 0xFFFF,
            Self::I32 | Self::U32 | Self::F32 => 0xFFFF_FFFF,
            Self::I64 | Self::U64 | Self::F64 => u64::MAX,
        }
    }

    #[inline]
    pub const fn mantissa_bits(self) -> u32 {
        match self {
            Self::F16 => 10,
            Self::BF16 => 7,
            Self::F32 => 23,
            Self::F64 => 52,
            _ => 0,
        }
    }

    #[inline]
    pub const fn exp_bits(self) -> u32 {
        match self {
            Self::F16 => 5,
            Self::BF16 | Self::F32 => 8,
            Self::F64 => 11,
            _ => 0,
        }
    }

    #[inline]
    pub const fn to_id(self) -> u8 {
        match self {
            Self::I8 => 0,
            Self::U8 => 1,
            Self::I16 => 2,
            Self::U16 => 3,
            Self::I32 => 4,
            Self::U32 => 5,
            Self::I64 => 6,
            Self::U64 => 7,
            Self::F32 => 8,
            Self::F64 => 9,
            Self::F16 => 10,
            Self::BF16 => 11,
        }
    }

    #[inline]
    pub const fn from_id(id: u8) -> Option<Self> {
        match id {
            0 => Some(Self::I8),
            1 => Some(Self::U8),
            2 => Some(Self::I16),
            3 => Some(Self::U16),
            4 => Some(Self::I32),
            5 => Some(Self::U32),
            6 => Some(Self::I64),
            7 => Some(Self::U64),
            8 => Some(Self::F32),
            9 => Some(Self::F64),
            10 => Some(Self::F16),
            11 => Some(Self::BF16),
            _ => None,
        }
    }

    pub fn from_numpy_name(name: &str) -> Option<Self> {
        match name {
            "int8" | "i1" | "|i1" => Some(Self::I8),
            "uint8" | "u1" | "|u1" => Some(Self::U8),
            "int16" | "i2" | "<i2" => Some(Self::I16),
            "uint16" | "u2" | "<u2" => Some(Self::U16),
            "int32" | "i4" | "<i4" => Some(Self::I32),
            "uint32" | "u4" | "<u4" => Some(Self::U32),
            "int64" | "i8" | "<i8" => Some(Self::I64),
            "uint64" | "u8" | "<u8" => Some(Self::U64),
            "float16" | "f2" | "<f2" => Some(Self::F16),
            "bfloat16" | "bf16" | "<V2" => Some(Self::BF16),
            "float32" | "f4" | "<f4" => Some(Self::F32),
            "float64" | "f8" | "<f8" => Some(Self::F64),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::I8 => "int8",
            Self::U8 => "uint8",
            Self::I16 => "int16",
            Self::U16 => "uint16",
            Self::I32 => "int32",
            Self::U32 => "uint32",
            Self::I64 => "int64",
            Self::U64 => "uint64",
            Self::F16 => "float16",
            Self::BF16 => "bfloat16",
            Self::F32 => "float32",
            Self::F64 => "float64",
        }
    }
}

/// Pure-integer IEEE 754 `NaN` bit check (`exp == all_ones && mantissa != 0`) across `F16/BF16/F32/F64`.
#[inline]
pub const fn raw_float_is_nan(dtype: Dtype, raw: u64) -> bool {
    match dtype {
        Dtype::F16 => (raw & 0x7C00) == 0x7C00 && (raw & 0x03FF) != 0,
        Dtype::BF16 => (raw & 0x7F80) == 0x7F80 && (raw & 0x007F) != 0,
        Dtype::F32 => (raw & 0x7F80_0000) == 0x7F80_0000 && (raw & 0x007F_FFFF) != 0,
        Dtype::F64 => {
            (raw & 0x7FF0_0000_0000_0000) == 0x7FF0_0000_0000_0000
                && (raw & 0x000F_FFFF_FFFF_FFFF) != 0
        }
        _ => false,
    }
}

/// Pure-integer IEEE 754 finite bit check (`exp != all_ones`) across `F16/BF16/F32/F64`.
#[inline]
pub const fn raw_float_is_finite(dtype: Dtype, raw: u64) -> bool {
    match dtype {
        Dtype::F16 => (raw & 0x7C00) != 0x7C00,
        Dtype::BF16 => (raw & 0x7F80) != 0x7F80,
        Dtype::F32 => (raw & 0x7F80_0000) != 0x7F80_0000,
        Dtype::F64 => (raw & 0x7FF0_0000_0000_0000) != 0x7FF0_0000_0000_0000,
        _ => true,
    }
}

/// Pure-integer exact widens `F16` (`u16` bits) -> `f64` bits (preserving sign, subnormals, Inf, NaN).
#[inline]
pub fn f16_bits_to_f64_bits(h: u16) -> u64 {
    let sign = ((h >> 15) & 1) as u64;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u64;
    if exp == 0 {
        if mant == 0 {
            sign << 63
        } else {
            let lz = (mant as u16).leading_zeros() - 6; // 0..=9
            let sh = lz + 1;
            let norm_m = (mant << sh) & 0x03FF;
            let f64_exp = (1023 - 14 - (lz as i32)) as u64;
            (sign << 63) | (f64_exp << 52) | (norm_m << 42)
        }
    } else if exp == 0x1F {
        if mant == 0 {
            (sign << 63) | (0x7FFu64 << 52)
        } else {
            (sign << 63) | (0x7FFu64 << 52) | (1u64 << 51) | (mant << 42)
        }
    } else {
        let f64_exp = ((exp as i32) - 15 + 1023) as u64;
        (sign << 63) | (f64_exp << 52) | (mant << 42)
    }
}

/// Pure-integer exact widens `BF16` (`u16` bits) -> `f64` bits.
#[inline]
pub fn bf16_bits_to_f64_bits(b: u16) -> u64 {
    f32_bits_to_f64_bits((b as u32) << 16)
}

/// Pure-integer exact widens `F32` (`u32` bits) -> `f64` bits.
#[inline]
pub fn f32_bits_to_f64_bits(bits: u32) -> u64 {
    let sign = ((bits >> 31) & 1) as u64;
    let exp = ((bits >> 23) & 0xFF) as u32;
    let mant = (bits & 0x007F_FFFF) as u64;
    if exp == 0 {
        if mant == 0 {
            sign << 63
        } else {
            let lz = mant.leading_zeros() - 41; // 0..=22
            let sh = lz + 1;
            let norm_m = (mant << sh) & 0x007F_FFFF;
            let f64_exp = (1023 - 126 - (lz as i32)) as u64;
            (sign << 63) | (f64_exp << 52) | (norm_m << 29)
        }
    } else if exp == 0xFF {
        if mant == 0 {
            (sign << 63) | (0x7FFu64 << 52)
        } else {
            (sign << 63) | (0x7FFu64 << 52) | (1u64 << 51) | (mant << 29)
        }
    } else {
        let f64_exp = ((exp as i32) - 127 + 1023) as u64;
        (sign << 63) | (f64_exp << 52) | (mant << 29)
    }
}

/// Pure-integer round-to-nearest-even conversion from `f64` bits to target float `dtype` raw bits.
pub fn f64_bits_to_raw_float_rne(dtype: Dtype, dbits: u64) -> u64 {
    if dtype == Dtype::F64 {
        return dbits;
    }
    let sign = (dbits >> 63) & 1;
    let exp64 = ((dbits >> 52) & 0x7FF) as i32;
    let mant64 = dbits & 0x000F_FFFF_FFFF_FFFF;

    let (w, eb, mb, bias_t): (u32, u32, u32, i32) = match dtype {
        Dtype::F16 => (16, 5, 10, 15),
        Dtype::BF16 => (16, 8, 7, 127),
        Dtype::F32 => (32, 8, 23, 127),
        _ => return dbits,
    };
    let max_exp_t = (1i32 << eb) - 1;

    if exp64 == 0x7FF {
        if mant64 == 0 {
            return (sign << (w - 1)) | ((max_exp_t as u64) << mb);
        }
        return (sign << (w - 1)) | ((max_exp_t as u64) << mb) | (1u64 << (mb - 1));
    }
    if exp64 == 0 && mant64 == 0 {
        return sign << (w - 1);
    }

    // Normalize f64 significand into (unbiased_exp, sig53 with leading 1 at bit 52).
    let (unbiased, sig53): (i32, u64) = if exp64 == 0 {
        let lz = mant64.leading_zeros() - 11; // 1..=52
        (1 - 1023 - (lz as i32), mant64 << lz)
    } else {
        (exp64 - 1023, (1u64 << 52) | mant64)
    };

    let mut t_exp = unbiased + bias_t;
    if t_exp >= max_exp_t {
        return (sign << (w - 1)) | ((max_exp_t as u64) << mb);
    }

    if t_exp <= 0 {
        // Subnormal or underflow to signed zero: shift right by `(52 - mb) + (1 - t_exp)`.
        let rsh = (52 - (mb as i32)) + (1 - t_exp);
        if rsh > 53 {
            return sign << (w - 1);
        }
        let rsh_u = rsh as u32;
        let q = if rsh_u == 64 { 0 } else { sig53 >> rsh_u };
        let rem = sig53 & ((1u64 << rsh_u) - 1);
        let half = 1u64 << (rsh_u - 1);
        let round_up = rem > half || (rem == half && (q & 1) == 1);
        let m_out = q + (round_up as u64);
        if m_out >= (1u64 << mb) {
            return (sign << (w - 1)) | (1u64 << mb);
        }
        return (sign << (w - 1)) | m_out;
    }

    let rsh = 52 - mb;
    let q = sig53 >> rsh;
    let rem = sig53 & ((1u64 << rsh) - 1);
    let half = 1u64 << (rsh - 1);
    let round_up = rem > half || (rem == half && (q & 1) == 1);
    let mut m_full = q + (round_up as u64);
    if m_full >= (1u64 << (mb + 1)) {
        m_full >>= 1;
        t_exp += 1;
        if t_exp >= max_exp_t {
            return (sign << (w - 1)) | ((max_exp_t as u64) << mb);
        }
    }
    (sign << (w - 1)) | ((t_exp as u64) << mb) | (m_full & ((1u64 << mb) - 1))
}

/// Encoder-side helper: convert raw float bits of `F16/BF16/F32/F64` to `f64`.
#[inline]
pub fn raw_float_to_f64(dtype: Dtype, raw: u64) -> f64 {
    match dtype {
        Dtype::F16 => f64::from_bits(f16_bits_to_f64_bits(raw as u16)),
        Dtype::BF16 => f64::from_bits(bf16_bits_to_f64_bits(raw as u16)),
        Dtype::F32 => f32::from_bits(raw as u32) as f64,
        Dtype::F64 => f64::from_bits(raw),
        _ => 0.0,
    }
}

/// Encoder-side helper: convert `f64` to raw float bits of `F16/BF16/F32/F64` via RNE.
#[inline]
pub fn f64_to_raw_float_rne(dtype: Dtype, val: f64) -> u64 {
    f64_bits_to_raw_float_rne(dtype, val.to_bits())
}

/// Optional nodata / fill sentinel value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NodataValue {
    None,
    /// Raw little-endian bit representation for integer or exact-bit float sentinels.
    Bits(u64),
    /// Any IEEE 754 NaN (for F32 / F64).
    FloatNaN,
}

impl NodataValue {
    pub fn from_int(dtype: Dtype, val: i64) -> Self {
        match dtype {
            Dtype::I8 => Self::Bits((val as i8) as u8 as u64),
            Dtype::U8 => Self::Bits((val as u8) as u64),
            Dtype::I16 => Self::Bits((val as i16) as u16 as u64),
            Dtype::U16 => Self::Bits((val as u16) as u64),
            Dtype::I32 => Self::Bits((val as i32) as u32 as u64),
            Dtype::U32 => Self::Bits((val as u32) as u64),
            Dtype::I64 => Self::Bits(val as u64),
            Dtype::U64 => Self::Bits(val as u64),
            Dtype::F16 | Dtype::BF16 | Dtype::F32 | Dtype::F64 => {
                Self::Bits(f64_to_raw_float_rne(dtype, val as f64))
            }
        }
    }

    pub fn from_f64(dtype: Dtype, val: f64) -> Self {
        if val.is_nan() && dtype.is_float() {
            Self::FloatNaN
        } else if dtype.is_float() {
            Self::Bits(f64_to_raw_float_rne(dtype, val))
        } else {
            Self::from_int(dtype, val as i64)
        }
    }

    #[inline]
    pub const fn normalize_for_dtype(self, dtype: Dtype) -> Self {
        match self {
            Self::None => Self::None,
            Self::Bits(b) => Self::Bits(b & dtype.width_mask()),
            Self::FloatNaN => {
                if dtype.is_float() {
                    Self::FloatNaN
                } else {
                    Self::None
                }
            }
        }
    }

    #[inline]
    pub const fn is_nodata_raw(self, dtype: Dtype, raw_bits: u64) -> bool {
        match self {
            Self::None => false,
            Self::Bits(b) => (raw_bits & dtype.width_mask()) == (b & dtype.width_mask()),
            Self::FloatNaN => raw_float_is_nan(dtype, raw_bits),
        }
    }
}

/// Read element `index` as raw little-endian bits in the low `dtype.bit_width()` bits of `u64`.
#[inline]
pub fn read_raw_element(bytes: &[u8], dtype: Dtype, index: usize) -> u64 {
    let bw = dtype.byte_width();
    let off = index * bw;
    match dtype {
        Dtype::I8 | Dtype::U8 => bytes[off] as u64,
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            u16::from_le_bytes([bytes[off], bytes[off + 1]]) as u64
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]) as u64,
        Dtype::I64 | Dtype::U64 | Dtype::F64 => u64::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]),
    }
}

/// Checked variant returning `None` if `index` is out of bounds.
#[inline]
pub fn read_raw_element_checked(bytes: &[u8], dtype: Dtype, index: usize) -> Option<u64> {
    let bw = dtype.byte_width();
    let end = index.checked_add(1)?.checked_mul(bw)?;
    if end > bytes.len() {
        return None;
    }
    Some(read_raw_element(bytes, dtype, index))
}

/// Write element `index` from the low `dtype.bit_width()` bits of `raw` in little-endian order.
#[inline]
pub fn write_raw_element(bytes: &mut [u8], dtype: Dtype, index: usize, raw: u64) {
    let bw = dtype.byte_width();
    let off = index * bw;
    match dtype {
        Dtype::I8 | Dtype::U8 => bytes[off] = raw as u8,
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            bytes[off..off + 2].copy_from_slice(&(raw as u16).to_le_bytes())
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => {
            bytes[off..off + 4].copy_from_slice(&(raw as u32).to_le_bytes())
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 => {
            bytes[off..off + 8].copy_from_slice(&raw.to_le_bytes())
        }
    }
}

/// Convert raw little-endian bits of an integer dtype into a sign-extended `i64`
/// (unsigned dtypes are order-preservingly shifted by XORing the sign bit).
#[inline]
pub fn int_raw_to_signed(dtype: Dtype, raw: u64) -> i64 {
    match dtype {
        Dtype::I8 => (raw as u8) as i8 as i64,
        Dtype::U8 => ((raw as u8) ^ 0x80) as i8 as i64,
        Dtype::I16 => (raw as u16) as i16 as i64,
        Dtype::U16 => ((raw as u16) ^ 0x8000) as i16 as i64,
        Dtype::I32 => (raw as u32) as i32 as i64,
        Dtype::U32 => ((raw as u32) ^ 0x8000_0000) as i32 as i64,
        Dtype::I64 => raw as i64,
        Dtype::U64 => (raw ^ 0x8000_0000_0000_0000) as i64,
        Dtype::F16 | Dtype::BF16 | Dtype::F32 | Dtype::F64 => raw as i64,
    }
}

/// Inverse of `int_raw_to_signed`.
#[inline]
pub fn int_signed_to_raw(dtype: Dtype, val: i64) -> u64 {
    match dtype {
        Dtype::I8 => (val as i8) as u8 as u64,
        Dtype::U8 => ((val as i8 as u8) ^ 0x80) as u64,
        Dtype::I16 => (val as i16) as u16 as u64,
        Dtype::U16 => ((val as i16 as u16) ^ 0x8000) as u64,
        Dtype::I32 => (val as i32) as u32 as u64,
        Dtype::U32 => ((val as i32 as u32) ^ 0x8000_0000) as u64,
        Dtype::I64 => val as u64,
        Dtype::U64 => (val as u64) ^ 0x8000_0000_0000_0000,
        Dtype::F16 | Dtype::BF16 | Dtype::F32 | Dtype::F64 => (val as u64) & dtype.width_mask(),
    }
}

/// Compute total number of elements in `shape`, returning an error on overflow.
pub fn checked_num_elements(shape: &[usize]) -> Result<usize, LpcodecError> {
    let mut has_zero = false;
    let mut i = 0;
    while i < shape.len() {
        if shape[i] == 0 {
            has_zero = true;
        }
        i += 1;
    }
    if has_zero {
        return Ok(0);
    }
    let mut n = 1usize;
    let mut j = 0;
    while j < shape.len() {
        n = n
            .checked_mul(shape[j])
            .ok_or(LpcodecError::InvalidHeader("shape element count overflow"))?;
        j += 1;
    }
    Ok(n)
}
