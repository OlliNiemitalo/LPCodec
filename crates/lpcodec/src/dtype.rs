use crate::error::LpcodecError;

/// Supported element data types.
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
    /// IEEE 754 binary16 (1 sign, 5 exponent, 10 mantissa bits).
    F16,
    /// Brain floating-point bfloat16 (1 sign, 8 exponent, 7 mantissa bits).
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
            "bfloat16" | "bf16" => Some(Self::BF16),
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

/// Convert IEEE 754 binary16 bits to `f64` (encoder/quantizer helper; never called by core decoder).
#[inline]
pub fn f16_bits_to_f64(raw: u16) -> f64 {
    let sign = (raw >> 15) as u64;
    let exp = ((raw >> 10) & 0x1F) as u32;
    let mant = (raw & 0x03FF) as u64;
    if exp == 0 {
        if mant == 0 {
            return f64::from_bits(sign << 63);
        }
        // Subnormal: (-1)^s * 2^(-14) * (mant / 2^10)
        let v = (mant as f64) * 5.960_464_477_539_063e-8; // 2^-24
        return if sign == 1 { -v } else { v };
    }
    if exp == 0x1F {
        if mant == 0 {
            return f64::from_bits((sign << 63) | (0x7FFu64 << 52));
        }
        return f64::NAN;
    }
    let f64_exp = ((exp as u64) + (1023 - 15)) << 52;
    f64::from_bits((sign << 63) | f64_exp | (mant << 42))
}

/// Convert `f64` to IEEE 754 binary16 bits (round-to-nearest-even; encoder/quantizer helper).
#[inline]
pub fn f64_to_f16_bits(v: f64) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 63) as u16) << 15;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp == 0x7FF {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00
        };
    }
    let unbiased = exp - 1023;
    if unbiased > 15 {
        return sign | 0x7C00; // Inf
    }
    if unbiased >= -14 {
        let e16 = (unbiased + 15) as u16;
        let shifted = mant >> 42;
        let rem = mant & ((1u64 << 42) - 1);
        let half = 1u64 << 41;
        let round_up = rem > half || (rem == half && (shifted & 1) == 1);
        let m16 = shifted + (round_up as u64);
        if m16 >= 0x400 {
            let e_next = e16 + 1;
            return if e_next >= 0x1F {
                sign | 0x7C00
            } else {
                sign | (e_next << 10)
            };
        }
        return sign | (e16 << 10) | (m16 as u16);
    }
    if unbiased < -25 {
        return sign; // Underflow to signed zero
    }
    // Subnormal binary16.
    let full_m = (1u64 << 52) | mant;
    let shift = (-14 - unbiased + 42) as u32; // in 43..=53
    let shifted = full_m >> shift;
    let rem = full_m & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    let round_up = rem > half || (rem == half && (shifted & 1) == 1);
    let m16 = shifted + (round_up as u64);
    sign | (m16 as u16)
}

/// Convert bfloat16 bits to `f64` (encoder/quantizer helper; never called by core decoder).
#[inline]
pub fn bf16_bits_to_f64(raw: u16) -> f64 {
    f32::from_bits((raw as u32) << 16) as f64
}

/// Convert `f64` to bfloat16 bits (round-to-nearest-even; encoder/quantizer helper).
#[inline]
pub fn f64_to_bf16_bits(v: f64) -> u16 {
    let f = v as f32;
    let b = f.to_bits();
    if (b & 0x7F80_0000) == 0x7F80_0000 && (b & 0x007F_FFFF) != 0 {
        return ((b >> 16) as u16) | 0x0040; // preserve quiet NaN
    }
    let lsb = (b >> 16) & 1;
    let rounded = b.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Optional nodata / fill sentinel value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NodataValue {
    None,
    /// Raw little-endian bit representation for integer or exact-bit float sentinels.
    Bits(u64),
    /// Any IEEE 754 NaN (for F16 / BF16 / F32 / F64).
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
            Dtype::F16 => Self::Bits(f64_to_f16_bits(val as f64) as u64),
            Dtype::BF16 => Self::Bits(f64_to_bf16_bits(val as f64) as u64),
            Dtype::F32 => Self::Bits((val as f32).to_bits() as u64),
            Dtype::F64 => Self::Bits((val as f64).to_bits()),
        }
    }

    pub fn from_f64(dtype: Dtype, val: f64) -> Self {
        if val.is_nan() && dtype.is_float() {
            Self::FloatNaN
        } else {
            match dtype {
                Dtype::F16 => Self::Bits(f64_to_f16_bits(val) as u64),
                Dtype::BF16 => Self::Bits(f64_to_bf16_bits(val) as u64),
                Dtype::F32 => Self::Bits((val as f32).to_bits() as u64),
                Dtype::F64 => Self::Bits(val.to_bits()),
                _ => Self::from_int(dtype, val as i64),
            }
        }
    }

    /// Pure-integer NaN/nodata check (zero FPU instructions).
    #[inline]
    pub fn is_nodata_raw(self, dtype: Dtype, raw_bits: u64) -> bool {
        match self {
            Self::None => false,
            Self::Bits(b) => raw_bits == b,
            Self::FloatNaN => match dtype {
                Dtype::F16 => (raw_bits & 0x7C00) == 0x7C00 && (raw_bits & 0x03FF) != 0,
                Dtype::BF16 => (raw_bits & 0x7F80) == 0x7F80 && (raw_bits & 0x007F) != 0,
                Dtype::F32 => {
                    (raw_bits & 0x7F80_0000) == 0x7F80_0000 && (raw_bits & 0x007F_FFFF) != 0
                }
                Dtype::F64 => {
                    (raw_bits & 0x7FF0_0000_0000_0000) == 0x7FF0_0000_0000_0000
                        && (raw_bits & 0x000F_FFFF_FFFF_FFFF) != 0
                }
                _ => false,
            },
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
        Dtype::F16 | Dtype::BF16 | Dtype::F32 | Dtype::F64 => val as u64,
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
