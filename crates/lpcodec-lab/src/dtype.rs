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
}

impl Dtype {
    #[inline]
    pub const fn bit_width(self) -> u32 {
        match self {
            Self::I8 | Self::U8 => 8,
            Self::I16 | Self::U16 => 16,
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
        matches!(self, Self::F32 | Self::F64)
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
            Self::F32 => "float32",
            Self::F64 => "float64",
        }
    }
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
            Dtype::F32 => Self::Bits((val as f32).to_bits() as u64),
            Dtype::F64 => Self::Bits((val as f64).to_bits()),
        }
    }

    pub fn from_f64(dtype: Dtype, val: f64) -> Self {
        if val.is_nan() && dtype.is_float() {
            Self::FloatNaN
        } else {
            match dtype {
                Dtype::F32 => Self::Bits((val as f32).to_bits() as u64),
                Dtype::F64 => Self::Bits(val.to_bits()),
                _ => Self::from_int(dtype, val as i64),
            }
        }
    }

    #[inline]
    pub fn is_nodata_raw(self, dtype: Dtype, raw_bits: u64) -> bool {
        match self {
            Self::None => false,
            Self::Bits(b) => raw_bits == b,
            Self::FloatNaN => match dtype {
                Dtype::F32 => f32::from_bits(raw_bits as u32).is_nan(),
                Dtype::F64 => f64::from_bits(raw_bits).is_nan(),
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
        Dtype::I16 | Dtype::U16 => u16::from_le_bytes([bytes[off], bytes[off + 1]]) as u64,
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
        Dtype::I16 | Dtype::U16 => bytes[off..off + 2].copy_from_slice(&(raw as u16).to_le_bytes()),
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
        Dtype::F32 | Dtype::F64 => raw as i64,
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
        Dtype::F32 | Dtype::F64 => val as u64,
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
