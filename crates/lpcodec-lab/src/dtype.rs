use crate::bitstream::{BitReader, BitWriter};
use crate::error::LpcodecError;

const INT_BIT_NAMES: [&str; 64] = [
    "int1", "int2", "int3", "int4", "int5", "int6", "int7", "int8", "int9", "int10", "int11",
    "int12", "int13", "int14", "int15", "int16", "int17", "int18", "int19", "int20", "int21",
    "int22", "int23", "int24", "int25", "int26", "int27", "int28", "int29", "int30", "int31",
    "int32", "int33", "int34", "int35", "int36", "int37", "int38", "int39", "int40", "int41",
    "int42", "int43", "int44", "int45", "int46", "int47", "int48", "int49", "int50", "int51",
    "int52", "int53", "int54", "int55", "int56", "int57", "int58", "int59", "int60", "int61",
    "int62", "int63", "int64",
];

const UINT_BIT_NAMES: [&str; 64] = [
    "uint1", "uint2", "uint3", "uint4", "uint5", "uint6", "uint7", "uint8", "uint9", "uint10",
    "uint11", "uint12", "uint13", "uint14", "uint15", "uint16", "uint17", "uint18", "uint19",
    "uint20", "uint21", "uint22", "uint23", "uint24", "uint25", "uint26", "uint27", "uint28",
    "uint29", "uint30", "uint31", "uint32", "uint33", "uint34", "uint35", "uint36", "uint37",
    "uint38", "uint39", "uint40", "uint41", "uint42", "uint43", "uint44", "uint45", "uint46",
    "uint47", "uint48", "uint49", "uint50", "uint51", "uint52", "uint53", "uint54", "uint55",
    "uint56", "uint57", "uint58", "uint59", "uint60", "uint61", "uint62", "uint63", "uint64",
];

/// Supported element data types: all standard 8–64-bit integer and IEEE 754 floating-point
/// widths plus arbitrary `1..=63`-bit signed/unsigned integers (e.g., ML `int4`/`uint4`,
/// `int2`/`uint2`, `uint1`, and 10/12/14/24-bit scientific ADC integers).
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
    /// Arbitrary signed two's-complement integer of bit width `1..=63` (`!= 8, 16, 32`).
    IntBits(u8),
    /// Arbitrary unsigned integer of bit width `1..=63` (`!= 8, 16, 32`).
    UintBits(u8),
}

impl Dtype {
    pub const I1: Self = Self::IntBits(1);
    pub const U1: Self = Self::UintBits(1);
    pub const I2: Self = Self::IntBits(2);
    pub const U2: Self = Self::UintBits(2);
    pub const I3: Self = Self::IntBits(3);
    pub const U3: Self = Self::UintBits(3);
    pub const I4: Self = Self::IntBits(4);
    pub const U4: Self = Self::UintBits(4);
    pub const I5: Self = Self::IntBits(5);
    pub const U5: Self = Self::UintBits(5);
    pub const I6: Self = Self::IntBits(6);
    pub const U6: Self = Self::UintBits(6);
    pub const U10: Self = Self::UintBits(10);
    pub const I12: Self = Self::IntBits(12);
    pub const U12: Self = Self::UintBits(12);
    pub const U14: Self = Self::UintBits(14);
    pub const I24: Self = Self::IntBits(24);
    pub const U24: Self = Self::UintBits(24);

    /// Construct the canonical signed `w`-bit integer `Dtype` for `1 <= w <= 64`.
    #[inline]
    pub const fn int_bits(w: u8) -> Result<Self, LpcodecError> {
        match w {
            8 => Ok(Self::I8),
            16 => Ok(Self::I16),
            32 => Ok(Self::I32),
            64 => Ok(Self::I64),
            1..=63 => Ok(Self::IntBits(w)),
            _ => Err(LpcodecError::UnsupportedDtype),
        }
    }

    /// Construct the canonical unsigned `w`-bit integer `Dtype` for `1 <= w <= 64`.
    #[inline]
    pub const fn uint_bits(w: u8) -> Result<Self, LpcodecError> {
        match w {
            8 => Ok(Self::U8),
            16 => Ok(Self::U16),
            32 => Ok(Self::U32),
            64 => Ok(Self::U64),
            1..=63 => Ok(Self::UintBits(w)),
            _ => Err(LpcodecError::UnsupportedDtype),
        }
    }

    /// Normalize `IntBits(8|16|32|64)` / `UintBits(8|16|32|64)` to canonical byte/word variants
    /// and reject invalid widths (`0` or `> 64`).
    #[inline]
    pub const fn canonicalize(self) -> Result<Self, LpcodecError> {
        match self {
            Self::IntBits(w) => Self::int_bits(w),
            Self::UintBits(w) => Self::uint_bits(w),
            other => Ok(other),
        }
    }

    #[inline]
    pub const fn bit_width(self) -> u32 {
        match self {
            Self::I8 | Self::U8 => 8,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 32,
            Self::I64 | Self::U64 | Self::F64 => 64,
            Self::IntBits(w) | Self::UintBits(w) => w as u32,
        }
    }

    /// Minimum whole bytes required to store a single element (`ceil(bit_width / 8)`).
    /// For multi-element packed buffers, always use [`Dtype::packed_byte_len`].
    #[inline]
    pub const fn byte_width(self) -> usize {
        self.bit_width().div_ceil(8) as usize
    }

    /// Exact byte length `ceil(num_elems * bit_width / 8)` of an LSB-first packed `num_elems` buffer.
    #[inline]
    pub fn packed_byte_len(self, num_elems: usize) -> Option<usize> {
        let w = self.bit_width();
        if w == 0 || w > 64 {
            return None;
        }
        if w.is_multiple_of(8) {
            num_elems.checked_mul((w / 8) as usize)
        } else {
            let total_bits = (num_elems as u128).checked_mul(w as u128)?;
            usize::try_from(total_bits.div_ceil(8)).ok()
        }
    }

    #[inline]
    pub const fn is_sub_byte_or_non_byte_aligned(self) -> bool {
        !self.bit_width().is_multiple_of(8)
    }

    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::BF16 | Self::F32 | Self::F64)
    }

    #[inline]
    pub const fn is_unsigned_int(self) -> bool {
        matches!(
            self,
            Self::U8 | Self::U16 | Self::U32 | Self::U64 | Self::UintBits(_)
        )
    }

    #[inline]
    pub const fn width_mask(self) -> u64 {
        let w = self.bit_width();
        if w >= 64 {
            u64::MAX
        } else {
            (1u64 << w) - 1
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
            Self::IntBits(8) => 0,
            Self::UintBits(8) => 1,
            Self::IntBits(16) => 2,
            Self::UintBits(16) => 3,
            Self::IntBits(32) => 4,
            Self::UintBits(32) => 5,
            Self::IntBits(64) => 6,
            Self::UintBits(64) => 7,
            Self::IntBits(_) => 12,
            Self::UintBits(_) => 13,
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

    /// Write canonical `LPCodecD` chunk-header dtype tag (`4` bits for the 12 byte/word types;
    /// `4 + 6 = 10` bits for non-power-of-two / sub-byte `IntBits(w)` & `UintBits(w)`).
    #[inline]
    pub fn write_header(self, writer: &mut BitWriter) -> Result<(), LpcodecError> {
        let canon = self.canonicalize()?;
        let id = canon.to_id();
        writer.write_bits(id as u64, 4);
        if id == 12 || id == 13 {
            let w = canon.bit_width();
            writer.write_bits((w - 1) as u64, 6);
        }
        Ok(())
    }

    /// Read canonical `LPCodecD` chunk-header dtype tag, rejecting duplicate encodings of `8/16/32/64`.
    #[inline]
    pub fn read_header(reader: &mut BitReader<'_>) -> Result<Self, LpcodecError> {
        let id = reader.read_bits(4)? as u8;
        match id {
            0..=11 => Self::from_id(id).ok_or(LpcodecError::UnsupportedDtype),
            12 => {
                let w = (reader.read_bits(6)? as u8) + 1;
                if matches!(w, 8 | 16 | 32 | 64) {
                    return Err(LpcodecError::InvalidHeader(
                        "non-canonical standard integer width in IntBits tag",
                    ));
                }
                Self::int_bits(w)
            }
            13 => {
                let w = (reader.read_bits(6)? as u8) + 1;
                if matches!(w, 8 | 16 | 32 | 64) {
                    return Err(LpcodecError::InvalidHeader(
                        "non-canonical standard integer width in UintBits tag",
                    ));
                }
                Self::uint_bits(w)
            }
            _ => Err(LpcodecError::UnsupportedDtype),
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
            _ => {
                if let Some(rest) = name.strip_prefix("int")
                    && let Ok(w) = rest.parse::<u8>()
                {
                    Self::int_bits(w).ok()
                } else if let Some(rest) = name.strip_prefix("uint")
                    && let Ok(w) = rest.parse::<u8>()
                {
                    Self::uint_bits(w).ok()
                } else {
                    None
                }
            }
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
            Self::IntBits(w) if w >= 1 && w <= 64 => INT_BIT_NAMES[(w - 1) as usize],
            Self::UintBits(w) if w >= 1 && w <= 64 => UINT_BIT_NAMES[(w - 1) as usize],
            Self::IntBits(_) => "int_invalid",
            Self::UintBits(_) => "uint_invalid",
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
        if dtype.is_float() {
            Self::Bits(f64_to_raw_float_rne(dtype, val as f64))
        } else {
            Self::Bits((val as u64) & dtype.width_mask())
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

/// Read element `index` as raw LSB-first little-endian bits in the low `dtype.bit_width()` bits of `u64`.
#[inline]
pub fn read_raw_element(bytes: &[u8], dtype: Dtype, index: usize) -> u64 {
    match dtype {
        Dtype::I8 | Dtype::U8 | Dtype::IntBits(8) | Dtype::UintBits(8) => bytes[index] as u64,
        Dtype::I16
        | Dtype::U16
        | Dtype::F16
        | Dtype::BF16
        | Dtype::IntBits(16)
        | Dtype::UintBits(16) => {
            let off = index * 2;
            u16::from_le_bytes([bytes[off], bytes[off + 1]]) as u64
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 | Dtype::IntBits(32) | Dtype::UintBits(32) => {
            let off = index * 4;
            u32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]) as u64
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 | Dtype::IntBits(64) | Dtype::UintBits(64) => {
            let off = index * 8;
            u64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ])
        }
        Dtype::IntBits(w) | Dtype::UintBits(w) => {
            let wu = w as usize;
            let bit_off = index * wu;
            let byte_off = bit_off >> 3;
            let bit_rem = (bit_off & 7) as u32;
            let needed_bytes = ((bit_rem as usize) + wu).div_ceil(8);
            let mut acc = 0u128;
            for b in 0..needed_bytes {
                acc |= (bytes[byte_off + b] as u128) << (8 * b);
            }
            ((acc >> bit_rem) as u64) & dtype.width_mask()
        }
    }
}

/// Checked variant returning `None` if `index` is out of bounds.
#[inline]
pub fn read_raw_element_checked(bytes: &[u8], dtype: Dtype, index: usize) -> Option<u64> {
    let needed = dtype.packed_byte_len(index.checked_add(1)?)?;
    if needed > bytes.len() {
        return None;
    }
    Some(read_raw_element(bytes, dtype, index))
}

/// Write element `index` from the low `dtype.bit_width()` bits of `raw` in LSB-first little-endian order.
#[inline]
pub fn write_raw_element(bytes: &mut [u8], dtype: Dtype, index: usize, raw: u64) {
    match dtype {
        Dtype::I8 | Dtype::U8 | Dtype::IntBits(8) | Dtype::UintBits(8) => {
            bytes[index] = raw as u8;
        }
        Dtype::I16
        | Dtype::U16
        | Dtype::F16
        | Dtype::BF16
        | Dtype::IntBits(16)
        | Dtype::UintBits(16) => {
            let off = index * 2;
            bytes[off..off + 2].copy_from_slice(&(raw as u16).to_le_bytes());
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 | Dtype::IntBits(32) | Dtype::UintBits(32) => {
            let off = index * 4;
            bytes[off..off + 4].copy_from_slice(&(raw as u32).to_le_bytes());
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 | Dtype::IntBits(64) | Dtype::UintBits(64) => {
            let off = index * 8;
            bytes[off..off + 8].copy_from_slice(&raw.to_le_bytes());
        }
        Dtype::IntBits(w) | Dtype::UintBits(w) => {
            let wu = w as usize;
            let bit_off = index * wu;
            let byte_off = bit_off >> 3;
            let bit_rem = (bit_off & 7) as u32;
            let needed_bytes = ((bit_rem as usize) + wu).div_ceil(8);
            let mask128 = ((1u128 << w) - 1) << bit_rem;
            let val128 = ((raw & dtype.width_mask()) as u128) << bit_rem;
            for b in 0..needed_bytes {
                let bmask = ((mask128 >> (8 * b)) & 0xFF) as u8;
                let bval = ((val128 >> (8 * b)) & 0xFF) as u8;
                bytes[byte_off + b] = (bytes[byte_off + b] & !bmask) | bval;
            }
        }
    }
}

/// Mask off any unused high bits in the final byte of an LSB-first packed `num_elems` buffer.
#[inline]
pub fn zero_packed_padding(bytes: &mut [u8], dtype: Dtype, num_elems: usize) {
    if num_elems == 0 || bytes.is_empty() {
        return;
    }
    let rem_bits = ((num_elems as u128) * (dtype.bit_width() as u128) % 8) as u32;
    if rem_bits != 0
        && let Some(last) = bytes.last_mut()
    {
        *last &= (1u8 << rem_bits) - 1;
    }
}

/// Verify that unused high bits in the final byte of an LSB-first packed `num_elems` buffer are zero.
#[inline]
pub fn verify_packed_padding_zero(
    bytes: &[u8],
    dtype: Dtype,
    num_elems: usize,
) -> Result<(), LpcodecError> {
    if num_elems == 0 || bytes.is_empty() {
        return Ok(());
    }
    let rem_bits = ((num_elems as u128) * (dtype.bit_width() as u128) % 8) as u32;
    if rem_bits != 0
        && let Some(&last) = bytes.last()
        && (last >> rem_bits) != 0
    {
        return Err(LpcodecError::InvalidHeader(
            "non-zero trailing padding bits in packed raw payload",
        ));
    }
    Ok(())
}

/// Pack `raw` element bit patterns (`low dtype.bit_width()` bits each) into a canonical LSB-first byte buffer.
pub fn pack_raw_elements(raw: &[u64], dtype: Dtype) -> Result<Vec<u8>, LpcodecError> {
    let dt = dtype.canonicalize()?;
    let n_bytes = dt
        .packed_byte_len(raw.len())
        .ok_or(LpcodecError::InvalidConfig("packed byte length overflow"))?;
    let mut out = vec![0u8; n_bytes];
    for (i, &r) in raw.iter().enumerate() {
        write_raw_element(&mut out, dt, i, r);
    }
    Ok(out)
}

/// Unpack `num_elems` raw element bit patterns from an LSB-first packed byte buffer.
pub fn unpack_raw_elements(
    bytes: &[u8],
    dtype: Dtype,
    num_elems: usize,
) -> Result<Vec<u64>, LpcodecError> {
    let dt = dtype.canonicalize()?;
    let expected = dt
        .packed_byte_len(num_elems)
        .ok_or(LpcodecError::InvalidConfig("packed byte length overflow"))?;
    if bytes.len() != expected {
        return Err(LpcodecError::ShapeMismatch {
            expected,
            actual: bytes.len(),
        });
    }
    let mut out = Vec::with_capacity(num_elems);
    for i in 0..num_elems {
        out.push(read_raw_element(bytes, dt, i));
    }
    Ok(out)
}

/// Pack host signed/unsigned integer values (`i64`) into a canonical LSB-first `dtype` buffer,
/// validating that every element fits inside `dtype`'s representable integer range
/// (`[-2^(W-1), 2^(W-1)-1]` for signed `intW`, `[0, 2^W - 1]` for unsigned `uintW`).
pub fn pack_int_elements(vals: &[i64], dtype: Dtype) -> Result<Vec<u8>, LpcodecError> {
    let dt = dtype.canonicalize()?;
    if dt.is_float() {
        return Err(LpcodecError::InvalidConfig(
            "pack_int_elements requires an integer dtype",
        ));
    }
    let w = dt.bit_width();
    let n_bytes = dt
        .packed_byte_len(vals.len())
        .ok_or(LpcodecError::InvalidConfig("packed byte length overflow"))?;
    let mut out = vec![0u8; n_bytes];
    if dt.is_unsigned_int() {
        let max_u: u64 = dt.width_mask();
        for (i, &v) in vals.iter().enumerate() {
            if v < 0 || (v as u64) > max_u {
                return Err(LpcodecError::InvalidConfig(
                    "integer element out of unsigned dtype range",
                ));
            }
            write_raw_element(&mut out, dt, i, v as u64);
        }
    } else {
        let (min_s, max_s): (i64, i64) = if w == 64 {
            (i64::MIN, i64::MAX)
        } else {
            let half = 1i64 << (w - 1);
            (-half, half - 1)
        };
        for (i, &v) in vals.iter().enumerate() {
            if v < min_s || v > max_s {
                return Err(LpcodecError::InvalidConfig(
                    "integer element out of signed dtype range",
                ));
            }
            write_raw_element(&mut out, dt, i, (v as u64) & dt.width_mask());
        }
    }
    Ok(out)
}

/// Unpack `num_elems` mathematical integer values as `i64` from an LSB-first `dtype` buffer
/// (`[-2^(W-1), 2^(W-1)-1]` for signed `intW`, `[0, 2^W - 1]` for unsigned `uint1..uint63`).
pub fn unpack_int_elements(
    bytes: &[u8],
    dtype: Dtype,
    num_elems: usize,
) -> Result<Vec<i64>, LpcodecError> {
    let dt = dtype.canonicalize()?;
    if dt.is_float() || dt == Dtype::U64 {
        return Err(LpcodecError::InvalidConfig(
            "unpack_int_elements requires signed int1..int64 or unsigned uint1..uint63",
        ));
    }
    let raw = unpack_raw_elements(bytes, dt, num_elems)?;
    let w = dt.bit_width();
    let out = if dt.is_unsigned_int() {
        raw.into_iter().map(|r| (r & dt.width_mask()) as i64).collect()
    } else {
        raw.into_iter()
            .map(|r| {
                if w == 64 {
                    r as i64
                } else {
                    let sh = 64 - w;
                    (((r & dt.width_mask()) << sh) as i64) >> sh
                }
            })
            .collect()
    };
    Ok(out)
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
        Dtype::IntBits(w) => {
            let wu = w as u32;
            if wu >= 64 {
                raw as i64
            } else {
                let sh = 64 - wu;
                (((raw & dtype.width_mask()) << sh) as i64) >> sh
            }
        }
        Dtype::UintBits(w) => {
            let wu = w as u32;
            if wu >= 64 {
                (raw ^ 0x8000_0000_0000_0000) as i64
            } else {
                let sign_bit = 1u64 << (wu - 1);
                let shifted = (raw & dtype.width_mask()) ^ sign_bit;
                let sh = 64 - wu;
                ((shifted << sh) as i64) >> sh
            }
        }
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
        Dtype::IntBits(_) => (val as u64) & dtype.width_mask(),
        Dtype::UintBits(w) => {
            let wu = w as u32;
            let sign_bit = if wu >= 64 {
                0x8000_0000_0000_0000
            } else {
                1u64 << (wu - 1)
            };
            ((val as u64) ^ sign_bit) & dtype.width_mask()
        }
        Dtype::F16 | Dtype::BF16 | Dtype::F32 | Dtype::F64 => (val as u64) & dtype.width_mask(),
    }
}

/// Pure-integer total-order key on finite IEEE 754 float bit patterns (`-max < ... < -0.0 < +0.0 < ... < +max`).
#[inline]
pub const fn raw_float_total_order_key(dtype: Dtype, raw: u64) -> i64 {
    let w = dtype.bit_width();
    let rc = raw & dtype.width_mask();
    let s = if w >= 64 {
        rc as i64
    } else {
        let sh = 64 - w;
        ((rc << sh) as i64) >> sh
    };
    let mag_mask = if w >= 64 {
        i64::MAX as u64
    } else {
        (1u64 << (w - 1)) - 1
    };
    if s < 0 {
        (s as u64 ^ mag_mask) as i64
    } else {
        s
    }
}

/// Pure-integer comparison of two valid finite `dtype` raw bit patterns (`FPU`-free).
#[inline]
pub fn raw_elem_cmp(dtype: Dtype, a: u64, b: u64) -> core::cmp::Ordering {
    if dtype.is_float() {
        raw_float_total_order_key(dtype, a).cmp(&raw_float_total_order_key(dtype, b))
    } else if dtype.is_unsigned_int() {
        (a & dtype.width_mask()).cmp(&(b & dtype.width_mask()))
    } else {
        int_raw_to_signed(dtype, a).cmp(&int_raw_to_signed(dtype, b))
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
