use crate::error::LpcodecError;
#[cfg(verus_only)]
use crate::subexp::in_signed_width;
use vstd::prelude::*;

verus! {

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
    pub open spec fn bit_width_spec(self) -> u32 {
        match self {
            Self::I8 | Self::U8 => 8,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 32,
            Self::I64 | Self::U64 | Self::F64 => 64,
        }
    }

    pub open spec fn byte_width_spec(self) -> usize {
        (self.bit_width_spec() / 8) as usize
    }

    pub open spec fn is_float_spec(self) -> bool {
        matches!(self, Self::F16 | Self::BF16 | Self::F32 | Self::F64)
    }

    pub open spec fn is_unsigned_int_spec(self) -> bool {
        matches!(self, Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }

    pub open spec fn width_mask_spec(self) -> u64 {
        match self {
            Self::I8 | Self::U8 => 0xFFu64,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 0xFFFFu64,
            Self::I32 | Self::U32 | Self::F32 => 0xFFFF_FFFFu64,
            Self::I64 | Self::U64 | Self::F64 => 0xFFFF_FFFF_FFFF_FFFFu64,
        }
    }

    #[inline]
    pub const fn bit_width(self) -> (w: u32)
        ensures
            w == self.bit_width_spec(),
            w == 8 || w == 16 || w == 32 || w == 64,
    {
        match self {
            Self::I8 | Self::U8 => 8,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 32,
            Self::I64 | Self::U64 | Self::F64 => 64,
        }
    }

    #[inline]
    pub const fn byte_width(self) -> (bw: usize)
        ensures
            bw == self.byte_width_spec(),
            bw == 1 || bw == 2 || bw == 4 || bw == 8,
            bw as u32 * 8 == self.bit_width_spec(),
    {
        (self.bit_width() / 8) as usize
    }

    #[inline]
    pub const fn is_float(self) -> (res: bool)
        ensures
            res == self.is_float_spec(),
    {
        matches!(self, Self::F16 | Self::BF16 | Self::F32 | Self::F64)
    }

    #[inline]
    pub const fn is_unsigned_int(self) -> (res: bool)
        ensures
            res == self.is_unsigned_int_spec(),
    {
        matches!(self, Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }

    #[inline]
    pub const fn width_mask(self) -> (m: u64)
        ensures
            m == self.width_mask_spec(),
    {
        match self {
            Self::I8 | Self::U8 => 0xFFu64,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 0xFFFFu64,
            Self::I32 | Self::U32 | Self::F32 => 0xFFFF_FFFFu64,
            Self::I64 | Self::U64 | Self::F64 => 0xFFFF_FFFF_FFFF_FFFFu64,
        }
    }

    pub open spec fn to_id_spec(self) -> u8 {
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
    pub const fn to_id(self) -> (id: u8)
        ensures
            id == self.to_id_spec(),
            id <= 11,
    {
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
    pub const fn from_id(id: u8) -> (res: Option<Self>)
        ensures
            match res {
                Some(d) => d.to_id_spec() == id && id <= 11,
                None => id > 11,
            },
    {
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

    #[inline]
    pub const fn eq_dtype(self, other: Self) -> (eq: bool)
        ensures
            eq == (self == other),
    {
        self.to_id() == other.to_id()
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

/// Optional nodata / fill sentinel value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodataValue {
    None,
    /// Raw little-endian bit representation for integer or exact-bit float sentinels.
    Bits(u64),
    /// Any IEEE 754 NaN (for F16 / BF16 / F32 / F64).
    FloatNaN,
}

impl NodataValue {
    pub open spec fn wf_for_dtype_spec(self, dtype: Dtype) -> bool {
        match self {
            Self::None => true,
            Self::Bits(b) => (b & dtype.width_mask_spec()) == b,
            Self::FloatNaN => dtype.is_float_spec(),
        }
    }

    pub open spec fn is_nodata_raw_spec(self, dtype: Dtype, raw_bits: u64) -> bool {
        match self {
            Self::None => false,
            Self::Bits(b) => raw_bits == b,
            Self::FloatNaN => match dtype {
                Dtype::F16 => (raw_bits & 0x7C00u64) == 0x7C00u64 && (raw_bits & 0x03FFu64) != 0u64,
                Dtype::BF16 => (raw_bits & 0x7F80u64) == 0x7F80u64 && (raw_bits & 0x007Fu64) != 0u64,
                Dtype::F32 => {
                    (raw_bits & 0x7F80_0000u64) == 0x7F80_0000u64 && (raw_bits & 0x007F_FFFFu64) != 0u64
                }
                Dtype::F64 => {
                    (raw_bits & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64
                        && (raw_bits & 0x000F_FFFF_FFFF_FFFFu64) != 0u64
                }
                _ => false,
            },
        }
    }

    pub open spec fn normalize_for_dtype_spec(self, dtype: Dtype) -> Self {
        match self {
            Self::None => Self::None,
            Self::Bits(b) => {
                if (b & dtype.width_mask_spec()) == b {
                    Self::Bits(b)
                } else {
                    Self::None
                }
            }
            Self::FloatNaN => {
                if dtype.is_float_spec() {
                    Self::FloatNaN
                } else {
                    Self::None
                }
            }
        }
    }

    /// Normalize `NodataValue` so its wire representation matches `is_nodata_raw` on all
    /// width-masked elements (`(raw & dtype.width_mask()) == raw`).
    #[inline]
    pub const fn normalize_for_dtype(self, dtype: Dtype) -> (res: Self)
        ensures
            res == self.normalize_for_dtype_spec(dtype),
            res.wf_for_dtype_spec(dtype),
            forall|raw: u64| #![trigger res.is_nodata_raw_spec(dtype, raw)]
                (raw & dtype.width_mask_spec()) == raw
                ==> res.is_nodata_raw_spec(dtype, raw) == self.is_nodata_raw_spec(dtype, raw),
    {
        match self {
            Self::None => Self::None,
            Self::Bits(b) => {
                if (b & dtype.width_mask()) == b {
                    Self::Bits(b)
                } else {
                    Self::None
                }
            }
            Self::FloatNaN => {
                if dtype.is_float() {
                    Self::FloatNaN
                } else {
                    Self::None
                }
            }
        }
    }

    /// Pure-integer NaN/nodata check (zero FPU instructions).
    #[inline]
    pub fn is_nodata_raw(self, dtype: Dtype, raw_bits: u64) -> (res: bool)
        ensures
            res == self.is_nodata_raw_spec(dtype, raw_bits),
    {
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

/// Pure spec of `int_raw_to_signed`.
pub open spec fn int_raw_to_signed_spec(dtype: Dtype, raw: u64) -> i64 {
    match dtype {
        Dtype::I8 => (raw as u8) as i8 as i64,
        Dtype::U8 => ((raw as u8) ^ 0x80u8) as i8 as i64,
        Dtype::I16 => (raw as u16) as i16 as i64,
        Dtype::U16 => ((raw as u16) ^ 0x8000u16) as i16 as i64,
        Dtype::I32 => (raw as u32) as i32 as i64,
        Dtype::U32 => ((raw as u32) ^ 0x8000_0000u32) as i32 as i64,
        Dtype::I64 => raw as i64,
        Dtype::U64 => (raw ^ 0x8000_0000_0000_0000u64) as i64,
        Dtype::F16 | Dtype::BF16 | Dtype::F32 | Dtype::F64 => raw as i64,
    }
}

/// Pure spec of `int_signed_to_raw`.
pub open spec fn int_signed_to_raw_spec(dtype: Dtype, val: i64) -> u64 {
    match dtype {
        Dtype::I8 => (val as i8) as u8 as u64,
        Dtype::U8 => ((val as i8 as u8) ^ 0x80u8) as u64,
        Dtype::I16 => (val as i16) as u16 as u64,
        Dtype::U16 => ((val as i16 as u16) ^ 0x8000u16) as u64,
        Dtype::I32 => (val as i32) as u32 as u64,
        Dtype::U32 => ((val as i32 as u32) ^ 0x8000_0000u32) as u64,
        Dtype::I64 => val as u64,
        Dtype::U64 => (val as u64) ^ 0x8000_0000_0000_0000u64,
        Dtype::F16 | Dtype::BF16 | Dtype::F32 | Dtype::F64 => val as u64,
    }
}

/// Bitvector bijection proof for ALL 8 integer dtypes (`I8..U64`):
/// 1. `int_raw_to_signed` always lands in canonical `in_signed_width(_, dtype.bit_width())`.
/// 2. `int_signed_to_raw(dtype, int_raw_to_signed(dtype, raw)) == raw & dtype.width_mask_spec()`.
pub proof fn lemma_int_raw_signed_roundtrip(dtype: Dtype, raw: u64)
    requires
        !dtype.is_float_spec(),
    ensures
        in_signed_width(int_raw_to_signed_spec(dtype, raw), dtype.bit_width_spec()),
        int_signed_to_raw_spec(dtype, int_raw_to_signed_spec(dtype, raw))
            == (raw & dtype.width_mask_spec()),
{
    match dtype {
        Dtype::I8 => {
            assert(
                (((((raw as u8) as i8 as i64) as u64) << 56u32) as i64) >> 56u32 == ((raw as u8) as i8 as i64)
                && ((((raw as u8) as i8 as i64) as i8) as u8 as u64) == (raw & 0xFFu64)
            ) by (bit_vector);
        }
        Dtype::U8 => {
            assert(
                ((((((raw as u8) ^ 0x80u8) as i8 as i64) as u64) << 56u32) as i64) >> 56u32 == (((raw as u8) ^ 0x80u8) as i8 as i64)
                && ((((((raw as u8) ^ 0x80u8) as i8 as i64) as i8 as u8) ^ 0x80u8) as u64) == (raw & 0xFFu64)
            ) by (bit_vector);
        }
        Dtype::I16 => {
            assert(
                (((((raw as u16) as i16 as i64) as u64) << 48u32) as i64) >> 48u32 == ((raw as u16) as i16 as i64)
                && ((((raw as u16) as i16 as i64) as i16) as u16 as u64) == (raw & 0xFFFFu64)
            ) by (bit_vector);
        }
        Dtype::U16 => {
            assert(
                ((((((raw as u16) ^ 0x8000u16) as i16 as i64) as u64) << 48u32) as i64) >> 48u32 == (((raw as u16) ^ 0x8000u16) as i16 as i64)
                && ((((((raw as u16) ^ 0x8000u16) as i16 as i64) as i16 as u16) ^ 0x8000u16) as u64) == (raw & 0xFFFFu64)
            ) by (bit_vector);
        }
        Dtype::I32 => {
            assert(
                (((((raw as u32) as i32 as i64) as u64) << 32u32) as i64) >> 32u32 == ((raw as u32) as i32 as i64)
                && ((((raw as u32) as i32 as i64) as i32) as u32 as u64) == (raw & 0xFFFF_FFFFu64)
            ) by (bit_vector);
        }
        Dtype::U32 => {
            assert(
                ((((((raw as u32) ^ 0x8000_0000u32) as i32 as i64) as u64) << 32u32) as i64) >> 32u32 == (((raw as u32) ^ 0x8000_0000u32) as i32 as i64)
                && ((((((raw as u32) ^ 0x8000_0000u32) as i32 as i64) as i32 as u32) ^ 0x8000_0000u32) as u64) == (raw & 0xFFFF_FFFFu64)
            ) by (bit_vector);
        }
        Dtype::I64 => {
            assert(
                ((raw as i64) as u64) as i64 == (raw as i64)
                && ((raw as i64) as u64) == (raw & 0xFFFF_FFFF_FFFF_FFFFu64)
            ) by (bit_vector);
        }
        Dtype::U64 => {
            assert(
                (((raw ^ 0x8000_0000_0000_0000u64) as i64) as u64) as i64 == ((raw ^ 0x8000_0000_0000_0000u64) as i64)
                && ((((raw ^ 0x8000_0000_0000_0000u64) as i64) as u64) ^ 0x8000_0000_0000_0000u64) == (raw & 0xFFFF_FFFF_FFFF_FFFFu64)
            ) by (bit_vector);
        }
        _ => {}
    }
}

/// Convert raw little-endian bits of an integer dtype into a sign-extended `i64`
/// (unsigned dtypes are order-preservingly shifted by XORing the sign bit).
#[inline]
pub fn int_raw_to_signed(dtype: Dtype, raw: u64) -> (res: i64)
    ensures
        res == int_raw_to_signed_spec(dtype, raw),
        !dtype.is_float_spec() ==> in_signed_width(res, dtype.bit_width_spec()),
{
    let res = match dtype {
        Dtype::I8 => (raw as u8) as i8 as i64,
        Dtype::U8 => ((raw as u8) ^ 0x80) as i8 as i64,
        Dtype::I16 => (raw as u16) as i16 as i64,
        Dtype::U16 => ((raw as u16) ^ 0x8000) as i16 as i64,
        Dtype::I32 => (raw as u32) as i32 as i64,
        Dtype::U32 => ((raw as u32) ^ 0x8000_0000) as i32 as i64,
        Dtype::I64 => raw as i64,
        Dtype::U64 => (raw ^ 0x8000_0000_0000_0000) as i64,
        Dtype::F16 | Dtype::BF16 | Dtype::F32 | Dtype::F64 => raw as i64,
    };
    proof {
        if !dtype.is_float_spec() {
            lemma_int_raw_signed_roundtrip(dtype, raw);
        }
    }
    res
}

/// Inverse of `int_raw_to_signed`.
#[inline]
pub fn int_signed_to_raw(dtype: Dtype, val: i64) -> (res: u64)
    ensures
        res == int_signed_to_raw_spec(dtype, val),
{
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

/// Pure spec of exact little-endian element decode at byte offset `off`.
pub open spec fn le_bytes_to_u64_spec(bytes: Seq<u8>, dtype: Dtype, off: int) -> u64 {
    match dtype {
        Dtype::I8 | Dtype::U8 => bytes[off] as u64,
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            (bytes[off] as u64) | ((bytes[off + 1] as u64) << 8u64)
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => {
            (bytes[off] as u64)
                | ((bytes[off + 1] as u64) << 8u64)
                | ((bytes[off + 2] as u64) << 16u64)
                | ((bytes[off + 3] as u64) << 24u64)
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 => {
            (bytes[off] as u64)
                | ((bytes[off + 1] as u64) << 8u64)
                | ((bytes[off + 2] as u64) << 16u64)
                | ((bytes[off + 3] as u64) << 24u64)
                | ((bytes[off + 4] as u64) << 32u64)
                | ((bytes[off + 5] as u64) << 40u64)
                | ((bytes[off + 6] as u64) << 48u64)
                | ((bytes[off + 7] as u64) << 56u64)
        }
    }
}

/// Read element `index` as raw little-endian bits in the low `dtype.bit_width()` bits of `u64`.
#[inline]
pub(crate) fn read_raw_element(bytes: &[u8], dtype: Dtype, index: usize) -> (res: u64)
    requires
        index * dtype.byte_width_spec() + dtype.byte_width_spec() <= bytes@.len(),
    ensures
        res == le_bytes_to_u64_spec(bytes@, dtype, (index * dtype.byte_width_spec()) as int),
        (res & dtype.width_mask_spec()) == res,
{
    let bw = dtype.byte_width();
    let off = index * bw;
    let res = match dtype {
        Dtype::I8 | Dtype::U8 => bytes[off] as u64,
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            (bytes[off] as u64) | ((bytes[off + 1] as u64) << 8)
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => {
            (bytes[off] as u64)
                | ((bytes[off + 1] as u64) << 8)
                | ((bytes[off + 2] as u64) << 16)
                | ((bytes[off + 3] as u64) << 24)
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 => {
            (bytes[off] as u64)
                | ((bytes[off + 1] as u64) << 8)
                | ((bytes[off + 2] as u64) << 16)
                | ((bytes[off + 3] as u64) << 24)
                | ((bytes[off + 4] as u64) << 32)
                | ((bytes[off + 5] as u64) << 40)
                | ((bytes[off + 6] as u64) << 48)
                | ((bytes[off + 7] as u64) << 56)
        }
    };
    proof {
        match dtype {
            Dtype::I8 | Dtype::U8 => {
                let b0 = bytes@[off as int] as u64;
                assert((b0 & 0xFFu64) == b0) by (bit_vector) requires b0 <= 255;
            }
            Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
                let b0 = bytes@[off as int] as u64;
                let b1 = bytes@[off as int + 1] as u64;
                let v = b0 | (b1 << 8u64);
                assert((v & 0xFFFFu64) == v) by (bit_vector) requires b0 <= 255, b1 <= 255, v == (b0 | (b1 << 8u64));
            }
            Dtype::I32 | Dtype::U32 | Dtype::F32 => {
                let b0 = bytes@[off as int] as u64;
                let b1 = bytes@[off as int + 1] as u64;
                let b2 = bytes@[off as int + 2] as u64;
                let b3 = bytes@[off as int + 3] as u64;
                let v = b0 | (b1 << 8u64) | (b2 << 16u64) | (b3 << 24u64);
                assert((v & 0xFFFF_FFFFu64) == v) by (bit_vector)
                    requires b0 <= 255, b1 <= 255, b2 <= 255, b3 <= 255,
                             v == (b0 | (b1 << 8u64) | (b2 << 16u64) | (b3 << 24u64));
            }
            Dtype::I64 | Dtype::U64 | Dtype::F64 => {
                assert((res & 0xFFFF_FFFF_FFFF_FFFFu64) == res) by (bit_vector);
            }
        }
    }
    res
}

/// Write element `index` from the low `dtype.bit_width()` bits of `raw` in little-endian order.
#[inline]
pub(crate) fn write_raw_element(bytes: &mut [u8], dtype: Dtype, index: usize, raw: u64)
    requires
        index * dtype.byte_width_spec() + dtype.byte_width_spec() <= old(bytes)@.len(),
    ensures
        final(bytes)@.len() == old(bytes)@.len(),
        le_bytes_to_u64_spec(final(bytes)@, dtype, (index * dtype.byte_width_spec()) as int)
            == (raw & dtype.width_mask_spec()),
        forall|k: int| 0 <= k < old(bytes)@.len()
            && !(index * dtype.byte_width_spec() <= k < index * dtype.byte_width_spec() + dtype.byte_width_spec())
            ==> final(bytes)@[k] == old(bytes)@[k],
{
    let bw = dtype.byte_width();
    let off = index * bw;
    match dtype {
        Dtype::I8 | Dtype::U8 => {
            bytes[off] = raw as u8;
            proof {
                assert(((raw as u8) as u64) == (raw & 0xFFu64)) by (bit_vector);
            }
        }
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            bytes[off] = raw as u8;
            bytes[off + 1] = (raw >> 8) as u8;
            proof {
                assert(
                    (((raw as u8) as u64) | ((((raw >> 8u64) as u8) as u64) << 8u64))
                    == (raw & 0xFFFFu64)
                ) by (bit_vector);
            }
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => {
            bytes[off] = raw as u8;
            bytes[off + 1] = (raw >> 8) as u8;
            bytes[off + 2] = (raw >> 16) as u8;
            bytes[off + 3] = (raw >> 24) as u8;
            proof {
                assert(
                    (((raw as u8) as u64)
                        | ((((raw >> 8u64) as u8) as u64) << 8u64)
                        | ((((raw >> 16u64) as u8) as u64) << 16u64)
                        | ((((raw >> 24u64) as u8) as u64) << 24u64))
                    == (raw & 0xFFFF_FFFFu64)
                ) by (bit_vector);
            }
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 => {
            bytes[off] = raw as u8;
            bytes[off + 1] = (raw >> 8) as u8;
            bytes[off + 2] = (raw >> 16) as u8;
            bytes[off + 3] = (raw >> 24) as u8;
            bytes[off + 4] = (raw >> 32) as u8;
            bytes[off + 5] = (raw >> 40) as u8;
            bytes[off + 6] = (raw >> 48) as u8;
            bytes[off + 7] = (raw >> 56) as u8;
            proof {
                assert(
                    (((raw as u8) as u64)
                        | ((((raw >> 8u64) as u8) as u64) << 8u64)
                        | ((((raw >> 16u64) as u8) as u64) << 16u64)
                        | ((((raw >> 24u64) as u8) as u64) << 24u64)
                        | ((((raw >> 32u64) as u8) as u64) << 32u64)
                        | ((((raw >> 40u64) as u8) as u64) << 40u64)
                        | ((((raw >> 48u64) as u8) as u64) << 48u64)
                        | ((((raw >> 56u64) as u8) as u64) << 56u64))
                    == (raw & 0xFFFF_FFFF_FFFF_FFFFu64)
                ) by (bit_vector);
            }
        }
    }
}

/// Bounds-checked version of `read_raw_element` (empty `requires` for safe Rust callers).
#[inline]
pub fn read_raw_element_checked(
    bytes: &[u8],
    dtype: Dtype,
    index: usize,
) -> (res: Result<u64, LpcodecError>)
    ensures
        match res {
            Ok(v) => {
                (index as nat) * (dtype.byte_width_spec() as nat) + (dtype.byte_width_spec() as nat) <= bytes@.len()
                && v == le_bytes_to_u64_spec(bytes@, dtype, (index * dtype.byte_width_spec()) as int)
                && (v & dtype.width_mask_spec()) == v
            }
            Err(_) => {
                (index as nat) * (dtype.byte_width_spec() as nat) + (dtype.byte_width_spec() as nat) > bytes@.len()
            }
        },
{
    let bw = dtype.byte_width();
    if index >= bytes.len() / bw {
        proof {
            assert((index as nat) * (bw as nat) + (bw as nat) > bytes@.len()) by (nonlinear_arith)
                requires bw >= 1, (index as nat) >= bytes@.len() / (bw as nat);
        }
        return Err(LpcodecError::TruncatedInput);
    }
    proof {
        assert((index as nat) * (bw as nat) + (bw as nat) <= bytes@.len()) by (nonlinear_arith)
            requires bw >= 1, (index as nat) < bytes@.len() / (bw as nat);
    }
    Ok(read_raw_element(bytes, dtype, index))
}

/// Bounds-checked version of `write_raw_element` (empty `requires` for safe Rust callers).
#[inline]
pub fn write_raw_element_checked(
    bytes: &mut [u8],
    dtype: Dtype,
    index: usize,
    raw: u64,
) -> (res: Result<(), LpcodecError>)
    ensures
        final(bytes)@.len() == old(bytes)@.len(),
        match res {
            Ok(()) => {
                (index as nat) * (dtype.byte_width_spec() as nat) + (dtype.byte_width_spec() as nat) <= old(bytes)@.len()
                && le_bytes_to_u64_spec(final(bytes)@, dtype, (index * dtype.byte_width_spec()) as int)
                    == (raw & dtype.width_mask_spec())
                && forall|k: int| 0 <= k < old(bytes)@.len()
                    && !(index * dtype.byte_width_spec() <= k < index * dtype.byte_width_spec() + dtype.byte_width_spec())
                    ==> final(bytes)@[k] == old(bytes)@[k]
            }
            Err(_) => {
                (index as nat) * (dtype.byte_width_spec() as nat) + (dtype.byte_width_spec() as nat) > old(bytes)@.len()
                && final(bytes)@ == old(bytes)@
            }
        },
{
    let bw = dtype.byte_width();
    if index >= bytes.len() / bw {
        proof {
            assert((index as nat) * (bw as nat) + (bw as nat) > bytes@.len()) by (nonlinear_arith)
                requires bw >= 1, (index as nat) >= bytes@.len() / (bw as nat);
        }
        return Err(LpcodecError::TruncatedInput);
    }
    proof {
        assert((index as nat) * (bw as nat) + (bw as nat) <= bytes@.len()) by (nonlinear_arith)
            requires bw >= 1, (index as nat) < bytes@.len() / (bw as nat);
    }
    write_raw_element(bytes, dtype, index, raw);
    Ok(())
}

/// Pure mathematical product of shape dimensions `shape[0..k]`.
pub open spec fn shape_prod_spec(shape: Seq<usize>, k: int) -> nat
    decreases k,
{
    if k <= 0 {
        1nat
    } else {
        shape_prod_spec(shape, k - 1) * (shape[k - 1] as nat)
    }
}

proof fn lemma_shape_prod_zero(shape: Seq<usize>, k: int, z: int)
    requires
        0 <= z < k <= shape.len(),
        shape[z] == 0,
    ensures
        shape_prod_spec(shape, k) == 0,
    decreases k,
{
    if z == k - 1 {
        assert(shape_prod_spec(shape, k - 1) * 0nat == 0nat) by (nonlinear_arith);
    } else {
        lemma_shape_prod_zero(shape, k - 1, z);
        assert(0nat * (shape[k - 1] as nat) == 0nat) by (nonlinear_arith);
    }
}

/// Compute total number of elements in `shape`, returning an error on overflow.
pub fn checked_num_elements(shape: &[usize]) -> (res: Result<usize, LpcodecError>)
    ensures
        match res {
            Ok(n) => n as nat == shape_prod_spec(shape@, shape@.len() as int),
            Err(_) => shape_prod_spec(shape@, shape@.len() as int) > usize::MAX as nat,
        },
{
    let mut has_zero = false;
    let ghost mut z_idx: int = 0;
    let mut i: usize = 0;
    while i < shape.len()
        invariant
            0 <= i <= shape@.len(),
            has_zero ==> (0 <= z_idx < i && shape@[z_idx] == 0),
            !has_zero ==> forall|k: int| 0 <= k < i ==> shape@[k] > 0,
        decreases shape@.len() - i,
    {
        if shape[i] == 0 {
            has_zero = true;
            proof { z_idx = i as int; }
        }
        i += 1;
    }
    if has_zero {
        proof {
            lemma_shape_prod_zero(shape@, shape@.len() as int, z_idx);
        }
        return Ok(0);
    }
    let mut n: usize = 1;
    let mut j: usize = 0;
    while j < shape.len()
        invariant
            0 <= j <= shape@.len(),
            n as nat == shape_prod_spec(shape@, j as int),
            forall|k: int| 0 <= k < shape@.len() ==> shape@[k] > 0,
        decreases shape@.len() - j,
    {
        let dim = shape[j];
        match n.checked_mul(dim) {
            Some(next) => {
                n = next;
            }
            None => {
                proof {
                    // Since every remaining dimension is >= 1, full product >= n * dim > usize::MAX.
                    assert(shape_prod_spec(shape@, (j + 1) as int) == (n as nat) * (dim as nat));
                    assert((n as nat) * (dim as nat) > usize::MAX as nat);
                    lemma_shape_prod_monotone(shape@, (j + 1) as int, shape@.len() as int);
                }
                return Err(LpcodecError::InvalidHeader("shape element count overflow"));
            }
        }
        j += 1;
    }
    Ok(n)
}

proof fn lemma_shape_prod_monotone(shape: Seq<usize>, a: int, b: int)
    requires
        0 <= a <= b <= shape.len(),
        forall|k: int| 0 <= k < shape.len() ==> shape[k] >= 1,
    ensures
        shape_prod_spec(shape, a) <= shape_prod_spec(shape, b),
    decreases b - a,
{
    if a < b {
        lemma_shape_prod_monotone(shape, a, b - 1);
        assert(shape[b - 1] >= 1);
        assert(shape_prod_spec(shape, b - 1) <= shape_prod_spec(shape, b - 1) * (shape[b - 1] as nat))
            by (nonlinear_arith)
            requires shape[b - 1] >= 1;
    }
}

#[inline]
fn bytes_eq_exec(a: &[u8], b: &[u8]) -> (eq: bool)
    ensures
        eq == (a@ =~= b@),
{
    if a.len() != b.len() {
        return false;
    }
    let n = a.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == a@.len(),
            n == b@.len(),
            forall|k: int| 0 <= k < i ==> a@[k] == b@[k],
        decreases n - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

impl Dtype {
    pub fn from_numpy_name(name: &str) -> (res: Option<Self>) {
        let b = name.as_bytes();
        if bytes_eq_exec(b, b"int8") || bytes_eq_exec(b, b"i1") || bytes_eq_exec(b, b"|i1") {
            Some(Self::I8)
        } else if bytes_eq_exec(b, b"uint8") || bytes_eq_exec(b, b"u1") || bytes_eq_exec(b, b"|u1") {
            Some(Self::U8)
        } else if bytes_eq_exec(b, b"int16") || bytes_eq_exec(b, b"i2") || bytes_eq_exec(b, b"<i2") {
            Some(Self::I16)
        } else if bytes_eq_exec(b, b"uint16") || bytes_eq_exec(b, b"u2") || bytes_eq_exec(b, b"<u2") {
            Some(Self::U16)
        } else if bytes_eq_exec(b, b"int32") || bytes_eq_exec(b, b"i4") || bytes_eq_exec(b, b"<i4") {
            Some(Self::I32)
        } else if bytes_eq_exec(b, b"uint32") || bytes_eq_exec(b, b"u4") || bytes_eq_exec(b, b"<u4") {
            Some(Self::U32)
        } else if bytes_eq_exec(b, b"int64") || bytes_eq_exec(b, b"i8") || bytes_eq_exec(b, b"<i8") {
            Some(Self::I64)
        } else if bytes_eq_exec(b, b"uint64") || bytes_eq_exec(b, b"u8") || bytes_eq_exec(b, b"<u8") {
            Some(Self::U64)
        } else if bytes_eq_exec(b, b"float16") || bytes_eq_exec(b, b"f2") || bytes_eq_exec(b, b"<f2") {
            Some(Self::F16)
        } else if bytes_eq_exec(b, b"bfloat16") || bytes_eq_exec(b, b"bf16") {
            Some(Self::BF16)
        } else if bytes_eq_exec(b, b"float32") || bytes_eq_exec(b, b"f4") || bytes_eq_exec(b, b"<f4") {
            Some(Self::F32)
        } else if bytes_eq_exec(b, b"float64") || bytes_eq_exec(b, b"f8") || bytes_eq_exec(b, b"<f8") {
            Some(Self::F64)
        } else {
            None
        }
    }
}

/// Pure-integer single-step IEEE-754 round-to-nearest-even conversion from `f64` raw bits to
/// `F16`, `BF16`, `F32`, or `F64` raw bits (zero FPU instructions, zero double-rounding).
#[inline]
pub(crate) fn f64_bits_to_target_float_rne(bits: u64, dtype: Dtype) -> (res: u64)
    requires
        dtype.is_float_spec(),
    ensures
        (res & dtype.width_mask_spec()) == res,
        dtype == Dtype::F64 ==> res == bits,
{
    if matches!(dtype, Dtype::F64) {
        proof {
            assert((bits & 0xFFFF_FFFF_FFFF_FFFFu64) == bits) by (bit_vector);
        }
        return bits;
    }
    let (w, emax_raw, mbits, bias): (u32, u64, u32, i32) = match dtype {
        Dtype::F16 => (16, 0x1F, 10, 15),
        Dtype::BF16 => (16, 0xFF, 7, 127),
        _ => (32, 0xFF, 23, 127),
    };
    let wm = dtype.width_mask();
    let sign_bit: u64 = (bits >> 63) & 1;
    let exp64_u: u64 = (bits >> 52) & 0x7FF;
    proof {
        assert(((bits >> 52u32) & 0x7FFu64) <= 0x7FFu64) by (bit_vector);
    }
    #[cfg_attr(verus_only, verifier::truncate)]
    let exp64: i32 = exp64_u as i32;
    let mant64: u64 = bits & 0x000F_FFFF_FFFF_FFFFu64;
    let sign_sh: u32 = w - 1;
    let sign_out: u64 = sign_bit << sign_sh;

    let raw_unmasked: u64 = if exp64 == 0x7FF {
        if mant64 == 0 {
            sign_out | (emax_raw << mbits)
        } else {
            sign_out | (emax_raw << mbits) | (1u64 << (mbits - 1))
        }
    } else if exp64 == 0 {
        // Every `f64` subnormal has magnitude `< 2^-1022 << 0.5 * ULP_subnormal` of F32/BF16/F16.
        sign_out
    } else {
        proof {
            assert(1 <= exp64 && exp64 < 0x7FF) by (nonlinear_arith)
                requires exp64_u <= 0x7FFu64, exp64 == exp64_u as i32, exp64 != 0, exp64 != 0x7FF;
        }
        let unbiased: i32 = exp64 - 1023;
        let full_m: u64 = 0x0010_0000_0000_0000u64 | mant64;
        let emax_unb: i32 = bias;
        let emin_norm: i32 = 1 - bias;
        let emin_sub_half: i32 = emin_norm - (mbits as i32) - 1;
        if unbiased > emax_unb {
            sign_out | (emax_raw << mbits)
        } else if unbiased >= emin_norm {
            let e_out: u64 = (unbiased + bias) as u64;
            let shift: u32 = 52 - mbits;
            proof {
                assert((mbits == 7u32 || mbits == 10u32 || mbits == 23u32)
                    && shift == sub(52u32, mbits)
                    ==> 29u32 <= shift && shift <= 45u32 && (1u64 << shift) >= 1u64)
                    by (bit_vector);
            }
            let shifted: u64 = mant64 >> shift;
            let rem: u64 = mant64 & ((1u64 << shift) - 1);
            let half: u64 = 1u64 << (shift - 1);
            let round_up: u64 = if rem > half || (rem == half && (shifted & 1) == 1) {
                1
            } else {
                0
            };
            proof {
                assert(shifted <= 0xFFFF_FFFF_FFFFu64) by (bit_vector)
                    requires 29u32 <= shift && shift <= 45u32, shifted == (mant64 >> shift);
                assert(e_out < emax_raw && emax_raw <= 0xFFu64) by (nonlinear_arith)
                    requires (bias == 15 && emax_raw == 0x1Fu64 && -14 <= unbiased && unbiased <= 15 && e_out == (unbiased + bias) as u64)
                          || (bias == 127 && emax_raw == 0xFFu64 && -126 <= unbiased && unbiased <= 127 && e_out == (unbiased + bias) as u64);
            }
            let m_out: u64 = shifted + round_up;
            if m_out >= (1u64 << mbits) {
                let e_next: u64 = e_out + 1;
                if e_next >= emax_raw {
                    sign_out | (emax_raw << mbits)
                } else {
                    sign_out | (e_next << mbits)
                }
            } else {
                sign_out | (e_out << mbits) | m_out
            }
        } else if unbiased < emin_sub_half {
            sign_out
        } else {
            let sh_i32: i32 = emin_norm - unbiased + (52 - (mbits as i32));
            proof {
                assert(30 <= sh_i32 && sh_i32 <= 53) by (nonlinear_arith)
                    requires (bias == 15 && mbits == 10u32 && emin_norm == -14 && emin_sub_half == -25 && emin_sub_half <= unbiased && unbiased < emin_norm && sh_i32 == emin_norm - unbiased + (52 - (mbits as i32)))
                          || (bias == 127 && mbits == 7u32 && emin_norm == -126 && emin_sub_half == -134 && emin_sub_half <= unbiased && unbiased < emin_norm && sh_i32 == emin_norm - unbiased + (52 - (mbits as i32)))
                          || (bias == 127 && mbits == 23u32 && emin_norm == -126 && emin_sub_half == -150 && emin_sub_half <= unbiased && unbiased < emin_norm && sh_i32 == emin_norm - unbiased + (52 - (mbits as i32)));
            }
            let shift: u32 = sh_i32 as u32;
            proof {
                assert(30u32 <= shift && shift <= 53u32 ==> (1u64 << shift) >= 1u64) by (bit_vector);
            }
            let shifted: u64 = full_m >> shift;
            let rem: u64 = full_m & ((1u64 << shift) - 1);
            let half: u64 = 1u64 << (shift - 1);
            let round_up: u64 = if rem > half || (rem == half && (shifted & 1) == 1) {
                1
            } else {
                0
            };
            proof {
                assert(shifted <= 0xFFFF_FFFF_FFFFu64) by (bit_vector)
                    requires 30u32 <= shift && shift <= 53u32, shifted == (full_m >> shift);
            }
            let m_out: u64 = shifted + round_up;
            sign_out | m_out
        }
    };
    let res: u64 = raw_unmasked & wm;
    proof {
        assert(((raw_unmasked & wm) & wm) == (raw_unmasked & wm)) by (bit_vector);
    }
    res
}

/// Convert `f64` to IEEE 754 binary16 bits (single-step round-to-nearest-even; zero FPU).
#[inline]
pub(crate) fn f64_to_f16_bits(v: f64) -> (res: u16) {
    let bits = crate::quant::f64_to_bits_exec(v);
    let r = f64_bits_to_target_float_rne(bits, Dtype::F16);
    #[cfg_attr(verus_only, verifier::truncate)]
    let out: u16 = r as u16;
    out
}

/// Convert `f64` to bfloat16 bits (single-step round-to-nearest-even; zero FPU, zero double-rounding).
#[inline]
pub(crate) fn f64_to_bf16_bits(v: f64) -> (res: u16) {
    let bits = crate::quant::f64_to_bits_exec(v);
    let r = f64_bits_to_target_float_rne(bits, Dtype::BF16);
    #[cfg_attr(verus_only, verifier::truncate)]
    let out: u16 = r as u16;
    out
}

/// Pure-integer single-step IEEE-754 round-to-nearest-even conversion from `i64` to float raw bits.
#[inline]
fn i64_to_target_float_rne(val: i64, dtype: Dtype) -> (res: u64)
    requires
        dtype.is_float_spec(),
    ensures
        (res & dtype.width_mask_spec()) == res,
{
    if val == 0 {
        proof {
            let wm = dtype.width_mask_spec();
            assert((0u64 & wm) == 0u64) by (bit_vector);
        }
        return 0;
    }
    let sign_bit: u64 = if val < 0 { 1 } else { 0 };
    #[cfg_attr(verus_only, verifier::truncate)]
    let val_u: u64 = val as u64;
    let mag: u64 = if val < 0 {
        (0u64).wrapping_sub(val_u)
    } else {
        val_u
    };
    proof {
        assert(val != 0i64
            && val_u == (val as u64)
            && mag == (if val < 0i64 { sub(0u64, val_u) } else { val_u })
            ==> 1u64 <= mag && mag <= 0x8000_0000_0000_0000u64)
            by (bit_vector);
    }
    let lz: u32 = mag.leading_zeros();
    proof {
        vstd::std_specs::bits::axiom_u64_leading_zeros(mag);
        assert(1u64 <= mag ==> lz <= 63u32) by (bit_vector)
            requires lz == 64u32 ==> mag == 0u64, lz <= 64u32;
    }
    let b: u32 = 63 - lz;
    let (w, emax_raw, mbits, bias): (u32, u64, u32, u32) = match dtype {
        Dtype::F16 => (16, 0x1F, 10, 15),
        Dtype::BF16 => (16, 0xFF, 7, 127),
        Dtype::F32 => (32, 0xFF, 23, 127),
        _ => (64, 0x7FF, 52, 1023),
    };
    let wm = dtype.width_mask();
    let sign_out: u64 = sign_bit << (w - 1);
    if b > bias {
        let inf = (sign_out | (emax_raw << mbits)) & wm;
        proof {
            assert((inf & wm) == inf) by (bit_vector)
                requires inf == ((sign_out | (emax_raw << mbits)) & wm);
        }
        return inf;
    }
    let exp_out: u64 = (bias + b) as u64;
    proof {
        assert((mbits == 7u32 || mbits == 10u32 || mbits == 23u32 || mbits == 52u32)
            ==> (1u64 << mbits) >= 1u64 && (1u64 << add(mbits, 1u32)) >= 1u64)
            by (bit_vector);
    }
    let mbits_mask: u64 = (1u64 << mbits) - 1;
    let raw_unmasked: u64 = if b <= mbits {
        let lsh: u32 = mbits - b;
        let shifted: u64 = mag << lsh;
        let mant: u64 = shifted & mbits_mask;
        sign_out | (exp_out << mbits) | mant
    } else {
        let rsh: u32 = b - mbits;
        proof {
            assert(1u32 <= rsh && rsh <= 56u32 ==> (1u64 << rsh) >= 1u64) by (bit_vector);
        }
        let shifted: u64 = mag >> rsh;
        let rem: u64 = mag & ((1u64 << rsh) - 1);
        let half: u64 = 1u64 << (rsh - 1);
        let round_up: u64 = if rem > half || (rem == half && (shifted & 1) == 1) {
            1
        } else {
            0
        };
        proof {
            assert(1u32 <= rsh && rsh <= 56u32
                && shifted == (mag >> rsh)
                && round_up <= 1u64
                ==> shifted <= 0x7FFF_FFFF_FFFF_FFFFu64)
                by (bit_vector);
        }
        let m_full: u64 = shifted + round_up;
        if m_full >= (1u64 << (mbits + 1)) {
            let e_next: u64 = exp_out + 1;
            if e_next >= emax_raw {
                sign_out | (emax_raw << mbits)
            } else {
                sign_out | (e_next << mbits)
            }
        } else {
            let mant: u64 = m_full & mbits_mask;
            sign_out | (exp_out << mbits) | mant
        }
    };
    let res: u64 = raw_unmasked & wm;
    proof {
        assert(((raw_unmasked & wm) & wm) == (raw_unmasked & wm)) by (bit_vector);
    }
    res
}

/// Pure-integer saturating float-to-integer conversion from `f64` raw bits (supporting full `U64` up to `2^64 - 1`).
#[inline]
fn f64_bits_to_int_raw(bits: u64, dtype: Dtype) -> (res: u64)
    requires
        !dtype.is_float_spec(),
    ensures
        (res & dtype.width_mask_spec()) == res,
{
    let wm = dtype.width_mask();
    let w = dtype.bit_width();
    let neg: bool = (bits >> 63) != 0;
    let exp_u: u64 = (bits >> 52) & 0x7FF;
    proof {
        assert(((bits >> 52u32) & 0x7FFu64) <= 0x7FFu64) by (bit_vector);
        assert((w == 8u32 || w == 16u32 || w == 32u32 || w == 64u32)
            ==> (1u64 << sub(w, 1u32)) >= 128u64)
            by (bit_vector);
    }
    #[cfg_attr(verus_only, verifier::truncate)]
    let exp: u32 = exp_u as u32;
    let mant: u64 = bits & 0x000F_FFFF_FFFF_FFFFu64;

    let raw_unmasked: u64 = if exp == 0x7FF {
        if mant != 0 {
            0
        } else if dtype.is_unsigned_int() {
            if neg { 0 } else { wm }
        } else {
            let half: u64 = 1u64 << (w - 1);
            if neg { half } else { half - 1 }
        }
    } else if exp < 1023 {
        0
    } else {
        let e: u32 = exp - 1023;
        let sig: u64 = 0x0010_0000_0000_0000u64 | mant;
        if dtype.is_unsigned_int() {
            if neg {
                0
            } else if e >= 64 {
                wm
            } else if e <= 52 {
                let mag: u64 = sig >> (52 - e);
                if mag > wm { wm } else { mag }
            } else {
                let lsh: u32 = e - 52;
                let m128: u128 = (sig as u128) << lsh;
                if m128 > (wm as u128) {
                    wm
                } else {
                    #[cfg_attr(verus_only, verifier::truncate)]
                    let m64: u64 = m128 as u64;
                    m64
                }
            }
        } else {
            let half: u64 = 1u64 << (w - 1);
            let m0: u64 = if e >= 64 {
                half
            } else if e <= 52 {
                let mag: u64 = sig >> (52 - e);
                if mag > half { half } else { mag }
            } else {
                let lsh: u32 = e - 52;
                let m128: u128 = (sig as u128) << lsh;
                if m128 > (half as u128) {
                    half
                } else {
                    #[cfg_attr(verus_only, verifier::truncate)]
                    let m64: u64 = m128 as u64;
                    m64
                }
            };
            if neg {
                (0u64).wrapping_sub(m0)
            } else {
                let max_pos: u64 = half - 1;
                if m0 > max_pos { max_pos } else { m0 }
            }
        }
    };
    let res: u64 = raw_unmasked & wm;
    proof {
        assert(((raw_unmasked & wm) & wm) == (raw_unmasked & wm)) by (bit_vector);
    }
    res
}

impl NodataValue {
    pub fn from_int(dtype: Dtype, val: i64) -> (res: Self)
        ensures
            res.wf_for_dtype_spec(dtype),
            !dtype.is_float_spec() ==> res == NodataValue::Bits((val as u64) & dtype.width_mask_spec()),
    {
        if !dtype.is_float() {
            let wm = dtype.width_mask();
            #[cfg_attr(verus_only, verifier::truncate)]
            let val_u: u64 = val as u64;
            let b: u64 = val_u & wm;
            proof {
                assert(((val_u & wm) & wm) == (val_u & wm)) by (bit_vector);
            }
            Self::Bits(b)
        } else {
            Self::Bits(i64_to_target_float_rne(val, dtype))
        }
    }

    pub fn from_f64(dtype: Dtype, val: f64) -> (res: Self)
        ensures
            res.wf_for_dtype_spec(dtype),
            (vstd::float::FloatBitsProperties::is_nan_spec(&val) && dtype.is_float_spec())
                ==> res == NodataValue::FloatNaN,
            (!vstd::float::FloatBitsProperties::is_nan_spec(&val) && dtype == Dtype::F64)
                ==> res == NodataValue::Bits(vstd::float::FloatBitsProperties::to_bits_spec(&val)),
    {
        let bits = crate::quant::f64_to_bits_exec(val);
        let abs_b = bits & 0x7FFF_FFFF_FFFF_FFFFu64;
        proof {
            assert((bits & 0x7FFF_FFFF_FFFF_FFFFu64)
                == (if bits >= 0x8000_0000_0000_0000u64 {
                    sub(bits, 0x8000_0000_0000_0000u64)
                } else {
                    bits
                }))
                by (bit_vector);
        }
        if abs_b > 0x7FF0_0000_0000_0000u64 && dtype.is_float() {
            Self::FloatNaN
        } else if dtype.is_float() {
            Self::Bits(f64_bits_to_target_float_rne(bits, dtype))
        } else {
            Self::Bits(f64_bits_to_int_raw(bits, dtype))
        }
    }
}

/// Deterministic FPU-free rounding mode for reader-side `out_dtype` conversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoundingMode {
    /// IEEE-754 `roundTiesToEven` (default).
    NearestEven,
    /// Round toward zero (`roundTowardZero`; never overflows finite values to `±Inf`).
    Truncate,
    /// Unbiased stochastic rounding using `Threefry-4x32-12` keyed by `seed`.
    Stochastic { seed: [u32; 4] },
}

impl RoundingMode {
    #[inline]
    pub const fn nearest_even() -> (res: Self)
        ensures
            res == RoundingMode::NearestEven,
    {
        Self::NearestEven
    }

    #[inline]
    pub const fn truncate() -> (res: Self)
        ensures
            res == RoundingMode::Truncate,
    {
        Self::Truncate
    }

    #[inline]
    pub const fn stochastic(seed: [u32; 4]) -> (res: Self)
        ensures
            res == (RoundingMode::Stochastic { seed }),
    {
        Self::Stochastic { seed }
    }

    #[inline]
    pub const fn stochastic_u128(seed: u128) -> (res: Self)
        ensures
            res == (RoundingMode::Stochastic {
                seed: [
                    #[cfg_attr(verus_only, verifier::truncate)] (seed as u32),
                    #[cfg_attr(verus_only, verifier::truncate)] ((seed >> 32u32) as u32),
                    #[cfg_attr(verus_only, verifier::truncate)] ((seed >> 64u32) as u32),
                    #[cfg_attr(verus_only, verifier::truncate)] ((seed >> 96u32) as u32),
                ],
            }),
    {
        Self::Stochastic {
            seed: [
                #[cfg_attr(verus_only, verifier::truncate)]
                (seed as u32),
                #[cfg_attr(verus_only, verifier::truncate)]
                ((seed >> 32) as u32),
                #[cfg_attr(verus_only, verifier::truncate)]
                ((seed >> 64) as u32),
                #[cfg_attr(verus_only, verifier::truncate)]
                ((seed >> 96) as u32),
            ],
        }
    }
}

/// Reader-side target dtype and rounding specification for `decode_array_as*` and partial decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeOutputSpec {
    pub out_dtype: Dtype,
    pub rounding: RoundingMode,
    /// When `true`, finite inputs whose rounded magnitude exceeds `out_dtype`'s finite maximum
    /// (e.g. `> 65504.0` for `F16`) clamp to `±MAX_FINITE` instead of becoming `±Inf`,
    /// while true stored `±Inf` and `NaN` remain `±Inf` and canonical quiet `NaN`.
    pub saturate_overflow: bool,
    /// When `true` and `out_dtype` is floating-point, map stored `nodata` sentinels
    /// (such as integer fill values or float `NodataValue::Bits`) to canonical quiet `NaN`.
    pub nodata_to_nan: bool,
}

impl DecodeOutputSpec {
    pub open spec fn is_supported_from_spec(self, src_dtype: Dtype) -> bool {
        !(src_dtype.is_float_spec() && !self.out_dtype.is_float_spec())
    }

    #[inline]
    pub const fn new(out_dtype: Dtype) -> (res: Self)
        ensures
            res.out_dtype == out_dtype,
            res.rounding == RoundingMode::NearestEven,
            !res.saturate_overflow,
            !res.nodata_to_nan,
    {
        Self {
            out_dtype,
            rounding: RoundingMode::NearestEven,
            saturate_overflow: false,
            nodata_to_nan: false,
        }
    }

    #[inline]
    pub const fn with_rounding(self, rounding: RoundingMode) -> (res: Self)
        ensures
            res.out_dtype == self.out_dtype,
            res.rounding == rounding,
            res.saturate_overflow == self.saturate_overflow,
            res.nodata_to_nan == self.nodata_to_nan,
    {
        Self {
            out_dtype: self.out_dtype,
            rounding,
            saturate_overflow: self.saturate_overflow,
            nodata_to_nan: self.nodata_to_nan,
        }
    }

    #[inline]
    pub const fn with_saturate_overflow(self, saturate_overflow: bool) -> (res: Self)
        ensures
            res.out_dtype == self.out_dtype,
            res.rounding == self.rounding,
            res.saturate_overflow == saturate_overflow,
            res.nodata_to_nan == self.nodata_to_nan,
    {
        Self {
            out_dtype: self.out_dtype,
            rounding: self.rounding,
            saturate_overflow,
            nodata_to_nan: self.nodata_to_nan,
        }
    }

    #[inline]
    pub const fn with_nodata_to_nan(self, nodata_to_nan: bool) -> (res: Self)
        ensures
            res.out_dtype == self.out_dtype,
            res.rounding == self.rounding,
            res.saturate_overflow == self.saturate_overflow,
            res.nodata_to_nan == nodata_to_nan,
    {
        Self {
            out_dtype: self.out_dtype,
            rounding: self.rounding,
            saturate_overflow: self.saturate_overflow,
            nodata_to_nan,
        }
    }

    /// Returns `true` iff reader-side conversion `src_dtype -> self.out_dtype` is supported
    /// (`Float -> Float`, `Int -> Float`, and `Int -> Int`; `Float -> Int` returns `false`).
    #[inline]
    pub const fn is_supported_from(self, src_dtype: Dtype) -> (res: bool)
        ensures
            res == self.is_supported_from_spec(src_dtype),
    {
        !(src_dtype.is_float() && !self.out_dtype.is_float())
    }
}

/// Convert a single raw `src_dtype` element to `dst_spec` using 100% FPU-free integer arithmetic.
#[inline]
pub fn cast_raw_element(
    src_dtype: Dtype,
    dst_spec: DecodeOutputSpec,
    nodata: NodataValue,
    raw_bits: u64,
    rand_u64: u64,
) -> (res: Result<u64, LpcodecError>)
    ensures
        match res {
            Ok(v) => {
                dst_spec.is_supported_from_spec(src_dtype)
                && v == crate::cast::spec_cast_elem(src_dtype, dst_spec, nodata, raw_bits, rand_u64)
                && (v & dst_spec.out_dtype.width_mask_spec()) == v
            }
            Err(_) => !dst_spec.is_supported_from_spec(src_dtype),
        },
{
    crate::cast::cast_elem_checked(src_dtype, dst_spec, nodata, raw_bits, rand_u64)
}

} // verus!

/// Convert IEEE 754 binary16 bits to `f64` (encoder/quantizer helper; never called by core decoder).
#[inline]
pub(crate) fn f16_bits_to_f64(raw: u16) -> f64 {
    let sign = (raw >> 15) as u64;
    let exp = ((raw >> 10) & 0x1F) as u32;
    let mant = (raw & 0x03FF) as u64;
    if exp == 0 {
        if mant == 0 {
            return f64::from_bits(sign << 63);
        }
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

/// Convert bfloat16 bits to `f64` (encoder/quantizer helper; never called by core decoder).
#[inline]
pub(crate) fn bf16_bits_to_f64(raw: u16) -> f64 {
    f32::from_bits((raw as u32) << 16) as f64
}
