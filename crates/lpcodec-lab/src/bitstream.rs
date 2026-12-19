use crate::error::LpcodecError;

/// LSB-first 64-bit buffered bitstream writer.
///
/// Invariant: `self.nacc < 8` and `self.acc >> self.nacc == 0`.
#[derive(Debug, Clone, Default)]
pub struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    nacc: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity_bytes(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            acc: 0,
            nacc: 0,
        }
    }

    #[inline]
    pub fn bit_len(&self) -> usize {
        self.out.len() * 8 + self.nacc as usize
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.bit_len().div_ceil(8)
    }

    #[inline]
    fn write_bits_le56(&mut self, value: u64, nbits: u32) {
        debug_assert!(nbits <= 56);
        if nbits == 0 {
            return;
        }
        let mask = (1u64 << nbits) - 1;
        self.acc |= (value & mask) << self.nacc;
        self.nacc += nbits;
        while self.nacc >= 8 {
            self.out.push((self.acc & 0xff) as u8);
            self.acc >>= 8;
            self.nacc -= 8;
        }
    }

    /// Write the low `nbits` (0..=64) of `value`, LSB first.
    #[inline]
    pub fn write_bits(&mut self, value: u64, nbits: u32) {
        debug_assert!(nbits <= 64);
        if nbits <= 56 {
            self.write_bits_le56(value, nbits);
        } else {
            self.write_bits_le56(value, 32);
            self.write_bits_le56(value >> 32, nbits - 32);
        }
    }

    /// Write `count` consecutive 1-bits.
    #[inline]
    pub fn write_ones(&mut self, mut count: u32) {
        while count > 0 {
            let chunk = count.min(56);
            self.write_bits((1u64 << chunk) - 1, chunk);
            count -= chunk;
        }
    }

    /// Write a single bit (`false` => 0, `true` => 1).
    #[inline]
    pub fn write_bit(&mut self, bit: bool) {
        self.write_bits(bit as u64, 1);
    }

    /// Pad the final partial byte with zero bits and return the encoded buffer.
    pub fn finish(mut self) -> Vec<u8> {
        if self.nacc > 0 {
            self.out.push((self.acc & 0xff) as u8);
            self.acc = 0;
            self.nacc = 0;
        }
        self.out
    }

    /// Write an aligned byte slice (flushing any partial byte with zero-padding first).
    pub fn write_aligned_bytes(&mut self, bytes: &[u8]) {
        if self.nacc > 0 {
            self.out.push((self.acc & 0xff) as u8);
            self.acc = 0;
            self.nacc = 0;
        }
        self.out.extend_from_slice(bytes);
    }

    /// Append all bits written to `other` without cloning or consuming `other`.
    pub fn append_bitwriter(&mut self, other: &BitWriter) {
        let mut i = 0usize;
        while i + 4 <= other.out.len() {
            let w = u32::from_le_bytes([
                other.out[i],
                other.out[i + 1],
                other.out[i + 2],
                other.out[i + 3],
            ]);
            self.write_bits(w as u64, 32);
            i += 4;
        }
        while i < other.out.len() {
            self.write_bits(other.out[i] as u64, 8);
            i += 1;
        }
        if other.nacc > 0 {
            self.write_bits(other.acc, other.nacc);
        }
    }
}

/// LSB-first 64-bit buffered bitstream reader with strict bounds checks.
///
/// Invariant: `self.nacc <= 63`.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    acc: u64,
    nacc: u32,
    bits_read: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            acc: 0,
            nacc: 0,
            bits_read: 0,
        }
    }

    #[inline]
    pub fn bits_read(&self) -> usize {
        self.bits_read
    }

    #[inline]
    pub fn bits_remaining(&self) -> usize {
        self.data.len() * 8 - self.bits_read
    }

    #[inline]
    fn refill(&mut self) {
        while self.nacc <= 55 && self.byte_pos < self.data.len() {
            self.acc |= (self.data[self.byte_pos] as u64) << self.nacc;
            self.nacc += 8;
            self.byte_pos += 1;
        }
    }

    #[inline]
    fn read_bits_le56(&mut self, nbits: u32) -> Result<u64, LpcodecError> {
        debug_assert!(nbits <= 56);
        if nbits == 0 {
            return Ok(0);
        }
        if self.nacc < nbits {
            self.refill();
            if self.nacc < nbits {
                return Err(LpcodecError::TruncatedInput);
            }
        }
        let mask = (1u64 << nbits) - 1;
        let val = self.acc & mask;
        self.acc >>= nbits;
        self.nacc -= nbits;
        self.bits_read += nbits as usize;
        Ok(val)
    }

    /// Read `nbits` (0..=64) LSB-first bits into the low bits of a `u64`.
    #[inline]
    pub fn read_bits(&mut self, nbits: u32) -> Result<u64, LpcodecError> {
        debug_assert!(nbits <= 64);
        if nbits <= 56 {
            self.read_bits_le56(nbits)
        } else {
            let lo = self.read_bits_le56(32)?;
            let hi = self.read_bits_le56(nbits - 32)?;
            Ok(lo | (hi << 32))
        }
    }

    #[inline]
    pub fn read_bit(&mut self) -> Result<bool, LpcodecError> {
        Ok(self.read_bits(1)? != 0)
    }

    /// Read a truncated unary prefix of at most `max_ones` consecutive 1-bits.
    ///
    /// If fewer than `max_ones` ones are present, consumes the terminating `0` bit.
    /// If `max_ones` ones are read, stops without consuming a trailing `0` bit.
    #[inline]
    pub fn read_unary_ones_capped(&mut self, max_ones: u32) -> Result<u32, LpcodecError> {
        let mut ones = 0u32;
        while ones < max_ones {
            if self.nacc == 0 {
                self.refill();
                if self.nacc == 0 {
                    return Err(LpcodecError::TruncatedInput);
                }
            }
            let avail = self.nacc.min(max_ones - ones);
            let t = self.acc.trailing_ones().min(avail);
            if t < avail {
                // Consume `t` ones plus the terminating `0` bit.
                let consume = t + 1;
                self.acc >>= consume;
                self.nacc -= consume;
                self.bits_read += consume as usize;
                return Ok(ones + t);
            }
            self.acc >>= avail;
            self.nacc -= avail;
            self.bits_read += avail as usize;
            ones += avail;
            if ones < max_ones && self.nacc == 0 {
                self.refill();
            }
        }
        Ok(ones)
    }

    /// Align to the next byte boundary, rejecting non-zero padding bits, and return the aligned byte offset.
    pub fn align_zero_padded(&mut self) -> Result<usize, LpcodecError> {
        let rem = (self.bits_read & 7) as u32;
        if rem != 0 {
            let pad = 8 - rem;
            if self.read_bits(pad)? != 0 {
                return Err(LpcodecError::InvalidHeader("non-zero alignment padding bits"));
            }
        }
        Ok(self.bits_read / 8)
    }

    /// Verify zero-padded byte alignment and exact end of buffer (no trailing bytes).
    pub fn finish_exact(&mut self) -> Result<(), LpcodecError> {
        let pos = self.align_zero_padded()?;
        if pos != self.data.len() {
            return Err(LpcodecError::InvalidHeader("unexpected trailing bytes"));
        }
        Ok(())
    }

    /// Align to the next byte boundary (discarding 0..7 padding bits) and return `len` bytes.
    pub fn read_aligned_bytes(&mut self, len: usize) -> Result<&'a [u8], LpcodecError> {
        let rem = (self.bits_read & 7) as u32;
        if rem != 0 {
            let pad = 8 - rem;
            let _ = self.read_bits(pad)?;
        }
        // Now `bits_read` is byte-aligned. Recompute exact byte offset.
        let start = self.bits_read / 8;
        let end = start.checked_add(len).ok_or(LpcodecError::TruncatedInput)?;
        if end > self.data.len() {
            return Err(LpcodecError::TruncatedInput);
        }
        // Reset buffer state past the consumed slice.
        self.byte_pos = end;
        self.acc = 0;
        self.nacc = 0;
        self.bits_read = end * 8;
        Ok(&self.data[start..end])
    }
}
