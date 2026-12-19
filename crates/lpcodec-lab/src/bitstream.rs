use crate::error::LpcodecError;

/// LSB-first 64-bit word-buffered bitstream writer.
///
/// Invariant: `self.nacc < 64` and `(self.acc >> self.nacc) == 0`.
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
    fn flush_full_bytes(&mut self) {
        while self.nacc >= 8 {
            self.out.push((self.acc & 0xff) as u8);
            self.acc >>= 8;
            self.nacc -= 8;
        }
    }

    /// Write the low `nbits` (0..=64) of `value`, LSB first, flushing 8-byte words on overflow.
    #[inline(always)]
    pub fn write_bits(&mut self, value: u64, nbits: u32) {
        debug_assert!(nbits <= 64);
        if nbits == 0 {
            return;
        }
        let v = if nbits == 64 {
            value
        } else {
            value & ((1u64 << nbits) - 1)
        };
        if self.nacc + nbits < 64 {
            self.acc |= v << self.nacc;
            self.nacc += nbits;
        } else {
            let word = if self.nacc == 0 {
                v
            } else {
                self.acc | (v << self.nacc)
            };
            self.out.extend_from_slice(&word.to_le_bytes());
            let new_nacc = self.nacc + nbits - 64;
            self.acc = if new_nacc == 0 {
                0
            } else {
                v >> (64 - self.nacc)
            };
            self.nacc = new_nacc;
        }
    }

    /// Write `count` consecutive 1-bits.
    #[inline]
    pub fn write_ones(&mut self, mut count: u32) {
        while count >= 64 {
            self.write_bits(u64::MAX, 64);
            count -= 64;
        }
        if count > 0 {
            self.write_bits((1u64 << count) - 1, count);
        }
    }

    /// Write a single bit (`false` => 0, `true` => 1).
    #[inline(always)]
    pub fn write_bit(&mut self, bit: bool) {
        self.write_bits(bit as u64, 1);
    }

    /// Pad the final partial byte with zero bits and return the encoded buffer.
    pub fn finish(mut self) -> Vec<u8> {
        self.flush_full_bytes();
        if self.nacc > 0 {
            self.out.push((self.acc & 0xff) as u8);
            self.acc = 0;
            self.nacc = 0;
        }
        self.out
    }

    /// Write an aligned byte slice (flushing any partial byte with zero-padding first).
    pub fn write_aligned_bytes(&mut self, bytes: &[u8]) {
        self.flush_full_bytes();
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
        while i + 8 <= other.out.len() {
            let w = u64::from_le_bytes([
                other.out[i],
                other.out[i + 1],
                other.out[i + 2],
                other.out[i + 3],
                other.out[i + 4],
                other.out[i + 5],
                other.out[i + 6],
                other.out[i + 7],
            ]);
            self.write_bits(w, 64);
            i += 8;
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

/// LSB-first 64-bit buffered bitstream reader with strict bounds checks and lazy word refills.
///
/// Invariant: `self.nacc <= 64` and `(self.nacc == 64 || (self.acc >> self.nacc) == 0)`.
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

    #[inline(always)]
    pub fn peek_acc(&self) -> u64 {
        self.acc
    }

    #[inline(always)]
    pub fn avail_bits(&self) -> u32 {
        self.nacc
    }

    #[inline(always)]
    pub fn consume_avail(&mut self, nbits: u32) {
        debug_assert!(nbits <= self.nacc);
        if nbits == 64 {
            self.acc = 0;
        } else {
            self.acc >>= nbits;
        }
        self.nacc -= nbits;
        self.bits_read += nbits as usize;
    }

    #[cold]
    #[inline(never)]
    fn refill_cold(&mut self) {
        self.refill();
    }

    #[inline(always)]
    pub fn ensure_refill_min(&mut self, min_bits: u32) {
        if self.nacc < min_bits {
            if self.byte_pos + 8 <= self.data.len() && self.nacc <= 56 {
                let s = &self.data[self.byte_pos..self.byte_pos + 8];
                let word = u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
                if self.nacc == 0 {
                    self.acc = word;
                    self.byte_pos += 8;
                    self.nacc = 64;
                } else {
                    let take = ((64 - self.nacc) >> 3) as usize;
                    let take_bits = (take * 8) as u32;
                    let masked = word & ((1u64 << take_bits) - 1);
                    self.acc |= masked << self.nacc;
                    self.byte_pos += take;
                    self.nacc += take_bits;
                }
            } else {
                self.refill_cold();
            }
        }
    }

    #[inline]
    fn refill(&mut self) {
        if self.byte_pos + 8 <= self.data.len() && self.nacc <= 56 {
            let s = &self.data[self.byte_pos..self.byte_pos + 8];
            let word = u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
            if self.nacc == 0 {
                self.acc = word;
                self.byte_pos += 8;
                self.nacc = 64;
                return;
            }
            let take = ((64 - self.nacc) >> 3) as usize;
            let take_bits = (take * 8) as u32;
            let masked = word & ((1u64 << take_bits) - 1);
            self.acc |= masked << self.nacc;
            self.byte_pos += take;
            self.nacc += take_bits;
            return;
        }
        while self.nacc <= 56 && self.byte_pos < self.data.len() {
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
            let consume = t + 1;
            if t < avail {
                // Consume `t` ones plus the terminating `0` bit (`t < avail <= 64 ==> consume <= 64`).
                if consume == 64 {
                    self.acc = 0;
                } else {
                    self.acc >>= consume;
                }
                self.nacc -= consume;
                self.bits_read += consume as usize;
                return Ok(ones + t);
            }
            if avail == 64 {
                self.acc = 0;
            } else {
                self.acc >>= avail;
            }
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
