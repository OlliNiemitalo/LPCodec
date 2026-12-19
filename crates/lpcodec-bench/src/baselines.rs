use lpcodec_lab::Dtype;
use std::time::Instant;

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct BaselineResult {
    pub bytes: usize,
    pub encode_secs: f64,
    pub decode_secs: f64,
}

pub fn byte_shuffle(src: &[u8], elem_bytes: usize) -> Vec<u8> {
    if elem_bytes <= 1 {
        return src.to_vec();
    }
    let n = src.len() / elem_bytes;
    let mut dst = vec![0u8; src.len()];
    for i in 0..n {
        let base = i * elem_bytes;
        for b in 0..elem_bytes {
            dst[b * n + i] = src[base + b];
        }
    }
    dst
}

pub fn byte_unshuffle(src: &[u8], elem_bytes: usize) -> Vec<u8> {
    if elem_bytes <= 1 {
        return src.to_vec();
    }
    let n = src.len() / elem_bytes;
    let mut dst = vec![0u8; src.len()];
    for i in 0..n {
        let base = i * elem_bytes;
        for b in 0..elem_bytes {
            dst[base + b] = src[b * n + i];
        }
    }
    dst
}

/// Standard Blosc/Zarr 8 KiB-blocked MSB-first bitshuffle.
pub fn bit_shuffle(src: &[u8], elem_bytes: usize) -> Vec<u8> {
    const BLOCK_BYTES: usize = 8192;
    let total_bits = elem_bytes * 8;
    let elems_per_block = (BLOCK_BYTES / elem_bytes).max(8) & !7;
    let n_total = src.len() / elem_bytes;
    let mut dst = Vec::with_capacity(src.len() + total_bits);

    let mut start = 0usize;
    while start < n_total {
        let count = (n_total - start).min(elems_per_block);
        let full8 = count & !7;
        let plane_bytes = full8 / 8;
        let base_out = dst.len();
        dst.resize(base_out + total_bits * plane_bytes, 0);

        // MSB-first bitplanes (plane 0 = MSB of most-significant byte in LE element).
        for i in 0..full8 {
            let byte_idx = i >> 3;
            let bit_shift = 7 - (i & 7);
            let elem_off = (start + i) * elem_bytes;
            for eb in 0..elem_bytes {
                let v = src[elem_off + (elem_bytes - 1 - eb)];
                for b in 0..8 {
                    let bit = (v >> (7 - b)) & 1;
                    if bit != 0 {
                        let plane = eb * 8 + b;
                        dst[base_out + plane * plane_bytes + byte_idx] |= 1u8 << bit_shift;
                    }
                }
            }
        }
        // Tail elements (< 8) stored unshuffled at end of block (standard bitshuffle convention).
        if full8 < count {
            let tail_off = (start + full8) * elem_bytes;
            let tail_len = (count - full8) * elem_bytes;
            dst.extend_from_slice(&src[tail_off..tail_off + tail_len]);
        }
        start += count;
    }
    dst
}

/// Inverse of `bit_shuffle`.
pub fn bit_unshuffle(src: &[u8], n_total: usize, elem_bytes: usize) -> Vec<u8> {
    const BLOCK_BYTES: usize = 8192;
    let total_bits = elem_bytes * 8;
    let elems_per_block = (BLOCK_BYTES / elem_bytes).max(8) & !7;
    let mut dst = vec![0u8; n_total * elem_bytes];

    let mut start = 0usize;
    let mut in_pos = 0usize;
    while start < n_total {
        let count = (n_total - start).min(elems_per_block);
        let full8 = count & !7;
        let plane_bytes = full8 / 8;
        let block_in = &src[in_pos..in_pos + total_bits * plane_bytes];
        in_pos += total_bits * plane_bytes;

        for i in 0..full8 {
            let byte_idx = i >> 3;
            let bit_shift = 7 - (i & 7);
            let elem_off = (start + i) * elem_bytes;
            for eb in 0..elem_bytes {
                let mut byte_val = 0u8;
                for b in 0..8 {
                    let plane = eb * 8 + b;
                    let bit = (block_in[plane * plane_bytes + byte_idx] >> bit_shift) & 1;
                    byte_val |= bit << (7 - b);
                }
                dst[elem_off + (elem_bytes - 1 - eb)] = byte_val;
            }
        }
        if full8 < count {
            let tail_len = (count - full8) * elem_bytes;
            let tail_off = (start + full8) * elem_bytes;
            dst[tail_off..tail_off + tail_len].copy_from_slice(&src[in_pos..in_pos + tail_len]);
            in_pos += tail_len;
        }
        start += count;
    }
    dst
}

pub fn bench_zstd_raw(data: &[u8], level: i32) -> BaselineResult {
    let t0 = Instant::now();
    let enc = zstd::bulk::compress(data, level).expect("zstd compress");
    let enc_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let dec = zstd::bulk::decompress(&enc, data.len()).expect("zstd decompress");
    let dec_s = t1.elapsed().as_secs_f64();
    assert_eq!(dec.len(), data.len());

    BaselineResult {
        bytes: enc.len(),
        encode_secs: enc_s,
        decode_secs: dec_s,
    }
}

pub fn bench_zstd_byte_shuffle(data: &[u8], elem_bytes: usize, level: i32) -> BaselineResult {
    let t0 = Instant::now();
    let shuf = byte_shuffle(data, elem_bytes);
    let enc = zstd::bulk::compress(&shuf, level).expect("zstd compress");
    let enc_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let dec_shuf = zstd::bulk::decompress(&enc, data.len()).expect("zstd decompress");
    let dec = byte_unshuffle(&dec_shuf, elem_bytes);
    let dec_s = t1.elapsed().as_secs_f64();
    assert_eq!(dec.len(), data.len());

    BaselineResult {
        bytes: enc.len(),
        encode_secs: enc_s,
        decode_secs: dec_s,
    }
}

pub fn bench_zstd_bit_shuffle(data: &[u8], elem_bytes: usize, level: i32) -> BaselineResult {
    let n_elems = data.len() / elem_bytes;
    let t0 = Instant::now();
    let shuf = bit_shuffle(data, elem_bytes);
    let enc = zstd::bulk::compress(&shuf, level).expect("zstd compress");
    let enc_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let dec_shuf = zstd::bulk::decompress(&enc, shuf.len()).expect("zstd decompress");
    let dec = bit_unshuffle(&dec_shuf, n_elems, elem_bytes);
    let dec_s = t1.elapsed().as_secs_f64();
    assert_eq!(dec, data, "bit_unshuffle roundtrip mismatch");

    BaselineResult {
        bytes: enc.len(),
        encode_secs: enc_s,
        decode_secs: dec_s,
    }
}

pub fn bench_pco(data: &[u8], dtype: Dtype, level: usize) -> Option<BaselineResult> {
    use pco::standalone::{simple_compress, simple_decompress};
    let cfg = pco::ChunkConfig::default().with_compression_level(level);

    macro_rules! run_pco {
        ($t:ty, $sz:expr) => {{
            let vals: Vec<$t> = data
                .chunks_exact($sz)
                .map(|c| <$t>::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let t0 = Instant::now();
            let enc = simple_compress(&vals, &cfg).ok()?;
            let enc_s = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let dec: Vec<$t> = simple_decompress(&enc).ok()?;
            let dec_s = t1.elapsed().as_secs_f64();
            assert_eq!(dec.len(), vals.len());
            Some(BaselineResult {
                bytes: enc.len(),
                encode_secs: enc_s,
                decode_secs: dec_s,
            })
        }};
    }

    match dtype {
        Dtype::I16 => run_pco!(i16, 2),
        Dtype::U16 => run_pco!(u16, 2),
        Dtype::I32 => run_pco!(i32, 4),
        Dtype::U32 => run_pco!(u32, 4),
        Dtype::I64 => run_pco!(i64, 8),
        Dtype::U64 => run_pco!(u64, 8),
        Dtype::F32 => run_pco!(f32, 4),
        Dtype::F64 => run_pco!(f64, 8),
        Dtype::I8 | Dtype::U8 | Dtype::F16 | Dtype::BF16 | Dtype::IntBits(_) | Dtype::UintBits(_) => None,
    }
}
