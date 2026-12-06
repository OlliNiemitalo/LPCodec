use lpcomp::Dtype;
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

/// Standard bitshuffle across `n` elements of `elem_bytes` bytes (grouped into `8 * elem_bytes` bitplanes).
pub fn bit_shuffle(src: &[u8], elem_bytes: usize) -> Vec<u8> {
    let n = src.len() / elem_bytes;
    let total_bits = elem_bytes * 8;
    let plane_bytes = n.div_ceil(8);
    let mut dst = vec![0u8; total_bits * plane_bytes];
    for i in 0..n {
        let byte_idx = i >> 3;
        let bit_pos = (i & 7) as u8;
        let base = i * elem_bytes;
        for eb in 0..elem_bytes {
            let mut v = src[base + eb];
            for b in 0..8 {
                if (v & 1) != 0 {
                    let plane = eb * 8 + b;
                    dst[plane * plane_bytes + byte_idx] |= 1u8 << bit_pos;
                }
                v >>= 1;
            }
        }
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
    let t0 = Instant::now();
    let shuf = bit_shuffle(data, elem_bytes);
    let enc = zstd::bulk::compress(&shuf, level).expect("zstd compress");
    let enc_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let _dec_shuf = zstd::bulk::decompress(&enc, shuf.len()).expect("zstd decompress");
    let dec_s = t1.elapsed().as_secs_f64();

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
        Dtype::I8 | Dtype::U8 => None,
    }
}
