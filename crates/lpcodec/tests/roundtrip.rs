use lpcodec::bitstream::{BitReader, BitWriter};
use lpcodec::dtype::{
    bf16_bits_to_f64, f16_bits_to_f64, f64_to_bf16_bits, f64_to_f16_bits, int_raw_to_signed,
    read_raw_element, write_raw_element,
};
use lpcodec::float_map::soft_ieee_mul_i64;
use lpcodec::subexp::{
    DualEntropyHist, best_signed_subexp_k, read_rice_esc, read_signed_subexp, read_unsigned_subexp,
    rice_esc_len, sign_extend, signed_bit_depth, signed_subexp_len, write_rice_esc,
    write_signed_subexp, write_unsigned_subexp,
};
use lpcodec::{
    DimPlan, Dtype, Effort, EncodeConfig, LpcodecError, MAGIC, NodataValue, OrderStrategy,
    Tolerance, bitround_buffer, decode_array, encode_array, uniform_dequantize_from_i64,
    uniform_quantize_to_i64,
};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

#[test]
fn subexp_signed_and_unsigned_all_widths() {
    let widths = [1u32, 2, 3, 5, 8, 12, 16, 24, 32, 48, 64];
    for &w in &widths {
        let lo = if w == 64 { i64::MIN } else { -(1i64 << (w - 1)) };
        let hi = if w == 64 { i64::MAX } else { (1i64 << (w - 1)) - 1 };
        let mut vals = vec![0i64, -1, lo, hi];
        if w >= 2 {
            vals.extend_from_slice(&[1, -2]);
        }
        if w >= 4 {
            vals.extend_from_slice(&[3, -4, 7, -8]);
        }
        let mut rng = Rng::new(0x1234_5678 ^ w as u64);
        for _ in 0..20 {
            vals.push(sign_extend(rng.next_u64(), w));
        }
        let ks: Vec<u32> = if w <= 16 {
            (0..w).collect()
        } else {
            vec![0, 1, 3, 7, w / 2, w - 2, w - 1]
        };
        for &k in &ks {
            let mut writer = BitWriter::new();
            let mut expected_bits = 0usize;
            for &v in &vals {
                let d = signed_bit_depth(v).min(w);
                expected_bits += signed_subexp_len(d, k, w) as usize;
                write_signed_subexp(&mut writer, v, k, w);
            }
            assert_eq!(writer.bit_len(), expected_bits, "w={w}, k={k}");
            let buf = writer.finish();
            let mut reader = BitReader::new(&buf);
            for &v in &vals {
                let dec = read_signed_subexp(&mut reader, k, w).expect("decode failed");
                assert_eq!(dec, v, "mismatch w={w}, k={k}, v={v}");
            }
            assert_eq!(reader.bits_read(), expected_bits);

            // Escape-bounded Golomb-Rice round-trip & exact bit length check across all widths 1..=64!
            let mut rwriter = BitWriter::new();
            let mut rexpected = 0usize;
            for &v in &vals {
                rexpected += rice_esc_len(v, k, w) as usize;
                write_rice_esc(&mut rwriter, v, k, w);
            }
            assert_eq!(rwriter.bit_len(), rexpected, "rice len mismatch w={w}, k={k}");
            let rbuf = rwriter.finish();
            let mut rreader = BitReader::new(&rbuf);
            for &v in &vals {
                let dec = read_rice_esc(&mut rreader, k, w).expect("rice decode failed");
                assert_eq!(dec, v, "rice mismatch w={w}, k={k}, v={v}");
            }
            assert_eq!(rreader.bits_read(), rexpected);
        }

        let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
        let uvals = [0u64, 1, 2, 3, 7 & mask, mask >> 1, mask];
        for &k in &ks {
            let mut writer = BitWriter::new();
            for &v in &uvals {
                write_unsigned_subexp(&mut writer, v & mask, k, w);
            }
            let buf = writer.finish();
            let mut reader = BitReader::new(&buf);
            for &v in &uvals {
                let dec = read_unsigned_subexp(&mut reader, k, w).expect("unsigned decode");
                assert_eq!(dec, v & mask);
            }
        }
    }
}

#[test]
fn best_subexp_k_matches_bruteforce() {
    let mut rng = Rng::new(0xdead_beef_cafe);
    for &w in &[4u32, 8, 16, 32, 64] {
        let mut counts = vec![0u64; (w + 1) as usize];
        for c in &mut counts {
            *c = rng.next_u64() % 50;
        }
        let (opt_k, opt_bits) = best_signed_subexp_k(&counts, w, 0);
        let mut bf_bits = u64::MAX;
        for k in 0..w {
            let bits: u64 = counts
                .iter()
                .enumerate()
                .map(|(d, &c)| c * signed_subexp_len(d as u32, k, w) as u64)
                .sum();
            bf_bits = bf_bits.min(bits);
        }
        assert_eq!(opt_bits, bf_bits, "w={w}, opt_k={opt_k}");
    }

    // Verify DualEntropyHist::solve_both matches exact brute force for BOTH Subexp(k) AND Rice(k)+Esc
    // across every width (including tiny widths 1..3 and wide 32/64) and mixed scales + outliers!
    for &w in &[1u32, 2, 3, 4, 8, 16, 32, 64] {
        let mut vals = Vec::new();
        let lo = if w == 64 { i64::MIN } else { -(1i64 << (w - 1)) };
        let hi = if w == 64 { i64::MAX } else { (1i64 << (w - 1)) - 1 };
        vals.extend_from_slice(&[0, -1, lo, hi]);
        for _ in 0..300 {
            let shift = (rng.next_u64() as u32) % w;
            let raw = rng.next_u64() >> (64 - w + shift);
            vals.push(sign_extend(raw, w));
        }
        let mut hist = DualEntropyHist::new(w);
        for &v in &vals {
            hist.push(v);
        }
        let ((sk, sbits), (rk, rbits)) = hist.solve_both();

        let mut bf_sbits = u64::MAX;
        let mut bf_rbits = u64::MAX;
        for k in 0..w {
            let sb: u64 = vals
                .iter()
                .map(|&v| signed_subexp_len(signed_bit_depth(v).min(w), k, w) as u64)
                .sum();
            let rb: u64 = vals.iter().map(|&v| rice_esc_len(v, k, w)).sum();
            bf_sbits = bf_sbits.min(sb);
            bf_rbits = bf_rbits.min(rb);
        }
        assert_eq!(sbits, bf_sbits, "DualEntropyHist Subexp mismatch w={w} sk={sk}");
        assert_eq!(rbits, bf_rbits, "DualEntropyHist Rice+Esc mismatch w={w} rk={rk}");
        let check_rb: u64 = vals.iter().map(|&v| rice_esc_len(v, rk, w)).sum();
        assert_eq!(check_rb, bf_rbits, "DualEntropyHist Rice+Esc rk={rk} not optimal w={w}");
    }
}

#[test]
fn all_integer_dtypes_and_efforts_roundtrip() {
    let shape = [6, 5, 7];
    let n: usize = shape.iter().product();
    let cases: &[(Dtype, NodataValue)] = &[
        (Dtype::I8, NodataValue::from_int(Dtype::I8, -128)),
        (Dtype::U8, NodataValue::from_int(Dtype::U8, 255)),
        (Dtype::I16, NodataValue::from_int(Dtype::I16, -9999)),
        (Dtype::U16, NodataValue::from_int(Dtype::U16, 65535)),
        (Dtype::I32, NodataValue::from_int(Dtype::I32, i32::MAX as i64)),
        (Dtype::U32, NodataValue::None),
        (Dtype::I64, NodataValue::from_int(Dtype::I64, i64::MIN)),
        (Dtype::U64, NodataValue::None),
    ];

    for &(dtype, nodata) in cases {
        let bw = dtype.byte_width();
        let mut raw = vec![0u8; n * bw];
        let mut rng = Rng::new(0x1111_2222 ^ dtype.to_id() as u64);
        for i in 0..n {
            let v: u64 = if i % 7 == 0 {
                match nodata {
                    NodataValue::Bits(b) => b,
                    _ => rng.next_u64(),
                }
            } else if i == 1 {
                0
            } else if i == 2 {
                u64::MAX
            } else {
                ((i as i64 * 17 - 100) + ((rng.next_u64() % 9) as i64 - 4)) as u64
            };
            let off = i * bw;
            raw[off..off + bw].copy_from_slice(&v.to_le_bytes()[..bw]);
        }
        for effort in [Effort::Fast, Effort::Default, Effort::Best] {
            let mut cfg = EncodeConfig::with_effort(effort);
            cfg.nodata = nodata;
            cfg.subchunk_target_elems = 64;
            let (enc, _) = encode_array(&raw, dtype, &shape, &cfg).expect("encode");
            assert_eq!(&enc[0..8], &MAGIC);
            let dec = decode_array(&enc, n).expect("decode");
            assert_eq!(dec.dtype, dtype);
            assert_eq!(dec.shape, shape);
            assert_eq!(dec.data, raw, "roundtrip failed for {dtype:?} {effort:?}");
        }
    }
}

#[test]
fn float_bit_exact_specials_decimal_and_outer_quantizers() {
    // 1. f32 with +-0.0, subnormals, +-Inf, canonical & non-canonical NaNs.
    let shape = [4, 6, 5];
    let n: usize = shape.iter().product();
    let mut f32_bits = Vec::with_capacity(n);
    for i in 0..n {
        let b = match i % 15 {
            0 => 0.0f32.to_bits(),
            1 => (-0.0f32).to_bits(),
            2 => f32::NAN.to_bits(),
            3 => 0x7fc0_1234u32,
            4 => 0xffc0_0001u32,
            5 => 0x7f80_0001u32,
            6 => f32::INFINITY.to_bits(),
            7 => f32::NEG_INFINITY.to_bits(),
            8 => 1u32,
            9 => 0x8000_0001u32,
            _ => (((i as f32) - 40.0) * 0.0025).to_bits(),
        };
        f32_bits.push(b);
    }
    let raw_f32: Vec<u8> = f32_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    for nodata in [NodataValue::None, NodataValue::FloatNaN] {
        let cfg = EncodeConfig {
            nodata,
            subchunk_target_elems: 40,
            ..EncodeConfig::default()
        };
        let (enc, _) = encode_array(&raw_f32, Dtype::F32, &shape, &cfg).unwrap();
        let dec = decode_array(&enc, n).unwrap();
        assert_eq!(dec.data, raw_f32);
    }

    // 2. Verify pure-integer soft_ieee_mul_i64 bit-for-bit against hardware IEEE 754.
    for &scale in &[1e-1f64, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 5e-4, 2.5e-3] {
        let s64 = scale.to_bits();
        let s32 = (scale as f32).to_bits() as u64;
        for q in -2000i64..=2000 {
            assert_eq!(soft_ieee_mul_i64(q, s64, Dtype::F64), ((q as f64) * scale).to_bits());
            assert_eq!(
                soft_ieee_mul_i64(q, s32, Dtype::F32),
                ((q as f32) * (scale as f32)).to_bits() as u64
            );
        }
    }

    // 3. Bit-exact decimal-scaled f64 with NaN, -0.0, and 1-ULP perturbation.
    let mut f64_raw = Vec::with_capacity(128 * 8);
    for i in 0..128 {
        let bits: u64 = if i % 17 == 0 {
            f64::NAN.to_bits()
        } else if i == 5 {
            (-0.0f64).to_bits()
        } else {
            let base = (((i as i64) * 3 - 150) as f64 * 1e-4).to_bits();
            if i == 11 { base.wrapping_add(1) } else { base }
        };
        f64_raw.extend_from_slice(&bits.to_le_bytes());
    }
    let cfg = EncodeConfig {
        nodata: NodataValue::FloatNaN,
        ..EncodeConfig::default()
    };
    let (enc, _) = encode_array(&f64_raw, Dtype::F64, &[8, 16], &cfg).unwrap();
    assert_eq!(decode_array(&enc, 128).unwrap().data, f64_raw);

    // 4. Outer bounded-error helpers: bitround_buffer (clamped at MAX) + uniform_quantize_to_i64.
    let max_vals = [f32::MAX, -f32::MAX, 280.1234f32, f32::NAN, f32::INFINITY];
    let max_raw: Vec<u8> = max_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let rounded = bitround_buffer(&max_raw, Dtype::F32, 8).unwrap();
    let (enc_r, _) = encode_array(&rounded, Dtype::F32, &[5], &cfg).unwrap();
    let dec_r = decode_array(&enc_r, 5).unwrap();
    assert_eq!(dec_r.data, rounded);
    for i in 0..3 {
        let g = f32::from_le_bytes(dec_r.data[i * 4..i * 4 + 4].try_into().unwrap());
        assert!(g.is_finite());
    }
    assert!(f32::from_le_bytes(dec_r.data[12..16].try_into().unwrap()).is_nan());
    assert!(f32::from_le_bytes(dec_r.data[16..20].try_into().unwrap()).is_infinite());

    let smooth: Vec<f32> = (0..64)
        .map(|i| if i == 7 { f32::NAN } else { 100.0 + i as f32 * 0.13 })
        .collect();
    let smooth_raw: Vec<u8> = smooth.iter().flat_map(|v| v.to_le_bytes()).collect();
    let q_bytes = uniform_quantize_to_i64(&smooth_raw, Dtype::F32, NodataValue::FloatNaN, 0.01).unwrap();
    let cfg_q = EncodeConfig {
        nodata: NodataValue::from_int(Dtype::I64, i64::MIN),
        ..EncodeConfig::default()
    };
    let (enc_q, _) = encode_array(&q_bytes, Dtype::I64, &[8, 8], &cfg_q).unwrap();
    let dec_q = decode_array(&enc_q, 64).unwrap();
    let recon = uniform_dequantize_from_i64(&dec_q.data, Dtype::F32, NodataValue::FloatNaN, 0.01).unwrap();
    for i in 0..64 {
        let g = f32::from_le_bytes(recon[i * 4..i * 4 + 4].try_into().unwrap());
        if smooth[i].is_nan() {
            assert!(g.is_nan());
        } else {
            assert!((g - smooth[i]).abs() <= 0.0051);
        }
    }
}

#[test]
fn flattenings_edge_shapes_and_untrusted_safety() {
    // 1. All contiguous flattenings on 4D with nodata.
    let shape = [3, 4, 5, 4];
    let n: usize = shape.iter().product();
    let raw: Vec<u8> = (0..n)
        .map(|i| if i % 19 == 0 { -9999i16 } else { ((i as i32 * 31) % 2000 - 1000) as i16 })
        .flat_map(|v| v.to_le_bytes())
        .collect();
    for plan in DimPlan::contiguous_flattenings(4) {
        let cfg = EncodeConfig {
            nodata: NodataValue::from_int(Dtype::I16, -9999),
            order_strategy: OrderStrategy::Fixed(plan),
            subchunk_target_elems: 120,
            ..EncodeConfig::default()
        };
        let (enc, _) = encode_array(&raw, Dtype::I16, &shape, &cfg).unwrap();
        assert_eq!(decode_array(&enc, n).unwrap().data, raw);
    }

    // 2. Smooth quadratic curve (exact 2nd-order difference).
    let qn = 1024usize;
    let qraw: Vec<u8> = (0..qn)
        .map(|i| {
            if (400..410).contains(&i) {
                i32::MAX
            } else {
                let t = i as i64;
                let jump = if i >= 512 { -5_000_000 } else { 0 };
                (400_000_000 + t * 5000 + (t * t) / 16 + jump) as i32
            }
        })
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let qcfg = EncodeConfig {
        nodata: NodataValue::from_int(Dtype::I32, i32::MAX as i64),
        ..EncodeConfig::default()
    };
    let (qenc, _) = encode_array(&qraw, Dtype::I32, &[qn], &qcfg).unwrap();
    assert_eq!(decode_array(&qenc, qn).unwrap().data, qraw);
    assert!(qraw.len() / qenc.len() >= 8);

    // 3. Zero-dim crafted header & tile-bomb DoS protection + truncation & bitflip fuzzing.
    let mut w = BitWriter::new();
    w.write_aligned_bytes(&MAGIC);
    w.write_bits(Dtype::I16.to_id() as u64, 4);
    w.write_bits(4, 4);
    w.write_bits(0, 2);
    w.write_bits(0, 32);
    w.write_bits(0xffff_ffff, 32);
    w.write_bits(0xffff_ffff, 32);
    w.write_bits(0xffff_ffff, 32);
    for _ in 0..4 {
        w.write_bits(1, 32);
    }
    for d in 0..4 {
        w.write_bits(d, 4);
    }
    w.write_bits(4, 4);
    for _ in 0..4 {
        w.write_bits(1, 4);
    }
    assert!(decode_array(&w.finish(), 1024).unwrap().data.is_empty());

    let mut w2 = BitWriter::new();
    w2.write_aligned_bytes(&MAGIC);
    w2.write_bits(Dtype::U8.to_id() as u64, 4);
    w2.write_bits(1, 4);
    w2.write_bits(0, 2);
    w2.write_bits(100_000, 32);
    w2.write_bits(1, 32);
    w2.write_bits(0, 4);
    w2.write_bits(1, 4);
    w2.write_bits(1, 4);
    assert!(matches!(
        decode_array(&w2.finish(), 1_000_000),
        Err(LpcodecError::TruncatedInput)
    ));

    assert!(matches!(
        decode_array(&qenc, 10),
        Err(LpcodecError::ElementLimitExceeded { .. })
    ));
    for cut in 0..qenc.len() {
        let _ = decode_array(&qenc[..cut], 4096);
    }
    let mut rng = Rng::new(0xface_b00c);
    for _ in 0..200 {
        let mut bad = qenc.clone();
        let idx = (rng.next_u64() as usize) % bad.len();
        bad[idx] ^= (rng.next_u64() as u8) | 1;
        let _ = decode_array(&bad, 4096);
    }
}

#[test]
fn f16_and_bf16_exhaustive_all_65536_bit_patterns_and_directory_safety() {
    // Every single 16-bit IEEE 754 binary16 and bfloat16 bit pattern (all 65,536 values:
    // normals, subnormals, ±0, ±Inf, and all quiet/signaling/payload NaNs) round-trips bit-exact!
    let mut all16 = Vec::with_capacity(65536 * 2);
    for bits in 0u16..=u16::MAX {
        all16.extend_from_slice(&bits.to_le_bytes());
    }
    let shape = [256usize, 256usize];
    for dtype in [Dtype::F16, Dtype::BF16] {
        for nodata in [NodataValue::None, NodataValue::FloatNaN] {
            let cfg = EncodeConfig {
                nodata,
                subchunk_target_elems: 4096, // exercises multi-subchunk directory (16 sub-chunks)
                ..EncodeConfig::default()
            };
            let (enc, st) = encode_array(&all16, dtype, &shape, &cfg).unwrap();
            assert_eq!(st.num_subchunks, 16);
            let dec = decode_array(&enc, 65536).unwrap();
            assert_eq!(dec.dtype, dtype);
            assert_eq!(dec.shape, shape);
            assert_eq!(dec.data, all16);
        }

        // Smooth physical 2D field in F16 / BF16 compresses well AND bitround works.
        let mut smooth = Vec::with_capacity(64 * 64 * 2);
        for y in 0..64 {
            for x in 0..64 {
                let v = 270.0 + 0.1 * (y as f64) + 0.05 * (x as f64);
                let b = if dtype == Dtype::F16 {
                    lpcodec::dtype::f64_to_f16_bits(v)
                } else {
                    lpcodec::dtype::f64_to_bf16_bits(v)
                };
                smooth.extend_from_slice(&b.to_le_bytes());
            }
        }
        let (enc_s, _) = encode_array(&smooth, dtype, &[64, 64], &EncodeConfig::default()).unwrap();
        assert_eq!(decode_array(&enc_s, 4096).unwrap().data, smooth);
        assert!(enc_s.len() * 3 < smooth.len());

        let br = bitround_buffer(&smooth, dtype, 4).unwrap();
        let (enc_br, _) = encode_array(&br, dtype, &[64, 64], &EncodeConfig::default()).unwrap();
        assert_eq!(decode_array(&enc_br, 4096).unwrap().data, br);
        assert!(enc_br.len() <= enc_s.len());
    }

    // Crafted multi-subchunk header with zero-length directory entry must fail cleanly (no panic).
    let mut bad_dir = BitWriter::new();
    bad_dir.write_aligned_bytes(&MAGIC);
    bad_dir.write_bits(Dtype::U8.to_id() as u64, 4);
    bad_dir.write_bits(1, 4);
    bad_dir.write_bits(0, 2);
    bad_dir.write_bits(8, 32); // shape = [8]
    bad_dir.write_bits(4, 32); // sc_shape = [4] -> 2 sub-chunks
    bad_dir.write_bits(0, 4);
    bad_dir.write_bits(1, 4);
    bad_dir.write_bits(1, 4);
    bad_dir.write_bit(false); // u16 directory
    let mut raw = bad_dir.finish();
    raw.extend_from_slice(&0u16.to_le_bytes());
    raw.extend_from_slice(&5u16.to_le_bytes());
    raw.extend_from_slice(&[0u8; 8]);
    assert!(matches!(
        decode_array(&raw, 64),
        Err(LpcodecError::InvalidHeader(_))
    ));

    // FloatNaN nodata on an integer dtype must be rejected.
    let mut bad_nd = BitWriter::new();
    bad_nd.write_aligned_bytes(&MAGIC);
    bad_nd.write_bits(Dtype::I16.to_id() as u64, 4);
    bad_nd.write_bits(1, 4);
    bad_nd.write_bits(2, 2); // FloatNaN on I16!
    bad_nd.write_bits(4, 32);
    assert!(matches!(
        decode_array(&bad_nd.finish(), 64),
        Err(LpcodecError::InvalidHeader(_))
    ));
}

#[test]
fn native_tolerance_absolute_and_relative_error_bounds_all_12_dtypes() {
    let mut rng = Rng::new(0x701e_a0ce);
    let shape = [32usize, 32usize];
    let n = 32 * 32;

    // 1. All 8 integer dtypes with `Tolerance::Absolute` (including extremes, zero, and nodata).
    let int_cases: &[(Dtype, f64)] = &[
        (Dtype::I8, 2.0),
        (Dtype::U8, 3.5),
        (Dtype::I16, 15.0),
        (Dtype::U16, 25.0),
        (Dtype::I32, 500.0),
        (Dtype::U32, 1000.0),
        (Dtype::I64, 10_000.0),
        (Dtype::U64, 10_000.0),
    ];
    for &(dtype, max_err) in int_cases {
        let bw = dtype.byte_width();
        let mut raw = vec![0u8; n * bw];
        let nd = NodataValue::from_int(dtype, if dtype.is_unsigned_int() { 255 } else { -128 });
        for y in 0..32 {
            for x in 0..32 {
                let idx = y * 32 + x;
                let r = if idx == 0 {
                    0u64 // exact zero must remain exact zero!
                } else if idx == 7 {
                    match nd {
                        NodataValue::Bits(b) => b,
                        _ => 0,
                    }
                } else {
                    let base =
                        (y as i64) * 3 + (x as i64) * 2 + ((rng.next_u64() % 10) as i64 - 5);
                    let scaled = base * (max_err as i64).max(1);
                    if dtype.is_unsigned_int() {
                        (scaled.unsigned_abs()) & if bw == 8 { u64::MAX } else { (1u64 << (bw * 8)) - 1 }
                    } else {
                        lpcodec::dtype::int_signed_to_raw(dtype, scaled)
                    }
                };
                write_raw_element(&mut raw, dtype, idx, r);
            }
        }
        let cfg = EncodeConfig {
            nodata: nd,
            tolerance: Tolerance::Absolute { max_error: max_err },
            ..EncodeConfig::default()
        };
        let (enc_tol, _) = encode_array(&raw, dtype, &shape, &cfg).unwrap();
        let dec = decode_array(&enc_tol, n).unwrap();
        assert_eq!(dec.dtype, dtype);
        assert_eq!(dec.shape, shape);

        // Verify strict per-element error bound & exact nodata preservation.
        for i in 0..n {
            let r0 = read_raw_element(&raw, dtype, i);
            let r1 = read_raw_element(&dec.data, dtype, i);
            if nd.is_nodata_raw(dtype, r0) {
                assert_eq!(r1, r0, "nodata corrupted on {:?}", dtype);
            } else if dtype.is_unsigned_int() {
                let diff = r1.abs_diff(r0) as f64;
                assert!(
                    diff <= max_err,
                    "{:?} idx={} r0={} r1={} diff={} > {}",
                    dtype,
                    i,
                    r0,
                    r1,
                    diff,
                    max_err
                );
            } else {
                let v0 = int_raw_to_signed(dtype, r0) as i128;
                let v1 = int_raw_to_signed(dtype, r1) as i128;
                let diff = (v1 - v0).abs() as f64;
                assert!(
                    diff <= max_err,
                    "{:?} idx={} v0={} v1={} diff={} > {}",
                    dtype,
                    i,
                    v0,
                    v1,
                    diff,
                    max_err
                );
            }
        }

        // Tolerance::Relative must be cleanly rejected on integer dtypes.
        let bad_cfg = EncodeConfig {
            tolerance: Tolerance::Relative { keepbits: 5 },
            ..EncodeConfig::default()
        };
        assert!(encode_array(&raw, dtype, &shape, &bad_cfg).is_err());
    }

    // 2. All 4 float dtypes with `Tolerance::Absolute` and `Tolerance::Relative`,
    //    including ±0.0, ±Inf, non-canonical NaNs, and smooth + noisy values.
    let float_cases: &[(Dtype, f64, u32)] = &[
        (Dtype::F16, 0.25, 5),
        (Dtype::BF16, 0.5, 4),
        (Dtype::F32, 0.01, 7),
        (Dtype::F64, 0.005, 9),
    ];
    for &(dtype, max_err, keepbits) in float_cases {
        let bw = dtype.byte_width();
        let mut raw = vec![0u8; n * bw];
        let to_raw = |v: f64| -> u64 {
            match dtype {
                Dtype::F16 => f64_to_f16_bits(v) as u64,
                Dtype::BF16 => f64_to_bf16_bits(v) as u64,
                Dtype::F32 => (v as f32).to_bits() as u64,
                Dtype::F64 => v.to_bits(),
                _ => 0,
            }
        };
        let to_f64 = |r: u64| -> f64 {
            match dtype {
                Dtype::F16 => f16_bits_to_f64(r as u16),
                Dtype::BF16 => bf16_bits_to_f64(r as u16),
                Dtype::F32 => f32::from_bits(r as u32) as f64,
                Dtype::F64 => f64::from_bits(r),
                _ => 0.0,
            }
        };

        for y in 0..32 {
            for x in 0..32 {
                let idx = y * 32 + x;
                let r = if idx == 3 {
                    // Non-canonical NaN payload!
                    match dtype {
                        Dtype::F16 => 0x7E2A,
                        Dtype::BF16 => 0x7FD5,
                        Dtype::F32 => 0x7FC1_2345,
                        Dtype::F64 => 0x7FF8_0000_1234_5678,
                        _ => 0,
                    }
                } else if idx == 5 {
                    to_raw(f64::INFINITY)
                } else if idx == 6 {
                    to_raw(f64::NEG_INFINITY)
                } else if idx == 8 {
                    to_raw(-0.0)
                } else {
                    let v = -10.0
                        + 0.4 * (y as f64)
                        + 0.25 * (x as f64)
                        + (((rng.next_u64() % 1000) as f64) - 500.0) * 1e-4;
                    to_raw(v)
                };
                write_raw_element(&mut raw, dtype, idx, r);
            }
        }

        // Absolute tolerance check.
        let cfg_abs = EncodeConfig {
            nodata: NodataValue::FloatNaN,
            tolerance: Tolerance::Absolute { max_error: max_err },
            ..EncodeConfig::default()
        };
        let (enc_abs, _) = encode_array(&raw, dtype, &shape, &cfg_abs).unwrap();
        let dec_abs = decode_array(&enc_abs, n).unwrap();
        assert_eq!(dec_abs.dtype, dtype);
        for i in 0..n {
            let r0 = read_raw_element(&raw, dtype, i);
            let r1 = read_raw_element(&dec_abs.data, dtype, i);
            let v0 = to_f64(r0);
            let v1 = to_f64(r1);
            if !v0.is_finite() {
                assert_eq!(r1, r0, "{:?} non-finite idx={}", dtype, i);
            } else {
                let err = (v1 - v0).abs();
                assert!(
                    err <= max_err,
                    "{:?} abs idx={} v0={} v1={} err={} > {}",
                    dtype,
                    i,
                    v0,
                    v1,
                    err,
                    max_err
                );
            }
        }

        // Relative tolerance check (including exact tight bound 1/(2^(p+1)+1)).
        let cfg_rel = EncodeConfig {
            nodata: NodataValue::FloatNaN,
            tolerance: Tolerance::Relative { keepbits },
            ..EncodeConfig::default()
        };
        let (enc_rel, _) = encode_array(&raw, dtype, &shape, &cfg_rel).unwrap();
        let dec_rel = decode_array(&enc_rel, n).unwrap();
        let rel_bound = 1.0 / ((1u64 << (keepbits + 1)) as f64 + 1.0) * (1.0 + 1e-6);
        for i in 0..n {
            let r0 = read_raw_element(&raw, dtype, i);
            let r1 = read_raw_element(&dec_rel.data, dtype, i);
            let v0 = to_f64(r0);
            let v1 = to_f64(r1);
            if !v0.is_finite() || v0 == 0.0 {
                assert_eq!(r1, r0, "{:?} special idx={}", dtype, i);
            } else {
                let rel = (v1 - v0).abs() / v0.abs();
                assert!(
                    rel <= rel_bound,
                    "{:?} rel idx={} v0={} v1={} rel={} > {}",
                    dtype,
                    i,
                    v0,
                    v1,
                    rel,
                    rel_bound
                );
            }
        }
    }

    // 3. Regression tests for the 5 LSB-audit fixes:
    //    (a) Exact tight `relative_max_error` / `relative_db` including `keepbits = 0`:
    assert_eq!(Tolerance::relative_max_error(1.0 / 3.0), Tolerance::Relative { keepbits: 0 });
    assert_eq!(Tolerance::relative_max_error(0.20), Tolerance::Relative { keepbits: 1 });
    assert_eq!(Tolerance::relative_db(0.5), Tolerance::Relative { keepbits: 2 });
    assert_eq!(Tolerance::relative_db(1.5), Tolerance::Relative { keepbits: 0 });

    //    (b) Subnormal relative error bound + `keepbits = 0` across F16/BF16/F32/F64:
    for dtype in [Dtype::F16, Dtype::BF16, Dtype::F32, Dtype::F64] {
        let m = match dtype {
            Dtype::F16 => 10u32,
            Dtype::BF16 => 7,
            Dtype::F32 => 23,
            Dtype::F64 => 52,
            _ => 0,
        };
        let to_f64 = |r: u64| -> f64 {
            match dtype {
                Dtype::F16 => f16_bits_to_f64(r as u16),
                Dtype::BF16 => bf16_bits_to_f64(r as u16),
                Dtype::F32 => f32::from_bits(r as u32) as f64,
                Dtype::F64 => f64::from_bits(r),
                _ => 0.0,
            }
        };
        let subnormals: Vec<u64> = vec![
            1,
            3,
            (1u64 << (m - 1)) - 1,
            1u64 << (m - 1),
            (1u64 << m) - 1,
            (1u64 << (dtype.bit_width() - 1)) | 1,
            (1u64 << (dtype.bit_width() - 1)) | ((1u64 << m) - 1),
        ];
        for kb in [0u32, 1, 2, 4] {
            let bound = 1.0 / ((1u64 << (kb + 1)) as f64 + 1.0) * (1.0 + 1e-6);
            for &r in &subnormals {
                let r_hat = lpcodec::bitround_raw(dtype, r, kb);
                let x = to_f64(r);
                let x_hat = to_f64(r_hat);
                assert!(x_hat != 0.0, "subnormal underflowed to 0 for {:?} kb={}", dtype, kb);
                let rel = (x_hat - x).abs() / x.abs();
                assert!(rel <= bound, "subnormal {:?} kb={} rel={} > {}", dtype, kb, rel, bound);
            }
        }
    }

    //    (c) Decimal midpoint crack regression (`float64` `1e-4` grid with `max_error = 0.002`
    //        including `-0.034`, plus overly fine `max_error = 2e-5` never worse than Lossless):
    let mut ssh_bytes = Vec::with_capacity(2048 * 8);
    for i in 0..2048i64 {
        let noise = ((rng.next_u64() % 101) as i64) - 50;
        let v = if i % 17 == 0 {
            -340.0 * 1e-4 // exact -0.034 decimal midpoint!
        } else {
            (-340 + (i % 120) - 60 + noise) as f64 * 1e-4
        };
        ssh_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let (enc_ll, _) = encode_array(&ssh_bytes, Dtype::F64, &[32, 64], &EncodeConfig::default()).unwrap();
    let cfg_mid = EncodeConfig {
        tolerance: Tolerance::Absolute { max_error: 0.002 },
        ..EncodeConfig::default()
    };
    let (enc_mid, _) = encode_array(&ssh_bytes, Dtype::F64, &[32, 64], &cfg_mid).unwrap();
    let dec_mid = decode_array(&enc_mid, 2048).unwrap();
    for i in 0..2048 {
        let v0 = f64::from_bits(read_raw_element(&ssh_bytes, Dtype::F64, i));
        let v1 = f64::from_bits(read_raw_element(&dec_mid.data, Dtype::F64, i));
        assert!((v1 - v0).abs() <= 0.002);
    }
    assert!(
        enc_mid.len() * 2 < enc_ll.len(),
        "midpoint crack leaked ULP bits: mid={} vs ll={}",
        enc_mid.len(),
        enc_ll.len()
    );

    let cfg_fine = EncodeConfig {
        tolerance: Tolerance::Absolute { max_error: 2e-5 },
        ..EncodeConfig::default()
    };
    let (enc_fine, _) = encode_array(&ssh_bytes, Dtype::F64, &[32, 64], &cfg_fine).unwrap();
    assert!(
        enc_fine.len() <= enc_ll.len(),
        "fine Absolute regressed vs Lossless: fine={} > ll={}",
        enc_fine.len(),
        enc_ll.len()
    );
}

#[test]
fn verified_end_to_end_lossless_witness_all_modes_and_dtypes() {
    // Exercises `encode_then_decode_lossless_verified` (whose unwrapped `decode_array`
    // and bit-exact equality `dec.data == data` are machine-checked by Verus) across
    // 0D, zero-dim, 1D–4D shapes, all 4 sub-chunk modes, all 3 efforts, and int/float dtypes.
    let (_, dec_0d) = lpcodec::encode_then_decode_lossless_verified(
        &42i16.to_le_bytes(),
        Dtype::I16,
        &[],
        &EncodeConfig::default(),
        1,
    )
    .unwrap();
    assert_eq!(dec_0d.data, 42i16.to_le_bytes());

    let (_, dec_empty) = lpcodec::encode_then_decode_lossless_verified(
        &[],
        Dtype::F32,
        &[4, 0, 7],
        &EncodeConfig::default(),
        0,
    )
    .unwrap();
    assert!(dec_empty.data.is_empty());

    let shape = [6usize, 9, 7, 3];
    let n: usize = shape.iter().product();
    let mut f64_bytes = Vec::with_capacity(n * 8);
    for i in 0..n {
        let v: u64 = if i < 63 {
            0x7ff8_0000_0000_0000 // ALL_NODATA tile
        } else if i < 126 {
            (12.5f64).to_bits() // CONSTANT tile
        } else if i % 29 == 0 {
            0x7ff8_0000_0000_0123 // non-canonical payload NaN
        } else {
            (((i as i64) - 500) as f64 * 1e-4).to_bits() // DecimalScale + LP
        };
        f64_bytes.extend_from_slice(&v.to_le_bytes());
    }
    for effort in [Effort::Fast, Effort::Default, Effort::Best] {
        let mut cfg = EncodeConfig::with_effort(effort);
        cfg.nodata = NodataValue::FloatNaN;
        cfg.subchunk_shape = Some(vec![2, 3, 7, 3]);
        let (_enc, dec) =
            lpcodec::encode_then_decode_lossless_verified(&f64_bytes, Dtype::F64, &shape, &cfg, n)
                .unwrap();
        assert_eq!(dec.dtype, Dtype::F64);
        assert_eq!(dec.shape, shape);
        assert_eq!(dec.data, f64_bytes);
    }
}


