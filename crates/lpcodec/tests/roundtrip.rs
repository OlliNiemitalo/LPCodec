use lpcodec::{
    DimPlan, Dtype, Effort, EncodeConfig, LpcodecError, MAGIC, NodataValue, OrderStrategy,
    Tolerance, bitround_buffer, decode_array, decode_one_subchunk, encode_array,
    encode_then_decode_lossless_verified, int_raw_to_signed, int_signed_to_raw,
    parse_chunk_directory, read_raw_element_checked, write_raw_element_checked,
};

fn f16_bits_to_f64(raw: u16) -> f64 {
    let sign = (raw >> 15) as u64;
    let exp = ((raw >> 10) & 0x1F) as u32;
    let mant = (raw & 0x03FF) as u64;
    if exp == 0 {
        if mant == 0 {
            return f64::from_bits(sign << 63);
        }
        let v = (mant as f64) * 5.960_464_477_539_063e-8;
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

fn f64_to_f16_bits(v: f64) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 63) as u16) << 15;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp == 0x7FF {
        return if mant == 0 { sign | 0x7C00 } else { sign | 0x7E00 };
    }
    let unbiased = exp - 1023;
    if unbiased > 15 {
        return sign | 0x7C00;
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
            return if e_next >= 0x1F { sign | 0x7C00 } else { sign | (e_next << 10) };
        }
        return sign | (e16 << 10) | (m16 as u16);
    }
    if unbiased < -25 {
        return sign;
    }
    let full_m = (1u64 << 52) | mant;
    let shift = (-14 - unbiased + 42) as u32;
    let shifted = full_m >> shift;
    let rem = full_m & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    let round_up = rem > half || (rem == half && (shifted & 1) == 1);
    let m16 = shifted + (round_up as u64);
    sign | (m16 as u16)
}

fn bf16_bits_to_f64(raw: u16) -> f64 {
    f32::from_bits((raw as u32) << 16) as f64
}

fn f64_to_bf16_bits(v: f64) -> u16 {
    let f = v as f32;
    let b = f.to_bits();
    if (b & 0x7F80_0000) == 0x7F80_0000 && (b & 0x007F_FFFF) != 0 {
        return ((b >> 16) as u16) | 0x0040;
    }
    let lsb = (b >> 16) & 1;
    let rounded = b.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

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

    // 2. Bit-exact decimal-scaled f64 with NaN, -0.0, and 1-ULP perturbation.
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

    // 4. Verified bitround_buffer (clamped at MAX_FINITE) + native Tolerance::Absolute.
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
    let cfg_abs = EncodeConfig {
        nodata: NodataValue::FloatNaN,
        tolerance: Tolerance::Absolute { max_error: 0.005 },
        ..EncodeConfig::default()
    };
    let (enc_q, _) = encode_array(&smooth_raw, Dtype::F32, &[8, 8], &cfg_abs).unwrap();
    let dec_q = decode_array(&enc_q, 64).unwrap();
    for i in 0..64 {
        let g = f32::from_le_bytes(dec_q.data[i * 4..i * 4 + 4].try_into().unwrap());
        if smooth[i].is_nan() {
            assert!(g.is_nan());
        } else {
            assert!((g - smooth[i]).abs() <= 0.005);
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

    // 3. Element-limit enforcement, truncation & bitflip fuzzing.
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
                    f64_to_f16_bits(v)
                } else {
                    f64_to_bf16_bits(v)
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
                        int_signed_to_raw(dtype, scaled)
                    }
                };
                write_raw_element_checked(&mut raw, dtype, idx, r).unwrap();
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
            let r0 = read_raw_element_checked(&raw, dtype, i).unwrap();
            let r1 = read_raw_element_checked(&dec.data, dtype, i).unwrap();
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
                write_raw_element_checked(&mut raw, dtype, idx, r).unwrap();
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
            let r0 = read_raw_element_checked(&raw, dtype, i).unwrap();
            let r1 = read_raw_element_checked(&dec_abs.data, dtype, i).unwrap();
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
            let r0 = read_raw_element_checked(&raw, dtype, i).unwrap();
            let r1 = read_raw_element_checked(&dec_rel.data, dtype, i).unwrap();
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

    // 3. Regression tests for the LSB-audit & conservative tolerance-constructor fixes:
    //    (a) Exact conservative `relative_max_error` / `relative_db` thresholds + end-to-end
    //        verification against worst-case inputs (including downward dB rounding & exact ULP cliffs):
    assert_eq!(Tolerance::relative_max_error(0.34), Tolerance::Relative { keepbits: 0 });
    // `1.0_f64 / 3.0_f64 < 1/3` mathematically, and `bitround(1.5, 0) = 2.0` has exact error `1/3`,
    // so `1.0 / 3.0` must conservatively step up to `keepbits = 1` (`eps_max = 1/5`).
    assert_eq!(Tolerance::relative_max_error(1.0 / 3.0), Tolerance::Relative { keepbits: 1 });
    assert_eq!(Tolerance::relative_max_error(0.20), Tolerance::Relative { keepbits: 1 });
    // `0.19999999999999998_f64 < 1/5` must NOT pick `keepbits = 1` (which rounds `1.25 -> 1.0` with error `1/5`).
    assert_eq!(
        Tolerance::relative_max_error(0.19999999999999998),
        Tolerance::Relative { keepbits: 2 }
    );
    assert_eq!(Tolerance::relative_max_error(1e-20), Tolerance::Lossless);

    // Worst-case dB error at `keepbits = p` is downward `10 * log10(1 + 2^(-p - 1))`:
    // `p = 0 -> 1.7609 dB`, `p = 1 -> 0.9691 dB`, `p = 2 -> 0.5115 dB`, `p = 3 -> 0.2633 dB`.
    assert_eq!(Tolerance::relative_db(1.77), Tolerance::Relative { keepbits: 0 });
    assert_eq!(Tolerance::relative_db(1.5), Tolerance::Relative { keepbits: 1 });
    assert_eq!(Tolerance::relative_db(0.5), Tolerance::Relative { keepbits: 3 });
    assert_eq!(Tolerance::relative_db(1e-20), Tolerance::Lossless);

    // End-to-end verification of the exact reviewer reproductions (`1.49` at `1.5 dB`,
    // `1.124` at `0.5 dB`, and `1.25` at `0.19999999999999998` relative):
    for &(max_db, probe) in &[(1.5f64, 1.49f64), (0.5f64, 1.124f64), (1.77f64, 1.4999f64)] {
        let cfg = EncodeConfig {
            tolerance: Tolerance::relative_db(max_db),
            ..EncodeConfig::default()
        };
        let (enc, _) = encode_array(&probe.to_le_bytes(), Dtype::F64, &[1], &cfg).unwrap();
        let dec = decode_array(&enc, 1).unwrap();
        let recon = f64::from_le_bytes(dec.data.try_into().unwrap());
        let db_err = (10.0 * (recon / probe).log10()).abs();
        assert!(
            db_err <= max_db,
            "relative_db({max_db}) violated on {probe} -> {recon}: {db_err} dB > {max_db} dB"
        );
    }
    {
        let req_rel = 0.19999999999999998f64;
        let probe = 1.25f64;
        let cfg = EncodeConfig {
            tolerance: Tolerance::relative_max_error(req_rel),
            ..EncodeConfig::default()
        };
        let (enc, _) = encode_array(&probe.to_le_bytes(), Dtype::F64, &[1], &cfg).unwrap();
        let dec = decode_array(&enc, 1).unwrap();
        let recon = f64::from_le_bytes(dec.data.try_into().unwrap());
        let rel_err = (recon - probe).abs() / probe.abs();
        assert!(
            rel_err <= req_rel,
            "relative_max_error({req_rel}) violated on {probe} -> {recon}: {rel_err} > {req_rel}"
        );
    }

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
        let v0 = f64::from_bits(read_raw_element_checked(&ssh_bytes, Dtype::F64, i).unwrap());
        let v1 = f64::from_bits(read_raw_element_checked(&dec_mid.data, Dtype::F64, i).unwrap());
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

    //    (d) Phase 4 audit regression 1: unsigned `int_step` centering when `max_qu == 2^b - 1`
    //        (previously `raw = MAX` overflowed signed `b`-bit two's complement to `-2^(b-1)` -> `0`!):
    //        - `U8` with `max_error = 8.0` -> `int_step = 17`, `max_qu = 15 = 2^4 - 1`
    //        - `U16` with `max_error = 516.0` -> `int_step = 1033`, `max_qu = 63 = 2^6 - 1`
    let u8_edge: Vec<u8> = (0u8..=255u8).collect();
    let cfg_u8 = EncodeConfig {
        tolerance: Tolerance::Absolute { max_error: 8.0 },
        ..EncodeConfig::default()
    };
    let (enc_u8, _) = encode_array(&u8_edge, Dtype::U8, &[16, 16], &cfg_u8).unwrap();
    let dec_u8 = decode_array(&enc_u8, 256).unwrap();
    for i in 0..256 {
        let r0 = u8_edge[i];
        let r1 = dec_u8.data[i];
        assert!(
            r1.abs_diff(r0) <= 8,
            "U8 max_qu=2^b-1 regression at {r0}: decoded {r1} (diff {})",
            r1.abs_diff(r0)
        );
    }
    assert_eq!(dec_u8.data[0], 0);
    assert_eq!(dec_u8.data[255], 255);

    let mut u16_edge = Vec::with_capacity(64 * 2);
    for i in 0..64u16 {
        let v = if i == 0 {
            0u16
        } else if i == 63 {
            65535u16
        } else {
            i.saturating_mul(1033)
        };
        u16_edge.extend_from_slice(&v.to_le_bytes());
    }
    let cfg_u16 = EncodeConfig {
        tolerance: Tolerance::Absolute { max_error: 516.0 },
        ..EncodeConfig::default()
    };
    let (enc_u16, _) = encode_array(&u16_edge, Dtype::U16, &[8, 8], &cfg_u16).unwrap();
    let dec_u16 = decode_array(&enc_u16, 64).unwrap();
    for i in 0..64 {
        let r0 = read_raw_element_checked(&u16_edge, Dtype::U16, i).unwrap();
        let r1 = read_raw_element_checked(&dec_u16.data, Dtype::U16, i).unwrap();
        assert!(
            r1.abs_diff(r0) <= 516,
            "U16 max_qu=2^b-1 regression at idx={i} r0={r0}: decoded r1={r1} (diff {})",
            r1.abs_diff(r0)
        );
    }

    //    (e) Phase 4 audit regression 2: `bitround_raw` & `Tolerance::Relative` near `MAX_FINITE`
    //        must strictly obey `|x_hat - x| / |x| <= 1 / (2^(keepbits + 1) + 1)` across all 4 float dtypes!
    for &(dtype, max_finite_raw) in &[
        (Dtype::F16, 0x7BFFu64),
        (Dtype::BF16, 0x7F7Fu64),
        (Dtype::F32, f32::MAX.to_bits() as u64),
        (Dtype::F64, f64::MAX.to_bits()),
    ] {
        let to_f64 = |r: u64| -> f64 {
            match dtype {
                Dtype::F16 => f16_bits_to_f64(r as u16),
                Dtype::BF16 => bf16_bits_to_f64(r as u16),
                Dtype::F32 => f32::from_bits(r as u32) as f64,
                Dtype::F64 => f64::from_bits(r),
                _ => 0.0,
            }
        };
        let sign_bit = 1u64 << (dtype.bit_width() - 1);
        for kb in [0u32, 1, 2, 3] {
            let tight_bound = 1.0 / ((1u64 << (kb + 1)) as f64 + 1.0);
            for raw_val in [max_finite_raw, max_finite_raw | sign_bit, max_finite_raw - 1] {
                let r_hat = lpcodec::bitround_raw(dtype, raw_val, kb);
                let x = to_f64(raw_val);
                let x_hat = to_f64(r_hat);
                assert!(x_hat.is_finite(), "{dtype:?} kb={kb} overflowed to Inf");
                let rel = (x_hat - x).abs() / x.abs();
                assert!(
                    rel <= tight_bound,
                    "{dtype:?} MAX_FINITE kb={kb}: x={x} x_hat={x_hat} rel={rel} > tight_bound={tight_bound}"
                );
            }
        }
    }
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

    // Phase 1 boundary checks: public functions reject invalid inputs with Err instead of panicking.
    let plan_3d = DimPlan::identity(3);
    assert_eq!(plan_3d.perm(), &[0, 1, 2]);
    assert_eq!(plan_3d.groups(), &[1, 1, 1]);
    assert!(matches!(
        decode_one_subchunk(&[2, 0, 1, 2, 3], &[2, 2], &plan_3d, Dtype::U8, NodataValue::None),
        Err(LpcodecError::InvalidConfig(_))
    ));
    assert!(matches!(
        plan_3d.effective_shape_checked(&[2, 2]),
        Err(LpcodecError::InvalidConfig(_))
    ));
    assert!(matches!(
        encode_then_decode_lossless_verified(
            &[1u8, 2, 3, 4],
            Dtype::U8,
            &[4],
            &EncodeConfig {
                tolerance: Tolerance::Absolute { max_error: 1.0 },
                ..EncodeConfig::default()
            },
            4,
        ),
        Err(LpcodecError::InvalidConfig(_))
    ));
    assert!(matches!(
        encode_then_decode_lossless_verified(
            &[1u8, 2, 3, 4],
            Dtype::U8,
            &[4],
            &EncodeConfig::default(),
            3,
        ),
        Err(LpcodecError::ElementLimitExceeded { requested: 4, limit: 3 })
    ));

    // Verified FPU-free `Tolerance::Absolute` boundary checks (`NaN`, `±Inf`, negative `< 0` rejected;
    // `-0.0` accepted as exact 0-tolerance; `int_step_for_max_error` exact across `u8..u64`;
    // `ChunkDirectory` getters encapsulated; `DimPlan::contiguous_flattenings(100)` non-panicking).
    assert!(DimPlan::contiguous_flattenings(100).is_empty());
    for bad_err in [-1e-12, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for dt in [Dtype::I16, Dtype::F32] {
            let bw = dt.byte_width();
            assert!(matches!(
                encode_array(
                    &vec![0u8; 4 * bw],
                    dt,
                    &[4],
                    &EncodeConfig {
                        tolerance: Tolerance::Absolute { max_error: bad_err },
                        ..EncodeConfig::default()
                    },
                ),
                Err(LpcodecError::InvalidConfig(_))
            ));
        }
    }
    let neg_zero_cfg = EncodeConfig {
        tolerance: Tolerance::Absolute { max_error: -0.0 },
        ..EncodeConfig::default()
    };
    let (enc_nz, _) = encode_array(&f64_bytes, Dtype::F64, &shape, &neg_zero_cfg).unwrap();
    let dir_nz = parse_chunk_directory(&enc_nz, n).unwrap();
    assert_eq!(dir_nz.dtype(), Dtype::F64);
    assert_eq!(dir_nz.shape(), shape);
    assert_eq!(dir_nz.num_elems(), n);
    assert!(!dir_nz.sc_lens().is_empty());
    assert_eq!(decode_array(&enc_nz, n).unwrap().data, f64_bytes);

    assert_eq!(Tolerance::int_step_for_max_error(0.999, Dtype::U8), 1);
    assert_eq!(Tolerance::int_step_for_max_error(1.0, Dtype::U8), 3);
    assert_eq!(Tolerance::int_step_for_max_error(8.0, Dtype::U8), 15);
    assert_eq!(Tolerance::int_step_for_max_error(127.0, Dtype::U8), 169);
    assert_eq!(Tolerance::int_step_for_max_error(127.0, Dtype::I8), 255);
    assert_eq!(Tolerance::int_step_for_max_error(2_147_483_647.0, Dtype::I32), u32::MAX as u64);
    assert_eq!(Tolerance::int_step_for_max_error(1e30, Dtype::I64), u64::MAX);
}

#[test]
fn verified_partial_decode_prefix_plan_and_gather() {
    // 1. Multi-subchunk 3D array with nodata, non-canonical NaN, and mixed sub-chunk modes:
    //    parse only the header+directory prefix, plan a subset of coordinates (including duplicates
    //    and reversed order), slice ONLY the intersecting sub-chunk byte ranges, and compare
    //    bit-for-bit against full `decode_array`.
    let shape = [6usize, 7, 5];
    let n: usize = shape.iter().product();
    let mut raw = Vec::with_capacity(n * 4);
    for z in 0..shape[0] {
        for y in 0..shape[1] {
            for x in 0..shape[2] {
                let idx = (z * shape[1] + y) * shape[2] + x;
                let bits: u32 = if z < 3 && y < 4 && x < 3 {
                    0x7fc0_0000 // ALL_NODATA tile
                } else if idx % 17 == 0 {
                    0x7fc0_00ab // non-canonical NaN payload
                } else {
                    ((z as f32) * 1.5 - (y as f32) * 0.25 + (x as f32) * 0.1).to_bits()
                };
                raw.extend_from_slice(&bits.to_le_bytes());
            }
        }
    }
    let cfg = EncodeConfig {
        subchunk_shape: Some(vec![3, 4, 3]),
        nodata: NodataValue::FloatNaN,
        ..EncodeConfig::default()
    };
    let (enc, stats) = encode_array(&raw, Dtype::F32, &shape, &cfg).unwrap();
    assert!(stats.num_subchunks > 1);
    let full = decode_array(&enc, n).unwrap();
    assert_eq!(full.data, raw);

    // Prefix containing ONLY header + sub-chunk directory (zero payload bytes!).
    let full_dir = parse_chunk_directory(&enc, n).unwrap();
    let prefix = &enc[..full_dir.data_offset()];
    let pdir = lpcodec::parse_chunk_directory_prefix(prefix, n).unwrap();
    assert_eq!(pdir.dtype(), full_dir.dtype());
    assert_eq!(pdir.shape(), full_dir.shape());
    assert_eq!(pdir.data_offset(), full_dir.data_offset());
    assert_eq!(pdir.sc_lens(), full_dir.sc_lens());

    let coords_list = [
        [5usize, 6, 4],
        [0, 0, 0],
        [3, 4, 3],
        [5, 6, 4], // duplicate
        [2, 5, 1],
    ];
    let coords_flat: Vec<usize> = coords_list.iter().flat_map(|c| c.iter().copied()).collect();
    let plan = lpcodec::plan_partial_decode(&pdir, coords_list.len(), &coords_flat).unwrap();
    assert!(plan.tile_ids().len() < stats.num_subchunks);
    let slices: Vec<&[u8]> = plan
        .tile_byte_ranges()
        .iter()
        .map(|&(off, len)| match len {
            Some(l) => &enc[off as usize..(off + l) as usize],
            None => &enc[off as usize..],
        })
        .collect();
    let gathered = lpcodec::gather_partial_decode(&pdir, &plan, &slices).unwrap();
    assert_eq!(gathered.len(), coords_list.len() * 4);
    for (r, &[z, y, x]) in coords_list.iter().enumerate() {
        let g = (z * shape[1] + y) * shape[2] + x;
        assert_eq!(&gathered[r * 4..(r + 1) * 4], &full.data[g * 4..(g + 1) * 4]);
    }

    // 2. Single-subchunk prefix (`sc_lens == [0]` sentinel -> open-ended `(data_offset, None)`).
    let cfg_single = EncodeConfig {
        subchunk_shape: Some(vec![6, 7, 5]),
        nodata: NodataValue::FloatNaN,
        ..EncodeConfig::default()
    };
    let (enc_s, stats_s) = encode_array(&raw, Dtype::F32, &shape, &cfg_single).unwrap();
    assert_eq!(stats_s.num_subchunks, 1);
    let full_dir_s = parse_chunk_directory(&enc_s, n).unwrap();
    let pdir_s = lpcodec::parse_chunk_directory_prefix(&enc_s[..full_dir_s.data_offset()], n).unwrap();
    assert_eq!(pdir_s.sc_lens(), &[0]);
    let plan_s = lpcodec::plan_partial_decode(&pdir_s, coords_list.len(), &coords_flat).unwrap();
    assert_eq!(plan_s.tile_byte_ranges(), &[(pdir_s.data_offset() as u64, None)]);
    let gathered_s = lpcodec::gather_partial_decode(
        &pdir_s,
        &plan_s,
        &[&enc_s[pdir_s.data_offset()..]],
    )
    .unwrap();
    assert_eq!(gathered_s, gathered);

    // 3. 0D scalar & empty request & out-of-bounds / layout-overflow rejection.
    let (enc_0d, _) = encode_array(&99i16.to_le_bytes(), Dtype::I16, &[], &EncodeConfig::default()).unwrap();
    let dir_0d = lpcodec::parse_chunk_directory_prefix(&enc_0d, 1).unwrap();
    let plan_0d = lpcodec::plan_partial_decode(&dir_0d, 2, &[]).unwrap();
    let out_0d = lpcodec::gather_partial_decode(&dir_0d, &plan_0d, &[&enc_0d[dir_0d.data_offset()..]]).unwrap();
    assert_eq!(out_0d, [99i16.to_le_bytes(), 99i16.to_le_bytes()].concat());

    // Scalar layout-overflow regression: huge `num_reqs` with empty `coords_flat` MUST return `Err`
    // immediately before reserving `Vec<usize>` buffers (never capacity-overflow panicking or allocating).
    for bad_reqs in [
        lpcodec::MAX_PARTIAL_DECODE_REQS + 1,
        (isize::MAX as usize) / core::mem::size_of::<usize>() + 1,
        isize::MAX as usize,
        usize::MAX,
    ] {
        assert!(
            matches!(
                lpcodec::plan_partial_decode(&dir_0d, bad_reqs, &[]),
                Err(LpcodecError::InvalidConfig(_))
            ),
            "expected Err(InvalidConfig) without allocating for scalar num_reqs={bad_reqs}"
        );
    }

    let plan_empty = lpcodec::plan_partial_decode(&pdir, 0, &[]).unwrap();
    assert!(plan_empty.tile_ids().is_empty());
    assert!(lpcodec::gather_partial_decode(&pdir, &plan_empty, &[]).unwrap().is_empty());

    assert!(lpcodec::plan_partial_decode(&pdir, 1, &[6, 0, 0]).is_err());
    assert!(lpcodec::plan_partial_decode(&pdir, 1, &[0, 0]).is_err());
}

#[test]
fn partial_decode_above_65536_tiles_avoids_quadratic_lookup() {
    // Regression test for > 65,536 sub-chunks: 70,000 1-element tiles, requesting 65,537 distinct
    // tiles in scrambled order plus duplicates. Previously disabled the LUT above 65,536 tiles and
    // performed > 2.1 billion linear-scan comparisons; `O(N log N)` sort-and-group finishes in ms.
    let n = 70_000usize;
    let raw: Vec<u8> = (0..n)
        .flat_map(|i| ((i as u32).wrapping_mul(2654435761)).to_le_bytes())
        .collect();
    let cfg = EncodeConfig {
        subchunk_shape: Some(vec![1]),
        ..EncodeConfig::with_effort(Effort::Fast)
    };
    let (enc, stats) = encode_array(&raw, Dtype::U32, &[n], &cfg).unwrap();
    assert_eq!(stats.num_subchunks, n);

    let full = decode_array(&enc, n).unwrap();
    let full_dir = parse_chunk_directory(&enc, n).unwrap();
    let pdir = lpcodec::parse_chunk_directory_prefix(&enc[..full_dir.data_offset()], n).unwrap();

    // Build 65,537 distinct coordinates in reverse order (worst case for linear scan) plus 128 duplicates.
    let distinct = 65_537usize;
    let mut coords_flat = Vec::with_capacity(distinct + 128);
    for i in 0..distinct {
        coords_flat.push(n - 1 - i);
    }
    for i in 0..128usize {
        coords_flat.push(n - 1 - (i * 511));
    }
    let total_reqs = coords_flat.len();

    let t0 = std::time::Instant::now();
    let plan = lpcodec::plan_partial_decode(&pdir, total_reqs, &coords_flat).unwrap();
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_secs_f64() < 2.0,
        "plan_partial_decode on {distinct} distinct tiles took {elapsed:?} (expected O(N log N) << 2s)"
    );
    assert_eq!(plan.tile_ids().len(), distinct);
    assert!(
        plan.tile_ids().windows(2).all(|w| w[0] < w[1]),
        "tile_ids must be strictly sorted and deduplicated"
    );

    let slices: Vec<&[u8]> = plan
        .tile_byte_ranges()
        .iter()
        .map(|&(off, len)| &enc[off as usize..(off + len.unwrap()) as usize])
        .collect();
    let gathered = lpcodec::gather_partial_decode(&pdir, &plan, &slices).unwrap();
    assert_eq!(gathered.len(), total_reqs * 4);
    for (r, &g) in coords_flat.iter().enumerate() {
        assert_eq!(&gathered[r * 4..(r + 1) * 4], &full.data[g * 4..(g + 1) * 4]);
    }
}

#[test]
fn transpose_invariant_subchunk_shaping_avoids_power_of_two_aliasing() {
    // Regression test for linear-stride aliasing in `probe_axis_correlations` on power-of-two
    // grids (`num_elems / 4096` divisible by 128) and length-1 axis placement in `GreedyCorr`.
    // Comparing `(8, 64, 64, 2)` vs. transposed `(2, 8, 64, 64)` where the length-2 axis is
    // uncorrelated (`Re` vs. `Im`-like) and `x == 0` is zero air border.
    let (nz, ny, nx) = (8usize, 64usize, 64usize);
    let n_vox = nz * ny * nx;
    let mut inter = Vec::with_capacity(n_vox * 2 * 4);
    let mut planar = vec![0u8; n_vox * 2 * 4];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let (re, im): (f32, f32) = if x < 4 {
                    (0.0, 0.0)
                } else {
                    let phase = (z as f32) * 0.25 + (y as f32) * 0.08 + (x as f32) * 0.05;
                    let amp = 500.0 + (y as f32) * 4.0 + (x as f32) * 2.0;
                    (amp * phase.cos(), amp * phase.sin())
                };
                inter.extend_from_slice(&re.to_le_bytes());
                inter.extend_from_slice(&im.to_le_bytes());
                let vox = (z * ny + y) * nx + x;
                planar[vox * 4..(vox + 1) * 4].copy_from_slice(&re.to_le_bytes());
                planar[(n_vox + vox) * 4..(n_vox + vox + 1) * 4].copy_from_slice(&im.to_le_bytes());
            }
        }
    }

    let cfg = EncodeConfig::with_effort(Effort::Fast);
    let (enc_inter, st_inter) = encode_array(&inter, Dtype::F32, &[nz, ny, nx, 2], &cfg).unwrap();
    let (enc_planar, st_planar) =
        encode_array(&planar, Dtype::F32, &[2, nz, ny, nx], &cfg).unwrap();

    // Both layouts must shrink the uncorrelated length-2 axis to 1 and agree on transposed subchunk_shape.
    assert_eq!(st_inter.subchunk_shape[3], 1, "inter sc={:?}", st_inter.subchunk_shape);
    assert_eq!(st_planar.subchunk_shape[0], 1, "planar sc={:?}", st_planar.subchunk_shape);
    assert_eq!(
        &st_inter.subchunk_shape[0..3],
        &st_planar.subchunk_shape[1..4],
        "transposed subchunk shapes must agree: inter={:?} vs planar={:?}",
        st_inter.subchunk_shape,
        st_planar.subchunk_shape
    );
    // And trivial length-1 axis must not occupy first or last slot (preserving FirstAxis/LastAxis slice-k).
    assert_ne!(st_inter.chosen_plan.perm()[0], 3);
    assert_ne!(*st_inter.chosen_plan.perm().last().unwrap(), 3);
    assert_ne!(st_planar.chosen_plan.perm()[0], 0);
    assert_ne!(*st_planar.chosen_plan.perm().last().unwrap(), 0);
    assert_eq!(enc_inter.len(), enc_planar.len());
}

#[test]
fn sign_split_centered_mag_all_float_dtypes_and_specials() {
    // 1. Complex speckle `(64, 64, 2)` in F32 and F64: verify bit-exact round-trip across
    //    `Fast` / `Default` / `Best` + `Tolerance::Relative`, and verify compression gain over
    //    `enable_sign_mag_float: false`.
    let (ny, nx) = (64usize, 64usize);
    let mut f32_bytes = Vec::with_capacity(ny * nx * 2 * 4);
    let mut f64_bytes = Vec::with_capacity(ny * nx * 2 * 8);
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        rng
    };
    for y in 0..ny {
        for x in 0..nx {
            let idx = y * nx + x;
            let (re, im): (f64, f64) = match idx {
                0 => (-0.0, 0.0),
                1 => (f64::INFINITY, f64::NEG_INFINITY),
                2 => (f64::from_bits(0x7FF8_0000_0000_0042), f64::NAN),
                3 => (f64::from_bits(1), f64::from_bits(0x8000_0000_0000_0001)),
                _ => {
                    let env = (3.5 + 0.03 * (y as f64) + 0.02 * (x as f64)).exp();
                    let ph = (next_u64() >> 11) as f64 * (std::f64::consts::TAU / (1u64 << 53) as f64);
                    (env * ph.cos(), env * ph.sin())
                }
            };
            let re32: f32 = if idx == 2 {
                f32::from_bits(0x7FC0_0042)
            } else if idx == 3 {
                f32::from_bits(1)
            } else {
                re as f32
            };
            let im32: f32 = if idx == 3 {
                f32::from_bits(0x8000_0001)
            } else {
                im as f32
            };
            f32_bytes.extend_from_slice(&re32.to_le_bytes());
            f32_bytes.extend_from_slice(&im32.to_le_bytes());
            f64_bytes.extend_from_slice(&re.to_le_bytes());
            f64_bytes.extend_from_slice(&im.to_le_bytes());
        }
    }

    for &(dtype, data) in &[(Dtype::F32, &f32_bytes[..]), (Dtype::F64, &f64_bytes[..])] {
        let cfg_off = EncodeConfig {
            nodata: NodataValue::FloatNaN,
            enable_sign_mag_float: false,
            ..EncodeConfig::with_effort(Effort::Default)
        };
        let (enc_off, _) = encode_array(data, dtype, &[ny, nx, 2], &cfg_off).unwrap();
        let dec_off = decode_array(&enc_off, ny * nx * 2).unwrap();
        assert_eq!(dec_off.data, data);

        for effort in [Effort::Fast, Effort::Default, Effort::Best] {
            let cfg_on = EncodeConfig {
                nodata: NodataValue::FloatNaN,
                ..EncodeConfig::with_effort(effort)
            };
            let (enc_on, stats_on) = encode_array(data, dtype, &[ny, nx, 2], &cfg_on).unwrap();
            let dec_on = decode_array(&enc_on, ny * nx * 2).unwrap();
            assert_eq!(dec_on.data, data, "bit-exact mismatch for {dtype:?} {effort:?}");
            assert!(stats_on.mode_lp >= 1);
            assert!(
                enc_on.len() + 200 < enc_off.len(),
                "{dtype:?} {effort:?}: SignSplitCenteredMag ({}) should beat TotalOrderTzSqueeze ({})",
                enc_on.len(),
                enc_off.len()
            );
        }

        // Relative-tolerance mode also exercises `SignSplitCenteredMag` with `tz > 0`.
        let cfg_rel = EncodeConfig {
            nodata: NodataValue::FloatNaN,
            tolerance: lpcodec::Tolerance::Relative { keepbits: 10 },
            ..EncodeConfig::with_effort(Effort::Default)
        };
        let (enc_rel, _) = encode_array(data, dtype, &[ny, nx, 2], &cfg_rel).unwrap();
        let dec_rel = decode_array(&enc_rel, ny * nx * 2).unwrap();
        assert_eq!(dec_rel.data.len(), data.len());
    }

    // 2. Also exercise F16, BF16, and >50% dominant background (`has_bg = 1`) with SignSplitCenteredMag.
    for dtype in [Dtype::F16, Dtype::BF16] {
        let n = 512usize;
        let mut half_bytes = Vec::with_capacity(n * 2);
        for i in 0..n {
            let bits: u16 = if i < 300 {
                0x0000 // >50% zero background triggers `dominant_bg` alongside `SignSplitCenteredMag`
            } else {
                let sign: u16 = if i % 2 == 0 { 0 } else { 0x8000 };
                let mag: u16 = match dtype {
                    Dtype::F16 => 0x3C00 + (((i - 300) as u16) * 4),
                    Dtype::BF16 => 0x3F80 + ((i - 300) as u16),
                    _ => unreachable!(),
                };
                sign | mag
            };
            half_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        let cfg = EncodeConfig::with_effort(Effort::Best);
        let (enc, _) = encode_array(&half_bytes, dtype, &[32, 16], &cfg).unwrap();
        let dec = decode_array(&enc, n).unwrap();
        assert_eq!(dec.data, half_bytes, "bit-exact mismatch on {dtype:?}");
    }
}

#[test]
fn threefry_kat_subtractive_dither_and_boundary_seam_invariants() {
    use lpcodec::{DitherMode, derive_chunk_key, derive_subchunk_key, threefry4x32_12};

    // 1. Official Random123 Threefry-4x32-12 Known-Answer Tests (Salmon et al. SC 2011).
    assert_eq!(
        threefry4x32_12([0, 0, 0, 0], [0, 0, 0, 0]),
        [0xa973_28cd, 0xa9a9_5582, 0x2e34_d974, 0xfe50_811e]
    );
    assert_eq!(
        threefry4x32_12([u32::MAX; 4], [u32::MAX; 4]),
        [0x38b6_81eb, 0x8b62_116d, 0xac2f_a06f, 0x2958_7bf8]
    );
    assert_eq!(
        threefry4x32_12(
            [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
            [0xa409_3822, 0x299f_31d0, 0x082e_fa98, 0xec4e_6c89]
        ),
        [0x4bb9_2e3f, 0xcded_8007, 0xbdc4_20f4, 0x030a_1f3d]
    );

    // 2. Smooth 2D ramp: subtractive dithering eliminates quantization-error autocorrelation & terracing,
    //    holds strict pointwise |x_hat - x| <= max_error, matches RPDF RMSE = Δ / sqrt(12),
    //    and produces bit-identical output across Effort::Fast / Default / Best!
    let (h, w) = (64usize, 64usize);
    let n = h * w;
    let max_error = 0.005f64; // Δ ≈ 0.01
    let mut ramp_f32 = Vec::with_capacity(n * 4);
    let mut orig = Vec::with_capacity(n);
    for y in 0..h {
        for x in 0..w {
            let v = (1.0017 + 0.00021 * (x as f64) + 0.00013 * (y as f64)) as f32;
            orig.push(v as f64);
            ramp_f32.extend_from_slice(&v.to_le_bytes());
        }
    }

    let lag1_ac_and_zero_grad = |rec: &[f64]| -> (f64, f64, f64) {
        let mut errs = vec![0.0f64; n];
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        for i in 0..n {
            let e = rec[i] - orig[i];
            assert!(
                e.abs() <= max_error * (1.0 + 1e-7),
                "error {e} exceeded max_error {max_error}"
            );
            errs[i] = e;
            sum += e;
            sum_sq += e * e;
        }
        let mean = sum / (n as f64);
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        let mut zg = 0usize;
        let mut pairs = 0usize;
        for y in 0..h {
            for x in 0..(w - 1) {
                let i = y * w + x;
                num += (errs[i] - mean) * (errs[i + 1] - mean);
                den += (errs[i] - mean).powi(2);
                if (rec[i + 1] - rec[i]).abs() == 0.0 {
                    zg += 1;
                }
                pairs += 1;
            }
        }
        (
            num / den.max(1e-30),
            (zg as f64) / (pairs as f64),
            (sum_sq / (n as f64)).sqrt(),
        )
    };

    let cfg_undith = EncodeConfig {
        tolerance: Tolerance::Absolute { max_error },
        dither: DitherMode::None,
        subchunk_shape: Some(vec![32, 32]),
        ..EncodeConfig::default()
    };
    let (enc_u, _) = encode_array(&ramp_f32, Dtype::F32, &[h, w], &cfg_undith).unwrap();
    let dec_u: Vec<f64> = decode_array(&enc_u, n)
        .unwrap()
        .data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64)
        .collect();
    let (ac_u, zg_u, _) = lag1_ac_and_zero_grad(&dec_u);
    assert!(ac_u > 0.5 && zg_u > 0.80, "expected strong undithered ramp artifacts: ac={ac_u}, zg={zg_u}");

    let seed = [0x1234_5678, 0x9abc_def0, 0x1357_9bdf, 0x2468_ace0];
    let mut effort_outputs = Vec::new();
    for effort in [Effort::Fast, Effort::Default, Effort::Best] {
        let mut cfg_d = EncodeConfig::with_effort(effort);
        cfg_d.tolerance = Tolerance::Absolute { max_error };
        cfg_d.dither = DitherMode::Seeded(seed);
        cfg_d.subchunk_shape = Some(vec![32, 32]);
        let (enc_d, _) = encode_array(&ramp_f32, Dtype::F32, &[h, w], &cfg_d).unwrap();
        let dec_raw = decode_array(&enc_d, n).unwrap().data;
        effort_outputs.push(dec_raw);
    }
    assert_eq!(effort_outputs[0], effort_outputs[1], "dither realization must be Effort-invariant");
    assert_eq!(effort_outputs[1], effort_outputs[2], "dither realization must be Effort-invariant");

    let dec_d: Vec<f64> = effort_outputs[0]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64)
        .collect();
    let (ac_d, zg_d, rmse_d) = lag1_ac_and_zero_grad(&dec_d);
    let rpdf_target = (2.0 * max_error) / 12.0f64.sqrt();
    assert!(ac_d.abs() < 0.08, "subtractive dither must kill lag-1 error autocorrelation, got {ac_d}");
    assert!(zg_d < 0.01, "subtractive dither must eliminate zero-gradient terracing, got {zg_d}");
    assert!(
        (rmse_d - rpdf_target).abs() / rpdf_target < 0.08,
        "RMSE {rmse_d} should match single-RPDF Δ/sqrt(12) = {rpdf_target}"
    );

    // 3. Trap 1 regression: Bright star (1500.0) in tile (0, 0) must NOT create a sky-RMSE halo vs tiles (0,1)/(1,0)/(1,1).
    let mut star_img = Vec::with_capacity(n * 4);
    let mut star_orig = Vec::with_capacity(n);
    for y in 0..h {
        for x in 0..w {
            let v = if y == 10 && x == 10 {
                1500.0f32
            } else {
                (0.0041 + 0.00003 * (x as f64) - 0.00002 * (y as f64)) as f32
            };
            star_orig.push(v as f64);
            star_img.extend_from_slice(&v.to_le_bytes());
        }
    }
    let cfg_star = EncodeConfig {
        tolerance: Tolerance::Absolute { max_error: 0.001 },
        dither: DitherMode::Seeded(seed),
        subchunk_shape: Some(vec![32, 32]),
        ..EncodeConfig::default()
    };
    let (enc_star, _) = encode_array(&star_img, Dtype::F32, &[h, w], &cfg_star).unwrap();
    let dec_star: Vec<f64> = decode_array(&enc_star, n)
        .unwrap()
        .data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64)
        .collect();
    let mut sq_star_tile = 0.0f64;
    let mut cnt_star_tile = 0usize;
    let mut sq_sky_tiles = 0.0f64;
    let mut cnt_sky_tiles = 0usize;
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let err = dec_star[i] - star_orig[i];
            assert!(err.abs() <= 0.001 * (1.0 + 1e-7));
            if y == 10 && x == 10 {
                continue;
            }
            if y < 32 && x < 32 {
                sq_star_tile += err * err;
                cnt_star_tile += 1;
            } else {
                sq_sky_tiles += err * err;
                cnt_sky_tiles += 1;
            }
        }
    }
    let rmse_star_tile = (sq_star_tile / (cnt_star_tile as f64)).sqrt();
    let rmse_sky_tiles = (sq_sky_tiles / (cnt_sky_tiles as f64)).sqrt();
    let halo_ratio = rmse_star_tile / rmse_sky_tiles;
    assert!(
        (0.85..=1.15).contains(&halo_ratio),
        "bright star caused subchunk sky-RMSE halo! ratio = {halo_ratio}"
    );

    // 4. Trap 2 & Trap 4: Constant non-zero chunks with DitherMode::Auto or derive_chunk_key
    //    must maintain non-zero RPDF variance across flat & tiny remainder tiles AND stay uncorrelated across chunks!
    let const_f32: Vec<u8> = (0..1089).flat_map(|_| (2.5f32).to_le_bytes()).collect(); // 33x33 -> 32x32 + 1x32 + 32x1 + 1x1 border tiles!
    let cfg_c0 = EncodeConfig {
        tolerance: Tolerance::Absolute { max_error: 0.01 },
        dither: DitherMode::seeded_u128(derive_chunk_key(0xCAFE_BABE, &[0, 0])),
        subchunk_shape: Some(vec![32, 32]),
        ..EncodeConfig::default()
    };
    let cfg_c1 = EncodeConfig {
        tolerance: Tolerance::Absolute { max_error: 0.01 },
        dither: DitherMode::seeded_u128(derive_chunk_key(0xCAFE_BABE, &[0, 1])),
        subchunk_shape: Some(vec![32, 32]),
        ..EncodeConfig::default()
    };
    let (enc_c0, _) = encode_array(&const_f32, Dtype::F32, &[33, 33], &cfg_c0).unwrap();
    let (enc_c1, _) = encode_array(&const_f32, Dtype::F32, &[33, 33], &cfg_c1).unwrap();
    assert_ne!(enc_c0, enc_c1, "distinct chunk coordinates must produce distinct dither keys");
    let d0: Vec<f64> = decode_array(&enc_c0, 1089)
        .unwrap()
        .data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64 - 2.5)
        .collect();
    let d1: Vec<f64> = decode_array(&enc_c1, 1089)
        .unwrap()
        .data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64 - 2.5)
        .collect();
    // Even the 1x1 corner remainder tile (last element `1088`) gets dithered!
    assert!(d0[1088].abs() > 0.0 && d0[1088].abs() <= 0.01);
    let cov: f64 = d0.iter().zip(&d1).map(|(a, b)| a * b).sum::<f64>();
    let v0: f64 = d0.iter().map(|a| a * a).sum::<f64>();
    let v1: f64 = d1.iter().map(|b| b * b).sum::<f64>();
    let cross_corr = cov / (v0 * v1).sqrt();
    assert!(cross_corr.abs() < 0.10, "cross-chunk dither correlation too high: {cross_corr}");
    assert_ne!(derive_subchunk_key(seed, 0), derive_subchunk_key(seed, 1));

    // 5. Integer & Relative subtractive dithering (`IntAbs` & `AutoWithRelative` / `SeededWithRelative`).
    let mut i16_ramp = Vec::with_capacity(512 * 2);
    for i in 0..512i16 {
        let v = if i % 17 == 0 { 0 } else { (i - 256) * 3 };
        i16_ramp.extend_from_slice(&v.to_le_bytes());
    }
    let cfg_id = EncodeConfig {
        tolerance: Tolerance::Absolute { max_error: 4.0 }, // step = 9
        dither: DitherMode::Seeded(seed),
        ..EncodeConfig::default()
    };
    let (enc_id, _) = encode_array(&i16_ramp, Dtype::I16, &[32, 16], &cfg_id).unwrap();
    let dec_id = decode_array(&enc_id, 512).unwrap();
    for (i, c) in dec_id.data.chunks_exact(2).enumerate() {
        let got = i16::from_le_bytes([c[0], c[1]]);
        let exp = if (i as i16) % 17 == 0 { 0 } else { ((i as i16) - 256) * 3 };
        if exp == 0 {
            assert_eq!(got, 0, "exact 0 must be preserved in IntAbs dither");
        } else {
            assert!((got as i32 - exp as i32).abs() <= 4);
        }
    }

    let cfg_reld = EncodeConfig {
        tolerance: Tolerance::Relative { keepbits: 10 },
        dither: DitherMode::SeededWithRelative(seed),
        ..EncodeConfig::default()
    };
    let (enc_rd, _) = encode_array(&ramp_f32, Dtype::F32, &[h, w], &cfg_reld).unwrap();
    let dec_rd = decode_array(&enc_rd, n).unwrap();
    let max_rel = 1.0f64 / ((1u64 << 11) as f64 + 1.0);
    for (i, c) in dec_rd.data.chunks_exact(4).enumerate() {
        let got = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64;
        let rel = (got - orig[i]).abs() / orig[i].abs();
        assert!(rel <= max_rel * (1.0 + 1e-7), "rel error {rel} > {max_rel}");
    }
}

#[test]
fn signed_zero_exact_special_bits_inf_isolation_and_robust_ols() {
    use lpcodec::DitherMode;

    // 1. Float zero-sign preservation vs canonicalization (`Lossless`, `LosslessUnsignedZero`,
    //    `Relative`, `RelativeUnsignedZero`, and `Absolute` with `preserve_signed_zero`).
    let vals_f32: [f32; 16] = [
        0.0, -0.0, 1.25, -2.5, 0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY,
        f32::NAN, -0.0, 3.75, -0.0, 0.5, -0.5, 0.0, -0.0,
    ];
    let raw_f32: Vec<u8> = vals_f32.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();

    // Lossless preserves `-0.0` bit-for-bit:
    let (enc_ll, _) = encode_array(
        &raw_f32,
        Dtype::F32,
        &[4, 4],
        &EncodeConfig {
            nodata: NodataValue::FloatNaN,
            ..EncodeConfig::default()
        },
    )
    .unwrap();
    assert_eq!(decode_array(&enc_ll, 16).unwrap().data, raw_f32);

    // LosslessUnsignedZero turns `-0.0 -> +0.0` while keeping `+Inf`, `-Inf`, `NaN`, and all finite non-zeros bit-exact:
    let (enc_ll_uz, _) = encode_array(
        &raw_f32,
        Dtype::F32,
        &[4, 4],
        &EncodeConfig {
            nodata: NodataValue::FloatNaN,
            tolerance: Tolerance::LosslessUnsignedZero,
            ..EncodeConfig::default()
        },
    )
    .unwrap();
    let dec_ll_uz = decode_array(&enc_ll_uz, 16).unwrap();
    for (i, c) in dec_ll_uz.data.chunks_exact(4).enumerate() {
        let got_bits = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        let orig_bits = vals_f32[i].to_bits();
        if orig_bits == (-0.0f32).to_bits() {
            assert_eq!(got_bits, 0u32, "expected -0.0 canonicalized to +0.0 at index {i}");
        } else if vals_f32[i].is_nan() {
            assert!(f32::from_bits(got_bits).is_nan());
        } else {
            assert_eq!(got_bits, orig_bits, "mismatch at index {i}");
        }
    }

    // RelativeUnsignedZero canonicalizes `-0.0 -> +0.0` while Relative keeps `-0.0`:
    let (enc_rel_sz, _) = encode_array(
        &raw_f32,
        Dtype::F32,
        &[4, 4],
        &EncodeConfig {
            nodata: NodataValue::FloatNaN,
            tolerance: Tolerance::Relative { keepbits: 10 },
            ..EncodeConfig::default()
        },
    )
    .unwrap();
    let dec_rel_sz = decode_array(&enc_rel_sz, 16).unwrap();
    assert_eq!(
        u32::from_le_bytes(dec_rel_sz.data[4..8].try_into().unwrap()),
        (-0.0f32).to_bits()
    );

    let (enc_rel_uz, _) = encode_array(
        &raw_f32,
        Dtype::F32,
        &[4, 4],
        &EncodeConfig {
            nodata: NodataValue::FloatNaN,
            tolerance: Tolerance::RelativeUnsignedZero { keepbits: 10 },
            ..EncodeConfig::default()
        },
    )
    .unwrap();
    let dec_rel_uz = decode_array(&enc_rel_uz, 16).unwrap();
    assert_eq!(
        u32::from_le_bytes(dec_rel_uz.data[4..8].try_into().unwrap()),
        0u32
    );

    // Absolute with `preserve_signed_zero = Some(true)` vs `Some(false)` (both dithered & undithered):
    for dither in [DitherMode::None, DitherMode::Seeded([1, 2, 3, 4])] {
        for keep_sz in [true, false] {
            let cfg_abs = EncodeConfig {
                nodata: NodataValue::FloatNaN,
                tolerance: Tolerance::Absolute { max_error: 0.05 },
                dither,
                preserve_signed_zero: Some(keep_sz),
                preserve_zero_in_lossy: true,
                ..EncodeConfig::default()
            };
            let (enc_a, _) = encode_array(&raw_f32, Dtype::F32, &[4, 4], &cfg_abs).unwrap();
            let dec_a = decode_array(&enc_a, 16).unwrap();
            let got_neg0 = u32::from_le_bytes(dec_a.data[4..8].try_into().unwrap());
            let got_pinf = u32::from_le_bytes(dec_a.data[24..28].try_into().unwrap());
            let got_ninf = u32::from_le_bytes(dec_a.data[28..32].try_into().unwrap());
            assert_eq!(got_pinf, f32::INFINITY.to_bits());
            assert_eq!(got_ninf, f32::NEG_INFINITY.to_bits());
            if keep_sz {
                assert_eq!(got_neg0, (-0.0f32).to_bits());
            } else {
                assert_eq!(got_neg0, 0u32);
            }
        }
    }

    // 2. `exact_special_bits`: keep a non-nodata special sentinel (e.g. `-32768i16` alongside `nodata = -9999`,
    //    or `-999.0f32` alongside `nodata = FloatNaN`) 100% bit-exact in lossy modes!
    let mut i16_spec = Vec::with_capacity(256 * 2);
    for i in 0..256usize {
        let v: i16 = if i == 13 {
            -9999
        } else if i == 77 || i == 199 {
            -32768
        } else {
            (i as i16) * 5 - 500
        };
        i16_spec.extend_from_slice(&v.to_le_bytes());
    }
    for dither in [DitherMode::None, DitherMode::Seeded([9, 8, 7, 6])] {
        let cfg_sp = EncodeConfig {
            nodata: NodataValue::Bits((-9999i16 as u16) as u64),
            tolerance: Tolerance::Absolute { max_error: 6.0 },
            dither,
            exact_special_bits: Some((-32768i16 as u16) as u64),
            ..EncodeConfig::default()
        };
        let (enc_sp, _) = encode_array(&i16_spec, Dtype::I16, &[16, 16], &cfg_sp).unwrap();
        let dec_sp = decode_array(&enc_sp, 256).unwrap();
        let got_77 = i16::from_le_bytes(dec_sp.data[77 * 2..77 * 2 + 2].try_into().unwrap());
        let got_199 = i16::from_le_bytes(dec_sp.data[199 * 2..199 * 2 + 2].try_into().unwrap());
        let got_13 = i16::from_le_bytes(dec_sp.data[13 * 2..13 * 2 + 2].try_into().unwrap());
        assert_eq!(got_13, -9999);
        assert_eq!(got_77, -32768);
        assert_eq!(got_199, -32768);
    }

    // 3. `±Inf` isolation in large smooth tiles (`FloatNaN` AND `NodataValue::None`) + outlier-robust OLS:
    //    A single `+Inf` or `-Inf` in a 64x64 smooth wave must NOT force lossless fallback in `Tolerance::Absolute`
    //    and must preserve `+Inf` / `-Inf` bit-for-bit!
    let mut wave_inf = Vec::with_capacity(4096 * 4);
    for y in 0..64usize {
        for x in 0..64usize {
            let v: f32 = if y == 20 && x == 20 {
                f32::INFINITY
            } else if y == 45 && x == 45 {
                f32::NEG_INFINITY
            } else {
                (((x as f64) * 0.09).sin() + ((y as f64) * 0.07).cos()) as f32
            };
            wave_inf.extend_from_slice(&v.to_le_bytes());
        }
    }
    for nd in [NodataValue::FloatNaN, NodataValue::None] {
        for dither in [DitherMode::None, DitherMode::Seeded([5, 6, 7, 8])] {
            let cfg_inf = EncodeConfig {
                nodata: nd,
                tolerance: Tolerance::Absolute { max_error: 0.01 },
                dither,
                ..EncodeConfig::default()
            };
            let (enc_inf, _) = encode_array(&wave_inf, Dtype::F32, &[64, 64], &cfg_inf).unwrap();
            assert!(
                enc_inf.len() < 4096,
                "single ±Inf must not drop sub-chunk back to lossless ({} bytes, nd={nd:?}, dither={dither:?})",
                enc_inf.len()
            );
            let dec_inf = decode_array(&enc_inf, 4096).unwrap();
            let p_idx = (20 * 64 + 20) * 4;
            let n_idx = (45 * 64 + 45) * 4;
            assert_eq!(
                u32::from_le_bytes(dec_inf.data[p_idx..p_idx + 4].try_into().unwrap()),
                f32::INFINITY.to_bits()
            );
            assert_eq!(
                u32::from_le_bytes(dec_inf.data[n_idx..n_idx + 4].try_into().unwrap()),
                f32::NEG_INFINITY.to_bits()
            );
        }
    }

    // 7. Verified user-parameter conversions (`from_cf_physical_error`, `from_noise_sigma`,
    //    `NodataValue::from_f64` single-step BF16 RNE & full `U64`, and `*UnsignedZero` nodata `-0.0`):
    //    (a) `0.1_f64 / 0.3_f64` rounds UP under hardware RNE (`0x3FD5555555555556`), which would
    //        overshoot `phys_max_error = 0.1`; `from_cf_physical_error` floors to `0x3FD5555555555555`.
    let tol_cf_01_03 = Tolerance::from_cf_physical_error(0.1, 0.3);
    let Tolerance::Absolute { max_error: cf_m } = tol_cf_01_03 else {
        panic!("expected Tolerance::Absolute");
    };
    assert_eq!(cf_m.to_bits(), (0.1_f64 / 0.3_f64).to_bits() - 1);
    let tol_cf_neg_scale = Tolerance::from_cf_physical_error(0.1, -0.3);
    assert_eq!(tol_cf_neg_scale, tol_cf_01_03);

    // Zarr `scale_offset` reciprocal convention (`out = (in - offset) * scale`):
    // `(1 + 2^-52) * (1.5 + 2^-52) = 1.5 + 2.5*2^-52 + 2^-104` rounds UP under hardware RNE
    // (`0x3FF8000000000003`), which would overshoot `phys_max_error * |scale|`;
    // `from_scale_offset_error` floors to `0x3FF8000000000002`.
    let so_a = f64::from_bits(0x3FF0_0000_0000_0001);
    let so_b = f64::from_bits(0x3FF8_0000_0000_0001);
    let tol_so = Tolerance::from_scale_offset_error(so_a, so_b);
    let Tolerance::Absolute { max_error: so_m } = tol_so else {
        panic!("expected Tolerance::Absolute");
    };
    assert_eq!(so_m.to_bits(), (so_a * so_b).to_bits() - 1);
    assert_eq!(Tolerance::from_scale_offset_error(so_a, -so_b), tol_so);

    // Invalid `from_cf_physical_error`, `from_scale_offset_error`, and `from_noise_sigma`
    // parameters must be rejected by `encode_array`
    // (including negative*negative `from_noise_sigma(-1.0, -1.0)` which naive FPU multiplication accepted!).
    for bad_tol in [
        Tolerance::from_cf_physical_error(0.1, 0.0),
        Tolerance::from_cf_physical_error(0.1, f64::NAN),
        Tolerance::from_cf_physical_error(-0.1, 0.3),
        Tolerance::from_cf_physical_error(f64::INFINITY, 0.3),
        Tolerance::from_scale_offset_error(0.1, 0.0),
        Tolerance::from_scale_offset_error(0.1, f64::NAN),
        Tolerance::from_scale_offset_error(0.1, f64::INFINITY),
        Tolerance::from_scale_offset_error(-0.1, 10.0),
        Tolerance::from_scale_offset_error(f64::INFINITY, 10.0),
        Tolerance::from_noise_sigma(-1.0, -1.0),
        Tolerance::from_noise_sigma(-1.0, 0.5),
        Tolerance::from_noise_sigma(1.0, -0.5),
        Tolerance::from_noise_sigma(f64::INFINITY, 0.5),
    ] {
        let bad_cfg = EncodeConfig {
            tolerance: bad_tol,
            ..EncodeConfig::default()
        };
        assert!(
            encode_array(&0.0f32.to_le_bytes(), Dtype::F32, &[1], &bad_cfg).is_err(),
            "expected invalid tolerance {bad_tol:?} to fail encode_array"
        );
    }

    //    (b) `NodataValue::from_f64` single-step BF16 RNE (no `f64 -> f32 -> bf16` double rounding)
    //        and `U64 >= 2^63` preservation (`1e19_f64` must not saturate at `i64::MAX`):
    let double_round_f64 = f64::from_bits(
        (1023u64 << 52) | (1u64 << 45) | (((1u64 << 15) - 1) << 29) | (1u64 << 28),
    );
    assert_eq!(
        NodataValue::from_f64(Dtype::BF16, double_round_f64),
        NodataValue::Bits((127u64 << 7) | 1)
    );
    assert_eq!(
        NodataValue::from_f64(Dtype::U64, 10_000_000_000_000_000_000.0),
        NodataValue::Bits(10_000_000_000_000_000_000u64)
    );

    //    (c) `LosslessUnsignedZero` and `RelativeUnsignedZero` preserve `-0.0` when `-0.0` IS the
    //        configured `nodata` sentinel, while canonicalizing non-nodata `-0.0` to `+0.0`:
    let neg_zero_bits = (-0.0f32).to_bits();
    let mut uz_bytes = Vec::new();
    for v in [-0.0f32, 0.0f32, 1.5f32, -2.25f32] {
        uz_bytes.extend_from_slice(&v.to_le_bytes());
    }
    for (nd, expect_first_bits) in [
        (NodataValue::None, 0u32),
        (NodataValue::Bits(neg_zero_bits as u64), neg_zero_bits),
    ] {
        for tol in [
            Tolerance::LosslessUnsignedZero,
            Tolerance::RelativeUnsignedZero { keepbits: 10 },
        ] {
            let cfg_uz = EncodeConfig {
                nodata: nd,
                tolerance: tol,
                dither: DitherMode::None,
                ..EncodeConfig::default()
            };
            let (enc_uz, _) = encode_array(&uz_bytes, Dtype::F32, &[4], &cfg_uz).unwrap();
            let dec_uz = decode_array(&enc_uz, 4).unwrap();
            let got0 = u32::from_le_bytes(dec_uz.data[0..4].try_into().unwrap());
            let got1 = u32::from_le_bytes(dec_uz.data[4..8].try_into().unwrap());
            assert_eq!(got0, expect_first_bits);
            assert_eq!(got1, 0u32);
        }
    }
}

#[test]
fn multithreaded_encode_and_decode_are_byte_identical_across_modes() {
    use lpcodec::{DitherMode, decode_array_with_threads};

    let shape = [6, 12, 16]; // 1152 elements -> 18 subchunks at [2, 4, 8]
    let n: usize = shape.iter().product();
    let sc = Some(vec![2, 4, 8]);
    let seed = [0x1234_5678, 0x9abc_def0, 0x0fed_cba9, 0x8765_4321];

    // 1. I16 with nodata across Lossless, IntAbs (undithered), IntAbs (seeded dither).
    let mut i16_bytes = Vec::with_capacity(n * 2);
    for idx in 0..n {
        let v: i16 = if idx % 29 == 0 {
            -32768
        } else {
            ((idx as i32 * 17 - 4000) % 12000) as i16
        };
        i16_bytes.extend_from_slice(&v.to_le_bytes());
    }
    for (tol, dither) in [
        (Tolerance::Lossless, DitherMode::None),
        (Tolerance::Absolute { max_error: 3.0 }, DitherMode::None),
        (
            Tolerance::Absolute { max_error: 3.0 },
            DitherMode::Seeded(seed),
        ),
    ] {
        let mut ref_enc: Option<Vec<u8>> = None;
        let mut ref_dec: Option<Vec<u8>> = None;
        for threads in [1usize, 2, 4, 8, 0] {
            let cfg = EncodeConfig {
                nodata: NodataValue::Bits((-32768i16 as u16) as u64),
                tolerance: tol,
                dither,
                subchunk_shape: sc.clone(),
                num_threads: threads,
                ..EncodeConfig::default()
            };
            let (enc, stats) = encode_array(&i16_bytes, Dtype::I16, &shape, &cfg).unwrap();
            assert_eq!(stats.num_subchunks, 18);
            if let Some(ref r) = ref_enc {
                assert_eq!(&enc, r, "I16 encode mismatch at threads={threads}");
            } else {
                ref_enc = Some(enc.clone());
            }
            let dec = decode_array_with_threads(&enc, n, threads).unwrap();
            assert_eq!(dec.shape, shape);
            assert_eq!(dec.dtype, Dtype::I16);
            if matches!(tol, Tolerance::Lossless) {
                assert_eq!(dec.data, i16_bytes);
            }
            if let Some(ref rd) = ref_dec {
                assert_eq!(&dec.data, rd, "I16 decode mismatch at threads={threads}");
            } else {
                ref_dec = Some(dec.data);
            }
        }
    }

    // 2. F32 with NaN across Lossless, Relative, Relative+Dither, FloatAbs, FloatAbs+Dither.
    let mut f32_bytes = Vec::with_capacity(n * 4);
    for idx in 0..n {
        let bits: u32 = if idx % 31 == 0 {
            f32::NAN.to_bits()
        } else if idx % 37 == 0 {
            (-0.0f32).to_bits()
        } else {
            let v = ((idx as f32) * 0.137 - 42.5) + ((idx % 16) as f32) * 0.05;
            v.to_bits()
        };
        f32_bytes.extend_from_slice(&bits.to_le_bytes());
    }
    for (tol, dither) in [
        (Tolerance::Lossless, DitherMode::None),
        (Tolerance::LosslessUnsignedZero, DitherMode::None),
        (Tolerance::Relative { keepbits: 10 }, DitherMode::None),
        (
            Tolerance::Relative { keepbits: 10 },
            DitherMode::SeededWithRelative(seed),
        ),
        (Tolerance::Absolute { max_error: 0.02 }, DitherMode::None),
        (
            Tolerance::Absolute { max_error: 0.02 },
            DitherMode::Seeded(seed),
        ),
    ] {
        let mut ref_enc: Option<Vec<u8>> = None;
        let mut ref_dec: Option<Vec<u8>> = None;
        for threads in [1usize, 2, 4, 8, 0] {
            let cfg = EncodeConfig {
                nodata: NodataValue::FloatNaN,
                tolerance: tol,
                dither,
                subchunk_shape: sc.clone(),
                num_threads: threads,
                ..EncodeConfig::default()
            };
            let (enc, stats) = encode_array(&f32_bytes, Dtype::F32, &shape, &cfg).unwrap();
            assert_eq!(stats.num_subchunks, 18);
            if let Some(ref r) = ref_enc {
                assert_eq!(&enc, r, "F32 encode mismatch at threads={threads}");
            } else {
                ref_enc = Some(enc.clone());
            }
            let dec = decode_array_with_threads(&enc, n, threads).unwrap();
            if matches!(tol, Tolerance::Lossless) {
                assert_eq!(dec.data, f32_bytes);
            }
            if let Some(ref rd) = ref_dec {
                assert_eq!(&dec.data, rd, "F32 decode mismatch at threads={threads}");
            } else {
                ref_dec = Some(dec.data);
            }
        }
    }

    // 3. Multi-batch parallel decode (`> MAX_PAR_DECODE_BATCH_U64 = 2_097_152` elements) +
    //    symmetric `Channel` vs `Identity`/`Homogeneous` pass pricing on uncorrelated bands with
    //    heterogeneous per-band variance (`SliceKMode::LastAxis` without wasted zero-gain flags).
    let big_n = 2_162_688usize; // > 2_097_152 -> exercises multiple bounded L3 batches in `decode_subchunks_parallel`
    let big_shape = [33, 256, 256];
    let mut big_u8 = vec![0u8; big_n];
    for z in 0..33usize {
        for y in 0..256usize {
            let row = (z * 256 + y) * 256;
            for x in 0..256usize {
                big_u8[row + x] = ((z * 7 + y * 3 + x) & 0xFF) as u8;
            }
        }
    }
    let cfg_big = EncodeConfig {
        num_threads: 4,
        ..EncodeConfig::with_effort(Effort::Fast)
    };
    let (enc_big, stats_big) = encode_array(&big_u8, Dtype::U8, &big_shape, &cfg_big).unwrap();
    assert!(stats_big.num_subchunks > 64);
    let dec_big_1 = decode_array_with_threads(&enc_big, big_n, 1).unwrap();
    let dec_big_4 = decode_array_with_threads(&enc_big, big_n, 4).unwrap();
    assert_eq!(dec_big_1.data, big_u8);
    assert_eq!(dec_big_4.data, big_u8);

    // 4-band `[32, 32, 4]` where bands 0..2 are quiet (`[-2, 2]`) and band 3 has wide range (`[-8000, 8000]`)
    // with zero cross-band correlation: `enable_slice_k = true` must beat `enable_slice_k = false` cleanly
    // without wasted channel gains, and round-trip bit-exact across 1D and 3D cascades.
    let mb_shape = [32, 32, 4];
    let mut mb_bytes = Vec::with_capacity(32 * 32 * 4 * 2);
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    for y in 0..32i32 {
        for x in 0..32i32 {
            let base_spatial = y * 40 + x * 15;
            for c in 0..4usize {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let noise = ((rng & 0xFFFF) as i32) - 32768;
                let v: i16 = if c < 3 {
                    (base_spatial + (noise % 3)) as i16
                } else {
                    (noise / 4) as i16
                };
                mb_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let cfg_slice = EncodeConfig {
        order_strategy: OrderStrategy::Fixed(DimPlan::identity(3)),
        enable_slice_k: true,
        num_threads: 1,
        ..EncodeConfig::default()
    };
    let cfg_noslice = EncodeConfig {
        enable_slice_k: false,
        ..cfg_slice.clone()
    };
    let (enc_sl, _) = encode_array(&mb_bytes, Dtype::I16, &mb_shape, &cfg_slice).unwrap();
    let (enc_ns, _) = encode_array(&mb_bytes, Dtype::I16, &mb_shape, &cfg_noslice).unwrap();
    assert!(
        enc_sl.len() + 200 < enc_ns.len(),
        "expected LastAxis SliceK to save >200B on heterogeneous bands ({} vs {})",
        enc_sl.len(),
        enc_ns.len()
    );
    assert_eq!(decode_array(&enc_sl, 4096).unwrap().data, mb_bytes);
}

#[test]
fn box_partial_decode_and_parallel_assemble_match_full_decode() {
    use lpcodec::{
        decode_array_with_threads, gather_box_partial_decode,
        gather_box_partial_decode_with_threads, gather_partial_decode_with_threads,
        parse_chunk_directory_prefix, plan_box_partial_decode, plan_partial_decode,
    };

    // 1. 3D chunk with non-divisible remainder sub-chunks `[19, 35, 37]` and `sc_shape = [6, 11, 13]`.
    let shape = [19usize, 35, 37];
    let n: usize = shape.iter().product();
    let mut raw = Vec::with_capacity(n * 4);
    for z in 0..shape[0] {
        for y in 0..shape[1] {
            for x in 0..shape[2] {
                let idx = (z * shape[1] + y) * shape[2] + x;
                let v: i32 = if idx % 41 == 0 {
                    -999_999
                } else {
                    (z as i32) * 500 - (y as i32) * 19 + (x as i32) * 7 + ((idx % 13) as i32)
                };
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let cfg = EncodeConfig {
        nodata: NodataValue::Bits((-999_999i32 as u32) as u64),
        subchunk_shape: Some(vec![6, 11, 13]),
        ..EncodeConfig::default()
    };
    let (enc, _) = encode_array(&raw, Dtype::I32, &shape, &cfg).unwrap();
    for th in [1usize, 2, 4, 0] {
        assert_eq!(decode_array_with_threads(&enc, n, th).unwrap().data, raw);
    }

    let dir = parse_chunk_directory_prefix(&enc[..enc.len().min(4096)], n).unwrap();
    for (b_start, b_shape) in [
        ([0usize, 0, 0], [1usize, 1, 1]),
        ([4, 9, 10], [9, 16, 20]),   // crosses multiple tile boundaries in all 3 dims
        ([18, 33, 34], [1, 2, 3]),   // hits clipped remainder corner tile
        ([5, 10, 12], [0, 4, 5]),    // empty box
        ([19, 35, 37], [0, 0, 0]),   // empty box at upper bound
    ] {
        let bplan = plan_box_partial_decode(&dir, &b_start, &b_shape).unwrap();
        let fetched: Vec<&[u8]> = bplan
            .tile_byte_ranges()
            .iter()
            .map(|&(off, len_opt)| match len_opt {
                Some(l) => &enc[off as usize..(off + l) as usize],
                None => &enc[off as usize..],
            })
            .collect();

        // Build matching coordinate list for cross-check against `plan_partial_decode`.
        let mut coords = Vec::new();
        let mut expected = Vec::new();
        for z in b_start[0]..b_start[0] + b_shape[0] {
            for y in b_start[1]..b_start[1] + b_shape[1] {
                for x in b_start[2]..b_start[2] + b_shape[2] {
                    coords.extend_from_slice(&[z, y, x]);
                    let flat = ((z * shape[1] + y) * shape[2] + x) * 4;
                    expected.extend_from_slice(&raw[flat..flat + 4]);
                }
            }
        }
        let got_auto = gather_box_partial_decode(&dir, &bplan, &fetched).unwrap();
        assert_eq!(got_auto, expected);
        for th in [1usize, 2, 4, 0] {
            let got_th =
                gather_box_partial_decode_with_threads(&dir, &bplan, &fetched, th).unwrap();
            assert_eq!(got_th, expected);
        }

        let cplan = plan_partial_decode(&dir, bplan.num_elems(), &coords).unwrap();
        let cfetched: Vec<&[u8]> = cplan
            .tile_byte_ranges()
            .iter()
            .map(|&(off, len_opt)| match len_opt {
                Some(l) => &enc[off as usize..(off + l) as usize],
                None => &enc[off as usize..],
            })
            .collect();
        for th in [1usize, 2, 0] {
            let got_c = gather_partial_decode_with_threads(&dir, &cplan, &cfetched, th).unwrap();
            assert_eq!(got_c, expected);
        }
    }

    // Out-of-bounds box slices must fail cleanly.
    assert!(plan_box_partial_decode(&dir, &[0, 0, 37], &[1, 1, 1]).is_err());
    assert!(plan_box_partial_decode(&dir, &[0, 0], &[1, 1]).is_err());

    // 2. 0D scalar box partial decode.
    let (enc_0d, _) =
        encode_array(&4242i16.to_le_bytes(), Dtype::I16, &[], &EncodeConfig::default()).unwrap();
    let dir_0d = parse_chunk_directory_prefix(&enc_0d, 1).unwrap();
    let bp_0d = plan_box_partial_decode(&dir_0d, &[], &[]).unwrap();
    assert_eq!(bp_0d.num_elems(), 1);
    let (off0, len0) = bp_0d.tile_byte_ranges()[0];
    assert!(len0.is_none());
    let got_0d =
        gather_box_partial_decode_with_threads(&dir_0d, &bp_0d, &[&enc_0d[off0 as usize..]], 2)
            .unwrap();
    assert_eq!(got_0d, 4242i16.to_le_bytes());

    // 3. Axis-0-only tiling (`grid[1..] == 1` -> `concat_axis0_packed_tiles`) AND high-segment 4D
    //    tiling (`num_segs >= 131_072` -> parallel `assemble_packed_tiles_parallel`).
    let s_ax0 = [257usize, 256]; // 65,792 elems; sc_shape [32, 256] -> grid [9, 1]
    let ax0_u16: Vec<u8> = (0..(s_ax0[0] * s_ax0[1]))
        .flat_map(|i| ((i * 13 + (i >> 5)) as u16).to_le_bytes())
        .collect();
    let cfg_ax0 = EncodeConfig {
        subchunk_shape: Some(vec![32, 256]),
        ..EncodeConfig::with_effort(Effort::Fast)
    };
    let (enc_ax0, _) = encode_array(&ax0_u16, Dtype::U16, &s_ax0, &cfg_ax0).unwrap();
    assert_eq!(
        decode_array_with_threads(&enc_ax0, s_ax0[0] * s_ax0[1], 4).unwrap().data,
        ax0_u16
    );

    let s_4d = [16usize, 64, 64, 8]; // 524,288 elems; num_rows = 65,536, grid[3] = 2 -> num_segs = 131,072
    let raw_4d: Vec<u8> = (0..s_4d.iter().product::<usize>())
        .map(|i| ((i * 7 + (i >> 6)) & 0xFF) as u8)
        .collect();
    let cfg_4d = EncodeConfig {
        subchunk_shape: Some(vec![8, 32, 32, 4]),
        num_threads: 4,
        ..EncodeConfig::with_effort(Effort::Fast)
    };
    let (enc_4d, _) = encode_array(&raw_4d, Dtype::U8, &s_4d, &cfg_4d).unwrap();
    assert_eq!(
        decode_array_with_threads(&enc_4d, raw_4d.len(), 4).unwrap().data,
        raw_4d
    );
}

#[test]
fn heteroscedastic_sigma_and_max_error_maps_beat_global_min_and_hold_per_pixel_bounds() {
    use lpcodec::{
        DitherMode, decode_array_with_threads, encode_array_heteroscedastic,
        encode_array_noise_sigma_map,
    };

    // 1. Sparse 3D float32 satellite grid (TROPOMI-like: >80% NaN including all-NaN sub-chunks,
    //    plus 12x heteroscedastic uncertainty gradient 0.85 .. 10.2 ppbv across sub-chunks,
    //    with NaN in `sigma` at masked pixels and +/-Inf outlier pixels).
    let shape = [8usize, 32, 32]; // 8192 elements; sc_shape [2, 8, 8] -> 64 sub-chunks
    let n: usize = shape.iter().product();
    let mut ch4_vals = vec![f32::NAN; n];
    let mut sigma_vals = vec![f64::NAN; n];
    for t in 0..shape[0] {
        for y in 0..shape[1] {
            for x in 0..shape[2] {
                let idx = (t * shape[1] + y) * shape[2] + x;
                // Keep polar-night sub-chunks (t < 4 or y < 16) 100% NaN; populate clear-sky swaths
                if t >= 4 && y >= 16 && (x + y + t) % 5 != 0 {
                    ch4_vals[idx] = 1880.0 + (t as f32) * 1.2 + (y as f32) * 0.35 + (x as f32) * 0.15;
                    // Uncertainty spans 0.85 ppbv (x < 8) up to 10.2 ppbv (x >= 24)
                    sigma_vals[idx] = if x < 8 {
                        0.85
                    } else if x < 16 {
                        2.50
                    } else if x < 24 {
                        5.50
                    } else {
                        10.20
                    };
                }
            }
        }
    }
    // Inject +Inf at one valid slot with NaN sigma (non-finite float must still round-trip bit-exact)
    ch4_vals[(5 * 32 + 20) * 32 + 10] = f32::INFINITY;
    sigma_vals[(5 * 32 + 20) * 32 + 10] = f64::NAN;

    let raw_f32: Vec<u8> = ch4_vals.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
    let sigma_le: Vec<u8> = sigma_vals.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();

    let seed = [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
    let base_cfg = EncodeConfig {
        nodata: NodataValue::FloatNaN,
        subchunk_shape: Some(vec![2, 8, 8]),
        dither: DitherMode::Seeded(seed),
        num_threads: 1,
        ..EncodeConfig::default()
    };

    // Compare global conservative `sigma_min = 0.85` vs heteroscedastic `sigma_map` (`step_over_sigma = 1.0` => |err| <= 0.5 * sigma_i)
    let mut cfg_global = base_cfg.clone();
    cfg_global.tolerance = Tolerance::from_noise_sigma(0.85, 1.0);
    let (enc_global, _) = encode_array(&raw_f32, Dtype::F32, &shape, &cfg_global).unwrap();

    let (enc_het_1t, stats_het) =
        encode_array_noise_sigma_map(&raw_f32, Dtype::F32, &shape, &base_cfg, &sigma_le, &shape, 1.0)
            .unwrap();
    let mut cfg_mt = base_cfg.clone();
    cfg_mt.num_threads = 4;
    let (enc_het_mt, _) =
        encode_array_noise_sigma_map(&raw_f32, Dtype::F32, &shape, &cfg_mt, &sigma_le, &shape, 1.0)
            .unwrap();
    assert_eq!(enc_het_1t, enc_het_mt, "heteroscedastic encode must be thread-count deterministic");
    assert!(stats_het.mode_all_nodata >= 32, "polar-night tiles must emit SC_MODE_ALL_NODATA");
    assert!(
        enc_het_1t.len() + 120 < enc_global.len(),
        "heteroscedastic per-subchunk sigma should beat global sigma_min ({} vs {} bytes)",
        enc_het_1t.len(),
        enc_global.len()
    );

    let dec = decode_array_with_threads(&enc_het_1t, n, 2).unwrap();
    for (i, c) in dec.data.chunks_exact(4).enumerate() {
        let got_bits = u32::from_le_bytes(c.try_into().unwrap());
        let orig = ch4_vals[i];
        if orig.is_nan() || !orig.is_finite() {
            assert_eq!(got_bits, orig.to_bits(), "NaN/Inf mismatch at {i}");
        } else {
            let got = f32::from_bits(got_bits) as f64;
            let bound = 0.5 * sigma_vals[i];
            assert!(
                (got - orig as f64).abs() <= bound,
                "pixel {i} error {} exceeded 0.5*sigma = {bound}",
                (got - orig as f64).abs()
            );
        }
    }

    // 2. Integer `I16` heteroscedastic `max_error` map with `nodata = -9999` and `0 -> 0` exact.
    let mut i16_raw = Vec::with_capacity(256 * 2);
    let mut i16_err = Vec::with_capacity(256 * 8);
    let mut i16_orig = Vec::with_capacity(256);
    for i in 0..256usize {
        let v: i16 = if i < 64 {
            -9999
        } else if i % 19 == 0 {
            0
        } else {
            ((i as i32) * 11 - 1200) as i16
        };
        let err: f64 = if i < 64 {
            f64::NAN // masked nodata tile allows NaN error
        } else if i < 128 {
            1.0 // step = 3 (|err| <= 1)
        } else {
            12.0 // step = 25 (|err| <= 12)
        };
        i16_orig.push((v, err));
        i16_raw.extend_from_slice(&v.to_le_bytes());
        i16_err.extend_from_slice(&err.to_bits().to_le_bytes());
    }
    let cfg_i16 = EncodeConfig {
        nodata: NodataValue::from_int(Dtype::I16, -9999),
        subchunk_shape: Some(vec![64]),
        dither: DitherMode::Seeded(seed),
        ..EncodeConfig::default()
    };
    let (enc_i16, _) =
        encode_array_heteroscedastic(&i16_raw, Dtype::I16, &[256], &cfg_i16, &i16_err, &[256]).unwrap();
    let dec_i16 = decode_array(&enc_i16, 256).unwrap();
    for (i, c) in dec_i16.data.chunks_exact(2).enumerate() {
        let got = i16::from_le_bytes([c[0], c[1]]);
        let (orig, err) = i16_orig[i];
        if orig == -9999 || orig == 0 {
            assert_eq!(got, orig);
        } else {
            assert!(((got as i32 - orig as i32).abs() as f64) <= err);
        }
    }

    // 3. Reject NaN or negative `max_error` / `sigma` at valid finite pixels, and incompatible broadcast shapes.
    let bad_err: Vec<u8> = f64::NAN.to_bits().to_le_bytes().to_vec();
    assert!(
        encode_array_heteroscedastic(
            &1.0f32.to_le_bytes(),
            Dtype::F32,
            &[1],
            &EncodeConfig::default(),
            &bad_err,
            &[1],
        )
        .is_err()
    );
    assert!(
        encode_array_noise_sigma_map(
            &1.0f32.to_le_bytes(),
            Dtype::F32,
            &[1],
            &EncodeConfig::default(),
            &bad_err,
            &[1],
            1.0,
        )
        .is_err()
    );
    assert!(
        encode_array_noise_sigma_map(
            &1.0f32.to_le_bytes(),
            Dtype::F32,
            &[1],
            &EncodeConfig::default(),
            &1.0f64.to_bits().to_le_bytes(),
            &[1],
            -0.5,
        )
        .is_err()
    );

    // 4. Native NumPy-style broadcasting without `8 * N` expansion (`[]`, `[C, 1, 1]`, `[H, W]`, and `plan.total_bytes()`).
    let (t_len, c_len, h_len, w_len) = (2usize, 4usize, 6usize, 8usize);
    let total_4d = t_len * c_len * h_len * w_len;
    let mut raw_4d = Vec::with_capacity(total_4d * 4);
    let mut vals_4d = Vec::with_capacity(total_4d);
    for t in 0..t_len {
        for c in 0..c_len {
            for y in 0..h_len {
                for x in 0..w_len {
                    let v = ((t as f32) * 0.4 + (c as f32) * 1.5 + (y as f32) * 0.2 - (x as f32) * 0.13).sin();
                    vals_4d.push(v);
                    raw_4d.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    // 0D scalar `[]` broadcast
    let scalar_err = 0.01f64.to_bits().to_le_bytes();
    let cfg_4d = EncodeConfig {
        subchunk_shape: Some(vec![1, 1, 3, 4]),
        ..EncodeConfig::default()
    };
    let (enc_0d, _) = encode_array_heteroscedastic(
        &raw_4d,
        Dtype::F32,
        &[t_len, c_len, h_len, w_len],
        &cfg_4d,
        &scalar_err,
        &[],
    )
    .unwrap();
    let dec_0d = decode_array(&enc_0d, total_4d).unwrap();
    for (i, ch) in dec_0d.data.as_chunks::<4>().0.iter().enumerate() {
        let got = f32::from_le_bytes(*ch) as f64;
        assert!((got - vals_4d[i] as f64).abs() <= 0.01);
    }

    // Matryoshka per-channel `[C, 1, 1]` broadcast (`32` bytes for `C = 4`, zero global expansion!)
    let ch_errs = [0.002f64, 0.01, 0.05, 0.20];
    let mut ch_err_le = Vec::with_capacity(c_len * 8);
    for &e in &ch_errs {
        ch_err_le.extend_from_slice(&e.to_bits().to_le_bytes());
    }
    let (enc_ch, _) = encode_array_heteroscedastic(
        &raw_4d,
        Dtype::F32,
        &[t_len, c_len, h_len, w_len],
        &cfg_4d,
        &ch_err_le,
        &[c_len, 1, 1],
    )
    .unwrap();
    let dec_ch = decode_array(&enc_ch, total_4d).unwrap();
    for t in 0..t_len {
        for c in 0..c_len {
            for y in 0..h_len {
                for x in 0..w_len {
                    let idx = ((t * c_len + c) * h_len + y) * w_len + x;
                    let ch_bytes: [u8; 4] = dec_ch.data[idx * 4..idx * 4 + 4].try_into().unwrap();
                    let got = f32::from_le_bytes(ch_bytes) as f64;
                    assert!(
                        (got - vals_4d[idx] as f64).abs() <= ch_errs[c],
                        "ch {c} err {} > {}",
                        (got - vals_4d[idx] as f64).abs(),
                        ch_errs[c]
                    );
                }
            }
        }
    }

    // Spatial `[H, W]` sigma map broadcast over `[T, C, H, W]` + `plan.total_bytes()`
    let mut hw_sigma_le = Vec::with_capacity(h_len * w_len * 8);
    let mut hw_sigmas = Vec::with_capacity(h_len * w_len);
    for y in 0..h_len {
        for x in 0..w_len {
            let s = 0.01 + 0.02 * ((y + x) as f64);
            hw_sigmas.push(s);
            hw_sigma_le.extend_from_slice(&s.to_bits().to_le_bytes());
        }
    }
    let (enc_hw, _) = encode_array_noise_sigma_map(
        &raw_4d,
        Dtype::F32,
        &[t_len, c_len, h_len, w_len],
        &cfg_4d,
        &hw_sigma_le,
        &[h_len, w_len],
        1.0,
    )
    .unwrap();
    let dir_hw = lpcodec::parse_chunk_directory(&enc_hw, total_4d).unwrap();
    let box_plan = lpcodec::plan_box_partial_decode(&dir_hw, &[0, 0, 1, 2], &[1, 2, 3, 4]).unwrap();
    let expected_box_bytes: u64 = box_plan
        .tile_byte_ranges()
        .iter()
        .map(|(_, l)| l.unwrap())
        .sum();
    assert_eq!(box_plan.total_bytes(), Some(expected_box_bytes));
    let pt_plan = lpcodec::plan_partial_decode(&dir_hw, 2, &[0, 0, 0, 0, 1, 3, 5, 7]).unwrap();
    let expected_pt_bytes: u64 = pt_plan
        .tile_byte_ranges()
        .iter()
        .map(|(_, l)| l.unwrap())
        .sum();
    assert_eq!(pt_plan.total_bytes(), Some(expected_pt_bytes));
    let dec_hw = decode_array(&enc_hw, total_4d).unwrap();
    for idx in 0..total_4d {
        let hw_idx = idx % (h_len * w_len);
        let ch_bytes: [u8; 4] = dec_hw.data[idx * 4..idx * 4 + 4].try_into().unwrap();
        let got = f32::from_le_bytes(ch_bytes) as f64;
        assert!((got - vals_4d[idx] as f64).abs() <= 0.5 * hw_sigmas[hw_idx]);
    }

    // Reject incompatible broadcast shapes (rank > ndim, mismatched non-1 dim)
    assert!(
        encode_array_heteroscedastic(
            &raw_4d,
            Dtype::F32,
            &[t_len, c_len, h_len, w_len],
            &cfg_4d,
            &ch_err_le,
            &[c_len], // trailing axis is W=8 != C=4!
        )
        .is_err()
    );
    assert!(
        encode_array_heteroscedastic(
            &raw_4d,
            Dtype::F32,
            &[t_len, c_len, h_len, w_len],
            &cfg_4d,
            &scalar_err,
            &[1, 1, 1, 1, 1], // rank 5 > ndim 4!
        )
        .is_err()
    );
}

#[test]
fn multigen_seed_replay_and_reencode_preserving_dither() {
    use lpcodec::{
        DitherMode, Effort, OrderStrategy, SubchunkDither, encode_array_noise_sigma_map,
        encode_array_with_subchunk_dither, parse_chunk_directory, reencode_preserving_dither,
    };

    // 1. FloatAbs Auto-dithered chunk with a `< 36 B` edge remainder tile (`66` elements, `sc = [64]`):
    //    Tile 0 is `0xA6` (`Key`), Tile 1 has 2 elements (`9 B < 36 B`, `LosslessPassthrough`).
    let mut f_bytes = Vec::with_capacity(66 * 4);
    for i in 0..66usize {
        let v = 278.0f32 + 2.5f32 * ((i as f32) * 0.17f32).sin() + ((i * 37 % 19) as f32) * 0.011f32;
        f_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut cfg_fast = EncodeConfig::with_effort(Effort::Fast);
    cfg_fast.subchunk_shape = Some(vec![64]);
    cfg_fast.tolerance = Tolerance::Absolute { max_error: 0.05 };
    cfg_fast.dither = DitherMode::Auto;

    let (enc_g1, st_g1) = encode_array(&f_bytes, Dtype::F32, &[66], &cfg_fast).unwrap();
    assert!(st_g1.dither_chunk_key.is_some());
    assert!(st_g1.dither_chunk_key_u128().is_some());
    let dec_g1 = decode_array(&enc_g1, 66).unwrap();

    let dir_g1 = parse_chunk_directory(&enc_g1, 66).unwrap();
    let raw_keys = dir_g1.subchunk_dither_keys(&enc_g1).unwrap();
    assert_eq!(raw_keys.len(), 2);
    assert!(raw_keys[0].is_some());
    assert!(raw_keys[1].is_none()); // 2-element remainder tile (< 36 B) has no 0xA6 header

    let sc_plan = dir_g1.extract_subchunk_dither(&enc_g1).unwrap();
    assert!(matches!(sc_plan[0], SubchunkDither::Key(_)));
    assert_eq!(sc_plan[1], SubchunkDither::LosslessPassthrough);

    // Transcode Fast -> Default -> Best across 5 generations via `reencode_preserving_dither`:
    // decoded values must stay 100% bit-identical to Gen 1 on EVERY sample (including remainder tile 1)!
    let mut cur_enc = enc_g1.clone();
    for g in 2..=5 {
        let eff = if g % 2 == 0 { Effort::Default } else { Effort::Best };
        let mut cfg_re = EncodeConfig::with_effort(eff);
        cfg_re.tolerance = Tolerance::Absolute { max_error: 0.05 };
        let (next_enc, st_re) = reencode_preserving_dither(&cur_enc, 66, &cfg_re).unwrap();
        assert!(st_re.dither_chunk_key.is_none());
        let dec_re = decode_array(&next_enc, 66).unwrap();
        assert_eq!(dec_re.data, dec_g1.data, "bit drift at generation {g}");
        cur_enc = next_enc;
    }

    // Conflicting `subchunk_shape` on a dithered chunk must be rejected explicitly:
    let mut bad_re = EncodeConfig::with_effort(Effort::Best);
    bad_re.tolerance = Tolerance::Absolute { max_error: 0.05 };
    bad_re.subchunk_shape = Some(vec![32]);
    assert!(reencode_preserving_dither(&enc_g1, 66, &bad_re).is_err());

    // Wrong-length `subchunk_dither` slice must be rejected:
    assert!(
        encode_array_with_subchunk_dither(&dec_g1.data, Dtype::F32, &[66], &cfg_fast, &sc_plan[..1])
            .is_err()
    );

    // 2. Tiny `<= 36 B` Auto-dithered chunk (`2x2` float32 = 16 B raw, zero 0xA6 headers):
    let tiny_bytes: Vec<u8> = [278.8414f32, 279.6076f32, -12.345f32, 0.0f32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut cfg_tiny = EncodeConfig::with_effort(Effort::Fast);
    cfg_tiny.tolerance = Tolerance::Absolute { max_error: 0.05 };
    cfg_tiny.dither = DitherMode::Seeded([0, 0, 0, 0]);
    let (enc_tiny1, _) = encode_array(&tiny_bytes, Dtype::F32, &[2, 2], &cfg_tiny).unwrap();
    let dec_tiny1 = decode_array(&enc_tiny1, 4).unwrap();
    let mut cfg_tiny_best = EncodeConfig::with_effort(Effort::Best);
    cfg_tiny_best.tolerance = Tolerance::Absolute { max_error: 0.05 };
    let (enc_tiny2, _) = reencode_preserving_dither(&enc_tiny1, 4, &cfg_tiny_best).unwrap();
    let dec_tiny2 = decode_array(&enc_tiny2, 4).unwrap();
    assert_eq!(dec_tiny2.data, dec_tiny1.data);

    // 3. IntAbs Auto-dithered 2D chunk AND FloatRel AutoWithRelative 2D chunk:
    let mut i_bytes = Vec::with_capacity(200 * 2);
    for i in 0..200i16 {
        let v = (i * 13 - 900).wrapping_add((i * 7) % 11);
        i_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut cfg_i = EncodeConfig::with_effort(Effort::Fast);
    cfg_i.subchunk_shape = Some(vec![8, 8]);
    cfg_i.tolerance = Tolerance::Absolute { max_error: 7.0 };
    cfg_i.dither = DitherMode::Auto;
    let (enc_i1, st_i1) = encode_array(&i_bytes, Dtype::I16, &[10, 20], &cfg_i).unwrap();
    assert!(st_i1.dither_chunk_key.is_some());
    let dec_i1 = decode_array(&enc_i1, 200).unwrap();
    let mut cfg_i_best = EncodeConfig::with_effort(Effort::Best);
    cfg_i_best.tolerance = Tolerance::Absolute { max_error: 7.0 };
    let (enc_i2, _) = reencode_preserving_dither(&enc_i1, 200, &cfg_i_best).unwrap();
    assert_eq!(decode_array(&enc_i2, 200).unwrap().data, dec_i1.data);

    let mut cfg_rel = EncodeConfig::with_effort(Effort::Fast);
    cfg_rel.subchunk_shape = Some(vec![32]);
    cfg_rel.tolerance = Tolerance::Relative { keepbits: 10 };
    cfg_rel.dither = DitherMode::AutoWithRelative;
    let (enc_r1, st_r1) = encode_array(&f_bytes, Dtype::F32, &[66], &cfg_rel).unwrap();
    assert!(st_r1.dither_chunk_key.is_some());
    let dec_r1 = decode_array(&enc_r1, 66).unwrap();
    let mut cfg_rel_best = EncodeConfig::with_effort(Effort::Best);
    cfg_rel_best.tolerance = Tolerance::Relative { keepbits: 10 };
    let (enc_r2, _) = reencode_preserving_dither(&enc_r1, 66, &cfg_rel_best).unwrap();
    assert_eq!(decode_array(&enc_r2, 66).unwrap().data, dec_r1.data);

    // 4. Undithered lossy chunk (simulating `LPCodec-Micro` gateway stream):
    //    `reencode_preserving_dither` forces `DitherMode::None` AND allows merging subchunks `[10, 5] -> [10, 20]`!
    let mut cfg_mcu = EncodeConfig {
        order_strategy: OrderStrategy::GreedyCorr,
        subchunk_shape: Some(vec![10, 5]),
        tolerance: Tolerance::Absolute { max_error: 7.0 },
        dither: DitherMode::None,
        ..EncodeConfig::default()
    };
    let (enc_mcu, st_mcu) = encode_array(&i_bytes, Dtype::I16, &[10, 20], &cfg_mcu).unwrap();
    assert!(st_mcu.dither_chunk_key.is_none());
    let dec_mcu = decode_array(&enc_mcu, 200).unwrap();
    cfg_mcu.order_strategy = OrderStrategy::Exhaustive;
    cfg_mcu.subchunk_shape = Some(vec![10, 20]);
    cfg_mcu.dither = DitherMode::Auto; // even if caller left Auto, reencode forces None on undithered source!
    let (enc_gw, st_gw) = reencode_preserving_dither(&enc_mcu, 200, &cfg_mcu).unwrap();
    assert_eq!(st_gw.subchunk_shape, vec![10, 20]);
    assert_eq!(decode_array(&enc_gw, 200).unwrap().data, dec_mcu.data);

    // 5. Coarser tolerance on an undithered chunk is rejected rather than silently introducing drift:
    cfg_mcu.tolerance = Tolerance::Absolute { max_error: 25.0 };
    assert!(reencode_preserving_dither(&enc_mcu, 200, &cfg_mcu).is_err());

    // 6. Parameter-free (`Tolerance::Lossless` default) `reencode_preserving_dither` on a
    //    heteroscedastic `noise_sigma_map` chunk upgrades `Fast -> Best` while keeping the `0xA6`
    //    lossy footprint AND introducing 0 additional error without needing `sigma` again!
    let mut het_sigma = Vec::with_capacity(66 * 8);
    for i in 0..66usize {
        let sig = if i < 32 { 0.02f64 } else { 0.40f64 };
        het_sigma.extend_from_slice(&sig.to_bits().to_le_bytes());
    }
    let mut cfg_het_fast = EncodeConfig::with_effort(Effort::Fast);
    cfg_het_fast.subchunk_shape = Some(vec![32]);
    let (enc_het1, _) =
        encode_array_noise_sigma_map(&f_bytes, Dtype::F32, &[66], &cfg_het_fast, &het_sigma, &[66], 1.0)
            .unwrap();
    let dec_het1 = decode_array(&enc_het1, 66).unwrap();
    let (enc_het2, _) =
        reencode_preserving_dither(&enc_het1, 66, &EncodeConfig::with_effort(Effort::Best)).unwrap();
    assert_eq!(decode_array(&enc_het2, 66).unwrap().data, dec_het1.data);
}

#[test]
fn short_axis_ar1_length_2_body_and_length_3_delta_improvement() {
    // 1. Length-3 leading delta axis `[3, 64, 64]` with quadratic trajectory along `t = 0..3`:
    //    `d1 = d0` (`(c1 = 16, c2 = 0)` / 1-tap `AR(1)` on deltas) crushes `t = 2` residuals!
    let shape3 = [3usize, 64, 64];
    let n3 = 3 * 64 * 64;
    let mut raw3 = Vec::with_capacity(n3 * 4);
    for t in 0..3i32 {
        for y in 0..64i32 {
            for x in 0..64i32 {
                // Smooth ramp along t with spatially varying velocity (y*30 + x*12) + tiny noise:
                let vel = y * 30 + x * 12;
                let jitter = ((t * 7 + y * 3 + x * 5) % 3) - 1;
                let v: i32 = 10_000 + t * vel + jitter;
                raw3.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let cfg_fixed3 = EncodeConfig {
        order_strategy: OrderStrategy::Fixed(DimPlan::identity(3)),
        subchunk_shape: Some(vec![3, 64, 64]),
        ..EncodeConfig::default()
    };
    let (enc3, _) = encode_array(&raw3, Dtype::I32, &shape3, &cfg_fixed3).unwrap();
    assert_eq!(decode_array(&enc3, n3).unwrap().data, raw3);
    // Without `axis_len == 3` delta AR(1) `(c1 = 16, c2 = 0)`, `t = 2` emitted full `vel` (~12 bits/px = ~6 KB);
    // with `(16, 0)`, `t = 2` emits `jitter` (~2 bits/px), keeping total chunk well under 4.5 KB!
    assert!(
        enc3.len() < 4500,
        "expected length-3 delta AR(1) to compress `[3, 64, 64]` ramp < 4500 B, got {} B",
        enc3.len()
    );

    // 2. Non-trailing length-2 homogeneous body axis `[32, 2, 32]` (`p = 1 < m - 1`) with strong
    //    `0.875x` (`c1 = 14, c2 = 0`) correlation across the 2-slice middle axis:
    let shape2 = [32usize, 2, 32];
    let n2 = 32 * 2 * 32;
    let mut raw2 = Vec::with_capacity(n2 * 2);
    let mut rng: u64 = 0xCAFE_BABE_1234_5678;
    let mut slice0 = vec![0i16; 32 * 32];
    for i in 0..(32 * 32) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        slice0[i] = (((rng & 0x0FFF) as i32) - 2048) as i16;
    }
    for y in 0..32usize {
        for s in 0..2usize {
            for x in 0..32usize {
                let base = slice0[y * 32 + x] as i32;
                let v = if s == 0 { base } else { (base * 14) / 16 } as i16;
                raw2.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let cfg_fixed2 = EncodeConfig {
        order_strategy: OrderStrategy::Fixed(DimPlan::identity(3)),
        subchunk_shape: Some(vec![32, 2, 32]),
        ..EncodeConfig::default()
    };
    let (enc2, _) = encode_array(&raw2, Dtype::I16, &shape2, &cfg_fixed2).unwrap();
    assert_eq!(decode_array(&enc2, n2).unwrap().data, raw2);
    // Without `axis_len == 2` body AR(1), 12-bit i.i.d. white noise falls back to `SC_MODE_RAW` (4,098 B);
    // with `c1 = 14` on `p = 1`, `enc2` drops below 3,020 B (~2,991 B, saving >1,050 B).
    assert!(
        enc2.len() < 3020,
        "expected non-trailing length-2 body AR(1) to compress < 3020 B, got {} B",
        enc2.len()
    );
}

#[test]
fn float_rel_dither_octave_crossings_no_fallback_sigma_policy_and_max_subchunk_shape() {
    use lpcodec::{
        DitherMode, InvalidMapEntryPolicy, Tolerance, encode_array_noise_sigma_map_with_policy,
        parse_chunk_directory,
    };

    // 1. Exact TROPOMI CH4_uncertainty reproducers (`2.0005`, `4.0005`, `8.00085`, plus upward
    //    octave carries `1.9998`, `3.9998`, `7.9995`): must NEVER fall back to undithered `bitround`!
    let tol = Tolerance::relative_max_error(0.01);
    assert_eq!(tol.resolved_keepbits(Dtype::F32), Some(6));
    assert_eq!(tol.resolved_keepbits(Dtype::BF16), Some(6));
    assert_eq!(Tolerance::relative_keepbits(10).resolved_keepbits(Dtype::F16), None);
    let eff_eps = tol.effective_max_rel_error(Dtype::F32).unwrap();
    assert!((eff_eps - 1.0 / 129.0).abs() < 1e-15, "eff_eps={eff_eps}");
    assert_eq!(Tolerance::Lossless.effective_max_rel_error(Dtype::F32), Some(0.0));
    assert_eq!(Tolerance::Absolute { max_error: 0.1 }.effective_max_rel_error(Dtype::F32), None);

    for &val in &[2.0005f32, 4.0005, 8.00085, 1.9998, 3.9998, 7.9995] {
        let raw: Vec<u8> = std::iter::repeat_n(val, 256)
            .flat_map(|x| x.to_bits().to_le_bytes())
            .collect();
        let cfg = EncodeConfig {
            tolerance: tol,
            dither: DitherMode::seeded_with_relative_u128(1),
            ..EncodeConfig::default()
        };
        let (enc, stats) = encode_array(&raw, Dtype::F32, &[256], &cfg).unwrap();
        assert_eq!(stats.num_subchunks, 1);
        assert_eq!(stats.mode_dithered, 1, "expected 0xA6 dithered subchunk for {val}");
        let dir = parse_chunk_directory(&enc, 256).unwrap();
        let dkeys = dir.subchunk_dither_keys(&enc).unwrap();
        assert!(dkeys[0].is_some(), "expected Some(sc_key) for {val}, got None!");
        // Check `aux = drop_dith == (23 - 6) - 1 == 16` in the 0xA6 header!
        let m0 = dir.tile_meta(0).unwrap();
        assert_eq!(enc[m0.byte_offset], 0xA6);
        assert_eq!(enc[m0.byte_offset + 2], 16, "expected drop_dith = 16 (p_wire = 7)");

        let dec = decode_array(&enc, 256).unwrap();
        let mut errs = Vec::with_capacity(256);
        for c in dec.data.chunks_exact(4) {
            let x_hat = f32::from_bits(u32::from_le_bytes(c.try_into().unwrap())) as f64;
            let rel = (x_hat - val as f64).abs() / (val as f64);
            assert!(rel <= eff_eps, "rel error {rel} > {eff_eps} on {val}");
            assert!(rel <= 0.0040, "expected p_wire=7 peak rel error < 0.40%, got {rel} on {val}");
            errs.push(x_hat - val as f64);
        }
        let mean_e: f64 = errs.iter().sum::<f64>() / (errs.len() as f64);
        let var_e: f64 = errs.iter().map(|e| (e - mean_e).powi(2)).sum::<f64>();
        assert!(var_e > 0.0, "dithered constant array must not collapse to constant!");
    }

    // Smoothly varying field spanning octaves `[0.85 .. 10.0]` (`1.0`, `2.0`, `4.0`, `8.0` crossings):
    let n_ramp = 4096usize;
    let ramp_vals: Vec<f32> = (0..n_ramp)
        .map(|i| 0.85f32 + 9.15f32 * (i as f32 / (n_ramp - 1) as f32))
        .collect();
    let ramp_raw: Vec<u8> = ramp_vals.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
    let cfg_ramp = EncodeConfig {
        tolerance: tol,
        subchunk_shape: Some(vec![256]),
        dither: DitherMode::seeded_with_relative_u128(42),
        ..EncodeConfig::default()
    };
    let (enc_r, st_r) = encode_array(&ramp_raw, Dtype::F32, &[n_ramp], &cfg_ramp).unwrap();
    assert_eq!(st_r.num_subchunks, 16);
    assert_eq!(st_r.mode_dithered, 16, "0/16 subchunks may fall back on octave crossings");
    let dec_r = decode_array(&enc_r, n_ramp).unwrap();
    let r_errs: Vec<f64> = dec_r
        .data
        .chunks_exact(4)
        .zip(ramp_vals.iter())
        .map(|(c, &x0)| {
            let x1 = f32::from_bits(u32::from_le_bytes(c.try_into().unwrap())) as f64;
            let rel = (x1 - x0 as f64).abs() / (x0 as f64);
            assert!(rel <= eff_eps);
            (x1 - x0 as f64) / (x0 as f64)
        })
        .collect();
    let m_r = r_errs.iter().sum::<f64>() / (n_ramp as f64);
    let num_ac: f64 = r_errs.windows(2).map(|w| (w[0] - m_r) * (w[1] - m_r)).sum();
    let den_ac: f64 = r_errs.iter().map(|e| (e - m_r).powi(2)).sum();
    let ac1 = num_ac / den_ac;
    assert!(ac1.abs() < 0.06, "expected whitened lag-1 error autocorrelation, got {ac1}");

    // 2. Pre-quantized exact decimal grid (`0.0001 * k`) with finer `max_error = 4e-5` and dither:
    //    must encode losslessly (`0` error), NEVER re-quantizing onto an incommensurate undithered grid!
    let dec_grid_raw: Vec<u8> = (0..64i32)
        .flat_map(|k| (((k - 32) as f64) * 1e-4).to_bits().to_le_bytes())
        .collect();
    let cfg_dg = EncodeConfig {
        tolerance: Tolerance::Absolute { max_error: 4e-5 },
        dither: DitherMode::seeded_u128(99),
        ..EncodeConfig::default()
    };
    let (enc_dg, st_dg) = encode_array(&dec_grid_raw, Dtype::F64, &[64], &cfg_dg).unwrap();
    assert_eq!(st_dg.mode_dithered, 0);
    assert_eq!(decode_array(&enc_dg, 64).unwrap().data, dec_grid_raw);

    // 3. `InvalidMapEntryPolicy::Lossless` with `NaN` and negative `-9999.0` uncertainties at valid pixels:
    let shape_h = [2usize, 64];
    let mut h_data = Vec::with_capacity(128 * 4);
    let mut h_sigma = Vec::with_capacity(128 * 8);
    for t in 0..2usize {
        for x in 0..64usize {
            let val: f32 = if x < 8 { f32::NAN } else { 1850.0 + (x as f32) * 0.25 };
            let sig: f64 = if x < 8 {
                f64::NAN // NaN sigma at NaN data -> ignored on BOTHtiles!
            } else if t == 0 && x == 20 {
                f64::NAN // NaN sigma at valid data in tile 0 -> tile 0 becomes lossless!
            } else if t == 0 && x == 21 {
                -9999.0 // negative fill sentinel in sigma -> also lossless!
            } else {
                0.4 // tile 1 has valid sigma = 0.4 -> dithered at +-0.2!
            };
            h_data.extend_from_slice(&val.to_bits().to_le_bytes());
            h_sigma.extend_from_slice(&sig.to_bits().to_le_bytes());
        }
    }
    let cfg_h = EncodeConfig {
        nodata: NodataValue::FloatNaN,
        subchunk_shape: Some(vec![1, 64]),
        dither: DitherMode::seeded_u128(777),
        ..EncodeConfig::default()
    };
    assert!(
        lpcodec::encode_array_noise_sigma_map(&h_data, Dtype::F32, &shape_h, &cfg_h, &h_sigma, &shape_h, 1.0)
            .is_err()
    );
    let (enc_h, st_h) = encode_array_noise_sigma_map_with_policy(
        &h_data,
        Dtype::F32,
        &shape_h,
        &cfg_h,
        &h_sigma,
        &shape_h,
        1.0,
        InvalidMapEntryPolicy::Lossless,
    )
    .unwrap();
    assert_eq!(st_h.num_subchunks, 2);
    assert_eq!(st_h.mode_dithered, 1, "tile 0 lossless, tile 1 dithered");
    let dec_h = decode_array(&enc_h, 128).unwrap();
    // Tile 0 (`0..64`) is bit-exact on all valid pixels (`8..64`):
    assert_eq!(&dec_h.data[8 * 4..64 * 4], &h_data[8 * 4..64 * 4]);
    // Tile 1 (`64..128`) obeys `|err| <= 0.2`:
    for i in (64 + 8)..128 {
        let orig = f32::from_bits(u32::from_le_bytes(h_data[i * 4..i * 4 + 4].try_into().unwrap()));
        let rec = f32::from_bits(u32::from_le_bytes(dec_h.data[i * 4..i * 4 + 4].try_into().unwrap()));
        assert!(((rec as f64) - (orig as f64)).abs() <= 0.2);
    }

    // 4. `max_subchunk_shape = Some(vec![4, 0, 0])` caps axis 0 (`T <= 4`) while keeping `(Y, X)` large:
    let cube_shape = [16usize, 64, 64];
    let cube_n = 16 * 64 * 64;
    let cube_raw: Vec<u8> = (0..cube_n)
        .map(|i| (((i / 4096) * 5 + ((i / 64) % 64) * 2 + (i % 64)) as i16).to_le_bytes())
        .flatten()
        .collect();
    let cfg_cap = EncodeConfig {
        max_subchunk_shape: Some(vec![4, 0, 0]),
        subchunk_target_elems: 16384,
        ..EncodeConfig::default()
    };
    let (enc_cap, st_cap) = encode_array(&cube_raw, Dtype::I16, &cube_shape, &cfg_cap).unwrap();
    assert_eq!(st_cap.subchunk_shape, vec![4, 64, 64]);
    assert_eq!(decode_array(&enc_cap, cube_n).unwrap().data, cube_raw);
}

#[test]
fn dither_proxy_characterizations_catch_exp29_rail_pinning_and_bright_star_contagion() {
    use std::collections::HashMap;
    use lpcodec::{DitherMode, Tolerance, parse_chunk_directory};

    // 1. Loophole caught by Klein 4-Group Orbit Min-Entropy Proxy (`H_inf >= 1 bit`):
    //    In `F16` (`exp_mask = 31`), `0x77FE` (`32,736.0`, top of `exp == 29`, `16,384..32,768`)
    //    previously carried `q_raw_loc >= 1 << p_wire` into `w_exp = 30 = exp_mask - 1`, hitting
    //    the frozen decoder's `w_exp + 1 >= exp_mask` guard and rail-pinning `> 96%` of samples
    //    to constant `32,768.0` (`0x7800`) without subtracting dither!
    let f16_top_exp29: u16 = 0x77FE; // 32,736.0 in IEEE 754 binary16
    let raw_f16: Vec<u8> = std::iter::repeat_n(f16_top_exp29, 256)
        .flat_map(|w| w.to_le_bytes())
        .collect();
    for keepbits in [0u32, 4u32] {
        let tol = Tolerance::relative_keepbits(keepbits);
        let eff_eps = tol.effective_max_rel_error(Dtype::F16).unwrap();
        let cfg = EncodeConfig {
            tolerance: tol,
            dither: DitherMode::seeded_with_relative_u128(12345),
            ..EncodeConfig::default()
        };
        let (enc, stats) = encode_array(&raw_f16, Dtype::F16, &[256], &cfg).unwrap();
        assert_eq!(stats.mode_dithered, 1, "F16 exp==29 must stay actively 0xA6-dithered (kb={keepbits})");
        let dec = decode_array(&enc, 256).unwrap();
        let mut counts: HashMap<u16, usize> = HashMap::new();
        for c in dec.data.chunks_exact(2) {
            let w = u16::from_le_bytes([c[0], c[1]]);
            assert_ne!(w, 0x7800, "must never rail-pin into w_exp = exp_mask - 1 (32,768.0)");
            *counts.entry(w).or_insert(0) += 1;
            // Convert positive normal F16 `w` (`1 <= exp <= 30`) to f64:
            let exp = ((w >> 10) & 0x1F) as i32;
            let mant = (w & 0x03FF) as f64;
            let x_hat = (1.0 + mant / 1024.0) * 2.0f64.powi(exp - 15);
            let x_orig = (1.0 + ((f16_top_exp29 & 0x03FF) as f64) / 1024.0) * 2.0f64.powi(29 - 15);
            let rel = (x_hat - x_orig).abs() / x_orig;
            assert!(rel <= eff_eps, "F16 exp==29 kb={keepbits} rel error {rel} > {eff_eps}");
        }
        let max_mult = *counts.values().max().unwrap();
        assert!(
            max_mult <= 148,
            "expected Klein 4-group min-entropy bound (~<=50% multiplicity), got {max_mult}/256 at kb={keepbits}"
        );
        assert!(counts.len() >= 2, "must emit multiple dithered levels at exp==29 kb={keepbits}");
    }

    // 2. Loophole caught by Context-Independence / Outlier-Isolation Audit (`FloatAbs` P90 ULP):
    //    255 background sky pixels at `200.0f32` (`ulp = 2^-16 = 1.526e-5 > 2*0.001/256 = 7.81e-6`)
    //    plus 1 coarse-ULP bright star at `50,000.0f32` (`ulp = 2^-9 = 0.00390625 >= 2*0.001`).
    //    Previously, `select_float_abs_scale_bits` checked `ulp(max_abs_x) < 2 * max_error`,
    //    returned `None`, and silently dropped ALL 256 pixels to `0`-error lossless passthrough!
    let mut sky_vals = vec![200.0f32; 256];
    sky_vals[128] = 50_000.0f32;
    let sky_raw: Vec<u8> = sky_vals.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
    let cfg_sky = EncodeConfig {
        tolerance: Tolerance::Absolute { max_error: 0.001 },
        dither: DitherMode::seeded_u128(77),
        ..EncodeConfig::default()
    };
    let (enc_sky, st_sky) = encode_array(&sky_raw, Dtype::F32, &[256], &cfg_sky).unwrap();
    assert_eq!(st_sky.mode_dithered, 1, "single bright star must NOT drop tile to lossless!");
    let dir_sky = parse_chunk_directory(&enc_sky, 256).unwrap();
    assert!(dir_sky.subchunk_dither_keys(&enc_sky).unwrap()[0].is_some());
    let dec_sky = decode_array(&enc_sky, 256).unwrap();
    let mut sky_errs = Vec::with_capacity(255);
    for (i, c) in dec_sky.data.chunks_exact(4).enumerate() {
        let got = f32::from_bits(u32::from_le_bytes(c.try_into().unwrap()));
        if i == 128 {
            assert_eq!(got.to_bits(), 50_000.0f32.to_bits(), "bright star isolated in 0xA6 pt_words");
        } else {
            let err = (got as f64) - 200.0;
            assert!(err.abs() <= 0.001, "sky err {} > 0.001", err.abs());
            sky_errs.push(err);
        }
    }
    let mean_sky = sky_errs.iter().sum::<f64>() / (sky_errs.len() as f64);
    let var_sky = sky_errs.iter().map(|e| (e - mean_sky).powi(2)).sum::<f64>() / (sky_errs.len() as f64);
    assert!(var_sky > 1e-8, "200.0f32 sky around bright star must remain actively dithered, got var={var_sky}");
}




