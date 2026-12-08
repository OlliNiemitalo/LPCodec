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




