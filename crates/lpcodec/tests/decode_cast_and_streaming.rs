//! Exhaustive and property tests for reader-side `out_dtype` rounding (`NearestEven`,
//! `Truncate`, `Stochastic`, `saturate_overflow`, `nodata_to_nan`) and sub-chunk tile streaming.

use lpcodec::{
    DecodeOutputSpec, Dtype, Effort, EncodeConfig, LpcodecError, NodataValue, RoundingMode,
    cast_raw_element, decode_array, decode_array_as, decode_array_as_with_threads, encode_array,
    gather_box_partial_decode_as_with_threads, gather_partial_decode_as_with_threads,
    parse_chunk_directory, parse_chunk_directory_prefix, plan_box_partial_decode,
    plan_partial_decode,
};

fn f16_bits_to_f64_ref(raw: u16) -> f64 {
    let sign = ((raw >> 15) & 1) as u64;
    let exp = ((raw >> 10) & 0x1F) as u32;
    let mant = (raw & 0x03FF) as u64;
    if exp == 0 {
        if mant == 0 {
            return f64::from_bits(sign << 63);
        }
        let v = (mant as f64) * 2.0_f64.powi(-24);
        return if sign == 1 { -v } else { v };
    }
    if exp == 0x1F {
        if mant == 0 {
            return f64::from_bits((sign << 63) | (0x7FFu64 << 52));
        }
        return f64::from_bits(0x7FF8_0000_0000_0000);
    }
    let exp64 = ((exp as u64) + 1008) << 52;
    f64::from_bits((sign << 63) | exp64 | (mant << 42))
}

fn bf16_bits_to_f64_ref(raw: u16) -> f64 {
    let exp = ((raw >> 7) & 0xFF) as u32;
    let mant = (raw & 0x007F) as u64;
    if exp == 0xFF && mant != 0 {
        return f64::from_bits(0x7FF8_0000_0000_0000);
    }
    f32::from_bits((raw as u32) << 16) as f64
}

#[test]
fn exhaustive_f16_and_bf16_widen_and_narrow_all_65536_patterns() {
    let modes = [
        RoundingMode::NearestEven,
        RoundingMode::Truncate,
        RoundingMode::stochastic_u128(0xCAFE_BABE_1234_5678_9ABC_DEF0_1122_3344),
    ];

    for raw_u32 in 0u32..=0xFFFF {
        let raw = raw_u32 as u16;
        let raw64 = raw as u64;

        // 1. F16 -> F32 -> F16 and F16 -> F64 -> F16 across all 65,536 bit patterns.
        let is_f16_nan = (raw & 0x7C00) == 0x7C00 && (raw & 0x03FF) != 0;
        let expected_f16_f64 = f16_bits_to_f64_ref(raw).to_bits();
        let expected_f16 = if is_f16_nan { 0x7E00u64 } else { raw64 };
        for &rm in &modes {
            for &sat in &[false, true] {
                let wide32 = cast_raw_element(
                    Dtype::F16,
                    DecodeOutputSpec::new(Dtype::F32)
                        .with_rounding(rm)
                        .with_saturate_overflow(sat),
                    NodataValue::None,
                    raw64,
                    0xFFFF_FFFF_FFFF_FFFF,
                )
                .unwrap();
                let wide64 = cast_raw_element(
                    Dtype::F16,
                    DecodeOutputSpec::new(Dtype::F64)
                        .with_rounding(rm)
                        .with_saturate_overflow(sat),
                    NodataValue::None,
                    raw64,
                    0xFFFF_FFFF_FFFF_FFFF,
                )
                .unwrap();
                assert_eq!(wide64, expected_f16_f64, "F16->F64 mismatch at {raw:#06x}");

                let back_from_32 = cast_raw_element(
                    Dtype::F32,
                    DecodeOutputSpec::new(Dtype::F16)
                        .with_rounding(rm)
                        .with_saturate_overflow(sat),
                    NodataValue::None,
                    wide32,
                    0xDEAD_BEEF_CAFE_0001,
                )
                .unwrap();
                let back_from_64 = cast_raw_element(
                    Dtype::F64,
                    DecodeOutputSpec::new(Dtype::F16)
                        .with_rounding(rm)
                        .with_saturate_overflow(sat),
                    NodataValue::None,
                    wide64,
                    0xDEAD_BEEF_CAFE_0002,
                )
                .unwrap();
                assert_eq!(back_from_32, expected_f16, "F16->F32->F16 mismatch at {raw:#06x}");
                assert_eq!(back_from_64, expected_f16, "F16->F64->F16 mismatch at {raw:#06x}");
            }
        }

        // 2. BF16 -> F32 -> BF16 and BF16 -> F64 -> BF16 across all 65,536 bit patterns.
        let is_bf16_nan = (raw & 0x7F80) == 0x7F80 && (raw & 0x007F) != 0;
        let expected_bf16_f64 = bf16_bits_to_f64_ref(raw).to_bits();
        let expected_bf16 = if is_bf16_nan { 0x7FC0u64 } else { raw64 };
        for &rm in &modes {
            for &sat in &[false, true] {
                let wide32 = cast_raw_element(
                    Dtype::BF16,
                    DecodeOutputSpec::new(Dtype::F32)
                        .with_rounding(rm)
                        .with_saturate_overflow(sat),
                    NodataValue::None,
                    raw64,
                    0xFFFF_FFFF_FFFF_FFFF,
                )
                .unwrap();
                let wide64 = cast_raw_element(
                    Dtype::BF16,
                    DecodeOutputSpec::new(Dtype::F64)
                        .with_rounding(rm)
                        .with_saturate_overflow(sat),
                    NodataValue::None,
                    raw64,
                    0xFFFF_FFFF_FFFF_FFFF,
                )
                .unwrap();
                assert_eq!(wide64, expected_bf16_f64, "BF16->F64 mismatch at {raw:#06x}");

                let back_from_32 = cast_raw_element(
                    Dtype::F32,
                    DecodeOutputSpec::new(Dtype::BF16)
                        .with_rounding(rm)
                        .with_saturate_overflow(sat),
                    NodataValue::None,
                    wide32,
                    0x9999_8888_7777_6666,
                )
                .unwrap();
                let back_from_64 = cast_raw_element(
                    Dtype::F64,
                    DecodeOutputSpec::new(Dtype::BF16)
                        .with_rounding(rm)
                        .with_saturate_overflow(sat),
                    NodataValue::None,
                    wide64,
                    0x1111_2222_3333_4444,
                )
                .unwrap();
                assert_eq!(back_from_32, expected_bf16, "BF16->F32->BF16 mismatch at {raw:#06x}");
                assert_eq!(back_from_64, expected_bf16, "BF16->F64->BF16 mismatch at {raw:#06x}");
            }
        }
    }
}

#[test]
fn f32_to_f16_and_bf16_ties_subnormals_specials_and_saturation() {
    // 1. Halfway ties in F16: 1.0 + 0.5*ULP_f16 (even mantissa 0 -> rounds down to 0x3C00)
    //    vs. (1.0 + ULP_f16) + 0.5*ULP_f16 (odd mantissa 1 -> rounds up to mantissa 2 = 0x3C02).
    let ulp_f16 = 2.0_f32.powi(-10);
    let tie_even = (1.0_f32 + 0.5 * ulp_f16).to_bits() as u64;
    let tie_odd = (1.0_f32 + 1.5 * ulp_f16).to_bits() as u64;
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::F16),
            NodataValue::None,
            tie_even,
            0
        )
        .unwrap(),
        0x3C00
    );
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::F16),
            NodataValue::None,
            tie_odd,
            0
        )
        .unwrap(),
        0x3C02
    );
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::F16).with_rounding(RoundingMode::Truncate),
            NodataValue::None,
            tie_odd,
            0
        )
        .unwrap(),
        0x3C01
    );

    // 2. Halfway ties in BF16 (`ulp_bf16 = 2^-7`):
    let ulp_bf16 = 2.0_f32.powi(-7);
    let bf_tie_even = (1.0_f32 + 0.5 * ulp_bf16).to_bits() as u64;
    let bf_tie_odd = (1.0_f32 + 1.5 * ulp_bf16).to_bits() as u64;
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::BF16),
            NodataValue::None,
            bf_tie_even,
            0
        )
        .unwrap(),
        0x3F80
    );
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::BF16),
            NodataValue::None,
            bf_tie_odd,
            0
        )
        .unwrap(),
        0x3F82
    );

    // 3. Subnormals in F16 (`min_sub = 2^-24`):
    let half_min_sub = 2.0_f32.powi(-25).to_bits() as u64; // exact tie at 0 (even) -> +0.0
    let above_half_min_sub = (2.0_f32.powi(-25) * 1.01).to_bits() as u64; // -> 0x0001
    let three_halves_min_sub = (2.0_f32.powi(-24) * 1.5).to_bits() as u64; // tie at 1 (odd) -> 0x0002
    assert_eq!(
        cast_raw_element(Dtype::F32, DecodeOutputSpec::new(Dtype::F16), NodataValue::None, half_min_sub, 0).unwrap(),
        0x0000
    );
    assert_eq!(
        cast_raw_element(Dtype::F32, DecodeOutputSpec::new(Dtype::F16), NodataValue::None, above_half_min_sub, 0).unwrap(),
        0x0001
    );
    assert_eq!(
        cast_raw_element(Dtype::F32, DecodeOutputSpec::new(Dtype::F16), NodataValue::None, three_halves_min_sub, 0).unwrap(),
        0x0002
    );

    // 4. Signed zeros, +/-Inf, signaling/quiet NaNs, and finite overflow saturation:
    let neg_zero = (-0.0_f32).to_bits() as u64;
    assert_eq!(
        cast_raw_element(Dtype::F32, DecodeOutputSpec::new(Dtype::F16), NodataValue::None, neg_zero, 0).unwrap(),
        0x8000
    );
    let pos_ovf = 70_000.0_f32.to_bits() as u64;
    let neg_ovf = (-70_000.0_f32).to_bits() as u64;
    assert_eq!(
        cast_raw_element(Dtype::F32, DecodeOutputSpec::new(Dtype::F16), NodataValue::None, pos_ovf, 0).unwrap(),
        0x7C00 // +Inf without saturation
    );
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::F16).with_saturate_overflow(true),
            NodataValue::None,
            pos_ovf,
            0
        )
        .unwrap(),
        0x7BFF // +65504.0 with saturation!
    );
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::F16).with_saturate_overflow(true),
            NodataValue::None,
            neg_ovf,
            0
        )
        .unwrap(),
        0xFBFF // -65504.0 with saturation!
    );
    // True stored +/-Inf MUST remain +/-Inf even when saturate_overflow = true:
    let pos_inf = f32::INFINITY.to_bits() as u64;
    let neg_inf = f32::NEG_INFINITY.to_bits() as u64;
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::F16).with_saturate_overflow(true),
            NodataValue::None,
            pos_inf,
            0
        )
        .unwrap(),
        0x7C00
    );
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::F16).with_saturate_overflow(true),
            NodataValue::None,
            neg_inf,
            0
        )
        .unwrap(),
        0xFC00
    );
    // Signaling NaN -> canonical quiet NaN:
    let snan32 = 0x7F80_0001u64;
    assert_eq!(
        cast_raw_element(Dtype::F32, DecodeOutputSpec::new(Dtype::F16), NodataValue::None, snan32, 0).unwrap(),
        0x7E00
    );
    assert_eq!(
        cast_raw_element(Dtype::F32, DecodeOutputSpec::new(Dtype::BF16), NodataValue::None, snan32, 0).unwrap(),
        0x7FC0
    );

    // Unsupported Float -> Int returns UnsupportedDtype:
    assert_eq!(
        cast_raw_element(Dtype::F32, DecodeOutputSpec::new(Dtype::I16), NodataValue::None, 0, 0),
        Err(LpcodecError::UnsupportedDtype)
    );
}

#[test]
fn stochastic_rounding_unbiasedness_and_cross_thread_determinism() {
    // 1. Unbiasedness of F32 -> BF16 stochastic rounding on `x = 1.0 + 0.25 * ULP_bf16`:
    let ulp_bf16 = 2.0_f64.powi(-7);
    let x_true = 1.0_f64 + 0.25 * ulp_bf16;
    let n = 10_000usize;
    let mut f64_bytes = Vec::with_capacity(n * 8);
    for _ in 0..n {
        f64_bytes.extend_from_slice(&x_true.to_le_bytes());
    }
    let mut cfg = EncodeConfig::with_effort(Effort::Fast);
    cfg.subchunk_shape = Some(vec![640]); // 16 subchunks (including partial remainder)
    let (encoded, _) = encode_array(&f64_bytes, Dtype::F64, &[n], &cfg).unwrap();

    let spec = DecodeOutputSpec::new(Dtype::BF16)
        .with_rounding(RoundingMode::stochastic([0x1357_9BDF, 0x2468_ACE0, 0xCAFEF00D, 0x42]))
        .with_saturate_overflow(true);

    let dec_t1 = decode_array_as_with_threads(&encoded, n, 1, spec).unwrap();
    let dec_t2 = decode_array_as_with_threads(&encoded, n, 2, spec).unwrap();
    let dec_t4 = decode_array_as_with_threads(&encoded, n, 4, spec).unwrap();
    let dec_t0 = decode_array_as(&encoded, n, spec).unwrap();

    assert_eq!(dec_t1.dtype, Dtype::BF16);
    assert_eq!(dec_t1.data, dec_t2.data, "num_threads=1 vs 2 must be byte-identical");
    assert_eq!(dec_t1.data, dec_t4.data, "num_threads=1 vs 4 must be byte-identical");
    assert_eq!(dec_t1.data, dec_t0.data, "num_threads=1 vs auto must be byte-identical");

    let mut sum = 0.0_f64;
    for chunk in dec_t1.data.chunks_exact(2) {
        let raw = u16::from_le_bytes([chunk[0], chunk[1]]);
        assert!(raw == 0x3F80 || raw == 0x3F81, "unexpected rounded bf16 word {raw:#06x}");
        sum += bf16_bits_to_f64_ref(raw);
    }
    let mean = sum / (n as f64);
    let err = (mean - x_true).abs();
    assert!(
        err < 0.02 * ulp_bf16,
        "stochastic rounding biased: mean={mean}, x_true={x_true}, err={err}, ulp={ulp_bf16}"
    );
}

#[test]
fn partial_decode_as_and_single_tile_streaming_match_full_decode_as() {
    // 3D int16 chunk with nodata = -9999 decoded into F32 and F16 with nodata_to_nan = true!
    let shape = [7usize, 9, 11];
    let n = shape[0] * shape[1] * shape[2];
    let mut raw_bytes = Vec::with_capacity(n * 2);
    for i in 0..n {
        let v: i16 = if i % 13 == 0 {
            -9999
        } else {
            ((i as i32 * 37) % 4000 - 2000) as i16
        };
        raw_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut cfg = EncodeConfig::with_effort(Effort::Default);
    cfg.nodata = NodataValue::from_int(Dtype::I16, -9999);
    cfg.subchunk_shape = Some(vec![3, 4, 5]);
    let (encoded, stats) = encode_array(&raw_bytes, Dtype::I16, &shape, &cfg).unwrap();
    assert!(stats.num_subchunks > 1);

    let out_spec = DecodeOutputSpec::new(Dtype::F16)
        .with_rounding(RoundingMode::stochastic_u128(0xABCD_EF01_2345_6789))
        .with_saturate_overflow(true)
        .with_nodata_to_nan(true);

    let full_as = decode_array_as_with_threads(&encoded, n, 2, out_spec).unwrap();
    assert_eq!(full_as.dtype, Dtype::F16);
    assert_eq!(full_as.data.len(), n * 2);

    // Verify nodata (-9999) became quiet NaN (0x7E00) in F16:
    let w0 = u16::from_le_bytes([full_as.data[0], full_as.data[1]]);
    assert_eq!(w0, 0x7E00);

    // 1. Box partial decode with `out_spec` matches slicing `full_as`:
    let dir = parse_chunk_directory_prefix(&encoded, n).unwrap();
    let box_start = [1usize, 2, 3];
    let box_shape = [5usize, 6, 7];
    let bplan = plan_box_partial_decode(&dir, &box_start, &box_shape).unwrap();
    let fetched_box: Vec<&[u8]> = bplan
        .tile_byte_ranges()
        .iter()
        .map(|&(off, len_opt)| {
            let s = off as usize;
            match len_opt {
                Some(l) => &encoded[s..s + (l as usize)],
                None => &encoded[s..],
            }
        })
        .collect();
    let box_bytes =
        gather_box_partial_decode_as_with_threads(&dir, &bplan, &fetched_box, 2, out_spec).unwrap();

    let mut expected_box = Vec::new();
    for z in 0..box_shape[0] {
        for y in 0..box_shape[1] {
            for x in 0..box_shape[2] {
                let g = ((box_start[0] + z) * shape[1] + (box_start[1] + y)) * shape[2]
                    + (box_start[2] + x);
                expected_box.extend_from_slice(&full_as.data[g * 2..g * 2 + 2]);
            }
        }
    }
    assert_eq!(box_bytes, expected_box);

    // 2. Box slot overlap streaming (`decode_box_slot_overlap_as_le`) reconstructs `expected_box` tile-by-tile!
    let mut streamed_box = vec![0u8; expected_box.len()];
    for slot in 0..bplan.tile_ids().len() {
        let (ov, ov_bytes) = dir
            .decode_box_slot_overlap_as_le(&bplan, slot, fetched_box[slot], out_spec)
            .unwrap();
        let osh = &ov.overlap_shape;
        let blo = &ov.box_local_origin;
        let mut idx = 0usize;
        for z in 0..osh[0] {
            for y in 0..osh[1] {
                for x in 0..osh[2] {
                    let dst_flat =
                        ((blo[0] + z) * box_shape[1] + (blo[1] + y)) * box_shape[2] + (blo[2] + x);
                    streamed_box[dst_flat * 2..dst_flat * 2 + 2]
                        .copy_from_slice(&ov_bytes[idx * 2..idx * 2 + 2]);
                    idx += 1;
                }
            }
        }
    }
    assert_eq!(streamed_box, expected_box);

    // 3. Point partial decode with `out_spec` matches `full_as` at every coordinate:
    let coords = [
        0usize, 0, 0, // nodata
        1, 2, 3,      // valid
        6, 8, 10,     // corner
        4, 5, 6,      // interior
    ];
    let pplan = plan_partial_decode(&dir, 4, &coords).unwrap();
    let fetched_pts: Vec<&[u8]> = pplan
        .tile_byte_ranges()
        .iter()
        .map(|&(off, len_opt)| {
            let s = off as usize;
            match len_opt {
                Some(l) => &encoded[s..s + (l as usize)],
                None => &encoded[s..],
            }
        })
        .collect();
    let pt_bytes =
        gather_partial_decode_as_with_threads(&dir, &pplan, &fetched_pts, 2, out_spec).unwrap();
    for r in 0..4 {
        let g = (coords[r * 3] * shape[1] + coords[r * 3 + 1]) * shape[2] + coords[r * 3 + 2];
        assert_eq!(&pt_bytes[r * 2..r * 2 + 2], &full_as.data[g * 2..g * 2 + 2]);
    }

    // 4. Full-chunk `decode_tile_le` + `decode_tile_as_le` scatter matches `decode_array` & `full_as`:
    let full_dir = parse_chunk_directory(&encoded, n).unwrap();
    let full_orig = decode_array(&encoded, n).unwrap();
    let mut reassembled_orig = vec![0u8; n * 2];
    let mut reassembled_as = vec![0u8; n * 2];
    for tid in 0..full_dir.sc_lens().len() {
        let meta = full_dir.tile_meta(tid).unwrap();
        let tbytes = &encoded[meta.byte_offset..meta.byte_offset + meta.byte_len];
        let tle = full_dir.decode_tile_le(tbytes, tid).unwrap();
        let tas = full_dir.decode_tile_as_le(tbytes, tid, out_spec).unwrap();
        let mut idx = 0usize;
        for z in 0..meta.shape[0] {
            for y in 0..meta.shape[1] {
                for x in 0..meta.shape[2] {
                    let g = ((meta.origin[0] + z) * shape[1] + (meta.origin[1] + y)) * shape[2]
                        + (meta.origin[2] + x);
                    reassembled_orig[g * 2..g * 2 + 2].copy_from_slice(&tle[idx * 2..idx * 2 + 2]);
                    reassembled_as[g * 2..g * 2 + 2].copy_from_slice(&tas[idx * 2..idx * 2 + 2]);
                    idx += 1;
                }
            }
        }
    }
    assert_eq!(reassembled_orig, full_orig.data);
    assert_eq!(reassembled_as, full_as.data);
}
