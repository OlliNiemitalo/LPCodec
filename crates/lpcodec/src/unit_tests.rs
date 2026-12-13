//! Internal unit tests exercising crate-private bitstream, entropy, and FPU-free float primitives.

use crate::bitstream::{BitReader, BitWriter};
use crate::decoder::{MAGIC, decode_array};
use crate::dtype::Dtype;
use crate::error::LpcodecError;
use crate::float_map::soft_ieee_mul_i64;
use crate::subexp::{
    DualEntropyHist, best_signed_subexp_k, mantissa_bin, read_rice_esc, read_signed_subexp,
    read_unsigned_subexp, rice_esc_len, sign_extend, signed_bit_depth, signed_subexp_len,
    write_rice_esc, write_signed_subexp, write_unsigned_subexp,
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
fn mantissa_bin_matches_documented_buckets() {
    for z in 0..8 {
        assert_eq!(mantissa_bin(z), z as usize);
    }
    for exponent in 3..64 {
        let span = 1u64 << (exponent - 3);
        for mantissa in 0..8 {
            let expected = 8 * (exponent - 2) + mantissa;
            let first = (8 + mantissa as u64) * span;
            let last = first + (span - 1);
            for z in [first, last] {
                assert_eq!(mantissa_bin(z), expected, "z={z:#x}");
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

        let mut hist_slice = DualEntropyHist::new(w);
        hist_slice.push_slice(&vals);
        assert_eq!(hist_slice.solve_both(), ((sk, sbits), (rk, rbits)), "w={w}");
        for &prefix_len in &[0usize, 1, 7, 8, 9, 17] {
            let mut h1 = DualEntropyHist::new(w);
            for &v in &vals[..prefix_len] {
                h1.push(v);
            }
            let mut h2 = DualEntropyHist::new(w);
            h2.push_slice(&vals[..prefix_len]);
            assert_eq!(h2.solve_both(), h1.solve_both(), "w={w} len={prefix_len}");
        }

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
fn soft_ieee_mul_i64_matches_hardware() {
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
}

#[test]
fn crafted_headers_dos_and_validation() {
    // Zero-dim crafted header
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

    // Tile-bomb truncated header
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

    // Zero-length directory entry
    let mut bad_dir = BitWriter::new();
    bad_dir.write_aligned_bytes(&MAGIC);
    bad_dir.write_bits(Dtype::U8.to_id() as u64, 4);
    bad_dir.write_bits(1, 4);
    bad_dir.write_bits(0, 2);
    bad_dir.write_bits(8, 32);
    bad_dir.write_bits(4, 32);
    bad_dir.write_bits(0, 4);
    bad_dir.write_bits(1, 4);
    bad_dir.write_bits(1, 4);
    bad_dir.write_bit(false);
    let mut raw = bad_dir.finish();
    raw.extend_from_slice(&0u16.to_le_bytes());
    raw.extend_from_slice(&5u16.to_le_bytes());
    raw.extend_from_slice(&[0u8; 8]);
    assert!(matches!(
        decode_array(&raw, 64),
        Err(LpcodecError::InvalidHeader(_))
    ));

    // FloatNaN nodata on integer dtype
    let mut bad_nd = BitWriter::new();
    bad_nd.write_aligned_bytes(&MAGIC);
    bad_nd.write_bits(Dtype::I16.to_id() as u64, 4);
    bad_nd.write_bits(1, 4);
    bad_nd.write_bits(2, 2);
    bad_nd.write_bits(4, 32);
    assert!(matches!(
        decode_array(&bad_nd.finish(), 64),
        Err(LpcodecError::InvalidHeader(_))
    ));
}

#[test]
fn theorem_audit_sentinels_execute_at_runtime() {
    use crate::dtype::NodataValue;
    use crate::nd::EncodeConfig;
    use crate::order::DimPlan;
    use crate::quant::Tolerance;
    use crate::theorem_audit::{
        audit_corrupt_input_decoder_no_panic, audit_e2e_cf_physical_and_noise_sigma,
        audit_e2e_float_absolute, audit_e2e_heteroscedastic_and_sigma_map,
        audit_e2e_int_absolute, audit_e2e_lossless, audit_e2e_lossless_unsigned_zero,
        audit_e2e_relative, audit_e2e_relative_max_error_and_db,
        audit_e2e_relative_unsigned_zero, audit_e2e_scale_offset,
    };

    let i16_bytes: Vec<u8> = [0i16, 10, 20, -9999, 30, 40]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let cfg_ll = EncodeConfig {
        nodata: NodataValue::from_int(Dtype::I16, -9999),
        ..EncodeConfig::default()
    };
    let (_, _, dec_ll) = audit_e2e_lossless(&i16_bytes, Dtype::I16, &[2, 3], &cfg_ll, 6);
    assert_eq!(dec_ll.data, i16_bytes);

    let cfg_iabs = EncodeConfig {
        nodata: NodataValue::from_int(Dtype::I16, -9999),
        tolerance: Tolerance::Absolute { max_error: 2.0 },
        ..EncodeConfig::default()
    };
    let (_, dec_iabs) = audit_e2e_int_absolute(&i16_bytes, Dtype::I16, &[2, 3], &cfg_iabs, 2.0, 6);
    assert_eq!(dec_iabs.data.len(), i16_bytes.len());

    let f32_bytes: Vec<u8> = [0.0f32, -0.0, 10.25, f32::NAN, f32::INFINITY, -3.5]
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    let cfg_rel = EncodeConfig {
        nodata: NodataValue::FloatNaN,
        tolerance: Tolerance::Relative { keepbits: 6 },
        ..EncodeConfig::default()
    };
    let (_, dec_rel) = audit_e2e_relative(&f32_bytes, Dtype::F32, &[2, 3], &cfg_rel, 6, 6);
    assert_eq!(dec_rel.data.len(), f32_bytes.len());

    let cfg_fabs = EncodeConfig {
        nodata: NodataValue::FloatNaN,
        tolerance: Tolerance::Absolute { max_error: 0.05 },
        ..EncodeConfig::default()
    };
    let (_, dec_fabs) = audit_e2e_float_absolute(&f32_bytes, Dtype::F32, &[2, 3], &cfg_fabs, 0.05, 6);
    assert_eq!(dec_fabs.data.len(), f32_bytes.len());

    let plan = DimPlan::identity(2);
    let (r_arr, r_dir, r_pre, r_sc, r_plan) = audit_corrupt_input_decoder_no_panic(
        b"LPCodec1\xff\x00\xab\xcd",
        64,
        &[2, 0],
        &plan,
        Dtype::F32,
        NodataValue::FloatNaN,
    );
    assert!(r_arr.is_err());
    assert!(r_dir.is_err());
    assert!(r_pre.is_err());
    assert!(r_plan.is_none());
    let _ = r_sc;

    let (enc_pd, _) = crate::nd::encode_array(&f32_bytes, Dtype::F32, &[2, 3], &EncodeConfig::default()).unwrap();
    let dir_pd = crate::decoder::parse_chunk_directory(&enc_pd, 6).unwrap();
    let (full_pd, plan_pd, out_pd) = crate::theorem_audit::audit_e2e_partial_decode(
        &enc_pd[..dir_pd.data_offset()],
        &enc_pd,
        6,
        2,
        &[1, 2, 0, 1],
    );
    assert_eq!(plan_pd.num_reqs(), 2);
    assert_eq!(&out_pd[0..4], &full_pd.data[5 * 4..6 * 4]);
    assert_eq!(&out_pd[4..8], &full_pd.data[1 * 4..2 * 4]);

    let cfg_ll_uz = EncodeConfig {
        nodata: NodataValue::FloatNaN,
        tolerance: Tolerance::LosslessUnsignedZero,
        ..EncodeConfig::default()
    };
    let (_, _, dec_ll_uz) =
        audit_e2e_lossless_unsigned_zero(&f32_bytes, Dtype::F32, &[2, 3], &cfg_ll_uz, 6);
    assert_eq!(&dec_ll_uz.data[4..8], &0.0f32.to_le_bytes());

    let cfg_rel_uz = EncodeConfig {
        nodata: NodataValue::FloatNaN,
        tolerance: Tolerance::RelativeUnsignedZero { keepbits: 6 },
        ..EncodeConfig::default()
    };
    let (_, dec_rel_uz) =
        audit_e2e_relative_unsigned_zero(&f32_bytes, Dtype::F32, &[2, 3], &cfg_rel_uz, 6, 6);
    assert_eq!(&dec_rel_uz.data[4..8], &0.0f32.to_le_bytes());

    let (dec_rm, dec_rdb) = audit_e2e_relative_max_error_and_db(
        &f32_bytes,
        Dtype::F32,
        &[2, 3],
        &cfg_rel,
        1e-2,
        0.5,
        6,
    );
    assert_eq!(dec_rm.data.len(), f32_bytes.len());
    assert_eq!(dec_rdb.data.len(), f32_bytes.len());

    let (dec_cf_i, dec_ns_i) = audit_e2e_cf_physical_and_noise_sigma(
        &i16_bytes, Dtype::I16, &[2, 3], &cfg_ll, 0.3, 0.1, 4.0, 0.5, 6,
    );
    assert_eq!(dec_cf_i.data.len(), i16_bytes.len());
    assert_eq!(dec_ns_i.data.len(), i16_bytes.len());

    let (dec_cf_f, dec_ns_f) = audit_e2e_cf_physical_and_noise_sigma(
        &f32_bytes, Dtype::F32, &[2, 3], &cfg_fabs, 0.01, 0.3, 0.05, 0.5, 6,
    );
    assert_eq!(dec_cf_f.data.len(), f32_bytes.len());
    assert_eq!(dec_ns_f.data.len(), f32_bytes.len());

    let dec_so_i = audit_e2e_scale_offset(&i16_bytes, Dtype::I16, &[2, 3], &cfg_ll, 0.3, 10.0, 6);
    assert_eq!(dec_so_i.data.len(), i16_bytes.len());
    let dec_so_f = audit_e2e_scale_offset(&f32_bytes, Dtype::F32, &[2, 3], &cfg_fabs, 0.01, 10.0, 6);
    assert_eq!(dec_so_f.data.len(), f32_bytes.len());

    let sigma_f32_map: Vec<u8> = [0.02f64, 0.04, 0.06, f64::NAN, 0.10, 0.20]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let (dec_het_f, dec_sig_f) = audit_e2e_heteroscedastic_and_sigma_map(
        &f32_bytes,
        Dtype::F32,
        &[2, 3],
        &cfg_fabs,
        &sigma_f32_map,
        &[2, 3],
        &sigma_f32_map,
        &[2, 3],
        1.0,
        6,
    );
    assert_eq!(dec_het_f.data.len(), f32_bytes.len());
    assert_eq!(dec_sig_f.data.len(), f32_bytes.len());
    let broadcast_row: Vec<u8> = [0.05f64, 0.10, 0.20]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let (dec_het_bcast, dec_sig_bcast) = audit_e2e_heteroscedastic_and_sigma_map(
        &f32_bytes,
        Dtype::F32,
        &[2, 3],
        &cfg_fabs,
        &broadcast_row,
        &[3],
        &broadcast_row,
        &[1, 3],
        1.0,
        6,
    );
    assert_eq!(dec_het_bcast.data.len(), f32_bytes.len());
    assert_eq!(dec_sig_bcast.data.len(), f32_bytes.len());

    let (enc_dith_fast, _) =
        crate::nd::encode_array(&f32_bytes, Dtype::F32, &[2, 3], &cfg_fabs).unwrap();
    let (orig_r, _re_bytes, _re_st, re_dec, opt_any) =
        crate::theorem_audit::audit_e2e_reencode_zero_additional_error(
            &enc_dith_fast,
            6,
            crate::nd::Effort::Best,
            &cfg_fabs,
        );
    assert_eq!(re_dec.data, orig_r.data);
    assert_eq!(opt_any.unwrap().data, orig_r.data);

    let out_spec_bf16 = crate::dtype::DecodeOutputSpec::new(Dtype::BF16)
        .with_rounding(crate::dtype::RoundingMode::stochastic_u128(42))
        .with_saturate_overflow(true);
    let (dec_as_1, dec_as_2, t0_le, t0_as_le) =
        crate::theorem_audit::audit_e2e_decode_as_and_tile_decode(
            &f32_bytes,
            Dtype::F32,
            &[2, 3],
            &EncodeConfig::default(),
            out_spec_bf16,
            6,
            2,
        );
    assert_eq!(dec_as_1.dtype, Dtype::BF16);
    assert_eq!(dec_as_1.data, dec_as_2.data);
    assert!(!t0_le.is_empty() && !t0_as_le.is_empty());
}

#[test]
fn sample_tile_indices_no_32bit_overflow() {
    // 100_000 * 50_000 = 5_000_000_000 > u32::MAX (must not overflow on 32-bit targets).
    let idxs = crate::nd::select_sample_tile_indices(100_000, 50_000);
    assert_eq!(idxs.len(), 50_000);
    assert_eq!(idxs[0], 1);
    assert_eq!(*idxs.last().unwrap(), 99_999);
    for w in idxs.windows(2) {
        assert!(w[0] < w[1] && w[1] < 100_000);
    }
}

#[test]
fn strict_canonical_framing_rejects_padding_and_trailing_bytes() {
    use crate::decoder::{decode_one_subchunk, parse_chunk_directory};
    use crate::dtype::NodataValue;
    use crate::nd::{EncodeConfig, encode_array};
    use crate::order::DimPlan;

    let plan1 = DimPlan::identity(1);

    // 1. SC_MODE_RAW must have exact byte 0x02 (upper 6 bits zero) and exact length `1 + n * bw`.
    assert_eq!(
        decode_one_subchunk(&[0x02, 0x34, 0x12], &[1], &plan1, Dtype::U16, NodataValue::None).unwrap(),
        vec![0x1234u64]
    );
    // Non-zero upper 6 bits in mode byte (0x06 has low 2 bits == 2, bit 2 == 1) -> rejected.
    assert!(matches!(
        decode_one_subchunk(&[0x06, 0x34, 0x12], &[1], &plan1, Dtype::U16, NodataValue::None),
        Err(LpcodecError::InvalidHeader(_))
    ));
    // Extra trailing byte after SC_MODE_RAW payload -> rejected.
    assert!(matches!(
        decode_one_subchunk(&[0x02, 0x34, 0x12, 0x00], &[1], &plan1, Dtype::U16, NodataValue::None),
        Err(LpcodecError::InvalidHeader(_))
    ));

    // 2. SC_MODE_ALL_NODATA must have zero high padding bits and zero trailing bytes.
    assert_eq!(
        decode_one_subchunk(&[0x00], &[3], &plan1, Dtype::U8, NodataValue::Bits(9)).unwrap(),
        vec![9, 9, 9]
    );
    assert!(matches!(
        decode_one_subchunk(&[0x04], &[3], &plan1, Dtype::U8, NodataValue::Bits(9)),
        Err(LpcodecError::InvalidHeader(_))
    ));
    assert!(matches!(
        decode_one_subchunk(&[0x00, 0x00], &[3], &plan1, Dtype::U8, NodataValue::Bits(9)),
        Err(LpcodecError::InvalidHeader(_))
    ));

    // 3. Empty chunk rejects non-zero header alignment bits AND trailing bytes.
    let (empty_enc, _) = encode_array(&[], Dtype::U8, &[0], &EncodeConfig::default()).unwrap();
    assert!(decode_array(&empty_enc, 0).is_ok());
    let mut empty_trailing = empty_enc.clone();
    empty_trailing.push(0);
    assert!(matches!(
        decode_array(&empty_trailing, 0),
        Err(LpcodecError::InvalidHeader(_))
    ));
    let mut empty_bad_pad = empty_enc.clone();
    *empty_bad_pad.last_mut().unwrap() |= 0x80; // MSB of final partial byte is an alignment pad bit!
    assert!(matches!(
        decode_array(&empty_bad_pad, 0),
        Err(LpcodecError::InvalidHeader(_))
    ));

    // 4. Single-subchunk & multi-subchunk chunks reject trailing bytes and non-zero header padding.
    let data: Vec<u8> = (0u8..32).collect();
    let (single_enc, _) = encode_array(&data, Dtype::U8, &[32], &EncodeConfig::default()).unwrap();
    let mut single_trailing = single_enc.clone();
    single_trailing.push(0);
    assert!(matches!(
        decode_array(&single_trailing, 32),
        Err(LpcodecError::InvalidHeader(_))
    ));

    let cfg_multi = EncodeConfig {
        subchunk_shape: Some(vec![8]),
        ..EncodeConfig::default()
    };
    let (multi_enc, _) = encode_array(&data, Dtype::U8, &[32], &cfg_multi).unwrap();
    assert!(parse_chunk_directory(&multi_enc, 32).is_ok());
    let mut multi_trailing = multi_enc.clone();
    multi_trailing.push(0);
    assert!(matches!(
        parse_chunk_directory(&multi_trailing, 32),
        Err(LpcodecError::InvalidHeader(_))
    ));
    assert!(matches!(
        decode_array(&multi_trailing, 32),
        Err(LpcodecError::InvalidHeader(_))
    ));
}
