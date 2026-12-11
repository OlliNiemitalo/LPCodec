use std::process::Command;

use lpcodec::{Dtype, decode_array, gather_box_partial_decode, parse_chunk_directory, plan_box_partial_decode};
use lpcodec_micro::{
    MicroConfig, MicroDtype, MicroPredictor, encode_chunk, encode_subchunk, mux_subchunks_to_chunk,
};

fn to_core_dtype(dt: MicroDtype) -> Dtype {
    match dt {
        MicroDtype::I8 => Dtype::I8,
        MicroDtype::U8 => Dtype::U8,
        MicroDtype::I16 => Dtype::I16,
        MicroDtype::U16 => Dtype::U16,
        MicroDtype::I32 => Dtype::I32,
        MicroDtype::U32 => Dtype::U32,
    }
}

#[test]
fn roundtrip_all_dtypes_1d_and_2d_against_verified_decoder() {
    let configs = [
        MicroConfig {
            predictor: MicroPredictor::Delta1,
            int_step: 1,
            per_channel_k: false,
        },
        MicroConfig {
            predictor: MicroPredictor::Delta2,
            int_step: 1,
            per_channel_k: true,
        },
        MicroConfig::default(),
    ];

    for cfg in &configs {
        for &(steps, channels) in &[(1usize, 1usize), (1, 6), (2, 1), (64, 1), (128, 3), (96, 12), (300, 4)] {
            let n = steps * channels;
            let mut scratch = vec![0i32; n];

            for &dt in &[
                MicroDtype::I8,
                MicroDtype::U8,
                MicroDtype::I16,
                MicroDtype::U16,
                MicroDtype::I32,
                MicroDtype::U32,
            ] {
                let bw = dt.byte_width();
                let mut raw = vec![0u8; n * bw];
                // 1. Constant buffer:
                for i in 0..n {
                    let v: u32 = 42;
                    raw[i * bw..(i + 1) * bw].copy_from_slice(&v.to_le_bytes()[..bw]);
                }
                let mut out = vec![0u8; 64 + n * bw];
                let len = encode_chunk(&raw, dt, steps, channels, cfg, &mut scratch, &mut out).unwrap();
                let dec = decode_array(&out[..len], n).unwrap();
                assert_eq!(dec.dtype, to_core_dtype(dt));
                assert_eq!(dec.data, raw, "constant mismatch dt={dt:?} shape=({steps},{channels})");

                // 2. Smooth multi-channel correlated trajectory + noise:
                for r in 0..steps {
                    let base_sig = (r as i64) * 17 + ((r * r) as i64) / 8;
                    for c in 0..channels {
                        let idx = r * channels + c;
                        let jitter = (((idx * 73 + 19) % 11) as i64) - 5;
                        let val = base_sig * ((c as i64) + 1) + jitter;
                        let bytes = match dt {
                            MicroDtype::I8 => ((val.clamp(-120, 120) as i8) as u8 as u32).to_le_bytes(),
                            MicroDtype::U8 => (val.rem_euclid(250) as u32).to_le_bytes(),
                            MicroDtype::I16 => ((val.clamp(-30000, 30000) as i16) as u16 as u32).to_le_bytes(),
                            MicroDtype::U16 => ((val + 32768).clamp(0, 65535) as u32).to_le_bytes(),
                            MicroDtype::I32 => (val as i32 as u32).to_le_bytes(),
                            MicroDtype::U32 => ((val + 1_000_000).max(0) as u32).to_le_bytes(),
                        };
                        raw[idx * bw..(idx + 1) * bw].copy_from_slice(&bytes[..bw]);
                    }
                }
                let len2 = encode_chunk(&raw, dt, steps, channels, cfg, &mut scratch, &mut out).unwrap();
                let dec2 = decode_array(&out[..len2], n).unwrap();
                assert_eq!(dec2.data, raw, "signal mismatch dt={dt:?} shape=({steps},{channels}) cfg={cfg:?}");

                // 3. Incompressible pseudo-random white bits (verifies SC_MODE_RAW fallback):
                let mut state: u32 = 0x9E37_79B9;
                for b in &mut raw {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    *b = (state & 0xFF) as u8;
                }
                let mut sc_out = vec![0u8; 1 + n * bw];
                let sc_len = encode_subchunk(&raw, dt, steps, channels, cfg, &mut scratch, &mut sc_out).unwrap();
                assert!(sc_len <= 1 + n * bw);
                let len3 = encode_chunk(&raw, dt, steps, channels, cfg, &mut scratch, &mut out).unwrap();
                let dec3 = decode_array(&out[..len3], n).unwrap();
                assert_eq!(dec3.data, raw, "random raw fallback mismatch dt={dt:?}");
            }
        }
    }
}

#[test]
fn bounded_error_int_step_and_zero_transcode_zarr_muxing() {
    // 1. Verify `int_step` error bound across signed & unsigned dtypes (including Mersenne-step sanitization).
    for &dt in &[MicroDtype::U8, MicroDtype::I16, MicroDtype::U16, MicroDtype::I32, MicroDtype::U32] {
        for &max_err in &[1u32, 3, 7, 15, 85] {
            let cfg = MicroConfig {
                predictor: MicroPredictor::AdaptiveAr2,
                int_step: 2 * max_err + 1,
                per_channel_k: true,
            };
            let steps = 64usize;
            let channels = 4usize;
            let n = steps * channels;
            let bw = dt.byte_width();
            let mut raw = vec![0u8; n * bw];
            for i in 0..n {
                let v = (i as i64 * 131 - 2000) as i32;
                let u: u32 = match dt {
                    MicroDtype::U8 => (i % 256) as u32,
                    MicroDtype::I16 => (v.clamp(-32768, 32767) as i16 as u16) as u32,
                    MicroDtype::U16 => ((i * 257) % 65536) as u32,
                    MicroDtype::I32 => v as u32,
                    MicroDtype::U32 => (i as u32).wrapping_mul(1_234_567),
                    MicroDtype::I8 => 0,
                };
                raw[i * bw..(i + 1) * bw].copy_from_slice(&u.to_le_bytes()[..bw]);
            }
            // Include exact zero at index 0 to verify `0 -> 0` preservation:
            for b in &mut raw[0..bw] {
                *b = 0;
            }

            let mut scratch = vec![0i32; n];
            let mut out = vec![0u8; 64 + n * bw];
            let len = encode_chunk(&raw, dt, steps, channels, &cfg, &mut scratch, &mut out).unwrap();
            let dec = decode_array(&out[..len], n).unwrap();

            for i in 0..n {
                let orig_v: i64 = match dt {
                    MicroDtype::U8 => raw[i] as i64,
                    MicroDtype::I16 => i16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as i64,
                    MicroDtype::U16 => u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as i64,
                    MicroDtype::I32 => i32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap()) as i64,
                    MicroDtype::U32 => u32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap()) as i64,
                    MicroDtype::I8 => 0,
                };
                let got_v: i64 = match dt {
                    MicroDtype::U8 => dec.data[i] as i64,
                    MicroDtype::I16 => i16::from_le_bytes([dec.data[2 * i], dec.data[2 * i + 1]]) as i64,
                    MicroDtype::U16 => u16::from_le_bytes([dec.data[2 * i], dec.data[2 * i + 1]]) as i64,
                    MicroDtype::I32 => i32::from_le_bytes(dec.data[4 * i..4 * i + 4].try_into().unwrap()) as i64,
                    MicroDtype::U32 => u32::from_le_bytes(dec.data[4 * i..4 * i + 4].try_into().unwrap()) as i64,
                    MicroDtype::I8 => 0,
                };
                let err = (got_v - orig_v).unsigned_abs();
                assert!(err <= max_err as u64, "bound violated dt={dt:?} max_err={max_err}: {orig_v} -> {got_v}");
                if i == 0 {
                    assert_eq!(got_v, 0, "0 -> 0 violated for dt={dt:?}");
                }
            }
        }
    }

    // 2. Verify zero-transcode Zarr v3 chunk muxing of 8 independent sensor packets (last packet clipped)
    //    plus verified box partial decoding of a middle time window!
    let pkt_steps = 32usize;
    let total_steps = 32 * 7 + 20; // 244 steps across 8 packets (last packet has 20 steps)
    let channels = 12usize;
    let total_n = total_steps * channels;
    let mut full_raw = vec![0u8; total_n * 2];
    for r in 0..total_steps {
        for c in 0..channels {
            let v = ((r as i32) * ((c as i32) + 2) + ((r % 5) as i32) - 400) as i16;
            let idx = r * channels + c;
            full_raw[2 * idx..2 * idx + 2].copy_from_slice(&v.to_le_bytes());
        }
    }

    let cfg = MicroConfig::default();
    let mut packets_storage: Vec<Vec<u8>> = Vec::new();
    let mut scratch = vec![0i32; pkt_steps * channels];
    let mut start_r = 0usize;
    while start_r < total_steps {
        let cur_steps = (total_steps - start_r).min(pkt_steps);
        let byte_slice = &full_raw[start_r * channels * 2..(start_r + cur_steps) * channels * 2];
        let mut pkt_buf = vec![0u8; 1 + cur_steps * channels * 2];
        let n_bytes = encode_subchunk(
            byte_slice,
            MicroDtype::I16,
            cur_steps,
            channels,
            &cfg,
            &mut scratch[..cur_steps * channels],
            &mut pkt_buf,
        )
        .unwrap();
        pkt_buf.truncate(n_bytes);
        packets_storage.push(pkt_buf);
        start_r += cur_steps;
    }
    assert_eq!(packets_storage.len(), 8);

    let pkt_refs: Vec<&[u8]> = packets_storage.iter().map(|v| v.as_slice()).collect();
    let mut sc_lens_scratch = [0u32; 8];
    let mut muxed = vec![0u8; 128 + full_raw.len()];
    let mux_len = mux_subchunks_to_chunk(
        &pkt_refs,
        MicroDtype::I16,
        total_steps as u32,
        pkt_steps as u32,
        channels as u32,
        &mut sc_lens_scratch,
        &mut muxed,
    )
    .unwrap();
    muxed.truncate(mux_len);

    // Full chunk decode via Verus-verified `decode_array`:
    let full_dec = decode_array(&muxed, total_n).unwrap();
    assert_eq!(full_dec.shape, vec![total_steps, channels]);
    assert_eq!(full_dec.data, full_raw);

    // Partial box read `[50..90, 2..8]` fetching ONLY intersecting sensor packets (tiles 1 and 2):
    let dir = parse_chunk_directory(&muxed, total_n).unwrap();
    assert_eq!(dir.sc_lens().len(), 8);
    let plan = plan_box_partial_decode(&dir, &[50, 2], &[40, 6]).unwrap();
    assert_eq!(plan.tile_ids(), &[1, 2]);
    let fetched: Vec<&[u8]> = plan
        .tile_byte_ranges()
        .iter()
        .map(|&(off, len_opt)| {
            let o = off as usize;
            let l = len_opt.unwrap() as usize;
            &muxed[o..o + l]
        })
        .collect();
    let box_bytes = gather_box_partial_decode(&dir, &plan, &fetched).unwrap();
    for r in 0..40 {
        for c in 0..6 {
            let src_idx = (50 + r) * channels + (2 + c);
            let dst_idx = r * 6 + c;
            assert_eq!(
                &box_bytes[2 * dst_idx..2 * dst_idx + 2],
                &full_raw[2 * src_idx..2 * src_idx + 2]
            );
        }
    }
}

#[test]
fn c99_single_header_roundtrips_with_verified_rust_decoder() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let include_dir = manifest_dir.join("include");
    let tmp_dir = std::env::temp_dir().join(format!("lpcodec_micro_c99_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let c_src = tmp_dir.join("smoke.c");
    let c_bin = tmp_dir.join("smoke_bin");
    let out_file = tmp_dir.join("c_chunk.lpc");

    let code = r#"
#include <stdio.h>
#include <stdint.h>
#include "lpcodec_micro.h"

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    uint8_t raw[128 * 4 * 2];
    for (int r = 0; r < 128; r++) {
        for (int c = 0; c < 4; c++) {
            int16_t v = (int16_t)(r * (c + 3) - 100);
            size_t o = (size_t)((r * 4 + c) * 2);
            raw[o]     = (uint8_t)((uint16_t)v & 0xFFu);
            raw[o + 1] = (uint8_t)(((uint16_t)v >> 8) & 0xFFu);
        }
    }
    int32_t scratch[128 * 4];
    uint8_t enc[64 + sizeof(raw)];
    lpc_micro_cfg_t cfg = { LPC_MICRO_PRED_ADAPTIVE_AR2, 1u, 1 };
    int n = lpc_micro_encode_chunk(raw, LPC_MICRO_I16, 128u, 4u, &cfg, scratch, enc, sizeof(enc));
    if (n <= 0) return 2;
    FILE *f = fopen(argv[1], "wb");
    if (!f) return 3;
    if (fwrite(enc, 1u, (size_t)n, f) != (size_t)n) return 4;
    fclose(f);
    return 0;
}
"#;
    std::fs::write(&c_src, code).unwrap();

    let status = Command::new("gcc")
        .args([
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            include_dir.to_str().unwrap(),
            c_src.to_str().unwrap(),
            "-o",
            c_bin.to_str().unwrap(),
        ])
        .status()
        .expect("gcc must be available");
    assert!(status.success(), "C99 compilation of lpcodec_micro.h failed");

    let run = Command::new(&c_bin).arg(&out_file).status().unwrap();
    assert!(run.success(), "C99 binary failed");

    let encoded = std::fs::read(&out_file).unwrap();
    let dec = decode_array(&encoded, 128 * 4).unwrap();
    assert_eq!(dec.dtype, Dtype::I16);
    assert_eq!(dec.shape, vec![128, 4]);
    for r in 0..128i32 {
        for c in 0..4i32 {
            let expected = (r * (c + 3) - 100) as i16;
            let o = ((r * 4 + c) * 2) as usize;
            let got = i16::from_le_bytes([dec.data[o], dec.data[o + 1]]);
            assert_eq!(got, expected);
        }
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn c99_all_dtypes_predictors_rails_and_mersenne_steps_verified_decode() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let include_dir = manifest_dir.join("include");
    let tmp_dir = std::env::temp_dir().join(format!("lpcodec_micro_c99_matrix_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let c_src = tmp_dir.join("matrix.c");
    let c_bin = tmp_dir.join("matrix_bin");
    let out_dir = tmp_dir.join("chunks");
    std::fs::create_dir_all(&out_dir).unwrap();

    let code = r#"
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <limits.h>
#include "lpcodec_micro.h"

static void put_le(uint8_t *dst, uint32_t v, size_t bw) {
    for (size_t b = 0; b < bw; b++) dst[b] = (uint8_t)((v >> (8u * b)) & 0xFFu);
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    const char *dir = argv[1];
    const uint32_t steps_list[3] = { 1u, 17u, 64u };
    const uint32_t ch_list[3]    = { 1u, 3u, 8u };
    const uint32_t step_params[4] = { 1u, 3u, 15u, 255u };

    int32_t scratch[64 * 8];
    uint8_t raw[64 * 8 * 4];
    uint8_t enc[128 + sizeof(raw)];
    uint32_t case_id = 0u;

    for (int dt = 0; dt <= 5; dt++) {
        size_t bw = (dt <= 1) ? 1u : ((dt <= 3) ? 2u : 4u);
        for (int si = 0; si < 3; si++) {
            for (int ci = 0; ci < 3; ci++) {
                uint32_t steps = steps_list[si];
                uint32_t ch = ch_list[ci];
                uint32_t n = steps * ch;
                /* Include rail extremes (0, INT_MIN, INT_MAX, UINT_MAX) + smooth ramp + jitter */
                for (uint32_t i = 0; i < n; i++) {
                    uint32_t u = 0u;
                    if (i == 0u)      u = 0u;
                    else if (i == 1u) u = (bw == 1u) ? 0x80u : ((bw == 2u) ? 0x8000u : 0x80000000u);
                    else if (i == 2u) u = (bw == 1u) ? 0x7Fu : ((bw == 2u) ? 0x7FFFu : 0x7FFFFFFFu);
                    else if (i == 3u) u = (bw == 1u) ? 0xFFu : ((bw == 2u) ? 0xFFFFu : 0xFFFFFFFFu);
                    else              u = (i * 197u + 0x12345678u);
                    put_le(raw + (size_t)i * bw, u, bw);
                }
                for (int pred = 0; pred <= 2; pred++) {
                    for (int st_i = 0; st_i < 4; st_i++) {
                        lpc_micro_cfg_t cfg;
                        cfg.predictor = (lpc_micro_pred_t)pred;
                        cfg.int_step = step_params[st_i];
                        cfg.per_channel_k = (ch > 1u && (pred & 1)) ? 1 : 0;
                        int len = lpc_micro_encode_chunk(
                            raw, (lpc_micro_dtype_t)dt, steps, ch, &cfg, scratch, enc, sizeof(enc)
                        );
                        if (len <= 0) return 2;
                        char path_enc[512], path_raw[512];
                        snprintf(path_enc, sizeof(path_enc), "%s/c_%u_%d_%u_%u_%u.lpc",
                                 dir, case_id, dt, steps, ch, cfg.int_step);
                        snprintf(path_raw, sizeof(path_raw), "%s/c_%u.raw", dir, case_id);
                        FILE *fe = fopen(path_enc, "wb");
                        FILE *fr = fopen(path_raw, "wb");
                        if (!fe || !fr) return 3;
                        if (fwrite(enc, 1u, (size_t)len, fe) != (size_t)len) return 4;
                        if (fwrite(raw, 1u, (size_t)n * bw, fr) != (size_t)n * bw) return 5;
                        fclose(fe);
                        fclose(fr);
                        case_id++;
                    }
                }
            }
        }
    }
    return 0;
}
"#;
    std::fs::write(&c_src, code).unwrap();

    let status = Command::new("gcc")
        .args([
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-I",
            include_dir.to_str().unwrap(),
            c_src.to_str().unwrap(),
            "-o",
            c_bin.to_str().unwrap(),
        ])
        .status()
        .expect("gcc must be available");
    assert!(status.success(), "C99 UBSan compilation of lpcodec_micro.h failed");

    let run = Command::new(&c_bin).arg(&out_dir).status().unwrap();
    assert!(run.success(), "C99 UBSan execution failed (undefined behavior or encode error)");

    let mut checked = 0usize;
    for entry in std::fs::read_dir(&out_dir).unwrap() {
        let p = entry.unwrap().path();
        if p.extension().and_then(|s| s.to_str()) != Some("lpc") {
            continue;
        }
        let stem = p.file_stem().unwrap().to_str().unwrap();
        let parts: Vec<&str> = stem.split('_').collect();
        let case_id: usize = parts[1].parse().unwrap();
        let dt_id: usize = parts[2].parse().unwrap();
        let steps: usize = parts[3].parse().unwrap();
        let ch: usize = parts[4].parse().unwrap();
        let int_step: u64 = parts[5].parse().unwrap();
        let max_err = int_step / 2;

        let raw_path = out_dir.join(format!("c_{case_id}.raw"));
        let raw = std::fs::read(&raw_path).unwrap();
        let encoded = std::fs::read(&p).unwrap();
        let dec = decode_array(&encoded, steps * ch).unwrap();
        let expected_shape = if ch == 1 { vec![steps] } else { vec![steps, ch] };
        assert_eq!(dec.shape, expected_shape);

        if int_step == 1 {
            assert_eq!(dec.data, raw, "lossless mismatch on {stem}");
        } else {
            for i in 0..(steps * ch) {
                let (orig_v, got_v): (i64, i64) = match dt_id {
                    0 => (raw[i] as i8 as i64, dec.data[i] as i8 as i64),
                    1 => (raw[i] as i64, dec.data[i] as i64),
                    2 => (
                        i16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as i64,
                        i16::from_le_bytes([dec.data[2 * i], dec.data[2 * i + 1]]) as i64,
                    ),
                    3 => (
                        u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as i64,
                        u16::from_le_bytes([dec.data[2 * i], dec.data[2 * i + 1]]) as i64,
                    ),
                    4 => (
                        i32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap()) as i64,
                        i32::from_le_bytes(dec.data[4 * i..4 * i + 4].try_into().unwrap()) as i64,
                    ),
                    5 => (
                        u32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap()) as i64,
                        u32::from_le_bytes(dec.data[4 * i..4 * i + 4].try_into().unwrap()) as i64,
                    ),
                    _ => unreachable!(),
                };
                let diff = (got_v - orig_v).unsigned_abs();
                assert!(
                    diff <= max_err,
                    "C99 bound violated on {stem}[{i}]: orig={orig_v}, got={got_v}, max_err={max_err}"
                );
                if orig_v == 0 {
                    assert_eq!(got_v, 0, "0 -> 0 violated on {stem}");
                }
            }
        }
        checked += 1;
    }
    assert_eq!(checked, 6 * 3 * 3 * 3 * 4);
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn gateway_mux_and_reencode_preserving_dither_zero_degradation() {
    use lpcodec::{Effort, EncodeConfig, Tolerance, reencode_preserving_dither};

    let mcfg = MicroConfig {
        int_step: 15, // max_error = 7
        ..MicroConfig::default()
    };
    let steps_per_pkt = 32usize;
    let channels = 4usize;
    let num_pkts = 4usize;

    let mut pkts: Vec<Vec<u8>> = Vec::with_capacity(num_pkts);
    let mut raw_all: Vec<i16> = Vec::with_capacity(num_pkts * steps_per_pkt * channels);
    for p in 0..num_pkts {
        let mut pkt_bytes = Vec::with_capacity(steps_per_pkt * channels * 2);
        for t in 0..steps_per_pkt {
            let gt = (p * steps_per_pkt + t) as i32;
            for c in 0..channels {
                let s = ((gt * 5 - (c as i32) * 31) + ((gt * 17 + c as i32 * 9) % 13)) as i16;
                raw_all.push(s);
                pkt_bytes.extend_from_slice(&s.to_le_bytes());
            }
        }
        let mut out = vec![0u8; 4096];
        let mut scratch = vec![0i32; steps_per_pkt * channels];
        let n = encode_subchunk(
            &pkt_bytes,
            MicroDtype::I16,
            steps_per_pkt,
            channels,
            &mcfg,
            &mut scratch,
            &mut out,
        )
        .unwrap();
        out.truncate(n);
        pkts.push(out);
    }

    // 1. Gateway zero-transcode muxing:
    let pkt_refs: Vec<&[u8]> = pkts.iter().map(|v| v.as_slice()).collect();
    let mut sc_lens_scratch = [0u32; 4];
    let mut muxed = vec![0u8; 16384];
    let mux_len = mux_subchunks_to_chunk(
        &pkt_refs,
        MicroDtype::I16,
        (num_pkts * steps_per_pkt) as u32,
        steps_per_pkt as u32,
        channels as u32,
        &mut sc_lens_scratch,
        &mut muxed,
    )
    .unwrap();
    muxed.truncate(mux_len);

    let dec_mux = decode_array(&muxed, num_pkts * steps_per_pkt * channels).unwrap();
    for (i, &orig) in raw_all.iter().enumerate() {
        let got = i16::from_le_bytes([dec_mux.data[2 * i], dec_mux.data[2 * i + 1]]);
        assert!((got as i32 - orig as i32).abs() <= 7);
    }

    // 2. Gateway re-encoding into a merged [128, 4] Effort::Best sub-chunk via `reencode_preserving_dither`:
    //    even though `EncodeConfig::with_effort` defaults to `DitherMode::Auto`, `reencode_preserving_dither`
    //    detects the undithered MCU stream, forces `DitherMode::None`, merges `[32, 4] -> [128, 4]`,
    //    and achieves 100% zero incremental error (`dec_gw == dec_mux`)!
    let mut gw_cfg = EncodeConfig::with_effort(Effort::Best);
    gw_cfg.tolerance = Tolerance::Absolute { max_error: 7.0 };
    gw_cfg.subchunk_shape = Some(vec![num_pkts * steps_per_pkt, channels]);
    let (reencoded, gw_stats) =
        reencode_preserving_dither(&muxed, num_pkts * steps_per_pkt * channels, &gw_cfg).unwrap();
    assert_eq!(gw_stats.subchunk_shape, vec![128, 4]);
    assert!(gw_stats.dither_chunk_key.is_none());
    let dec_gw = decode_array(&reencoded, num_pkts * steps_per_pkt * channels).unwrap();
    assert_eq!(dec_gw.data, dec_mux.data);
}

