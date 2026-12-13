use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

fn temp_dir(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "lpcodec_cli_test_{}_{}_{}",
        std::process::id(),
        label,
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn write_test_npy(path: &std::path::Path, descr: &str, shape_tuple: &str, payload: &[u8]) {
    let dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_tuple}, }}");
    let total = (10 + dict.len() + 1).div_ceil(64) * 64;
    let hdr_len = (total - 10) as u16;
    let mut buf = Vec::with_capacity(total + payload.len());
    buf.extend_from_slice(b"\x93NUMPY\x01\x00");
    buf.extend_from_slice(&hdr_len.to_le_bytes());
    buf.extend_from_slice(dict.as_bytes());
    buf.resize(total - 1, b' ');
    buf.push(b'\n');
    buf.extend_from_slice(payload);
    fs::write(path, buf).expect("write test npy");
}

#[test]
fn cli_npy_roundtrip_box_partial_inspect_and_verify() {
    let dir = temp_dir("npy_box");
    let bin = env!("CARGO_BIN_EXE_lpcodec");

    // 3D float32 array (4, 16, 16) with NaN gaps and multi-subchunk tiling
    let mut vals = Vec::with_capacity(4 * 16 * 16);
    for z in 0..4usize {
        for y in 0..16usize {
            for x in 0..16usize {
                if z == 1 && y < 4 && x < 4 {
                    vals.push(f32::NAN);
                } else {
                    vals.push(270.0 + (z as f32) * 2.5 + (y as f32) * 0.25 + (x as f32) * 0.125);
                }
            }
        }
    }
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
    let in_npy = dir.join("input.npy");
    let lpc_path = dir.join("chunk.lpc");
    let out_npy = dir.join("restored.npy");
    let box_raw = dir.join("box.raw");
    write_test_npy(&in_npy, "<f4", "(4, 16, 16)", &raw);

    let enc = Command::new(bin)
        .args([
            "encode",
            in_npy.to_str().unwrap(),
            "-o",
            lpc_path.to_str().unwrap(),
            "--nodata",
            "nan",
            "--subchunk-shape",
            "2,8,8",
            "--json",
        ])
        .output()
        .expect("run encode");
    assert!(enc.status.success(), "encode stderr: {}", String::from_utf8_lossy(&enc.stderr));
    let enc_json = String::from_utf8_lossy(&enc.stderr);
    assert!(enc_json.contains("\"num_subchunks\":8"), "got: {enc_json}");

    // Inspect JSON
    let insp = Command::new(bin)
        .args(["inspect", lpc_path.to_str().unwrap(), "--json"])
        .output()
        .expect("run inspect");
    assert!(insp.status.success());
    let insp_out = String::from_utf8_lossy(&insp.stdout);
    assert!(insp_out.contains("\"dtype\":\"float32\""), "got: {insp_out}");
    assert!(insp_out.contains("\"shape\":[4,16,16]"), "got: {insp_out}");
    assert!(insp_out.contains("\"nodata\":\"nan\""), "got: {insp_out}");

    // Verify against original .npy
    let ver = Command::new(bin)
        .args([
            "verify",
            lpc_path.to_str().unwrap(),
            "--expected",
            in_npy.to_str().unwrap(),
        ])
        .output()
        .expect("run verify");
    assert!(ver.status.success(), "verify stderr: {}", String::from_utf8_lossy(&ver.stderr));

    // Full decode to .npy and re-verify
    let dec = Command::new(bin)
        .args([
            "decode",
            lpc_path.to_str().unwrap(),
            "-o",
            out_npy.to_str().unwrap(),
        ])
        .output()
        .expect("run decode");
    assert!(dec.status.success());

    // Seek-based --box partial decode [1:3, 2:10, 4:12] -> raw float32 bytes
    let box_dec = Command::new(bin)
        .args([
            "decode",
            lpc_path.to_str().unwrap(),
            "-o",
            box_raw.to_str().unwrap(),
            "--format",
            "raw",
            "--box",
            "1:3,2:10,4:12",
        ])
        .output()
        .expect("run box decode");
    assert!(
        box_dec.status.success(),
        "box stderr: {}",
        String::from_utf8_lossy(&box_dec.stderr)
    );
    let got_box = fs::read(&box_raw).expect("read box.raw");
    let mut expected_box = Vec::new();
    for z in 1..3usize {
        for y in 2..10usize {
            for x in 4..12usize {
                let idx = (z * 16 + y) * 16 + x;
                expected_box.extend_from_slice(&vals[idx].to_bits().to_le_bytes());
            }
        }
    }
    assert_eq!(got_box, expected_box);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_stdin_stdout_raw_pipeline_complex_and_bounded_error() {
    let dir = temp_dir("pipe_complex");
    let bin = env!("CARGO_BIN_EXE_lpcodec");

    // 1. Stdin -> stdout raw i16 pipeline
    let values: Vec<i16> = (0..512).map(|i| ((i * 7) % 300 - 150) as i16).collect();
    let raw_i16: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut enc_child = Command::new(bin)
        .args(["encode", "-", "-o", "-", "--dtype", "i16", "--shape", "16,32"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn encode");
    enc_child
        .stdin
        .take()
        .unwrap()
        .write_all(&raw_i16)
        .expect("write stdin");
    let enc_out = enc_child.wait_with_output().expect("wait encode");
    assert!(enc_out.status.success());

    let mut dec_child = Command::new(bin)
        .args(["decode", "-", "-o", "-", "--format", "raw"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn decode");
    dec_child
        .stdin
        .take()
        .unwrap()
        .write_all(&enc_out.stdout)
        .expect("write encoded stdin");
    let dec_out = dec_child.wait_with_output().expect("wait decode");
    assert!(dec_out.status.success());
    assert_eq!(dec_out.stdout, raw_i16);

    // 2. Complex64 .npy round-trip (--complex)
    let c64_floats: Vec<f32> = (0..64).map(|i| (i as f32) * 0.5 - 8.0).collect();
    let c64_raw: Vec<u8> = c64_floats.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
    let c64_in = dir.join("c64_in.npy");
    let c64_lpc = dir.join("c64.lpc");
    let c64_out = dir.join("c64_out.npy");
    write_test_npy(&c64_in, "<c8", "(4, 8)", &c64_raw);

    assert!(
        Command::new(bin)
            .args(["encode", c64_in.to_str().unwrap(), "-o", c64_lpc.to_str().unwrap()])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(bin)
            .args([
                "decode",
                c64_lpc.to_str().unwrap(),
                "-o",
                c64_out.to_str().unwrap(),
                "--complex"
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(bin)
            .args([
                "verify",
                c64_lpc.to_str().unwrap(),
                "--expected",
                c64_out.to_str().unwrap()
            ])
            .status()
            .unwrap()
            .success()
    );

    // 3. Seeded dithered bounded-error mode + untrusted input rejection
    let lossy_lpc = dir.join("lossy.lpc");
    let lossy_raw = dir.join("lossy.raw");
    assert!(
        Command::new(bin)
            .args([
                "encode",
                c64_in.to_str().unwrap(),
                "-o",
                lossy_lpc.to_str().unwrap(),
                "--abs-error",
                "0.05",
                "--dither",
                "seed:0123456789abcdef0123456789abcdef",
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(bin)
            .args([
                "decode",
                lossy_lpc.to_str().unwrap(),
                "-o",
                lossy_raw.to_str().unwrap(),
                "--format",
                "raw",
            ])
            .status()
            .unwrap()
            .success()
    );
    let dec_lossy = fs::read(&lossy_raw).unwrap();
    for (orig_b, got_b) in c64_raw.chunks_exact(4).zip(dec_lossy.chunks_exact(4)) {
        let orig = f32::from_le_bytes(orig_b.try_into().unwrap()) as f64;
        let got = f32::from_le_bytes(got_b.try_into().unwrap()) as f64;
        assert!((got - orig).abs() <= 0.05, "orig={orig}, got={got}");
    }

    // --max-elements limit enforced cleanly
    let over_limit = Command::new(bin)
        .args([
            "decode",
            lossy_lpc.to_str().unwrap(),
            "-o",
            lossy_raw.to_str().unwrap(),
            "--max-elements",
            "10",
        ])
        .output()
        .unwrap();
    assert!(!over_limit.status.success());

    // 4. Heteroscedastic --noise-sigma-map with float32 .npy uncertainty (NaN at NaN pixels)
    let het_vals: Vec<f32> = (0..64)
        .map(|i| if i < 16 { f32::NAN } else { 1850.0 + (i as f32) * 0.5 })
        .collect();
    let het_sig: Vec<f32> = (0..64)
        .map(|i| {
            if i < 16 {
                f32::NAN
            } else if i < 32 {
                0.8
            } else {
                8.0
            }
        })
        .collect();
    let het_in = dir.join("het_in.npy");
    let het_sig_npy = dir.join("het_sig.npy");
    let het_lpc = dir.join("het.lpc");
    let het_out = dir.join("het_out.raw");
    let het_raw: Vec<u8> = het_vals.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
    let sig_raw: Vec<u8> = het_sig.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
    write_test_npy(&het_in, "<f4", "(4, 16)", &het_raw);
    write_test_npy(&het_sig_npy, "<f4", "(4, 16)", &sig_raw);

    assert!(
        Command::new(bin)
            .args([
                "encode",
                het_in.to_str().unwrap(),
                "-o",
                het_lpc.to_str().unwrap(),
                "--nodata",
                "nan",
                "--subchunk-shape",
                "1,16",
                "--noise-sigma-map",
                &format!("{},1.0", het_sig_npy.display()),
                "--dither",
                "seed:0123456789abcdef0123456789abcdef",
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(bin)
            .args([
                "decode",
                het_lpc.to_str().unwrap(),
                "-o",
                het_out.to_str().unwrap(),
                "--format",
                "raw",
            ])
            .status()
            .unwrap()
            .success()
    );
    let got_het = fs::read(&het_out).unwrap();
    for (i, b) in got_het.chunks_exact(4).enumerate() {
        let got = f32::from_le_bytes(b.try_into().unwrap());
        if i < 16 {
            assert!(got.is_nan());
        } else {
            assert!((got as f64 - het_vals[i] as f64).abs() <= 0.5 * (het_sig[i] as f64));
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_decode_out_dtype_rounding_saturate_and_nodata_to_nan() {
    let dir = temp_dir("out_dtype");
    let bin = env!("CARGO_BIN_EXE_lpcodec");

    // 1. F32 chunk with finite >65504, +Inf, and NaN -> F16 with --saturate-overflow (full + --box)
    let f32_vals = [
        70_000.0_f32,
        f32::INFINITY,
        f32::NAN,
        1.0,
        -70_000.0,
        f32::NEG_INFINITY,
        -0.0,
        2.5,
    ];
    let f32_raw: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
    let in_npy = dir.join("f32_in.npy");
    let lpc_path = dir.join("f32.lpc");
    let out_f16_raw = dir.join("out_f16.raw");
    let out_box_f16_raw = dir.join("box_f16.raw");
    write_test_npy(&in_npy, "<f4", "(2, 4)", &f32_raw);

    assert!(
        Command::new(bin)
            .args([
                "encode",
                in_npy.to_str().unwrap(),
                "-o",
                lpc_path.to_str().unwrap(),
                "--nodata",
                "nan",
                "--subchunk-shape",
                "1,4",
            ])
            .status()
            .unwrap()
            .success()
    );

    assert!(
        Command::new(bin)
            .args([
                "decode",
                lpc_path.to_str().unwrap(),
                "-o",
                out_f16_raw.to_str().unwrap(),
                "--format",
                "raw",
                "--out-dtype",
                "f16",
                "--rounding",
                "stochastic:0123456789abcdef0123456789abcdef",
                "--saturate-overflow",
            ])
            .status()
            .unwrap()
            .success()
    );
    let got_f16 = fs::read(&out_f16_raw).unwrap();
    assert_eq!(got_f16.len(), 8 * 2);
    assert_eq!(u16::from_le_bytes([got_f16[0], got_f16[1]]), 0x7BFF); // +65504.0
    assert_eq!(u16::from_le_bytes([got_f16[2], got_f16[3]]), 0x7C00); // +Inf preserved!
    assert_eq!(u16::from_le_bytes([got_f16[4], got_f16[5]]), 0x7E00); // qNaN
    assert_eq!(u16::from_le_bytes([got_f16[8], got_f16[9]]), 0xFBFF); // -65504.0
    assert_eq!(u16::from_le_bytes([got_f16[10], got_f16[11]]), 0xFC00); // -Inf preserved!

    assert!(
        Command::new(bin)
            .args([
                "decode",
                lpc_path.to_str().unwrap(),
                "-o",
                out_box_f16_raw.to_str().unwrap(),
                "--format",
                "raw",
                "--box",
                "1:2,0:3",
                "--out-dtype",
                "f16",
                "--rounding",
                "stochastic:0123456789abcdef0123456789abcdef",
                "--saturate-overflow",
            ])
            .status()
            .unwrap()
            .success()
    );
    let got_box = fs::read(&out_box_f16_raw).unwrap();
    assert_eq!(got_box, &got_f16[8..14]);

    // 2. I16 chunk with nodata=-9999 -> BF16 with --nodata-to-nan
    let i16_vals: [i16; 4] = [-9999, 0, 128, -64];
    let i16_raw: Vec<u8> = i16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let i16_in = dir.join("i16.npy");
    let i16_lpc = dir.join("i16.lpc");
    let bf16_raw = dir.join("bf16.raw");
    write_test_npy(&i16_in, "<i2", "(4,)", &i16_raw);
    assert!(
        Command::new(bin)
            .args([
                "encode",
                i16_in.to_str().unwrap(),
                "-o",
                i16_lpc.to_str().unwrap(),
                "--nodata",
                "-9999",
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(bin)
            .args([
                "decode",
                i16_lpc.to_str().unwrap(),
                "-o",
                bf16_raw.to_str().unwrap(),
                "--format",
                "raw",
                "--out-dtype",
                "bf16",
                "--nodata-to-nan",
            ])
            .status()
            .unwrap()
            .success()
    );
    let got_bf16 = fs::read(&bf16_raw).unwrap();
    assert_eq!(u16::from_le_bytes([got_bf16[0], got_bf16[1]]), 0x7FC0);
    assert_eq!(u16::from_le_bytes([got_bf16[2], got_bf16[3]]), 0x0000);

    let _ = fs::remove_dir_all(&dir);
}
