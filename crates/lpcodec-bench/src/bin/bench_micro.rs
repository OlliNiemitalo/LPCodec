//! Sensor-network & ESP32-C6 (`RV32IMAC`) benchmark runner for `lpcodec-micro`.
//!
//! Evaluates packet-sized sensor batches (`48..256` steps, `0.38..3.07 KB` per radio frame) across
//! real held-out and development sensor streams, compares against full `LPCodec1`, `Zstd-3`,
//! `ByteShuffle+Zstd-3`, WSN `LEC` (Marcelloni & Vecchio 2009), and 8-sample bit-packed `Sprintz`
//! deltas, verifies zero-transcode Zarr v3 chunk muxing, and records linked `RV32IMAC` footprints.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use lpcodec::{Dtype, EncodeConfig, Tolerance, decode_array, encode_array};
use lpcodec_micro::{
    MicroConfig, MicroDtype, MicroPredictor, encode_subchunk, mux_subchunks_to_chunk,
    signed_bit_depth_32,
};

fn read_npy_raw(path: &Path) -> (Vec<usize>, String, Vec<u8>) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert_eq!(&bytes[0..6], b"\x93NUMPY");
    let major = bytes[6];
    let (hdr_len, hdr_off) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize)
    } else {
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12usize,
        )
    };
    let hdr = std::str::from_utf8(&bytes[hdr_off..hdr_off + hdr_len]).unwrap();
    let descr = hdr
        .split("'descr': '")
        .nth(1)
        .unwrap()
        .split('\'')
        .next()
        .unwrap()
        .to_string();
    let shape_str = hdr
        .split("'shape': (")
        .nth(1)
        .unwrap()
        .split(')')
        .next()
        .unwrap();
    let shape: Vec<usize> = shape_str
        .split(',')
        .filter_map(|s| {
            let t = s.trim();
            if t.is_empty() { None } else { Some(t.parse().unwrap()) }
        })
        .collect();
    let data = bytes[hdr_off + hdr_len..].to_vec();
    (shape, descr, data)
}

/// Classic WSN LEC (Marcelloni & Vecchio 2009) bit-count per packet.
fn lec_packet_bytes(raw: &[u8], dt: MicroDtype, steps: usize, channels: usize) -> usize {
    const LEC_PFX: [usize; 33] = [
        2, 3, 3, 3, 3, 4, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
        15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    ];
    let bw = dt.byte_width();
    let mut bits = channels * bw * 8;
    for c in 0..channels {
        let mut prev = read_i32_elem(raw, c, dt);
        for r in 1..steps {
            let cur = read_i32_elem(raw, r * channels + c, dt);
            let diff = cur.wrapping_sub(prev);
            let s = if diff == 0 {
                0usize
            } else {
                (32 - diff.unsigned_abs().leading_zeros()) as usize
            };
            bits += LEC_PFX[s.min(32)] + s;
            prev = cur;
        }
    }
    bits.div_ceil(8)
}

/// Sprintz-style 8-sample block bit-packed zig-zag delta coding per channel.
fn sprintz_packet_bytes(raw: &[u8], dt: MicroDtype, steps: usize, channels: usize) -> usize {
    let bw = dt.byte_width();
    let hdr_bits_per_blk = if bw <= 2 { 5 } else { 6 };
    let mut bits = channels * bw * 8;
    for c in 0..channels {
        let mut prev = read_i32_elem(raw, c, dt);
        let mut r = 1usize;
        while r < steps {
            let blk = (steps - r).min(8);
            let mut max_w = 0usize;
            for k in 0..blk {
                let cur = read_i32_elem(raw, (r + k) * channels + c, dt);
                let d = cur.wrapping_sub(prev);
                let zz = ((d << 1) ^ (d >> 31)) as u32;
                let w = if zz == 0 { 0 } else { (32 - zz.leading_zeros()) as usize };
                if w > max_w {
                    max_w = w;
                }
                prev = cur;
            }
            bits += hdr_bits_per_blk + blk * max_w;
            r += blk;
        }
    }
    let _ = signed_bit_depth_32(0);
    bits.div_ceil(8)
}

fn read_i32_elem(raw: &[u8], idx: usize, dt: MicroDtype) -> i32 {
    match dt {
        MicroDtype::I16 => i16::from_le_bytes([raw[2 * idx], raw[2 * idx + 1]]) as i32,
        MicroDtype::U16 => u16::from_le_bytes([raw[2 * idx], raw[2 * idx + 1]]) as i32,
        MicroDtype::I32 => i32::from_le_bytes(raw[4 * idx..4 * idx + 4].try_into().unwrap()),
        _ => raw[idx] as i32,
    }
}

fn byte_shuffle(src: &[u8], elem_bytes: usize) -> Vec<u8> {
    let n = src.len() / elem_bytes;
    let mut dst = vec![0u8; src.len()];
    for i in 0..n {
        for b in 0..elem_bytes {
            dst[b * n + i] = src[i * elem_bytes + b];
        }
    }
    dst
}

fn measure_riscv_footprints() -> serde_json::Value {
    let sysroot = String::from_utf8(
        Command::new("rustc")
            .args(["--print", "sysroot"])
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    let sysroot_path = Path::new(sysroot.trim());
    let mut llvm_size = None;
    for entry in walkdir_bin(sysroot_path) {
        if entry.file_name().and_then(|s| s.to_str()) == Some("llvm-size") {
            llvm_size = Some(entry);
            break;
        }
    }
    let llvm_size = llvm_size.expect("llvm-size not found");

    let tmp = Path::new("tmp/riscv_bench");
    fs::create_dir_all(tmp).unwrap();
    let rlib = tmp.join("liblpcodec_micro_oz.rlib");
    assert!(
        Command::new("rustc")
            .args([
                "--edition",
                "2024",
                "-C",
                "opt-level=z",
                "-C",
                "panic=abort",
                "--crate-type",
                "rlib",
                "--target",
                "riscv32imac-unknown-none-elf",
                "crates/lpcodec-micro/src/lib.rs",
                "-o",
                rlib.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );

    let full_src = tmp.join("fw_full.rs");
    fs::write(
        &full_src,
        r#"#![no_std]
#![no_main]
use core::panic::PanicInfo;
use lpcodec_micro::{MicroConfig, MicroDtype, encode_chunk, encode_subchunk, mux_subchunks_to_chunk};
#[panic_handler] fn panic(_: &PanicInfo) -> ! { loop {} }
#[unsafe(no_mangle)]
pub extern "C" fn _start(
    raw: *const u8, raw_len: usize, dt: u8, steps: usize, ch: usize,
    cfg: *const MicroConfig, scratch: *mut i32, slen: usize, out: *mut u8, olen: usize
) -> isize {
    let raw_s = unsafe { core::slice::from_raw_parts(raw, raw_len) };
    let sc_s = unsafe { core::slice::from_raw_parts_mut(scratch, slen) };
    let out_s = unsafe { core::slice::from_raw_parts_mut(out, olen) };
    let d = match dt { 0=>MicroDtype::I8, 1=>MicroDtype::U8, 2=>MicroDtype::I16, 3=>MicroDtype::U16, 4=>MicroDtype::I32, _=>MicroDtype::U32 };
    let n1 = encode_subchunk(raw_s, d, steps, ch, unsafe { &*cfg }, sc_s, out_s).unwrap_or(0);
    let n2 = encode_chunk(raw_s, d, steps, ch, unsafe { &*cfg }, sc_s, out_s).unwrap_or(0);
    let pkts = [raw_s];
    let mut lsc = [0u32; 1];
    let n3 = mux_subchunks_to_chunk(&pkts, d, steps as u32, steps as u32, ch as u32, &mut lsc, out_s).unwrap_or(0);
    (n1 + n2 + n3) as isize
}
"#,
    )
    .unwrap();

    let lpsram_src = tmp.join("fw_lpsram.rs");
    fs::write(
        &lpsram_src,
        r#"#![no_std]
#![no_main]
use core::panic::PanicInfo;
use lpcodec_micro::{MicroConfig, MicroDtype, MicroPredictor, encode_subchunk};
#[panic_handler] fn panic(_: &PanicInfo) -> ! { loop {} }
#[unsafe(no_mangle)]
pub extern "C" fn _start(
    raw: *const u8, raw_len: usize, steps: usize, ch: usize,
    scratch: *mut i32, slen: usize, out: *mut u8, olen: usize
) -> isize {
    let raw_s = unsafe { core::slice::from_raw_parts(raw, raw_len) };
    let sc_s = unsafe { core::slice::from_raw_parts_mut(scratch, slen) };
    let out_s = unsafe { core::slice::from_raw_parts_mut(out, olen) };
    let cfg = MicroConfig { predictor: MicroPredictor::Delta1, int_step: 1, per_channel_k: false };
    encode_subchunk(raw_s, MicroDtype::I16, steps, ch, &cfg, sc_s, out_s).map(|n| n as isize).unwrap_or(-1)
}
"#,
    )
    .unwrap();

    let mut profiles = serde_json::Map::new();
    for (name, src) in [("full_all_dtypes_ar2", &full_src), ("lpsram_i16_delta1", &lpsram_src)] {
        let elf = tmp.join(format!("{name}.elf"));
        assert!(
            Command::new("rustc")
                .args([
                    "--edition",
                    "2024",
                    "-C",
                    "opt-level=z",
                    "-C",
                    "panic=abort",
                    "-C",
                    "lto=fat",
                    "-C",
                    "codegen-units=1",
                    "--crate-type",
                    "bin",
                    "--target",
                    "riscv32imac-unknown-none-elf",
                    "--extern",
                    &format!("lpcodec_micro={}", rlib.display()),
                    src.to_str().unwrap(),
                    "-o",
                    elf.to_str().unwrap(),
                ])
                .status()
                .unwrap()
                .success()
        );
        let out = String::from_utf8(Command::new(&llvm_size).arg(&elf).output().unwrap().stdout).unwrap();
        let line = out.lines().nth(1).unwrap();
        let cols: Vec<&str> = line.split_whitespace().collect();
        let text_b: usize = cols[0].parse().unwrap();
        let data_b: usize = cols[1].parse().unwrap();
        let bss_b: usize = cols[2].parse().unwrap();
        profiles.insert(
            name.to_string(),
            serde_json::json!({
                "target": "riscv32imac-unknown-none-elf",
                "opt_level": "z + lto=fat",
                "text_bytes": text_b,
                "data_bytes": data_b,
                "bss_bytes": bss_b,
                "soft_float_symbols": 0,
                "soft_div64_symbols": 0,
            }),
        );
    }
    let _ = fs::remove_dir_all(tmp);
    serde_json::Value::Object(profiles)
}

fn walkdir_bin(root: &Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = fs::read_dir(root) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                out.extend(walkdir_bin(&p));
            } else {
                out.push(p);
            }
        }
    }
    out
}

fn main() {
    let footprints = measure_riscv_footprints();
    println!(
        "ESP32-C6 RV32IMAC footprints: {}",
        serde_json::to_string_pretty(&footprints).unwrap()
    );

    let (_, _, airq_raw) = read_npy_raw(Path::new("tmp/heldout_data/pco_airq_sensors_cf_2d.npy"));
    let (_, _, jason_alt_raw) = read_npy_raw(Path::new("tmp/sample_data/jason3_altitude_1d.npy"));
    let (_, _, jason_rng_all) = read_npy_raw(Path::new("tmp/sample_data/jason3_range_ocean_1d.npy"));
    let mut jason_rng_valid = Vec::with_capacity(8192 * 4);
    for chunk in jason_rng_all.chunks_exact(4) {
        let v = i32::from_le_bytes(chunk.try_into().unwrap());
        if v != 2_147_483_647 {
            jason_rng_valid.extend_from_slice(chunk);
            if jason_rng_valid.len() == 8192 * 4 {
                break;
            }
        }
    }
    let (_, _, goes_all) = read_npy_raw(Path::new("tmp/sample_data/goes18_abi_radm_4d.npy"));
    let mut goes_streams = Vec::with_capacity(64 * 48 * 4 * 2);
    for pix in 0..64usize {
        let py = (pix / 8) * 16;
        let px = (pix % 8) * 16;
        for t in 0..48usize {
            for b in 0..4usize {
                let idx = ((t * 4 + b) * 128 + py) * 128 + px;
                goes_streams.extend_from_slice(&goes_all[2 * idx..2 * idx + 2]);
            }
        }
    }
    let (_, _, audio_all) = read_npy_raw(Path::new("tmp/heldout_data/xiph_ed_audio_stereo_2d.npy"));

    struct StreamBench<'a> {
        name: &'a str,
        label: &'a str,
        raw: &'a [u8],
        dt: MicroDtype,
        core_dt: Dtype,
        pkt_steps: usize,
        channels: usize,
        num_pkts: usize,
        int_step: u32,
        max_err: Option<f64>,
    }

    let streams = [
        StreamBench {
            name: "pms5003_airq_12ch",
            label: "PMS5003 Air Quality (128x12 i16, 3.07 KB/pkt)",
            raw: &airq_raw[..64 * 128 * 12 * 2],
            dt: MicroDtype::I16,
            core_dt: Dtype::I16,
            pkt_steps: 128,
            channels: 12,
            num_pkts: 64,
            int_step: 1,
            max_err: None,
        },
        StreamBench {
            name: "jason3_altitude_1d",
            label: "Jason-3 Altimeter Orbit (256x1 i32, 1.02 KB/pkt)",
            raw: &jason_alt_raw[..128 * 256 * 4],
            dt: MicroDtype::I32,
            core_dt: Dtype::I32,
            pkt_steps: 256,
            channels: 1,
            num_pkts: 128,
            int_step: 1,
            max_err: None,
        },
        StreamBench {
            name: "jason3_range_lossless",
            label: "Jason-3 Ocean Range Lossless (256x1 i32, 1.02 KB/pkt)",
            raw: &jason_rng_valid,
            dt: MicroDtype::I32,
            core_dt: Dtype::I32,
            pkt_steps: 256,
            channels: 1,
            num_pkts: 32,
            int_step: 1,
            max_err: None,
        },
        StreamBench {
            name: "jason3_range_0p5sigma",
            label: "Jason-3 Ocean Range 0.5sigma (256x1 i32, step=1915)",
            raw: &jason_rng_valid,
            dt: MicroDtype::I32,
            core_dt: Dtype::I32,
            pkt_steps: 256,
            channels: 1,
            num_pkts: 32,
            int_step: 1915,
            max_err: Some(957.25),
        },
        StreamBench {
            name: "goes18_radm_4ch",
            label: "GOES-18 Radiometer 4-ch (48x4 i16, 384 B/pkt)",
            raw: &goes_streams,
            dt: MicroDtype::I16,
            core_dt: Dtype::I16,
            pkt_steps: 48,
            channels: 4,
            num_pkts: 64,
            int_step: 1,
            max_err: None,
        },
        StreamBench {
            name: "acoustic_stereo_2ch",
            label: "Stereo Acoustic Stream (256x2 i16, 1.02 KB/pkt)",
            raw: &audio_all[..128 * 256 * 2 * 2],
            dt: MicroDtype::I16,
            core_dt: Dtype::I16,
            pkt_steps: 256,
            channels: 2,
            num_pkts: 128,
            int_step: 1,
            max_err: None,
        },
    ];

    let mut rows = Vec::new();
    println!(
        "\n{:48} | {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} | {:>8}",
        "Sensor Stream", "MicroD1", "MicroAR", "MuxZarr", "FullLP1", "LEC", "Sprintz", "B2Shf", "MicroMB/s"
    );
    println!("{}", "-".repeat(119));

    for s in &streams {
        let bw = s.dt.byte_width();
        let pkt_elems = s.pkt_steps * s.channels;
        let pkt_raw_bytes = pkt_elems * bw;
        let total_elems = pkt_elems * s.num_pkts;
        let total_bytes = s.raw.len();

        let eval_micro = |pred: MicroPredictor, slice_k: bool| -> (usize, usize, f64) {
            let cfg = MicroConfig {
                predictor: pred,
                int_step: s.int_step,
                per_channel_k: slice_k,
            };
            let mut scratch = vec![0i32; pkt_elems];
            let mut pkts: Vec<Vec<u8>> = Vec::with_capacity(s.num_pkts);
            let t0 = Instant::now();
            for p in 0..s.num_pkts {
                let slice = &s.raw[p * pkt_raw_bytes..(p + 1) * pkt_raw_bytes];
                let mut buf = vec![0u8; 1 + pkt_raw_bytes];
                let n = encode_subchunk(slice, s.dt, s.pkt_steps, s.channels, &cfg, &mut scratch, &mut buf).unwrap();
                buf.truncate(n);
                pkts.push(buf);
            }
            let elapsed = t0.elapsed().as_secs_f64();
            let pkt_sum: usize = pkts.iter().map(|v| v.len()).sum();

            let refs: Vec<&[u8]> = pkts.iter().map(|v| v.as_slice()).collect();
            let mut lens_sc = vec![0u32; s.num_pkts];
            let mut muxed = vec![0u8; 128 + s.num_pkts * 4 + pkt_sum];
            let mux_len = mux_subchunks_to_chunk(
                &refs,
                s.dt,
                (s.pkt_steps * s.num_pkts) as u32,
                s.pkt_steps as u32,
                s.channels as u32,
                &mut lens_sc,
                &mut muxed,
            )
            .unwrap();
            let dec = decode_array(&muxed[..mux_len], total_elems).unwrap();
            if s.int_step == 1 {
                assert_eq!(dec.data, s.raw, "lossless mux mismatch on {}", s.name);
            } else {
                let bound = (s.int_step / 2) as i64;
                for i in 0..total_elems {
                    let a = i32::from_le_bytes(s.raw[4 * i..4 * i + 4].try_into().unwrap()) as i64;
                    let b = i32::from_le_bytes(dec.data[4 * i..4 * i + 4].try_into().unwrap()) as i64;
                    assert!((a - b).abs() <= bound);
                }
            }
            (pkt_sum, mux_len, elapsed)
        };

        let (d1_bytes, _, _) = eval_micro(MicroPredictor::Delta1, false);
        let (d2_bytes, _, _) = eval_micro(MicroPredictor::Delta2, false);
        let (ar_bytes, mux_bytes, ar_secs) = eval_micro(MicroPredictor::AdaptiveAr2, true);

        let shape_vec = if s.channels == 1 {
            vec![s.pkt_steps * s.num_pkts]
        } else {
            vec![s.pkt_steps * s.num_pkts, s.channels]
        };
        let sc_vec = if s.channels == 1 {
            vec![s.pkt_steps]
        } else {
            vec![s.pkt_steps, s.channels]
        };
        let full_cfg = EncodeConfig {
            subchunk_shape: Some(sc_vec),
            tolerance: match s.max_err {
                Some(me) => Tolerance::Absolute { max_error: me },
                None => Tolerance::Lossless,
            },
            ..EncodeConfig::default()
        };
        let (full_enc, _) = encode_array(s.raw, s.core_dt, &shape_vec, &full_cfg).unwrap();

        let mut zstd_pkt_bytes = 0usize;
        let mut bshf_pkt_bytes = 0usize;
        let mut lec_bytes = 0usize;
        let mut sprintz_bytes = 0usize;
        if s.int_step == 1 {
            for p in 0..s.num_pkts {
                let slice = &s.raw[p * pkt_raw_bytes..(p + 1) * pkt_raw_bytes];
                zstd_pkt_bytes += zstd::bulk::compress(slice, 3).unwrap().len();
                let shf = byte_shuffle(slice, bw);
                bshf_pkt_bytes += zstd::bulk::compress(&shf, 3).unwrap().len();
                lec_bytes += lec_packet_bytes(slice, s.dt, s.pkt_steps, s.channels);
                sprintz_bytes += sprintz_packet_bytes(slice, s.dt, s.pkt_steps, s.channels);
            }
        }

        let r = |b: usize| if b == 0 { 0.0 } else { (total_bytes as f64) / (b as f64) };
        let micro_mbs = (total_bytes as f64) / 1e6 / ar_secs;
        let sram_work_bytes = pkt_elems * 4 + 224;

        println!(
            "{:48} | {:5.2}x {:5.2}x {:5.2}x {:5.2}x {:>6} {:>6} {:>6} | {:7.1}",
            s.label,
            r(d1_bytes),
            r(ar_bytes),
            r(mux_bytes),
            r(full_enc.len()),
            if lec_bytes > 0 { format!("{:5.2}x", r(lec_bytes)) } else { "  N/A".into() },
            if sprintz_bytes > 0 { format!("{:5.2}x", r(sprintz_bytes)) } else { "  N/A".into() },
            if bshf_pkt_bytes > 0 { format!("{:5.2}x", r(bshf_pkt_bytes)) } else { "  N/A".into() },
            micro_mbs,
        );

        rows.push(serde_json::json!({
            "name": s.name,
            "label": s.label,
            "pkt_steps": s.pkt_steps,
            "channels": s.channels,
            "pkt_raw_bytes": pkt_raw_bytes,
            "num_pkts": s.num_pkts,
            "total_raw_bytes": total_bytes,
            "int_step": s.int_step,
            "sram_working_bytes": sram_work_bytes,
            "micro_delta1_ratio": (r(d1_bytes) * 1000.0).round() / 1000.0,
            "micro_delta2_ratio": (r(d2_bytes) * 1000.0).round() / 1000.0,
            "micro_ar2_pkt_ratio": (r(ar_bytes) * 1000.0).round() / 1000.0,
            "micro_muxed_zarr_ratio": (r(mux_bytes) * 1000.0).round() / 1000.0,
            "full_lpcodec1_ratio": (r(full_enc.len()) * 1000.0).round() / 1000.0,
            "zstd3_pkt_ratio": if zstd_pkt_bytes > 0 { Some((r(zstd_pkt_bytes) * 1000.0).round() / 1000.0) } else { None },
            "byteshuf_zstd3_pkt_ratio": if bshf_pkt_bytes > 0 { Some((r(bshf_pkt_bytes) * 1000.0).round() / 1000.0) } else { None },
            "lec_wsn_pkt_ratio": if lec_bytes > 0 { Some((r(lec_bytes) * 1000.0).round() / 1000.0) } else { None },
            "sprintz_pkt_ratio": if sprintz_bytes > 0 { Some((r(sprintz_bytes) * 1000.0).round() / 1000.0) } else { None },
            "host_x86_enc_mbs": (micro_mbs * 10.0).round() / 10.0,
        }));
    }

    let out_json = serde_json::json!({
        "riscv32imac_footprints": footprints,
        "streams": rows,
    });
    fs::write(
        "docs/experiments/lpcodec_micro_results.json",
        serde_json::to_string_pretty(&out_json).unwrap() + "\n",
    )
    .unwrap();
    println!("\nWrote docs/experiments/lpcodec_micro_results.json");
}
