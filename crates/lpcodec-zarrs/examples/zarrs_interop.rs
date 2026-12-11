//! Cross-language Zarr v3 interoperability helper between Rust `zarrs` (`lpcodec-zarrs`)
//! and Python `zarr` (`lpcodec-py`).
//!
//! Usage:
//!   cargo run -p lpcodec-zarrs --example zarrs_interop -- write <store_dir> <expected_dir>
//!   cargo run -p lpcodec-zarrs --example zarrs_interop -- verify <store_dir> <expected_dir>

use std::fs;
use std::path::Path;
use std::sync::Arc;

use lpcodec_zarrs::{
    LpcodecCodec, LpcodecCodecConfiguration, LpcodecEffortConfig, LpcodecNodataMode,
    LpcodecToleranceConfig,
};
use serde::{Deserialize, Serialize};
use zarrs::array::{Array, ArrayBuilder, ArraySubset, DataType, FillValue, data_type};
use zarrs::filesystem::FilesystemStore;

#[derive(Debug, Serialize, Deserialize)]
struct InteropArraySpec {
    path: String,
    dtype: String,
    shape: Vec<u64>,
    raw_file: String,
    #[serde(default)]
    subset_starts: Option<Vec<u64>>,
    #[serde(default)]
    subset_ends: Option<Vec<u64>>,
    #[serde(default)]
    subset_raw_file: Option<String>,
    /// If `Some(tol)`, compare float/int within `tol`; if `None`, require exact raw byte equality.
    #[serde(default)]
    abs_tol: Option<f64>,
    #[serde(default)]
    rel_tol: Option<f64>,
}

fn make_raw_data(dtype_name: &str, shape: &[u64], fv_bytes: &[u8]) -> Vec<u8> {
    let n: usize = shape.iter().product::<u64>() as usize;
    let bw = fv_bytes.len();
    let mut raw = vec![0u8; n * bw];
    for i in 0..n {
        if i % 13 == 0 {
            raw[i * bw..(i + 1) * bw].copy_from_slice(fv_bytes);
            continue;
        }
        match dtype_name {
            "int8" => raw[i] = (((i as i32 * 5 + 3) % 100) - 50) as i8 as u8,
            "uint8" => raw[i] = ((i * 7 + 11) % 240) as u8,
            "int16" => {
                let v = (1000i32 + (i as i32 * 7) % 4000 - 2000) as i16;
                raw[i * 2..(i + 1) * 2].copy_from_slice(&v.to_le_bytes());
            }
            "uint16" => {
                let v = (5000u32 + (i as u32 * 13) % 20000) as u16;
                raw[i * 2..(i + 1) * 2].copy_from_slice(&v.to_le_bytes());
            }
            "int32" => {
                let v = 100_000i32 + (i as i32) * 19;
                raw[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }
            "uint32" => {
                let v = 500_000u32 + (i as u32) * 23;
                raw[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }
            "int64" => {
                let v = (i as i64) * 1000 - 5000;
                raw[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
            }
            "uint64" => {
                let v = (i as u64) * 2048 + 17;
                raw[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
            }
            "float16" => {
                let v: u16 = 0x3C00u16 + ((i as u16) % 256);
                raw[i * 2..(i + 1) * 2].copy_from_slice(&v.to_le_bytes());
            }
            "float32" => {
                let v = 280.0f32 + (i as f32) * 0.037 + ((i * 13) % 7) as f32 * 0.001;
                raw[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }
            "float64" => {
                let v = -0.5f64 + (i as f64) * 1e-4;
                raw[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
            }
            other => panic!("unsupported dtype {other}"),
        }
    }
    raw
}

fn run_write(store_dir: &Path, expected_dir: &Path) {
    fs::create_dir_all(store_dir).expect("create store_dir");
    fs::create_dir_all(expected_dir).expect("create expected_dir");
    let store = Arc::new(FilesystemStore::new(store_dir).expect("open FilesystemStore"));

    let mut specs: Vec<InteropArraySpec> = Vec::new();

    // 1. All 11 Zarr-Python-native dtypes (lossless).
    let dtype_cases: Vec<(&str, DataType, FillValue)> = vec![
        ("int8", data_type::int8(), FillValue::from(-128i8)),
        ("uint8", data_type::uint8(), FillValue::from(255u8)),
        ("int16", data_type::int16(), FillValue::from(-9999i16)),
        ("uint16", data_type::uint16(), FillValue::from(65535u16)),
        ("int32", data_type::int32(), FillValue::from(-99999i32)),
        ("uint32", data_type::uint32(), FillValue::from(0u32)),
        ("int64", data_type::int64(), FillValue::from(-1i64)),
        ("uint64", data_type::uint64(), FillValue::from(0u64)),
        (
            "float16",
            data_type::float16(),
            FillValue::from(0x7E00u16.to_ne_bytes()),
        ),
        ("float32", data_type::float32(), FillValue::from(f32::NAN)),
        ("float64", data_type::float64(), FillValue::from(f64::NAN)),
    ];

    for (name, dt, fv) in dtype_cases {
        let path = format!("/dt_{name}");
        let shape = vec![12u64, 16u64];
        let codec = Arc::new(LpcodecCodec::default());
        let array = ArrayBuilder::new(shape.clone(), shape.clone(), dt, fv.clone())
            .array_to_bytes_codec(codec)
            .build(store.clone(), &path)
            .expect("build array");
        array.store_metadata().expect("store metadata");

        let raw = make_raw_data(name, &shape, fv.as_ne_bytes());
        array
            .store_chunk(&[0, 0], zarrs::array::ArrayBytes::from(raw.clone()))
            .expect("store chunk");

        let raw_file = format!("dt_{name}.bin");
        fs::write(expected_dir.join(&raw_file), &raw).expect("write expected bin");
        specs.push(InteropArraySpec {
            path,
            dtype: name.to_string(),
            shape,
            raw_file,
            subset_starts: None,
            subset_ends: None,
            subset_raw_file: None,
            abs_tol: None,
            rel_tol: None,
        });
    }

    // 2. Multi-subchunk 3D cube for cross-language partial decoding + explicit subchunk_shape & dim_order.
    {
        let path = "/cube_partial".to_string();
        let shape = vec![32u64, 64u64, 64u64];
        let cfg = LpcodecCodecConfiguration {
            effort: LpcodecEffortConfig::Fast,
            tolerance: LpcodecToleranceConfig::Lossless,
            nodata_mode: LpcodecNodataMode::FillValue,
            subchunk_target_elems: 4096,
            subchunk_shape: Some(vec![8, 16, 16]),
            dim_order: Some(vec![2, 1, 0]),
            ..Default::default()
        };
        let codec = Arc::new(LpcodecCodec::new_with_configuration(&cfg).unwrap());
        let fv = FillValue::from(-9999i16);
        let array = ArrayBuilder::new(shape.clone(), shape.clone(), data_type::int16(), fv)
            .array_to_bytes_codec(codec)
            .build(store.clone(), &path)
            .unwrap();
        array.store_metadata().unwrap();

        let mut raw = Vec::with_capacity(32 * 64 * 64 * 2);
        for z in 0..32i32 {
            for y in 0..64i32 {
                for x in 0..64i32 {
                    let v: i16 = if x < 3 && y < 3 {
                        -9999i16
                    } else {
                        let h = ((z * 131 + y * 37 + x * 17) ^ (z * y * 7)) & 31;
                        (z * 40 + y * 10 + x * 3 + h) as i16
                    };
                    raw.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        array
            .store_chunk(&[0, 0, 0], zarrs::array::ArrayBytes::from(raw.clone()))
            .unwrap();

        let raw_file = "cube_partial.bin".to_string();
        fs::write(expected_dir.join(&raw_file), &raw).unwrap();
        specs.push(InteropArraySpec {
            path,
            dtype: "int16".to_string(),
            shape,
            raw_file,
            subset_starts: Some(vec![10, 20, 36]),
            subset_ends: Some(vec![12, 24, 40]),
            subset_raw_file: None,
            abs_tol: None,
            rel_tol: None,
        });
    }

    // 3. Bounded-error tolerance modes (`absolute`, `noise_sigma`, `relative_keepbits`, `relative_max_error`, `relative_db`).
    let tol_cases: Vec<(&str, LpcodecToleranceConfig, Option<f64>, Option<f64>)> = vec![
        (
            "tol_abs",
            LpcodecToleranceConfig::Absolute { max_error: 0.005 },
            Some(0.005),
            None,
        ),
        (
            "tol_sigma",
            LpcodecToleranceConfig::NoiseSigma {
                noise_sigma: 0.01,
                factor: 0.5,
            },
            Some(0.005),
            None,
        ),
        (
            "tol_keepbits",
            LpcodecToleranceConfig::RelativeKeepbits { keepbits: 10 },
            None,
            Some(1.0 / ((1u64 << 11) as f64 + 1.0)),
        ),
        (
            "tol_rel_max",
            LpcodecToleranceConfig::RelativeMaxError {
                max_rel_error: 1e-3,
            },
            None,
            Some(1e-3),
        ),
        (
            "tol_rel_db",
            LpcodecToleranceConfig::RelativeDb { max_error_db: 0.5 },
            None,
            Some(10.0f64.powf(0.5 / 10.0) - 1.0),
        ),
    ];

    for (name, tol_cfg, abs_tol, rel_tol) in tol_cases {
        let path = format!("/{name}");
        let shape = vec![16u64, 32u64];
        let cfg = LpcodecCodecConfiguration {
            effort: LpcodecEffortConfig::Best,
            tolerance: tol_cfg,
            nodata_mode: LpcodecNodataMode::NanOnly,
            subchunk_target_elems: 16_384,
            subchunk_shape: None,
            dim_order: None,
            ..Default::default()
        };
        let codec = Arc::new(LpcodecCodec::new_with_configuration(&cfg).unwrap());
        let fv = FillValue::from(f32::NAN);
        let array = ArrayBuilder::new(shape.clone(), shape.clone(), data_type::float32(), fv.clone())
            .array_to_bytes_codec(codec)
            .build(store.clone(), &path)
            .unwrap();
        array.store_metadata().unwrap();

        let raw = make_raw_data("float32", &shape, fv.as_ne_bytes());
        array
            .store_chunk(&[0, 0], zarrs::array::ArrayBytes::from(raw.clone()))
            .unwrap();
        let raw_file = format!("{name}.bin");
        fs::write(expected_dir.join(&raw_file), &raw).unwrap();
        specs.push(InteropArraySpec {
            path,
            dtype: "float32".to_string(),
            shape,
            raw_file,
            subset_starts: None,
            subset_ends: None,
            subset_raw_file: None,
            abs_tol,
            rel_tol,
        });
    }

    // 4. Complex arrays (`complex64` & `complex128`) with multi-subchunk partial decoding.
    for (cname, dt, bw_comp, fv) in [
        (
            "complex64",
            data_type::complex64(),
            4usize,
            FillValue::from([f32::NAN.to_ne_bytes(), f32::NAN.to_ne_bytes()].concat()),
        ),
        (
            "complex128",
            data_type::complex128(),
            8usize,
            FillValue::from([f64::NAN.to_ne_bytes(), f64::NAN.to_ne_bytes()].concat()),
        ),
    ] {
        let path = format!("/cplx_{cname}");
        let shape = vec![16u64, 24u64];
        let cfg = LpcodecCodecConfiguration {
            effort: LpcodecEffortConfig::Default,
            tolerance: LpcodecToleranceConfig::Lossless,
            nodata_mode: LpcodecNodataMode::FillValue,
            subchunk_target_elems: 64,
            subchunk_shape: Some(vec![8, 12]),
            dim_order: Some(vec![1, 0]),
            ..Default::default()
        };
        let codec = Arc::new(LpcodecCodec::new_with_configuration(&cfg).unwrap());
        let array = ArrayBuilder::new(shape.clone(), shape.clone(), dt, fv.clone())
            .array_to_bytes_codec(codec)
            .build(store.clone(), &path)
            .unwrap();
        array.store_metadata().unwrap();

        let n = (shape[0] * shape[1]) as usize;
        let mut raw = Vec::with_capacity(n * 2 * bw_comp);
        for i in 0..n {
            if i % 17 == 0 {
                raw.extend_from_slice(fv.as_ne_bytes());
            } else if bw_comp == 4 {
                let re = ((i as f32) * 0.125).cos() * 10.0;
                let im = ((i as f32) * 0.125).sin() * 10.0;
                raw.extend_from_slice(&re.to_le_bytes());
                raw.extend_from_slice(&im.to_le_bytes());
            } else {
                let re = ((i as f64) * 0.125).cos() * 100.0;
                let im = ((i as f64) * 0.125).sin() * 100.0;
                raw.extend_from_slice(&re.to_le_bytes());
                raw.extend_from_slice(&im.to_le_bytes());
            }
        }
        array
            .store_chunk(&[0, 0], zarrs::array::ArrayBytes::from(raw.clone()))
            .unwrap();

        let raw_file = format!("cplx_{cname}.bin");
        fs::write(expected_dir.join(&raw_file), &raw).unwrap();
        specs.push(InteropArraySpec {
            path,
            dtype: cname.to_string(),
            shape,
            raw_file,
            subset_starts: Some(vec![4, 6]),
            subset_ends: Some(vec![12, 18]),
            subset_raw_file: None,
            abs_tol: None,
            rel_tol: None,
        });
    }

    let manifest_json = serde_json::to_string_pretty(&specs).unwrap();
    fs::write(expected_dir.join("manifest.json"), manifest_json).unwrap();
}

fn check_bytes(
    label: &str,
    dtype: &str,
    expected: &[u8],
    got: &[u8],
    abs_tol: Option<f64>,
    rel_tol: Option<f64>,
) {
    assert_eq!(expected.len(), got.len(), "{label}: byte length mismatch");
    if abs_tol.is_none() && rel_tol.is_none() {
        assert_eq!(expected, got, "{label}: exact byte mismatch");
        return;
    }
    assert_eq!(dtype, "float32", "{label}: tolerance check expects float32");
    for (idx, (&ea, &ga)) in expected
        .as_chunks::<4>()
        .0
        .iter()
        .zip(got.as_chunks::<4>().0.iter())
        .enumerate()
    {
        let a = f32::from_le_bytes(ea);
        let b = f32::from_le_bytes(ga);
        if a.is_nan() {
            assert!(b.is_nan(), "{label}[{idx}]: NaN not preserved");
        } else {
            let err = (a as f64 - b as f64).abs();
            if let Some(at) = abs_tol {
                assert!(
                    err <= at + 1e-6,
                    "{label}[{idx}]: abs err {err} > {at} (a={a}, b={b})"
                );
            }
            if let Some(rt) = rel_tol {
                let lim = rt * (a as f64).abs();
                assert!(
                    err <= lim + 1e-6,
                    "{label}[{idx}]: rel err {err} > {lim} (a={a}, b={b})"
                );
            }
        }
    }
}

fn run_verify(store_dir: &Path, expected_dir: &Path) {
    let store = Arc::new(FilesystemStore::new(store_dir).expect("open FilesystemStore"));
    let manifest_text =
        fs::read_to_string(expected_dir.join("manifest.json")).expect("read manifest.json");
    let specs: Vec<InteropArraySpec> =
        serde_json::from_str(&manifest_text).expect("parse manifest.json");

    for spec in specs {
        let array = Array::open(store.clone(), &spec.path)
            .unwrap_or_else(|e| panic!("zarrs failed to open {}: {e}", spec.path));
        assert_eq!(
            array.shape(),
            spec.shape.as_slice(),
            "shape mismatch for {}",
            spec.path
        );

        let full_subset = ArraySubset::new_with_shape(spec.shape.clone());
        let got_full = array
            .retrieve_array_subset::<zarrs::array::ArrayBytes<'_>>(&full_subset)
            .unwrap_or_else(|e| panic!("zarrs failed to retrieve {}: {e}", spec.path))
            .into_fixed()
            .unwrap();
        let expected_full = fs::read(expected_dir.join(&spec.raw_file)).unwrap();
        check_bytes(
            &spec.path,
            &spec.dtype,
            &expected_full,
            got_full.as_ref(),
            spec.abs_tol,
            spec.rel_tol,
        );

        if let (Some(starts), Some(ends), Some(sub_file)) = (
            spec.subset_starts.as_ref(),
            spec.subset_ends.as_ref(),
            spec.subset_raw_file.as_ref(),
        ) {
            let ranges: Vec<std::ops::Range<u64>> = starts
                .iter()
                .zip(ends.iter())
                .map(|(&s, &e)| s..e)
                .collect();
            let subset = ArraySubset::new_with_ranges(&ranges);
            let got_sub = array
                .retrieve_array_subset::<zarrs::array::ArrayBytes<'_>>(&subset)
                .unwrap_or_else(|e| panic!("zarrs partial retrieve {} failed: {e}", spec.path))
                .into_fixed()
                .unwrap();
            let expected_sub = fs::read(expected_dir.join(sub_file)).unwrap();
            check_bytes(
                &format!("{}[subset]", spec.path),
                &spec.dtype,
                &expected_sub,
                got_sub.as_ref(),
                spec.abs_tol,
                spec.rel_tol,
            );
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        eprintln!("Usage: {} <write|verify> <store_dir> <expected_dir>", args[0]);
        std::process::exit(2);
    }
    let store_dir = Path::new(&args[2]);
    let expected_dir = Path::new(&args[3]);
    match args[1].as_str() {
        "write" => run_write(store_dir, expected_dir),
        "verify" => run_verify(store_dir, expected_dir),
        other => {
            eprintln!("Unknown command: {other}");
            std::process::exit(2);
        }
    }
}
