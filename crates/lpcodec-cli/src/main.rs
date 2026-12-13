#![forbid(unsafe_code)]

mod npy;

use lpcodec::{
    ChunkDirectory, DecodeOutputSpec, DimPlan, DitherMode, Dtype, Effort, EncodeConfig,
    NodataValue, OrderStrategy, RoundingMode, Tolerance, decode_array_as_with_threads,
    decode_array_with_threads, encode_array, encode_array_heteroscedastic,
    encode_array_noise_sigma_map, gather_box_partial_decode_as_with_threads,
    gather_box_partial_decode_with_threads, parse_chunk_directory, parse_chunk_directory_prefix,
    plan_box_partial_decode,
};
use npy::{NPY_MAGIC, parse_npy_bytes, write_npy};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

/// Default decoded-element limit (`1 Gi` elements = up to 8 GiB for 64-bit dtypes),
/// overridable via `--max-elements`.
const DEFAULT_MAX_ELEMENTS: usize = 1usize << 30;
const INITIAL_PREFIX_BYTES: usize = 16_384;
const MAX_PREFIX_BYTES: usize = 64 * 1024 * 1024;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn print_main_help() {
    println!(
        "\
lpcodec {ver} — Formally verified LPCodec1 multi-dimensional array chunk CLI

USAGE:
    lpcodec <COMMAND> [OPTIONS]

COMMANDS:
    encode    Encode a NumPy (.npy) or raw little-endian array into an LPCodec1 chunk
    decode    Decode an LPCodec1 chunk (or --box subset) to .npy or raw little-endian bytes
    inspect   Inspect an LPCodec1 chunk header & sub-chunk directory without decoding payload
    verify    Verify canonical LPCodec1 framing & integrity (optionally against --expected)

GLOBAL OPTIONS:
    -h, --help       Print help (use `lpcodec <COMMAND> --help` for command options)
    -V, --version    Print version",
        ver = env!("CARGO_PKG_VERSION")
    );
}

fn print_encode_help() {
    println!(
        "\
Usage: lpcodec encode <INPUT> -o <OUTPUT> [OPTIONS]

Arguments:
  <INPUT>                        Input .npy or raw binary path ('-' for stdin)

Options:
  -o, --output <PATH>            Output LPCodec1 file path ('-' for stdout)
      --format <auto|npy|raw>    Input format [default: auto]
      --dtype <DTYPE>            Element dtype for raw input (i8,u8,i16,u16,i32,u32,i64,u64,f16,bf16,f32,f64)
      --shape <D0,D1,...>        Comma-separated shape for raw input (e.g. 32,64,64; use 'scalar' for 0D)
      --effort <fast|default|best>
                                 Axis-ordering effort preset [default: default]
      --nodata <VALUE>           Missing-data sentinel ('nan', integer/float, or 'bits:0x...' raw bits)
      --lossless                 Bit-exact lossless mode [default]
      --lossless-unsigned-zero   Lossless mode canonicalizing -0.0 -> +0.0 on floats
      --abs-error <ERR>          Uniform absolute max error |x_hat - x| <= ERR
      --rel-keepbits <BITS>      Relative error keeping BITS IEEE mantissa bits
      --rel-keepbits-unsigned-zero <BITS>
                                 Relative mantissa bits canonicalizing -0.0 -> +0.0
      --rel-error <REL>          Multiplicative relative max error |x_hat - x| <= REL * |x|
      --rel-db <DB>              Multiplicative relative bound in decibels
      --cf-error <ERR,SCALE>     CF physical max error and scale_factor (x = q * SCALE + OFFSET)
      --scale-offset-error <ERR,SCALE>
                                 Zarr scale_offset max error and scale (q = (x - OFFSET) * SCALE)
      --noise-sigma <SIGMA[,K]>  Noise-floor calibrated step = K * SIGMA (default K = 1.0)
      --max-error-map <PATH>     Per-element max_error array (.npy or raw f64) for heteroscedastic encoding
      --noise-sigma-map <PATH[,K]>
                                 Per-element sigma array (.npy or raw f64) and optional step_over_sigma K [default K=1.0]
      --dither <MODE>            Dither mode: none | auto | auto-rel | seed:<HEX128> | seed-rel:<HEX128>
      --preserve-signed-zero <true|false>
                                 Override -0.0 preservation in float --abs-error
      --no-preserve-zero         Allow dithering exact zero in float --abs-error
      --exact-bits <HEX_OR_U64>  Extra scalar raw bit pattern preserved bit-exact in lossy modes
      --subchunk-elems <N>       Target elements per ND sub-chunk [default: 16384]
      --subchunk-shape <D0,...>  Explicit ND sub-chunk shape
      --dim-order <P0,P1,...>    Explicit axis permutation (0..ndim)
  -t, --threads <N>              Worker threads (0 = auto, 1 = single-threaded) [default: 0]
      --stats                    Print compression summary to stderr
      --json                     Print compression summary as JSON to stderr
  -h, --help                     Print help"
    );
}

fn print_decode_help() {
    println!(
        "\
Usage: lpcodec decode <INPUT> -o <OUTPUT> [OPTIONS]

Arguments:
  <INPUT>                        Input LPCodec1 chunk path ('-' for stdin)

Options:
  -o, --output <PATH>            Output file path ('-' for stdout)
      --format <auto|npy|raw>    Output format (auto selects npy for *.npy, raw otherwise) [default: auto]
      --out-dtype <DTYPE>        Decode directly into target dtype (i8,u8,i16,u16,i32,u32,i64,u64,f16,bf16,f32,f64)
      --rounding <MODE>          Rounding mode for --out-dtype: nearest-even | truncate | stochastic[:<HEX128>] [default: nearest-even]
      --saturate-overflow        Clamp finite overflow to +/-MAX_FINITE instead of +/-Inf (preserving stored +/-Inf)
      --nodata-to-nan            Map stored nodata sentinels to quiet NaN when --out-dtype is floating-point
      --complex                  Write trailing (..., 2) f32/f64 chunk as complex64/complex128 .npy
      --box <LO0:HI0,LO1:HI1..>  Decode only the half-open ND slice [LO..HI) via sub-chunk partial decode
      --max-elements <N>         Maximum allowed decoded elements [default: 1073741824]
  -t, --threads <N>              Worker threads (0 = auto, 1 = single-threaded) [default: 0]
  -h, --help                     Print help"
    );
}

fn print_inspect_help() {
    println!(
        "\
Usage: lpcodec inspect <INPUT> [OPTIONS]

Arguments:
  <INPUT>                        Input LPCodec1 chunk path ('-' for stdin)

Options:
      --json                     Emit machine-readable JSON metadata to stdout
      --max-elements <N>         Maximum allowed chunk elements [default: 1073741824]
  -h, --help                     Print help"
    );
}

fn print_verify_help() {
    println!(
        "\
Usage: lpcodec verify <INPUT> [OPTIONS]

Arguments:
  <INPUT>                        Input LPCodec1 chunk path ('-' for stdin)

Options:
      --expected <PATH>          Verify bit-exact equality against reference .npy or raw binary file
      --dtype <DTYPE>            Dtype override if --expected is raw/void2
      --max-elements <N>         Maximum allowed decoded elements [default: 1073741824]
  -t, --threads <N>              Worker threads (0 = auto, 1 = single-threaded) [default: 0]
  -q, --quiet                    Suppress success message
  -h, --help                     Print help"
    );
}

fn run(args: &[String]) -> Result<(), String> {
    let Some(cmd) = args.first().map(String::as_str) else {
        print_main_help();
        return Ok(());
    };
    match cmd {
        "-h" | "--help" | "help" => {
            print_main_help();
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!("lpcodec {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "encode" => cmd_encode(&args[1..]),
        "decode" => cmd_decode(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        other => Err(format!("unknown subcommand {other:?}; run `lpcodec --help`")),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IoFormat {
    Auto,
    Npy,
    Raw,
}

fn parse_io_format(s: &str) -> Result<IoFormat, String> {
    match s {
        "auto" => Ok(IoFormat::Auto),
        "npy" => Ok(IoFormat::Npy),
        "raw" => Ok(IoFormat::Raw),
        other => Err(format!("invalid --format {other:?}: expected auto, npy, or raw")),
    }
}

fn parse_dtype_arg(s: &str) -> Result<Dtype, String> {
    let lower = s.trim().to_ascii_lowercase();
    let short = match lower.as_str() {
        "i8" | "int8" => Some(Dtype::I8),
        "u8" | "uint8" => Some(Dtype::U8),
        "i16" | "int16" => Some(Dtype::I16),
        "u16" | "uint16" => Some(Dtype::U16),
        "i32" | "int32" => Some(Dtype::I32),
        "u32" | "uint32" => Some(Dtype::U32),
        "i64" | "int64" => Some(Dtype::I64),
        "u64" | "uint64" => Some(Dtype::U64),
        "f16" | "float16" => Some(Dtype::F16),
        "bf16" | "bfloat16" => Some(Dtype::BF16),
        "f32" | "float32" => Some(Dtype::F32),
        "f64" | "float64" => Some(Dtype::F64),
        _ => Dtype::from_numpy_name(s.trim()),
    };
    short.ok_or_else(|| {
        format!(
            "unsupported dtype {s:?}; expected one of i8, u8, i16, u16, i32, u32, i64, u64, f16, bf16, f32, f64"
        )
    })
}

fn parse_usize_list(s: &str, flag: &str) -> Result<Vec<usize>, String> {
    if s.eq_ignore_ascii_case("scalar") || s == "()" {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for part in s.split(',') {
        let t = part.trim();
        if t.is_empty() {
            return Err(format!("empty dimension entry in {flag} {s:?}"));
        }
        let v = t
            .parse::<usize>()
            .map_err(|e| format!("invalid integer {t:?} in {flag}: {e}"))?;
        out.push(v);
    }
    Ok(out)
}

fn parse_u64_hex_or_dec(s: &str, flag: &str) -> Result<u64, String> {
    let trimmed = s.trim();
    if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex integer in {flag}: {e}"))
    } else {
        trimmed
            .parse::<u64>()
            .map_err(|e| format!("invalid unsigned integer in {flag}: {e}"))
    }
}

fn parse_dither_arg(s: &str) -> Result<DitherMode, String> {
    if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("off") {
        return Ok(DitherMode::None);
    }
    if s.eq_ignore_ascii_case("auto") {
        return Ok(DitherMode::Auto);
    }
    if s.eq_ignore_ascii_case("auto-rel") || s.eq_ignore_ascii_case("auto_with_relative") {
        return Ok(DitherMode::AutoWithRelative);
    }
    if let Some(rest) = s.strip_prefix("seed:") {
        return Ok(DitherMode::Seeded(parse_key_128(rest)?));
    }
    if let Some(rest) = s.strip_prefix("seed-rel:") {
        return Ok(DitherMode::SeededWithRelative(parse_key_128(rest)?));
    }
    Err(format!(
        "invalid --dither {s:?}: expected none, auto, auto-rel, seed:<HEX128>, or seed-rel:<HEX128>"
    ))
}

fn parse_key_128(s: &str) -> Result<[u32; 4], String> {
    if s.contains(',') {
        let parts: Vec<&str> = s.split(',').collect();
        if parts.len() != 4 {
            return Err(format!("expected 4 comma-separated u32 words for dither seed, got {}", parts.len()));
        }
        let mut words = [0u32; 4];
        for (i, p) in parts.iter().enumerate() {
            let v = parse_u64_hex_or_dec(p, "--dither")?;
            words[i] = u32::try_from(v).map_err(|_| format!("dither word {p:?} exceeds u32::MAX"))?;
        }
        return Ok(words);
    }
    let hex = s.trim().strip_prefix("0x").or_else(|| s.trim().strip_prefix("0X")).unwrap_or(s.trim());
    let seed = u128::from_str_radix(hex, 16)
        .map_err(|e| format!("invalid 128-bit hex dither seed {s:?}: {e}"))?;
    Ok([
        seed as u32,
        (seed >> 32) as u32,
        (seed >> 64) as u32,
        (seed >> 96) as u32,
    ])
}

fn parse_nodata_arg(s: &str, dtype: Dtype) -> Result<NodataValue, String> {
    let t = s.trim();
    if t.eq_ignore_ascii_case("none") {
        return Ok(NodataValue::None);
    }
    if t.eq_ignore_ascii_case("nan") {
        if !dtype.is_float() {
            return Err(format!("--nodata nan requires a floating-point dtype, got {}", dtype.name()));
        }
        return Ok(NodataValue::FloatNaN);
    }
    if let Some(raw_str) = t.strip_prefix("bits:") {
        let raw = parse_u64_hex_or_dec(raw_str, "--nodata")?;
        if (raw & dtype.width_mask()) != raw {
            return Err(format!(
                "raw nodata bits 0x{raw:x} exceed {}-bit width of {}",
                dtype.bit_width(),
                dtype.name()
            ));
        }
        return Ok(NodataValue::Bits(raw));
    }
    if dtype.is_float() {
        let val = t
            .parse::<f64>()
            .map_err(|e| format!("invalid float --nodata {t:?}: {e}"))?;
        let nd = NodataValue::from_f64(dtype, val);
        if matches!(nd, NodataValue::None) {
            return Err(format!(
                "--nodata {t:?} is not exactly representable in {}",
                dtype.name()
            ));
        }
        Ok(nd)
    } else if dtype.is_unsigned_int() {
        let val = parse_u64_hex_or_dec(t, "--nodata")?;
        if (val & dtype.width_mask()) != val {
            return Err(format!("--nodata {t:?} out of range for {}", dtype.name()));
        }
        Ok(NodataValue::Bits(val))
    } else {
        let val = t
            .parse::<i64>()
            .map_err(|e| format!("invalid signed integer --nodata {t:?}: {e}"))?;
        let nd = NodataValue::from_int(dtype, val);
        if matches!(nd, NodataValue::None) {
            return Err(format!("--nodata {t:?} out of range for {}", dtype.name()));
        }
        Ok(nd)
    }
}

fn read_input_bytes(path: &str) -> Result<Vec<u8>, String> {
    if path == "-" {
        let mut buf = Vec::new();
        io::stdin()
            .read_to_end(&mut buf)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        Ok(buf)
    } else {
        fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))
    }
}

fn write_output_bytes(path: &str, bytes: &[u8]) -> Result<(), String> {
    if path == "-" {
        let stdout = io::stdout();
        let mut handle = BufWriter::new(stdout.lock());
        handle
            .write_all(bytes)
            .and_then(|()| handle.flush())
            .map_err(|e| format!("failed to write stdout: {e}"))
    } else {
        fs::write(path, bytes).map_err(|e| format!("failed to write {path}: {e}"))
    }
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn cmd_encode(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_encode_help();
        return Ok(());
    }

    let mut input_path: Option<&str> = None;
    let mut output_path: Option<&str> = None;
    let mut format = IoFormat::Auto;
    let mut dtype_arg: Option<Dtype> = None;
    let mut shape_arg: Option<Vec<usize>> = None;
    let mut effort = Effort::Default;
    let mut nodata_str: Option<&str> = None;
    let mut tolerance: Option<Tolerance> = None;
    let mut max_error_map_path: Option<&str> = None;
    let mut noise_sigma_map_spec: Option<(&str, f64)> = None;
    let mut dither = DitherMode::Auto;
    let mut preserve_signed_zero: Option<bool> = None;
    let mut preserve_zero_in_lossy = true;
    let mut exact_special_bits: Option<u64> = None;
    let mut subchunk_elems = 16_384usize;
    let mut subchunk_shape: Option<Vec<usize>> = None;
    let mut dim_order: Option<Vec<usize>> = None;
    let mut num_threads = 0usize;
    let mut print_stats = false;
    let mut print_json = false;

    let mut set_tol = |t: Tolerance| -> Result<(), String> {
        if tolerance.is_some() {
            return Err("at most one tolerance option may be specified".into());
        }
        tolerance = Some(t);
        Ok(())
    };

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-o" | "--output" => output_path = Some(next_val(args, &mut i, arg)?),
            "--format" => format = parse_io_format(next_val(args, &mut i, arg)?)?,
            "--dtype" => dtype_arg = Some(parse_dtype_arg(next_val(args, &mut i, arg)?)?),
            "--shape" => shape_arg = Some(parse_usize_list(next_val(args, &mut i, arg)?, arg)?),
            "--effort" => {
                effort = match next_val(args, &mut i, arg)? {
                    "fast" => Effort::Fast,
                    "default" => Effort::Default,
                    "best" => Effort::Best,
                    other => {
                        return Err(format!(
                            "invalid --effort {other:?}: expected fast, default, or best"
                        ));
                    }
                };
            }
            "--nodata" => nodata_str = Some(next_val(args, &mut i, arg)?),
            "--lossless" => set_tol(Tolerance::Lossless)?,
            "--lossless-unsigned-zero" => set_tol(Tolerance::LosslessUnsignedZero)?,
            "--abs-error" => {
                let v: f64 = next_val(args, &mut i, arg)?
                    .parse()
                    .map_err(|e| format!("invalid --abs-error: {e}"))?;
                if !v.is_finite() || v < 0.0 {
                    return Err("--abs-error must be finite and >= 0".into());
                }
                set_tol(Tolerance::Absolute { max_error: v })?;
            }
            "--rel-keepbits" => {
                let kb: u32 = next_val(args, &mut i, arg)?
                    .parse()
                    .map_err(|e| format!("invalid --rel-keepbits: {e}"))?;
                set_tol(Tolerance::Relative { keepbits: kb })?;
            }
            "--rel-keepbits-unsigned-zero" => {
                let kb: u32 = next_val(args, &mut i, arg)?
                    .parse()
                    .map_err(|e| format!("invalid --rel-keepbits-unsigned-zero: {e}"))?;
                set_tol(Tolerance::RelativeUnsignedZero { keepbits: kb })?;
            }
            "--rel-error" => {
                let v: f64 = next_val(args, &mut i, arg)?
                    .parse()
                    .map_err(|e| format!("invalid --rel-error: {e}"))?;
                if !v.is_finite() || v <= 0.0 {
                    return Err("--rel-error must be finite and > 0".into());
                }
                set_tol(Tolerance::relative_max_error(v))?;
            }
            "--rel-db" => {
                let v: f64 = next_val(args, &mut i, arg)?
                    .parse()
                    .map_err(|e| format!("invalid --rel-db: {e}"))?;
                if !v.is_finite() || v <= 0.0 {
                    return Err("--rel-db must be finite and > 0".into());
                }
                set_tol(Tolerance::relative_db(v))?;
            }
            "--cf-error" => {
                let raw = next_val(args, &mut i, arg)?;
                let (err_s, scale_s) = raw
                    .split_once(',')
                    .ok_or_else(|| "expected --cf-error <PHYS_MAX_ERROR>,<SCALE_FACTOR>".to_string())?;
                let phys: f64 = err_s
                    .trim()
                    .parse()
                    .map_err(|e| format!("invalid CF physical error: {e}"))?;
                let scale: f64 = scale_s
                    .trim()
                    .parse()
                    .map_err(|e| format!("invalid CF scale_factor: {e}"))?;
                if !phys.is_finite() || phys < 0.0 || !scale.is_finite() || scale == 0.0 {
                    return Err("--cf-error requires finite phys_error >= 0 and non-zero finite scale_factor".into());
                }
                set_tol(Tolerance::from_cf_physical_error(phys, scale))?;
            }
            "--scale-offset-error" => {
                let raw = next_val(args, &mut i, arg)?;
                let (err_s, scale_s) = raw
                    .split_once(',')
                    .ok_or_else(|| "expected --scale-offset-error <PHYS_MAX_ERROR>,<SCALE>".to_string())?;
                let phys: f64 = err_s
                    .trim()
                    .parse()
                    .map_err(|e| format!("invalid Zarr scale_offset physical error: {e}"))?;
                let scale: f64 = scale_s
                    .trim()
                    .parse()
                    .map_err(|e| format!("invalid Zarr scale_offset scale: {e}"))?;
                if !phys.is_finite() || phys < 0.0 || !scale.is_finite() || scale == 0.0 {
                    return Err(
                        "--scale-offset-error requires finite phys_error >= 0 and non-zero finite scale".into(),
                    );
                }
                set_tol(Tolerance::from_scale_offset_error(phys, scale))?;
            }
            "--noise-sigma" => {
                let raw = next_val(args, &mut i, arg)?;
                let (sigma_s, factor_s) = raw.split_once(',').unwrap_or((raw, "1.0"));
                let sigma: f64 = sigma_s
                    .trim()
                    .parse()
                    .map_err(|e| format!("invalid noise_sigma: {e}"))?;
                let factor: f64 = factor_s
                    .trim()
                    .parse()
                    .map_err(|e| format!("invalid noise_sigma factor: {e}"))?;
                if !sigma.is_finite() || sigma < 0.0 || !factor.is_finite() || factor < 0.0 {
                    return Err("--noise-sigma requires finite non-negative sigma and factor".into());
                }
                set_tol(Tolerance::from_noise_sigma(sigma, factor))?;
            }
            "--max-error-map" => {
                if max_error_map_path.is_some() || noise_sigma_map_spec.is_some() {
                    return Err("specify at most one of --max-error-map or --noise-sigma-map".into());
                }
                max_error_map_path = Some(next_val(args, &mut i, arg)?);
            }
            "--noise-sigma-map" => {
                if max_error_map_path.is_some() || noise_sigma_map_spec.is_some() {
                    return Err("specify at most one of --max-error-map or --noise-sigma-map".into());
                }
                let raw = next_val(args, &mut i, arg)?;
                let (path_s, factor_s) = match raw.rsplit_once(',') {
                    Some((p, f)) if !p.is_empty() && f.trim().parse::<f64>().is_ok() => (p, f),
                    _ => (raw, "1.0"),
                };
                let k: f64 = factor_s
                    .trim()
                    .parse()
                    .map_err(|e| format!("invalid step_over_sigma in --noise-sigma-map: {e}"))?;
                if !k.is_finite() || k < 0.0 {
                    return Err("--noise-sigma-map step_over_sigma must be finite and >= 0".into());
                }
                noise_sigma_map_spec = Some((path_s, k));
            }
            "--dither" => dither = parse_dither_arg(next_val(args, &mut i, arg)?)?,
            "--preserve-signed-zero" => {
                let v = match next_val(args, &mut i, arg)? {
                    "true" | "1" | "yes" => true,
                    "false" | "0" | "no" => false,
                    other => {
                        return Err(format!(
                            "invalid --preserve-signed-zero {other:?}: expected true or false"
                        ));
                    }
                };
                preserve_signed_zero = Some(v);
            }
            "--no-preserve-zero" => preserve_zero_in_lossy = false,
            "--exact-bits" => {
                exact_special_bits = Some(parse_u64_hex_or_dec(next_val(args, &mut i, arg)?, arg)?);
            }
            "--subchunk-elems" => {
                subchunk_elems = next_val(args, &mut i, arg)?
                    .parse()
                    .map_err(|e| format!("invalid --subchunk-elems: {e}"))?;
                if subchunk_elems == 0 {
                    return Err("--subchunk-elems must be >= 1".into());
                }
            }
            "--subchunk-shape" => {
                subchunk_shape = Some(parse_usize_list(next_val(args, &mut i, arg)?, arg)?);
            }
            "--dim-order" => {
                dim_order = Some(parse_usize_list(next_val(args, &mut i, arg)?, arg)?);
            }
            "-t" | "--threads" => {
                num_threads = next_val(args, &mut i, arg)?
                    .parse()
                    .map_err(|e| format!("invalid --threads: {e}"))?;
            }
            "--stats" => print_stats = true,
            "--json" => print_json = true,
            _ if arg.starts_with('-') && arg != "-" => {
                return Err(format!("unknown option {arg:?}; run `lpcodec encode --help`"));
            }
            _ => {
                if input_path.is_some() {
                    return Err(format!("unexpected extra positional argument {arg:?}"));
                }
                input_path = Some(arg);
            }
        }
        i += 1;
    }

    let in_path = input_path.ok_or_else(|| "missing <INPUT>; run `lpcodec encode --help`".to_string())?;
    let out_path =
        output_path.ok_or_else(|| "missing `-o <OUTPUT>`; run `lpcodec encode --help`".to_string())?;

    let raw_file = read_input_bytes(in_path)?;
    let use_npy = match format {
        IoFormat::Npy => true,
        IoFormat::Raw => false,
        IoFormat::Auto => {
            shape_arg.is_none()
                && (in_path.ends_with(".npy") || raw_file.starts_with(NPY_MAGIC))
        }
    };

    let (dtype, shape, payload, input_is_complex) = if use_npy {
        let parsed = parse_npy_bytes(&raw_file, dtype_arg)?;
        (parsed.dtype, parsed.lp_shape, parsed.data, parsed.is_complex)
    } else {
        let dt = dtype_arg.ok_or_else(|| {
            "raw input requires `--dtype <DTYPE>` (or pass a `.npy` file)".to_string()
        })?;
        let bw = dt.byte_width();
        if raw_file.len() % bw != 0 {
            return Err(format!(
                "raw input length ({} bytes) is not a multiple of {} ({bw} bytes)",
                raw_file.len(),
                dt.name()
            ));
        }
        let sh = match shape_arg {
            Some(s) => s,
            None => vec![raw_file.len() / bw],
        };
        (dt, sh, raw_file, false)
    };

    if (max_error_map_path.is_some() || noise_sigma_map_spec.is_some()) && tolerance.is_some() {
        return Err(
            "cannot combine scalar tolerance flags with --max-error-map or --noise-sigma-map".into(),
        );
    }
    let mut cfg = EncodeConfig::with_effort(effort);
    cfg.tolerance = tolerance.unwrap_or(Tolerance::Lossless);
    cfg.dither = dither;
    cfg.preserve_signed_zero = preserve_signed_zero;
    cfg.preserve_zero_in_lossy = preserve_zero_in_lossy;
    cfg.exact_special_bits = exact_special_bits;
    cfg.subchunk_target_elems = subchunk_elems;
    cfg.subchunk_shape = subchunk_shape;
    cfg.num_threads = num_threads;
    if let Some(nd_s) = nodata_str {
        cfg.nodata = parse_nodata_arg(nd_s, dtype)?;
    }
    if let Some(perm) = dim_order {
        let plan = DimPlan::from_perm(perm).map_err(|e| e.to_string())?;
        cfg.order_strategy = OrderStrategy::Fixed(plan);
    }

    let t0 = Instant::now();
    let (encoded, stats) = if let Some(mpath) = max_error_map_path {
        let (map_f64, map_shape) =
            load_f64_map_file(mpath, &shape, input_is_complex, "--max-error-map")?;
        encode_array_heteroscedastic(&payload, dtype, &shape, &cfg, &map_f64, &map_shape)
            .map_err(|e| e.to_string())?
    } else if let Some((spath, step_over_sigma)) = noise_sigma_map_spec {
        let (sig_f64, sig_shape) =
            load_f64_map_file(spath, &shape, input_is_complex, "--noise-sigma-map")?;
        encode_array_noise_sigma_map(
            &payload,
            dtype,
            &shape,
            &cfg,
            &sig_f64,
            &sig_shape,
            step_over_sigma,
        )
        .map_err(|e| e.to_string())?
    } else {
        encode_array(&payload, dtype, &shape, &cfg).map_err(|e| e.to_string())?
    };
    let elapsed_s = t0.elapsed().as_secs_f64();

    write_output_bytes(out_path, &encoded)?;

    let raw_bytes = payload.len();
    let comp_bytes = encoded.len();
    let ratio = if comp_bytes > 0 {
        raw_bytes as f64 / comp_bytes as f64
    } else {
        0.0
    };
    let mbps = if elapsed_s > 0.0 {
        (raw_bytes as f64 / 1e6) / elapsed_s
    } else {
        0.0
    };

    if print_json {
        eprintln!(
            "{{\"dtype\":\"{}\",\"complex\":{},\"shape\":{},\"raw_bytes\":{},\"encoded_bytes\":{},\"ratio\":{:.6},\"encode_mbps\":{:.3},\"plan\":\"{}\",\"subchunk_shape\":{},\"num_subchunks\":{},\"modes\":{{\"all_nodata\":{},\"constant\":{},\"raw\":{},\"lp\":{}}}}}",
            dtype.name(),
            input_is_complex,
            fmt_usize_json_array(&shape),
            raw_bytes,
            comp_bytes,
            ratio,
            mbps,
            stats.chosen_plan.label(),
            fmt_usize_json_array(&stats.subchunk_shape),
            stats.num_subchunks,
            stats.mode_all_nodata,
            stats.mode_constant,
            stats.mode_raw,
            stats.mode_lp,
        );
    } else if print_stats {
        eprintln!(
            "encoded {} {:?} ({} B -> {} B, {:.2}x, {:.1} MB/s) | plan={} sc={:?} tiles={} (lp={}, const={}, nodata={}, raw={})",
            dtype.name(),
            shape,
            raw_bytes,
            comp_bytes,
            ratio,
            mbps,
            stats.chosen_plan.label(),
            stats.subchunk_shape,
            stats.num_subchunks,
            stats.mode_lp,
            stats.mode_constant,
            stats.mode_all_nodata,
            stats.mode_raw,
        );
    }

    Ok(())
}

fn parse_box_spec(s: &str, chunk_shape: &[usize]) -> Result<(Vec<usize>, Vec<usize>), String> {
    if chunk_shape.is_empty() {
        if s.trim().is_empty() || s == "scalar" || s == "()" {
            return Ok((Vec::new(), Vec::new()));
        }
        return Err("cannot slice a 0D scalar chunk with non-empty --box".into());
    }
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != chunk_shape.len() {
        return Err(format!(
            "--box has {} axis ranges, expected {} for chunk shape {chunk_shape:?}",
            parts.len(),
            chunk_shape.len()
        ));
    }
    let mut starts = Vec::with_capacity(chunk_shape.len());
    let mut lens = Vec::with_capacity(chunk_shape.len());
    for (ax, part) in parts.iter().enumerate() {
        let dim = chunk_shape[ax];
        let (lo_s, hi_s) = part.trim().split_once(':').ok_or_else(|| {
            format!("invalid --box range {part:?} on axis {ax}: expected START:END")
        })?;
        let lo = if lo_s.trim().is_empty() {
            0usize
        } else {
            lo_s.trim()
                .parse::<usize>()
                .map_err(|e| format!("invalid --box start {lo_s:?} on axis {ax}: {e}"))?
        };
        let hi = if hi_s.trim().is_empty() {
            dim
        } else {
            hi_s.trim()
                .parse::<usize>()
                .map_err(|e| format!("invalid --box end {hi_s:?} on axis {ax}: {e}"))?
        };
        if lo > hi || hi > dim {
            return Err(format!(
                "--box range {lo}:{hi} out of bounds on axis {ax} (size {dim})"
            ));
        }
        starts.push(lo);
        lens.push(hi - lo);
    }
    Ok((starts, lens))
}

fn read_prefix_directory_from_file(
    file: &mut File,
    file_len: u64,
    max_elements: usize,
) -> Result<ChunkDirectory, String> {
    let mut window = INITIAL_PREFIX_BYTES.min(usize::try_from(file_len).unwrap_or(usize::MAX));
    loop {
        file.seek(SeekFrom::Start(0))
            .map_err(|e| format!("seek failed: {e}"))?;
        let mut buf = vec![0u8; window];
        file.read_exact(&mut buf)
            .map_err(|e| format!("read header prefix failed: {e}"))?;
        match parse_chunk_directory_prefix(&buf, max_elements) {
            Ok(dir) => return Ok(dir),
            Err(lpcodec::LpcodecError::TruncatedInput) => {
                let full_usize = usize::try_from(file_len).unwrap_or(MAX_PREFIX_BYTES);
                if window >= full_usize || window >= MAX_PREFIX_BYTES {
                    return Err("truncated LPCodec1 header/directory".into());
                }
                window = window.saturating_mul(4).min(full_usize).min(MAX_PREFIX_BYTES);
            }
            Err(other) => return Err(other.to_string()),
        }
    }
}

fn fresh_stochastic_seed() -> [u32; 4] {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NONCE: AtomicU64 = AtomicU64::new(1);
    let n = NONCE.fetch_add(1, Ordering::Relaxed);
    let mut h0 = RandomState::new().build_hasher();
    h0.write_u64(0x9E37_79B9_7F4A_7C15 ^ n);
    let mut h1 = RandomState::new().build_hasher();
    h1.write_u64(0x517C_C1B7_2722_0A95 ^ n.rotate_left(32));
    let w0 = h0.finish();
    let w1 = h1.finish();
    [w0 as u32, (w0 >> 32) as u32, w1 as u32, (w1 >> 32) as u32]
}

fn parse_rounding_arg(s: &str) -> Result<RoundingMode, String> {
    let trimmed = s.trim();
    if trimmed.eq_ignore_ascii_case("nearest-even") || trimmed.eq_ignore_ascii_case("nearest_even")
    {
        return Ok(RoundingMode::NearestEven);
    }
    if trimmed.eq_ignore_ascii_case("truncate") || trimmed.eq_ignore_ascii_case("trunc") {
        return Ok(RoundingMode::Truncate);
    }
    if trimmed.eq_ignore_ascii_case("stochastic") {
        return Ok(RoundingMode::Stochastic {
            seed: fresh_stochastic_seed(),
        });
    }
    if let Some(rest) = trimmed
        .strip_prefix("stochastic:")
        .or_else(|| trimmed.strip_prefix("STOCHASTIC:"))
    {
        return Ok(RoundingMode::Stochastic {
            seed: parse_key_128(rest)?,
        });
    }
    Err(format!(
        "invalid --rounding {s:?}: expected nearest-even, truncate, or stochastic[:<HEX128>]"
    ))
}

fn cmd_decode(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_decode_help();
        return Ok(());
    }

    let mut input_path: Option<&str> = None;
    let mut output_path: Option<&str> = None;
    let mut format = IoFormat::Auto;
    let mut out_dtype_arg: Option<Dtype> = None;
    let mut rounding = RoundingMode::NearestEven;
    let mut saturate_overflow = false;
    let mut nodata_to_nan = false;
    let mut as_complex = false;
    let mut box_spec: Option<&str> = None;
    let mut max_elements = DEFAULT_MAX_ELEMENTS;
    let mut num_threads = 0usize;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-o" | "--output" => output_path = Some(next_val(args, &mut i, arg)?),
            "--format" => format = parse_io_format(next_val(args, &mut i, arg)?)?,
            "--out-dtype" => out_dtype_arg = Some(parse_dtype_arg(next_val(args, &mut i, arg)?)?),
            "--rounding" => rounding = parse_rounding_arg(next_val(args, &mut i, arg)?)?,
            "--saturate-overflow" => saturate_overflow = true,
            "--nodata-to-nan" => nodata_to_nan = true,
            "--complex" => as_complex = true,
            "--box" => box_spec = Some(next_val(args, &mut i, arg)?),
            "--max-elements" => {
                max_elements = next_val(args, &mut i, arg)?
                    .parse()
                    .map_err(|e| format!("invalid --max-elements: {e}"))?;
            }
            "-t" | "--threads" => {
                num_threads = next_val(args, &mut i, arg)?
                    .parse()
                    .map_err(|e| format!("invalid --threads: {e}"))?;
            }
            _ if arg.starts_with('-') && arg != "-" => {
                return Err(format!("unknown option {arg:?}; run `lpcodec decode --help`"));
            }
            _ => {
                if input_path.is_some() {
                    return Err(format!("unexpected extra positional argument {arg:?}"));
                }
                input_path = Some(arg);
            }
        }
        i += 1;
    }

    let in_path = input_path.ok_or_else(|| "missing <INPUT>; run `lpcodec decode --help`".to_string())?;
    let out_path =
        output_path.ok_or_else(|| "missing `-o <OUTPUT>`; run `lpcodec decode --help`".to_string())?;

    let use_decode_as = out_dtype_arg.is_some()
        || rounding != RoundingMode::NearestEven
        || saturate_overflow
        || nodata_to_nan;

    let (dtype, out_shape, raw_data) = if let Some(bspec) = box_spec {
        if in_path != "-" && Path::new(in_path).is_file() {
            let mut file =
                File::open(in_path).map_err(|e| format!("failed to open {in_path}: {e}"))?;
            let file_len = file
                .metadata()
                .map_err(|e| format!("failed to stat {in_path}: {e}"))?
                .len();
            let dir = read_prefix_directory_from_file(&mut file, file_len, max_elements)?;
            let target_dt = out_dtype_arg.unwrap_or(dir.dtype());
            let (box_start, box_shape) = parse_box_spec(bspec, dir.shape())?;
            let plan = plan_box_partial_decode(&dir, &box_start, &box_shape)
                .map_err(|e| e.to_string())?;
            let mut tile_bufs: Vec<Vec<u8>> = Vec::with_capacity(plan.tile_byte_ranges().len());
            for &(offset, maybe_len) in plan.tile_byte_ranges() {
                if offset > file_len {
                    return Err("truncated LPCodec1 file: tile offset past EOF".into());
                }
                let read_len_u64 = match maybe_len {
                    Some(l) => {
                        if offset.saturating_add(l) > file_len {
                            return Err("truncated LPCodec1 file: tile extends past EOF".into());
                        }
                        l
                    }
                    None => file_len - offset,
                };
                let read_len = usize::try_from(read_len_u64)
                    .map_err(|_| "sub-chunk byte length exceeds usize".to_string())?;
                file.seek(SeekFrom::Start(offset))
                    .map_err(|e| format!("seek to sub-chunk failed: {e}"))?;
                let mut tile = vec![0u8; read_len];
                file.read_exact(&mut tile)
                    .map_err(|e| format!("read sub-chunk failed: {e}"))?;
                tile_bufs.push(tile);
            }
            let tile_refs: Vec<&[u8]> = tile_bufs.iter().map(Vec::as_slice).collect();
            let data = if use_decode_as {
                let out_spec = DecodeOutputSpec::new(target_dt)
                    .with_rounding(rounding)
                    .with_saturate_overflow(saturate_overflow)
                    .with_nodata_to_nan(nodata_to_nan);
                gather_box_partial_decode_as_with_threads(
                    &dir,
                    &plan,
                    &tile_refs,
                    num_threads,
                    out_spec,
                )
                .map_err(|e| e.to_string())?
            } else {
                gather_box_partial_decode_with_threads(&dir, &plan, &tile_refs, num_threads)
                    .map_err(|e| e.to_string())?
            };
            (target_dt, box_shape, data)
        } else {
            let encoded = read_input_bytes(in_path)?;
            let dir = parse_chunk_directory(&encoded, max_elements).map_err(|e| e.to_string())?;
            let target_dt = out_dtype_arg.unwrap_or(dir.dtype());
            let (box_start, box_shape) = parse_box_spec(bspec, dir.shape())?;
            let plan = plan_box_partial_decode(&dir, &box_start, &box_shape)
                .map_err(|e| e.to_string())?;
            let mut tile_refs: Vec<&[u8]> = Vec::with_capacity(plan.tile_byte_ranges().len());
            for &(offset, maybe_len) in plan.tile_byte_ranges() {
                let start = usize::try_from(offset).map_err(|_| "offset overflow".to_string())?;
                let end = match maybe_len {
                    Some(l) => start
                        .checked_add(usize::try_from(l).map_err(|_| "len overflow".to_string())?)
                        .ok_or_else(|| "slice end overflow".to_string())?,
                    None => encoded.len(),
                };
                if end > encoded.len() {
                    return Err("truncated LPCodec1 input".into());
                }
                tile_refs.push(&encoded[start..end]);
            }
            let data = if use_decode_as {
                let out_spec = DecodeOutputSpec::new(target_dt)
                    .with_rounding(rounding)
                    .with_saturate_overflow(saturate_overflow)
                    .with_nodata_to_nan(nodata_to_nan);
                gather_box_partial_decode_as_with_threads(
                    &dir,
                    &plan,
                    &tile_refs,
                    num_threads,
                    out_spec,
                )
                .map_err(|e| e.to_string())?
            } else {
                gather_box_partial_decode_with_threads(&dir, &plan, &tile_refs, num_threads)
                    .map_err(|e| e.to_string())?
            };
            (target_dt, box_shape, data)
        }
    } else {
        let encoded = read_input_bytes(in_path)?;
        let decoded = if use_decode_as {
            let target_dt = match out_dtype_arg {
                Some(dt) => dt,
                None => parse_chunk_directory(&encoded, max_elements)
                    .map_err(|e| e.to_string())?
                    .dtype(),
            };
            let out_spec = DecodeOutputSpec::new(target_dt)
                .with_rounding(rounding)
                .with_saturate_overflow(saturate_overflow)
                .with_nodata_to_nan(nodata_to_nan);
            decode_array_as_with_threads(&encoded, max_elements, num_threads, out_spec)
                .map_err(|e| e.to_string())?
        } else {
            decode_array_with_threads(&encoded, max_elements, num_threads)
                .map_err(|e| e.to_string())?
        };
        (decoded.dtype, decoded.shape, decoded.data)
    };

    let use_npy = match format {
        IoFormat::Npy => true,
        IoFormat::Raw => {
            if as_complex {
                return Err("--complex requires .npy output (--format npy or *.npy path)".into());
            }
            false
        }
        IoFormat::Auto => as_complex || out_path.ends_with(".npy"),
    };

    if use_npy {
        if out_path == "-" {
            let stdout = io::stdout();
            let mut handle = BufWriter::new(stdout.lock());
            write_npy(&mut handle, dtype, &out_shape, as_complex, &raw_data)?;
            handle
                .flush()
                .map_err(|e| format!("failed to flush stdout: {e}"))?;
        } else {
            let file =
                File::create(out_path).map_err(|e| format!("failed to create {out_path}: {e}"))?;
            let mut writer = BufWriter::new(file);
            write_npy(&mut writer, dtype, &out_shape, as_complex, &raw_data)?;
            writer
                .flush()
                .map_err(|e| format!("failed to flush {out_path}: {e}"))?;
        }
    } else {
        write_output_bytes(out_path, &raw_data)?;
    }

    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_inspect_help();
        return Ok(());
    }

    let mut input_path: Option<&str> = None;
    let mut emit_json = false;
    let mut max_elements = DEFAULT_MAX_ELEMENTS;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--json" => emit_json = true,
            "--max-elements" => {
                max_elements = next_val(args, &mut i, arg)?
                    .parse()
                    .map_err(|e| format!("invalid --max-elements: {e}"))?;
            }
            _ if arg.starts_with('-') && arg != "-" => {
                return Err(format!("unknown option {arg:?}; run `lpcodec inspect --help`"));
            }
            _ => {
                if input_path.is_some() {
                    return Err(format!("unexpected extra positional argument {arg:?}"));
                }
                input_path = Some(arg);
            }
        }
        i += 1;
    }

    let in_path = input_path.ok_or_else(|| "missing <INPUT>; run `lpcodec inspect --help`".to_string())?;
    let (dir, compressed_bytes) = if in_path != "-" && Path::new(in_path).is_file() {
        let mut file = File::open(in_path).map_err(|e| format!("failed to open {in_path}: {e}"))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("failed to stat {in_path}: {e}"))?
            .len();
        let dir = read_prefix_directory_from_file(&mut file, file_len, max_elements)?;
        (dir, file_len)
    } else {
        let buf = read_input_bytes(in_path)?;
        let len = buf.len() as u64;
        let dir = parse_chunk_directory(&buf, max_elements).map_err(|e| e.to_string())?;
        (dir, len)
    };

    let uncompressed_bytes = (dir.num_elems() as u64) * (dir.dtype().byte_width() as u64);
    let ratio = if compressed_bytes > 0 {
        uncompressed_bytes as f64 / compressed_bytes as f64
    } else {
        0.0
    };
    let num_subchunks = dir.sc_lens().len();
    let nodata_json = match dir.nodata() {
        NodataValue::None => "null".to_string(),
        NodataValue::FloatNaN => "\"nan\"".to_string(),
        NodataValue::Bits(b) => format!("\"0x{b:x}\""),
    };

    if emit_json {
        println!(
            "{{\"format\":\"LPCodec1\",\"dtype\":\"{}\",\"ndim\":{},\"shape\":{},\"num_elems\":{},\"uncompressed_bytes\":{},\"compressed_bytes\":{},\"ratio\":{:.6},\"subchunk_shape\":{},\"grid_dims\":{},\"num_subchunks\":{},\"data_offset\":{},\"plan\":\"{}\",\"nodata\":{}}}",
            dir.dtype().name(),
            dir.shape().len(),
            fmt_usize_json_array(dir.shape()),
            dir.num_elems(),
            uncompressed_bytes,
            compressed_bytes,
            ratio,
            fmt_usize_json_array(dir.sc_shape()),
            fmt_usize_json_array(dir.grid_dims()),
            num_subchunks,
            dir.data_offset(),
            dir.plan().label(),
            nodata_json,
        );
    } else {
        println!("Format:             LPCodec1");
        println!("Dtype:              {}", dir.dtype().name());
        println!("Shape:              {:?} ({} elements)", dir.shape(), dir.num_elems());
        println!("Uncompressed bytes: {uncompressed_bytes}");
        println!("Compressed bytes:   {compressed_bytes} ({ratio:.2}x)");
        println!("Sub-chunk shape:    {:?}", dir.sc_shape());
        println!("Grid dimensions:    {:?} ({num_subchunks} sub-chunks)", dir.grid_dims());
        println!("Payload offset:     {} bytes", dir.data_offset());
        println!("Axis plan:          {}", dir.plan().label());
        println!("Nodata:             {:?}", dir.nodata());
    }
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_verify_help();
        return Ok(());
    }

    let mut input_path: Option<&str> = None;
    let mut expected_path: Option<&str> = None;
    let mut dtype_arg: Option<Dtype> = None;
    let mut max_elements = DEFAULT_MAX_ELEMENTS;
    let mut num_threads = 0usize;
    let mut quiet = false;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--expected" => expected_path = Some(next_val(args, &mut i, arg)?),
            "--dtype" => dtype_arg = Some(parse_dtype_arg(next_val(args, &mut i, arg)?)?),
            "--max-elements" => {
                max_elements = next_val(args, &mut i, arg)?
                    .parse()
                    .map_err(|e| format!("invalid --max-elements: {e}"))?;
            }
            "-t" | "--threads" => {
                num_threads = next_val(args, &mut i, arg)?
                    .parse()
                    .map_err(|e| format!("invalid --threads: {e}"))?;
            }
            "-q" | "--quiet" => quiet = true,
            _ if arg.starts_with('-') && arg != "-" => {
                return Err(format!("unknown option {arg:?}; run `lpcodec verify --help`"));
            }
            _ => {
                if input_path.is_some() {
                    return Err(format!("unexpected extra positional argument {arg:?}"));
                }
                input_path = Some(arg);
            }
        }
        i += 1;
    }

    let in_path = input_path.ok_or_else(|| "missing <INPUT>; run `lpcodec verify --help`".to_string())?;
    let encoded = read_input_bytes(in_path)?;
    let decoded =
        decode_array_with_threads(&encoded, max_elements, num_threads).map_err(|e| e.to_string())?;

    if let Some(exp_path) = expected_path {
        let exp_raw = fs::read(exp_path).map_err(|e| format!("failed to read {exp_path}: {e}"))?;
        if exp_path.ends_with(".npy") || exp_raw.starts_with(NPY_MAGIC) {
            let exp_npy = parse_npy_bytes(&exp_raw, dtype_arg)?;
            if exp_npy.dtype != decoded.dtype {
                return Err(format!(
                    "dtype mismatch vs {exp_path}: decoded {}, expected {}",
                    decoded.dtype.name(),
                    exp_npy.dtype.name()
                ));
            }
            if exp_npy.lp_shape != decoded.shape {
                return Err(format!(
                    "shape mismatch vs {exp_path}: decoded {:?}, expected {:?}",
                    decoded.shape, exp_npy.lp_shape
                ));
            }
            if exp_npy.data != decoded.data {
                return Err(format!("payload bit-exact mismatch against {exp_path}"));
            }
        } else if exp_raw != decoded.data {
            return Err(format!(
                "raw byte mismatch against {exp_path} (decoded {} bytes vs expected {} bytes)",
                decoded.data.len(),
                exp_raw.len()
            ));
        }
    }

    if !quiet {
        println!(
            "OK: verified LPCodec1 chunk ({} {:?}, {} bytes -> {} bytes)",
            decoded.dtype.name(),
            decoded.shape,
            encoded.len(),
            decoded.data.len()
        );
    }
    Ok(())
}

fn fmt_usize_json_array(xs: &[usize]) -> String {
    let parts: Vec<String> = xs.iter().map(usize::to_string).collect();
    format!("[{}]", parts.join(","))
}

fn is_bcast_compat(map_shape: &[usize], target_shape: &[usize]) -> bool {
    if map_shape.len() > target_shape.len() {
        return false;
    }
    let pad = target_shape.len() - map_shape.len();
    for (d, &ts) in target_shape.iter().enumerate() {
        let ms = if d < pad { 1 } else { map_shape[d - pad] };
        if ms != ts && ms != 1 {
            return false;
        }
    }
    true
}

fn load_f64_map_file(
    path: &str,
    expected_shape: &[usize],
    input_is_complex: bool,
    flag: &str,
) -> Result<(Vec<u8>, Vec<usize>), String> {
    let raw = fs::read(path).map_err(|e| format!("failed to read {flag} file {path}: {e}"))?;
    let num_elems: usize = expected_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| "element count overflow".to_string())?;
    if path.ends_with(".npy") || raw.starts_with(NPY_MAGIC) {
        let parsed = parse_npy_bytes(&raw, None)?;
        if parsed.is_complex {
            return Err(format!("{flag} .npy array must be real, not complex"));
        }
        let mut map_shape = parsed.lp_shape;
        if input_is_complex && !expected_shape.is_empty() {
            let logical_shape = &expected_shape[..expected_shape.len() - 1];
            if is_bcast_compat(&map_shape, logical_shape) {
                map_shape.push(1);
            } else if !is_bcast_compat(&map_shape, expected_shape) {
                return Err(format!(
                    "{flag} shape {:?} is not broadcast-compatible with shape {logical_shape:?}",
                    map_shape
                ));
            }
        } else if !is_bcast_compat(&map_shape, expected_shape) {
            return Err(format!(
                "{flag} shape {map_shape:?} is not broadcast-compatible with input shape {expected_shape:?}"
            ));
        }
        let map_elems: usize = map_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| "map element count overflow".to_string())?;
        match parsed.dtype {
            Dtype::F64 => Ok((parsed.data, map_shape)),
            Dtype::F32 => {
                let mut out = Vec::with_capacity(map_elems * 8);
                for c in parsed.data.chunks_exact(4) {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64;
                    out.extend_from_slice(&v.to_bits().to_le_bytes());
                }
                Ok((out, map_shape))
            }
            other => Err(format!(
                "{flag} .npy dtype must be float32 or float64, got {}",
                other.name()
            )),
        }
    } else {
        let expected_bytes = num_elems
            .checked_mul(8)
            .ok_or_else(|| "map byte count overflow".to_string())?;
        if raw.len() != expected_bytes {
            return Err(format!(
                "raw {flag} file must contain {expected_bytes} little-endian f64 bytes (got {}; use .npy for broadcasted shapes)",
                raw.len()
            ));
        }
        Ok((raw, expected_shape.to_vec()))
    }
}
