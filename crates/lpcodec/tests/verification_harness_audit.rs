//! Regression and TCB audit suite for `LPCodec1` verification and wire compatibility.
//!
//! When held fixed alongside `crates/lpcodec/src/theorem_audit.rs` and `scripts/verify_verus_report.py`,
//! this test suite checks three specific regression classes:
//! 1. **Wire-format drift against pinned `LPCodec1` fixtures (`lpcodec1_golden_wire_compatibility`)**:
//!    Relational round-trip proofs (`decode(encode(x))`) cannot detect simultaneous changes to
//!    `spec_decode` and `encode`. Pinned byte streams verify exact backward decoding across
//!    unsigned `U8` `int_step = 3` (`[0, 3, 6, 9, 12, 15, 18, 21]`), `U16` `int_step` with `nodata`
//!    and dominant background, signed `I16` `int_step`, multi-subchunk `ALL_NODATA`/`CONSTANT`/`LP`
//!    directory framing, `F32` `TzSqueeze` + non-canonical `NaN` payload, and `F64` `TzSqueeze`
//!    (`0` prefix), plus prefix-coded `F64` `DecimalScale` (`10` prefix, `scale_bits = 1e-4`,
//!    `all_ulp_zero = 0`) with signed ULP residuals, `F32` `SignSplitCenteredMag` (`11` prefix,
//!    `tz = 4`, `mag_ref`, `float_signs` mask), `SC_MODE_RAW`, and `SC_TAG_DITHERED` (`0xA6`).
//! 2. **Static TCB, attribute, and contract checks on `crates/lpcodec/src/` (`tcb_and_verification_loophole_audit`
//!    & `loophole_scanner_catches_adversarial_bypasses`)**:
//!    Scans comment/string/char-stripped Rust source in `crates/lpcodec/src/` to check:
//!    - Zero `assume`, `admit`, `assume_specification`, `external_fn_specification`,
//!      `external_trait_specification`, `external_derive`, `exec_allows_no_decreases_clause`,
//!      `inline_air_stmt`, `unsafe`, `uninterp`, `axiom`, `verus_keep_ghost`, `cfg!(...)`, or
//!      `AllocationFailed`, and zero `external` or unauthorized `cfg(...)` / `not(verus_only)`
//!      attributes (including `#[cfg_attr(verus_only, verifier::external)]` and `#[verifier(external)]`).
//!    - `external_type_specification` restricted strictly to `ExTolerance` and `ExDitherMode`, and
//!      `external_body` restricted to the 11 postcondition-free (`!ensures && !returns`) encoder
//!      heuristic / thread-count hints plus `f64_to_bits_exec`, `f64_from_bits_exec`, and safe-Rust
//!      `par::run` (`std::thread::scope`) with their exact signatures, contracts, and bodies pinned.
//!    - Zero `pub mod` in `lib.rs`, unattributed `pub(crate) mod theorem_audit;`, **100% of `pub fn`
//!      and `pub const fn` items across all files in `src/` strictly inside `verus! { ... }`**, zero
//!      `requires` on any public API function/method, and all 10 independent `audit_*` sentinels in
//!      `theorem_audit.rs` verified free of shared crate spec predicates and outer `#[` attributes.
//!    - Pure-integer `U256`/`U512` alternating-Taylor certificate (`rel_db_ceil_table_exact_rational_certificate`)
//!      verifying all 53 entries of `rel_db_ceil_f64_bits(0..=52)` to exact 1-ULP IEEE-754 ceilings.
//! 3. **Corrupt / arbitrary input runtime fuzzing (`corrupt_and_adversarial_inputs_never_panic`)**:
//!    Complements the deductive zero-`requires` proof (`audit_corrupt_input_decoder_no_panic`) by
//!    exercising `decode_array`, `parse_chunk_directory`, `parse_chunk_directory_prefix`, and
//!    `decode_one_subchunk` on truncated, bit-flipped, magic-prefixed, and random byte slices.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use lpcodec::{
    DecodeOutputSpec, DimPlan, Dtype, MAGIC, MAX_PARTIAL_DECODE_REQS, NodataValue, RoundingMode,
    decode_array, decode_array_as, decode_one_subchunk, gather_partial_decode,
    gather_partial_decode_as, parse_chunk_directory, parse_chunk_directory_prefix,
    plan_partial_decode, rel_db_ceil_f64_bits,
};

/// Strip `//` line comments, `/* ... */` block comments (including nested), raw/cooked string
/// literals, and char literals (replacing their contents with spaces while preserving newlines)
/// so token and delimiter scanning never false-positives on literals/comments and cannot be
/// tricked by comments inside attributes or bracket chars in char literals.
fn strip_comments_and_strings(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let mut depth = 1usize;
            i += 2;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
        } else if b == b'r' && i + 1 < bytes.len() && (bytes[i + 1] == b'"' || bytes[i + 1] == b'#') {
            let prev_word = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let mut hashes = 0usize;
            let mut j = i + 1;
            while j < bytes.len() && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if !prev_word && j < bytes.len() && bytes[j] == b'"' {
                out.push('"');
                i = j + 1;
                while i < bytes.len() {
                    if bytes[i] == b'"'
                        && i + hashes < bytes.len()
                        && bytes[i + 1..i + 1 + hashes].iter().all(|&c| c == b'#')
                    {
                        out.push('"');
                        i += 1 + hashes;
                        break;
                    }
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    } else {
                        out.push(' ');
                    }
                    i += 1;
                }
            } else {
                out.push(b as char);
                i += 1;
            }
        } else if b == b'"' {
            out.push('"');
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                } else if bytes[i] == b'"' {
                    out.push('"');
                    i += 1;
                    break;
                } else {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    } else {
                        out.push(' ');
                    }
                    i += 1;
                }
            }
        } else if b == b'\'' {
            if i + 2 < bytes.len() && bytes[i + 1] != b'\\' && bytes[i + 1] != b'\'' && bytes[i + 2] == b'\'' {
                out.push_str("' '");
                i += 3;
            } else if i + 3 < bytes.len() && bytes[i + 1] == b'\\' {
                let mut j = i + 2;
                while j < bytes.len() && bytes[j] != b'\n' && bytes[j] != b'\'' && j - i <= 12 {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'\'' {
                    out.push_str("' '");
                    i = j + 1;
                } else {
                    out.push(b as char);
                    i += 1;
                }
            } else {
                out.push(b as char);
                i += 1;
            }
        } else {
            out.push(b as char);
            i += 1;
        }
    }
    out
}

fn normalize_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn contains_ident(haystack: &str, ident: &str) -> bool {
    let hb = haystack.as_bytes();
    let ib = ident.as_bytes();
    if ib.is_empty() || hb.len() < ib.len() {
        return false;
    }
    let is_word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut pos = 0;
    while let Some(rel) = haystack[pos..].find(ident) {
        let idx = pos + rel;
        let prev_ok = idx == 0 || !is_word(hb[idx - 1]);
        let end = idx + ib.len();
        let next_ok = end == hb.len() || !is_word(hb[end]);
        if prev_ok && next_ok {
            return true;
        }
        pos = idx + 1;
    }
    false
}

/// Given `s` starting immediately after `fn ` (at the function name), split into
/// `(sig_including_verus_clauses, body_inside_outer_braces)` by tracking balanced `()` and `{}`
/// so `{ ... }` inside `requires`/`ensures` (`match`, struct literals, `({ ... })`) is never
/// mistaken for the function body `{ ... }`.
fn split_fn_sig_and_body(after_fn: &str) -> (&str, &str) {
    let bytes = after_fn.as_bytes();
    let mut paren_depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => {
                paren_depth += 1;
                i += 1;
            }
            b')' => {
                paren_depth = paren_depth.saturating_sub(1);
                i += 1;
            }
            b'{' if paren_depth == 0 => {
                let brace_start = i;
                let mut brace_depth = 1usize;
                i += 1;
                while i < bytes.len() && brace_depth > 0 {
                    if bytes[i] == b'{' {
                        brace_depth += 1;
                    } else if bytes[i] == b'}' {
                        brace_depth -= 1;
                    }
                    i += 1;
                }
                assert_eq!(brace_depth, 0, "unclosed `{{` in function parsing");
                let brace_end = i - 1;
                let rest = after_fn[i..].trim_start();
                let continues_spec = rest.starts_with(',')
                    || rest.starts_with('{')
                    || rest.starts_with("&&")
                    || rest.starts_with("||")
                    || rest.starts_with("==>")
                    || rest.starts_with("<==>")
                    || rest.starts_with("==")
                    || rest.starts_with("!=")
                    || rest.starts_with("<=")
                    || rest.starts_with(">=")
                    || rest.starts_with('.')
                    || rest.starts_with('+')
                    || rest.starts_with('-')
                    || rest.starts_with('*')
                    || rest.starts_with('/')
                    || rest.starts_with("ensures")
                    || rest.starts_with("requires")
                    || rest.starts_with("recommends")
                    || rest.starts_with("decreases")
                    || rest.starts_with("returns");
                if !continues_spec {
                    return (&after_fn[..brace_start], &after_fn[brace_start + 1..brace_end]);
                }
            }
            _ => {
                i += 1;
            }
        }
    }
    panic!("failed to locate function body in `{}`", &after_fn[..after_fn.len().min(120)]);
}

fn read_lsb_bits(bytes: &[u8], bit_offset: usize, num_bits: usize) -> u64 {
    let mut val = 0u64;
    for b in 0..num_bits {
        let pos = bit_offset + b;
        let bit = ((bytes[pos / 8] >> (pos % 8)) & 1) as u64;
        val |= bit << b;
    }
    val
}

#[test]
fn lpcodec1_golden_wire_compatibility() {
    assert_eq!(MAGIC, *b"LPCodec1");

    // 1. Pinned U8 `[0, 3, 6, 9, 12, 15, 18, 21]` encoded with `Tolerance::Absolute { max_error: 1.0 }`
    //    (`int_step = 3`, `max_qu = 85`, `mid = 42`).
    const GOLDEN_U8_ABS_STEP3: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 49, 17, 32, 0, 0, 0, 32, 0, 0, 0, 64, 4, 83, 89, 145, 182,
        109, 11,
    ];
    let dec_u8 = decode_array(GOLDEN_U8_ABS_STEP3, 8).expect("golden U8 decode failed");
    assert_eq!(dec_u8.dtype, Dtype::U8);
    assert_eq!(dec_u8.shape, &[8]);
    assert_eq!(dec_u8.data, &[0u8, 3, 6, 9, 12, 15, 18, 21]);

    // Verify pre-freeze draft magic `LPCodecD` is rejected cleanly.
    let mut legacy_draft = GOLDEN_U8_ABS_STEP3.to_vec();
    legacy_draft[7] = b'D';
    assert!(matches!(
        decode_array(&legacy_draft, 8),
        Err(lpcodec::LpcodecError::InvalidHeader(_))
    ));

    // Also verify `decode_one_subchunk` directly on the extracted single sub-chunk slice.
    let dir_u8 = parse_chunk_directory(GOLDEN_U8_ABS_STEP3, 8).unwrap();
    let sc_u8 = decode_one_subchunk(
        &GOLDEN_U8_ABS_STEP3[dir_u8.data_offset()..],
        &[8],
        dir_u8.plan(),
        dir_u8.dtype(),
        dir_u8.nodata(),
    )
    .unwrap();
    assert_eq!(sc_u8, &[0u64, 3, 6, 9, 12, 15, 18, 21]);

    // 2. U16 `int_step = 5` (`max_error = 2.0`) with `nodata = 65535` and dominant zero background.
    const GOLDEN_U16_ABS: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 49, 35, 253, 255, 15, 0, 0, 0, 16, 0, 0, 0, 12, 0, 0, 0,
        16, 0, 0, 0, 4, 72, 4, 231, 255, 116, 114, 102, 2, 176, 172, 31, 21, 129, 41,
    ];
    const GOLDEN_U16_ABS_DEC: &[u8] = &[
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 100, 0, 105, 0, 110, 0, 115, 0, 255, 255,
    ];
    let dec_u16 = decode_array(GOLDEN_U16_ABS, 12).expect("golden U16 decode failed");
    assert_eq!(dec_u16.dtype, Dtype::U16);
    assert_eq!(dec_u16.shape, &[3, 4]);
    assert_eq!(dec_u16.data, GOLDEN_U16_ABS_DEC);

    // 3. Signed I16 `int_step = 9` (`max_error = 4.0`) with `nodata = -9999`.
    const GOLDEN_I16_ABS: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 49, 34, 197, 99, 11, 0, 0, 0, 20, 0, 0, 0, 8, 0, 0, 0, 20,
        0, 0, 0, 4, 72, 4, 231, 126, 59, 0, 145, 102, 41, 4, 48,
    ];
    let expected_i16: Vec<u8> = [0i16, 9, 18, 27, -9, -18, -9999, 36, 45, 54]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let dec_i16 = decode_array(GOLDEN_I16_ABS, 10).expect("golden I16 decode failed");
    assert_eq!(dec_i16.dtype, Dtype::I16);
    assert_eq!(dec_i16.shape, &[2, 5]);
    assert_eq!(dec_i16.data, expected_i16);

    // 4. Multi-subchunk 2D I16 chunk exercising directory + `ALL_NODATA` + `CONSTANT` + `LP`.
    const GOLDEN_MULTI_MODES: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 49, 34, 1, 0, 14, 0, 0, 0, 32, 0, 0, 0, 4, 0, 0, 0, 32, 0,
        0, 0, 64, 72, 4, 1, 0, 3, 0, 8, 0, 0, 73, 24, 0, 227, 67, 64, 31, 0, 124, 12, 0,
    ];
    let expected_multi: Vec<u8> = (0..24)
        .map(|i| {
            if i < 8 {
                -32768i16
            } else if i < 16 {
                777i16
            } else {
                1000 + (i as i16 - 16) * 12
            }
        })
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let dec_multi = decode_array(GOLDEN_MULTI_MODES, 24).expect("golden multi decode failed");
    assert_eq!(dec_multi.dtype, Dtype::I16);
    assert_eq!(dec_multi.shape, &[3, 8]);
    assert_eq!(dec_multi.data, expected_multi);

    // 5. F32 `TzSqueeze` + non-canonical `NaN` payload (`0x7fc0_0abc`) + `-0.0` + `+Inf`.
    const GOLDEN_F32_TZSQUEEZE_NAN: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 49, 40, 10, 0, 0, 0, 16, 0, 0, 0, 8, 0, 0, 0, 16, 0, 0, 0,
        64, 72, 4, 231, 29, 119, 136, 87, 1, 248, 15, 192, 68, 86, 102, 250, 255, 47, 0, 190, 51,
        20,
    ];
    let expected_f32: Vec<u8> = [
        (273.5f32).to_bits(),
        (274.0f32).to_bits(),
        (274.5f32).to_bits(),
        (-0.0f32).to_bits(),
        0x7fc0_0abc,
        f32::INFINITY.to_bits(),
        (275.0f32).to_bits(),
        (275.5f32).to_bits(),
    ]
    .iter()
    .flat_map(|b| b.to_le_bytes())
    .collect();
    let dec_f32 = decode_array(GOLDEN_F32_TZSQUEEZE_NAN, 8).expect("golden F32 decode failed");
    assert_eq!(dec_f32.dtype, Dtype::F32);
    assert_eq!(dec_f32.shape, &[2, 4]);
    assert_eq!(dec_f32.data, expected_f32);

    // 6a. F64 `TotalOrderTzSqueeze` (`0` prefix) across zero-crossing values & `-0.0`.
    const GOLDEN_F64_TZSQUEEZE: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 49, 41, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0,
        64, 72, 4, 3, 136, 159, 203, 69, 233, 82, 95, 151, 33, 142, 117, 113, 27, 189, 149, 246,
        6, 95, 152, 76, 83, 169, 164, 78, 64, 19, 97, 75, 55, 137, 65, 96, 229, 208, 74, 214, 197,
        109, 52, 128, 151, 242, 13, 190, 48, 153, 170, 16, 154, 230, 29, 167, 232, 72, 231, 106,
        43, 246, 151, 221, 19, 214, 159, 26, 47, 221, 36, 102, 167, 57, 180, 200, 118, 190, 101,
        72, 198, 220, 181, 132, 124, 172, 160, 85, 159, 171, 173, 24, 44, 101, 136, 99, 93, 220,
        70, 213, 145, 126, 251, 58, 112, 222, 192, 77, 98, 16, 88, 57, 152, 231, 17, 20, 63, 198,
        220, 21, 0,
    ];
    const GOLDEN_F64_TZSQUEEZE_IN: &[u8] = &[
        45, 67, 28, 235, 226, 54, 74, 191, 199, 186, 184, 141, 6, 240, 70, 191, 98, 50, 85, 48,
        42, 169, 67, 191, 0, 0, 0, 0, 0, 0, 0, 128, 45, 67, 28, 235, 226, 54, 58, 191, 98, 50, 85,
        48, 42, 169, 51, 191, 45, 67, 28, 235, 226, 54, 42, 191, 45, 67, 28, 235, 226, 54, 26,
        191, 0, 0, 0, 0, 0, 0, 0, 0, 148, 203, 127, 72, 191, 125, 77, 63, 45, 67, 28, 235, 226,
        54, 42, 63, 98, 50, 85, 48, 42, 169, 51, 63, 45, 67, 28, 235, 226, 54, 58, 63, 252, 169,
        241, 210, 77, 98, 64, 63, 98, 50, 85, 48, 42, 169, 67, 63, 199, 186, 184, 141, 6, 240, 70,
        63,
    ];
    let dir_f64_tz = parse_chunk_directory(GOLDEN_F64_TZSQUEEZE, 16).unwrap();
    let sc_f64_tz = &GOLDEN_F64_TZSQUEEZE[dir_f64_tz.data_offset()..];
    assert_eq!(sc_f64_tz[0] & 0x1F, 0x03, "expected LP, !nodata, !bg, is_ext=0 (TzSqueeze)");
    let dec_f64_tz = decode_array(GOLDEN_F64_TZSQUEEZE, 16).expect("golden F64 TzSqueeze decode failed");
    assert_eq!(dec_f64_tz.dtype, Dtype::F64);
    assert_eq!(dec_f64_tz.shape, &[4, 4]);
    assert_eq!(dec_f64_tz.data, GOLDEN_F64_TZSQUEEZE_IN);

    // 6b. F64 `DecimalScale` (`10` prefix, `scale = 1e-4`) + signed ULP residuals:
    //     32 elements (`[4, 8]`): 30 exact `((i * 3 - 45) as f64 * 1e-4)` values, `-0.0f64` at
    //     index 3 (`-1` ULP vs `+0.0f64`), and `+1` ULP at index 19 (`is_ext = 1`, `ext_kind = 0`, `all_ulp_zero = 0`).
    const GOLDEN_F64_DECIMAL_ULP: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 49, 41, 16, 0, 0, 0, 32, 0, 0, 0, 16, 0, 0, 0, 32, 0, 0, 0,
        4, 72, 4, 83, 203, 16, 199, 186, 184, 141, 198, 143, 1, 0, 128, 44, 0, 128, 15, 97, 7, 15,
        154, 6, 12, 68, 4, 128, 9, 132, 227, 251, 136, 134, 195, 97,
    ];
    let mut expected_f64_dec_raw = Vec::with_capacity(32 * 8);
    let mut expected_f64_dec_u64 = Vec::with_capacity(32);
    for i in 0..32usize {
        let bits: u64 = if i == 3 {
            (-0.0f64).to_bits()
        } else {
            let base = (((i as i64) * 3 - 45) as f64 * 1e-4).to_bits();
            if i == 19 { base + 1 } else { base }
        };
        expected_f64_dec_u64.push(bits);
        expected_f64_dec_raw.extend_from_slice(&bits.to_le_bytes());
    }
    let dir_f64_dec = parse_chunk_directory(GOLDEN_F64_DECIMAL_ULP, 32).unwrap();
    let sc_f64_dec = &GOLDEN_F64_DECIMAL_ULP[dir_f64_dec.data_offset()..];
    assert_eq!(read_lsb_bits(sc_f64_dec, 0, 2), 3, "expected SC_MODE_LP");
    assert_eq!(read_lsb_bits(sc_f64_dec, 2, 1), 0, "expected has_nodata = 0");
    assert_eq!(read_lsb_bits(sc_f64_dec, 3, 1), 0, "expected has_bg = 0");
    assert_eq!(read_lsb_bits(sc_f64_dec, 4, 1), 1, "expected is_ext = 1");
    assert_eq!(read_lsb_bits(sc_f64_dec, 5, 1), 0, "expected ext_kind = 0 (DecimalScale)");
    assert_eq!(
        read_lsb_bits(sc_f64_dec, 6, 64),
        (1e-4f64).to_bits(),
        "expected scale_bits == (1e-4f64).to_bits()"
    );
    assert_eq!(read_lsb_bits(sc_f64_dec, 70, 6) + 1, 7, "expected eff_width == 7");
    assert_eq!(
        read_lsb_bits(sc_f64_dec, 76, 1),
        0,
        "expected all_ulp_zero = 0 so decoder must decode k_ulp + ULP residuals"
    );
    let dec_f64_dec =
        decode_array(GOLDEN_F64_DECIMAL_ULP, 32).expect("golden F64 DecimalScale+ULP decode failed");
    assert_eq!(dec_f64_dec.dtype, Dtype::F64);
    assert_eq!(dec_f64_dec.shape, &[4, 8]);
    assert_eq!(dec_f64_dec.data, expected_f64_dec_raw);
    let sc_f64_elems = decode_one_subchunk(
        sc_f64_dec,
        &[4, 8],
        dir_f64_dec.plan(),
        dir_f64_dec.dtype(),
        dir_f64_dec.nodata(),
    )
    .unwrap();
    assert_eq!(sc_f64_elems, expected_f64_dec_u64);

    // 6c. F32 `SignSplitCenteredMag` (`11` prefix, `tz = 4`, `eff_width = 27`) + `float_signs` mask:
    const GOLDEN_F32_SIGNMAG_IN: &[u8] = &[
        0, 0, 32, 64, 48, 51, 51, 192, 96, 102, 70, 64, 144, 153, 89, 192, 192, 204, 108, 64, 0, 0,
        128, 192, 144, 153, 137, 64, 48, 51, 147, 192, 144, 153, 57, 192, 192, 204, 76, 64, 0, 0,
        96, 192, 48, 51, 115, 64, 48, 51, 131, 192, 192, 204, 140, 64, 96, 102, 150, 192, 0, 0,
        160, 64, 48, 51, 83, 64, 96, 102, 102, 192, 144, 153, 121, 64, 96, 102, 134, 192, 0, 0,
        144, 64, 144, 153, 153, 192, 48, 51, 163, 64, 192, 204, 172, 192, 192, 204, 108, 192, 0, 0,
        128, 64, 144, 153, 137, 192, 48, 51, 147, 64, 192, 204, 156, 192, 96, 102, 166, 64, 0, 0,
        176, 192, 144, 153, 185, 64,
    ];
    const GOLDEN_F32_SIGNMAG: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 49, 40, 16, 0, 0, 0, 32, 0, 0, 0, 16, 0, 0, 0, 32, 0, 0, 0,
        64, 72, 4, 51, 49, 51, 67, 160, 0, 0, 31, 190, 247, 15, 238, 247, 243, 225, 193, 131, 15,
        65, 51, 51, 255, 246, 126, 50, 51, 54, 51, 100, 230, 23, 236, 57, 155, 25, 204, 240, 150,
        89, 208, 204, 119, 153, 228, 204, 0, 0, 88, 0, 48, 152, 213, 96, 230, 131, 230, 4, 224,
        155, 5, 205, 112, 102, 102, 15, 0, 236, 253, 106, 102, 47, 6,
    ];
    let dir_f32_sm = parse_chunk_directory(GOLDEN_F32_SIGNMAG, 32).unwrap();
    let sc_f32_sm = &GOLDEN_F32_SIGNMAG[dir_f32_sm.data_offset()..];
    assert_eq!(read_lsb_bits(sc_f32_sm, 0, 2), 3, "expected SC_MODE_LP");
    assert_eq!(read_lsb_bits(sc_f32_sm, 2, 1), 0, "expected has_nodata = 0");
    assert_eq!(read_lsb_bits(sc_f32_sm, 3, 1), 0, "expected has_bg = 0");
    assert_eq!(read_lsb_bits(sc_f32_sm, 4, 1), 1, "expected is_ext = 1");
    assert_eq!(
        read_lsb_bits(sc_f32_sm, 5, 1),
        1,
        "expected ext_kind = 1 (SignSplitCenteredMag)"
    );
    assert_eq!(read_lsb_bits(sc_f32_sm, 6, 5), 4, "expected tz == 4");
    let dec_f32_sm =
        decode_array(GOLDEN_F32_SIGNMAG, 32).expect("golden F32 SignSplitCenteredMag decode failed");
    assert_eq!(dec_f32_sm.dtype, Dtype::F32);
    assert_eq!(dec_f32_sm.shape, &[4, 8]);
    assert_eq!(dec_f32_sm.data, GOLDEN_F32_SIGNMAG_IN);

    // 7. Raw sub-chunk mode (`0x02` + LE payload) via `decode_one_subchunk`.
    let raw_sc = [2u8, 0x34, 0x12, 0x78, 0x56];
    let dec_raw_sc = decode_one_subchunk(
        &raw_sc,
        &[2],
        &DimPlan::identity(1),
        Dtype::U16,
        NodataValue::None,
    )
    .unwrap();
    assert_eq!(dec_raw_sc, &[0x1234u64, 0x5678u64]);

    // 8a. Pinned `SC_TAG_DITHERED` (`0xA6`), `DITHER_KIND_INT_ABS` (`0`), `q_id = I16` (`1`),
    //     `pt_mode = 0` (`pt_default = 0`), `int_step = 5`, Threefry-4x32-12 subtractive dither on
    //     `[64]` `I16` (`0, 5, 10, ..., 315` with `DitherMode::Seeded([0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00])`).
    const GOLDEN_DITHER_INT_ABS: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 49, 18, 0, 1, 0, 0, 0, 1, 0, 0, 64, 4, 166, 0, 1, 0, 152,
        152, 242, 244, 108, 15, 207, 33, 170, 87, 21, 172, 5, 220, 156, 221, 5, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 15, 240, 243, 124, 8, 1, 0, 5, 228, 199, 1,
    ];
    const GOLDEN_DITHER_INT_ABS_DEC: [i16; 64] = [
        0, 4, 12, 17, 19, 25, 32, 35, 38, 44, 52, 54, 61, 65, 68, 73, 78, 87, 92, 97, 99, 103, 109,
        117, 118, 127, 128, 133, 139, 147, 149, 154, 158, 167, 169, 174, 181, 183, 188, 194, 199,
        203, 208, 217, 219, 226, 231, 233, 239, 245, 251, 254, 258, 263, 271, 277, 281, 284, 290,
        295, 300, 306, 312, 315,
    ];
    let dir_d8a = parse_chunk_directory(GOLDEN_DITHER_INT_ABS, 64).unwrap();
    let sc_d8a = &GOLDEN_DITHER_INT_ABS[dir_d8a.data_offset()..];
    assert_eq!(&sc_d8a[..4], &[0xA6, 0, 1, 0], "expected [0xA6, IntAbs=0, I16=1, pt_mode=0]");
    let expected_d8a_bytes: Vec<u8> = GOLDEN_DITHER_INT_ABS_DEC
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let dec_d8a = decode_array(GOLDEN_DITHER_INT_ABS, 64).expect("golden dither IntAbs decode failed");
    assert_eq!(dec_d8a.dtype, Dtype::I16);
    assert_eq!(dec_d8a.shape, &[64]);
    assert_eq!(dec_d8a.data, expected_d8a_bytes);
    let sc_d8a_elems = decode_one_subchunk(
        sc_d8a,
        &[64],
        dir_d8a.plan(),
        dir_d8a.dtype(),
        dir_d8a.nodata(),
    )
    .unwrap();
    let expected_d8a_u64: Vec<u64> = GOLDEN_DITHER_INT_ABS_DEC
        .iter()
        .map(|&v| (v as u16) as u64)
        .collect();
    assert_eq!(sc_d8a_elems, expected_d8a_u64);

    // 8b. Pinned `SC_TAG_DITHERED` (`0xA6`), `DITHER_KIND_FLOAT_ABS` (`1`), `aux = (0 << 4) | 12`,
    //     `pt_mode = 1` (3 explicit passthrough words: `-0.0f32`, non-canonical `NaN` `0x7fc0_0abc`, `+0.0f32`),
    //     and FPU-free `soft_ieee_mul_i64` reconstruction on `[4, 8]` `F32`.
    const GOLDEN_DITHER_FLOAT_ABS: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 49, 40, 18, 0, 0, 0, 32, 0, 0, 0, 16, 0, 0, 0, 32, 0, 0, 0,
        64, 72, 4, 166, 1, 12, 1, 152, 152, 242, 244, 108, 15, 207, 33, 170, 87, 21, 172, 5, 220,
        156, 221, 0, 0, 76, 55, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 188, 10, 192,
        127, 0, 0, 0, 0, 111, 8, 147, 114, 230, 67, 112, 173, 176, 149, 195, 156, 15, 99, 30, 140,
        160, 243, 131, 178, 28, 90, 75, 4, 70, 246, 214, 167, 25, 17,
    ];
    const GOLDEN_DITHER_FLOAT_ABS_DEC_U32: [u32; 32] = [
        0xc07d_7bb9, 0xc071_5321, 0xc05e_a04d, 0x8000_0000, 0xc03f_ca0f, 0xc02e_0c45, 0xc01d_0e21,
        0xc012_1eb5, 0xc000_bb5d, 0xbfda_5b96, 0xbfbb_e096, 0x7fc0_0abc, 0xbf7c_b97c, 0xbf36_d60c,
        0xbeea_1cf8, 0xbe66_ee90, 0x0000_0000, 0x3e85_8528, 0x3efd_e2b8, 0x3f49_8cdc, 0x3f73_af5c,
        0x3fa1_4b46, 0x3fc3_122a, 0x3fe5_793a, 0x3ffd_1322, 0x4010_d5ff, 0x401d_3929, 0x4032_f425,
        0x403e_96dd, 0x4051_3e23, 0x4062_f527, 0x406d_d041,
    ];
    let dir_d8b = parse_chunk_directory(GOLDEN_DITHER_FLOAT_ABS, 32).unwrap();
    let sc_d8b = &GOLDEN_DITHER_FLOAT_ABS[dir_d8b.data_offset()..];
    assert_eq!(
        &sc_d8b[..4],
        &[0xA6, 1, 12, 1],
        "expected [0xA6, FloatAbs=1, (I8<<4)|12, pt_mode=1]"
    );
    let expected_d8b_bytes: Vec<u8> = GOLDEN_DITHER_FLOAT_ABS_DEC_U32
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let dec_d8b =
        decode_array(GOLDEN_DITHER_FLOAT_ABS, 32).expect("golden dither FloatAbs decode failed");
    assert_eq!(dec_d8b.dtype, Dtype::F32);
    assert_eq!(dec_d8b.shape, &[4, 8]);
    assert_eq!(dec_d8b.data, expected_d8b_bytes);

    // 8c. Pinned `SC_TAG_DITHERED` (`0xA6`), `DITHER_KIND_FLOAT_REL` (`2`), `drop_dith = 11`,
    //     `pt_mode = 0` (`keepbits = 10`, crossing `16.0` octave boundary on `[4, 8]` `F32`).
    const GOLDEN_DITHER_FLOAT_REL: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 49, 40, 16, 0, 0, 0, 32, 0, 0, 0, 16, 0, 0, 0, 32, 0, 0, 0,
        4, 72, 4, 166, 2, 11, 0, 152, 152, 242, 244, 108, 15, 207, 33, 170, 87, 21, 172, 5, 220,
        156, 221, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 99, 9, 126, 8, 134, 17, 16, 1,
        0, 240, 223, 239, 127, 191, 41, 89, 54, 147, 214, 178, 21, 86, 243, 45, 188, 242, 5,
    ];
    const GOLDEN_DITHER_FLOAT_REL_DEC_U32: [u32; 32] = [
        0x4121_f7cf, 0x4127_ee52, 0x412d_dd41, 0x4133_d372, 0x4139_caa6, 0x413f_b72d, 0x4145_a9d2,
        0x414b_9d44, 0x4151_90e8, 0x4157_89fc, 0x415d_783b, 0x4163_6db6, 0x4169_5d6e, 0x416f_5147,
        0x4175_4a8e, 0x417b_37c6, 0x4180_9747, 0x4183_8de3, 0x4186_8ba6, 0x4189_8277, 0x418c_7ce7,
        0x418f_7669, 0x4192_70cc, 0x4195_6bf8, 0x4198_6196, 0x419b_5f82, 0x419e_5699, 0x41a1_5523,
        0x41a4_4a58, 0x41a7_4128, 0x41aa_3d9e, 0x41ad_38dd,
    ];
    let dir_d8c = parse_chunk_directory(GOLDEN_DITHER_FLOAT_REL, 32).unwrap();
    let sc_d8c = &GOLDEN_DITHER_FLOAT_REL[dir_d8c.data_offset()..];
    assert_eq!(
        &sc_d8c[..4],
        &[0xA6, 2, 11, 0],
        "expected [0xA6, FloatRel=2, drop_dith=11, pt_mode=0]"
    );
    let expected_d8c_bytes: Vec<u8> = GOLDEN_DITHER_FLOAT_REL_DEC_U32
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let dec_d8c =
        decode_array(GOLDEN_DITHER_FLOAT_REL, 32).expect("golden dither FloatRel decode failed");
    assert_eq!(dec_d8c.dtype, Dtype::F32);
    assert_eq!(dec_d8c.shape, &[4, 8]);
    assert_eq!(dec_d8c.data, expected_d8c_bytes);
}

/// Extract every `#[...]` / `#![...]` attribute `(is_inner, inner_text)` from stripped Rust source.
fn extract_all_attributes(code: &str) -> Vec<(bool, &str)> {
    let bytes = code.as_bytes();
    let mut attrs = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'#' {
            let (is_inner, br_open) = if i + 1 < bytes.len() && bytes[i + 1] == b'[' {
                (false, Some(i + 1))
            } else if i + 2 < bytes.len() && bytes[i + 1] == b'!' && bytes[i + 2] == b'[' {
                (true, Some(i + 2))
            } else {
                (false, None)
            };
            if let Some(open_idx) = br_open {
                let mut depth = 1usize;
                let mut j = open_idx + 1;
                while j < bytes.len() && depth > 0 {
                    if bytes[j] == b'[' {
                        depth += 1;
                    } else if bytes[j] == b']' {
                        depth -= 1;
                    }
                    j += 1;
                }
                assert_eq!(depth, 0, "unclosed attribute `[` in source");
                attrs.push((is_inner, &code[open_idx + 1..j - 1]));
                i = j;
                continue;
            }
        }
        i += 1;
    }
    attrs
}

/// Extract the `(start, end)` byte intervals inside every `verus! { ... }` macro invocation.
fn extract_verus_block_spans(code: &str) -> Vec<(usize, usize)> {
    let bytes = code.as_bytes();
    let mut spans = Vec::new();
    let mut search_pos = 0usize;
    while let Some(rel) = code[search_pos..].find("verus!") {
        let idx = search_pos + rel;
        let prev_ok = idx == 0 || !(bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_');
        if prev_ok {
            let mut j = idx + "verus!".len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'{' {
                let body_start = j + 1;
                let mut depth = 1usize;
                j += 1;
                while j < bytes.len() && depth > 0 {
                    if bytes[j] == b'{' {
                        depth += 1;
                    } else if bytes[j] == b'}' {
                        depth -= 1;
                    }
                    j += 1;
                }
                assert_eq!(depth, 0, "unclosed `verus! {{` block");
                spans.push((body_start, j - 1));
                search_pos = j;
                continue;
            }
        }
        search_pos = idx + "verus!".len();
    }
    spans
}

fn audit_single_source_file(
    file_name: &str,
    raw: &str,
    expected_external_body: &BTreeSet<(&'static str, &'static str)>,
    expected_external_types: &BTreeSet<(&'static str, &'static str)>,
    public_api_files: &BTreeSet<&'static str>,
    found_external_body: &mut BTreeSet<(String, String)>,
    found_external_types: &mut BTreeSet<(String, String)>,
) -> Result<(), String> {
    let code = strip_comments_and_strings(raw);

    // 1. Zero forbidden bypass primitives or conditional-compilation ghost macros anywhere in `src/`.
    for forbidden_ident in [
        "assume",
        "admit",
        "assume_specification",
        "external_fn_specification",
        "external_trait_specification",
        "external_derive",
        "exec_allows_no_decreases_clause",
        "inline_air_stmt",
        "unsafe",
        "uninterp",
        "axiom",
        "verus_keep_ghost",
        "AllocationFailed",
    ] {
        if contains_ident(&code, forbidden_ident) {
            return Err(format!(
                "FORBIDDEN TCB BYPASS `{forbidden_ident}` found in {file_name}!"
            ));
        }
    }
    if code.contains("cfg!") {
        return Err(format!("FORBIDDEN `cfg!(...)` macro found in {file_name}!"));
    }

    // 2. Audit every `#[...]` / `#![...]` attribute:
    //    - Ban ALL syntactic forms of `external` (`#[verifier::external]`, `#[verifier(external)]`,
    //      `#[cfg_attr(verus_only, verifier::external)]`, `#[cfg_attr(verus_only, verifier(external))]`).
    //    - Ban ALL `cfg(...)` / `not(verus_only)` gating except `cfg(verus_only)` and the two
    //      exact `lib.rs` lines (`allow(...)` lint suppression and `unit_tests` test module).
    for (is_inner, attr) in extract_all_attributes(&code) {
        let norm = normalize_ws(attr);
        if contains_ident(&norm, "external") {
            return Err(format!(
                "FORBIDDEN `external` attribute `#[{norm}]` found in {file_name}!"
            ));
        }
        let has_not_verus = contains_ident(&norm, "not") && contains_ident(&norm, "verus_only");
        if has_not_verus {
            let allowed_lib_lint = file_name == "lib.rs"
                && is_inner
                && norm == "cfg_attr(not(verus_only), allow(unused_variables, unused_imports, unused_assignments, dead_code))";
            let allowed_lib_test =
                file_name == "lib.rs" && !is_inner && norm == "cfg(all(test, not(verus_only)))";
            if !allowed_lib_lint && !allowed_lib_test {
                return Err(format!(
                    "FORBIDDEN `not(verus_only)` attribute `#[{norm}]` found in {file_name}!"
                ));
            }
        }
        if contains_ident(&norm, "cfg") {
            let allowed_verus_only = !is_inner && norm == "cfg(verus_only)";
            let allowed_lib_test =
                file_name == "lib.rs" && !is_inner && norm == "cfg(all(test, not(verus_only)))";
            if !allowed_verus_only && !allowed_lib_test {
                return Err(format!(
                    "FORBIDDEN `#[cfg(...)]` gating `#[{norm}]` found in {file_name}!"
                ));
            }
        }
    }

    // 3. Audit every `external_type_specification` against the strict allowlist (forbidding
    //    `external_body` on external type specs so fields remain transparent).
    let mut type_pos = 0usize;
    while let Some(rel) = code[type_pos..].find("external_type_specification") {
        let attr_idx = type_pos + rel;
        let after = &code[attr_idx..];
        let struct_rel = after.find("struct ").ok_or_else(|| {
            format!("`external_type_specification` not followed by `struct` in {file_name}")
        })?;
        let between = &after[..struct_rel];
        if contains_ident(between, "external_body") {
            return Err(format!(
                "`external_type_specification` in {file_name} must not combine with `external_body`!"
            ));
        }
        let after_struct = &after[struct_rel + "struct ".len()..];
        let struct_name: String = after_struct
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if !expected_external_types.contains(&(file_name, struct_name.as_str())) {
            return Err(format!(
                "UNAPPROVED `external_type_specification` `{file_name}::{struct_name}`!"
            ));
        }
        found_external_types.insert((file_name.to_string(), struct_name));
        type_pos = attr_idx + "external_type_specification".len();
    }

    // 4. Audit every `external_body` occurrence against the strict allowlist, pinning
    //    contract and body for `f64_to_bits_exec` / `f64_from_bits_exec` and forbidding
    //    any postcondition (`ensures` or `returns`) on untrusted heuristic hints.
    let mut search_pos = 0usize;
    while let Some(rel) = code[search_pos..].find("external_body") {
        let attr_idx = search_pos + rel;
        let after = &code[attr_idx..];
        let fn_rel = after
            .find("fn ")
            .ok_or_else(|| format!("external_body not followed by fn in {file_name}"))?;
        let after_fn = &after[fn_rel + 3..];
        let fn_name: String = after_fn
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        let (sig_and_head, body) = split_fn_sig_and_body(after_fn);

        if !expected_external_body.contains(&(file_name, fn_name.as_str())) {
            return Err(format!(
                "UNAPPROVED `external_body` function `{file_name}::{fn_name}`!"
            ));
        }

        if fn_name == "f64_to_bits_exec" {
            if normalize_ws(sig_and_head)
                != "f64_to_bits_exec(x: f64) -> (bits: u64) ensures bits == vstd::float::FloatBitsProperties::to_bits_spec(&x),"
            {
                return Err("`f64_to_bits_exec` signature or trusted `ensures` contract changed!".into());
            }
            if normalize_ws(body) != "x.to_bits()" {
                return Err("`f64_to_bits_exec` body must remain exact `x.to_bits()`".into());
            }
        } else if fn_name == "f64_from_bits_exec" {
            if normalize_ws(sig_and_head)
                != "f64_from_bits_exec(bits: u64) -> (x: f64) requires (bits & 0x7FFF_FFFF_FFFF_FFFFu64) <= 0x7FF0_0000_0000_0000u64 || bits == 0x7FF8_0000_0000_0000u64, ensures vstd::float::FloatBitsProperties::to_bits_spec(&x) == bits,"
            {
                return Err("`f64_from_bits_exec` signature or trusted `requires`/`ensures` contract changed!".into());
            }
            if normalize_ws(body) != "f64::from_bits(bits)" {
                return Err("`f64_from_bits_exec` body must remain exact `f64::from_bits(bits)`".into());
            }
        } else if file_name == "par.rs" && fn_name == "run" {
            let expected_sig = "run<T: Send, F: Fn(usize) -> T + Sync>( n: usize, threads: usize, f: &F, ) -> (out: Vec<Option<T>>) requires forall|i: usize| i < n ==> #[trigger] f.requires((i,)), ensures out@.len() == n, forall|i: int| 0 <= i < n ==> match #[trigger] out@[i] { Some(v) => f.ensures((i as usize,), v), None => true, },";
            let expected_body = "if n == 0 { return Vec::new(); } let nw = threads.min(n); if nw <= 1 { let mut out = Vec::with_capacity(n); let mut i = 0; while i < n { out.push(Some(f(i))); i += 1; } return out; } let mut out: Vec<Option<T>> = Vec::with_capacity(n); let mut zi = 0usize; while zi < n { out.push(None); zi += 1; } let next = std::sync::atomic::AtomicUsize::new(0); let parts: Vec<Vec<(usize, T)>> = std::thread::scope(|s| { let mut handles = Vec::with_capacity(nw); let mut wi = 0usize; while wi < nw { let next_ref = &next; if let Ok(h) = std::thread::Builder::new().spawn_scoped(s, move || { let mut local = Vec::new(); loop { if next_ref.load(std::sync::atomic::Ordering::Relaxed) >= n { break; } let i = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed); if i >= n { break; } local.push((i, f(i))); } local }) { handles.push(h); } wi += 1; } let mut collected = Vec::with_capacity(handles.len()); let mut iter = handles.into_iter(); while let Some(h) = iter.next() { if let Ok(local) = h.join() { collected.push(local); } } collected }); let mut p_iter = parts.into_iter(); while let Some(part) = p_iter.next() { let mut item_iter = part.into_iter(); while let Some((i, val)) = item_iter.next() { if i < n { out[i] = Some(val); } } } out";
            if normalize_ws(sig_and_head) != normalize_ws(expected_sig) {
                return Err(format!(
                    "`par::run` signature or trusted `requires`/`ensures` contract changed!\nGot:      {}\nExpected: {}",
                    normalize_ws(sig_and_head),
                    normalize_ws(expected_sig),
                ));
            }
            if normalize_ws(body) != normalize_ws(expected_body) {
                return Err(format!(
                    "`par::run` safe-Rust body changed!\nGot:      {}\nExpected: {}",
                    normalize_ws(body),
                    normalize_ws(expected_body),
                ));
            }
        } else if contains_ident(sig_and_head, "ensures") || contains_ident(sig_and_head, "returns")
        {
            return Err(format!(
                "Untrusted hint `{file_name}::{fn_name}` MUST NOT carry an `ensures` or `returns` postcondition!"
            ));
        }

        found_external_body.insert((file_name.to_string(), fn_name));
        search_pos = attr_idx + "external_body".len();
    }

    // 5. In `lib.rs`, all internal modules MUST be `pub(crate) mod` (never `pub mod`),
    //    `pub(crate) mod theorem_audit;` must have zero preceding `#[...]` attributes,
    //    and every `pub use <mod>::...` must come from `public_api_files`.
    if file_name == "lib.rs" {
        let mut prev_nonempty = "";
        let mut saw_unattributed_theorem_audit = false;
        for line in code.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with("pub mod ") {
                return Err(format!("`lib.rs` must not expose `pub mod`: found `{trimmed}`"));
            }
            if let Some(rest_use) = trimmed.strip_prefix("pub use ") {
                let mod_name: String = rest_use
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                let mod_file = format!("{mod_name}.rs");
                if !public_api_files.contains(mod_file.as_str()) {
                    return Err(format!(
                        "`lib.rs` re-exports from `{mod_file}`, which is not in `public_api_files`!"
                    ));
                }
            }
            if trimmed == "pub(crate) mod theorem_audit;" {
                if prev_nonempty.starts_with("#[") {
                    return Err(format!(
                        "`pub(crate) mod theorem_audit;` in `lib.rs` must not carry attributes: preceded by `{prev_nonempty}`"
                    ));
                }
                saw_unattributed_theorem_audit = true;
            }
            prev_nonempty = trimmed;
        }
        if !saw_unattributed_theorem_audit {
            return Err("`lib.rs` must include unattributed `pub(crate) mod theorem_audit;`!".into());
        }
    }

    // 6. EVERY `pub fn` and `pub const fn` across ALL files in `src/` MUST sit strictly inside
    //    a `verus! { ... }` block (so Verus never silently skips an exported function), AND in
    //    `public_api_files` MUST have ZERO erased `requires` preconditions!
    let verus_spans = extract_verus_block_spans(&code);
    let mut pos = 0usize;
    while pos < code.len() {
        let rem = &code[pos..];
        let next_pub_fn = rem.find("pub fn ");
        let next_pub_const = rem.find("pub const fn ");
        let (off, kw_len) = match (next_pub_fn, next_pub_const) {
            (Some(a), Some(b)) => {
                if a <= b {
                    (a, "pub fn ".len())
                } else {
                    (b, "pub const fn ".len())
                }
            }
            (Some(a), None) => (a, "pub fn ".len()),
            (None, Some(b)) => (b, "pub const fn ".len()),
            (None, None) => break,
        };
        let idx = pos + off;
        let line_ok =
            idx == 0 || code.as_bytes()[idx - 1] == b'\n' || code.as_bytes()[idx - 1] == b' ';
        if line_ok {
            let after_fn = &code[idx + kw_len..];
            let (sig, _body) = split_fn_sig_and_body(after_fn);
            let inside_verus = verus_spans.iter().any(|&(s, e)| s <= idx && idx < e);
            if !inside_verus {
                return Err(format!(
                    "`pub fn` in `{file_name}` sits OUTSIDE `verus! {{ ... }}` (silently unverified!):\n{sig}"
                ));
            }
            if public_api_files.contains(file_name) && contains_ident(sig, "requires") {
                return Err(format!(
                    "Public function in `{file_name}` has an erased Verus `requires` precondition:\n{sig}"
                ));
            }
        }
        pos = idx + kw_len;
    }

    Ok(())
}

#[test]
fn tcb_and_verification_loophole_audit() {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let expected_external_body: BTreeSet<(&'static str, &'static str)> = [
        ("quant.rs", "f64_to_bits_exec"),
        ("quant.rs", "f64_from_bits_exec"),
        ("mask.rs", "choose_mask_strategy_hint"),
        ("lp_encode.rs", "choose_ulp_k_hint"),
        ("lp_encode.rs", "float_lossless_hint"),
        ("lp_encode.rs", "choose_pass_hint"),
        ("lp_encode.rs", "choose_layer_entropy_hint"),
        ("lp_encode.rs", "find_dominant_bg_hint"),
        ("lp_encode.rs", "choose_subchunk_shape_hint"),
        ("lp_encode.rs", "choose_order_plan_hint"),
        ("lp_encode.rs", "float_abs_decimal_hint"),
        ("dither.rs", "auto_dither_key_hint"),
        ("par.rs", "effective_threads"),
        ("par.rs", "run"),
    ]
    .into_iter()
    .collect();

    let expected_external_types: BTreeSet<(&'static str, &'static str)> = [
        ("quant.rs", "ExTolerance"),
        ("dither.rs", "ExDitherMode"),
    ]
    .into_iter()
    .collect();

    let public_api_files: BTreeSet<&'static str> = [
        "lib.rs",
        "decoder.rs",
        "dither.rs",
        "dtype.rs",
        "error.rs",
        "nd.rs",
        "order.rs",
        "quant.rs",
    ]
    .into_iter()
    .collect();

    let mut found_external_body: BTreeSet<(String, String)> = BTreeSet::new();
    let mut found_external_types: BTreeSet<(String, String)> = BTreeSet::new();
    let mut entries: Vec<_> = fs::read_dir(&src_dir)
        .expect("read src dir")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "rs"))
        .collect();
    entries.sort();
    assert!(!entries.is_empty());

    for path in entries {
        let file_name = path.file_name().unwrap().to_str().unwrap().to_string();
        let raw = fs::read_to_string(&path).unwrap();
        if let Err(msg) = audit_single_source_file(
            &file_name,
            &raw,
            &expected_external_body,
            &expected_external_types,
            &public_api_files,
            &mut found_external_body,
            &mut found_external_types,
        ) {
            panic!("{msg}");
        }
    }

    let expected_owned: BTreeSet<(String, String)> = expected_external_body
        .iter()
        .map(|(f, n)| ((*f).to_string(), (*n).to_string()))
        .collect();
    assert_eq!(
        found_external_body, expected_owned,
        "`external_body` set diverged from allowlist"
    );

    let expected_types_owned: BTreeSet<(String, String)> = expected_external_types
        .iter()
        .map(|(f, n)| ((*f).to_string(), (*n).to_string()))
        .collect();
    assert_eq!(
        found_external_types, expected_types_owned,
        "`external_type_specification` set diverged from allowlist"
    );

    // 7. Audit `theorem_audit.rs`:
    //    - Zero outer `#[` attributes anywhere in the file (no `#[cfg(...)]`, `#[verifier::...]`).
    //    - All 10 sentinels present and verified free of shared crate spec predicates and `Err`/`Option`.
    let audit_src = strip_comments_and_strings(
        &fs::read_to_string(src_dir.join("theorem_audit.rs")).expect("read theorem_audit.rs"),
    );
    assert!(
        !audit_src.contains("#["),
        "`theorem_audit.rs` must not contain any outer `#[...]` attributes (prevents `#[cfg(...)]` or `#[verifier::...]` gating)!"
    );

    let shared_spec_idents = [
        "valid_encode_input",
        "valid_encode_input_shape_spec",
        "valid_lossless_encode_input",
        "valid_heteroscedastic_encode_input",
        "valid_noise_sigma_map_encode_input",
        "float_rel_elem_ok",
        "bitround_rel_bound_ok",
        "float_abs_elem_ok",
        "int_abs_elem_ok",
        "float_hetero_elem_ok",
        "int_hetero_elem_ok",
        "hetero_abs_elem_ok",
        "f64_bits_nonneg_finite_spec",
        "raw_elem_needs_abs_tol_spec",
        "float_scaled_int_spec",
        "int_raw_math_val_spec",
        "abs_tol_is_valid_f64_spec",
        "pos_finite_f64_spec",
        "cf_scale_is_valid_f64_spec",
        "rel_db_ceil_f64_bits_spec",
        "canonicalize_float_zero_raw_spec",
        "shape_prod_spec",
        "le_bytes_to_u64_spec",
    ];

    for sentinel in [
        "audit_e2e_lossless",
        "audit_e2e_lossless_unsigned_zero",
        "audit_e2e_relative",
        "audit_e2e_relative_unsigned_zero",
        "audit_e2e_int_absolute",
        "audit_e2e_float_absolute",
        "audit_e2e_relative_max_error_and_db",
        "audit_e2e_cf_physical_and_noise_sigma",
        "audit_e2e_scale_offset",
        "audit_e2e_heteroscedastic_and_sigma_map",
        "audit_corrupt_input_decoder_no_panic",
        "audit_e2e_partial_decode",
        "audit_e2e_box_partial_decode",
        "audit_e2e_decode_as_and_tile_decode",
        "audit_e2e_dither_no_undithered_fallback",
    ] {
        let marker = format!("fn {sentinel}(");
        let idx = audit_src
            .find(&marker)
            .unwrap_or_else(|| panic!("Missing sentinel `{sentinel}` in `theorem_audit.rs`!"));
        let after_fn = &audit_src[idx + "fn ".len()..];
        let (sig, body) = split_fn_sig_and_body(after_fn);

        for shared in shared_spec_idents {
            assert!(
                !contains_ident(sig, shared),
                "Sentinel `{sentinel}` signature must not depend on shared crate predicate `{shared}`:\n{sig}"
            );
        }

        if sentinel == "audit_corrupt_input_decoder_no_panic" {
            assert!(
                !contains_ident(sig, "requires"),
                "`audit_corrupt_input_decoder_no_panic` must have ZERO `requires` preconditions:\n{sig}"
            );
            for dec_fn in [
                "decode_array",
                "decode_array_with_threads",
                "decode_array_as",
                "decode_array_as_with_threads",
                "parse_chunk_directory",
                "parse_chunk_directory_prefix",
                "decode_one_subchunk",
                "plan_partial_decode",
                "gather_partial_decode",
                "gather_partial_decode_with_threads",
                "gather_partial_decode_as",
                "gather_partial_decode_as_with_threads",
                "plan_box_partial_decode",
                "gather_box_partial_decode",
                "gather_box_partial_decode_with_threads",
                "gather_box_partial_decode_as",
                "gather_box_partial_decode_as_with_threads",
                "tile_meta",
                "decode_tile_le",
                "decode_tile_as_le",
                "decode_box_slot_overlap_as_le",
                "tile_overlap",
                "cast_raw_element",
            ] {
                assert!(
                    contains_ident(body, dec_fn),
                    "`audit_corrupt_input_decoder_no_panic` must exercise `{dec_fn}`!"
                );
            }
        } else {
            assert!(
                !contains_ident(body, "Err") && !contains_ident(sig, "Option"),
                "Sentinel `{sentinel}` must unwrap unconditionally without `Err` or `Option` escape hatches!"
            );
            let min_unwraps = if matches!(
                sentinel,
                "audit_e2e_partial_decode"
                    | "audit_e2e_box_partial_decode"
                    | "audit_e2e_relative_max_error_and_db"
                    | "audit_e2e_cf_physical_and_noise_sigma"
                    | "audit_e2e_heteroscedastic_and_sigma_map"
                    | "audit_e2e_decode_as_and_tile_decode"
                    | "audit_e2e_dither_no_undithered_fallback"
            ) {
                4
            } else {
                2
            };
            assert!(
                body.matches(".unwrap()").count() >= min_unwraps,
                "Sentinel `{sentinel}` must have >= {min_unwraps} `.unwrap()` calls!"
            );
        }
    }
}

#[test]
fn loophole_scanner_catches_adversarial_bypasses() {
    let empty_eb: BTreeSet<(&'static str, &'static str)> = BTreeSet::new();
    let empty_et: BTreeSet<(&'static str, &'static str)> = BTreeSet::new();
    let pub_files: BTreeSet<&'static str> = ["decoder.rs"].into_iter().collect();

    let adversarial_snippets: &[(&str, &str)] = &[
        (
            "cfg_attr verifier::external",
            "verus! { #[cfg_attr(verus_only, verifier::external)] pub fn sneak(x: u8) -> u8 { x + 255 } }",
        ),
        (
            "legacy verifier(external)",
            "verus! { #[verifier(external)] pub fn sneak(x: u8) -> u8 { x + 255 } }",
        ),
        (
            "direct verifier::external",
            "verus! { #[verifier::external] pub fn sneak(x: u8) -> u8 { x + 255 } }",
        ),
        (
            "cfg(not(verus_only))",
            "#[cfg(not(verus_only))] fn hidden_from_verus() {}",
        ),
        (
            "cfg_attr(not(verus_only))",
            "#[cfg_attr(not(verus_only), inline)] fn diff_build() {}",
        ),
        (
            "cfg(not(verus_keep_ghost))",
            "#[cfg(not(verus_keep_ghost))] fn hidden_ghost() {}",
        ),
        (
            "cfg! macro",
            "verus! { fn branch() -> bool { cfg!(verus_only) } }",
        ),
        (
            "unapproved external_type_specification",
            "verus! { #[cfg_attr(verus_only, verifier::external_type_specification)] pub struct ExSneak(u8); }",
        ),
        (
            "pub fn outside verus!",
            "pub fn unverified_public_fn(x: u8) -> u8 { x }",
        ),
        (
            "pub const fn outside verus!",
            "pub const fn unverified_const_fn(x: u8) -> u8 { x }",
        ),
        (
            "pub fn with erased requires",
            "verus! { pub fn bad_pub(x: u8) requires x > 0 {} }",
        ),
        (
            "broadcast axiom",
            "verus! { pub broadcast axiom fn fake_axiom() ensures false; }",
        ),
    ];

    for &(label, snippet) in adversarial_snippets {
        let mut feb = BTreeSet::new();
        let mut fet = BTreeSet::new();
        let res = audit_single_source_file(
            "decoder.rs",
            snippet,
            &empty_eb,
            &empty_et,
            &pub_files,
            &mut feb,
            &mut fet,
        );
        assert!(
            res.is_err(),
            "Loophole scanner FAILED to reject adversarial snippet ({label}):\n{snippet}"
        );
    }
}

/// Pure-integer (`U256` / `U512`, zero `f64`, zero `libm`) alternating-Taylor certificate
/// proving that every single entry of `rel_db_ceil_f64_bits(0..=52)` is the **exact 1-ULP
/// IEEE-754 ceiling** of `10 * ln(1 + 2^(-p - 1)) / ln(10)`:
/// `val(bits[p] - 1) < 10 * ln(1 + 2^(-p - 1)) / ln(10) < val(bits[p])`.
#[test]
fn rel_db_ceil_table_exact_rational_certificate() {
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
    struct U256([u64; 4]); // big-endian limbs `[w3, w2, w1, w0]` for lexicographic `Ord`

    impl U256 {
        const ZERO: Self = Self([0, 0, 0, 0]);

        fn one_q192() -> Self {
            Self([1, 0, 0, 0]) // 2^192
        }

        fn add(self, rhs: Self) -> Self {
            let mut out = [0u64; 4];
            let mut carry = 0u128;
            for idx in (0..4).rev() {
                let s = (self.0[idx] as u128) + (rhs.0[idx] as u128) + carry;
                out[idx] = s as u64;
                carry = s >> 64;
            }
            assert_eq!(carry, 0, "U256::add overflow");
            Self(out)
        }

        fn sub(self, rhs: Self) -> Self {
            assert!(self >= rhs, "U256::sub underflow");
            let mut out = [0u64; 4];
            let mut borrow = 0i128;
            for idx in (0..4).rev() {
                let d = (self.0[idx] as i128) - (rhs.0[idx] as i128) - borrow;
                if d < 0 {
                    out[idx] = (d + (1i128 << 64)) as u64;
                    borrow = 1;
                } else {
                    out[idx] = d as u64;
                    borrow = 0;
                }
            }
            Self(out)
        }

        fn mul_u64(self, m: u64) -> Self {
            let mut out = [0u64; 4];
            let mut carry = 0u128;
            for idx in (0..4).rev() {
                let p = (self.0[idx] as u128) * (m as u128) + carry;
                out[idx] = p as u64;
                carry = p >> 64;
            }
            assert_eq!(carry, 0, "U256::mul_u64 overflow");
            Self(out)
        }

        fn div_floor_u64(self, d: u64) -> Self {
            let mut out = [0u64; 4];
            let mut rem = 0u128;
            for idx in 0..4 {
                let cur = (rem << 64) | (self.0[idx] as u128);
                out[idx] = (cur / (d as u128)) as u64;
                rem = cur % (d as u128);
            }
            Self(out)
        }

        fn div_ceil_u64(self, d: u64) -> Self {
            let mut out = [0u64; 4];
            let mut rem = 0u128;
            for idx in 0..4 {
                let cur = (rem << 64) | (self.0[idx] as u128);
                out[idx] = (cur / (d as u128)) as u64;
                rem = cur % (d as u128);
            }
            if rem != 0 {
                Self(out).add(Self([0, 0, 0, 1]))
            } else {
                Self(out)
            }
        }

        /// Exact `Q192` (`val * 2^192`) integer value of a normal `f64` with `exp in 883..=1085`.
        fn from_f64_bits_exact_q192(bits: u64) -> Self {
            assert_eq!(bits >> 63, 0);
            let exp = ((bits >> 52) & 0x7FF) as u32;
            let mant = bits & 0x000F_FFFF_FFFF_FFFFu64;
            assert!((883..=1085).contains(&exp));
            let sig = (1u64 << 52) | mant;
            let sh = exp - 883; // `val * 2^192 = sig * 2^(exp - 1075 + 192) = sig << (exp - 883)`
            let mut limbs_le = [0u64; 4];
            let word = (sh / 64) as usize;
            let bit = sh % 64;
            limbs_le[word] = sig << bit;
            if bit > 0 && word + 1 < 4 {
                limbs_le[word + 1] = sig >> (64 - bit);
            }
            Self([limbs_le[3], limbs_le[2], limbs_le[1], limbs_le[0]])
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
    struct U512([u64; 8]); // big-endian limbs

    fn mul_u256(a: U256, b: U256) -> U512 {
        let al = [a.0[3], a.0[2], a.0[1], a.0[0]];
        let bl = [b.0[3], b.0[2], b.0[1], b.0[0]];
        let mut rl = [0u64; 8];
        for i in 0..4 {
            let mut carry = 0u128;
            for j in 0..4 {
                let acc = (rl[i + j] as u128) + (al[i] as u128) * (bl[j] as u128) + carry;
                rl[i + j] = acc as u64;
                carry = acc >> 64;
            }
            rl[i + 4] += carry as u64;
        }
        U512([rl[7], rl[6], rl[5], rl[4], rl[3], rl[2], rl[1], rl[0]])
    }

    fn shl_192(x: U256) -> U512 {
        U512([0, x.0[0], x.0[1], x.0[2], x.0[3], 0, 0, 0])
    }

    // Sound `[lo, hi]` Q192 enclosure of `ln(1 + 1/q)` for integer `q >= 2` using 200 alternating terms.
    fn ln1p_inv_q192(q: u64) -> (U256, U256) {
        assert!(q >= 2);
        let mut pow_lo = U256::one_q192();
        let mut pow_hi = U256::one_q192();
        let mut sum_lo = U256::ZERO;
        let mut sum_hi = U256::ZERO;
        for k in 1u64..=200 {
            pow_lo = pow_lo.div_floor_u64(q);
            pow_hi = pow_hi.div_ceil_u64(q);
            let term_lo = pow_lo.div_floor_u64(k);
            let term_hi = pow_hi.div_ceil_u64(k);
            if k % 2 == 1 {
                sum_lo = sum_lo.add(term_lo);
                sum_hi = sum_hi.add(term_hi);
            } else {
                sum_lo = sum_lo.sub(term_hi);
                sum_hi = sum_hi.sub(term_lo);
            }
        }
        // Alternating remainder after k = 200 (even) is strictly in `(0, u^201 / 201)`.
        let rem_hi = pow_hi.div_ceil_u64(q).div_ceil_u64(201);
        (sum_lo, sum_hi.add(rem_hi))
    }

    // Sound `[lo, hi]` Q192 enclosure of `ln(1 + 2^(-s))` for `s in 1..=53`.
    fn ln1p_pow2_neg_q192(s: u32) -> (U256, U256) {
        let mut pow_lo = U256::one_q192();
        let mut pow_hi = U256::one_q192();
        let mut sum_lo = U256::ZERO;
        let mut sum_hi = U256::ZERO;
        let step_div = if s <= 32 { 1u64 << s } else { 0 };
        for k in 1u64..=200 {
            if step_div != 0 {
                pow_lo = pow_lo.div_floor_u64(step_div);
                pow_hi = pow_hi.div_ceil_u64(step_div);
            } else {
                let d1 = 1u64 << 32;
                let d2 = 1u64 << (s - 32);
                pow_lo = pow_lo.div_floor_u64(d1).div_floor_u64(d2);
                pow_hi = pow_hi.div_ceil_u64(d1).div_ceil_u64(d2);
            }
            let term_lo = pow_lo.div_floor_u64(k);
            let term_hi = pow_hi.div_ceil_u64(k);
            if k % 2 == 1 {
                sum_lo = sum_lo.add(term_lo);
                sum_hi = sum_hi.add(term_hi);
            } else {
                sum_lo = sum_lo.sub(term_hi);
                sum_hi = sum_hi.sub(term_lo);
            }
        }
        let rem_hi = pow_hi.div_ceil_u64(2).div_ceil_u64(201);
        (sum_lo, sum_hi.add(rem_hi))
    }

    // Exact algebraic identity: `10 = (5/4) * (4/3)^3 * (3/2)^3`, so
    // `ln(10) = ln(1 + 1/4) + 3 * ln(1 + 1/3) + 3 * ln(1 + 1/2)`.
    let (l14_lo, l14_hi) = ln1p_inv_q192(4);
    let (l13_lo, l13_hi) = ln1p_inv_q192(3);
    let (l12_lo, l12_hi) = ln1p_inv_q192(2);
    let ln10_lo = l14_lo.add(l13_lo.mul_u64(3)).add(l12_lo.mul_u64(3));
    let ln10_hi = l14_hi.add(l13_hi.mul_u64(3)).add(l12_hi.mul_u64(3));
    assert!(ln10_lo < ln10_hi);

    for p in 0u32..=52 {
        let b = rel_db_ceil_f64_bits(p);
        let (u_lo, u_hi) = ln1p_pow2_neg_q192(p + 1);
        let num_lo = shl_192(u_lo.mul_u64(10));
        let num_hi = shl_192(u_hi.mul_u64(10));

        let val_b = U256::from_f64_bits_exact_q192(b);
        let val_bm1 = U256::from_f64_bits_exact_q192(b - 1);

        // 1. Upper soundness: `10 * ln(1 + 2^(-p-1)) / ln(10) <= val(b)`
        //    `<== 10 * u_hi * 2^192 <= val_q192(b) * ln10_lo`.
        assert!(
            num_hi <= mul_u256(val_b, ln10_lo),
            "rel_db_ceil_f64_bits({p}) = {b:#018x} is NOT >= true 10*log10(1 + 2^-{})!",
            p + 1
        );
        // 2. 1-ULP tightness: `val(b - 1) < 10 * ln(1 + 2^(-p-1)) / ln(10)`
        //    `<== val_q192(b - 1) * ln10_hi < 10 * u_lo * 2^192`.
        assert!(
            mul_u256(val_bm1, ln10_hi) < num_lo,
            "rel_db_ceil_f64_bits({p}) = {b:#018x} is loose by >= 1 ULP!"
        );
    }
}

#[test]
fn corrupt_and_adversarial_inputs_never_panic() {
    struct XorShift64(u64);
    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn fill_bytes(&mut self, buf: &mut [u8]) {
            for chunk in buf.chunks_mut(8) {
                let w = self.next_u64().to_le_bytes();
                chunk.copy_from_slice(&w[..chunk.len()]);
            }
        }
    }

    let all_dtypes = [
        Dtype::I8,
        Dtype::U8,
        Dtype::I16,
        Dtype::U16,
        Dtype::I32,
        Dtype::U32,
        Dtype::I64,
        Dtype::U64,
        Dtype::F16,
        Dtype::BF16,
        Dtype::F32,
        Dtype::F64,
    ];
    let budgets = [0usize, 1, 8, 64, 4096];

    // 1. Degenerate constant-byte buffers (`[]`, all `0x00`, all `0xFF`, all `0xAA`).
    for &fill in &[0x00u8, 0xFF, 0xAA, 0x55] {
        for len in [0usize, 1, 2, 7, 8, 9, 16, 33, 128] {
            let mut buf = vec![fill; len];
            for &b in &budgets {
                let _ = decode_array(&buf, b);
                let _ = parse_chunk_directory(&buf, b);
                let _ = parse_chunk_directory_prefix(&buf, b);
            }
            if len >= 8 {
                buf[..8].copy_from_slice(&MAGIC);
                for &b in &budgets {
                    let _ = decode_array(&buf, b);
                    let _ = parse_chunk_directory(&buf, b);
                    let _ = parse_chunk_directory_prefix(&buf, b);
                }
            }
        }
    }

    // 2. Pseudo-random arbitrary and `MAGIC`-prefixed corrupt chunks (exercising header,
    //    directory, mask, subexp/Rice, cascade, DecimalScale/TzSqueeze, and int_step decoders),
    //    plus `decode_one_subchunk` with valid and adversarial shapes/plans/nodata.
    let mut rng = XorShift64(0xc0de_c5af_e123_4567);
    let plans = [
        DimPlan::identity(0),
        DimPlan::identity(1),
        DimPlan::identity(2),
        DimPlan::from_perm(vec![1, 0]).unwrap(),
        DimPlan::flattened_1d(3),
    ];
    let shapes: &[&[usize]] = &[
        &[],
        &[0],
        &[1],
        &[7],
        &[3, 4],
        &[2, 0, 5],
        &[2, 3, 2],
        &[usize::MAX, 2],
        // Exceeds `(isize::MAX as usize) / 8` (`~1.15e18` on 64-bit) without overflowing `usize::MAX`,
        // exercising `decode_one_subchunk`'s pre-allocation layout-limit rejection.
        &[2_000_000_000, 1_000_000_000],
    ];

    for iter in 0..600usize {
        let len = (rng.next_u64() as usize) % 192;
        let mut buf = vec![0u8; len];
        rng.fill_bytes(&mut buf);
        if iter % 2 == 0 && len >= 8 {
            buf[..8].copy_from_slice(&MAGIC);
            // Bias `ndim` small (`0..=4`) half the time so header checks succeed frequently
            // and fuzz deep subchunk modes (`ALL_NODATA`, `CONSTANT`, `RAW`, `LP`).
            if iter % 4 == 0 && len >= 9 {
                let dtype_id = (rng.next_u64() as u8) % 12;
                let ndim = ((rng.next_u64() as u8) % 4) << 4;
                buf[8] = dtype_id | ndim;
                for b in buf.iter_mut().skip(9).take(24) {
                    *b &= 0x07;
                }
            }
        }
        let max_elems = budgets[iter % budgets.len()];
        let dt = all_dtypes[iter % all_dtypes.len()];
        let out_spec = DecodeOutputSpec::new(dt)
            .with_rounding(RoundingMode::stochastic_u128(0xDEAD_BEEF_CAFE_BABEu128))
            .with_saturate_overflow(iter % 2 == 0)
            .with_nodata_to_nan(iter % 3 == 0);
        if let Ok(arr) = decode_array(&buf, max_elems) {
            assert!(arr.data.len() <= max_elems.saturating_mul(arr.dtype.byte_width()));
        }
        if let Ok(arr_as) = decode_array_as(&buf, max_elems, out_spec) {
            assert_eq!(arr_as.dtype, dt);
            assert!(arr_as.data.len() <= max_elems.saturating_mul(dt.byte_width()));
        }
        let _ = parse_chunk_directory(&buf, max_elems);
        if let Ok(pdir) = parse_chunk_directory_prefix(&buf, max_elems) {
            let _ = pdir.tile_meta(0);
            let _ = pdir.decode_tile_le(&buf, 0);
            let _ = pdir.decode_tile_as_le(&buf, 0, out_spec);
            for reqs in [
                0usize,
                1,
                MAX_PARTIAL_DECODE_REQS + 1,
                (isize::MAX as usize) / core::mem::size_of::<usize>() + 1,
                usize::MAX,
            ] {
                if let Ok(plan) = plan_partial_decode(&pdir, reqs, &[]) {
                    let _ = gather_partial_decode(&pdir, &plan, &[]);
                    let _ = gather_partial_decode_as(&pdir, &plan, &[], out_spec);
                }
            }
        }
        let sh = shapes[iter % shapes.len()];
        let pl = &plans[iter % plans.len()];
        let nd = match iter % 4 {
            0 => NodataValue::None,
            1 => NodataValue::FloatNaN,
            2 => NodataValue::Bits(0xFFFF_FFFF_FFFF_FFFF),
            _ => NodataValue::Bits(rng.next_u64() & dt.width_mask()),
        };
        let _ = decode_one_subchunk(&buf, sh, pl, dt, nd);
    }
}
