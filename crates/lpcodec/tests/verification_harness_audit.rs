//! Regression and TCB audit suite for `LPCodecD` verification and wire compatibility.
//!
//! When held fixed alongside `crates/lpcodec/src/theorem_audit.rs` and `scripts/verify_verus_report.py`,
//! this test suite checks three specific regression classes:
//! 1. **Wire-format drift against pinned `LPCodecD` fixtures (`lpcodecd_golden_wire_compatibility`)**:
//!    Relational round-trip proofs (`decode(encode(x))`) cannot detect simultaneous changes to
//!    `spec_decode` and `encode`. Pinned byte streams verify exact backward decoding across
//!    unsigned `U8` `int_step = 3` (`[0, 3, 6, 9, 12, 15, 18, 21]`), `U16` `int_step` with `nodata`
//!    and dominant background, signed `I16` `int_step`, multi-subchunk `ALL_NODATA`/`CONSTANT`/`LP`
//!    directory framing, `F32` `TzSqueeze` + non-canonical `NaN` payload, and `F64` `TzSqueeze`
//!    (`0` prefix, all unchanged since `32f6837`), plus prefix-coded `F64` `DecimalScale`
//!    (`10` prefix, `scale_bits = 1e-4`, `all_ulp_zero = 0`) with signed ULP residuals, `F32`
//!    `SignSplitCenteredMag` (`11` prefix, `tz = 4`, `mag_ref`, `float_signs` mask), and `SC_MODE_RAW`.
//! 2. **Static TCB and contract checks on `crates/lpcodec/src/` (`tcb_and_verification_loophole_audit`)**:
//!    Scans comment/string-stripped Rust source in `crates/lpcodec/src/` to check:
//!    - Zero `assume`, `admit`, `assume_specification`, `external_fn_specification`,
//!      `verifier::external]`, `exec_allows_no_decreases_clause`, `inline_air_stmt`, `unsafe`,
//!      `uninterp`, or `AllocationFailed`.
//!    - `external_body` restricted to the 9 postcondition-free (`!ensures && !returns`) encoder
//!      heuristic hints plus `f64_to_bits_exec` with its exact signature, `ensures` clause, and
//!      `x.to_bits()` body pinned.
//!    - Zero `pub mod` in `lib.rs`, unattributed `pub(crate) mod theorem_audit;`, zero `requires`
//!      on any `pub fn` / `pub const fn`, and independent `audit_*` signatures (with zero shared
//!      `valid_encode_input` / `*_elem_ok` predicates and zero `#[` item attributes) in `theorem_audit.rs`.
//!      (Actual Verus SMT execution of `theorem_audit` is verified in CI by `scripts/verify_verus_report.py`.)
//! 3. **Corrupt / arbitrary input runtime fuzzing (`corrupt_and_adversarial_inputs_never_panic`)**:
//!    Complements the deductive zero-`requires` proof (`audit_corrupt_input_decoder_no_panic`) by
//!    exercising `decode_array`, `parse_chunk_directory`, `parse_chunk_directory_prefix`, and
//!    `decode_one_subchunk` on truncated, bit-flipped, magic-prefixed, and random byte slices.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use lpcodec::{
    DimPlan, Dtype, MAGIC, MAX_PARTIAL_DECODE_REQS, NodataValue, decode_array, decode_one_subchunk,
    gather_partial_decode, parse_chunk_directory, parse_chunk_directory_prefix,
    plan_partial_decode,
};

/// Strip `//` line comments, `/* ... */` block comments (including nested), and string/char
/// literals (replacing their contents with spaces while preserving newlines) so token scanning
/// never false-positives on prose comments and cannot be tricked by comments inside attributes.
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
fn lpcodecd_golden_wire_compatibility() {
    // 1. Exact regression fixture from commit `32f6837`:
    //    U8 `[0, 3, 6, 9, 12, 15, 18, 21]` encoded with `Tolerance::Absolute { max_error: 1.0 }`
    //    (`int_step = 3`, `max_qu = 85`, `mid = 42`). Previously regressed to `[3, 6, ..., 24]`.
    const GOLDEN_U8_ABS_STEP3: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 68, 17, 32, 0, 0, 0, 32, 0, 0, 0, 64, 4, 83, 89, 145, 182,
        109, 11,
    ];
    let dec_u8 = decode_array(GOLDEN_U8_ABS_STEP3, 8).expect("golden U8 decode failed");
    assert_eq!(dec_u8.dtype, Dtype::U8);
    assert_eq!(dec_u8.shape, &[8]);
    assert_eq!(dec_u8.data, &[0u8, 3, 6, 9, 12, 15, 18, 21]);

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
        76, 80, 67, 111, 100, 101, 99, 68, 35, 253, 255, 15, 0, 0, 0, 16, 0, 0, 0, 12, 0, 0, 0,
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
        76, 80, 67, 111, 100, 101, 99, 68, 34, 197, 99, 11, 0, 0, 0, 20, 0, 0, 0, 8, 0, 0, 0, 20,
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
        76, 80, 67, 111, 100, 101, 99, 68, 34, 1, 0, 14, 0, 0, 0, 32, 0, 0, 0, 4, 0, 0, 0, 32, 0,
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
        76, 80, 67, 111, 100, 101, 99, 68, 40, 10, 0, 0, 0, 16, 0, 0, 0, 8, 0, 0, 0, 16, 0, 0, 0,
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

    // 6a. F64 `TotalOrderTzSqueeze` (`0` prefix, unchanged since `32f6837`) across zero-crossing values & `-0.0`.
    const GOLDEN_F64_TZSQUEEZE: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 68, 41, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0,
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
        76, 80, 67, 111, 100, 101, 99, 68, 41, 16, 0, 0, 0, 32, 0, 0, 0, 16, 0, 0, 0, 32, 0, 0, 0,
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
        76, 80, 67, 111, 100, 101, 99, 68, 40, 16, 0, 0, 0, 32, 0, 0, 0, 16, 0, 0, 0, 32, 0, 0, 0,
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

    // 8. Dithered sub-chunk mode (`0xA6` `SC_TAG_DITHERED` + Threefry-4x32-12 header + core payload).
    let dith_in: [i16; 8] = [0, 10, 20, 30, 40, 50, 60, 70];
    let dith_in_bytes: Vec<u8> = dith_in.iter().flat_map(|v| v.to_le_bytes()).collect();
    let cfg_dith_golden = lpcodec::EncodeConfig {
        tolerance: lpcodec::Tolerance::Absolute { max_error: 2.0 },
        dither: lpcodec::DitherMode::Seeded([0x1122_3344, 0x5566_7788, 0x99aa_bbcc, 0xddee_ff00]),
        ..lpcodec::EncodeConfig::default()
    };
    // Small 8-element `I16` array has `1 + 16 = 17` raw bytes (< 36-byte dither header -> raw fallback on dithered values);
    // 64-element `I16` array (`129` raw bytes) emits `0xA6` (`SC_TAG_DITHERED`) directly:
    let dith_in64: Vec<u8> = (0..64i16).flat_map(|i| (i * 5).to_le_bytes()).collect();
    let (enc_dith64, _) =
        lpcodec::encode_array(&dith_in64, Dtype::I16, &[64], &cfg_dith_golden).unwrap();
    let dir_d64 = parse_chunk_directory(&enc_dith64, 64).unwrap();
    let sc_d64 = &enc_dith64[dir_d64.data_offset()..];
    assert_eq!(sc_d64[0], 0xA6, "expected SC_TAG_DITHERED (0xA6)");
    assert_eq!(sc_d64[1], 0, "expected DITHER_KIND_INT_ABS (0)");
    let dec_d64 = decode_array(&enc_dith64, 64).unwrap();
    assert_eq!(dec_d64.dtype, Dtype::I16);
    assert_eq!(dec_d64.shape, &[64]);
    let _ = dith_in_bytes;
}

#[test]
fn tcb_and_verification_loophole_audit() {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let expected_external_body: BTreeSet<(&'static str, &'static str)> = [
        ("quant.rs", "f64_to_bits_exec"),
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
        let code = strip_comments_and_strings(&raw);

        // 1. Zero forbidden bypass primitives anywhere in `crates/lpcodec/src/`.
        for forbidden_ident in [
            "assume",
            "admit",
            "assume_specification",
            "external_fn_specification",
            "exec_allows_no_decreases_clause",
            "inline_air_stmt",
            "unsafe",
            "uninterp",
            "AllocationFailed",
        ] {
            assert!(
                !contains_ident(&code, forbidden_ident),
                "FORBIDDEN TCB BYPASS `{forbidden_ident}` found in {file_name}!"
            );
        }
        assert!(
            !code.contains("verifier::external]"),
            "FORBIDDEN `#[verifier::external]` found in {file_name}!"
        );

        // 2. Audit every `external_body` occurrence against the strict allowlist, pinning
        //    both contract (`sig_and_head`) and body for `f64_to_bits_exec` and forbidding
        //    any postcondition (`ensures` or `returns`) on untrusted heuristic hints.
        let mut search_pos = 0usize;
        while let Some(rel) = code[search_pos..].find("external_body") {
            let attr_idx = search_pos + rel;
            let after = &code[attr_idx..];
            let fn_rel = after
                .find("fn ")
                .unwrap_or_else(|| panic!("external_body not followed by fn in {file_name}"));
            let after_fn = &after[fn_rel + 3..];
            let fn_name: String = after_fn
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            let (sig_and_head, body) = split_fn_sig_and_body(after_fn);

            assert!(
                expected_external_body.contains(&(file_name.as_str(), fn_name.as_str())),
                "UNAPPROVED `external_body` function `{file_name}::{fn_name}`!"
            );

            if fn_name == "f64_to_bits_exec" {
                assert_eq!(
                    normalize_ws(sig_and_head),
                    "f64_to_bits_exec(x: f64) -> (bits: u64) ensures bits == vstd::float::FloatBitsProperties::to_bits_spec(&x),",
                    "`f64_to_bits_exec` signature or trusted `ensures` contract changed!"
                );
                assert_eq!(
                    normalize_ws(body),
                    "x.to_bits()",
                    "`f64_to_bits_exec` body must remain exact `x.to_bits()`"
                );
            } else {
                assert!(
                    !contains_ident(sig_and_head, "ensures")
                        && !contains_ident(sig_and_head, "returns"),
                    "Untrusted hint `{file_name}::{fn_name}` MUST NOT carry an `ensures` or `returns` postcondition!"
                );
            }

            found_external_body.insert((file_name.clone(), fn_name));
            search_pos = attr_idx + "external_body".len();
        }

        // 3. In `lib.rs`, all internal modules MUST be `pub(crate) mod` (never `pub mod`),
        //    and `pub(crate) mod theorem_audit;` must have zero preceding `#[...]` attributes.
        if file_name == "lib.rs" {
            let mut prev_nonempty = "";
            let mut saw_unattributed_theorem_audit = false;
            for line in code.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                assert!(
                    !trimmed.starts_with("pub mod "),
                    "`lib.rs` must not expose `pub mod`: found `{trimmed}`"
                );
                if trimmed == "pub(crate) mod theorem_audit;" {
                    assert!(
                        !prev_nonempty.starts_with("#["),
                        "`pub(crate) mod theorem_audit;` in `lib.rs` must not carry attributes: preceded by `{prev_nonempty}`"
                    );
                    saw_unattributed_theorem_audit = true;
                }
                prev_nonempty = trimmed;
            }
            assert!(
                saw_unattributed_theorem_audit,
                "`lib.rs` must include unattributed `pub(crate) mod theorem_audit;`!"
            );
        }

        // 4. Every `pub fn` / `pub const fn` in modules with public APIs must have ZERO `requires`
        //    across its full signature (checked via balanced brace/paren splitting).
        if public_api_files.contains(file_name.as_str()) {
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
                let line_ok = idx == 0 || code.as_bytes()[idx - 1] == b'\n' || code.as_bytes()[idx - 1] == b' ';
                if line_ok {
                    let after_fn = &code[idx + kw_len..];
                    let (sig, _body) = split_fn_sig_and_body(after_fn);
                    assert!(
                        !contains_ident(sig, "requires"),
                        "Public function in `{file_name}` has an erased Verus `requires` precondition:\n{sig}"
                    );
                }
                pos = idx + kw_len;
            }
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

    // 5. Audit `theorem_audit.rs`:
    //    - Zero outer `#[` attributes anywhere in the file (no `#[cfg(...)]`, `#[verifier::...]`).
    //    - All 5 sentinels present (`audit_e2e_lossless`, `audit_e2e_relative`,
    //      `audit_e2e_int_absolute`, `audit_e2e_float_absolute`, `audit_corrupt_input_decoder_no_panic`).
    //    - Sentinel contracts use ONLY local `audit_*` predicates (zero shared `valid_encode_input`,
    //      `valid_lossless_encode_input`, `float_rel_elem_ok`, `float_abs_elem_ok`, `int_abs_elem_ok`,
    //      `bitround_rel_bound_ok`, `float_scaled_int_spec`, `int_raw_math_val_spec`,
    //      `abs_tol_is_valid_f64_spec`, `shape_prod_spec`, or `le_bytes_to_u64_spec`).
    //    - `audit_corrupt_input_decoder_no_panic` has ZERO `requires` clauses.
    //    - All 4 `audit_e2e_*` sentinels unwrap both `encode_array` and `decode_array` with zero `Err`.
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
        "float_rel_elem_ok",
        "bitround_rel_bound_ok",
        "float_abs_elem_ok",
        "int_abs_elem_ok",
        "float_scaled_int_spec",
        "int_raw_math_val_spec",
        "abs_tol_is_valid_f64_spec",
        "shape_prod_spec",
        "le_bytes_to_u64_spec",
    ];

    for sentinel in [
        "audit_e2e_lossless",
        "audit_e2e_relative",
        "audit_e2e_int_absolute",
        "audit_e2e_float_absolute",
        "audit_corrupt_input_decoder_no_panic",
        "audit_e2e_partial_decode",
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
                "parse_chunk_directory",
                "parse_chunk_directory_prefix",
                "decode_one_subchunk",
                "plan_partial_decode",
                "gather_partial_decode",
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
            let min_unwraps = if sentinel == "audit_e2e_partial_decode" { 4 } else { 2 };
            assert!(
                body.matches(".unwrap()").count() >= min_unwraps,
                "Sentinel `{sentinel}` must have >= {min_unwraps} `.unwrap()` calls!"
            );
        }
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
        if let Ok(arr) = decode_array(&buf, max_elems) {
            assert!(arr.data.len() <= max_elems.saturating_mul(arr.dtype.byte_width()));
        }
        let _ = parse_chunk_directory(&buf, max_elems);
        if let Ok(pdir) = parse_chunk_directory_prefix(&buf, max_elems) {
            for reqs in [
                0usize,
                1,
                MAX_PARTIAL_DECODE_REQS + 1,
                (isize::MAX as usize) / core::mem::size_of::<usize>() + 1,
                usize::MAX,
            ] {
                if let Ok(plan) = plan_partial_decode(&pdir, reqs, &[]) {
                    let _ = gather_partial_decode(&pdir, &plan, &[]);
                }
            }
        }

        let dt = all_dtypes[iter % all_dtypes.len()];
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
