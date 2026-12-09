use lpcodec::Dtype;
use std::io::Write;

#[derive(Debug, Clone)]
pub struct NpyData {
    /// Underlying real scalar dtype (`F32` for `complex64`, `F64` for `complex128`).
    pub dtype: Dtype,
    pub is_complex: bool,
    /// Shape passed to `lpcodec` (for complex inputs, includes trailing `, 2` component axis).
    pub lp_shape: Vec<usize>,
    pub data: Vec<u8>,
}

pub const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";

/// Parse a little-endian C-contiguous NumPy `.npy` (v1.0 / v2.0 / v3.0) byte buffer.
pub fn parse_npy_bytes(bytes: &[u8], dtype_override: Option<Dtype>) -> Result<NpyData, String> {
    if bytes.len() < 10 || &bytes[0..6] != NPY_MAGIC {
        return Err("input does not start with .npy magic (\\x93NUMPY)".into());
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err("truncated .npy v2/v3 header".into());
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        _ => return Err(format!("unsupported .npy format version {major}")),
    };
    let data_start = hdr_start
        .checked_add(hdr_len)
        .ok_or_else(|| "overflow in .npy header length".to_string())?;
    if data_start > bytes.len() {
        return Err("truncated .npy header dictionary".into());
    }
    let hdr = std::str::from_utf8(&bytes[hdr_start..data_start])
        .map_err(|e| format!("invalid UTF-8 in .npy header: {e}"))?;

    if parse_bool_field(hdr, "'fortran_order'").unwrap_or(false)
        || parse_bool_field(hdr, "\"fortran_order\"").unwrap_or(false)
    {
        return Err("Fortran-order .npy arrays are not supported; convert to C-contiguous order first".into());
    }

    let descr = extract_quoted_field(hdr, "'descr'")
        .or_else(|| extract_quoted_field(hdr, "\"descr\""))
        .ok_or_else(|| format!("missing 'descr' field in .npy header: {hdr}"))?;

    if descr.starts_with('>') {
        return Err(format!(
            "big-endian .npy dtype {descr:?} is not supported; convert to little-endian first"
        ));
    }

    let (dtype, is_complex) = match descr.as_str() {
        "<c8" | "=c8" | "c8" | "complex64" => (Dtype::F32, true),
        "<c16" | "=c16" | "c16" | "complex128" => (Dtype::F64, true),
        "|V2" | "<V2" | "=V2" => match dtype_override {
            Some(Dtype::BF16) => (Dtype::BF16, false),
            Some(other) => {
                return Err(format!(
                    "void2 .npy descr {descr:?} is only supported with --dtype bf16 (got {})",
                    other.name()
                ));
            }
            None => (Dtype::BF16, false),
        },
        _ => {
            let parsed = Dtype::from_numpy_name(&descr)
                .ok_or_else(|| format!("unsupported .npy dtype descriptor: {descr:?}"))?;
            if let Some(ov) = dtype_override
                && ov != parsed
            {
                return Err(format!(
                    "--dtype {} conflicts with .npy header dtype {} ({descr:?})",
                    ov.name(),
                    parsed.name()
                ));
            }
            (parsed, false)
        }
    };

    let raw_shape = extract_shape(hdr)
        .ok_or_else(|| format!("missing or invalid 'shape' tuple in .npy header: {hdr}"))?;

    let mut lp_shape = raw_shape;
    if is_complex {
        if lp_shape.len() >= 15 {
            return Err("complex .npy array exceeds 14 spatial dimensions (15D limit including [Re, Im])".into());
        }
        lp_shape.push(2);
    } else if lp_shape.len() > 15 {
        return Err(format!(
            ".npy array has {} dimensions, exceeding LPCodec1's 15D limit",
            lp_shape.len()
        ));
    }

    let mut num_elems = 1usize;
    for &dim in &lp_shape {
        num_elems = num_elems
            .checked_mul(dim)
            .ok_or_else(|| "element count overflow in .npy shape".to_string())?;
    }
    let expected_bytes = num_elems
        .checked_mul(dtype.byte_width())
        .ok_or_else(|| "byte length overflow in .npy shape".to_string())?;

    let payload = &bytes[data_start..];
    if payload.len() != expected_bytes {
        return Err(format!(
            ".npy payload byte length mismatch: header expects {expected_bytes} bytes, got {}",
            payload.len()
        ));
    }

    Ok(NpyData {
        dtype,
        is_complex,
        lp_shape,
        data: payload.to_vec(),
    })
}

/// Write a little-endian C-contiguous `.npy` (v1.0 or v2.0) stream.
pub fn write_npy<W: Write>(
    mut writer: W,
    dtype: Dtype,
    lp_shape: &[usize],
    as_complex: bool,
    payload: &[u8],
) -> Result<(), String> {
    let (descr, out_shape): (&str, Vec<usize>) = if as_complex {
        if lp_shape.last().copied() != Some(2) {
            return Err(format!(
                "--complex requires a trailing dimension of size 2, got shape {lp_shape:?}"
            ));
        }
        let complex_descr = match dtype {
            Dtype::F32 => "<c8",
            Dtype::F64 => "<c16",
            other => {
                return Err(format!(
                    "--complex requires float32 or float64 chunk dtype, got {}",
                    other.name()
                ));
            }
        };
        (complex_descr, lp_shape[..lp_shape.len() - 1].to_vec())
    } else {
        let d = match dtype {
            Dtype::I8 => "|i1",
            Dtype::U8 => "|u1",
            Dtype::I16 => "<i2",
            Dtype::U16 => "<u2",
            Dtype::I32 => "<i4",
            Dtype::U32 => "<u4",
            Dtype::I64 => "<i8",
            Dtype::U64 => "<u8",
            Dtype::F16 => "<f2",
            Dtype::BF16 => "|V2",
            Dtype::F32 => "<f4",
            Dtype::F64 => "<f8",
        };
        (d, lp_shape.to_vec())
    };

    let shape_tuple = match out_shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", out_shape[0]),
        _ => {
            let parts: Vec<String> = out_shape.iter().map(usize::to_string).collect();
            format!("({})", parts.join(", "))
        }
    };

    let dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_tuple}, }}");
    // Pad header + preamble to a multiple of 64 bytes ending with '\n'.
    let v1_total_unaligned = 10 + dict.len() + 1;
    let v1_padded_total = v1_total_unaligned.div_ceil(64) * 64;
    let v1_hdr_len = v1_padded_total - 10;

    let mut header_buf = Vec::new();
    if let Ok(hdr_u16) = u16::try_from(v1_hdr_len) {
        header_buf.extend_from_slice(NPY_MAGIC);
        header_buf.extend_from_slice(&[1, 0]);
        header_buf.extend_from_slice(&hdr_u16.to_le_bytes());
        header_buf.extend_from_slice(dict.as_bytes());
        header_buf.resize(10 + v1_hdr_len - 1, b' ');
        header_buf.push(b'\n');
    } else {
        let v2_total_unaligned = 12 + dict.len() + 1;
        let v2_padded_total = v2_total_unaligned.div_ceil(64) * 64;
        let v2_hdr_len = v2_padded_total - 12;
        let hdr_u32 =
            u32::try_from(v2_hdr_len).map_err(|_| "npy v2 header length overflow".to_string())?;
        header_buf.extend_from_slice(NPY_MAGIC);
        header_buf.extend_from_slice(&[2, 0]);
        header_buf.extend_from_slice(&hdr_u32.to_le_bytes());
        header_buf.extend_from_slice(dict.as_bytes());
        header_buf.resize(12 + v2_hdr_len - 1, b' ');
        header_buf.push(b'\n');
    }

    writer
        .write_all(&header_buf)
        .and_then(|()| writer.write_all(payload))
        .map_err(|e| format!("failed to write .npy output: {e}"))
}

fn parse_bool_field(hdr: &str, key: &str) -> Option<bool> {
    let pos = hdr.find(key)?;
    let rest = &hdr[pos + key.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if after.starts_with("True") {
        Some(true)
    } else if after.starts_with("False") {
        Some(false)
    } else {
        None
    }
}

fn extract_quoted_field(hdr: &str, key: &str) -> Option<String> {
    let pos = hdr.find(key)?;
    let rest = &hdr[pos + key.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let quote = after.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let inner = &after[1..];
    let end = inner.find(quote)?;
    Some(inner[..end].to_string())
}

fn extract_shape(hdr: &str) -> Option<Vec<usize>> {
    let pos = hdr.find("'shape'").or_else(|| hdr.find("\"shape\""))?;
    let rest = &hdr[pos + 7..];
    let lparen = rest.find('(')?;
    let rparen = rest[lparen + 1..].find(')')?;
    let inside = &rest[lparen + 1..lparen + 1 + rparen];
    let mut shape = Vec::new();
    for part in inside.split(',') {
        let t = part.trim();
        if !t.is_empty() {
            shape.push(t.parse::<usize>().ok()?);
        }
    }
    Some(shape)
}
