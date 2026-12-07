use lpcodec_lab::Dtype;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct NpyArray {
    /// Underlying real scalar dtype (for complex arrays: `F32` for `complex64`, `F64` for `complex128`).
    pub dtype: Dtype,
    pub is_complex: bool,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

/// Minimal NumPy `.npy` (v1.0 / v2.0 / v3.0) reader for C-contiguous little-endian arrays
/// (including `complex64` `<c8` and `complex128` `<c16`).
pub fn read_npy(path: &Path) -> Result<NpyArray, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(format!("not a .npy file: {}", path.display()));
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err("truncated npy v2 header".into());
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        _ => return Err(format!("unsupported npy version {major}")),
    };
    let data_start = hdr_start + hdr_len;
    if data_start > bytes.len() {
        return Err("truncated npy header body".into());
    }
    let hdr = std::str::from_utf8(&bytes[hdr_start..data_start])
        .map_err(|e| format!("invalid utf8 header: {e}"))?;

    let descr = extract_quoted_field(hdr, "'descr'")
        .ok_or_else(|| format!("missing descr in {hdr}"))?;
    let (dtype, is_complex) = match descr.as_str() {
        "<c8" | "c8" | "complex64" => (Dtype::F32, true),
        "<c16" | "c16" | "complex128" => (Dtype::F64, true),
        _ => {
            let dt = Dtype::from_numpy_name(&descr)
                .ok_or_else(|| format!("unsupported numpy dtype: {descr}"))?;
            (dt, false)
        }
    };

    if hdr.contains("'fortran_order': True") {
        return Err("Fortran-order .npy arrays are not supported".into());
    }

    let shape = extract_shape(hdr).ok_or_else(|| format!("missing shape in {hdr}"))?;
    let elem_bytes = dtype.byte_width() * if is_complex { 2 } else { 1 };
    let expected = shape.iter().product::<usize>() * elem_bytes;
    let payload = &bytes[data_start..];
    if payload.len() != expected {
        return Err(format!(
            "npy payload length mismatch for {}: expected {expected}, got {}",
            path.display(),
            payload.len()
        ));
    }

    Ok(NpyArray {
        dtype,
        is_complex,
        shape,
        data: payload.to_vec(),
    })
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
    let pos = hdr.find("'shape'")?;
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
