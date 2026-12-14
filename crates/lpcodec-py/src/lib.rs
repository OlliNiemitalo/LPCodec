#![forbid(unsafe_code)]

//! PyO3 bindings exposing the Verus-verified `lpcodec` core (`LPCodec1`) to Python.

use std::borrow::Cow;

use lpcodec::{
    BoxPartialDecodePlan, ChunkDirectory, DecodeOutputSpec, DimPlan, DitherMode, Dtype, Effort,
    EncodeConfig, EncodeStats, InvalidMapEntryPolicy, LpcodecError, MAGIC,
    MAX_PARTIAL_DECODE_REQS, NodataValue, OrderStrategy, PartialDecodePlan, RoundingMode,
    Tolerance, cast_raw_element, decode_array_as_with_threads, decode_array_with_threads,
    decode_one_subchunk, derive_chunk_key, encode_array, encode_array_heteroscedastic_with_policy,
    encode_array_noise_sigma_map_with_policy, gather_box_partial_decode_as_with_threads,
    gather_box_partial_decode_with_threads, gather_partial_decode_as_with_threads,
    gather_partial_decode_with_threads, pack_key_u128, parse_chunk_directory,
    parse_chunk_directory_prefix, plan_box_partial_decode, plan_partial_decode,
    reencode_preserving_dither,
};
use pyo3::buffer::PyBuffer;
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PySequence};

/// Zarr v3 codec identifier for the frozen `LPCodec1` bitstream (matches `crates/lpcodec-zarrs`).
pub const LPCODEC_V3_NAME: &str = "lpcodec";
/// URI alias for `LPCodec1` in Zarr v3 metadata (matches `crates/lpcodec-zarrs`).
pub const LPCODEC_V3_URI: &str = "https://github.com/OlliNiemitalo/LPCodec#lpcodec-v1";

create_exception!(
    _lpcodec,
    TruncatedInputError,
    PyValueError,
    "Raised when an LPCodec1 byte slice or HTTP Range prefix ends before the header/directory completes."
);

fn map_lpcodec_err(err: LpcodecError) -> PyErr {
    match err {
        LpcodecError::TruncatedInput => TruncatedInputError::new_err(err.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn parse_dtype(name: &str) -> PyResult<Dtype> {
    match name {
        "int8" | "i8" => Ok(Dtype::I8),
        "uint8" | "u8" => Ok(Dtype::U8),
        "int16" | "i16" => Ok(Dtype::I16),
        "uint16" | "u16" => Ok(Dtype::U16),
        "int32" | "i32" => Ok(Dtype::I32),
        "uint32" | "u32" => Ok(Dtype::U32),
        "int64" | "i64" => Ok(Dtype::I64),
        "uint64" | "u64" => Ok(Dtype::U64),
        "float16" | "f16" => Ok(Dtype::F16),
        "bfloat16" | "bf16" => Ok(Dtype::BF16),
        "float32" | "f32" => Ok(Dtype::F32),
        "float64" | "f64" => Ok(Dtype::F64),
        other => Err(PyValueError::new_err(format!(
            "unsupported LPCodec dtype: {other:?}"
        ))),
    }
}

fn dtype_to_name(dtype: Dtype) -> &'static str {
    match dtype {
        Dtype::I8 => "int8",
        Dtype::U8 => "uint8",
        Dtype::I16 => "int16",
        Dtype::U16 => "uint16",
        Dtype::I32 => "int32",
        Dtype::U32 => "uint32",
        Dtype::I64 => "int64",
        Dtype::U64 => "uint64",
        Dtype::F16 => "float16",
        Dtype::BF16 => "bfloat16",
        Dtype::F32 => "float32",
        Dtype::F64 => "float64",
    }
}

fn parse_effort(name: &str) -> PyResult<Effort> {
    match name {
        "fast" => Ok(Effort::Fast),
        "default" => Ok(Effort::Default),
        "best" => Ok(Effort::Best),
        other => Err(PyValueError::new_err(format!(
            "invalid effort {other:?}: expected 'fast', 'default', or 'best'"
        ))),
    }
}

fn parse_tolerance(
    mode: &str,
    param_a: Option<f64>,
    param_b: Option<f64>,
    keepbits: Option<u32>,
) -> PyResult<Tolerance> {
    match mode {
        "lossless" => Ok(Tolerance::Lossless),
        "absolute" => {
            let max_error = param_a
                .ok_or_else(|| PyValueError::new_err("absolute tolerance requires max_error"))?;
            if !max_error.is_finite() || max_error < 0.0 {
                return Err(PyValueError::new_err(
                    "absolute max_error must be finite and >= 0",
                ));
            }
            Ok(Tolerance::Absolute { max_error })
        }
        "relative_keepbits" => {
            let kb = keepbits.ok_or_else(|| {
                PyValueError::new_err("relative_keepbits tolerance requires keepbits")
            })?;
            Ok(Tolerance::Relative { keepbits: kb })
        }
        "relative_max_error" => {
            let max_rel = param_a.ok_or_else(|| {
                PyValueError::new_err("relative_max_error tolerance requires max_rel_error")
            })?;
            if !max_rel.is_finite() || max_rel <= 0.0 {
                return Err(PyValueError::new_err(
                    "relative max_rel_error must be finite and > 0",
                ));
            }
            Ok(Tolerance::relative_max_error(max_rel))
        }
        "relative_db" => {
            let max_db = param_a
                .ok_or_else(|| PyValueError::new_err("relative_db tolerance requires max_error_db"))?;
            if !max_db.is_finite() || max_db <= 0.0 {
                return Err(PyValueError::new_err(
                    "relative max_error_db must be finite and > 0",
                ));
            }
            Ok(Tolerance::relative_db(max_db))
        }
        "cf_physical_error" => {
            let phys = param_a.ok_or_else(|| {
                PyValueError::new_err("cf_physical_error tolerance requires phys_max_error")
            })?;
            let scale_factor = param_b.ok_or_else(|| {
                PyValueError::new_err("cf_physical_error tolerance requires scale_factor")
            })?;
            if !phys.is_finite() || phys < 0.0 || !scale_factor.is_finite() || scale_factor == 0.0 {
                return Err(PyValueError::new_err(
                    "cf_physical_error requires finite phys_max_error >= 0 and non-zero finite scale_factor",
                ));
            }
            Ok(Tolerance::from_cf_physical_error(phys, scale_factor))
        }
        "scale_offset_error" => {
            let phys = param_a.ok_or_else(|| {
                PyValueError::new_err("scale_offset_error tolerance requires phys_max_error")
            })?;
            let scale = param_b
                .ok_or_else(|| PyValueError::new_err("scale_offset_error tolerance requires scale"))?;
            if !phys.is_finite() || phys < 0.0 || !scale.is_finite() || scale == 0.0 {
                return Err(PyValueError::new_err(
                    "scale_offset_error requires finite phys_max_error >= 0 and non-zero finite scale",
                ));
            }
            Ok(Tolerance::from_scale_offset_error(phys, scale))
        }
        "noise_sigma" => {
            let noise_sigma = param_a.ok_or_else(|| {
                PyValueError::new_err("noise_sigma tolerance requires noise_sigma")
            })?;
            let factor = param_b
                .ok_or_else(|| PyValueError::new_err("noise_sigma tolerance requires factor"))?;
            if !noise_sigma.is_finite()
                || noise_sigma < 0.0
                || !factor.is_finite()
                || factor < 0.0
            {
                return Err(PyValueError::new_err(
                    "noise_sigma and factor must be finite and >= 0",
                ));
            }
            Ok(Tolerance::from_noise_sigma(noise_sigma, factor))
        }
        other => Err(PyValueError::new_err(format!(
            "invalid tolerance mode: {other:?}"
        ))),
    }
}

fn parse_dither(mode: &str, key: Option<[u32; 4]>) -> PyResult<DitherMode> {
    match mode {
        "none" => Ok(DitherMode::None),
        "auto" => Ok(DitherMode::Auto),
        "auto_with_relative" => Ok(DitherMode::AutoWithRelative),
        "seeded" => {
            let k = key.ok_or_else(|| PyValueError::new_err("seeded dither requires 4-word key"))?;
            Ok(DitherMode::Seeded(k))
        }
        "seeded_with_relative" => {
            let k = key.ok_or_else(|| {
                PyValueError::new_err("seeded_with_relative dither requires 4-word key")
            })?;
            Ok(DitherMode::SeededWithRelative(k))
        }
        other => Err(PyValueError::new_err(format!(
            "invalid dither mode: {other:?}"
        ))),
    }
}

fn parse_invalid_map_policy(name: &str) -> PyResult<InvalidMapEntryPolicy> {
    match name {
        "error" => Ok(InvalidMapEntryPolicy::Error),
        "lossless" => Ok(InvalidMapEntryPolicy::Lossless),
        other => Err(PyValueError::new_err(format!(
            "invalid nan_sigma_policy {other:?}: expected 'error' or 'lossless'"
        ))),
    }
}

fn parse_nodata(kind: &str, bits: u64, dtype: Dtype) -> PyResult<NodataValue> {
    match kind {
        "none" => Ok(NodataValue::None),
        "float_nan" => {
            if !dtype.is_float() {
                return Err(PyValueError::new_err(
                    "nodata kind 'float_nan' is only valid for floating-point dtypes",
                ));
            }
            Ok(NodataValue::FloatNaN)
        }
        "bits" => Ok(NodataValue::Bits(bits)),
        other => Err(PyValueError::new_err(format!(
            "invalid nodata kind {other:?}: expected 'none', 'float_nan', or 'bits'"
        ))),
    }
}

fn unpack_u128_key(seed: u128) -> [u32; 4] {
    [
        seed as u32,
        (seed >> 32) as u32,
        (seed >> 64) as u32,
        (seed >> 96) as u32,
    ]
}

fn compute_tile_coords(origin: &[usize], clamped_sc: &[usize]) -> Vec<usize> {
    origin
        .iter()
        .zip(clamped_sc.iter())
        .map(|(&o, &sc)| o.checked_div(sc).unwrap_or(0))
        .collect()
}

fn fresh_stochastic_seed() -> [u32; 4] {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    static BASE_KEY: OnceLock<[u64; 2]> = OnceLock::new();
    static CALL_NONCE: AtomicU64 = AtomicU64::new(1);

    let base = *BASE_KEY.get_or_init(|| {
        let s0 = RandomState::new();
        let s1 = RandomState::new();
        let mut h0 = s0.build_hasher();
        h0.write_u64(0x243F_6A88_85A3_08D3);
        let mut h1 = s1.build_hasher();
        h1.write_u64(0x1319_8A2E_0370_7344);
        [h0.finish(), h1.finish()]
    });
    let nonce = CALL_NONCE.fetch_add(1, Ordering::Relaxed);
    let lo = base[0] ^ nonce.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let hi = base[1] ^ nonce.rotate_left(29).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    unpack_u128_key(((hi as u128) << 64) | (lo as u128))
}

fn parse_rounding_mode(rounding: &str, rounding_seed: Option<u128>) -> PyResult<RoundingMode> {
    match rounding {
        "nearest_even" => {
            if rounding_seed.is_some() {
                return Err(PyValueError::new_err(
                    "rounding_seed is only valid when rounding == 'stochastic'",
                ));
            }
            Ok(RoundingMode::NearestEven)
        }
        "truncate" => {
            if rounding_seed.is_some() {
                return Err(PyValueError::new_err(
                    "rounding_seed is only valid when rounding == 'stochastic'",
                ));
            }
            Ok(RoundingMode::Truncate)
        }
        "stochastic" => {
            let seed = match rounding_seed {
                Some(s) => unpack_u128_key(s),
                None => fresh_stochastic_seed(),
            };
            Ok(RoundingMode::Stochastic { seed })
        }
        other => Err(PyValueError::new_err(format!(
            "invalid rounding mode {other:?}: expected 'nearest_even', 'truncate', or 'stochastic'"
        ))),
    }
}

fn build_decode_spec(
    default_dtype: Dtype,
    out_dtype: Option<&str>,
    rounding: &str,
    rounding_seed: Option<u128>,
    saturate_overflow: bool,
    nodata_to_nan: bool,
) -> PyResult<DecodeOutputSpec> {
    let dt = match out_dtype {
        Some(s) => parse_dtype(s)?,
        None => default_dtype,
    };
    let rm = parse_rounding_mode(rounding, rounding_seed)?;
    Ok(DecodeOutputSpec {
        out_dtype: dt,
        rounding: rm,
        saturate_overflow,
        nodata_to_nan,
    })
}

fn read_standalone_sc_dither_key(sc_bytes: &[u8]) -> Option<u128> {
    if sc_bytes.len() >= 36 && sc_bytes[0] == 0xA6 {
        let mut raw = [0u8; 16];
        raw.copy_from_slice(&sc_bytes[4..20]);
        Some(u128::from_le_bytes(raw))
    } else {
        None
    }
}

fn resolve_worker_threads(num_threads: usize) -> usize {
    if num_threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        num_threads
    }
}

/// Extract read-only bytes from `bytes` (zero-copy) or any Python buffer-protocol object.
fn extract_bytes<'a, 'py>(py: Python<'py>, obj: &'a Bound<'py, PyAny>) -> PyResult<Cow<'a, [u8]>> {
    if let Ok(b) = obj.cast::<PyBytes>() {
        return Ok(Cow::Borrowed(b.as_bytes()));
    }
    let buf = PyBuffer::<u8>::get(obj)?;
    let vec = buf.to_vec(py)?;
    Ok(Cow::Owned(vec))
}

/// Diagnostic statistics returned by `encode_with_stats()` and `reencode_with_stats()`.
#[pyclass(name = "EncodeStats", frozen, from_py_object)]
#[derive(Clone, Debug)]
struct PyEncodeStats {
    /// Chosen axis permutation across the ND chunk.
    #[pyo3(get)]
    perm: Vec<usize>,
    /// Consecutive axis flatten-group sizes in `perm`.
    #[pyo3(get)]
    groups: Vec<usize>,
    /// Sub-chunk tile shape used to partition the chunk.
    #[pyo3(get)]
    subchunk_shape: Vec<usize>,
    /// Total number of sub-chunks in the encoded chunk.
    #[pyo3(get)]
    num_subchunks: usize,
    /// Number of sub-chunks encoded with `SC_MODE_ALL_NODATA`.
    #[pyo3(get)]
    mode_all_nodata: usize,
    /// Number of sub-chunks encoded with `SC_MODE_CONSTANT`.
    #[pyo3(get)]
    mode_constant: usize,
    /// Number of sub-chunks encoded with `SC_MODE_RAW` fallback.
    #[pyo3(get)]
    mode_raw: usize,
    /// Number of sub-chunks encoded with `SC_MODE_LP` linear prediction.
    #[pyo3(get)]
    mode_lp: usize,
    /// Number of sub-chunks emitted with `SC_TAG_DITHERED` (`0xA6`) active subtractive dithering.
    #[pyo3(get)]
    mode_dithered: usize,
    /// 128-bit chunk-level `Threefry-4x32-12` dither key when subtractive dithering was active, else `None`.
    #[pyo3(get)]
    dither_chunk_key: Option<u128>,
}

impl From<EncodeStats> for PyEncodeStats {
    fn from(s: EncodeStats) -> Self {
        let dither_chunk_key = s.dither_chunk_key_u128();
        Self {
            perm: s.chosen_plan.perm().to_vec(),
            groups: s.chosen_plan.groups().to_vec(),
            subchunk_shape: s.subchunk_shape,
            num_subchunks: s.num_subchunks,
            mode_all_nodata: s.mode_all_nodata,
            mode_constant: s.mode_constant,
            mode_raw: s.mode_raw,
            mode_lp: s.mode_lp,
            mode_dithered: s.mode_dithered,
            dither_chunk_key,
        }
    }
}

#[pymethods]
impl PyEncodeStats {
    fn __repr__(&self) -> String {
        format!(
            "EncodeStats(perm={:?}, groups={:?}, subchunk_shape={:?}, num_subchunks={}, mode_all_nodata={}, mode_constant={}, mode_raw={}, mode_lp={}, mode_dithered={})",
            self.perm,
            self.groups,
            self.subchunk_shape,
            self.num_subchunks,
            self.mode_all_nodata,
            self.mode_constant,
            self.mode_raw,
            self.mode_lp,
            self.mode_dithered
        )
    }
}

/// Parsed `LPCodec1` chunk header and byte-aligned sub-chunk directory metadata.
#[pyclass(name = "ChunkDirectory", frozen)]
struct PyChunkDirectory {
    inner: ChunkDirectory,
}

#[pymethods]
impl PyChunkDirectory {
    /// Canonical NumPy-style scalar dtype string (e.g. `"int16"`, `"float32"`).
    #[getter]
    fn dtype(&self) -> &'static str {
        dtype_to_name(self.inner.dtype())
    }

    /// Scalar element width in bytes (`1`, `2`, `4`, or `8`).
    #[getter]
    fn byte_width(&self) -> usize {
        self.inner.dtype().byte_width()
    }

    /// Logical ND array shape encoded in the chunk header.
    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.shape().to_vec()
    }

    /// Raw sub-chunk shape stored in the chunk header.
    #[getter]
    fn sc_shape(&self) -> Vec<usize> {
        self.inner.sc_shape().to_vec()
    }

    /// Effective sub-chunk shape clamped to `[1 .. shape[d]]` along each axis.
    #[getter]
    fn clamped_sc(&self) -> Vec<usize> {
        self.inner.clamped_sc().to_vec()
    }

    /// Number of sub-chunk tiles along each axis (`ceil(shape[d] / clamped_sc[d])`).
    #[getter]
    fn grid_dims(&self) -> Vec<usize> {
        self.inner.grid_dims().to_vec()
    }

    /// Axis permutation stored in the chunk header.
    #[getter]
    fn perm(&self) -> Vec<usize> {
        self.inner.plan().perm().to_vec()
    }

    /// Flatten-group sizes stored in the chunk header.
    #[getter]
    fn groups(&self) -> Vec<usize> {
        self.inner.plan().groups().to_vec()
    }

    /// Total number of scalar elements in the chunk.
    #[getter]
    fn num_elems(&self) -> usize {
        self.inner.num_elems()
    }

    /// Total number of byte-aligned sub-chunks in the chunk.
    #[getter]
    fn num_subchunks(&self) -> usize {
        self.inner.sc_lens().len()
    }

    /// Byte offset where sub-chunk 0 payload begins.
    #[getter]
    fn data_offset(&self) -> usize {
        self.inner.data_offset()
    }

    /// Compressed byte lengths of each sub-chunk when `num_subchunks > 1` (empty when `num_subchunks <= 1`).
    #[getter]
    fn sc_lens(&self) -> Vec<usize> {
        self.inner.sc_lens().to_vec()
    }

    /// Nodata sentinel kind (`"none"`, `"bits"`, or `"float_nan"`).
    #[getter]
    fn nodata_kind(&self) -> &'static str {
        match self.inner.nodata() {
            NodataValue::None => "none",
            NodataValue::Bits(_) => "bits",
            NodataValue::FloatNaN => "float_nan",
        }
    }

    /// Raw sentinel bit pattern when `nodata_kind == "bits"`, else `None`.
    #[getter]
    fn nodata_bits(&self) -> Option<u64> {
        match self.inner.nodata() {
            NodataValue::Bits(b) => Some(b),
            _ => None,
        }
    }

    /// Extract per-subchunk 128-bit `SC_TAG_DITHERED` (`0xA6`) keys (`int` or `None` per sub-chunk) without decoding payloads.
    fn subchunk_dither_keys<'py>(
        &self,
        py: Python<'py>,
        encoded: &Bound<'py, PyAny>,
    ) -> PyResult<Vec<Option<u128>>> {
        let raw = extract_bytes(py, encoded)?;
        let keys = self
            .inner
            .subchunk_dither_keys(raw.as_ref())
            .map_err(map_lpcodec_err)?;
        Ok(keys.into_iter().map(|opt| opt.map(pack_key_u128)).collect())
    }

    fn __repr__(&self) -> String {
        format!(
            "ChunkDirectory(dtype={:?}, shape={:?}, sc_shape={:?}, num_subchunks={}, data_offset={})",
            self.dtype(),
            self.inner.shape(),
            self.inner.sc_shape(),
            self.inner.sc_lens().len(),
            self.inner.data_offset()
        )
    }
}

/// Verified byte-range plan for decoding arbitrary linear `(start_elem, len_elems)` element spans.
#[pyclass(name = "PartialDecodePlan", frozen)]
struct PyPartialDecodePlan {
    inner: PartialDecodePlan,
}

#[pymethods]
impl PyPartialDecodePlan {
    /// Number of requested linear element spans in this plan.
    #[getter]
    fn num_reqs(&self) -> usize {
        self.inner.num_reqs()
    }

    /// Sorted, deduplicated indices of sub-chunks intersected by the requested spans.
    #[getter]
    fn tile_ids(&self) -> Vec<usize> {
        self.inner.tile_ids().to_vec()
    }

    /// Byte `(offset, length_or_none)` ranges in the chunk object for each entry in `tile_ids`.
    #[getter]
    fn tile_byte_ranges(&self) -> Vec<(u64, Option<u64>)> {
        self.inner.tile_byte_ranges().to_vec()
    }

    /// Total compressed bytes across all intersecting sub-chunks (`None` when a single-tile chunk omits its directory length).
    #[getter]
    fn total_bytes(&self) -> Option<u64> {
        self.inner.total_bytes()
    }

    fn __repr__(&self) -> String {
        format!(
            "PartialDecodePlan(num_reqs={}, num_tiles={})",
            self.inner.num_reqs(),
            self.inner.tile_ids().len()
        )
    }
}

/// Verified byte-range plan for decoding an ND axis-aligned bounding box `[box_start .. box_start + box_shape)`.
#[pyclass(name = "BoxPartialDecodePlan", frozen)]
struct PyBoxPartialDecodePlan {
    inner: BoxPartialDecodePlan,
}

#[pymethods]
impl PyBoxPartialDecodePlan {
    /// Total scalar elements in the requested ND bounding box.
    #[getter]
    fn num_elems(&self) -> usize {
        self.inner.num_elems()
    }

    /// Starting element coordinates of the requested ND bounding box.
    #[getter]
    fn box_start(&self) -> Vec<usize> {
        self.inner.box_start().to_vec()
    }

    /// Shape of the requested ND bounding box along each axis.
    #[getter]
    fn box_shape(&self) -> Vec<usize> {
        self.inner.box_shape().to_vec()
    }

    /// Sorted, deduplicated indices of sub-chunks intersected by the bounding box.
    #[getter]
    fn tile_ids(&self) -> Vec<usize> {
        self.inner.tile_ids().to_vec()
    }

    /// Byte `(offset, length_or_none)` ranges in the chunk object for each entry in `tile_ids`.
    #[getter]
    fn tile_byte_ranges(&self) -> Vec<(u64, Option<u64>)> {
        self.inner.tile_byte_ranges().to_vec()
    }

    /// Total compressed bytes across all intersecting sub-chunks (`None` when a single-tile chunk omits its directory length).
    #[getter]
    fn total_bytes(&self) -> Option<u64> {
        self.inner.total_bytes()
    }

    /// Clipped ND shapes of each intersecting sub-chunk in `tile_ids`.
    #[getter]
    fn tile_clipped_shapes(&self) -> Vec<Vec<usize>> {
        self.inner.tile_clipped_shapes().to_vec()
    }

    /// Return `(tile_id, tile_coords, tile_origin, tile_shape, chunk_start, box_offset, overlap_shape)`
    /// for slot `slot_idx` in `0..len(tile_ids)`.
    #[allow(clippy::type_complexity)]
    fn tile_overlap(
        &self,
        dir: &PyChunkDirectory,
        slot_idx: usize,
    ) -> PyResult<(
        usize,
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
    )> {
        let ov = self
            .inner
            .tile_overlap(&dir.inner, slot_idx)
            .map_err(map_lpcodec_err)?;
        let tile_coords = compute_tile_coords(&ov.tile_origin, dir.inner.clamped_sc());
        let chunk_start: Vec<usize> = ov
            .tile_origin
            .iter()
            .zip(ov.tile_local_origin.iter())
            .map(|(&o, &lo)| o + lo)
            .collect();
        Ok((
            ov.tile_index,
            tile_coords,
            ov.tile_origin,
            ov.tile_shape,
            chunk_start,
            ov.box_local_origin,
            ov.overlap_shape,
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "BoxPartialDecodePlan(num_elems={}, num_tiles={}, box_start={:?}, box_shape={:?})",
            self.inner.num_elems(),
            self.inner.tile_ids().len(),
            self.inner.box_start(),
            self.inner.box_shape(),
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    data,
    dtype,
    shape,
    *,
    effort = "default",
    tolerance_mode = "lossless",
    tolerance_param_a = None,
    tolerance_param_b = None,
    tolerance_keepbits = None,
    nodata_kind = "none",
    nodata_bits = 0,
    subchunk_target_elems = 16384,
    subchunk_shape = None,
    max_subchunk_shape = None,
    dim_order = None,
    dither_mode = "auto",
    dither_key = None,
    preserve_signed_zero = true,
    preserve_zero_in_lossy = true,
    exact_special_bits = None,
    num_threads = 0,
    max_error_map_f64_le = None,
    max_error_map_shape = None,
    noise_sigma_map_f64_le = None,
    noise_sigma_map_shape = None,
    noise_sigma_step_over_sigma = None,
    nan_sigma_policy = "error",
))]
#[allow(clippy::too_many_arguments)]
fn encode_bytes<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    dtype: &str,
    shape: Vec<usize>,
    effort: &str,
    tolerance_mode: &str,
    tolerance_param_a: Option<f64>,
    tolerance_param_b: Option<f64>,
    tolerance_keepbits: Option<u32>,
    nodata_kind: &str,
    nodata_bits: u64,
    subchunk_target_elems: usize,
    subchunk_shape: Option<Vec<usize>>,
    max_subchunk_shape: Option<Vec<usize>>,
    dim_order: Option<Vec<usize>>,
    dither_mode: &str,
    dither_key: Option<[u32; 4]>,
    preserve_signed_zero: bool,
    preserve_zero_in_lossy: bool,
    exact_special_bits: Option<u64>,
    num_threads: usize,
    max_error_map_f64_le: Option<&Bound<'py, PyAny>>,
    max_error_map_shape: Option<Vec<usize>>,
    noise_sigma_map_f64_le: Option<&Bound<'py, PyAny>>,
    noise_sigma_map_shape: Option<Vec<usize>>,
    noise_sigma_step_over_sigma: Option<f64>,
    nan_sigma_policy: &str,
) -> PyResult<(Bound<'py, PyBytes>, PyEncodeStats)> {
    let dt = parse_dtype(dtype)?;
    let eff = parse_effort(effort)?;
    let map_policy = parse_invalid_map_policy(nan_sigma_policy)?;
    let base_tol = parse_tolerance(
        tolerance_mode,
        tolerance_param_a,
        tolerance_param_b,
        tolerance_keepbits,
    )?;
    let tol = if !preserve_signed_zero && dt.is_float() {
        match base_tol {
            Tolerance::Lossless => Tolerance::LosslessUnsignedZero,
            Tolerance::Relative { keepbits } => Tolerance::RelativeUnsignedZero { keepbits },
            other => other,
        }
    } else {
        base_tol
    };
    let dither = parse_dither(dither_mode, dither_key)?;
    let nodata = parse_nodata(nodata_kind, nodata_bits, dt)?;
    if subchunk_target_elems == 0 {
        return Err(PyValueError::new_err("subchunk_target_elems must be >= 1"));
    }
    if let Some(ref sc) = subchunk_shape {
        if sc.len() != shape.len() {
            return Err(PyValueError::new_err(format!(
                "subchunk_shape length {} does not match shape dimensionality {}",
                sc.len(),
                shape.len()
            )));
        }
        if sc.contains(&0) {
            return Err(PyValueError::new_err(
                "subchunk_shape entries must be >= 1",
            ));
        }
    }
    if let Some(ref msc) = max_subchunk_shape
        && msc.len() != shape.len()
    {
        return Err(PyValueError::new_err(format!(
            "max_subchunk_shape length {} does not match shape dimensionality {}",
            msc.len(),
            shape.len()
        )));
    }

    let mut cfg = EncodeConfig::with_effort(eff);
    cfg.tolerance = tol;
    cfg.nodata = nodata;
    cfg.dither = dither;
    cfg.preserve_signed_zero = Some(preserve_signed_zero);
    cfg.preserve_zero_in_lossy = preserve_zero_in_lossy;
    cfg.exact_special_bits = exact_special_bits;
    cfg.subchunk_target_elems = subchunk_target_elems;
    cfg.subchunk_shape = subchunk_shape;
    cfg.max_subchunk_shape = max_subchunk_shape;
    cfg.num_threads = num_threads;
    if let Some(perm) = dim_order {
        let plan = DimPlan::from_perm(perm).map_err(map_lpcodec_err)?;
        if plan.perm().len() != shape.len() {
            return Err(PyValueError::new_err(format!(
                "dim_order length {} does not match shape dimensionality {}",
                plan.perm().len(),
                shape.len()
            )));
        }
        cfg.order_strategy = OrderStrategy::Fixed(plan);
    }

    let raw = extract_bytes(py, data)?;
    if max_error_map_f64_le.is_some() && noise_sigma_map_f64_le.is_some() {
        return Err(PyValueError::new_err(
            "specify at most one of max_error_map_f64_le or noise_sigma_map_f64_le",
        ));
    }
    let (encoded, stats) = if let Some(err_obj) = max_error_map_f64_le {
        let err_raw = extract_bytes(py, err_obj)?;
        let err_sh = max_error_map_shape.as_deref().unwrap_or(&shape);
        py.detach(|| {
            encode_array_heteroscedastic_with_policy(
                raw.as_ref(),
                dt,
                &shape,
                &cfg,
                err_raw.as_ref(),
                err_sh,
                map_policy,
            )
        })
        .map_err(map_lpcodec_err)?
    } else if let Some(sig_obj) = noise_sigma_map_f64_le {
        let step_over_sigma = noise_sigma_step_over_sigma.unwrap_or(1.0);
        let sig_raw = extract_bytes(py, sig_obj)?;
        let sig_sh = noise_sigma_map_shape.as_deref().unwrap_or(&shape);
        py.detach(|| {
            encode_array_noise_sigma_map_with_policy(
                raw.as_ref(),
                dt,
                &shape,
                &cfg,
                sig_raw.as_ref(),
                sig_sh,
                step_over_sigma,
                map_policy,
            )
        })
        .map_err(map_lpcodec_err)?
    } else {
        py.detach(|| encode_array(raw.as_ref(), dt, &shape, &cfg))
            .map_err(map_lpcodec_err)?
    };
    Ok((PyBytes::new(py, &encoded), PyEncodeStats::from(stats)))
}

#[pyfunction]
#[pyo3(signature = (
    encoded,
    max_elements = usize::MAX,
    num_threads = 0,
    out_dtype = None,
    rounding = "nearest_even",
    rounding_seed = None,
    saturate_overflow = false,
    nodata_to_nan = false,
))]
#[allow(clippy::too_many_arguments)]
fn decode_bytes<'py>(
    py: Python<'py>,
    encoded: &Bound<'py, PyAny>,
    max_elements: usize,
    num_threads: usize,
    out_dtype: Option<&str>,
    rounding: &str,
    rounding_seed: Option<u128>,
    saturate_overflow: bool,
    nodata_to_nan: bool,
) -> PyResult<(String, Vec<usize>, Bound<'py, PyByteArray>)> {
    let raw = extract_bytes(py, encoded)?;
    let use_default = out_dtype.is_none()
        && rounding == "nearest_even"
        && rounding_seed.is_none()
        && !saturate_overflow
        && !nodata_to_nan;
    let decoded = if use_default {
        py.detach(|| decode_array_with_threads(raw.as_ref(), max_elements, num_threads))
            .map_err(map_lpcodec_err)?
    } else {
        let rm = parse_rounding_mode(rounding, rounding_seed)?;
        let explicit_dt = out_dtype.map(parse_dtype).transpose()?;
        py.detach(|| {
            let dt = match explicit_dt {
                Some(d) => d,
                None => parse_chunk_directory(raw.as_ref(), max_elements)?.dtype(),
            };
            let spec = DecodeOutputSpec {
                out_dtype: dt,
                rounding: rm,
                saturate_overflow,
                nodata_to_nan,
            };
            decode_array_as_with_threads(raw.as_ref(), max_elements, num_threads, spec)
        })
        .map_err(map_lpcodec_err)?
    };
    let dtype_name = dtype_to_name(decoded.dtype).to_string();
    Ok((
        dtype_name,
        decoded.shape,
        PyByteArray::new(py, &decoded.data),
    ))
}

#[pyfunction]
#[pyo3(signature = (encoded, max_elements = usize::MAX))]
fn py_parse_chunk_directory<'py>(
    py: Python<'py>,
    encoded: &Bound<'py, PyAny>,
    max_elements: usize,
) -> PyResult<PyChunkDirectory> {
    let raw = extract_bytes(py, encoded)?;
    let dir = py
        .detach(|| parse_chunk_directory(raw.as_ref(), max_elements))
        .map_err(map_lpcodec_err)?;
    Ok(PyChunkDirectory { inner: dir })
}

#[pyfunction]
#[pyo3(signature = (prefix, max_elements = usize::MAX))]
fn py_parse_chunk_directory_prefix<'py>(
    py: Python<'py>,
    prefix: &Bound<'py, PyAny>,
    max_elements: usize,
) -> PyResult<PyChunkDirectory> {
    let raw = extract_bytes(py, prefix)?;
    let dir = py
        .detach(|| parse_chunk_directory_prefix(raw.as_ref(), max_elements))
        .map_err(map_lpcodec_err)?;
    Ok(PyChunkDirectory { inner: dir })
}

/// Plan sub-chunk partial decode from a contiguous little-endian `uint64` coordinate buffer
/// of length `num_reqs * ndim * 8` bytes.
#[pyfunction]
fn py_plan_partial_decode<'py>(
    py: Python<'py>,
    dir: &PyChunkDirectory,
    num_reqs: usize,
    coords_u64_le: &Bound<'py, PyAny>,
) -> PyResult<PyPartialDecodePlan> {
    let raw = extract_bytes(py, coords_u64_le)?;
    let ndim = dir.inner.shape().len();
    let expected_coords = num_reqs
        .checked_mul(ndim)
        .ok_or_else(|| PyValueError::new_err("coordinate count overflow"))?;
    let expected_bytes = expected_coords
        .checked_mul(8)
        .ok_or_else(|| PyValueError::new_err("coordinate byte length overflow"))?;
    if raw.len() != expected_bytes {
        return Err(PyValueError::new_err(format!(
            "coords_u64_le byte length {} != expected {} ({} * {} * 8)",
            raw.len(),
            expected_bytes,
            num_reqs,
            ndim
        )));
    }
    let dir_ref = &dir.inner;
    let plan = py
        .detach(|| -> Result<PartialDecodePlan, String> {
            let mut coords = Vec::with_capacity(expected_coords);
            for &chunk in raw.as_chunks::<8>().0 {
                let v = u64::from_le_bytes(chunk);
                let idx = usize::try_from(v).map_err(|_| format!("coordinate {v} exceeds usize"))?;
                coords.push(idx);
            }
            plan_partial_decode(dir_ref, num_reqs, &coords).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)?;
    Ok(PyPartialDecodePlan { inner: plan })
}

#[pyfunction]
#[pyo3(signature = (
    dir,
    plan,
    fetched_tiles,
    *,
    num_threads = 0,
    out_dtype = None,
    rounding = "nearest_even",
    rounding_seed = None,
    saturate_overflow = false,
    nodata_to_nan = false,
))]
#[allow(clippy::too_many_arguments)]
fn py_gather_partial_decode<'py>(
    py: Python<'py>,
    dir: &PyChunkDirectory,
    plan: &PyPartialDecodePlan,
    fetched_tiles: &Bound<'py, PySequence>,
    num_threads: usize,
    out_dtype: Option<&str>,
    rounding: &str,
    rounding_seed: Option<u128>,
    saturate_overflow: bool,
    nodata_to_nan: bool,
) -> PyResult<(String, Bound<'py, PyByteArray>)> {
    let n = fetched_tiles.len()?;
    let mut items: Vec<Bound<'py, PyAny>> = Vec::with_capacity(n);
    for i in 0..n {
        items.push(fetched_tiles.get_item(i)?);
    }
    let mut cows: Vec<Cow<'_, [u8]>> = Vec::with_capacity(n);
    for item in &items {
        cows.push(extract_bytes(py, item)?);
    }
    let slices: Vec<&[u8]> = cows.iter().map(|c| c.as_ref()).collect();
    let dir_ref = &dir.inner;
    let plan_ref = &plan.inner;
    let use_default = out_dtype.is_none()
        && rounding == "nearest_even"
        && rounding_seed.is_none()
        && !saturate_overflow
        && !nodata_to_nan;
    let (res_dt, out) = if use_default {
        let bytes = py
            .detach(|| gather_partial_decode_with_threads(dir_ref, plan_ref, &slices, num_threads))
            .map_err(map_lpcodec_err)?;
        (dir_ref.dtype(), bytes)
    } else {
        let spec = build_decode_spec(
            dir_ref.dtype(),
            out_dtype,
            rounding,
            rounding_seed,
            saturate_overflow,
            nodata_to_nan,
        )?;
        let bytes = py
            .detach(|| {
                gather_partial_decode_as_with_threads(dir_ref, plan_ref, &slices, num_threads, spec)
            })
            .map_err(map_lpcodec_err)?;
        (spec.out_dtype, bytes)
    };
    Ok((
        dtype_to_name(res_dt).to_string(),
        PyByteArray::new(py, &out),
    ))
}

#[pyfunction]
fn py_plan_box_partial_decode(
    py: Python<'_>,
    dir: &PyChunkDirectory,
    box_start: Vec<usize>,
    box_shape: Vec<usize>,
) -> PyResult<PyBoxPartialDecodePlan> {
    let dir_ref = &dir.inner;
    let plan = py
        .detach(|| plan_box_partial_decode(dir_ref, &box_start, &box_shape))
        .map_err(map_lpcodec_err)?;
    Ok(PyBoxPartialDecodePlan { inner: plan })
}

#[pyfunction]
#[pyo3(signature = (
    dir,
    plan,
    fetched_tiles,
    *,
    num_threads = 0,
    out_dtype = None,
    rounding = "nearest_even",
    rounding_seed = None,
    saturate_overflow = false,
    nodata_to_nan = false,
))]
#[allow(clippy::too_many_arguments)]
fn py_gather_box_partial_decode<'py>(
    py: Python<'py>,
    dir: &PyChunkDirectory,
    plan: &PyBoxPartialDecodePlan,
    fetched_tiles: &Bound<'py, PySequence>,
    num_threads: usize,
    out_dtype: Option<&str>,
    rounding: &str,
    rounding_seed: Option<u128>,
    saturate_overflow: bool,
    nodata_to_nan: bool,
) -> PyResult<(String, Bound<'py, PyByteArray>)> {
    let n = fetched_tiles.len()?;
    let mut items: Vec<Bound<'py, PyAny>> = Vec::with_capacity(n);
    for i in 0..n {
        items.push(fetched_tiles.get_item(i)?);
    }
    let mut cows: Vec<Cow<'_, [u8]>> = Vec::with_capacity(n);
    for item in &items {
        cows.push(extract_bytes(py, item)?);
    }
    let slices: Vec<&[u8]> = cows.iter().map(|c| c.as_ref()).collect();
    let dir_ref = &dir.inner;
    let plan_ref = &plan.inner;
    let use_default = out_dtype.is_none()
        && rounding == "nearest_even"
        && rounding_seed.is_none()
        && !saturate_overflow
        && !nodata_to_nan;
    let (res_dt, out) = if use_default {
        let bytes = py
            .detach(|| {
                gather_box_partial_decode_with_threads(dir_ref, plan_ref, &slices, num_threads)
            })
            .map_err(map_lpcodec_err)?;
        (dir_ref.dtype(), bytes)
    } else {
        let spec = build_decode_spec(
            dir_ref.dtype(),
            out_dtype,
            rounding,
            rounding_seed,
            saturate_overflow,
            nodata_to_nan,
        )?;
        let bytes = py
            .detach(|| {
                gather_box_partial_decode_as_with_threads(
                    dir_ref,
                    plan_ref,
                    &slices,
                    num_threads,
                    spec,
                )
            })
            .map_err(map_lpcodec_err)?;
        (spec.out_dtype, bytes)
    };
    Ok((
        dtype_to_name(res_dt).to_string(),
        PyByteArray::new(py, &out),
    ))
}

type PyDecodedTileItem<'py> = (
    usize,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Option<u128>,
    Bound<'py, PyByteArray>,
);

/// Decode a batch of full sub-chunks `[start_tile .. min(start_tile + count, num_subchunks))`
/// without holding the GIL, parallelizing across `num_threads` when `count > 1`.
#[pyfunction]
#[pyo3(signature = (
    dir,
    encoded,
    start_tile,
    count,
    *,
    out_dtype = None,
    rounding = "nearest_even",
    rounding_seed = None,
    saturate_overflow = false,
    nodata_to_nan = false,
    num_threads = 0,
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn py_decode_tile_batch<'py>(
    py: Python<'py>,
    dir: &PyChunkDirectory,
    encoded: &Bound<'py, PyAny>,
    start_tile: usize,
    count: usize,
    out_dtype: Option<&str>,
    rounding: &str,
    rounding_seed: Option<u128>,
    saturate_overflow: bool,
    nodata_to_nan: bool,
    num_threads: usize,
) -> PyResult<(String, Vec<PyDecodedTileItem<'py>>)> {
    let raw = extract_bytes(py, encoded)?;
    let dir_ref = &dir.inner;
    let spec = build_decode_spec(
        dir_ref.dtype(),
        out_dtype,
        rounding,
        rounding_seed,
        saturate_overflow,
        nodata_to_nan,
    )?;
    let total_tiles = dir_ref.sc_lens().len();
    if start_tile >= total_tiles || count == 0 {
        return Ok((dtype_to_name(spec.out_dtype).to_string(), Vec::new()));
    }
    let end_tile = start_tile.saturating_add(count).min(total_tiles);
    let batch_len = end_tile - start_tile;
    let workers = resolve_worker_threads(num_threads).min(batch_len).max(1);

    type RawTileRes = Result<(usize, Vec<usize>, Vec<usize>, Vec<usize>, Option<u128>, Vec<u8>), LpcodecError>;
    let raw_slice = raw.as_ref();
    let results: Vec<RawTileRes> = py.detach(|| {
        let clamped_sc = dir_ref.clamped_sc();
        let decode_one = |tile_id: usize| -> RawTileRes {
            let meta = dir_ref.tile_meta(tile_id)?;
            let sc_slice = if total_tiles == 1 && meta.byte_len == 0 {
                if meta.byte_offset > raw_slice.len() {
                    return Err(LpcodecError::TruncatedInput);
                }
                &raw_slice[meta.byte_offset..]
            } else {
                let end = meta
                    .byte_offset
                    .checked_add(meta.byte_len)
                    .ok_or(LpcodecError::TruncatedInput)?;
                if end > raw_slice.len() {
                    return Err(LpcodecError::TruncatedInput);
                }
                &raw_slice[meta.byte_offset..end]
            };
            let dkey = read_standalone_sc_dither_key(sc_slice);
            let tcoords = compute_tile_coords(&meta.origin, clamped_sc);
            let data = dir_ref.decode_tile_as_le(sc_slice, tile_id, spec)?;
            Ok((
                meta.tile_index,
                tcoords,
                meta.origin,
                meta.shape,
                dkey,
                data,
            ))
        };
        if workers <= 1 {
            (start_tile..end_tile).map(decode_one).collect()
        } else {
            let mut slots: Vec<Option<RawTileRes>> = (0..batch_len).map(|_| None).collect();
            let chunk_size = batch_len.div_ceil(workers);
            std::thread::scope(|s| {
                for (c_idx, slot_chunk) in slots.chunks_mut(chunk_size).enumerate() {
                    let base = start_tile + c_idx * chunk_size;
                    s.spawn(move || {
                        for (off, dst) in slot_chunk.iter_mut().enumerate() {
                            *dst = Some(decode_one(base + off));
                        }
                    });
                }
            });
            slots
                .into_iter()
                .enumerate()
                .map(|(i, opt)| opt.unwrap_or_else(|| decode_one(start_tile + i)))
                .collect()
        }
    });

    let mut out_items = Vec::with_capacity(batch_len);
    for res in results {
        let (tid, tcoords, coff, shp, dkey, bytes) = res.map_err(map_lpcodec_err)?;
        out_items.push((tid, tcoords, coff, shp, dkey, PyByteArray::new(py, &bytes)));
    }
    Ok((dtype_to_name(spec.out_dtype).to_string(), out_items))
}

/// Decode a batch of box-plan slots `[start_slot .. start_slot + len(batch_tiles))` into
/// clipped overlap sub-chunks without holding the GIL.
#[pyfunction]
#[pyo3(signature = (
    dir,
    plan,
    batch_tiles,
    start_slot,
    *,
    out_dtype = None,
    rounding = "nearest_even",
    rounding_seed = None,
    saturate_overflow = false,
    nodata_to_nan = false,
    num_threads = 0,
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn py_decode_box_slot_batch<'py>(
    py: Python<'py>,
    dir: &PyChunkDirectory,
    plan: &PyBoxPartialDecodePlan,
    batch_tiles: &Bound<'py, PySequence>,
    start_slot: usize,
    out_dtype: Option<&str>,
    rounding: &str,
    rounding_seed: Option<u128>,
    saturate_overflow: bool,
    nodata_to_nan: bool,
    num_threads: usize,
) -> PyResult<(String, Vec<PyDecodedTileItem<'py>>)> {
    let dir_ref = &dir.inner;
    let plan_ref = &plan.inner;
    let spec = build_decode_spec(
        dir_ref.dtype(),
        out_dtype,
        rounding,
        rounding_seed,
        saturate_overflow,
        nodata_to_nan,
    )?;
    let n = batch_tiles.len()?;
    if n == 0 {
        return Ok((dtype_to_name(spec.out_dtype).to_string(), Vec::new()));
    }
    let mut items: Vec<Bound<'py, PyAny>> = Vec::with_capacity(n);
    for i in 0..n {
        items.push(batch_tiles.get_item(i)?);
    }
    let mut cows: Vec<Cow<'_, [u8]>> = Vec::with_capacity(n);
    for item in &items {
        cows.push(extract_bytes(py, item)?);
    }
    let slices: Vec<&[u8]> = cows.iter().map(|c| c.as_ref()).collect();
    let workers = resolve_worker_threads(num_threads).min(n).max(1);

    type RawSlotRes = Result<(usize, Vec<usize>, Vec<usize>, Vec<usize>, Option<u128>, Vec<u8>), LpcodecError>;
    let results: Vec<RawSlotRes> = py.detach(|| {
        let clamped_sc = dir_ref.clamped_sc();
        let decode_slot = |idx: usize| -> RawSlotRes {
            let slot = start_slot
                .checked_add(idx)
                .ok_or(LpcodecError::InvalidHeader("slot index overflow"))?;
            let sc_bytes = slices[idx];
            let dkey = read_standalone_sc_dither_key(sc_bytes);
            let (ov, data) =
                dir_ref.decode_box_slot_overlap_as_le(plan_ref, slot, sc_bytes, spec)?;
            let tcoords = compute_tile_coords(&ov.tile_origin, clamped_sc);
            let cstart: Vec<usize> = ov
                .tile_origin
                .iter()
                .zip(ov.tile_local_origin.iter())
                .map(|(&o, &lo)| o + lo)
                .collect();
            Ok((
                ov.tile_index,
                tcoords,
                cstart,
                ov.overlap_shape,
                dkey,
                data,
            ))
        };
        if workers <= 1 {
            (0..n).map(decode_slot).collect()
        } else {
            let mut slots: Vec<Option<RawSlotRes>> = (0..n).map(|_| None).collect();
            let chunk_size = n.div_ceil(workers);
            std::thread::scope(|s| {
                for (c_idx, slot_chunk) in slots.chunks_mut(chunk_size).enumerate() {
                    let base = c_idx * chunk_size;
                    s.spawn(move || {
                        for (off, dst) in slot_chunk.iter_mut().enumerate() {
                            *dst = Some(decode_slot(base + off));
                        }
                    });
                }
            });
            slots
                .into_iter()
                .enumerate()
                .map(|(i, opt)| opt.unwrap_or_else(|| decode_slot(i)))
                .collect()
        }
    });

    let mut out_items = Vec::with_capacity(n);
    for res in results {
        let (tid, tcoords, cstart, oshape, dkey, bytes) = res.map_err(map_lpcodec_err)?;
        out_items.push((tid, tcoords, cstart, oshape, dkey, PyByteArray::new(py, &bytes)));
    }
    Ok((dtype_to_name(spec.out_dtype).to_string(), out_items))
}

#[pyfunction]
fn py_decode_one_subchunk<'py>(
    py: Python<'py>,
    sc_bytes: &Bound<'py, PyAny>,
    clipped: Vec<usize>,
    dir: &PyChunkDirectory,
) -> PyResult<Bound<'py, PyByteArray>> {
    let raw = extract_bytes(py, sc_bytes)?;
    let dtype = dir.inner.dtype();
    let nodata = dir.inner.nodata();
    let plan = dir.inner.plan();
    let out = py
        .detach(|| -> Result<Vec<u8>, LpcodecError> {
            let vals = decode_one_subchunk(raw.as_ref(), &clipped, plan, dtype, nodata)?;
            let bw = dtype.byte_width();
            let mut bytes = Vec::with_capacity(vals.len().saturating_mul(bw));
            for v in vals {
                let le = v.to_le_bytes();
                bytes.extend_from_slice(&le[..bw]);
            }
            Ok(bytes)
        })
        .map_err(map_lpcodec_err)?;
    Ok(PyByteArray::new(py, &out))
}

#[pyfunction]
fn py_validate_dim_order(perm: Vec<usize>) -> PyResult<()> {
    DimPlan::from_perm(perm).map_err(map_lpcodec_err)?;
    Ok(())
}

#[pyfunction]
fn py_derive_chunk_key(dataset_seed: u128, chunk_coords: Vec<u64>) -> u128 {
    derive_chunk_key(dataset_seed, &chunk_coords)
}

#[pyfunction]
#[pyo3(signature = (
    raw_bits,
    src_dtype,
    *,
    nodata_kind = "none",
    nodata_bits = 0,
    out_dtype = None,
    rounding = "nearest_even",
    rounding_seed = None,
    saturate_overflow = false,
    nodata_to_nan = false,
))]
#[allow(clippy::too_many_arguments)]
fn py_cast_raw_element(
    raw_bits: u64,
    src_dtype: &str,
    nodata_kind: &str,
    nodata_bits: u64,
    out_dtype: Option<&str>,
    rounding: &str,
    rounding_seed: Option<u128>,
    saturate_overflow: bool,
    nodata_to_nan: bool,
) -> PyResult<u64> {
    let src_dt = parse_dtype(src_dtype)?;
    let nodata = parse_nodata(nodata_kind, nodata_bits, src_dt)?;
    let spec = build_decode_spec(
        src_dt,
        out_dtype,
        rounding,
        rounding_seed,
        saturate_overflow,
        nodata_to_nan,
    )?;
    let rand_u64 = match spec.rounding {
        RoundingMode::Stochastic { seed } => ((seed[1] as u64) << 32) | (seed[0] as u64),
        _ => 0,
    };
    cast_raw_element(src_dt, spec, nodata, raw_bits, rand_u64).map_err(map_lpcodec_err)
}

#[pyfunction]
#[pyo3(signature = (
    dtype,
    tolerance_mode,
    tolerance_param_a = None,
    tolerance_param_b = None,
    tolerance_keepbits = None,
))]
fn py_resolved_keepbits(
    dtype: &str,
    tolerance_mode: &str,
    tolerance_param_a: Option<f64>,
    tolerance_param_b: Option<f64>,
    tolerance_keepbits: Option<u32>,
) -> PyResult<Option<u32>> {
    let dt = parse_dtype(dtype)?;
    let tol = parse_tolerance(
        tolerance_mode,
        tolerance_param_a,
        tolerance_param_b,
        tolerance_keepbits,
    )?;
    Ok(tol.resolved_keepbits(dt))
}

#[pyfunction]
#[pyo3(signature = (
    dtype,
    tolerance_mode,
    tolerance_param_a = None,
    tolerance_param_b = None,
    tolerance_keepbits = None,
))]
fn py_effective_max_rel_error(
    dtype: &str,
    tolerance_mode: &str,
    tolerance_param_a: Option<f64>,
    tolerance_param_b: Option<f64>,
    tolerance_keepbits: Option<u32>,
) -> PyResult<Option<f64>> {
    let dt = parse_dtype(dtype)?;
    let tol = parse_tolerance(
        tolerance_mode,
        tolerance_param_a,
        tolerance_param_b,
        tolerance_keepbits,
    )?;
    Ok(tol.effective_max_rel_error(dt))
}

#[pyfunction]
#[pyo3(signature = (
    encoded,
    *,
    max_elements = usize::MAX,
    effort = "best",
    tolerance_mode = "lossless",
    tolerance_param_a = None,
    tolerance_param_b = None,
    tolerance_keepbits = None,
    subchunk_target_elems = 16_384,
    subchunk_shape = None,
    max_subchunk_shape = None,
    dim_order = None,
    preserve_signed_zero = true,
    preserve_zero_in_lossy = true,
    exact_special_bits = None,
    num_threads = 0,
))]
#[allow(clippy::too_many_arguments)]
fn py_reencode_bytes<'py>(
    py: Python<'py>,
    encoded: &Bound<'py, PyAny>,
    max_elements: usize,
    effort: &str,
    tolerance_mode: &str,
    tolerance_param_a: Option<f64>,
    tolerance_param_b: Option<f64>,
    tolerance_keepbits: Option<u32>,
    subchunk_target_elems: usize,
    subchunk_shape: Option<Vec<usize>>,
    max_subchunk_shape: Option<Vec<usize>>,
    dim_order: Option<Vec<usize>>,
    preserve_signed_zero: bool,
    preserve_zero_in_lossy: bool,
    exact_special_bits: Option<u64>,
    num_threads: usize,
) -> PyResult<(Bound<'py, PyBytes>, PyEncodeStats)> {
    let raw = extract_bytes(py, encoded)?;
    let dir = parse_chunk_directory(raw.as_ref(), max_elements).map_err(map_lpcodec_err)?;
    let dt = dir.dtype();
    let ndim = dir.shape().len();
    let eff = parse_effort(effort)?;
    let base_tol = parse_tolerance(
        tolerance_mode,
        tolerance_param_a,
        tolerance_param_b,
        tolerance_keepbits,
    )?;
    let tol = if !preserve_signed_zero && dt.is_float() {
        match base_tol {
            Tolerance::Lossless => Tolerance::LosslessUnsignedZero,
            Tolerance::Relative { keepbits } => Tolerance::RelativeUnsignedZero { keepbits },
            other => other,
        }
    } else {
        base_tol
    };
    if subchunk_target_elems == 0 {
        return Err(PyValueError::new_err("subchunk_target_elems must be >= 1"));
    }
    if let Some(ref sc) = subchunk_shape {
        if sc.len() != ndim {
            return Err(PyValueError::new_err(format!(
                "subchunk_shape length {} does not match shape dimensionality {}",
                sc.len(),
                ndim
            )));
        }
        if sc.contains(&0) {
            return Err(PyValueError::new_err("subchunk_shape entries must be >= 1"));
        }
    }
    if let Some(ref msc) = max_subchunk_shape
        && msc.len() != ndim
    {
        return Err(PyValueError::new_err(format!(
            "max_subchunk_shape length {} does not match shape dimensionality {}",
            msc.len(),
            ndim
        )));
    }

    let mut cfg = EncodeConfig::with_effort(eff);
    cfg.tolerance = tol;
    cfg.preserve_signed_zero = Some(preserve_signed_zero);
    cfg.preserve_zero_in_lossy = preserve_zero_in_lossy;
    cfg.exact_special_bits = exact_special_bits;
    cfg.subchunk_target_elems = subchunk_target_elems;
    cfg.subchunk_shape = subchunk_shape;
    cfg.max_subchunk_shape = max_subchunk_shape;
    cfg.num_threads = num_threads;
    if let Some(perm) = dim_order {
        let plan = DimPlan::from_perm(perm).map_err(map_lpcodec_err)?;
        if plan.perm().len() != ndim {
            return Err(PyValueError::new_err(format!(
                "dim_order length {} does not match shape dimensionality {}",
                plan.perm().len(),
                ndim
            )));
        }
        cfg.order_strategy = OrderStrategy::Fixed(plan);
    }

    let (reencoded, stats) = py
        .detach(|| reencode_preserving_dither(raw.as_ref(), max_elements, &cfg))
        .map_err(map_lpcodec_err)?;
    Ok((PyBytes::new(py, &reencoded), PyEncodeStats::from(stats)))
}

#[pymodule]
fn _lpcodec(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("MAGIC", PyBytes::new(py, &MAGIC))?;
    m.add("LPCODEC_V3_NAME", LPCODEC_V3_NAME)?;
    m.add("LPCODEC_V3_URI", LPCODEC_V3_URI)?;
    m.add("MAX_PARTIAL_DECODE_REQS", MAX_PARTIAL_DECODE_REQS)?;
    m.add("TruncatedInputError", py.get_type::<TruncatedInputError>())?;
    m.add_class::<PyEncodeStats>()?;
    m.add_class::<PyChunkDirectory>()?;
    m.add_class::<PyPartialDecodePlan>()?;
    m.add_class::<PyBoxPartialDecodePlan>()?;
    m.add_function(wrap_pyfunction!(encode_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(decode_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(py_parse_chunk_directory, m)?)?;
    m.add_function(wrap_pyfunction!(py_parse_chunk_directory_prefix, m)?)?;
    m.add_function(wrap_pyfunction!(py_plan_partial_decode, m)?)?;
    m.add_function(wrap_pyfunction!(py_gather_partial_decode, m)?)?;
    m.add_function(wrap_pyfunction!(py_plan_box_partial_decode, m)?)?;
    m.add_function(wrap_pyfunction!(py_gather_box_partial_decode, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_tile_batch, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_box_slot_batch, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_one_subchunk, m)?)?;
    m.add_function(wrap_pyfunction!(py_validate_dim_order, m)?)?;
    m.add_function(wrap_pyfunction!(py_derive_chunk_key, m)?)?;
    m.add_function(wrap_pyfunction!(py_cast_raw_element, m)?)?;
    m.add_function(wrap_pyfunction!(py_resolved_keepbits, m)?)?;
    m.add_function(wrap_pyfunction!(py_effective_max_rel_error, m)?)?;
    m.add_function(wrap_pyfunction!(py_reencode_bytes, m)?)?;
    Ok(())
}
