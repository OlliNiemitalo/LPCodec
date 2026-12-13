#![deny(unsafe_op_in_unsafe_fn)]
#![allow(non_camel_case_types)]

//! Panic-safe C99 / C++11 C-ABI bindings (`liblpcodec`) backed by the Verus-verified `lpcodec` core.

use std::ffi::c_char;
use std::mem::{ManuallyDrop, size_of};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use lpcodec_core::{
    BoxPartialDecodePlan, ChunkDirectory, DecodeOutputSpec, DimPlan, DitherMode, Dtype, Effort,
    EncodeConfig, LpcodecError, NodataValue, OrderStrategy, RoundingMode, Tolerance,
    decode_array_as_with_threads, decode_array_with_threads, derive_chunk_key, encode_array,
    encode_array_heteroscedastic, encode_array_noise_sigma_map,
    gather_box_partial_decode_as_with_threads, gather_box_partial_decode_with_threads,
    parse_chunk_directory, parse_chunk_directory_prefix, plan_box_partial_decode,
};

pub const LPCODEC_MAX_NDIM: usize = 15;

static VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum lpcodec_status_t {
    LPCODEC_OK = 0,
    LPCODEC_ERR_NULL_POINTER = 1,
    LPCODEC_ERR_TRUNCATED_INPUT = 2,
    LPCODEC_ERR_INVALID_HEADER = 3,
    LPCODEC_ERR_INVALID_CONFIG = 4,
    LPCODEC_ERR_SHAPE_MISMATCH = 5,
    LPCODEC_ERR_ELEMENT_LIMIT_EXCEEDED = 6,
    LPCODEC_ERR_UNSUPPORTED_DTYPE = 7,
    LPCODEC_ERR_BUFFER_TOO_SMALL = 8,
    LPCODEC_ERR_INTERNAL_PANIC = 9,
    LPCODEC_ERR_CALLBACK_ABORTED = 10,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum lpcodec_dtype_t {
    LPCODEC_DTYPE_I8 = 0,
    LPCODEC_DTYPE_U8 = 1,
    LPCODEC_DTYPE_I16 = 2,
    LPCODEC_DTYPE_U16 = 3,
    LPCODEC_DTYPE_I32 = 4,
    LPCODEC_DTYPE_U32 = 5,
    LPCODEC_DTYPE_I64 = 6,
    LPCODEC_DTYPE_U64 = 7,
    LPCODEC_DTYPE_F32 = 8,
    LPCODEC_DTYPE_F64 = 9,
    LPCODEC_DTYPE_F16 = 10,
    LPCODEC_DTYPE_BF16 = 11,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum lpcodec_effort_t {
    LPCODEC_EFFORT_FAST = 0,
    LPCODEC_EFFORT_DEFAULT = 1,
    LPCODEC_EFFORT_BEST = 2,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum lpcodec_tolerance_mode_t {
    LPCODEC_TOL_LOSSLESS = 0,
    LPCODEC_TOL_LOSSLESS_UNSIGNED_ZERO = 1,
    LPCODEC_TOL_ABSOLUTE = 2,
    LPCODEC_TOL_RELATIVE_KEEPBITS = 3,
    LPCODEC_TOL_RELATIVE_KEEPBITS_UNSIGNED_ZERO = 4,
    LPCODEC_TOL_RELATIVE_MAX_ERROR = 5,
    LPCODEC_TOL_RELATIVE_DB = 6,
    LPCODEC_TOL_CF_PHYSICAL_ERROR = 7,
    LPCODEC_TOL_NOISE_SIGMA = 8,
    LPCODEC_TOL_SCALE_OFFSET_ERROR = 9,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum lpcodec_nodata_kind_t {
    LPCODEC_NODATA_NONE = 0,
    LPCODEC_NODATA_BITS = 1,
    LPCODEC_NODATA_FLOAT_NAN = 2,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum lpcodec_dither_mode_t {
    LPCODEC_DITHER_NONE = 0,
    LPCODEC_DITHER_AUTO = 1,
    LPCODEC_DITHER_AUTO_WITH_RELATIVE = 2,
    LPCODEC_DITHER_SEEDED = 3,
    LPCODEC_DITHER_SEEDED_WITH_RELATIVE = 4,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum lpcodec_rounding_mode_t {
    LPCODEC_ROUND_NEAREST_EVEN = 0,
    LPCODEC_ROUND_TRUNCATE = 1,
    LPCODEC_ROUND_STOCHASTIC = 2,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct lpcodec_decode_options_t {
    pub max_elements: usize,
    pub num_threads: usize,
    pub has_out_dtype: bool,
    pub out_dtype: lpcodec_dtype_t,
    pub rounding: lpcodec_rounding_mode_t,
    pub rounding_seed: [u32; 4],
    pub saturate_overflow: bool,
    pub nodata_to_nan: bool,
}

pub type lpcodec_subchunk_cb_t = Option<
    unsafe extern "C" fn(
        tile_idx: usize,
        ndim: usize,
        origin: *const usize,
        shape: *const usize,
        data_ptr: *const u8,
        data_len: usize,
        user_ctx: *mut core::ffi::c_void,
    ) -> core::ffi::c_int,
>;

#[repr(C)]
#[derive(Debug)]
pub struct lpcodec_buffer_t {
    pub data: *mut u8,
    pub len: usize,
    pub cap: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct lpcodec_encode_config_t {
    pub effort: lpcodec_effort_t,
    pub tolerance_mode: lpcodec_tolerance_mode_t,
    pub tolerance_param_a: f64,
    pub tolerance_param_b: f64,
    pub tolerance_keepbits: u32,

    pub nodata_kind: lpcodec_nodata_kind_t,
    pub nodata_bits: u64,

    pub subchunk_target_elems: usize,
    pub subchunk_shape: *const usize,
    pub subchunk_shape_ndim: usize,

    pub dim_order: *const usize,
    pub dim_order_ndim: usize,

    pub dither_mode: lpcodec_dither_mode_t,
    pub dither_key: [u32; 4],

    pub preserve_signed_zero: i32,
    pub preserve_zero_in_lossy: bool,
    pub has_exact_special_bits: bool,
    pub exact_special_bits: u64,

    pub num_threads: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct lpcodec_encode_stats_t {
    pub ndim: usize,
    pub subchunk_shape: [usize; LPCODEC_MAX_NDIM],
    pub num_subchunks: usize,
    pub mode_all_nodata: usize,
    pub mode_constant: usize,
    pub mode_raw: usize,
    pub mode_lp: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct lpcodec_chunk_info_t {
    pub dtype: lpcodec_dtype_t,
    pub ndim: usize,
    pub shape: [usize; LPCODEC_MAX_NDIM],
    pub sc_shape: [usize; LPCODEC_MAX_NDIM],
    pub grid_dims: [usize; LPCODEC_MAX_NDIM],
    pub num_elems: usize,
    pub num_subchunks: usize,
    pub data_offset: usize,
    pub nodata_kind: lpcodec_nodata_kind_t,
    pub nodata_bits: u64,
}

pub struct lpcodec_box_plan_t {
    dir: ChunkDirectory,
    plan: BoxPartialDecodePlan,
}

fn ffi_guard<F: FnOnce() -> lpcodec_status_t>(f: F) -> lpcodec_status_t {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(status) => status,
        Err(_) => lpcodec_status_t::LPCODEC_ERR_INTERNAL_PANIC,
    }
}

fn map_err(err: LpcodecError) -> lpcodec_status_t {
    match err {
        LpcodecError::TruncatedInput => lpcodec_status_t::LPCODEC_ERR_TRUNCATED_INPUT,
        LpcodecError::InvalidHeader(_) => lpcodec_status_t::LPCODEC_ERR_INVALID_HEADER,
        LpcodecError::InvalidConfig(_) => lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG,
        LpcodecError::ShapeMismatch { .. } => lpcodec_status_t::LPCODEC_ERR_SHAPE_MISMATCH,
        LpcodecError::ElementLimitExceeded { .. } => {
            lpcodec_status_t::LPCODEC_ERR_ELEMENT_LIMIT_EXCEEDED
        }
        LpcodecError::UnsupportedDtype => lpcodec_status_t::LPCODEC_ERR_UNSUPPORTED_DTYPE,
    }
}

fn dtype_from_c(dt: lpcodec_dtype_t) -> Result<Dtype, lpcodec_status_t> {
    let raw = dt as u32;
    if raw > u8::MAX as u32 {
        return Err(lpcodec_status_t::LPCODEC_ERR_UNSUPPORTED_DTYPE);
    }
    Dtype::from_id(raw as u8).ok_or(lpcodec_status_t::LPCODEC_ERR_UNSUPPORTED_DTYPE)
}

fn dtype_to_c(dt: Dtype) -> lpcodec_dtype_t {
    match dt {
        Dtype::I8 => lpcodec_dtype_t::LPCODEC_DTYPE_I8,
        Dtype::U8 => lpcodec_dtype_t::LPCODEC_DTYPE_U8,
        Dtype::I16 => lpcodec_dtype_t::LPCODEC_DTYPE_I16,
        Dtype::U16 => lpcodec_dtype_t::LPCODEC_DTYPE_U16,
        Dtype::I32 => lpcodec_dtype_t::LPCODEC_DTYPE_I32,
        Dtype::U32 => lpcodec_dtype_t::LPCODEC_DTYPE_U32,
        Dtype::I64 => lpcodec_dtype_t::LPCODEC_DTYPE_I64,
        Dtype::U64 => lpcodec_dtype_t::LPCODEC_DTYPE_U64,
        Dtype::F32 => lpcodec_dtype_t::LPCODEC_DTYPE_F32,
        Dtype::F64 => lpcodec_dtype_t::LPCODEC_DTYPE_F64,
        Dtype::F16 => lpcodec_dtype_t::LPCODEC_DTYPE_F16,
        Dtype::BF16 => lpcodec_dtype_t::LPCODEC_DTYPE_BF16,
    }
}

fn nodata_to_c(nd: NodataValue) -> (lpcodec_nodata_kind_t, u64) {
    match nd {
        NodataValue::None => (lpcodec_nodata_kind_t::LPCODEC_NODATA_NONE, 0),
        NodataValue::Bits(b) => (lpcodec_nodata_kind_t::LPCODEC_NODATA_BITS, b),
        NodataValue::FloatNaN => (lpcodec_nodata_kind_t::LPCODEC_NODATA_FLOAT_NAN, 0),
    }
}

/// Safely construct `&[T]` from raw C `(ptr, len)`, avoiding null-pointer UB on `len == 0`
/// and checking non-null, alignment, and `isize::MAX` byte bounds on `len > 0`.
unsafe fn slice_from_raw<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], lpcodec_status_t> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() || !ptr.is_aligned() {
        return Err(lpcodec_status_t::LPCODEC_ERR_NULL_POINTER);
    }
    let byte_len = len
        .checked_mul(size_of::<T>())
        .ok_or(lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG)?;
    if byte_len > isize::MAX as usize {
        return Err(lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG);
    }
    // SAFETY: caller guarantees `ptr` points to `len` initialized `T` elements; null, alignment,
    // and `isize::MAX` size invariants were verified above.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

unsafe fn slice_from_raw_mut<'a, T>(
    ptr: *mut T,
    len: usize,
) -> Result<&'a mut [T], lpcodec_status_t> {
    if len == 0 {
        return Ok(&mut []);
    }
    if ptr.is_null() || !ptr.is_aligned() {
        return Err(lpcodec_status_t::LPCODEC_ERR_NULL_POINTER);
    }
    let byte_len = len
        .checked_mul(size_of::<T>())
        .ok_or(lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG)?;
    if byte_len > isize::MAX as usize {
        return Err(lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG);
    }
    // SAFETY: caller guarantees `ptr` points to `len` writable `T` elements; null, alignment,
    // and `isize::MAX` size invariants were verified above.
    Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

fn buffer_from_vec(v: Vec<u8>) -> lpcodec_buffer_t {
    if v.capacity() == 0 {
        return lpcodec_buffer_t {
            data: ptr::null_mut(),
            len: 0,
            cap: 0,
        };
    }
    let mut md = ManuallyDrop::new(v);
    lpcodec_buffer_t {
        data: md.as_mut_ptr(),
        len: md.len(),
        cap: md.capacity(),
    }
}

fn fill_chunk_info(dir: &ChunkDirectory) -> lpcodec_chunk_info_t {
    let ndim = dir.shape().len().min(LPCODEC_MAX_NDIM);
    let mut shape = [0usize; LPCODEC_MAX_NDIM];
    let mut sc_shape = [0usize; LPCODEC_MAX_NDIM];
    let mut grid_dims = [0usize; LPCODEC_MAX_NDIM];
    shape[..ndim].copy_from_slice(&dir.shape()[..ndim]);
    sc_shape[..ndim].copy_from_slice(&dir.sc_shape()[..ndim]);
    grid_dims[..ndim].copy_from_slice(&dir.grid_dims()[..ndim]);
    let (nodata_kind, nodata_bits) = nodata_to_c(dir.nodata());
    lpcodec_chunk_info_t {
        dtype: dtype_to_c(dir.dtype()),
        ndim,
        shape,
        sc_shape,
        grid_dims,
        num_elems: dir.num_elems(),
        num_subchunks: dir.sc_lens().len(),
        data_offset: dir.data_offset(),
        nodata_kind,
        nodata_bits,
    }
}

fn default_c_encode_config() -> lpcodec_encode_config_t {
    lpcodec_encode_config_t {
        effort: lpcodec_effort_t::LPCODEC_EFFORT_DEFAULT,
        tolerance_mode: lpcodec_tolerance_mode_t::LPCODEC_TOL_LOSSLESS,
        tolerance_param_a: 0.0,
        tolerance_param_b: 0.0,
        tolerance_keepbits: 0,
        nodata_kind: lpcodec_nodata_kind_t::LPCODEC_NODATA_NONE,
        nodata_bits: 0,
        subchunk_target_elems: 16_384,
        subchunk_shape: ptr::null(),
        subchunk_shape_ndim: 0,
        dim_order: ptr::null(),
        dim_order_ndim: 0,
        dither_mode: lpcodec_dither_mode_t::LPCODEC_DITHER_AUTO,
        dither_key: [0; 4],
        preserve_signed_zero: -1,
        preserve_zero_in_lossy: true,
        has_exact_special_bits: false,
        exact_special_bits: 0,
        num_threads: 0,
    }
}

unsafe fn convert_encode_config(
    c: &lpcodec_encode_config_t,
    dtype: Dtype,
    ndim: usize,
) -> Result<EncodeConfig, lpcodec_status_t> {
    let effort = match c.effort {
        lpcodec_effort_t::LPCODEC_EFFORT_FAST => Effort::Fast,
        lpcodec_effort_t::LPCODEC_EFFORT_DEFAULT => Effort::Default,
        lpcodec_effort_t::LPCODEC_EFFORT_BEST => Effort::Best,
    };
    let mut out = EncodeConfig::with_effort(effort);

    out.tolerance = match c.tolerance_mode {
        lpcodec_tolerance_mode_t::LPCODEC_TOL_LOSSLESS => Tolerance::Lossless,
        lpcodec_tolerance_mode_t::LPCODEC_TOL_LOSSLESS_UNSIGNED_ZERO => {
            Tolerance::LosslessUnsignedZero
        }
        lpcodec_tolerance_mode_t::LPCODEC_TOL_ABSOLUTE => {
            if !c.tolerance_param_a.is_finite() || c.tolerance_param_a < 0.0 {
                return Err(lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG);
            }
            Tolerance::Absolute {
                max_error: c.tolerance_param_a,
            }
        }
        lpcodec_tolerance_mode_t::LPCODEC_TOL_RELATIVE_KEEPBITS => Tolerance::Relative {
            keepbits: c.tolerance_keepbits,
        },
        lpcodec_tolerance_mode_t::LPCODEC_TOL_RELATIVE_KEEPBITS_UNSIGNED_ZERO => {
            Tolerance::RelativeUnsignedZero {
                keepbits: c.tolerance_keepbits,
            }
        }
        lpcodec_tolerance_mode_t::LPCODEC_TOL_RELATIVE_MAX_ERROR => {
            if !c.tolerance_param_a.is_finite() || c.tolerance_param_a <= 0.0 {
                return Err(lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG);
            }
            Tolerance::relative_max_error(c.tolerance_param_a)
        }
        lpcodec_tolerance_mode_t::LPCODEC_TOL_RELATIVE_DB => {
            if !c.tolerance_param_a.is_finite() || c.tolerance_param_a <= 0.0 {
                return Err(lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG);
            }
            Tolerance::relative_db(c.tolerance_param_a)
        }
        lpcodec_tolerance_mode_t::LPCODEC_TOL_CF_PHYSICAL_ERROR => {
            if !c.tolerance_param_a.is_finite()
                || c.tolerance_param_a < 0.0
                || !c.tolerance_param_b.is_finite()
                || c.tolerance_param_b == 0.0
            {
                return Err(lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG);
            }
            Tolerance::from_cf_physical_error(c.tolerance_param_a, c.tolerance_param_b)
        }
        lpcodec_tolerance_mode_t::LPCODEC_TOL_NOISE_SIGMA => {
            if !c.tolerance_param_a.is_finite()
                || c.tolerance_param_a < 0.0
                || !c.tolerance_param_b.is_finite()
                || c.tolerance_param_b < 0.0
            {
                return Err(lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG);
            }
            Tolerance::from_noise_sigma(c.tolerance_param_a, c.tolerance_param_b)
        }
        lpcodec_tolerance_mode_t::LPCODEC_TOL_SCALE_OFFSET_ERROR => {
            if !c.tolerance_param_a.is_finite()
                || c.tolerance_param_a < 0.0
                || !c.tolerance_param_b.is_finite()
                || c.tolerance_param_b == 0.0
            {
                return Err(lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG);
            }
            Tolerance::from_scale_offset_error(c.tolerance_param_a, c.tolerance_param_b)
        }
    };

    out.nodata = match c.nodata_kind {
        lpcodec_nodata_kind_t::LPCODEC_NODATA_NONE => NodataValue::None,
        lpcodec_nodata_kind_t::LPCODEC_NODATA_BITS => {
            if (c.nodata_bits & dtype.width_mask()) != c.nodata_bits {
                return Err(lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG);
            }
            NodataValue::Bits(c.nodata_bits)
        }
        lpcodec_nodata_kind_t::LPCODEC_NODATA_FLOAT_NAN => {
            if !dtype.is_float() {
                return Err(lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG);
            }
            NodataValue::FloatNaN
        }
    };

    if c.subchunk_target_elems == 0 {
        return Err(lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG);
    }
    out.subchunk_target_elems = c.subchunk_target_elems;

    if !c.subchunk_shape.is_null() || c.subchunk_shape_ndim > 0 {
        if c.subchunk_shape_ndim != ndim {
            return Err(lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG);
        }
        // SAFETY: forwarded from `lpcodec_encode` caller contract, null/alignment/len checked.
        let sc = unsafe { slice_from_raw(c.subchunk_shape, c.subchunk_shape_ndim)? };
        out.subchunk_shape = Some(sc.to_vec());
    }

    if !c.dim_order.is_null() || c.dim_order_ndim > 0 {
        if c.dim_order_ndim != ndim {
            return Err(lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG);
        }
        // SAFETY: forwarded from `lpcodec_encode` caller contract, null/alignment/len checked.
        let perm = unsafe { slice_from_raw(c.dim_order, c.dim_order_ndim)? };
        let plan = DimPlan::from_perm(perm.to_vec()).map_err(map_err)?;
        out.order_strategy = OrderStrategy::Fixed(plan);
    }

    out.dither = match c.dither_mode {
        lpcodec_dither_mode_t::LPCODEC_DITHER_NONE => DitherMode::None,
        lpcodec_dither_mode_t::LPCODEC_DITHER_AUTO => DitherMode::Auto,
        lpcodec_dither_mode_t::LPCODEC_DITHER_AUTO_WITH_RELATIVE => DitherMode::AutoWithRelative,
        lpcodec_dither_mode_t::LPCODEC_DITHER_SEEDED => DitherMode::Seeded(c.dither_key),
        lpcodec_dither_mode_t::LPCODEC_DITHER_SEEDED_WITH_RELATIVE => {
            DitherMode::SeededWithRelative(c.dither_key)
        }
    };

    out.preserve_signed_zero = match c.preserve_signed_zero {
        -1 => None,
        0 => Some(false),
        1 => Some(true),
        _ => return Err(lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG),
    };
    out.preserve_zero_in_lossy = c.preserve_zero_in_lossy;
    out.exact_special_bits = if c.has_exact_special_bits {
        Some(c.exact_special_bits)
    } else {
        None
    };
    out.num_threads = c.num_threads;
    Ok(out)
}

#[unsafe(no_mangle)]
pub extern "C" fn lpcodec_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

#[unsafe(no_mangle)]
pub extern "C" fn lpcodec_status_message(status: lpcodec_status_t) -> *const c_char {
    let msg: &'static [u8] = match status {
        lpcodec_status_t::LPCODEC_OK => b"ok\0",
        lpcodec_status_t::LPCODEC_ERR_NULL_POINTER => b"null or misaligned pointer argument\0",
        lpcodec_status_t::LPCODEC_ERR_TRUNCATED_INPUT => b"truncated LPCodec1 bitstream\0",
        lpcodec_status_t::LPCODEC_ERR_INVALID_HEADER => b"invalid LPCodec1 header or bitstream\0",
        lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG => b"invalid LPCodec1 configuration\0",
        lpcodec_status_t::LPCODEC_ERR_SHAPE_MISMATCH => b"shape byte/element count mismatch\0",
        lpcodec_status_t::LPCODEC_ERR_ELEMENT_LIMIT_EXCEEDED => {
            b"decoded element count exceeds caller max_elements limit\0"
        }
        lpcodec_status_t::LPCODEC_ERR_UNSUPPORTED_DTYPE => b"unsupported LPCodec1 dtype\0",
        lpcodec_status_t::LPCODEC_ERR_BUFFER_TOO_SMALL => b"destination buffer is too small\0",
        lpcodec_status_t::LPCODEC_ERR_INTERNAL_PANIC => b"unexpected internal panic caught at FFI boundary\0",
        lpcodec_status_t::LPCODEC_ERR_CALLBACK_ABORTED => b"subchunk visitor callback aborted iteration\0",
    };
    msg.as_ptr().cast::<c_char>()
}

#[unsafe(no_mangle)]
pub extern "C" fn lpcodec_dtype_byte_width(dtype: lpcodec_dtype_t) -> usize {
    match dtype_from_c(dtype) {
        Ok(dt) => dt.byte_width(),
        Err(_) => 0,
    }
}

/// Populate `cfg` with default lossless `LPCodec1` encoder settings.
///
/// # Safety
/// If non-null, `cfg` must point to a valid, aligned, writable `lpcodec_encode_config_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_encode_config_init(cfg: *mut lpcodec_encode_config_t) {
    if cfg.is_null() || !cfg.is_aligned() {
        return;
    }
    // SAFETY: `cfg` is non-null and aligned for `lpcodec_encode_config_t`.
    unsafe {
        ptr::write(cfg, default_c_encode_config());
    }
}

fn default_c_decode_options() -> lpcodec_decode_options_t {
    lpcodec_decode_options_t {
        max_elements: usize::MAX,
        num_threads: 0,
        has_out_dtype: false,
        out_dtype: lpcodec_dtype_t::LPCODEC_DTYPE_F32,
        rounding: lpcodec_rounding_mode_t::LPCODEC_ROUND_NEAREST_EVEN,
        rounding_seed: [0; 4],
        saturate_overflow: false,
        nodata_to_nan: false,
    }
}

fn resolve_c_decode_options(
    opts_ptr: *const lpcodec_decode_options_t,
    chunk_dtype: Dtype,
) -> Result<(usize, usize, DecodeOutputSpec), lpcodec_status_t> {
    if opts_ptr.is_null() {
        return Ok((usize::MAX, 0, DecodeOutputSpec::new(chunk_dtype)));
    }
    if !opts_ptr.is_aligned() {
        return Err(lpcodec_status_t::LPCODEC_ERR_NULL_POINTER);
    }
    // SAFETY: `opts_ptr` is non-null and aligned.
    let o = unsafe { &*opts_ptr };
    let target_dt = if o.has_out_dtype {
        dtype_from_c(o.out_dtype)?
    } else {
        chunk_dtype
    };
    let rounding = match o.rounding {
        lpcodec_rounding_mode_t::LPCODEC_ROUND_NEAREST_EVEN => RoundingMode::NearestEven,
        lpcodec_rounding_mode_t::LPCODEC_ROUND_TRUNCATE => RoundingMode::Truncate,
        lpcodec_rounding_mode_t::LPCODEC_ROUND_STOCHASTIC => RoundingMode::Stochastic {
            seed: o.rounding_seed,
        },
    };
    let spec = DecodeOutputSpec::new(target_dt)
        .with_rounding(rounding)
        .with_saturate_overflow(o.saturate_overflow)
        .with_nodata_to_nan(o.nodata_to_nan);
    if !spec.is_supported_from(chunk_dtype) {
        return Err(lpcodec_status_t::LPCODEC_ERR_UNSUPPORTED_DTYPE);
    }
    Ok((o.max_elements, o.num_threads, spec))
}

/// Populate `opts` with default `LPCodec1` decode settings.
///
/// # Safety
/// If non-null, `opts` must point to a valid, aligned, writable `lpcodec_decode_options_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_decode_options_init(opts: *mut lpcodec_decode_options_t) {
    if opts.is_null() || !opts.is_aligned() {
        return;
    }
    // SAFETY: `opts` is non-null and aligned for `lpcodec_decode_options_t`.
    unsafe {
        ptr::write(opts, default_c_decode_options());
    }
}

/// Release memory held by a buffer returned from `liblpcodec`.
///
/// # Safety
/// If non-null, `buf` must point to an aligned `lpcodec_buffer_t` that is either zeroed or
/// previously populated by this library.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_buffer_free(buf: *mut lpcodec_buffer_t) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if buf.is_null() || !buf.is_aligned() {
            return;
        }
        // SAFETY: `buf` is non-null and aligned; if `data` is non-null and `cap > 0`, it was
        // allocated by `buffer_from_vec` in this library. Zeroing `*buf` makes repeat calls no-ops.
        unsafe {
            let cur = ptr::read(buf);
            ptr::write(
                buf,
                lpcodec_buffer_t {
                    data: ptr::null_mut(),
                    len: 0,
                    cap: 0,
                },
            );
            if !cur.data.is_null() && cur.cap > 0 && cur.len <= cur.cap {
                drop(Vec::from_raw_parts(cur.data, cur.len, cur.cap));
            }
        }
    }));
}

/// Convert a signed 64-bit integer sentinel into `(out_kind, out_bits)` for `dtype`.
///
/// # Safety
/// `out_kind` and `out_bits` must be non-null writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_nodata_from_int(
    dtype: lpcodec_dtype_t,
    value: i64,
    out_kind: *mut lpcodec_nodata_kind_t,
    out_bits: *mut u64,
) -> lpcodec_status_t {
    ffi_guard(|| {
        if out_kind.is_null() || out_bits.is_null() {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        }
        let dt = match dtype_from_c(dtype) {
            Ok(d) => d,
            Err(s) => return s,
        };
        let (k, b) = nodata_to_c(NodataValue::from_int(dt, value));
        // SAFETY: `out_kind` and `out_bits` were checked non-null.
        unsafe {
            ptr::write_unaligned(out_kind, k);
            ptr::write_unaligned(out_bits, b);
        }
        lpcodec_status_t::LPCODEC_OK
    })
}

/// Convert an IEEE-754 double sentinel into `(out_kind, out_bits)` for `dtype`.
///
/// # Safety
/// `out_kind` and `out_bits` must be non-null writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_nodata_from_f64(
    dtype: lpcodec_dtype_t,
    value: f64,
    out_kind: *mut lpcodec_nodata_kind_t,
    out_bits: *mut u64,
) -> lpcodec_status_t {
    ffi_guard(|| {
        if out_kind.is_null() || out_bits.is_null() {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        }
        let dt = match dtype_from_c(dtype) {
            Ok(d) => d,
            Err(s) => return s,
        };
        let (k, b) = nodata_to_c(NodataValue::from_f64(dt, value));
        // SAFETY: `out_kind` and `out_bits` were checked non-null.
        unsafe {
            ptr::write_unaligned(out_kind, k);
            ptr::write_unaligned(out_bits, b);
        }
        lpcodec_status_t::LPCODEC_OK
    })
}

/// Derive a deterministic 128-bit chunk dither key from `(dataset_seed[4], chunk_coords[ndim])`.
///
/// # Safety
/// `dataset_seed` must point to 4 readable `u32` words, `chunk_coords` must point to `ndim`
/// readable `u64` words (when `ndim > 0`), and `out_chunk_key` must point to 4 writable `u32` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_derive_chunk_key(
    dataset_seed: *const u32,
    chunk_coords: *const u64,
    ndim: usize,
    out_chunk_key: *mut u32,
) -> lpcodec_status_t {
    ffi_guard(|| {
        if dataset_seed.is_null() || out_chunk_key.is_null() {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        }
        // SAFETY: `dataset_seed` has 4 `u32` words; `chunk_coords` has `ndim` `u64` words.
        let coords = match unsafe { slice_from_raw(chunk_coords, ndim) } {
            Ok(s) => s,
            Err(e) => return e,
        };
        let seed_words = unsafe {
            [
                ptr::read_unaligned(dataset_seed),
                ptr::read_unaligned(dataset_seed.add(1)),
                ptr::read_unaligned(dataset_seed.add(2)),
                ptr::read_unaligned(dataset_seed.add(3)),
            ]
        };
        let seed_u128 = (seed_words[0] as u128)
            | ((seed_words[1] as u128) << 32)
            | ((seed_words[2] as u128) << 64)
            | ((seed_words[3] as u128) << 96);
        let derived = derive_chunk_key(seed_u128, coords);
        let out_words = [
            derived as u32,
            (derived >> 32) as u32,
            (derived >> 64) as u32,
            (derived >> 96) as u32,
        ];
        // SAFETY: `out_chunk_key` points to 4 writable `u32` words.
        unsafe {
            for (idx, w) in out_words.into_iter().enumerate() {
                ptr::write_unaligned(out_chunk_key.add(idx), w);
            }
        }
        lpcodec_status_t::LPCODEC_OK
    })
}

/// Encode a little-endian C-contiguous ND array into a self-describing `LPCodec1` chunk.
///
/// # Safety
/// `data` must point to `data_len` readable bytes (when `data_len > 0`), `shape` to `ndim`
/// readable `usize` elements (when `ndim > 0`), `cfg` must be null or point to a valid
/// `lpcodec_encode_config_t` (with valid optional slice pointers), `out_encoded` must be a
/// non-null aligned writable pointer, and `out_stats` must be null or an aligned writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_encode(
    data: *const core::ffi::c_void,
    data_len: usize,
    dtype: lpcodec_dtype_t,
    shape: *const usize,
    ndim: usize,
    cfg: *const lpcodec_encode_config_t,
    out_encoded: *mut lpcodec_buffer_t,
    out_stats: *mut lpcodec_encode_stats_t,
) -> lpcodec_status_t {
    ffi_guard(|| {
        if out_encoded.is_null() || !out_encoded.is_aligned() {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        }
        // SAFETY: `out_encoded` is non-null and aligned; zeroing on entry ensures safe cleanup on error.
        unsafe {
            ptr::write(
                out_encoded,
                lpcodec_buffer_t {
                    data: ptr::null_mut(),
                    len: 0,
                    cap: 0,
                },
            );
        }
        if ndim > LPCODEC_MAX_NDIM {
            return lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG;
        }
        let dt = match dtype_from_c(dtype) {
            Ok(d) => d,
            Err(s) => return s,
        };
        let raw_bytes = match unsafe { slice_from_raw(data.cast::<u8>(), data_len) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let shape_slice = match unsafe { slice_from_raw(shape, ndim) } {
            Ok(s) => s,
            Err(s) => return s,
        };

        let rust_cfg = if cfg.is_null() {
            EncodeConfig::default()
        } else {
            if !cfg.is_aligned() {
                return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
            }
            // SAFETY: `cfg` is non-null and aligned.
            let c_ref = unsafe { &*cfg };
            match unsafe { convert_encode_config(c_ref, dt, ndim) } {
                Ok(rc) => rc,
                Err(s) => return s,
            }
        };

        let (encoded, stats) = match encode_array(raw_bytes, dt, shape_slice, &rust_cfg) {
            Ok(res) => res,
            Err(e) => return map_err(e),
        };

        // SAFETY: `out_encoded` was checked non-null and aligned above.
        unsafe {
            ptr::write(out_encoded, buffer_from_vec(encoded));
        }

        if !out_stats.is_null() {
            if !out_stats.is_aligned() {
                return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
            }
            let mut sc = [0usize; LPCODEC_MAX_NDIM];
            let n = stats.subchunk_shape.len().min(LPCODEC_MAX_NDIM);
            sc[..n].copy_from_slice(&stats.subchunk_shape[..n]);
            // SAFETY: `out_stats` is non-null and aligned.
            unsafe {
                ptr::write(
                    out_stats,
                    lpcodec_encode_stats_t {
                        ndim: n,
                        subchunk_shape: sc,
                        num_subchunks: stats.num_subchunks,
                        mode_all_nodata: stats.mode_all_nodata,
                        mode_constant: stats.mode_constant,
                        mode_raw: stats.mode_raw,
                        mode_lp: stats.mode_lp,
                    },
                );
            }
        }
        lpcodec_status_t::LPCODEC_OK
    })
}

/// Encode an ND array with a NumPy-broadcastable heteroscedastic `max_error` map of shape
/// `map_shape[0..map_ndim]` (`map_shape == NULL && map_ndim == 0` for a 0D scalar `f64`).
///
/// # Safety
/// `data` must point to `data_len` readable bytes (when `data_len > 0`), `shape` to `ndim` readable
/// `usize` elements (when `ndim > 0`), `map_shape` to `map_ndim` readable `usize` elements (when
/// `map_ndim > 0`), `max_error_map` to `prod(map_shape)` readable `f64` values (when `prod > 0`),
/// `cfg` must be null or point to a valid `lpcodec_encode_config_t`, `out_encoded` must be a
/// non-null aligned writable pointer, and `out_stats` must be null or an aligned writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_encode_heteroscedastic(
    data: *const core::ffi::c_void,
    data_len: usize,
    dtype: lpcodec_dtype_t,
    shape: *const usize,
    ndim: usize,
    cfg: *const lpcodec_encode_config_t,
    max_error_map: *const f64,
    map_shape: *const usize,
    map_ndim: usize,
    out_encoded: *mut lpcodec_buffer_t,
    out_stats: *mut lpcodec_encode_stats_t,
) -> lpcodec_status_t {
    ffi_guard(|| {
        if out_encoded.is_null() || !out_encoded.is_aligned() {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        }
        // SAFETY: `out_encoded` is non-null and aligned.
        unsafe {
            ptr::write(
                out_encoded,
                lpcodec_buffer_t {
                    data: ptr::null_mut(),
                    len: 0,
                    cap: 0,
                },
            );
        }
        if ndim > LPCODEC_MAX_NDIM || map_ndim > ndim {
            return lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG;
        }
        let dt = match dtype_from_c(dtype) {
            Ok(d) => d,
            Err(s) => return s,
        };
        let raw_bytes = match unsafe { slice_from_raw(data.cast::<u8>(), data_len) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let shape_slice = match unsafe { slice_from_raw(shape, ndim) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let map_shape_slice = match unsafe { slice_from_raw(map_shape, map_ndim) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let map_elems = match map_shape_slice
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        {
            Some(n) if n <= (isize::MAX as usize) / 8 => n,
            _ => return lpcodec_status_t::LPCODEC_ERR_ELEMENT_LIMIT_EXCEEDED,
        };
        let map_slice = match unsafe { slice_from_raw(max_error_map, map_elems) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let mut map_le = Vec::with_capacity(map_slice.len().saturating_mul(8));
        for &v in map_slice {
            map_le.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let rust_cfg = if cfg.is_null() {
            EncodeConfig::default()
        } else {
            if !cfg.is_aligned() {
                return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
            }
            let c_ref = unsafe { &*cfg };
            match unsafe { convert_encode_config(c_ref, dt, ndim) } {
                Ok(rc) => rc,
                Err(s) => return s,
            }
        };
        let (encoded, stats) = match encode_array_heteroscedastic(
            raw_bytes,
            dt,
            shape_slice,
            &rust_cfg,
            &map_le,
            map_shape_slice,
        ) {
            Ok(res) => res,
            Err(e) => return map_err(e),
        };
        unsafe {
            ptr::write(out_encoded, buffer_from_vec(encoded));
        }
        if !out_stats.is_null() {
            if !out_stats.is_aligned() {
                return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
            }
            let mut sc = [0usize; LPCODEC_MAX_NDIM];
            let n = stats.subchunk_shape.len().min(LPCODEC_MAX_NDIM);
            sc[..n].copy_from_slice(&stats.subchunk_shape[..n]);
            unsafe {
                ptr::write(
                    out_stats,
                    lpcodec_encode_stats_t {
                        ndim: n,
                        subchunk_shape: sc,
                        num_subchunks: stats.num_subchunks,
                        mode_all_nodata: stats.mode_all_nodata,
                        mode_constant: stats.mode_constant,
                        mode_raw: stats.mode_raw,
                        mode_lp: stats.mode_lp,
                    },
                );
            }
        }
        lpcodec_status_t::LPCODEC_OK
    })
}

/// Encode an ND array with a heteroscedastic per-element `sigma` map (`num_elems` IEEE-754 `f64` values)
/// and quantization step ratio `step_over_sigma`.
///
/// # Safety
/// `data` must point to `data_len` readable bytes (when `data_len > 0`), `shape` to `ndim` readable
/// `usize` elements (when `ndim > 0`), `sigma_map` to `num_elems` readable `f64` values (when
/// `num_elems > 0`), `cfg` must be null or point to a valid `lpcodec_encode_config_t`, `out_encoded`
/// must be a non-null aligned writable pointer, and `out_stats` must be null or an aligned writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_encode_noise_sigma_map(
    data: *const core::ffi::c_void,
    data_len: usize,
    dtype: lpcodec_dtype_t,
    shape: *const usize,
    ndim: usize,
    cfg: *const lpcodec_encode_config_t,
    sigma_map: *const f64,
    map_shape: *const usize,
    map_ndim: usize,
    step_over_sigma: f64,
    out_encoded: *mut lpcodec_buffer_t,
    out_stats: *mut lpcodec_encode_stats_t,
) -> lpcodec_status_t {
    ffi_guard(|| {
        if out_encoded.is_null() || !out_encoded.is_aligned() {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        }
        unsafe {
            ptr::write(
                out_encoded,
                lpcodec_buffer_t {
                    data: ptr::null_mut(),
                    len: 0,
                    cap: 0,
                },
            );
        }
        if ndim > LPCODEC_MAX_NDIM || map_ndim > ndim {
            return lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG;
        }
        let dt = match dtype_from_c(dtype) {
            Ok(d) => d,
            Err(s) => return s,
        };
        let raw_bytes = match unsafe { slice_from_raw(data.cast::<u8>(), data_len) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let shape_slice = match unsafe { slice_from_raw(shape, ndim) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let map_shape_slice = match unsafe { slice_from_raw(map_shape, map_ndim) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let map_elems = match map_shape_slice
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        {
            Some(n) if n <= (isize::MAX as usize) / 8 => n,
            _ => return lpcodec_status_t::LPCODEC_ERR_ELEMENT_LIMIT_EXCEEDED,
        };
        let sig_slice = match unsafe { slice_from_raw(sigma_map, map_elems) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let mut sig_le = Vec::with_capacity(sig_slice.len().saturating_mul(8));
        for &v in sig_slice {
            sig_le.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let rust_cfg = if cfg.is_null() {
            EncodeConfig::default()
        } else {
            if !cfg.is_aligned() {
                return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
            }
            let c_ref = unsafe { &*cfg };
            match unsafe { convert_encode_config(c_ref, dt, ndim) } {
                Ok(rc) => rc,
                Err(s) => return s,
            }
        };
        let (encoded, stats) = match encode_array_noise_sigma_map(
            raw_bytes,
            dt,
            shape_slice,
            &rust_cfg,
            &sig_le,
            map_shape_slice,
            step_over_sigma,
        ) {
            Ok(res) => res,
            Err(e) => return map_err(e),
        };
        unsafe {
            ptr::write(out_encoded, buffer_from_vec(encoded));
        }
        if !out_stats.is_null() {
            if !out_stats.is_aligned() {
                return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
            }
            let mut sc = [0usize; LPCODEC_MAX_NDIM];
            let n = stats.subchunk_shape.len().min(LPCODEC_MAX_NDIM);
            sc[..n].copy_from_slice(&stats.subchunk_shape[..n]);
            unsafe {
                ptr::write(
                    out_stats,
                    lpcodec_encode_stats_t {
                        ndim: n,
                        subchunk_shape: sc,
                        num_subchunks: stats.num_subchunks,
                        mode_all_nodata: stats.mode_all_nodata,
                        mode_constant: stats.mode_constant,
                        mode_raw: stats.mode_raw,
                        mode_lp: stats.mode_lp,
                    },
                );
            }
        }
        lpcodec_status_t::LPCODEC_OK
    })
}

/// Inspect a full `LPCodec1` chunk header and sub-chunk directory.
///
/// # Safety
/// `encoded` must point to `encoded_len` readable bytes (when `encoded_len > 0`), and `out_info`
/// must be a non-null aligned writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_inspect_chunk(
    encoded: *const u8,
    encoded_len: usize,
    max_elements: usize,
    out_info: *mut lpcodec_chunk_info_t,
) -> lpcodec_status_t {
    ffi_guard(|| {
        if out_info.is_null() || !out_info.is_aligned() {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        }
        let bytes = match unsafe { slice_from_raw(encoded, encoded_len) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let dir = match parse_chunk_directory(bytes, max_elements) {
            Ok(d) => d,
            Err(e) => return map_err(e),
        };
        // SAFETY: `out_info` is non-null and aligned.
        unsafe {
            ptr::write(out_info, fill_chunk_info(&dir));
        }
        lpcodec_status_t::LPCODEC_OK
    })
}

/// Inspect an `LPCodec1` chunk header and sub-chunk directory from a byte prefix.
///
/// # Safety
/// `prefix` must point to `prefix_len` readable bytes (when `prefix_len > 0`), and `out_info`
/// must be a non-null aligned writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_inspect_chunk_prefix(
    prefix: *const u8,
    prefix_len: usize,
    max_elements: usize,
    out_info: *mut lpcodec_chunk_info_t,
) -> lpcodec_status_t {
    ffi_guard(|| {
        if out_info.is_null() || !out_info.is_aligned() {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        }
        let bytes = match unsafe { slice_from_raw(prefix, prefix_len) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let dir = match parse_chunk_directory_prefix(bytes, max_elements) {
            Ok(d) => d,
            Err(e) => return map_err(e),
        };
        // SAFETY: `out_info` is non-null and aligned.
        unsafe {
            ptr::write(out_info, fill_chunk_info(&dir));
        }
        lpcodec_status_t::LPCODEC_OK
    })
}

/// Decode an `LPCodec1` chunk into a newly allocated `lpcodec_buffer_t`.
///
/// # Safety
/// `encoded` must point to `encoded_len` readable bytes (when `encoded_len > 0`), `out_data`
/// must be a non-null aligned writable pointer, and `out_info` must be null or an aligned writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_decode(
    encoded: *const u8,
    encoded_len: usize,
    max_elements: usize,
    num_threads: usize,
    out_data: *mut lpcodec_buffer_t,
    out_info: *mut lpcodec_chunk_info_t,
) -> lpcodec_status_t {
    ffi_guard(|| {
        if out_data.is_null() || !out_data.is_aligned() {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        }
        // SAFETY: `out_data` is non-null and aligned.
        unsafe {
            ptr::write(
                out_data,
                lpcodec_buffer_t {
                    data: ptr::null_mut(),
                    len: 0,
                    cap: 0,
                },
            );
        }
        let bytes = match unsafe { slice_from_raw(encoded, encoded_len) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        if !out_info.is_null() {
            if !out_info.is_aligned() {
                return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
            }
            let dir = match parse_chunk_directory(bytes, max_elements) {
                Ok(d) => d,
                Err(e) => return map_err(e),
            };
            // SAFETY: `out_info` is non-null and aligned.
            unsafe {
                ptr::write(out_info, fill_chunk_info(&dir));
            }
        }
        let decoded = match decode_array_with_threads(bytes, max_elements, num_threads) {
            Ok(d) => d,
            Err(e) => return map_err(e),
        };
        // SAFETY: `out_data` is non-null and aligned.
        unsafe {
            ptr::write(out_data, buffer_from_vec(decoded.data));
        }
        lpcodec_status_t::LPCODEC_OK
    })
}

/// Decode an `LPCodec1` chunk directly into a caller-allocated byte buffer.
///
/// # Safety
/// `encoded` must point to `encoded_len` readable bytes (when `encoded_len > 0`), `out_buf` must
/// point to at least `out_buf_len` writable bytes (when decoded byte count > 0), and `out_info`
/// must be null or an aligned writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_decode_into(
    encoded: *const u8,
    encoded_len: usize,
    max_elements: usize,
    num_threads: usize,
    out_buf: *mut core::ffi::c_void,
    out_buf_len: usize,
    out_info: *mut lpcodec_chunk_info_t,
) -> lpcodec_status_t {
    ffi_guard(|| {
        let bytes = match unsafe { slice_from_raw(encoded, encoded_len) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let dir = match parse_chunk_directory(bytes, max_elements) {
            Ok(d) => d,
            Err(e) => return map_err(e),
        };
        let needed_bytes = dir
            .num_elems()
            .checked_mul(dir.dtype().byte_width())
            .ok_or(lpcodec_status_t::LPCODEC_ERR_ELEMENT_LIMIT_EXCEEDED);
        let needed = match needed_bytes {
            Ok(n) => n,
            Err(s) => return s,
        };
        if out_buf_len < needed {
            return lpcodec_status_t::LPCODEC_ERR_BUFFER_TOO_SMALL;
        }
        let dst = match unsafe { slice_from_raw_mut(out_buf.cast::<u8>(), needed) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let decoded = match decode_array_with_threads(bytes, max_elements, num_threads) {
            Ok(d) => d,
            Err(e) => return map_err(e),
        };
        if decoded.data.len() != needed {
            return lpcodec_status_t::LPCODEC_ERR_SHAPE_MISMATCH;
        }
        dst.copy_from_slice(&decoded.data);
        if !out_info.is_null() {
            if !out_info.is_aligned() {
                return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
            }
            // SAFETY: `out_info` is non-null and aligned.
            unsafe {
                ptr::write(out_info, fill_chunk_info(&dir));
            }
        }
        lpcodec_status_t::LPCODEC_OK
    })
}

/// Plan a verified axis-aligned box partial decode from a chunk header prefix.
///
/// # Safety
/// `prefix` must point to `prefix_len` readable bytes (when `prefix_len > 0`), `box_start` and
/// `box_shape` to `ndim` readable `usize` elements (when `ndim > 0`), and `out_plan` must be a
/// non-null aligned writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_box_plan_create(
    prefix: *const u8,
    prefix_len: usize,
    max_elements: usize,
    box_start: *const usize,
    box_shape: *const usize,
    ndim: usize,
    out_plan: *mut *mut lpcodec_box_plan_t,
) -> lpcodec_status_t {
    ffi_guard(|| {
        if out_plan.is_null() || !out_plan.is_aligned() {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        }
        // SAFETY: `out_plan` is non-null and aligned.
        unsafe {
            ptr::write(out_plan, ptr::null_mut());
        }
        let prefix_slice = match unsafe { slice_from_raw(prefix, prefix_len) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let starts = match unsafe { slice_from_raw(box_start, ndim) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let shapes = match unsafe { slice_from_raw(box_shape, ndim) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let dir = match parse_chunk_directory_prefix(prefix_slice, max_elements) {
            Ok(d) => d,
            Err(e) => return map_err(e),
        };
        let plan = match plan_box_partial_decode(&dir, starts, shapes) {
            Ok(p) => p,
            Err(e) => return map_err(e),
        };
        let boxed = Box::new(lpcodec_box_plan_t { dir, plan });
        // SAFETY: `out_plan` is non-null and aligned.
        unsafe {
            ptr::write(out_plan, Box::into_raw(boxed));
        }
        lpcodec_status_t::LPCODEC_OK
    })
}

/// Return the number of intersecting sub-chunks required by `plan` (`0` if `plan` is null).
///
/// # Safety
/// `plan` must be null or a valid live pointer returned by `lpcodec_box_plan_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_box_plan_num_tiles(plan: *const lpcodec_box_plan_t) -> usize {
    if plan.is_null() || !plan.is_aligned() {
        return 0;
    }
    // SAFETY: `plan` is a valid `lpcodec_box_plan_t` pointer created by `lpcodec_box_plan_create`.
    let p = unsafe { &*plan };
    p.plan.tile_ids().len()
}

/// Query total compressed bytes across all intersecting sub-chunks in `plan`.
///
/// # Safety
/// `plan` must be null or a valid live pointer returned by `lpcodec_box_plan_create`, and
/// `out_total_bytes` must be null or a writable `u64` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_box_plan_total_bytes(
    plan: *const lpcodec_box_plan_t,
    out_total_bytes: *mut u64,
) -> bool {
    if plan.is_null() || !plan.is_aligned() {
        return false;
    }
    let p = unsafe { &*plan };
    let Some(total) = p.plan.total_bytes() else {
        return false;
    };
    if !out_total_bytes.is_null() {
        // SAFETY: `out_total_bytes` was checked non-null.
        unsafe {
            ptr::write_unaligned(out_total_bytes, total);
        }
    }
    true
}

/// Query byte-range location for intersecting tile slot `index`.
///
/// # Safety
/// `plan` must be a valid live pointer returned by `lpcodec_box_plan_create`, and `out_tile_id`,
/// `out_offset`, `out_length`, and `out_to_end` must be non-null writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_box_plan_tile_range(
    plan: *const lpcodec_box_plan_t,
    index: usize,
    out_tile_id: *mut usize,
    out_offset: *mut u64,
    out_length: *mut u64,
    out_to_end: *mut bool,
) -> lpcodec_status_t {
    ffi_guard(|| {
        if plan.is_null()
            || !plan.is_aligned()
            || out_tile_id.is_null()
            || out_offset.is_null()
            || out_length.is_null()
            || out_to_end.is_null()
        {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        }
        // SAFETY: `plan` is non-null and aligned.
        let p = unsafe { &*plan };
        let ids = p.plan.tile_ids();
        let ranges = p.plan.tile_byte_ranges();
        if index >= ids.len() || index >= ranges.len() {
            return lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG;
        }
        let (off, maybe_len) = ranges[index];
        // SAFETY: output pointers were verified non-null above.
        unsafe {
            ptr::write_unaligned(out_tile_id, ids[index]);
            ptr::write_unaligned(out_offset, off);
            match maybe_len {
                Some(len) => {
                    ptr::write_unaligned(out_length, len);
                    ptr::write_unaligned(out_to_end, false);
                }
                None => {
                    ptr::write_unaligned(out_length, 0);
                    ptr::write_unaligned(out_to_end, true);
                }
            }
        }
        lpcodec_status_t::LPCODEC_OK
    })
}

/// Decode fetched intersecting sub-chunk slices and gather the requested ND box into `out_data`.
///
/// # Safety
/// `plan` must be a valid live pointer returned by `lpcodec_box_plan_create`, `tile_ptrs` and
/// `tile_lens` must point to `num_tiles` readable entries whose `(tile_ptrs[i], tile_lens[i])`
/// form valid byte slices, and `out_data` must be a non-null aligned writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_box_plan_gather(
    plan: *const lpcodec_box_plan_t,
    tile_ptrs: *const *const u8,
    tile_lens: *const usize,
    num_tiles: usize,
    num_threads: usize,
    out_data: *mut lpcodec_buffer_t,
) -> lpcodec_status_t {
    ffi_guard(|| {
        if plan.is_null()
            || !plan.is_aligned()
            || out_data.is_null()
            || !out_data.is_aligned()
        {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        }
        // SAFETY: `out_data` is non-null and aligned.
        unsafe {
            ptr::write(
                out_data,
                lpcodec_buffer_t {
                    data: ptr::null_mut(),
                    len: 0,
                    cap: 0,
                },
            );
        }
        // SAFETY: `plan` is non-null and aligned.
        let p = unsafe { &*plan };
        if num_tiles != p.plan.tile_ids().len() {
            return lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG;
        }
        let ptr_slice = match unsafe { slice_from_raw(tile_ptrs, num_tiles) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let len_slice = match unsafe { slice_from_raw(tile_lens, num_tiles) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let mut tiles: Vec<&[u8]> = Vec::with_capacity(num_tiles);
        for (&tp, &tl) in ptr_slice.iter().zip(len_slice.iter()) {
            let s = match unsafe { slice_from_raw(tp, tl) } {
                Ok(sl) => sl,
                Err(e) => return e,
            };
            tiles.push(s);
        }
        let gathered =
            match gather_box_partial_decode_with_threads(&p.dir, &p.plan, &tiles, num_threads) {
                Ok(g) => g,
                Err(e) => return map_err(e),
            };
        // SAFETY: `out_data` is non-null and aligned.
        unsafe {
            ptr::write(out_data, buffer_from_vec(gathered));
        }
        lpcodec_status_t::LPCODEC_OK
    })
}

/// Free a box partial-decode plan created by `lpcodec_box_plan_create`.
///
/// # Safety
/// `plan` must be null or a valid pointer previously returned by `lpcodec_box_plan_create` and
/// not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_box_plan_free(plan: *mut lpcodec_box_plan_t) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if plan.is_null() || !plan.is_aligned() {
            return;
        }
        // SAFETY: `plan` was allocated by `Box::into_raw` in `lpcodec_box_plan_create`.
        unsafe {
            drop(Box::from_raw(plan));
        }
    }));
}

/// Decode an `LPCodec1` chunk with extended reader-side options (`out_dtype`, `rounding`,
/// `saturate_overflow`, `nodata_to_nan`).
///
/// # Safety
/// `encoded` must point to `encoded_len` readable bytes (when `encoded_len > 0`), `opts` must be
/// null or an aligned readable pointer, `out_data` must be a non-null aligned writable pointer,
/// and `out_info` must be null or an aligned writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_decode_ex(
    encoded: *const u8,
    encoded_len: usize,
    opts: *const lpcodec_decode_options_t,
    out_data: *mut lpcodec_buffer_t,
    out_info: *mut lpcodec_chunk_info_t,
) -> lpcodec_status_t {
    ffi_guard(|| {
        if out_data.is_null() || !out_data.is_aligned() {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        }
        // SAFETY: `out_data` is non-null and aligned.
        unsafe {
            ptr::write(
                out_data,
                lpcodec_buffer_t {
                    data: ptr::null_mut(),
                    len: 0,
                    cap: 0,
                },
            );
        }
        let bytes = match unsafe { slice_from_raw(encoded, encoded_len) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let max_probe = if opts.is_null() {
            usize::MAX
        } else if !opts.is_aligned() {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        } else {
            // SAFETY: `opts` is non-null and aligned.
            unsafe { (*opts).max_elements }
        };
        let dir = match parse_chunk_directory(bytes, max_probe) {
            Ok(d) => d,
            Err(e) => return map_err(e),
        };
        let (max_elements, num_threads, out_spec) = match resolve_c_decode_options(opts, dir.dtype())
        {
            Ok(t) => t,
            Err(s) => return s,
        };
        if !out_info.is_null() {
            if !out_info.is_aligned() {
                return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
            }
            // SAFETY: `out_info` is non-null and aligned.
            unsafe {
                ptr::write(out_info, fill_chunk_info(&dir));
            }
        }
        let decoded =
            match decode_array_as_with_threads(bytes, max_elements, num_threads, out_spec) {
                Ok(d) => d,
                Err(e) => return map_err(e),
            };
        // SAFETY: `out_data` is non-null and aligned.
        unsafe {
            ptr::write(out_data, buffer_from_vec(decoded.data));
        }
        lpcodec_status_t::LPCODEC_OK
    })
}

/// Decode an `LPCodec1` chunk directly into a caller-allocated byte buffer with extended options.
///
/// # Safety
/// `encoded` must point to `encoded_len` readable bytes (when `encoded_len > 0`), `opts` must be
/// null or an aligned readable pointer, `out_buf` must point to at least `out_buf_len` writable
/// bytes (when decoded byte count > 0), and `out_info` must be null or an aligned writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_decode_into_ex(
    encoded: *const u8,
    encoded_len: usize,
    opts: *const lpcodec_decode_options_t,
    out_buf: *mut core::ffi::c_void,
    out_buf_len: usize,
    out_info: *mut lpcodec_chunk_info_t,
) -> lpcodec_status_t {
    ffi_guard(|| {
        let bytes = match unsafe { slice_from_raw(encoded, encoded_len) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let max_probe = if opts.is_null() {
            usize::MAX
        } else if !opts.is_aligned() {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        } else {
            // SAFETY: `opts` is non-null and aligned.
            unsafe { (*opts).max_elements }
        };
        let dir = match parse_chunk_directory(bytes, max_probe) {
            Ok(d) => d,
            Err(e) => return map_err(e),
        };
        let (max_elements, num_threads, out_spec) = match resolve_c_decode_options(opts, dir.dtype())
        {
            Ok(t) => t,
            Err(s) => return s,
        };
        let needed = match dir
            .num_elems()
            .checked_mul(out_spec.out_dtype.byte_width())
        {
            Some(n) => n,
            None => return lpcodec_status_t::LPCODEC_ERR_ELEMENT_LIMIT_EXCEEDED,
        };
        if out_buf_len < needed {
            return lpcodec_status_t::LPCODEC_ERR_BUFFER_TOO_SMALL;
        }
        let dst = match unsafe { slice_from_raw_mut(out_buf.cast::<u8>(), needed) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let decoded =
            match decode_array_as_with_threads(bytes, max_elements, num_threads, out_spec) {
                Ok(d) => d,
                Err(e) => return map_err(e),
            };
        if decoded.data.len() != needed {
            return lpcodec_status_t::LPCODEC_ERR_SHAPE_MISMATCH;
        }
        dst.copy_from_slice(&decoded.data);
        if !out_info.is_null() {
            if !out_info.is_aligned() {
                return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
            }
            // SAFETY: `out_info` is non-null and aligned.
            unsafe {
                ptr::write(out_info, fill_chunk_info(&dir));
            }
        }
        lpcodec_status_t::LPCODEC_OK
    })
}

/// Gather a planned ND box with extended reader-side options (`out_dtype`, `rounding`, etc.).
///
/// # Safety
/// `plan` must be a valid live pointer returned by `lpcodec_box_plan_create`, `tile_ptrs` and
/// `tile_lens` must point to `num_tiles` readable entries whose `(tile_ptrs[i], tile_lens[i])`
/// form valid byte slices, `opts` must be null or an aligned readable pointer, and `out_data`
/// must be a non-null aligned writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_box_gather_ex(
    plan: *const lpcodec_box_plan_t,
    tile_ptrs: *const *const u8,
    tile_lens: *const usize,
    num_tiles: usize,
    opts: *const lpcodec_decode_options_t,
    out_data: *mut lpcodec_buffer_t,
) -> lpcodec_status_t {
    ffi_guard(|| {
        if plan.is_null()
            || !plan.is_aligned()
            || out_data.is_null()
            || !out_data.is_aligned()
        {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        }
        // SAFETY: `out_data` is non-null and aligned.
        unsafe {
            ptr::write(
                out_data,
                lpcodec_buffer_t {
                    data: ptr::null_mut(),
                    len: 0,
                    cap: 0,
                },
            );
        }
        // SAFETY: `plan` is non-null and aligned.
        let p = unsafe { &*plan };
        if num_tiles != p.plan.tile_ids().len() {
            return lpcodec_status_t::LPCODEC_ERR_INVALID_CONFIG;
        }
        let (_max_elements, num_threads, out_spec) =
            match resolve_c_decode_options(opts, p.dir.dtype()) {
                Ok(t) => t,
                Err(s) => return s,
            };
        let ptr_slice = match unsafe { slice_from_raw(tile_ptrs, num_tiles) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let len_slice = match unsafe { slice_from_raw(tile_lens, num_tiles) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let mut tiles: Vec<&[u8]> = Vec::with_capacity(num_tiles);
        for (&tp, &tl) in ptr_slice.iter().zip(len_slice.iter()) {
            let s = match unsafe { slice_from_raw(tp, tl) } {
                Ok(sl) => sl,
                Err(e) => return e,
            };
            tiles.push(s);
        }
        let gathered = match gather_box_partial_decode_as_with_threads(
            &p.dir,
            &p.plan,
            &tiles,
            num_threads,
            out_spec,
        ) {
            Ok(g) => g,
            Err(e) => return map_err(e),
        };
        // SAFETY: `out_data` is non-null and aligned.
        unsafe {
            ptr::write(out_data, buffer_from_vec(gathered));
        }
        lpcodec_status_t::LPCODEC_OK
    })
}

unsafe fn run_subchunks_cb_inner(
    bytes: &[u8],
    dir: &ChunkDirectory,
    num_threads: usize,
    out_spec: DecodeOutputSpec,
    cb_fn: unsafe extern "C" fn(
        usize,
        usize,
        *const usize,
        *const usize,
        *const u8,
        usize,
        *mut core::ffi::c_void,
    ) -> core::ffi::c_int,
    user_ctx: *mut core::ffi::c_void,
) -> lpcodec_status_t {
    let n_tiles = dir.sc_lens().len();
    if dir.num_elems() == 0 || n_tiles == 0 {
        return lpcodec_status_t::LPCODEC_OK;
    }
    let eff_threads = if num_threads == 0 {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(n_tiles)
    } else {
        num_threads.min(n_tiles)
    };
    let batch_cap = (eff_threads.max(1) * 2).min(32);

    let mut base = 0usize;
    while base < n_tiles {
        let batch_len = (n_tiles - base).min(batch_cap);
        if eff_threads <= 1 || batch_len == 1 {
            for b in 0..batch_len {
                let tid = base + b;
                let meta = match dir.tile_meta(tid) {
                    Ok(m) => m,
                    Err(e) => return map_err(e),
                };
                let Some(tslice) = bytes.get(meta.byte_offset..meta.byte_offset + meta.byte_len)
                else {
                    return lpcodec_status_t::LPCODEC_ERR_TRUNCATED_INPUT;
                };
                let tile_le = match dir.decode_tile_as_le(tslice, tid, out_spec) {
                    Ok(v) => v,
                    Err(e) => return map_err(e),
                };
                let ndim = meta.shape.len();
                let origin_ptr = if ndim == 0 {
                    ptr::null()
                } else {
                    meta.origin.as_ptr()
                };
                let shape_ptr = if ndim == 0 {
                    ptr::null()
                } else {
                    meta.shape.as_ptr()
                };
                let data_ptr = if tile_le.is_empty() {
                    ptr::null()
                } else {
                    tile_le.as_ptr()
                };
                // SAFETY: `cb_fn` is a caller-supplied C function pointer; slices remain live during call.
                let rc = unsafe {
                    cb_fn(
                        tid,
                        ndim,
                        origin_ptr,
                        shape_ptr,
                        data_ptr,
                        tile_le.len(),
                        user_ctx,
                    )
                };
                if rc != 0 {
                    return lpcodec_status_t::LPCODEC_ERR_CALLBACK_ABORTED;
                }
            }
        } else {
            type DecodedTileItem = Result<(lpcodec_core::SubchunkTileMeta, Vec<u8>), LpcodecError>;
            let mut slots: Vec<Option<DecodedTileItem>> = (0..batch_len).map(|_| None).collect();
            let next_i = std::sync::atomic::AtomicUsize::new(0);
            let workers = eff_threads.min(batch_len);
            let parts: Vec<Vec<(usize, DecodedTileItem)>> =
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(workers);
                    for _ in 0..workers {
                        let next_ref = &next_i;
                        handles.push(s.spawn(move || {
                            let mut local = Vec::new();
                            loop {
                                let bi = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if bi >= batch_len {
                                    break;
                                }
                                let tid = base + bi;
                                let item = dir.tile_meta(tid).and_then(|meta| {
                                    let tslice = bytes
                                        .get(meta.byte_offset..meta.byte_offset + meta.byte_len)
                                        .ok_or(LpcodecError::TruncatedInput)?;
                                    let tile_le = dir.decode_tile_as_le(tslice, tid, out_spec)?;
                                    Ok((meta, tile_le))
                                });
                                local.push((bi, item));
                            }
                            local
                        }));
                    }
                    handles
                        .into_iter()
                        .filter_map(|h| h.join().ok())
                        .collect()
                });
            for part in parts {
                for (bi, item) in part {
                    slots[bi] = Some(item);
                }
            }
            for (bi, slot) in slots.into_iter().enumerate() {
                let tid = base + bi;
                let (meta, tile_le) = match slot {
                    Some(Ok(pair)) => pair,
                    Some(Err(e)) => return map_err(e),
                    None => return lpcodec_status_t::LPCODEC_ERR_INTERNAL_PANIC,
                };
                let ndim = meta.shape.len();
                let origin_ptr = if ndim == 0 {
                    ptr::null()
                } else {
                    meta.origin.as_ptr()
                };
                let shape_ptr = if ndim == 0 {
                    ptr::null()
                } else {
                    meta.shape.as_ptr()
                };
                let data_ptr = if tile_le.is_empty() {
                    ptr::null()
                } else {
                    tile_le.as_ptr()
                };
                // SAFETY: `cb_fn` is invoked sequentially on the caller thread in `tile_idx` order.
                let rc = unsafe {
                    cb_fn(
                        tid,
                        ndim,
                        origin_ptr,
                        shape_ptr,
                        data_ptr,
                        tile_le.len(),
                        user_ctx,
                    )
                };
                if rc != 0 {
                    return lpcodec_status_t::LPCODEC_ERR_CALLBACK_ABORTED;
                }
            }
        }
        base += batch_len;
    }
    lpcodec_status_t::LPCODEC_OK
}

/// Stream decoded ND sub-chunks (in stored wire `dtype`) to visitor callback `cb`.
///
/// # Safety
/// `encoded` must point to `encoded_len` readable bytes (when `encoded_len > 0`), `cb` must be a
/// valid non-null C callback, and `user_ctx` is forwarded verbatim to `cb`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_decode_subchunks_cb(
    encoded: *const u8,
    encoded_len: usize,
    max_elements: usize,
    num_threads: usize,
    cb: lpcodec_subchunk_cb_t,
    user_ctx: *mut core::ffi::c_void,
) -> lpcodec_status_t {
    ffi_guard(|| {
        let Some(cb_fn) = cb else {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        };
        let bytes = match unsafe { slice_from_raw(encoded, encoded_len) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let dir = match parse_chunk_directory(bytes, max_elements) {
            Ok(d) => d,
            Err(e) => return map_err(e),
        };
        let out_spec = DecodeOutputSpec::new(dir.dtype());
        // SAFETY: `bytes`, `dir`, `cb_fn`, and `user_ctx` satisfy `run_subchunks_cb_inner`.
        unsafe { run_subchunks_cb_inner(bytes, &dir, num_threads, out_spec, cb_fn, user_ctx) }
    })
}

/// Stream decoded ND sub-chunks with extended reader-side options (`out_dtype` conversion) to `cb`.
///
/// # Safety
/// `encoded` must point to `encoded_len` readable bytes (when `encoded_len > 0`), `opts` must be
/// null or an aligned readable pointer, and `cb` must be a valid non-null C callback.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpcodec_decode_subchunks_ex_cb(
    encoded: *const u8,
    encoded_len: usize,
    opts: *const lpcodec_decode_options_t,
    cb: lpcodec_subchunk_cb_t,
    user_ctx: *mut core::ffi::c_void,
) -> lpcodec_status_t {
    ffi_guard(|| {
        let Some(cb_fn) = cb else {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        };
        let bytes = match unsafe { slice_from_raw(encoded, encoded_len) } {
            Ok(s) => s,
            Err(s) => return s,
        };
        let max_probe = if opts.is_null() {
            usize::MAX
        } else if !opts.is_aligned() {
            return lpcodec_status_t::LPCODEC_ERR_NULL_POINTER;
        } else {
            // SAFETY: `opts` is non-null and aligned.
            unsafe { (*opts).max_elements }
        };
        let dir = match parse_chunk_directory(bytes, max_probe) {
            Ok(d) => d,
            Err(e) => return map_err(e),
        };
        let (_max_elements, num_threads, out_spec) = match resolve_c_decode_options(opts, dir.dtype())
        {
            Ok(t) => t,
            Err(s) => return s,
        };
        // SAFETY: `bytes`, `dir`, `cb_fn`, and `user_ctx` satisfy `run_subchunks_cb_inner`.
        unsafe { run_subchunks_cb_inner(bytes, &dir, num_threads, out_spec, cb_fn, user_ctx) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn capi_unit_roundtrip_partial_box_and_null_safety() {
        unsafe {
            let ver = CStr::from_ptr(lpcodec_version()).to_str().unwrap();
            assert_eq!(ver, env!("CARGO_PKG_VERSION"));
            assert_eq!(lpcodec_dtype_byte_width(lpcodec_dtype_t::LPCODEC_DTYPE_F32), 4);

            // Null-pointer rejection without panic
            assert_eq!(
                lpcodec_encode(
                    ptr::null(),
                    16,
                    lpcodec_dtype_t::LPCODEC_DTYPE_F32,
                    [4usize].as_ptr(),
                    1,
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                lpcodec_status_t::LPCODEC_ERR_NULL_POINTER
            );

            // 2D float32 encode -> inspect -> decode_into -> box partial decode
            let shape = [16usize, 16usize];
            let subchunk_shape = [8usize, 8usize];
            let mut vals = vec![0.0f32; 256];
            for y in 0..16 {
                for x in 0..16 {
                    vals[y * 16 + x] = (y * 10 + x) as f32 * 0.25;
                }
            }
            vals[0] = f32::NAN;

            let mut cfg = default_c_encode_config();
            lpcodec_encode_config_init(&mut cfg);
            cfg.nodata_kind = lpcodec_nodata_kind_t::LPCODEC_NODATA_FLOAT_NAN;
            cfg.subchunk_shape = subchunk_shape.as_ptr();
            cfg.subchunk_shape_ndim = 2;

            let mut encoded = lpcodec_buffer_t {
                data: ptr::null_mut(),
                len: 0,
                cap: 0,
            };
            let mut stats = lpcodec_encode_stats_t {
                ndim: 0,
                subchunk_shape: [0; LPCODEC_MAX_NDIM],
                num_subchunks: 0,
                mode_all_nodata: 0,
                mode_constant: 0,
                mode_raw: 0,
                mode_lp: 0,
            };
            assert_eq!(
                lpcodec_encode(
                    vals.as_ptr().cast(),
                    vals.len() * 4,
                    lpcodec_dtype_t::LPCODEC_DTYPE_F32,
                    shape.as_ptr(),
                    2,
                    &cfg,
                    &mut encoded,
                    &mut stats,
                ),
                lpcodec_status_t::LPCODEC_OK
            );
            assert_eq!(stats.num_subchunks, 4);

            let mut restored = vec![0u32; 256];
            let mut info: lpcodec_chunk_info_t = std::mem::zeroed();
            assert_eq!(
                lpcodec_decode_into(
                    encoded.data,
                    encoded.len,
                    256,
                    1,
                    restored.as_mut_ptr().cast(),
                    restored.len() * 4,
                    &mut info,
                ),
                lpcodec_status_t::LPCODEC_OK
            );
            assert_eq!(info.num_elems, 256);
            assert_eq!(info.num_subchunks, 4);
            for (i, &v) in vals.iter().enumerate() {
                assert_eq!(restored[i], v.to_bits());
            }

            // Box partial decode [4..12, 4..12]
            let box_start = [4usize, 4usize];
            let box_shape = [8usize, 8usize];
            let mut plan: *mut lpcodec_box_plan_t = ptr::null_mut();
            assert_eq!(
                lpcodec_box_plan_create(
                    encoded.data,
                    encoded.len,
                    256,
                    box_start.as_ptr(),
                    box_shape.as_ptr(),
                    2,
                    &mut plan,
                ),
                lpcodec_status_t::LPCODEC_OK
            );
            let n_tiles = lpcodec_box_plan_num_tiles(plan);
            assert_eq!(n_tiles, 4);
            let enc_slice = std::slice::from_raw_parts(encoded.data, encoded.len);
            let mut ptrs = Vec::with_capacity(n_tiles);
            let mut lens = Vec::with_capacity(n_tiles);
            for slot in 0..n_tiles {
                let mut tid = 0usize;
                let mut off = 0u64;
                let mut len = 0u64;
                let mut to_end = false;
                assert_eq!(
                    lpcodec_box_plan_tile_range(
                        plan,
                        slot,
                        &mut tid,
                        &mut off,
                        &mut len,
                        &mut to_end,
                    ),
                    lpcodec_status_t::LPCODEC_OK
                );
                let s = off as usize;
                let e = if to_end { enc_slice.len() } else { s + len as usize };
                ptrs.push(enc_slice[s..e].as_ptr());
                lens.push(e - s);
            }
            let mut box_buf = lpcodec_buffer_t {
                data: ptr::null_mut(),
                len: 0,
                cap: 0,
            };
            assert_eq!(
                lpcodec_box_plan_gather(
                    plan,
                    ptrs.as_ptr(),
                    lens.as_ptr(),
                    n_tiles,
                    1,
                    &mut box_buf,
                ),
                lpcodec_status_t::LPCODEC_OK
            );
            assert_eq!(box_buf.len, 64 * 4);
            let got_bytes = std::slice::from_raw_parts(box_buf.data, box_buf.len);
            let mut idx = 0usize;
            for y in 4..12 {
                for x in 4..12 {
                    let word = u32::from_le_bytes(got_bytes[idx * 4..idx * 4 + 4].try_into().unwrap());
                    assert_eq!(word, vals[y * 16 + x].to_bits());
                    idx += 1;
                }
            }

            lpcodec_box_plan_free(plan);
            lpcodec_buffer_free(&mut box_buf);
            // Double-free on zeroed buffer must be a safe no-op
            lpcodec_buffer_free(&mut box_buf);
            lpcodec_buffer_free(&mut encoded);
        }
    }
}
