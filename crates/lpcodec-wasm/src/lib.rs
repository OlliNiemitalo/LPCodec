#![deny(unsafe_op_in_unsafe_fn)]

//! Zero-external-dependency WebAssembly (`wasm32-unknown-unknown`) exports wrapping the
//! Verus-verified `lpcodec` (`LPCodec1`) Rust core for browsers, Web Workers, `zarrita`, and Node.js.
//!
//! Design notes:
//! - Uses handle-based slot storage for partial-decode plans (`u32` handle IDs) rather than raw
//!   pointers across async `fetch` range reads so `WebAssembly.Memory.grow` never invalidates handles.
//! - Passes `num_threads = 1` inside a single WASM instance and accepts WebCrypto-generated 128-bit
//!   keys from JS for `dither = "auto"`, avoiding `std::thread::scope` and `RandomState` on bare
//!   `wasm32-unknown-unknown`.

use std::cell::RefCell;
use std::mem::{ManuallyDrop, size_of};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use lpcodec::{
    BoxPartialDecodePlan, ChunkDirectory, DimPlan, DitherMode, Dtype, Effort, EncodeConfig,
    LpcodecError, NodataValue, OrderStrategy, Tolerance, decode_array_with_threads,
    derive_chunk_key, encode_array, encode_array_heteroscedastic, encode_array_noise_sigma_map,
    gather_box_partial_decode_with_threads, parse_chunk_directory, parse_chunk_directory_prefix,
    plan_box_partial_decode,
};

pub const LPW_OK: u32 = 0;
pub const LPW_ERR_GENERAL: u32 = 1;
pub const LPW_ERR_TRUNCATED: u32 = 2;

#[derive(Clone, Default)]
struct MetaState {
    dtype_id: u32,
    shape: Vec<usize>,
    sc_shape: Vec<usize>,
    grid_dims: Vec<usize>,
    num_elems: usize,
    num_subchunks: usize,
    data_offset: usize,
    nodata_kind: u32,
    nodata_bits: u64,
}

struct BoxPlanEntry {
    dir: ChunkDirectory,
    plan: BoxPartialDecodePlan,
}

#[derive(Default)]
struct WasmState {
    last_status: u32,
    last_out: Vec<u8>,
    last_err: String,
    last_meta: MetaState,
    box_plans: Vec<Option<BoxPlanEntry>>,
}

thread_local! {
    static STATE: RefCell<WasmState> = RefCell::new(WasmState::default());
}

fn dtype_to_id(dt: Dtype) -> u32 {
    match dt {
        Dtype::I8 => 0,
        Dtype::U8 => 1,
        Dtype::I16 => 2,
        Dtype::U16 => 3,
        Dtype::I32 => 4,
        Dtype::U32 => 5,
        Dtype::I64 => 6,
        Dtype::U64 => 7,
        Dtype::F32 => 8,
        Dtype::F64 => 9,
        Dtype::F16 => 10,
        Dtype::BF16 => 11,
    }
}

fn set_ok_out(out: Vec<u8>, meta: Option<MetaState>) -> u32 {
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        st.last_status = LPW_OK;
        st.last_err.clear();
        st.last_out = out;
        if let Some(m) = meta {
            st.last_meta = m;
        }
    });
    LPW_OK
}

fn set_ok_meta(meta: MetaState) -> u32 {
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        st.last_status = LPW_OK;
        st.last_err.clear();
        st.last_meta = meta;
    });
    LPW_OK
}

fn set_err(code: u32, msg: impl Into<String>) -> u32 {
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        st.last_status = code;
        st.last_err = msg.into();
    });
    code
}

fn set_lp_err(err: LpcodecError) -> u32 {
    let code = match err {
        LpcodecError::TruncatedInput => LPW_ERR_TRUNCATED,
        _ => LPW_ERR_GENERAL,
    };
    set_err(code, err.to_string())
}

fn meta_from_dir(dir: &ChunkDirectory) -> MetaState {
    let (nodata_kind, nodata_bits) = match dir.nodata() {
        NodataValue::None => (0u32, 0u64),
        NodataValue::Bits(b) => (1u32, b),
        NodataValue::FloatNaN => (2u32, 0u64),
    };
    MetaState {
        dtype_id: dtype_to_id(dir.dtype()),
        shape: dir.shape().to_vec(),
        sc_shape: dir.sc_shape().to_vec(),
        grid_dims: dir.grid_dims().to_vec(),
        num_elems: dir.num_elems(),
        num_subchunks: dir.sc_lens().len(),
        data_offset: dir.data_offset(),
        nodata_kind,
        nodata_bits,
    }
}

unsafe fn raw_slice<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], String> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() || !ptr.is_aligned() {
        return Err("null or misaligned WASM buffer pointer".into());
    }
    let bytes = len
        .checked_mul(size_of::<T>())
        .ok_or_else(|| "WASM slice byte length overflow".to_string())?;
    if bytes > isize::MAX as usize {
        return Err("WASM slice exceeds isize::MAX".into());
    }
    // SAFETY: pointer is non-null, aligned, and within WASM linear memory size invariants.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

fn guard_u32<F: FnOnce() -> u32>(f: F) -> u32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(code) => code,
        Err(_) => set_err(LPW_ERR_GENERAL, "unexpected panic caught at WASM boundary"),
    }
}

/// Allocate `len` zero-initialized bytes in WASM linear memory (`null` if `len == 0` or `> isize::MAX`).
#[unsafe(no_mangle)]
pub extern "C" fn lpw_alloc(len: usize) -> *mut u8 {
    if len == 0 || len > isize::MAX as usize {
        return ptr::null_mut();
    }
    let mut v = ManuallyDrop::new(vec![0u8; len]);
    v.as_mut_ptr()
}

/// Free a buffer previously allocated by [`lpw_alloc`] with exact `len`.
///
/// # Safety
/// If `len > 0` and `ptr` is non-null, `(ptr, len)` must have been returned by [`lpw_alloc`] and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpw_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 || len > isize::MAX as usize {
        return;
    }
    // SAFETY: allocated with `vec![0u8; len]` (`len == capacity == len`).
    unsafe {
        drop(Vec::from_raw_parts(ptr, len, len));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_last_status() -> u32 {
    STATE.with(|c| c.borrow().last_status)
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_out_ptr() -> *const u8 {
    STATE.with(|c| {
        let st = c.borrow();
        if st.last_out.is_empty() {
            ptr::null()
        } else {
            st.last_out.as_ptr()
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_out_len() -> usize {
    STATE.with(|c| c.borrow().last_out.len())
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_clear_out() {
    STATE.with(|c| {
        let mut st = c.borrow_mut();
        st.last_out = Vec::new();
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_err_ptr() -> *const u8 {
    STATE.with(|c| {
        let st = c.borrow();
        if st.last_err.is_empty() {
            ptr::null()
        } else {
            st.last_err.as_ptr()
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_err_len() -> usize {
    STATE.with(|c| c.borrow().last_err.len())
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_meta_dtype() -> u32 {
    STATE.with(|c| c.borrow().last_meta.dtype_id)
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_meta_ndim() -> usize {
    STATE.with(|c| c.borrow().last_meta.shape.len())
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_meta_shape_at(axis: usize) -> usize {
    STATE.with(|c| c.borrow().last_meta.shape.get(axis).copied().unwrap_or(0))
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_meta_sc_shape_at(axis: usize) -> usize {
    STATE.with(|c| c.borrow().last_meta.sc_shape.get(axis).copied().unwrap_or(0))
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_meta_grid_at(axis: usize) -> usize {
    STATE.with(|c| c.borrow().last_meta.grid_dims.get(axis).copied().unwrap_or(0))
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_meta_num_elems() -> usize {
    STATE.with(|c| c.borrow().last_meta.num_elems)
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_meta_num_subchunks() -> usize {
    STATE.with(|c| c.borrow().last_meta.num_subchunks)
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_meta_data_offset() -> usize {
    STATE.with(|c| c.borrow().last_meta.data_offset)
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_meta_nodata_kind() -> u32 {
    STATE.with(|c| c.borrow().last_meta.nodata_kind)
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_meta_nodata_bits_lo() -> u32 {
    STATE.with(|c| c.borrow().last_meta.nodata_bits as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_meta_nodata_bits_hi() -> u32 {
    STATE.with(|c| (c.borrow().last_meta.nodata_bits >> 32) as u32)
}

/// Decode a full `LPCodec1` chunk buffer into `LAST_OUT` and `LAST_META`.
///
/// # Safety
/// `enc_ptr` must point to `enc_len` readable bytes when `enc_len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpw_decode(
    enc_ptr: *const u8,
    enc_len: usize,
    max_elements: usize,
) -> u32 {
    guard_u32(|| {
        let encoded = match unsafe { raw_slice(enc_ptr, enc_len) } {
            Ok(s) => s,
            Err(m) => return set_err(LPW_ERR_GENERAL, m),
        };
        let dir = match parse_chunk_directory(encoded, max_elements) {
            Ok(d) => d,
            Err(e) => return set_lp_err(e),
        };
        let meta = meta_from_dir(&dir);
        let decoded = match decode_array_with_threads(encoded, max_elements, 1) {
            Ok(d) => d,
            Err(e) => return set_lp_err(e),
        };
        set_ok_out(decoded.data, Some(meta))
    })
}

/// Parse a full `LPCodec1` chunk header and directory into `LAST_META`.
///
/// # Safety
/// `enc_ptr` must point to `enc_len` readable bytes when `enc_len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpw_inspect(
    enc_ptr: *const u8,
    enc_len: usize,
    max_elements: usize,
) -> u32 {
    guard_u32(|| {
        let encoded = match unsafe { raw_slice(enc_ptr, enc_len) } {
            Ok(s) => s,
            Err(m) => return set_err(LPW_ERR_GENERAL, m),
        };
        let dir = match parse_chunk_directory(encoded, max_elements) {
            Ok(d) => d,
            Err(e) => return set_lp_err(e),
        };
        set_ok_meta(meta_from_dir(&dir))
    })
}

/// Parse an `LPCodec1` chunk header and directory from a byte prefix into `LAST_META`.
/// Returns `LPW_ERR_TRUNCATED` (`2`) when the prefix window needs to be widened.
///
/// # Safety
/// `pre_ptr` must point to `pre_len` readable bytes when `pre_len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpw_inspect_prefix(
    pre_ptr: *const u8,
    pre_len: usize,
    max_elements: usize,
) -> u32 {
    guard_u32(|| {
        let prefix = match unsafe { raw_slice(pre_ptr, pre_len) } {
            Ok(s) => s,
            Err(m) => return set_err(LPW_ERR_GENERAL, m),
        };
        let dir = match parse_chunk_directory_prefix(prefix, max_elements) {
            Ok(d) => d,
            Err(e) => return set_lp_err(e),
        };
        set_ok_meta(meta_from_dir(&dir))
    })
}

/// Create a verified box partial-decode plan from a byte prefix, returning a non-zero slot handle
/// (`0` on error; check [`lpw_last_status`] for `LPW_ERR_TRUNCATED`).
///
/// # Safety
/// `pre_ptr` must point to `pre_len` readable bytes, and `start_ptr` / `shape_ptr` must each point
/// to `ndim` readable `u32` elements when `ndim > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpw_box_plan_create(
    pre_ptr: *const u8,
    pre_len: usize,
    max_elements: usize,
    start_ptr: *const u32,
    shape_ptr: *const u32,
    ndim: usize,
) -> u32 {
    match catch_unwind(AssertUnwindSafe(|| -> u32 {
        let prefix = match unsafe { raw_slice(pre_ptr, pre_len) } {
            Ok(s) => s,
            Err(m) => {
                set_err(LPW_ERR_GENERAL, m);
                return 0;
            }
        };
        let starts_u32 = match unsafe { raw_slice(start_ptr, ndim) } {
            Ok(s) => s,
            Err(m) => {
                set_err(LPW_ERR_GENERAL, m);
                return 0;
            }
        };
        let shapes_u32 = match unsafe { raw_slice(shape_ptr, ndim) } {
            Ok(s) => s,
            Err(m) => {
                set_err(LPW_ERR_GENERAL, m);
                return 0;
            }
        };
        let dir = match parse_chunk_directory_prefix(prefix, max_elements) {
            Ok(d) => d,
            Err(e) => {
                set_lp_err(e);
                return 0;
            }
        };
        let starts: Vec<usize> = starts_u32.iter().map(|&v| v as usize).collect();
        let shapes: Vec<usize> = shapes_u32.iter().map(|&v| v as usize).collect();
        let plan = match plan_box_partial_decode(&dir, &starts, &shapes) {
            Ok(p) => p,
            Err(e) => {
                set_lp_err(e);
                return 0;
            }
        };
        let meta = meta_from_dir(&dir);
        STATE.with(|cell| {
            let mut st = cell.borrow_mut();
            st.last_status = LPW_OK;
            st.last_err.clear();
            st.last_meta = meta;
            if let Some((idx, slot)) = st
                .box_plans
                .iter_mut()
                .enumerate()
                .find(|(_, s)| s.is_none())
            {
                *slot = Some(BoxPlanEntry { dir, plan });
                (idx + 1) as u32
            } else {
                st.box_plans.push(Some(BoxPlanEntry { dir, plan }));
                st.box_plans.len() as u32
            }
        })
    })) {
        Ok(h) => h,
        Err(_) => {
            set_err(LPW_ERR_GENERAL, "unexpected panic in lpw_box_plan_create");
            0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_box_plan_num_tiles(handle: u32) -> usize {
    if handle == 0 {
        return 0;
    }
    STATE.with(|c| {
        c.borrow()
            .box_plans
            .get((handle - 1) as usize)
            .and_then(Option::as_ref)
            .map(|e| e.plan.tile_ids().len())
            .unwrap_or(0)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_box_plan_num_elems(handle: u32) -> usize {
    if handle == 0 {
        return 0;
    }
    STATE.with(|c| {
        c.borrow()
            .box_plans
            .get((handle - 1) as usize)
            .and_then(Option::as_ref)
            .map(|e| e.plan.num_elems())
            .unwrap_or(0)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_box_plan_dtype(handle: u32) -> u32 {
    if handle == 0 {
        return u32::MAX;
    }
    STATE.with(|c| {
        c.borrow()
            .box_plans
            .get((handle - 1) as usize)
            .and_then(Option::as_ref)
            .map(|e| dtype_to_id(e.dir.dtype()))
            .unwrap_or(u32::MAX)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_box_plan_tile_id(handle: u32, slot: usize) -> usize {
    if handle == 0 {
        return 0;
    }
    STATE.with(|c| {
        c.borrow()
            .box_plans
            .get((handle - 1) as usize)
            .and_then(Option::as_ref)
            .and_then(|e| e.plan.tile_ids().get(slot).copied())
            .unwrap_or(0)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_box_plan_tile_offset_f64(handle: u32, slot: usize) -> f64 {
    if handle == 0 {
        return -1.0;
    }
    STATE.with(|c| {
        c.borrow()
            .box_plans
            .get((handle - 1) as usize)
            .and_then(Option::as_ref)
            .and_then(|e| e.plan.tile_byte_ranges().get(slot).copied())
            .map(|(off, _)| off as f64)
            .unwrap_or(-1.0)
    })
}

/// Returns the byte length of `slot`, or `-1.0` when the single sub-chunk extends to EOF.
#[unsafe(no_mangle)]
pub extern "C" fn lpw_box_plan_tile_length_f64(handle: u32, slot: usize) -> f64 {
    if handle == 0 {
        return -2.0;
    }
    STATE.with(|c| {
        c.borrow()
            .box_plans
            .get((handle - 1) as usize)
            .and_then(Option::as_ref)
            .and_then(|e| e.plan.tile_byte_ranges().get(slot).copied())
            .map(|(_, maybe_len)| match maybe_len {
                Some(l) => l as f64,
                None => -1.0,
            })
            .unwrap_or(-2.0)
    })
}

/// Gather and decode intersecting sub-chunks concatenated in `concat_ptr[..concat_len]` with byte
/// lengths `lens_ptr[..num_tiles]` into `LAST_OUT`.
///
/// # Safety
/// `concat_ptr` must point to `concat_len` readable bytes, and `lens_ptr` to `num_tiles` readable `u32` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpw_box_plan_gather(
    handle: u32,
    concat_ptr: *const u8,
    concat_len: usize,
    lens_ptr: *const u32,
    num_tiles: usize,
) -> u32 {
    guard_u32(|| {
        if handle == 0 {
            return set_err(LPW_ERR_GENERAL, "invalid box partial-decode handle");
        }
        let concat_bytes = match unsafe { raw_slice(concat_ptr, concat_len) } {
            Ok(s) => s,
            Err(m) => return set_err(LPW_ERR_GENERAL, m),
        };
        let lens = match unsafe { raw_slice(lens_ptr, num_tiles) } {
            Ok(s) => s,
            Err(m) => return set_err(LPW_ERR_GENERAL, m),
        };
        let mut slices: Vec<&[u8]> = Vec::with_capacity(num_tiles);
        let mut pos = 0usize;
        for &l_u32 in lens {
            let l = l_u32 as usize;
            let end = match pos.checked_add(l) {
                Some(e) if e <= concat_bytes.len() => e,
                _ => return set_err(LPW_ERR_GENERAL, "concatenated tile slice bounds mismatch"),
            };
            slices.push(&concat_bytes[pos..end]);
            pos = end;
        }
        if pos != concat_bytes.len() {
            return set_err(LPW_ERR_GENERAL, "unused trailing bytes in concatenated tile buffer");
        }

        let res = STATE.with(|cell| {
            let st = cell.borrow();
            let Some(Some(entry)) = st.box_plans.get((handle - 1) as usize) else {
                return Err(Err("box plan handle not found".to_string()));
            };
            gather_box_partial_decode_with_threads(&entry.dir, &entry.plan, &slices, 1)
                .map_err(Ok)
        });

        match res {
            Ok(bytes) => set_ok_out(bytes, None),
            Err(Ok(lp_err)) => set_lp_err(lp_err),
            Err(Err(msg)) => set_err(LPW_ERR_GENERAL, msg),
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn lpw_box_plan_free(handle: u32) {
    if handle == 0 {
        return;
    }
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        if let Some(slot) = st.box_plans.get_mut((handle - 1) as usize) {
            *slot = None;
        }
    });
}

/// Derive a deterministic 128-bit chunk dither key (`4 x u32`) from `seed_ptr[0..4]` and
/// `coords_u64_pairs_ptr[0 .. 2 * ndim]` (`[lo0, hi0, lo1, hi1, ...]`).
///
/// # Safety
/// `seed_ptr` must point to 4 readable `u32` words, `coords_u64_pairs_ptr` to `2 * ndim` readable
/// `u32` words (when `ndim > 0`), and `out_key_ptr` to 4 writable `u32` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lpw_derive_chunk_key(
    seed_ptr: *const u32,
    coords_u64_pairs_ptr: *const u32,
    ndim: usize,
    out_key_ptr: *mut u32,
) -> u32 {
    guard_u32(|| {
        let seed_slice = match unsafe { raw_slice(seed_ptr, 4) } {
            Ok(s) => s,
            Err(m) => return set_err(LPW_ERR_GENERAL, m),
        };
        let pair_len = match ndim.checked_mul(2) {
            Some(n) => n,
            None => return set_err(LPW_ERR_GENERAL, "ndim overflow"),
        };
        let pairs = match unsafe { raw_slice(coords_u64_pairs_ptr, pair_len) } {
            Ok(s) => s,
            Err(m) => return set_err(LPW_ERR_GENERAL, m),
        };
        if out_key_ptr.is_null() || !out_key_ptr.is_aligned() {
            return set_err(LPW_ERR_GENERAL, "null out_key_ptr");
        }
        let mut coords = Vec::with_capacity(ndim);
        for c in pairs.chunks_exact(2) {
            coords.push((c[0] as u64) | ((c[1] as u64) << 32));
        }
        let seed_u128 = (seed_slice[0] as u128)
            | ((seed_slice[1] as u128) << 32)
            | ((seed_slice[2] as u128) << 64)
            | ((seed_slice[3] as u128) << 96);
        let derived = derive_chunk_key(seed_u128, &coords);
        let words = [
            derived as u32,
            (derived >> 32) as u32,
            (derived >> 64) as u32,
            (derived >> 96) as u32,
        ];
        // SAFETY: `out_key_ptr` is non-null and aligned for 4 `u32` words.
        unsafe {
            for (i, w) in words.into_iter().enumerate() {
                ptr::write(out_key_ptr.add(i), w);
            }
        }
        set_err(LPW_OK, String::new())
    })
}

/// Encode a little-endian C-contiguous ND array into `LAST_OUT`.
///
/// - `tol_mode`: `0=Lossless`, `1=LosslessUnsignedZero`, `2=Absolute`, `3=RelativeKeepbits`,
///   `4=RelativeKeepbitsUnsignedZero`, `5=RelativeMaxError`, `6=RelativeDb`, `7=CfPhysicalError`,
///   `8=NoiseSigma`, `9=ScaleOffsetError`
/// - `dither_mode`: `0=None`, `3=Seeded(dither_key_ptr[0..4])`, `4=SeededWithRelative(dither_key_ptr[0..4])`
///   (JS maps `"auto"` / `"auto_with_relative"` to WebCrypto-seeded `3` / `4` on WASM).
/// - `map_kind`: `0=none`, `1=max_error_map` (`map_ptr[..map_len]` LE `f64`),
///   `2=noise_sigma_map` (`map_ptr[..map_len]` LE `f64`, step ratio `tol_param_a`).
///
/// # Safety
/// All non-empty pointer/length pairs must reference valid initialized WASM linear-memory slices.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn lpw_encode(
    data_ptr: *const u8,
    data_len: usize,
    dtype_id: u32,
    shape_ptr: *const u32,
    ndim: usize,
    effort_id: u32,
    tol_mode: u32,
    tol_param_a: f64,
    tol_param_b: f64,
    tol_keepbits: u32,
    nodata_kind: u32,
    nodata_bits_lo: u32,
    nodata_bits_hi: u32,
    subchunk_target_elems: usize,
    sc_shape_ptr: *const u32,
    sc_shape_ndim: usize,
    dim_order_ptr: *const u32,
    dim_order_ndim: usize,
    dither_mode: u32,
    dither_key_ptr: *const u32,
    preserve_signed_zero: i32,
    preserve_zero_in_lossy: u32,
    has_exact_special_bits: u32,
    exact_bits_lo: u32,
    exact_bits_hi: u32,
    map_kind: u32,
    map_ptr: *const u8,
    map_len: usize,
) -> u32 {
    guard_u32(|| {
        if dtype_id > u8::MAX as u32 {
            return set_err(LPW_ERR_GENERAL, "unsupported dtype_id");
        }
        let Some(dt) = Dtype::from_id(dtype_id as u8) else {
            return set_err(LPW_ERR_GENERAL, "unsupported dtype_id");
        };
        let raw_bytes = match unsafe { raw_slice(data_ptr, data_len) } {
            Ok(s) => s,
            Err(m) => return set_err(LPW_ERR_GENERAL, m),
        };
        let shape_u32 = match unsafe { raw_slice(shape_ptr, ndim) } {
            Ok(s) => s,
            Err(m) => return set_err(LPW_ERR_GENERAL, m),
        };
        let shape: Vec<usize> = shape_u32.iter().map(|&v| v as usize).collect();

        let effort = match effort_id {
            0 => Effort::Fast,
            1 => Effort::Default,
            2 => Effort::Best,
            _ => return set_err(LPW_ERR_GENERAL, "invalid effort"),
        };
        let mut cfg = EncodeConfig::with_effort(effort);
        cfg.num_threads = 1;

        cfg.tolerance = match tol_mode {
            0 => Tolerance::Lossless,
            1 => Tolerance::LosslessUnsignedZero,
            2 => {
                if !tol_param_a.is_finite() || tol_param_a < 0.0 {
                    return set_err(LPW_ERR_GENERAL, "absolute max_error must be finite and >= 0");
                }
                Tolerance::Absolute {
                    max_error: tol_param_a,
                }
            }
            3 => Tolerance::Relative {
                keepbits: tol_keepbits,
            },
            4 => Tolerance::RelativeUnsignedZero {
                keepbits: tol_keepbits,
            },
            5 => {
                if !tol_param_a.is_finite() || tol_param_a <= 0.0 {
                    return set_err(LPW_ERR_GENERAL, "relative max_rel_error must be finite and > 0");
                }
                Tolerance::relative_max_error(tol_param_a)
            }
            6 => {
                if !tol_param_a.is_finite() || tol_param_a <= 0.0 {
                    return set_err(LPW_ERR_GENERAL, "relative max_error_db must be finite and > 0");
                }
                Tolerance::relative_db(tol_param_a)
            }
            7 => {
                if !tol_param_a.is_finite()
                    || tol_param_a < 0.0
                    || !tol_param_b.is_finite()
                    || tol_param_b == 0.0
                {
                    return set_err(
                        LPW_ERR_GENERAL,
                        "cf_physical_error requires finite phys_max_error >= 0 and non-zero scale_factor",
                    );
                }
                Tolerance::from_cf_physical_error(tol_param_a, tol_param_b)
            }
            8 => {
                if !tol_param_a.is_finite()
                    || tol_param_a < 0.0
                    || !tol_param_b.is_finite()
                    || tol_param_b < 0.0
                {
                    return set_err(
                        LPW_ERR_GENERAL,
                        "noise_sigma requires finite non-negative sigma and step_over_sigma",
                    );
                }
                Tolerance::from_noise_sigma(tol_param_a, tol_param_b)
            }
            9 => {
                if !tol_param_a.is_finite()
                    || tol_param_a < 0.0
                    || !tol_param_b.is_finite()
                    || tol_param_b == 0.0
                {
                    return set_err(
                        LPW_ERR_GENERAL,
                        "scale_offset_error requires finite phys_max_error >= 0 and non-zero scale",
                    );
                }
                Tolerance::from_scale_offset_error(tol_param_a, tol_param_b)
            }
            _ => return set_err(LPW_ERR_GENERAL, "invalid tolerance mode"),
        };

        let nodata_bits = (nodata_bits_lo as u64) | ((nodata_bits_hi as u64) << 32);
        cfg.nodata = match nodata_kind {
            0 => NodataValue::None,
            1 => {
                if (nodata_bits & dt.width_mask()) != nodata_bits {
                    return set_err(LPW_ERR_GENERAL, "nodata_bits out of range for dtype");
                }
                NodataValue::Bits(nodata_bits)
            }
            2 => {
                if !dt.is_float() {
                    return set_err(LPW_ERR_GENERAL, "float_nan nodata requires float dtype");
                }
                NodataValue::FloatNaN
            }
            _ => return set_err(LPW_ERR_GENERAL, "invalid nodata_kind"),
        };

        if subchunk_target_elems == 0 {
            return set_err(LPW_ERR_GENERAL, "subchunk_target_elems must be >= 1");
        }
        cfg.subchunk_target_elems = subchunk_target_elems;

        if sc_shape_ndim > 0 {
            if sc_shape_ndim != ndim {
                return set_err(LPW_ERR_GENERAL, "subchunk_shape length mismatch");
            }
            let sc_u32 = match unsafe { raw_slice(sc_shape_ptr, sc_shape_ndim) } {
                Ok(s) => s,
                Err(m) => return set_err(LPW_ERR_GENERAL, m),
            };
            cfg.subchunk_shape = Some(sc_u32.iter().map(|&v| v as usize).collect());
        }

        if dim_order_ndim > 0 {
            if dim_order_ndim != ndim {
                return set_err(LPW_ERR_GENERAL, "dim_order length mismatch");
            }
            let ord_u32 = match unsafe { raw_slice(dim_order_ptr, dim_order_ndim) } {
                Ok(s) => s,
                Err(m) => return set_err(LPW_ERR_GENERAL, m),
            };
            let perm: Vec<usize> = ord_u32.iter().map(|&v| v as usize).collect();
            let plan = match DimPlan::from_perm(perm) {
                Ok(p) => p,
                Err(e) => return set_lp_err(e),
            };
            cfg.order_strategy = OrderStrategy::Fixed(plan);
        }

        cfg.dither = match dither_mode {
            0 => DitherMode::None,
            3 | 4 => {
                let ks = match unsafe { raw_slice(dither_key_ptr, 4) } {
                    Ok(s) => s,
                    Err(m) => return set_err(LPW_ERR_GENERAL, m),
                };
                let key = [ks[0], ks[1], ks[2], ks[3]];
                if dither_mode == 3 {
                    DitherMode::Seeded(key)
                } else {
                    DitherMode::SeededWithRelative(key)
                }
            }
            _ => return set_err(LPW_ERR_GENERAL, "invalid WASM dither_mode"),
        };

        cfg.preserve_signed_zero = match preserve_signed_zero {
            -1 => None,
            0 => Some(false),
            1 => Some(true),
            _ => return set_err(LPW_ERR_GENERAL, "invalid preserve_signed_zero"),
        };
        cfg.preserve_zero_in_lossy = preserve_zero_in_lossy != 0;
        cfg.exact_special_bits = if has_exact_special_bits != 0 {
            Some((exact_bits_lo as u64) | ((exact_bits_hi as u64) << 32))
        } else {
            None
        };

        let res = match map_kind {
            0 => encode_array(raw_bytes, dt, &shape, &cfg),
            1 => {
                let map_bytes = match unsafe { raw_slice(map_ptr, map_len) } {
                    Ok(s) => s,
                    Err(m) => return set_err(LPW_ERR_GENERAL, m),
                };
                encode_array_heteroscedastic(raw_bytes, dt, &shape, &cfg, map_bytes)
            }
            2 => {
                let map_bytes = match unsafe { raw_slice(map_ptr, map_len) } {
                    Ok(s) => s,
                    Err(m) => return set_err(LPW_ERR_GENERAL, m),
                };
                encode_array_noise_sigma_map(raw_bytes, dt, &shape, &cfg, map_bytes, tol_param_a)
            }
            _ => return set_err(LPW_ERR_GENERAL, "invalid map_kind"),
        };

        match res {
            Ok((encoded, _stats)) => set_ok_out(encoded, None),
            Err(e) => set_lp_err(e),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_ffi_exports_roundtrip_and_box_partial() {
        unsafe {
            let vals: Vec<f32> = (0..64).map(|i| if i == 0 { f32::NAN } else { i as f32 * 0.5 }).collect();
            let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            let shape = [8u32, 8u32];
            let sc_shape = [4u32, 4u32];
            let key = [1u32, 2, 3, 4];

            let rc = lpw_encode(
                raw.as_ptr(),
                raw.len(),
                8, // F32
                shape.as_ptr(),
                2,
                1, // Default
                0, // Lossless
                0.0,
                0.0,
                0,
                2, // FloatNaN
                0,
                0,
                16384,
                sc_shape.as_ptr(),
                2,
                ptr::null(),
                0,
                3, // Seeded
                key.as_ptr(),
                1,
                1,
                0,
                0,
                0,
                0,
                ptr::null(),
                0,
            );
            assert_eq!(rc, LPW_OK);
            let encoded = std::slice::from_raw_parts(lpw_out_ptr(), lpw_out_len()).to_vec();

            assert_eq!(lpw_decode(encoded.as_ptr(), encoded.len(), 64), LPW_OK);
            let decoded = std::slice::from_raw_parts(lpw_out_ptr(), lpw_out_len()).to_vec();
            assert_eq!(decoded, raw);
            assert_eq!(lpw_meta_dtype(), 8);
            assert_eq!(lpw_meta_num_subchunks(), 4);

            let starts = [2u32, 2u32];
            let lens = [4u32, 4u32];
            let h = lpw_box_plan_create(
                encoded.as_ptr(),
                encoded.len(),
                64,
                starts.as_ptr(),
                lens.as_ptr(),
                2,
            );
            assert!(h >= 1);
            let nt = lpw_box_plan_num_tiles(h);
            assert_eq!(nt, 4);
            let mut concat = Vec::new();
            let mut tile_lens = Vec::new();
            for s in 0..nt {
                let off = lpw_box_plan_tile_offset_f64(h, s) as usize;
                let l = lpw_box_plan_tile_length_f64(h, s);
                let slice = if l < 0.0 {
                    &encoded[off..]
                } else {
                    &encoded[off..off + (l as usize)]
                };
                concat.extend_from_slice(slice);
                tile_lens.push(slice.len() as u32);
            }
            assert_eq!(
                lpw_box_plan_gather(
                    h,
                    concat.as_ptr(),
                    concat.len(),
                    tile_lens.as_ptr(),
                    nt
                ),
                LPW_OK
            );
            assert_eq!(lpw_out_len(), 16 * 4);
            lpw_box_plan_free(h);
        }
    }
}
