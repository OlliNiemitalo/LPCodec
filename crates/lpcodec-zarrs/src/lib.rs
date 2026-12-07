//! Zarr v3 (`zarrs`) `ArrayToBytes` codec adapter for `LPCodecD` (draft).
//!
//! Features:
//! - Automatic `zarrs` plugin registration under V3 name `"lpcodec.draft"` (and experimental URI
//!   `"https://github.com/OlliNiemitalo/LPCodec#lpcodec-draft"`), so `Array::open` automatically
//!   instantiates `LpcodecCodec` from Zarr v3 metadata.
//! - Supports all 12 LPCodec dtypes (`int8..uint64`, `float16`, `bfloat16`, `float32`, `float64`).
//! - Automatically maps Zarr v3 `fill_value` (`NaN` -> `NodataValue::FloatNaN`, scalar ->
//!   `NodataValue::Bits`) according to `nodata_mode` (`"fill_value"`, `"nan_only"`, or `"none"`).
//! - Exposes lossless and noise-floor-calibrated bounded-error `Tolerance` settings in JSON metadata.
//! - Implements true sub-chunk `ArrayPartialDecoderTraits` (`partial_read: true, partial_decode: true`)
//!   leveraging `lpcodec`'s Verus-verified `parse_chunk_directory_prefix` and `decode_one_subchunk`
//!   so subset reads fetch and decode ONLY the intersecting ND sub-chunks.

use std::borrow::Cow;
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::Arc;

use lpcodec::dtype::write_raw_element;
use lpcodec::float_map::canonical_nan_bits;
use lpcodec::order::compute_strides;
use lpcodec::{
    ChunkDirectory, DimPlan, Dtype, Effort, EncodeConfig, NodataValue, OrderStrategy, Tolerance,
    decode_array, decode_one_subchunk, encode_array, parse_chunk_directory_prefix,
};
use serde::{Deserialize, Serialize};
use zarrs::array::{ArrayBytes, ArrayBytesRaw, ChunkShapeTraits, DataType, FillValue, Indexer, data_type};
use zarrs::metadata::Configuration;
use zarrs::metadata::v3::MetadataV3;
use zarrs::plugin::{PluginCreateError, ZarrVersion};
use zarrs::storage::StorageError;
use zarrs::storage::byte_range::ByteRange;
use zarrs_codec::{
    ArrayCodecTraits, ArrayPartialDecoderTraits, ArrayToBytesCodecTraits,
    BytesPartialDecoderTraits, BytesRepresentation, Codec, CodecError, CodecMetadataOptions,
    CodecOptions, CodecPluginV3, CodecTraits, CodecTraitsV3, PartialDecoderCapability,
    PartialEncoderCapability, RecommendedConcurrency,
};

/// Zarr v3 codec identifier for the draft `LPCodecD` bitstream (pre-freeze).
pub const LPCODEC_V3_NAME: &str = "lpcodec.draft";
/// Experimental URI alias for `LPCodecD` in Zarr v3 metadata.
pub const LPCODEC_V3_URI: &str = "https://github.com/OlliNiemitalo/LPCodec#lpcodec-draft";

/// Encoder effort level in Zarr v3 JSON metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LpcodecEffortConfig {
    /// Fast O(n) correlation-based axis ordering (`Effort::Fast`).
    Fast,
    /// Balanced O(n^2) sequential residual greedy ordering (`Effort::Default`).
    #[default]
    Default,
    /// Exhaustive O(n!) permutation search up to 6D (`Effort::Best`).
    Best,
}

impl From<LpcodecEffortConfig> for Effort {
    fn from(e: LpcodecEffortConfig) -> Self {
        match e {
            LpcodecEffortConfig::Fast => Effort::Fast,
            LpcodecEffortConfig::Default => Effort::Default,
            LpcodecEffortConfig::Best => Effort::Best,
        }
    }
}

/// How Zarr v3 `fill_value` is mapped to LPCodec's `nodata` mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LpcodecNodataMode {
    /// Map Zarr `fill_value` automatically (`NaN` -> `FloatNaN`, any scalar -> `Bits`).
    #[default]
    FillValue,
    /// Treat IEEE 754 `NaN` as `nodata` on floating-point arrays; ignore integer fill values.
    NanOnly,
    /// Disable `nodata` masking completely (`NodataValue::None`).
    None,
}

/// Accuracy / bounded-error tolerance in Zarr v3 JSON metadata.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum LpcodecToleranceConfig {
    /// 100% bit-exact lossless (`decode(encode(x)) == x`).
    #[default]
    Lossless,
    /// Uniform absolute maximum error `|x_hat - x| <= max_error` in stored array units.
    Absolute { max_error: f64 },
    /// Multiplicative relative bound keeping `keepbits` IEEE mantissa bits (float dtypes only).
    RelativeKeepbits { keepbits: u32 },
    /// Multiplicative relative bound `|x_hat - x| <= max_rel_error * |x|` (float dtypes only).
    RelativeMaxError { max_rel_error: f64 },
    /// Multiplicative relative bound specified in decibels `max_error_db` (float dtypes only).
    RelativeDb { max_error_db: f64 },
    /// Noise-floor calibrated absolute tolerance `max_error = factor * noise_sigma`.
    NoiseSigma { noise_sigma: f64, factor: f64 },
}

impl LpcodecToleranceConfig {
    pub fn to_tolerance(self) -> Result<Tolerance, String> {
        match self {
            LpcodecToleranceConfig::Lossless => Ok(Tolerance::Lossless),
            LpcodecToleranceConfig::Absolute { max_error } => {
                if !max_error.is_finite() || max_error < 0.0 {
                    return Err("absolute max_error must be finite and >= 0".into());
                }
                Ok(Tolerance::Absolute { max_error })
            }
            LpcodecToleranceConfig::RelativeKeepbits { keepbits } => {
                Ok(Tolerance::Relative { keepbits })
            }
            LpcodecToleranceConfig::RelativeMaxError { max_rel_error } => {
                if !max_rel_error.is_finite() || max_rel_error <= 0.0 {
                    return Err("relative max_rel_error must be finite and > 0".into());
                }
                Ok(Tolerance::relative_max_error(max_rel_error))
            }
            LpcodecToleranceConfig::RelativeDb { max_error_db } => {
                if !max_error_db.is_finite() || max_error_db <= 0.0 {
                    return Err("relative max_error_db must be finite and > 0".into());
                }
                Ok(Tolerance::relative_db(max_error_db))
            }
            LpcodecToleranceConfig::NoiseSigma {
                noise_sigma,
                factor,
            } => {
                if !noise_sigma.is_finite() || noise_sigma < 0.0 || !factor.is_finite() || factor < 0.0
                {
                    return Err("noise_sigma and factor must be finite and >= 0".into());
                }
                Ok(Tolerance::from_noise_sigma(noise_sigma, factor))
            }
        }
    }
}

fn default_subchunk_target_elems() -> usize {
    16_384
}

/// JSON configuration for `LpcodecCodec` in Zarr v3 metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LpcodecCodecConfiguration {
    /// Encoder effort level (`"fast"`, `"default"`, or `"best"`).
    #[serde(default)]
    pub effort: LpcodecEffortConfig,
    /// Accuracy / bounded-error tolerance (defaults to lossless).
    #[serde(default)]
    pub tolerance: LpcodecToleranceConfig,
    /// How Zarr `fill_value` is mapped to LPCodec's `nodata` mask.
    #[serde(default)]
    pub nodata_mode: LpcodecNodataMode,
    /// Target number of elements per independent ND sub-chunk (default: `16384`).
    #[serde(default = "default_subchunk_target_elems")]
    pub subchunk_target_elems: usize,
    /// Optional explicit sub-chunk shape overriding correlation-aware auto-sizing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subchunk_shape: Option<Vec<usize>>,
    /// Optional fixed axis cascade permutation overriding automatic ordering.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dim_order: Option<Vec<usize>>,
}

impl Default for LpcodecCodecConfiguration {
    fn default() -> Self {
        Self {
            effort: LpcodecEffortConfig::Default,
            tolerance: LpcodecToleranceConfig::Lossless,
            nodata_mode: LpcodecNodataMode::FillValue,
            subchunk_target_elems: default_subchunk_target_elems(),
            subchunk_shape: None,
            dim_order: None,
        }
    }
}

/// Zarr v3 `ArrayToBytes` codec wrapping the formally verified `LPCodecD` (draft) engine.
#[derive(Debug, Clone)]
pub struct LpcodecCodec {
    config: LpcodecCodecConfiguration,
    tolerance: Tolerance,
}

impl Default for LpcodecCodec {
    fn default() -> Self {
        Self::new_with_configuration(&LpcodecCodecConfiguration::default())
            .expect("default LPCodec configuration is valid")
    }
}

impl LpcodecCodec {
    /// Construct a new `LpcodecCodec` from typed configuration.
    pub fn new_with_configuration(
        config: &LpcodecCodecConfiguration,
    ) -> Result<Self, PluginCreateError> {
        if config.subchunk_target_elems == 0 {
            return Err(PluginCreateError::Other(
                "subchunk_target_elems must be >= 1".to_string(),
            ));
        }
        if let Some(ref sc) = config.subchunk_shape
            && sc.contains(&0)
        {
            return Err(PluginCreateError::Other(
                "subchunk_shape entries must be >= 1".to_string(),
            ));
        }
        if let Some(ref perm) = config.dim_order {
            DimPlan::from_perm(perm.clone())
                .map_err(|e| PluginCreateError::Other(format!("invalid dim_order: {e}")))?;
        }
        let tolerance = config
            .tolerance
            .to_tolerance()
            .map_err(PluginCreateError::Other)?;
        Ok(Self {
            config: config.clone(),
            tolerance,
        })
    }

    /// Return the underlying configuration.
    pub fn configuration_typed(&self) -> &LpcodecCodecConfiguration {
        &self.config
    }

    fn build_encode_config(
        &self,
        dtype: Dtype,
        ndim: usize,
        fill_value: &FillValue,
    ) -> Result<EncodeConfig, CodecError> {
        let mut cfg = EncodeConfig::with_effort(self.config.effort.into());
        cfg.tolerance = self.tolerance;
        cfg.subchunk_target_elems = self.config.subchunk_target_elems;
        cfg.subchunk_shape = self.config.subchunk_shape.clone();
        cfg.nodata = map_fill_value_to_nodata(dtype, fill_value, self.config.nodata_mode)?;
        if let Some(ref perm) = self.config.dim_order {
            let plan = DimPlan::from_perm(perm.clone())
                .map_err(|e| CodecError::Other(format!("invalid dim_order: {e}")))?;
            if plan.perm.len() != ndim {
                return Err(CodecError::Other(format!(
                    "dim_order length {} does not match chunk dimensionality {}",
                    plan.perm.len(),
                    ndim
                )));
            }
            cfg.order_strategy = OrderStrategy::Fixed(plan);
        }
        Ok(cfg)
    }
}

/// Map a `zarrs::array::DataType` to an `lpcodec::Dtype`.
pub fn zarrs_to_lpcodec_dtype(data_type: &DataType) -> Result<Dtype, CodecError> {
    if data_type == &data_type::int8() {
        Ok(Dtype::I8)
    } else if data_type == &data_type::uint8() {
        Ok(Dtype::U8)
    } else if data_type == &data_type::int16() {
        Ok(Dtype::I16)
    } else if data_type == &data_type::uint16() {
        Ok(Dtype::U16)
    } else if data_type == &data_type::int32() {
        Ok(Dtype::I32)
    } else if data_type == &data_type::uint32() {
        Ok(Dtype::U32)
    } else if data_type == &data_type::int64() {
        Ok(Dtype::I64)
    } else if data_type == &data_type::uint64() {
        Ok(Dtype::U64)
    } else if data_type == &data_type::float16() {
        Ok(Dtype::F16)
    } else if data_type == &data_type::bfloat16() {
        Ok(Dtype::BF16)
    } else if data_type == &data_type::float32() {
        Ok(Dtype::F32)
    } else if data_type == &data_type::float64() {
        Ok(Dtype::F64)
    } else {
        Err(CodecError::UnsupportedDataType(
            data_type.clone(),
            LPCODEC_V3_NAME.to_string(),
        ))
    }
}

/// Map a Zarr v3 `FillValue` + `LpcodecNodataMode` to `lpcodec::NodataValue`.
pub fn map_fill_value_to_nodata(
    dtype: Dtype,
    fill_value: &FillValue,
    mode: LpcodecNodataMode,
) -> Result<NodataValue, CodecError> {
    match mode {
        LpcodecNodataMode::None => Ok(NodataValue::None),
        LpcodecNodataMode::NanOnly => {
            if dtype.is_float() {
                Ok(NodataValue::FloatNaN)
            } else {
                Ok(NodataValue::None)
            }
        }
        LpcodecNodataMode::FillValue => {
            let bytes = fill_value.as_ne_bytes();
            let bw = dtype.byte_width();
            if bytes.len() != bw {
                return Err(CodecError::Other(format!(
                    "fill_value byte width {} != dtype byte width {}",
                    bytes.len(),
                    bw
                )));
            }
            // Convert native-endian fill value bytes to little-endian scalar bits.
            let raw_le = native_bytes_to_le_u64(bytes);
            if dtype.is_float() && NodataValue::FloatNaN.is_nodata_raw(dtype, raw_le) {
                Ok(NodataValue::FloatNaN)
            } else {
                Ok(NodataValue::Bits(raw_le))
            }
        }
    }
}

#[inline]
fn native_bytes_to_le_u64(ne_bytes: &[u8]) -> u64 {
    match ne_bytes.len() {
        1 => ne_bytes[0] as u64,
        2 => u16::from_ne_bytes([ne_bytes[0], ne_bytes[1]]) as u64,
        4 => u32::from_ne_bytes([ne_bytes[0], ne_bytes[1], ne_bytes[2], ne_bytes[3]]) as u64,
        8 => u64::from_ne_bytes([
            ne_bytes[0],
            ne_bytes[1],
            ne_bytes[2],
            ne_bytes[3],
            ne_bytes[4],
            ne_bytes[5],
            ne_bytes[6],
            ne_bytes[7],
        ]),
        _ => 0,
    }
}

/// Convert native-endian buffer to little-endian in place on big-endian hosts (zero-copy on LE).
#[inline]
fn ne_to_le_cow<'a>(bytes: Cow<'a, [u8]>, bw: usize) -> Cow<'a, [u8]> {
    if cfg!(target_endian = "little") || bw <= 1 {
        bytes
    } else {
        let mut v = bytes.into_owned();
        for chunk in v.chunks_exact_mut(bw) {
            chunk.reverse();
        }
        Cow::Owned(v)
    }
}

/// Convert little-endian buffer to native-endian in place on big-endian hosts (no-op on LE).
#[inline]
fn le_to_ne_vec(mut v: Vec<u8>, bw: usize) -> Vec<u8> {
    if !cfg!(target_endian = "little") && bw > 1 {
        for chunk in v.chunks_exact_mut(bw) {
            chunk.reverse();
        }
    }
    v
}

zarrs::plugin::impl_extension_aliases!(LpcodecCodec,
    v3: LPCODEC_V3_NAME, [LPCODEC_V3_URI]
);

inventory::submit! {
    CodecPluginV3::new::<LpcodecCodec>()
}

impl CodecTraitsV3 for LpcodecCodec {
    fn create(metadata: &MetadataV3) -> Result<Codec, PluginCreateError> {
        let config: LpcodecCodecConfiguration = metadata.to_typed_configuration()?;
        let codec = Arc::new(LpcodecCodec::new_with_configuration(&config)?);
        Ok(Codec::ArrayToBytes(codec))
    }
}

impl CodecTraits for LpcodecCodec {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Option<Configuration> {
        let val = serde_json::to_value(&self.config).ok()?;
        let map = val.as_object()?.clone();
        Some(Configuration::from(map))
    }

    fn partial_decoder_capability(&self) -> PartialDecoderCapability {
        PartialDecoderCapability {
            partial_read: true,
            partial_decode: true,
        }
    }

    fn partial_encoder_capability(&self) -> PartialEncoderCapability {
        PartialEncoderCapability {
            partial_encode: false,
        }
    }
}

impl ArrayCodecTraits for LpcodecCodec {
    fn recommended_concurrency(
        &self,
        _shape: &[NonZeroU64],
        _data_type: &DataType,
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

impl ArrayToBytesCodecTraits for LpcodecCodec {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self as Arc<dyn ArrayToBytesCodecTraits>
    }

    fn encoded_representation(
        &self,
        shape: &[NonZeroU64],
        data_type: &DataType,
        _fill_value: &FillValue,
    ) -> Result<BytesRepresentation, CodecError> {
        let dtype = zarrs_to_lpcodec_dtype(data_type)?;
        let num_elems = shape.num_elements_u64();
        let ndim = shape.len() as u64;
        // Conservative strict upper bound: chunk header + u32 subchunk directory + 1 mode byte/sc + raw bytes.
        let max_sc = num_elems.max(1);
        let raw_bytes = num_elems.saturating_mul(dtype.byte_width() as u64);
        let overhead = 64u64
            .saturating_add(ndim.saturating_mul(12))
            .saturating_add(max_sc.saturating_mul(5));
        Ok(BytesRepresentation::BoundedSize(
            raw_bytes.saturating_add(overhead),
        ))
    }

    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        fill_value: &FillValue,
        _options: &CodecOptions,
    ) -> Result<ArrayBytesRaw<'a>, CodecError> {
        let dtype = zarrs_to_lpcodec_dtype(data_type)?;
        let raw = bytes.into_fixed()?;
        let le_bytes = ne_to_le_cow(raw, dtype.byte_width());
        let usize_shape: Vec<usize> = shape
            .iter()
            .map(|d| usize::try_from(d.get()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| CodecError::Other("chunk dimension exceeds usize".into()))?;
        let enc_cfg = self.build_encode_config(dtype, usize_shape.len(), fill_value)?;
        let (encoded, _stats) = encode_array(&le_bytes, dtype, &usize_shape, &enc_cfg)
            .map_err(|e| CodecError::Other(format!("lpcodec encode error: {e}")))?;
        Ok(Cow::Owned(encoded))
    }

    fn decode<'a>(
        &self,
        bytes: ArrayBytesRaw<'a>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        _fill_value: &FillValue,
        _options: &CodecOptions,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let dtype = zarrs_to_lpcodec_dtype(data_type)?;
        let expected_elems = usize::try_from(shape.num_elements_u64())
            .map_err(|_| CodecError::Other("chunk element count exceeds usize".into()))?;
        let decoded = decode_array(&bytes, expected_elems)
            .map_err(|e| CodecError::Other(format!("lpcodec decode error: {e}")))?;
        if decoded.dtype != dtype {
            return Err(CodecError::Other(format!(
                "lpcodec dtype mismatch: chunk has {:?}, Zarr metadata expects {:?}",
                decoded.dtype, dtype
            )));
        }
        let expected_shape: Vec<usize> = shape.iter().map(|d| d.get() as usize).collect();
        if decoded.shape != expected_shape {
            return Err(CodecError::Other(format!(
                "lpcodec shape mismatch: chunk has {:?}, Zarr metadata expects {:?}",
                decoded.shape, expected_shape
            )));
        }
        Ok(ArrayBytes::from(le_to_ne_vec(
            decoded.data,
            dtype.byte_width(),
        )))
    }

    fn partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn BytesPartialDecoderTraits>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        fill_value: &FillValue,
        options: &CodecOptions,
    ) -> Result<Arc<dyn ArrayPartialDecoderTraits>, CodecError> {
        let dtype = zarrs_to_lpcodec_dtype(data_type)?;
        let expected_shape: Vec<usize> = shape
            .iter()
            .map(|d| usize::try_from(d.get()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| CodecError::Other("chunk dimension exceeds usize".into()))?;
        let expected_elems = usize::try_from(shape.num_elements_u64())
            .map_err(|_| CodecError::Other("chunk element count exceeds usize".into()))?;
        let dir = fetch_chunk_directory(&*input_handle, expected_elems, dtype, &expected_shape, options)?;
        Ok(Arc::new(LpcodecPartialDecoder {
            input_handle,
            data_type: data_type.clone(),
            fill_value: fill_value.clone(),
            dtype,
            dir,
        }))
    }
}

/// Fetch and parse only the `LPCodecD` header + sub-chunk byte-length directory using bounded prefix reads.
fn fetch_chunk_directory(
    input_handle: &dyn BytesPartialDecoderTraits,
    max_elements: usize,
    expected_dtype: Dtype,
    expected_shape: &[usize],
    options: &CodecOptions,
) -> Result<Option<(ChunkDirectory, Vec<u64>)>, CodecError> {
    // 16 KiB covers header + directory for up to ~8,000 sub-chunks in a single range request.
    let mut prefix_len: u64 = 16_384;
    let dir = loop {
        let maybe_bytes = input_handle.partial_decode(
            ByteRange::FromStart(0, Some(prefix_len)),
            options,
        )?;
        let Some(prefix) = maybe_bytes else {
            return Ok(None);
        };
        match parse_chunk_directory_prefix(&prefix, max_elements) {
            Ok(d) => break d,
            Err(lpcodec::LpcodecError::TruncatedInput) if (prefix.len() as u64) == prefix_len => {
                // Directory larger than current prefix window; double and retry (capped at 64 MiB).
                prefix_len = prefix_len.saturating_mul(4);
                if prefix_len > 64 * 1024 * 1024 {
                    return Err(CodecError::Other("lpcodec directory exceeds 64 MiB".into()));
                }
            }
            Err(e) => {
                return Err(CodecError::Other(format!(
                    "lpcodec directory parse error: {e}"
                )));
            }
        }
    };

    if dir.dtype != expected_dtype {
        return Err(CodecError::Other(format!(
            "lpcodec dtype mismatch: chunk has {:?}, expected {:?}",
            dir.dtype, expected_dtype
        )));
    }
    if dir.shape != expected_shape {
        return Err(CodecError::Other(format!(
            "lpcodec shape mismatch: chunk has {:?}, expected {:?}",
            dir.shape, expected_shape
        )));
    }

    // Precompute byte start offset of every sub-chunk in the chunk stream.
    let mut offsets = Vec::with_capacity(dir.sc_lens.len());
    let mut cur = dir.data_offset as u64;
    for &len in &dir.sc_lens {
        offsets.push(cur);
        cur = cur
            .checked_add(len as u64)
            .ok_or_else(|| CodecError::Other("subchunk offset overflow".into()))?;
    }
    Ok(Some((dir, offsets)))
}

/// True sub-chunk partial decoder for `LPCodecD` chunks in `zarrs`.
///
/// Only fetches and decodes the specific ND sub-chunks intersecting the requested `Indexer`!
pub struct LpcodecPartialDecoder {
    input_handle: Arc<dyn BytesPartialDecoderTraits>,
    data_type: DataType,
    fill_value: FillValue,
    dtype: Dtype,
    dir: Option<(ChunkDirectory, Vec<u64>)>,
}

impl ArrayPartialDecoderTraits for LpcodecPartialDecoder {
    fn data_type(&self) -> &DataType {
        &self.data_type
    }

    fn exists(&self) -> Result<bool, StorageError> {
        self.input_handle.exists()
    }

    fn size_held(&self) -> usize {
        match &self.dir {
            Some((d, o)) => d.sc_lens.len() * std::mem::size_of::<usize>()
                + o.len() * std::mem::size_of::<u64>(),
            None => 0,
        }
    }

    fn supports_partial_decode(&self) -> bool {
        self.input_handle.supports_partial_decode()
    }

    fn partial_decode(
        &self,
        indexer: &dyn Indexer,
        options: &CodecOptions,
    ) -> Result<ArrayBytes<'_>, CodecError> {
        let Some((ref dir, ref sc_offsets)) = self.dir else {
            // Chunk does not exist in storage -> return fill values.
            return Ok(ArrayBytes::new_fill_value(
                &self.data_type,
                indexer.len(),
                &self.fill_value,
            )?);
        };

        let ndim = dir.shape.len();
        if indexer.dimensionality() != ndim {
            return Err(CodecError::Other(format!(
                "indexer dimensionality {} != chunk dimensionality {}",
                indexer.dimensionality(),
                ndim
            )));
        }

        let bw = self.dtype.byte_width();
        let out_elems = usize::try_from(indexer.len())
            .map_err(|_| CodecError::Other("indexer length exceeds usize".into()))?;
        let out_bytes = out_elems
            .checked_mul(bw)
            .ok_or_else(|| CodecError::Other("partial decode output byte count overflow".into()))?;
        let mut out_le = vec![0u8; out_bytes];
        if out_elems == 0 {
            return Ok(ArrayBytes::from(out_le));
        }

        let grid_strides = compute_strides(&dir.grid_dims);
        // Group requested element indices by their owning sub-chunk flat tile index.
        let mut tile_requests: HashMap<usize, Vec<(usize, Vec<usize>)>> = HashMap::new();
        let mut tile_order: Vec<usize> = Vec::new();

        for (out_idx, coord_u64) in indexer.iter_indices().enumerate() {
            let mut tile_flat = 0usize;
            let mut local_coord = Vec::with_capacity(ndim);
            for d in 0..ndim {
                let c = coord_u64[d] as usize;
                if c >= dir.shape[d] {
                    return Err(CodecError::Other(format!(
                        "index {c} out of bounds for dim {d} len {}",
                        dir.shape[d]
                    )));
                }
                let sc_d = dir.clamped_sc[d];
                let tc = c / sc_d;
                let lc = c % sc_d;
                tile_flat += tc * grid_strides[d];
                local_coord.push(lc);
            }
            tile_requests
                .entry(tile_flat)
                .or_insert_with(|| {
                    tile_order.push(tile_flat);
                    Vec::new()
                })
                .push((out_idx, local_coord));
        }

        // Batch-fetch ONLY the byte ranges of the intersecting sub-chunks!
        let byte_ranges: Vec<ByteRange> = tile_order
            .iter()
            .map(|&tf| {
                let off = sc_offsets[tf];
                let len = dir.sc_lens[tf];
                if dir.sc_lens.len() == 1 && len == 0 {
                    ByteRange::FromStart(off, None)
                } else {
                    ByteRange::FromStart(off, Some(len as u64))
                }
            })
            .collect();

        let fetched = self
            .input_handle
            .partial_decode_many(Box::new(byte_ranges.into_iter()), options)?
            .ok_or_else(|| CodecError::Other("chunk vanished during partial decode".into()))?;

        let default_nodata_bits = match dir.nodata {
            NodataValue::Bits(b) => b,
            NodataValue::FloatNaN => canonical_nan_bits(dir.dtype),
            NodataValue::None => 0,
        };

        // Decode ONLY the intersecting sub-chunks and scatter requested elements.
        for (ti, &tile_flat) in tile_order.iter().enumerate() {
            let sc_bytes = &fetched[ti];
            let mut clipped = vec![0usize; ndim];
            let mut rem = tile_flat;
            for d in (0..ndim).rev() {
                let g = dir.grid_dims[d];
                let tc = rem % g;
                rem /= g;
                let o = tc * dir.clamped_sc[d];
                clipped[d] = (dir.shape[d] - o).min(dir.clamped_sc[d]);
            }
            let raw_orig = decode_one_subchunk(
                sc_bytes,
                &clipped,
                &dir.plan,
                dir.dtype,
                dir.nodata,
                default_nodata_bits,
            )
            .map_err(|e| CodecError::Other(format!("lpcodec subchunk decode error: {e}")))?;

            let sc_strides = compute_strides(&clipped);
            let reqs = &tile_requests[&tile_flat];
            for (out_idx, local_coord) in reqs {
                let mut local_flat = 0usize;
                for d in 0..ndim {
                    local_flat += local_coord[d] * sc_strides[d];
                }
                write_raw_element(&mut out_le, self.dtype, *out_idx, raw_orig[local_flat]);
            }
        }

        Ok(ArrayBytes::from(le_to_ne_vec(out_le, bw)))
    }
}

