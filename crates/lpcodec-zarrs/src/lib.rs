//! Zarr v3 (`zarrs`) `ArrayToBytes` codec adapter for `LPCodec1`.
//!
//! Features:
//! - Automatic `zarrs` plugin registration under V3 name `"lpcodec"` (and URI alias
//!   `"https://github.com/OlliNiemitalo/LPCodec#lpcodec-v1"`), so `Array::open` automatically
//!   instantiates `LpcodecCodec` from Zarr v3 metadata.
//! - Supports all 12 scalar LPCodec dtypes (`int8..uint64`, `float16`, `bfloat16`, `float32`,
//!   `float64`) plus `complex64` and `complex128` via a zero-copy trailing `(..., 2)` component axis.
//! - Automatically maps Zarr v3 `fill_value` (`NaN` -> `NodataValue::FloatNaN`, scalar ->
//!   `NodataValue::Bits`) according to `nodata_mode` (`"fill_value"`, `"nan_only"`, or `"none"`).
//! - Exposes lossless and noise-floor-calibrated bounded-error `Tolerance` settings in JSON metadata.
//! - Implements true sub-chunk `ArrayPartialDecoderTraits` (`partial_read: true, partial_decode: true`)
//!   leveraging `lpcodec`'s Verus-verified `parse_chunk_directory_prefix`, `plan_partial_decode`, and
//!   `gather_partial_decode`: after an initial 16 KiB header-window prefix read (widening if the
//!   directory exceeds 16 KiB), subset reads fetch and decode only the intersecting ND sub-chunks.

use std::borrow::Cow;
use std::num::NonZeroU64;
use std::sync::Arc;

pub use lpcodec::{
    BoxPartialDecodePlan, ChunkDirectory, DimPlan, DitherMode, Dtype, Effort, EncodeConfig,
    MAX_PARTIAL_DECODE_REQS, NodataValue, OrderStrategy, PartialDecodePlan, Tolerance,
    decode_array, decode_array_with_threads, derive_chunk_key, derive_subchunk_key, encode_array,
    gather_box_partial_decode, gather_box_partial_decode_with_threads, gather_partial_decode,
    gather_partial_decode_with_threads, parse_chunk_directory_prefix, plan_box_partial_decode,
    plan_partial_decode, threefry4x32_12,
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

/// Zarr v3 codec identifier for the frozen `LPCodec1` bitstream.
pub const LPCODEC_V3_NAME: &str = "lpcodec";
/// URI alias for `LPCodec1` in Zarr v3 metadata.
pub const LPCODEC_V3_URI: &str = "https://github.com/OlliNiemitalo/LPCodec#lpcodec-v1";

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
    /// CF Conventions physical-unit bound `|x_hat - x| * |scale_factor| <= phys_max_error`
    /// (`x_phys = q * scale_factor + add_offset`).
    CfPhysicalError {
        phys_max_error: f64,
        scale_factor: f64,
    },
    /// Zarr `scale_offset` physical-unit bound `|x_hat - x| / |scale| <= phys_max_error`
    /// (`out = (in - offset) * scale`, `in = out / scale + offset`; reciprocal of CF `scale_factor`).
    ScaleOffsetError { phys_max_error: f64, scale: f64 },
    /// Noise-floor calibrated absolute tolerance `max_error = 0.5 * factor * noise_sigma` (`Δ = factor * noise_sigma`).
    NoiseSigma {
        noise_sigma: f64,
        #[serde(alias = "step_over_sigma")]
        factor: f64,
    },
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
            LpcodecToleranceConfig::CfPhysicalError {
                phys_max_error,
                scale_factor,
            } => {
                if !phys_max_error.is_finite()
                    || phys_max_error < 0.0
                    || !scale_factor.is_finite()
                    || scale_factor == 0.0
                {
                    return Err(
                        "cf_physical_error requires finite phys_max_error >= 0 and non-zero finite scale_factor"
                            .into(),
                    );
                }
                Ok(Tolerance::from_cf_physical_error(
                    phys_max_error,
                    scale_factor,
                ))
            }
            LpcodecToleranceConfig::ScaleOffsetError {
                phys_max_error,
                scale,
            } => {
                if !phys_max_error.is_finite()
                    || phys_max_error < 0.0
                    || !scale.is_finite()
                    || scale == 0.0
                {
                    return Err(
                        "scale_offset_error requires finite phys_max_error >= 0 and non-zero finite scale"
                            .into(),
                    );
                }
                Ok(Tolerance::from_scale_offset_error(phys_max_error, scale))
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

fn default_true() -> bool {
    true
}

fn is_true(b: &bool) -> bool {
    *b
}

/// Pseudorandom `Threefry-4x32-12` subtractive dithering configuration in Zarr v3 JSON metadata.
/// Uses `[u32; 4]` for seeded 128-bit keys so every element is `< 2^32 < 2^53` (100% IEEE-754 JSON-safe).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum LpcodecDitherConfig {
    /// Disable subtractive dithering (`DitherMode::None`).
    None,
    /// Default: 128-bit `Threefry-4x32-12` subtractive RPDF dithering on `Absolute` / `NoiseSigma`.
    #[default]
    Auto,
    /// Enable `Auto` subtractive dithering on both `Absolute` and `Relative*` tolerances.
    AutoWithRelative,
    /// Deterministic 128-bit key `[u32; 4]` on `Absolute` / `NoiseSigma`.
    Seeded { key: [u32; 4] },
    /// Deterministic 128-bit key `[u32; 4]` on both `Absolute` and `Relative*` tolerances.
    SeededWithRelative { key: [u32; 4] },
}

impl LpcodecDitherConfig {
    pub fn is_default(&self) -> bool {
        matches!(self, Self::Auto)
    }

    pub fn to_dither_mode(self) -> DitherMode {
        match self {
            Self::None => DitherMode::None,
            Self::Auto => DitherMode::Auto,
            Self::AutoWithRelative => DitherMode::AutoWithRelative,
            Self::Seeded { key } => DitherMode::Seeded(key),
            Self::SeededWithRelative { key } => DitherMode::SeededWithRelative(key),
        }
    }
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
    /// Pseudorandom `Threefry-4x32-12` subtractive dithering configuration (defaults to `"auto"`).
    #[serde(default, skip_serializing_if = "LpcodecDitherConfig::is_default")]
    pub dither: LpcodecDitherConfig,
    /// Whether floating-point `-0.0` vs `+0.0` sign bits are preserved (default: `true`).
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub preserve_signed_zero: bool,
    /// Whether exact `0` / `±0.0` values are kept un-dithered in float `Absolute` dither (default: `true`).
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub preserve_zero_in_lossy: bool,
    /// Optional non-`nodata` special scalar raw bit pattern kept 100% bit-exact in lossy modes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_special_bits: Option<u64>,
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
            dither: LpcodecDitherConfig::Auto,
            preserve_signed_zero: true,
            preserve_zero_in_lossy: true,
            exact_special_bits: None,
        }
    }
}

/// Zarr v3 `ArrayToBytes` codec wrapping the formally verified `LPCodec1` engine.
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
        is_complex: bool,
        logical_ndim: usize,
        fill_value: &FillValue,
    ) -> Result<EncodeConfig, CodecError> {
        let comp_ndim = if is_complex {
            logical_ndim + 1
        } else {
            logical_ndim
        };
        let mut cfg = EncodeConfig::with_effort(self.config.effort.into());
        cfg.tolerance = if !self.config.preserve_signed_zero && dtype.is_float() {
            match self.tolerance {
                Tolerance::Lossless => Tolerance::LosslessUnsignedZero,
                Tolerance::Relative { keepbits } => Tolerance::RelativeUnsignedZero { keepbits },
                other => other,
            }
        } else {
            self.tolerance
        };
        cfg.dither = self.config.dither.to_dither_mode();
        cfg.preserve_signed_zero = Some(self.config.preserve_signed_zero);
        cfg.preserve_zero_in_lossy = self.config.preserve_zero_in_lossy;
        cfg.exact_special_bits = self.config.exact_special_bits;
        cfg.subchunk_target_elems = if is_complex {
            self.config.subchunk_target_elems.saturating_mul(2)
        } else {
            self.config.subchunk_target_elems
        };
        cfg.subchunk_shape = match self.config.subchunk_shape {
            Some(ref sc) if is_complex && sc.len() == logical_ndim => {
                let mut v = sc.clone();
                v.push(2);
                Some(v)
            }
            ref other => other.clone(),
        };
        cfg.nodata =
            map_fill_value_to_nodata_ext(dtype, is_complex, fill_value, self.config.nodata_mode)?;
        if let Some(ref perm) = self.config.dim_order {
            let expanded_perm = if is_complex && perm.len() == logical_ndim {
                let mut v = perm.clone();
                v.push(logical_ndim);
                v
            } else {
                perm.clone()
            };
            let plan = DimPlan::from_perm(expanded_perm)
                .map_err(|e| CodecError::Other(format!("invalid dim_order: {e}")))?;
            if plan.perm().len() != comp_ndim {
                return Err(CodecError::Other(format!(
                    "dim_order length {} does not match chunk dimensionality {}",
                    plan.perm().len(),
                    comp_ndim
                )));
            }
            cfg.order_strategy = OrderStrategy::Fixed(plan);
        }
        Ok(cfg)
    }
}

/// Map a `zarrs::array::DataType` to `(lpcodec::Dtype, is_complex)`.
pub fn zarrs_to_lpcodec_dtype_ext(data_type: &DataType) -> Result<(Dtype, bool), CodecError> {
    if data_type == &data_type::complex64() {
        Ok((Dtype::F32, true))
    } else if data_type == &data_type::complex128() {
        Ok((Dtype::F64, true))
    } else {
        Ok((zarrs_to_lpcodec_dtype(data_type)?, false))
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

fn map_fill_value_to_nodata_ext(
    dtype: Dtype,
    is_complex: bool,
    fill_value: &FillValue,
    mode: LpcodecNodataMode,
) -> Result<NodataValue, CodecError> {
    if !is_complex {
        return map_fill_value_to_nodata(dtype, fill_value, mode);
    }
    match mode {
        LpcodecNodataMode::None => Ok(NodataValue::None),
        LpcodecNodataMode::NanOnly => Ok(NodataValue::FloatNaN),
        LpcodecNodataMode::FillValue => {
            let bytes = fill_value.as_ne_bytes();
            let bw = dtype.byte_width();
            if bytes.len() != 2 * bw {
                return Err(CodecError::Other(format!(
                    "complex fill_value byte width {} != 2 * component byte width {}",
                    bytes.len(),
                    2 * bw
                )));
            }
            let re_le = native_bytes_to_le_u64(&bytes[..bw]);
            let im_le = native_bytes_to_le_u64(&bytes[bw..]);
            if NodataValue::FloatNaN.is_nodata_raw(dtype, re_le)
                || NodataValue::FloatNaN.is_nodata_raw(dtype, im_le)
            {
                Ok(NodataValue::FloatNaN)
            } else if re_le == im_le {
                Ok(NodataValue::Bits(re_le))
            } else {
                Ok(NodataValue::None)
            }
        }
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
        shape: &[NonZeroU64],
        _data_type: &DataType,
    ) -> Result<RecommendedConcurrency, CodecError> {
        let est_sc = if let Some(ref sc) = self.config.subchunk_shape
            && sc.len() == shape.len()
        {
            shape
                .iter()
                .zip(sc.iter())
                .fold(1u64, |acc, (d, &t)| {
                    let td = (t.max(1) as u64).min(d.get());
                    acc.saturating_mul(d.get().div_ceil(td))
                })
                .clamp(1, usize::MAX as u64) as usize
        } else {
            let num_elems = shape.num_elements_u64();
            let target = (self.config.subchunk_target_elems.max(1)) as u64;
            num_elems.div_ceil(target).clamp(1, usize::MAX as u64) as usize
        };
        Ok(RecommendedConcurrency::new_maximum(est_sc))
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
        let (dtype, is_complex) = zarrs_to_lpcodec_dtype_ext(data_type)?;
        let comp_factor = if is_complex { 2u64 } else { 1u64 };
        let num_elems = shape.num_elements_u64().saturating_mul(comp_factor);
        let ndim = (shape.len() as u64).saturating_add(if is_complex { 1 } else { 0 });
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
        options: &CodecOptions,
    ) -> Result<ArrayBytesRaw<'a>, CodecError> {
        let (dtype, is_complex) = zarrs_to_lpcodec_dtype_ext(data_type)?;
        let raw = bytes.into_fixed()?;
        let le_bytes = ne_to_le_cow(raw, dtype.byte_width());
        let logical_ndim = shape.len();
        if is_complex && logical_ndim > 14 {
            return Err(CodecError::Other(
                "complex LPCodec arrays support at most 14 logical dimensions".into(),
            ));
        }
        let mut usize_shape: Vec<usize> = shape
            .iter()
            .map(|d| usize::try_from(d.get()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| CodecError::Other("chunk dimension exceeds usize".into()))?;
        if is_complex {
            usize_shape.push(2);
        }
        let mut enc_cfg =
            self.build_encode_config(dtype, is_complex, logical_ndim, fill_value)?;
        enc_cfg.num_threads = options.concurrent_target().max(1);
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
        options: &CodecOptions,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let (dtype, is_complex) = zarrs_to_lpcodec_dtype_ext(data_type)?;
        let comp_factor = if is_complex { 2u64 } else { 1u64 };
        let expected_elems_u64 = shape
            .num_elements_u64()
            .checked_mul(comp_factor)
            .ok_or_else(|| CodecError::Other("chunk element count overflow".into()))?;
        let expected_elems = usize::try_from(expected_elems_u64)
            .map_err(|_| CodecError::Other("chunk element count exceeds usize".into()))?;
        let threads = options.concurrent_target().max(1);
        let decoded = decode_array_with_threads(&bytes, expected_elems, threads)
            .map_err(|e| CodecError::Other(format!("lpcodec decode error: {e}")))?;
        if decoded.dtype != dtype {
            return Err(CodecError::Other(format!(
                "lpcodec dtype mismatch: chunk has {:?}, Zarr metadata expects {:?}",
                decoded.dtype, dtype
            )));
        }
        let mut expected_shape: Vec<usize> = shape
            .iter()
            .map(|d| usize::try_from(d.get()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| CodecError::Other("chunk dimension exceeds usize".into()))?;
        if is_complex {
            expected_shape.push(2);
        }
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
        let (dtype, is_complex) = zarrs_to_lpcodec_dtype_ext(data_type)?;
        let logical_ndim = shape.len();
        let mut expected_shape: Vec<usize> = shape
            .iter()
            .map(|d| usize::try_from(d.get()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| CodecError::Other("chunk dimension exceeds usize".into()))?;
        if is_complex {
            expected_shape.push(2);
        }
        let comp_factor = if is_complex { 2u64 } else { 1u64 };
        let expected_elems_u64 = shape
            .num_elements_u64()
            .checked_mul(comp_factor)
            .ok_or_else(|| CodecError::Other("chunk element count overflow".into()))?;
        let expected_elems = usize::try_from(expected_elems_u64)
            .map_err(|_| CodecError::Other("chunk element count exceeds usize".into()))?;
        let fetched_dir =
            fetch_chunk_directory(&*input_handle, expected_elems, dtype, &expected_shape, options)?;
        let (dir, cached_full) = match fetched_dir {
            Some(f) => (Some(f.dir), f.cached_full),
            None => (None, None),
        };
        Ok(Arc::new(LpcodecPartialDecoder {
            input_handle,
            data_type: data_type.clone(),
            fill_value: fill_value.clone(),
            dtype,
            is_complex,
            ndim: logical_ndim,
            dir,
            cached_full,
        }))
    }
}

struct FetchedDirectory {
    dir: ChunkDirectory,
    cached_full: Option<Vec<u8>>,
}

/// Returns `true` when a speculative `ByteRange::FromStart(0, Some(prefix_len))` failed solely
/// because the stored chunk is shorter than `prefix_len` (e.g., `zarrs_filesystem`'s `read_exact_at`
/// `UnexpectedEof` or `InvalidByteRangeError`).
fn is_prefix_past_eof_error(err: &CodecError) -> bool {
    match err {
        CodecError::InvalidByteRangeError(_) => true,
        CodecError::IOError(io_err) => io_err.kind() == std::io::ErrorKind::UnexpectedEof,
        CodecError::StorageError(StorageError::InvalidByteRangeError(_)) => true,
        CodecError::StorageError(StorageError::IOError(io_err)) => {
            io_err.kind() == std::io::ErrorKind::UnexpectedEof
        }
        _ => false,
    }
}

/// Fetch and parse only the `LPCodec1` header + sub-chunk byte-length directory using bounded prefix reads.
///
/// If a chunk is smaller than the speculative prefix window on a strict `ByteRange` store (such as
/// `FilesystemStore` or `MemoryStore`), falls back cleanly to a single full-chunk read and returns
/// those bytes so subsequent sub-chunk gathers need no extra I/O.
fn fetch_chunk_directory(
    input_handle: &dyn BytesPartialDecoderTraits,
    max_elements: usize,
    expected_dtype: Dtype,
    expected_shape: &[usize],
    options: &CodecOptions,
) -> Result<Option<FetchedDirectory>, CodecError> {
    // 16 KiB covers header + directory for up to ~8,000 sub-chunks in a single range request
    // (for smaller chunks, falls back to reading the entire <16 KiB chunk once).
    let mut prefix_len: u64 = 16_384;
    let mut cached_full: Option<Vec<u8>> = None;
    let dir = loop {
        let maybe_bytes = match input_handle
            .partial_decode(ByteRange::FromStart(0, Some(prefix_len)), options)
        {
            Ok(b) => b,
            Err(ref e) if is_prefix_past_eof_error(e) => {
                let Some(full) = input_handle.decode(options)? else {
                    return Ok(None);
                };
                let d = parse_chunk_directory_prefix(&full, max_elements).map_err(|err| {
                    CodecError::Other(format!("lpcodec directory parse error: {err}"))
                })?;
                cached_full = Some(full.into_owned());
                break d;
            }
            Err(e) => return Err(e),
        };
        let Some(prefix) = maybe_bytes else {
            return Ok(None);
        };
        match parse_chunk_directory_prefix(&prefix, max_elements) {
            Ok(d) => break d,
            Err(lpcodec::LpcodecError::TruncatedInput) if (prefix.len() as u64) == prefix_len => {
                // Directory larger than current prefix window; widen and retry (capped at 64 MiB).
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

    if dir.dtype() != expected_dtype {
        return Err(CodecError::Other(format!(
            "lpcodec dtype mismatch: chunk has {:?}, expected {:?}",
            dir.dtype(),
            expected_dtype
        )));
    }
    if dir.shape() != expected_shape {
        return Err(CodecError::Other(format!(
            "lpcodec shape mismatch: chunk has {:?}, expected {:?}",
            dir.shape(),
            expected_shape
        )));
    }

    Ok(Some(FetchedDirectory { dir, cached_full }))
}

/// True sub-chunk partial decoder for `LPCodec1` chunks in `zarrs`.
///
/// After the initial header-window prefix read in `fetch_chunk_directory`, delegates tile
/// planning, intersecting sub-chunk decoding, and element gathering to `lpcodec`'s Verus-verified
/// `plan_partial_decode` and `gather_partial_decode`.
pub struct LpcodecPartialDecoder {
    input_handle: Arc<dyn BytesPartialDecoderTraits>,
    data_type: DataType,
    fill_value: FillValue,
    dtype: Dtype,
    is_complex: bool,
    ndim: usize,
    dir: Option<ChunkDirectory>,
    /// Populated when the chunk was smaller than the prefix probe and fetched in full.
    cached_full: Option<Vec<u8>>,
}

impl LpcodecPartialDecoder {
    fn fetch_and_gather<F>(
        &self,
        ranges: &[(u64, Option<u64>)],
        options: &CodecOptions,
        gather: F,
    ) -> Result<Vec<u8>, CodecError>
    where
        F: FnOnce(&[&[u8]]) -> Result<Vec<u8>, lpcodec::LpcodecError>,
    {
        if let Some(ref full) = self.cached_full {
            let mut fetched_slices: Vec<&[u8]> = Vec::with_capacity(ranges.len());
            for &(off, len_opt) in ranges {
                let start = usize::try_from(off)
                    .map_err(|_| CodecError::Other("tile offset exceeds usize".into()))?;
                let slice = match len_opt {
                    Some(len) => {
                        let len_usize = usize::try_from(len)
                            .map_err(|_| CodecError::Other("tile length exceeds usize".into()))?;
                        let end = start
                            .checked_add(len_usize)
                            .ok_or_else(|| CodecError::Other("tile range overflow".into()))?;
                        full.get(start..end).ok_or_else(|| {
                            CodecError::Other("lpcodec tile byte range past EOF".into())
                        })?
                    }
                    None => full.get(start..).ok_or_else(|| {
                        CodecError::Other("lpcodec tile offset past EOF".into())
                    })?,
                };
                fetched_slices.push(slice);
            }
            gather(&fetched_slices)
                .map_err(|e| CodecError::Other(format!("lpcodec partial decode gather error: {e}")))
        } else {
            let byte_ranges: Vec<ByteRange> = ranges
                .iter()
                .map(|&(off, len)| ByteRange::FromStart(off, len))
                .collect();

            let fetched = self
                .input_handle
                .partial_decode_many(Box::new(byte_ranges.into_iter()), options)?
                .ok_or_else(|| CodecError::Other("chunk vanished during partial decode".into()))?;

            let fetched_slices: Vec<&[u8]> = fetched.iter().map(|b| b.as_ref()).collect();
            gather(&fetched_slices)
                .map_err(|e| CodecError::Other(format!("lpcodec partial decode gather error: {e}")))
        }
    }
}

impl ArrayPartialDecoderTraits for LpcodecPartialDecoder {
    fn data_type(&self) -> &DataType {
        &self.data_type
    }

    fn exists(&self) -> Result<bool, StorageError> {
        self.input_handle.exists()
    }

    fn size_held(&self) -> usize {
        let dir_bytes = match &self.dir {
            Some(d) => std::mem::size_of_val(d.sc_lens()).saturating_mul(2),
            None => 0,
        };
        let full_bytes = self.cached_full.as_ref().map_or(0, Vec::len);
        dir_bytes.saturating_add(full_bytes)
    }

    fn supports_partial_decode(&self) -> bool {
        self.input_handle.supports_partial_decode()
    }

    fn partial_decode(
        &self,
        indexer: &dyn Indexer,
        options: &CodecOptions,
    ) -> Result<ArrayBytes<'_>, CodecError> {
        if indexer.dimensionality() != self.ndim {
            return Err(CodecError::Other(format!(
                "indexer dimensionality {} != chunk dimensionality {}",
                indexer.dimensionality(),
                self.ndim
            )));
        }

        let bw = self.dtype.byte_width();
        let comp_factor = if self.is_complex { 2usize } else { 1usize };
        let logical_elems = usize::try_from(indexer.len())
            .map_err(|_| CodecError::Other("indexer length exceeds usize".into()))?;
        let out_elems = logical_elems
            .checked_mul(comp_factor)
            .ok_or_else(|| CodecError::Other("partial decode component count overflow".into()))?;
        if out_elems > (isize::MAX as usize) / bw {
            return Err(CodecError::Other(
                "partial decode output exceeds layout limit".into(),
            ));
        }

        let Some(ref dir) = self.dir else {
            // Chunk does not exist in storage -> return fill values (needs no planner buffers).
            return Ok(ArrayBytes::new_fill_value(
                &self.data_type,
                indexer.len(),
                &self.fill_value,
            )?);
        };

        if out_elems == 0 {
            return Ok(ArrayBytes::from(Vec::<u8>::new()));
        }

        if out_elems > MAX_PARTIAL_DECODE_REQS {
            return Err(CodecError::Other(
                "partial decode request count exceeds layout limit".into(),
            ));
        }

        let threads = options.concurrent_target().max(1);
        let dir_ndim = dir.shape().len();

        // Fast path for contiguous axis-aligned `ArraySubset` slices (`O(num_intersecting_tiles)`
        // planning + contiguous row-segment gathering, zero per-element coordinate allocation/sorting).
        if let Some(subset) = indexer.as_array_subset() {
            let start_cow = subset.start();
            let shape_cow = subset.shape();
            if start_cow.len() != self.ndim || shape_cow.len() != self.ndim {
                return Err(CodecError::Other(
                    "array subset dimensionality mismatch".into(),
                ));
            }
            let mut box_start = Vec::with_capacity(dir_ndim);
            let mut box_shape = Vec::with_capacity(dir_ndim);
            for (&s_u64, &len_u64) in start_cow.iter().zip(shape_cow.iter()) {
                let s = usize::try_from(s_u64)
                    .map_err(|_| CodecError::Other(format!("subset start {s_u64} exceeds usize")))?;
                let len = usize::try_from(len_u64)
                    .map_err(|_| CodecError::Other(format!("subset len {len_u64} exceeds usize")))?;
                box_start.push(s);
                box_shape.push(len);
            }
            if self.is_complex {
                box_start.push(0);
                box_shape.push(2);
            }
            let plan = plan_box_partial_decode(dir, &box_start, &box_shape)
                .map_err(|e| CodecError::Other(format!("lpcodec box partial decode plan error: {e}")))?;
            let out_le = self.fetch_and_gather(plan.tile_byte_ranges(), options, |slices| {
                gather_box_partial_decode_with_threads(dir, &plan, slices, threads)
            })?;
            return Ok(ArrayBytes::from(le_to_ne_vec(out_le, bw)));
        }

        let coords_cap = out_elems
            .checked_mul(dir_ndim)
            .ok_or_else(|| CodecError::Other("coordinate buffer length overflow".into()))?;
        if std::alloc::Layout::array::<usize>(coords_cap).is_err() {
            return Err(CodecError::Other(
                "coordinate buffer exceeds layout limit".into(),
            ));
        }
        let mut coords_flat = Vec::with_capacity(coords_cap);
        let mut count = 0usize;
        for coord_u64 in indexer.iter_indices() {
            if coord_u64.len() != self.ndim {
                return Err(CodecError::Other(
                    "indexer yielded coordinate with wrong dimensionality".into(),
                ));
            }
            if self.is_complex {
                for comp in 0..2usize {
                    for &c_u64 in &coord_u64 {
                        let c = usize::try_from(c_u64)
                            .map_err(|_| CodecError::Other(format!("index {c_u64} exceeds usize")))?;
                        coords_flat.push(c);
                    }
                    coords_flat.push(comp);
                }
            } else {
                for &c_u64 in &coord_u64 {
                    let c = usize::try_from(c_u64)
                        .map_err(|_| CodecError::Other(format!("index {c_u64} exceeds usize")))?;
                    coords_flat.push(c);
                }
            }
            count += 1;
        }
        if count != logical_elems {
            return Err(CodecError::Other(format!(
                "indexer yielded {count} coordinates but reported len {logical_elems}"
            )));
        }

        let plan = plan_partial_decode(dir, out_elems, &coords_flat)
            .map_err(|e| CodecError::Other(format!("lpcodec partial decode plan error: {e}")))?;
        let out_le = self.fetch_and_gather(plan.tile_byte_ranges(), options, |slices| {
            gather_partial_decode_with_threads(dir, &plan, slices, threads)
        })?;

        Ok(ArrayBytes::from(le_to_ne_vec(out_le, bw)))
    }
}

