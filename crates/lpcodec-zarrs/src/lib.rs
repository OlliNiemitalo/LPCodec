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
    BoxPartialDecodePlan, BoxTileOverlap, ChunkDirectory, DecodeOutputSpec, DimPlan, DitherMode,
    Dtype, Effort, EncodeConfig, InvalidMapEntryPolicy, MAX_PARTIAL_DECODE_REQS, NodataValue,
    OrderStrategy, PartialDecodePlan, RoundingMode, SubchunkTileMeta, Tolerance, cast_raw_element,
    decode_array, decode_array_as, decode_array_as_with_threads, decode_array_with_threads,
    derive_chunk_key, derive_subchunk_key, encode_array, encode_array_heteroscedastic,
    encode_array_heteroscedastic_with_policy, encode_array_noise_sigma_map,
    encode_array_noise_sigma_map_with_policy, gather_box_partial_decode,
    gather_box_partial_decode_as, gather_box_partial_decode_as_with_threads,
    gather_box_partial_decode_with_threads, gather_partial_decode, gather_partial_decode_as,
    gather_partial_decode_as_with_threads, gather_partial_decode_with_threads, pack_key_u128,
    parse_chunk_directory, parse_chunk_directory_prefix, plan_box_partial_decode,
    plan_partial_decode, threefry4x32_12,
};
use serde::{Deserialize, Serialize};
use zarrs::array::codec::array_to_bytes::sharding::ShardingIndexLocation;
use zarrs::array::codec::{CodecChain, ShardingCodecConfiguration};
use zarrs::array::{
    Array, ArrayBytes, ArrayBytesRaw, ArrayError, ArrayShardedExt, ArrayShardedReadableExt,
    ArrayShardedReadableExtCache, ArraySubset, ArraySubsetTraits, ChunkShapeTraits, DataType,
    FillValue, Indexer, StoragePartialDecoder, data_type,
};
use zarrs::metadata::{Configuration, ConfigurationSerialize};
use zarrs::metadata::v3::MetadataV3;
use zarrs::plugin::{PluginCreateError, ZarrVersion};
use zarrs::storage::byte_range::ByteRange;
use zarrs::storage::{
    Bytes, ReadableStorageTraits, ReadableWritableStorageTraits, StorageError, StorageHandle,
};
use zarrs_codec::{
    ArrayCodecTraits, ArrayPartialDecoderTraits, ArrayToBytesCodecTraits,
    ByteIntervalPartialDecoder, BytesPartialDecoderTraits, BytesRepresentation, Codec, CodecError,
    CodecMetadataOptions, CodecOptions, CodecPluginV3, CodecTraits, CodecTraitsV3,
    PartialDecoderCapability, PartialEncoderCapability, RecommendedConcurrency,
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
    #[serde(alias = "nan")]
    NanOnly,
    /// Disable `nodata` masking completely (`NodataValue::None`).
    None,
}

/// How non-finite (`NaN`, `±Inf`) or negative entries in a heteroscedastic `noise_sigma_map` /
/// `max_error_map` at valid finite data pixels are handled in Zarr v3 `zarr.json` metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LpcodecNanSigmaPolicy {
    /// Reject the chunk with an error (default).
    #[default]
    Error,
    /// Promote any sub-chunk containing an invalid map entry at a valid finite pixel to 100% lossless passthrough.
    Lossless,
}

impl From<LpcodecNanSigmaPolicy> for InvalidMapEntryPolicy {
    fn from(p: LpcodecNanSigmaPolicy) -> Self {
        match p {
            LpcodecNanSigmaPolicy::Error => InvalidMapEntryPolicy::Error,
            LpcodecNanSigmaPolicy::Lossless => InvalidMapEntryPolicy::Lossless,
        }
    }
}

impl From<InvalidMapEntryPolicy> for LpcodecNanSigmaPolicy {
    fn from(p: InvalidMapEntryPolicy) -> Self {
        match p {
            InvalidMapEntryPolicy::Error => LpcodecNanSigmaPolicy::Error,
            InvalidMapEntryPolicy::Lossless => LpcodecNanSigmaPolicy::Lossless,
        }
    }
}

/// Accuracy / bounded-error tolerance in Zarr v3 JSON metadata.
///
/// Unknown future encoder-only `tolerance` modes deserialize cleanly into `UnknownEncoderMode`
/// so read-only `Array::open` and full/partial decoding of future `LPCodec1` stores always succeed
/// (failing only if encoding is attempted with an unrecognized mode).
#[derive(Debug, Clone, PartialEq, Default)]
pub enum LpcodecToleranceConfig {
    /// 100% bit-exact lossless (`decode(encode(x)) == x`).
    #[default]
    Lossless,
    /// Uniform absolute maximum error `|x_hat - x| <= max_error` in stored array units.
    Absolute { max_error: f64 },
    /// Per-axis absolute maximum error `|x_hat[..., c, ...] - x[..., c, ...]| <= max_errors[c]`
    /// along logical chunk dimension `axis` (e.g., Matryoshka-graded embedding channels or
    /// multi-band instrument noise floors). Decoded chunks remain 100% self-describing `LPCodec1`.
    PerAxisAbsolute {
        axis: usize,
        max_errors: Vec<f64>,
    },
    /// Declarative heteroscedastic per-element uncertainty metadata (`Δ_i = step_over_sigma * σ_i`).
    /// Requires encoding via `store_subset_heteroscedastic` or `lpcodec.write_zarr`.
    HeteroscedasticNoiseSigma {
        step_over_sigma: f64,
        ancillary_variable: Option<String>,
        nan_sigma_policy: LpcodecNanSigmaPolicy,
    },
    /// Declarative heteroscedastic per-element `max_error` metadata (`|x_hat_i - x_i| <= max_error_i`).
    /// Requires encoding via `store_subset_heteroscedastic` or `lpcodec.write_zarr`.
    HeteroscedasticMaxError {
        ancillary_variable: Option<String>,
        nan_sigma_policy: LpcodecNanSigmaPolicy,
    },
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
        factor: f64,
    },
    /// Forward-compatible placeholder for future encoder-only tolerance metadata (read-only decode safe).
    UnknownEncoderMode(serde_json::Map<String, serde_json::Value>),
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
enum KnownToleranceWire {
    Lossless,
    Absolute {
        max_error: f64,
    },
    PerAxisAbsolute {
        axis: usize,
        max_errors: Vec<f64>,
    },
    HeteroscedasticNoiseSigma {
        #[serde(alias = "factor")]
        step_over_sigma: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ancillary_variable: Option<String>,
        #[serde(default)]
        nan_sigma_policy: LpcodecNanSigmaPolicy,
    },
    HeteroscedasticMaxError {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ancillary_variable: Option<String>,
        #[serde(default)]
        nan_sigma_policy: LpcodecNanSigmaPolicy,
    },
    RelativeKeepbits {
        keepbits: u32,
    },
    RelativeMaxError {
        max_rel_error: f64,
    },
    RelativeDb {
        max_error_db: f64,
    },
    CfPhysicalError {
        phys_max_error: f64,
        scale_factor: f64,
    },
    ScaleOffsetError {
        phys_max_error: f64,
        scale: f64,
    },
    NoiseSigma {
        noise_sigma: f64,
        #[serde(alias = "step_over_sigma")]
        factor: f64,
    },
}

const KNOWN_TOLERANCE_MODES: &[&str] = &[
    "lossless",
    "absolute",
    "per_axis_absolute",
    "heteroscedastic_noise_sigma",
    "heteroscedastic_max_error",
    "relative_keepbits",
    "relative_max_error",
    "relative_db",
    "cf_physical_error",
    "scale_offset_error",
    "noise_sigma",
];

impl Serialize for LpcodecToleranceConfig {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Lossless => KnownToleranceWire::Lossless.serialize(serializer),
            Self::Absolute { max_error } => {
                KnownToleranceWire::Absolute { max_error: *max_error }.serialize(serializer)
            }
            Self::PerAxisAbsolute { axis, max_errors } => KnownToleranceWire::PerAxisAbsolute {
                axis: *axis,
                max_errors: max_errors.clone(),
            }
            .serialize(serializer),
            Self::HeteroscedasticNoiseSigma {
                step_over_sigma,
                ancillary_variable,
                nan_sigma_policy,
            } => KnownToleranceWire::HeteroscedasticNoiseSigma {
                step_over_sigma: *step_over_sigma,
                ancillary_variable: ancillary_variable.clone(),
                nan_sigma_policy: *nan_sigma_policy,
            }
            .serialize(serializer),
            Self::HeteroscedasticMaxError {
                ancillary_variable,
                nan_sigma_policy,
            } => KnownToleranceWire::HeteroscedasticMaxError {
                ancillary_variable: ancillary_variable.clone(),
                nan_sigma_policy: *nan_sigma_policy,
            }
            .serialize(serializer),
            Self::RelativeKeepbits { keepbits } => {
                KnownToleranceWire::RelativeKeepbits { keepbits: *keepbits }.serialize(serializer)
            }
            Self::RelativeMaxError { max_rel_error } => KnownToleranceWire::RelativeMaxError {
                max_rel_error: *max_rel_error,
            }
            .serialize(serializer),
            Self::RelativeDb { max_error_db } => KnownToleranceWire::RelativeDb {
                max_error_db: *max_error_db,
            }
            .serialize(serializer),
            Self::CfPhysicalError {
                phys_max_error,
                scale_factor,
            } => KnownToleranceWire::CfPhysicalError {
                phys_max_error: *phys_max_error,
                scale_factor: *scale_factor,
            }
            .serialize(serializer),
            Self::ScaleOffsetError {
                phys_max_error,
                scale,
            } => KnownToleranceWire::ScaleOffsetError {
                phys_max_error: *phys_max_error,
                scale: *scale,
            }
            .serialize(serializer),
            Self::NoiseSigma {
                noise_sigma,
                factor,
            } => KnownToleranceWire::NoiseSigma {
                noise_sigma: *noise_sigma,
                factor: *factor,
            }
            .serialize(serializer),
            Self::UnknownEncoderMode(map) => map.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for LpcodecToleranceConfig {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let val = serde_json::Value::deserialize(deserializer)?;
        let serde_json::Value::Object(map) = val else {
            return Err(serde::de::Error::custom("tolerance must be a JSON object"));
        };
        let Some(serde_json::Value::String(mode)) = map.get("mode") else {
            return Err(serde::de::Error::custom(
                "tolerance object must include string field 'mode'",
            ));
        };
        if !KNOWN_TOLERANCE_MODES.contains(&mode.as_str()) {
            return Ok(Self::UnknownEncoderMode(map));
        }
        let wire: KnownToleranceWire = serde_json::from_value(serde_json::Value::Object(map))
            .map_err(serde::de::Error::custom)?;
        Ok(match wire {
            KnownToleranceWire::Lossless => Self::Lossless,
            KnownToleranceWire::Absolute { max_error } => Self::Absolute { max_error },
            KnownToleranceWire::PerAxisAbsolute { axis, max_errors } => {
                Self::PerAxisAbsolute { axis, max_errors }
            }
            KnownToleranceWire::HeteroscedasticNoiseSigma {
                step_over_sigma,
                ancillary_variable,
                nan_sigma_policy,
            } => Self::HeteroscedasticNoiseSigma {
                step_over_sigma,
                ancillary_variable,
                nan_sigma_policy,
            },
            KnownToleranceWire::HeteroscedasticMaxError {
                ancillary_variable,
                nan_sigma_policy,
            } => Self::HeteroscedasticMaxError {
                ancillary_variable,
                nan_sigma_policy,
            },
            KnownToleranceWire::RelativeKeepbits { keepbits } => Self::RelativeKeepbits { keepbits },
            KnownToleranceWire::RelativeMaxError { max_rel_error } => {
                Self::RelativeMaxError { max_rel_error }
            }
            KnownToleranceWire::RelativeDb { max_error_db } => Self::RelativeDb { max_error_db },
            KnownToleranceWire::CfPhysicalError {
                phys_max_error,
                scale_factor,
            } => Self::CfPhysicalError {
                phys_max_error,
                scale_factor,
            },
            KnownToleranceWire::ScaleOffsetError {
                phys_max_error,
                scale,
            } => Self::ScaleOffsetError {
                phys_max_error,
                scale,
            },
            KnownToleranceWire::NoiseSigma {
                noise_sigma,
                factor,
            } => Self::NoiseSigma {
                noise_sigma,
                factor,
            },
        })
    }
}

impl LpcodecToleranceConfig {
    pub fn to_tolerance(&self) -> Result<Tolerance, String> {
        match *self {
            LpcodecToleranceConfig::Lossless => Ok(Tolerance::Lossless),
            LpcodecToleranceConfig::Absolute { max_error } => {
                if !max_error.is_finite() || max_error < 0.0 {
                    return Err("absolute max_error must be finite and >= 0".into());
                }
                Ok(Tolerance::Absolute { max_error })
            }
            LpcodecToleranceConfig::PerAxisAbsolute {
                axis: _,
                ref max_errors,
            } => {
                if max_errors.is_empty() {
                    return Err("per_axis_absolute max_errors must be non-empty".into());
                }
                if !max_errors.iter().all(|v| v.is_finite() && *v >= 0.0) {
                    return Err(
                        "per_axis_absolute max_errors entries must be finite and >= 0".into(),
                    );
                }
                Err(
                    "per_axis_absolute varies across an axis and cannot be reduced to a scalar Tolerance; encode chunks via LpcodecCodec"
                        .into(),
                )
            }
            LpcodecToleranceConfig::HeteroscedasticNoiseSigma {
                step_over_sigma, ..
            } => {
                if !step_over_sigma.is_finite() || step_over_sigma < 0.0 {
                    return Err("heteroscedastic_noise_sigma step_over_sigma must be finite and >= 0".into());
                }
                Err(
                    "heteroscedastic_noise_sigma varies spatially and cannot be reduced to a scalar Tolerance; encode chunks via store_subset_heteroscedastic or lpcodec.write_zarr"
                        .into(),
                )
            }
            LpcodecToleranceConfig::HeteroscedasticMaxError { .. } => Err(
                "heteroscedastic_max_error varies spatially and cannot be reduced to a scalar Tolerance; encode chunks via store_subset_heteroscedastic or lpcodec.write_zarr"
                    .into(),
            ),
            LpcodecToleranceConfig::UnknownEncoderMode(ref m) => Err(format!(
                "unrecognized future LPCodec tolerance mode {:?} cannot be used for encoding",
                m.get("mode")
            )),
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

/// Pseudorandom `Threefry-4x32-12` subtractive dithering configuration in Zarr v3 JSON metadata.
/// Uses `[u32; 4]` for seeded 128-bit keys so every element is `< 2^32 < 2^53` (100% IEEE-754 JSON-safe).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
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
    /// Coordinate-deterministic 128-bit dataset seed `[u32; 4]` (`derive_chunk_key(seed, chunk_coords)`).
    DatasetSeeded { seed: [u32; 4] },
    /// Coordinate-deterministic 128-bit dataset seed `[u32; 4]` on both `Absolute` and `Relative*`.
    DatasetSeededWithRelative { seed: [u32; 4] },
    /// Forward-compatible placeholder for future encoder-only dither metadata (read-only decode safe).
    UnknownEncoderMode(serde_json::Map<String, serde_json::Value>),
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
enum KnownDitherWire {
    None,
    Auto,
    AutoWithRelative,
    Seeded { key: [u32; 4] },
    SeededWithRelative { key: [u32; 4] },
    DatasetSeeded { seed: [u32; 4] },
    DatasetSeededWithRelative { seed: [u32; 4] },
}

const KNOWN_DITHER_MODES: &[&str] = &[
    "none",
    "auto",
    "auto_with_relative",
    "seeded",
    "seeded_with_relative",
    "dataset_seeded",
    "dataset_seeded_with_relative",
];

impl Serialize for LpcodecDitherConfig {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::None => KnownDitherWire::None.serialize(serializer),
            Self::Auto => KnownDitherWire::Auto.serialize(serializer),
            Self::AutoWithRelative => KnownDitherWire::AutoWithRelative.serialize(serializer),
            Self::Seeded { key } => KnownDitherWire::Seeded { key: *key }.serialize(serializer),
            Self::SeededWithRelative { key } => {
                KnownDitherWire::SeededWithRelative { key: *key }.serialize(serializer)
            }
            Self::DatasetSeeded { seed } => {
                KnownDitherWire::DatasetSeeded { seed: *seed }.serialize(serializer)
            }
            Self::DatasetSeededWithRelative { seed } => {
                KnownDitherWire::DatasetSeededWithRelative { seed: *seed }.serialize(serializer)
            }
            Self::UnknownEncoderMode(map) => map.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for LpcodecDitherConfig {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let val = serde_json::Value::deserialize(deserializer)?;
        let serde_json::Value::Object(map) = val else {
            return Err(serde::de::Error::custom("dither must be a JSON object"));
        };
        let Some(serde_json::Value::String(mode)) = map.get("mode") else {
            return Err(serde::de::Error::custom(
                "dither object must include string field 'mode'",
            ));
        };
        if !KNOWN_DITHER_MODES.contains(&mode.as_str()) {
            return Ok(Self::UnknownEncoderMode(map));
        }
        let wire: KnownDitherWire = serde_json::from_value(serde_json::Value::Object(map))
            .map_err(serde::de::Error::custom)?;
        Ok(match wire {
            KnownDitherWire::None => Self::None,
            KnownDitherWire::Auto => Self::Auto,
            KnownDitherWire::AutoWithRelative => Self::AutoWithRelative,
            KnownDitherWire::Seeded { key } => Self::Seeded { key },
            KnownDitherWire::SeededWithRelative { key } => Self::SeededWithRelative { key },
            KnownDitherWire::DatasetSeeded { seed } => Self::DatasetSeeded { seed },
            KnownDitherWire::DatasetSeededWithRelative { seed } => {
                Self::DatasetSeededWithRelative { seed }
            }
        })
    }
}

impl LpcodecDitherConfig {
    pub fn is_default(&self) -> bool {
        matches!(self, Self::Auto)
    }

    /// Construct [`Self::DatasetSeeded`] from a 128-bit integer seed.
    pub fn dataset_seeded_u128(seed: u128) -> Self {
        Self::DatasetSeeded {
            seed: [
                seed as u32,
                (seed >> 32) as u32,
                (seed >> 64) as u32,
                (seed >> 96) as u32,
            ],
        }
    }

    /// Construct [`Self::DatasetSeededWithRelative`] from a 128-bit integer seed.
    pub fn dataset_seeded_with_relative_u128(seed: u128) -> Self {
        Self::DatasetSeededWithRelative {
            seed: [
                seed as u32,
                (seed >> 32) as u32,
                (seed >> 64) as u32,
                (seed >> 96) as u32,
            ],
        }
    }

    pub fn dataset_seed_u128(&self) -> Option<u128> {
        match *self {
            Self::DatasetSeeded { seed } | Self::DatasetSeededWithRelative { seed } => {
                Some(pack_key_u128(seed))
            }
            _ => None,
        }
    }

    pub fn to_dither_mode(&self) -> Result<DitherMode, String> {
        match *self {
            Self::None => Ok(DitherMode::None),
            Self::Auto => Ok(DitherMode::Auto),
            Self::AutoWithRelative => Ok(DitherMode::AutoWithRelative),
            Self::Seeded { key } => Ok(DitherMode::Seeded(key)),
            Self::SeededWithRelative { key } => Ok(DitherMode::SeededWithRelative(key)),
            Self::DatasetSeeded { .. } | Self::DatasetSeededWithRelative { .. } => Err(
                "dataset_seeded dither requires chunk coordinates via store_subset_heteroscedastic or lpcodec.write_zarr"
                    .into(),
            ),
            Self::UnknownEncoderMode(ref m) => Err(format!(
                "unrecognized future LPCodec dither mode {:?} cannot be used for encoding",
                m.get("mode")
            )),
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
    /// Optional per-axis upper bound on auto-sized sub-chunks (`None` or `0` leaves an axis uncapped).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_subchunk_shape: Option<Vec<Option<usize>>>,
    /// Optional fixed axis cascade permutation overriding automatic ordering.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dim_order: Option<Vec<usize>>,
    /// Pseudorandom `Threefry-4x32-12` subtractive dithering configuration (defaults to `"auto"`).
    #[serde(default)]
    pub dither: LpcodecDitherConfig,
    /// Whether floating-point `-0.0` vs `+0.0` sign bits are preserved (default: `true`).
    #[serde(default = "default_true")]
    pub preserve_signed_zero: bool,
    /// Whether exact `0` / `±0.0` values are kept un-dithered in float `Absolute` dither (default: `true`).
    #[serde(default = "default_true")]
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
            max_subchunk_shape: None,
            dim_order: None,
            dither: LpcodecDitherConfig::Auto,
            preserve_signed_zero: true,
            preserve_zero_in_lossy: true,
            exact_special_bits: None,
        }
    }
}

type HeteroChunkOverride<'a> = (&'a [u8], &'a [usize], bool, f64, InvalidMapEntryPolicy);

/// Zarr v3 `ArrayToBytes` codec wrapping the formally verified `LPCodec1` engine.
#[derive(Debug, Clone)]
pub struct LpcodecCodec {
    config: LpcodecCodecConfiguration,
    tolerance: Tolerance,
    per_axis_errors: Option<(usize, Arc<[u8]>, usize)>,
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
        if let Some(ref msc) = config.max_subchunk_shape
            && msc.contains(&Some(0))
        {
            return Err(PluginCreateError::Other(
                "max_subchunk_shape non-null entries must be >= 1".to_string(),
            ));
        }
        if let Some(ref perm) = config.dim_order {
            DimPlan::from_perm(perm.clone())
                .map_err(|e| PluginCreateError::Other(format!("invalid dim_order: {e}")))?;
        }
        let (tolerance, per_axis_errors) = match config.tolerance {
            LpcodecToleranceConfig::PerAxisAbsolute {
                axis,
                ref max_errors,
            } => {
                if max_errors.is_empty() {
                    return Err(PluginCreateError::Other(
                        "per_axis_absolute max_errors must be non-empty".into(),
                    ));
                }
                if !max_errors.iter().all(|v| v.is_finite() && *v >= 0.0) {
                    return Err(PluginCreateError::Other(
                        "per_axis_absolute max_errors entries must be finite and >= 0".into(),
                    ));
                }
                let mut le_bytes = Vec::with_capacity(max_errors.len() * 8);
                for &v in max_errors {
                    le_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
                }
                (
                    Tolerance::Lossless,
                    Some((axis, Arc::from(le_bytes), max_errors.len())),
                )
            }
            LpcodecToleranceConfig::HeteroscedasticNoiseSigma {
                step_over_sigma, ..
            } => {
                if !step_over_sigma.is_finite() || step_over_sigma < 0.0 {
                    return Err(PluginCreateError::Other(
                        "heteroscedastic_noise_sigma step_over_sigma must be finite and >= 0".into(),
                    ));
                }
                (Tolerance::Lossless, None)
            }
            LpcodecToleranceConfig::HeteroscedasticMaxError { .. }
            | LpcodecToleranceConfig::UnknownEncoderMode(_) => (Tolerance::Lossless, None),
            ref other => {
                let tol = other.to_tolerance().map_err(PluginCreateError::Other)?;
                (tol, None)
            }
        };
        Ok(Self {
            config: config.clone(),
            tolerance,
            per_axis_errors,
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
        cfg.dither = DitherMode::Auto;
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
        cfg.max_subchunk_shape = match self.config.max_subchunk_shape {
            Some(ref msc) => {
                let mut v: Vec<usize> = msc.iter().map(|opt| opt.unwrap_or(0)).collect();
                if is_complex && v.len() == logical_ndim {
                    v.push(2);
                }
                if v.len() != comp_ndim {
                    return Err(CodecError::Other(format!(
                        "max_subchunk_shape length {} does not match chunk dimensionality {}",
                        v.len(),
                        comp_ndim
                    )));
                }
                Some(v)
            }
            None => None,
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

    #[allow(clippy::too_many_arguments)]
    fn encode_chunk_le(
        &self,
        le_bytes: &[u8],
        dtype: Dtype,
        is_complex: bool,
        logical_shape: &[usize],
        fill_value: &FillValue,
        dither_override: Option<DitherMode>,
        hetero_override: Option<HeteroChunkOverride<'_>>,
        concurrent_target: usize,
    ) -> Result<Vec<u8>, CodecError> {
        let logical_ndim = logical_shape.len();
        if is_complex && logical_ndim > 14 {
            return Err(CodecError::Other(
                "complex LPCodec arrays support at most 14 logical dimensions".into(),
            ));
        }
        if let LpcodecToleranceConfig::UnknownEncoderMode(ref m) = self.config.tolerance {
            return Err(CodecError::Other(format!(
                "unrecognized future LPCodec tolerance mode {:?} cannot be used for encoding",
                m.get("mode")
            )));
        }
        let mut usize_shape = logical_shape.to_vec();
        if is_complex {
            usize_shape.push(2);
        }
        let mut enc_cfg =
            self.build_encode_config(dtype, is_complex, logical_ndim, fill_value)?;
        enc_cfg.num_threads = concurrent_target.max(1);
        enc_cfg.dither = match dither_override {
            Some(dm) => dm,
            None => self
                .config
                .dither
                .to_dither_mode()
                .map_err(CodecError::Other)?,
        };
        if let Some((map_le, map_shape, is_sigma, step_over_sigma, policy)) = hetero_override {
            let (encoded, _) = if is_sigma {
                encode_array_noise_sigma_map_with_policy(
                    le_bytes,
                    dtype,
                    &usize_shape,
                    &enc_cfg,
                    map_le,
                    map_shape,
                    step_over_sigma,
                    policy,
                )
            } else {
                encode_array_heteroscedastic_with_policy(
                    le_bytes,
                    dtype,
                    &usize_shape,
                    &enc_cfg,
                    map_le,
                    map_shape,
                    policy,
                )
            }
            .map_err(|e| CodecError::Other(format!("lpcodec heteroscedastic encode error: {e}")))?;
            Ok(encoded)
        } else if matches!(
            self.config.tolerance,
            LpcodecToleranceConfig::HeteroscedasticNoiseSigma { .. }
                | LpcodecToleranceConfig::HeteroscedasticMaxError { .. }
        ) {
            Err(CodecError::Other(
                "heteroscedastic_* tolerance requires supplying noise_sigma_map or max_error_map via store_subset_heteroscedastic (or lpcodec.write_zarr)"
                    .into(),
            ))
        } else if let Some((axis, ref err_le, err_len)) = self.per_axis_errors {
            if axis >= logical_ndim {
                return Err(CodecError::Other(format!(
                    "per_axis_absolute axis {axis} out of bounds for chunk dimensionality {logical_ndim}"
                )));
            }
            if logical_shape[axis] != err_len {
                return Err(CodecError::Other(format!(
                    "per_axis_absolute max_errors length {err_len} != chunk extent {} along axis {axis}",
                    logical_shape[axis]
                )));
            }
            let mut err_shape = vec![1usize; usize_shape.len() - axis];
            err_shape[0] = err_len;
            let (encoded, _) = encode_array_heteroscedastic(
                le_bytes,
                dtype,
                &usize_shape,
                &enc_cfg,
                err_le,
                &err_shape,
            )
            .map_err(|e| CodecError::Other(format!("lpcodec per_axis_absolute encode error: {e}")))?;
            Ok(encoded)
        } else {
            let (encoded, _) = encode_array(le_bytes, dtype, &usize_shape, &enc_cfg)
                .map_err(|e| CodecError::Other(format!("lpcodec encode error: {e}")))?;
            Ok(encoded)
        }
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
        let logical_shape: Vec<usize> = shape
            .iter()
            .map(|d| usize::try_from(d.get()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| CodecError::Other("chunk dimension exceeds usize".into()))?;
        let encoded = self.encode_chunk_le(
            &le_bytes,
            dtype,
            is_complex,
            &logical_shape,
            fill_value,
            None,
            None,
            options.concurrent_target(),
        )?;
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
            nodata_mode: self.config.nodata_mode,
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
    nodata_mode: LpcodecNodataMode,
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

#[inline]
fn u64_to_ne_bytes_vec(val: u64, bw: usize) -> Vec<u8> {
    match bw {
        1 => vec![val as u8],
        2 => (val as u16).to_ne_bytes().to_vec(),
        4 => (val as u32).to_ne_bytes().to_vec(),
        8 => val.to_ne_bytes().to_vec(),
        _ => Vec::new(),
    }
}

fn convert_fill_value_ne_bytes(
    src_dtype: Dtype,
    is_complex: bool,
    fill_value: &FillValue,
    nodata_mode: LpcodecNodataMode,
    out_spec: DecodeOutputSpec,
) -> Result<Vec<u8>, CodecError> {
    if !out_spec.is_supported_from(src_dtype) {
        return Err(CodecError::Other(format!(
            "unsupported reader-side out_dtype conversion {:?} -> {:?}",
            src_dtype, out_spec.out_dtype
        )));
    }
    let nodata = map_fill_value_to_nodata_ext(src_dtype, is_complex, fill_value, nodata_mode)?;
    let src_bw = src_dtype.byte_width();
    let out_bw = out_spec.out_dtype.byte_width();
    let fv_ne = fill_value.as_ne_bytes();
    let comps = if is_complex { 2usize } else { 1usize };
    if fv_ne.len() != comps * src_bw {
        return Err(CodecError::Other(format!(
            "fill_value byte width {} != expected {}",
            fv_ne.len(),
            comps * src_bw
        )));
    }
    let mut out = Vec::with_capacity(comps * out_bw);
    for c in 0..comps {
        let raw_le = native_bytes_to_le_u64(&fv_ne[c * src_bw..(c + 1) * src_bw]);
        let cast_v = cast_raw_element(src_dtype, out_spec, nodata, raw_le, 0)
            .map_err(|e| CodecError::Other(format!("lpcodec fill_value cast error: {e}")))?;
        out.extend_from_slice(&u64_to_ne_bytes_vec(cast_v, out_bw));
    }
    Ok(out)
}

impl LpcodecPartialDecoder {
    /// Partially decode an `Indexer` directly into `out_spec.out_dtype` native-endian bytes
    /// sub-chunk by sub-chunk, without allocating a full-chunk intermediate source-dtype buffer.
    pub fn partial_decode_as(
        &self,
        indexer: &dyn Indexer,
        out_spec: DecodeOutputSpec,
        options: &CodecOptions,
    ) -> Result<Vec<u8>, CodecError> {
        if indexer.dimensionality() != self.ndim {
            return Err(CodecError::Other(format!(
                "indexer dimensionality {} != chunk dimensionality {}",
                indexer.dimensionality(),
                self.ndim
            )));
        }
        if !out_spec.is_supported_from(self.dtype) {
            return Err(CodecError::Other(format!(
                "unsupported reader-side out_dtype conversion {:?} -> {:?}",
                self.dtype, out_spec.out_dtype
            )));
        }

        let out_bw = out_spec.out_dtype.byte_width();
        let comp_factor = if self.is_complex { 2usize } else { 1usize };
        let logical_elems = usize::try_from(indexer.len())
            .map_err(|_| CodecError::Other("indexer length exceeds usize".into()))?;
        let out_elems = logical_elems
            .checked_mul(comp_factor)
            .ok_or_else(|| CodecError::Other("partial decode component count overflow".into()))?;
        if out_elems > (isize::MAX as usize) / out_bw {
            return Err(CodecError::Other(
                "partial decode output exceeds layout limit".into(),
            ));
        }

        let Some(ref dir) = self.dir else {
            let fv_cast = convert_fill_value_ne_bytes(
                self.dtype,
                self.is_complex,
                &self.fill_value,
                self.nodata_mode,
                out_spec,
            )?;
            let mut out = Vec::with_capacity(logical_elems.saturating_mul(fv_cast.len()));
            for _ in 0..logical_elems {
                out.extend_from_slice(&fv_cast);
            }
            return Ok(out);
        };

        if out_elems == 0 {
            return Ok(Vec::new());
        }
        if out_elems > MAX_PARTIAL_DECODE_REQS {
            return Err(CodecError::Other(
                "partial decode request count exceeds layout limit".into(),
            ));
        }

        let threads = options.concurrent_target().max(1);
        let dir_ndim = dir.shape().len();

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
                gather_box_partial_decode_as_with_threads(dir, &plan, slices, threads, out_spec)
            })?;
            return Ok(le_to_ne_vec(out_le, out_bw));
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
            gather_partial_decode_as_with_threads(dir, &plan, slices, threads, out_spec)
        })?;
        Ok(le_to_ne_vec(out_le, out_bw))
    }
}

fn compute_row_major_strides(shape: &[usize]) -> Result<Vec<usize>, CodecError> {
    let mut strides = vec![1usize; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        strides[d] = strides[d + 1]
            .checked_mul(shape[d + 1])
            .ok_or_else(|| CodecError::Other("subset stride overflow".into()))?;
    }
    Ok(strides)
}

fn copy_patch_into_subset(
    dst: &mut [u8],
    dst_shape: &[usize],
    dst_strides: &[usize],
    patch_origin_in_dst: &[usize],
    patch_shape: &[usize],
    patch_bytes: &[u8],
    elem_bytes: usize,
) -> Result<(), CodecError> {
    let patch_elems: usize = patch_shape.iter().try_fold(1usize, |a, &b| {
        a.checked_mul(b)
            .ok_or_else(|| CodecError::Other("patch element count overflow".into()))
    })?;
    if patch_elems == 0 {
        return Ok(());
    }
    if patch_bytes.len() != patch_elems.saturating_mul(elem_bytes) {
        return Err(CodecError::Other(format!(
            "patch byte length {} != expected {}",
            patch_bytes.len(),
            patch_elems.saturating_mul(elem_bytes)
        )));
    }
    if dst_shape.is_empty() {
        dst[..elem_bytes].copy_from_slice(&patch_bytes[..elem_bytes]);
        return Ok(());
    }
    let ndim = dst_shape.len();
    let row_elems = patch_shape[ndim - 1];
    let row_bytes = row_elems * elem_bytes;
    let outer_rows = patch_elems / row_elems;
    let mut coord = vec![0usize; ndim];
    for r in 0..outer_rows {
        let mut dst_flat = 0usize;
        for d in 0..ndim {
            dst_flat += (patch_origin_in_dst[d] + coord[d]) * dst_strides[d];
        }
        let dst_off = dst_flat * elem_bytes;
        let src_off = r * row_bytes;
        dst[dst_off..dst_off + row_bytes].copy_from_slice(&patch_bytes[src_off..src_off + row_bytes]);
        if r + 1 < outer_rows {
            for d in (0..ndim - 1).rev() {
                coord[d] += 1;
                if coord[d] < patch_shape[d] {
                    break;
                }
                coord[d] = 0;
            }
        }
    }
    Ok(())
}

fn fill_patch_into_subset(
    dst: &mut [u8],
    dst_shape: &[usize],
    dst_strides: &[usize],
    patch_origin_in_dst: &[usize],
    patch_shape: &[usize],
    elem_fill_bytes: &[u8],
) -> Result<(), CodecError> {
    let elem_bytes = elem_fill_bytes.len();
    let patch_elems: usize = patch_shape.iter().try_fold(1usize, |a, &b| {
        a.checked_mul(b)
            .ok_or_else(|| CodecError::Other("patch element count overflow".into()))
    })?;
    if patch_elems == 0 {
        return Ok(());
    }
    if dst_shape.is_empty() {
        dst[..elem_bytes].copy_from_slice(elem_fill_bytes);
        return Ok(());
    }
    let ndim = dst_shape.len();
    let row_elems = patch_shape[ndim - 1];
    let mut row_buf = Vec::with_capacity(row_elems * elem_bytes);
    for _ in 0..row_elems {
        row_buf.extend_from_slice(elem_fill_bytes);
    }
    let row_bytes = row_buf.len();
    let outer_rows = patch_elems / row_elems;
    let mut coord = vec![0usize; ndim];
    for r in 0..outer_rows {
        let mut dst_flat = 0usize;
        for d in 0..ndim {
            dst_flat += (patch_origin_in_dst[d] + coord[d]) * dst_strides[d];
        }
        let dst_off = dst_flat * elem_bytes;
        dst[dst_off..dst_off + row_bytes].copy_from_slice(&row_buf);
        if r + 1 < outer_rows {
            for d in (0..ndim - 1).rev() {
                coord[d] += 1;
                if coord[d] < patch_shape[d] {
                    break;
                }
                coord[d] = 0;
            }
        }
    }
    Ok(())
}

fn extract_exclusive_sharded_lpcodec<TStorage: ?Sized>(
    array: &Array<TStorage>,
) -> Option<(Arc<LpcodecCodec>, Vec<NonZeroU64>)> {
    if !array.is_exclusively_sharded() {
        return None;
    }
    let cfg = array
        .codecs()
        .array_to_bytes_codec()
        .configuration(ZarrVersion::V3, &CodecMetadataOptions::default())?;
    let ShardingCodecConfiguration::V1(sharding_cfg) =
        ShardingCodecConfiguration::try_from_configuration(cfg).ok()?
    else {
        return None;
    };
    let inner_chain = CodecChain::from_metadata(&sharding_cfg.codecs).ok()?;
    if !inner_chain.array_to_array_codecs().is_empty()
        || !inner_chain.bytes_to_bytes_codecs().is_empty()
    {
        return None;
    }
    let lp_ref = inner_chain
        .array_to_bytes_codec()
        .as_any()
        .downcast_ref::<LpcodecCodec>()?;
    Some((Arc::new(lp_ref.clone()), sharding_cfg.chunk_shape))
}

/// Extract the configured [`LpcodecCodecConfiguration`] from a Zarr v3 `Array` (supporting both
/// direct unsharded `LpcodecCodec` arrays and `sharding_indexed` arrays wrapping `LpcodecCodec`).
pub fn extract_array_lpcodec_config<TStorage: ?Sized>(
    array: &Array<TStorage>,
) -> Option<LpcodecCodecConfiguration> {
    if let Some((inner_lp, _)) = extract_exclusive_sharded_lpcodec(array) {
        return Some(inner_lp.config.clone());
    }
    if array.codecs().array_to_array_codecs().is_empty()
        && array.codecs().bytes_to_bytes_codecs().is_empty()
    {
        return array
            .codecs()
            .array_to_bytes_codec()
            .as_any()
            .downcast_ref::<LpcodecCodec>()
            .map(|c| c.config.clone());
    }
    None
}

/// Read an axis-aligned `subset` from a Zarr v3 `Array` (unsharded or `sharding_indexed`) directly
/// into `out_spec.out_dtype` native-endian bytes (`Vec<u8>`), fetching ONLY intersecting shards,
/// chunks, and `LPCodec1` ND sub-chunks via byte-range requests and converting inside L1 scratch
/// without allocating full-chunk source-dtype buffers.
pub fn retrieve_subset_as<TStorage: ?Sized + ReadableStorageTraits + 'static>(
    array: &Array<TStorage>,
    subset: &dyn ArraySubsetTraits,
    out_spec: DecodeOutputSpec,
    options: &CodecOptions,
) -> Result<Vec<u8>, ArrayError> {
    if subset.dimensionality() != array.dimensionality() {
        return Err(ArrayError::InvalidArraySubset(
            subset.to_array_subset(),
            array.shape().to_vec(),
        ));
    }
    if !subset.inbounds_shape(array.shape()) {
        return Err(ArrayError::InvalidArraySubset(
            subset.to_array_subset(),
            array.shape().to_vec(),
        ));
    }

    let (src_dtype, is_complex) =
        zarrs_to_lpcodec_dtype_ext(array.data_type()).map_err(ArrayError::CodecError)?;
    if !out_spec.is_supported_from(src_dtype) {
        return Err(ArrayError::CodecError(CodecError::Other(format!(
            "unsupported reader-side out_dtype conversion {:?} -> {:?}",
            src_dtype, out_spec.out_dtype
        ))));
    }

    let comp_factor = if is_complex { 2usize } else { 1usize };
    let out_bw = out_spec.out_dtype.byte_width();
    let elem_out_bytes = comp_factor * out_bw;
    let dst_shape: Vec<usize> = subset
        .shape()
        .iter()
        .map(|&d| usize::try_from(d))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| ArrayError::CodecError(CodecError::Other("subset dim exceeds usize".into())))?;
    let total_elems: usize = dst_shape.iter().try_fold(1usize, |a, &b| {
        a.checked_mul(b)
            .ok_or_else(|| ArrayError::CodecError(CodecError::Other("subset count overflow".into())))
    })?;
    let total_bytes = total_elems
        .checked_mul(elem_out_bytes)
        .ok_or_else(|| ArrayError::CodecError(CodecError::Other("subset byte count overflow".into())))?;
    if total_bytes > isize::MAX as usize {
        return Err(ArrayError::CodecError(CodecError::Other(
            "subset output exceeds layout limit".into(),
        )));
    }
    if total_elems == 0 {
        return Ok(Vec::new());
    }

    let dst_strides = compute_row_major_strides(&dst_shape).map_err(ArrayError::CodecError)?;
    let sharded_lp = extract_exclusive_sharded_lpcodec(array);
    let direct_nodata_mode = if sharded_lp.is_none()
        && array.codecs().array_to_array_codecs().is_empty()
        && array.codecs().bytes_to_bytes_codecs().is_empty()
    {
        array
            .codecs()
            .array_to_bytes_codec()
            .as_any()
            .downcast_ref::<LpcodecCodec>()
            .map(|c| c.config.nodata_mode)
    } else {
        None
    };
    let nodata_mode = if let Some((ref inner_lp, _)) = sharded_lp {
        inner_lp.config.nodata_mode
    } else if let Some(nm) = direct_nodata_mode {
        nm
    } else {
        return Err(ArrayError::CodecError(CodecError::Other(
            "retrieve_subset_as requires an Array backed directly by LpcodecCodec or by sharding_indexed with inner LpcodecCodec".into(),
        )));
    };
    let fv_cast_ne = convert_fill_value_ne_bytes(
        src_dtype,
        is_complex,
        array.fill_value(),
        nodata_mode,
        out_spec,
    )
    .map_err(ArrayError::CodecError)?;

    let mut dst = vec![0u8; total_bytes];

    // Fast path for `sharding_indexed` Zarr v3 arrays backed by inner `LpcodecCodec`:
    // uses `ArrayShardedReadableExtCache` to read each shard index once and byte-range-slices
    // only intersecting inner `LPCodec1` chunks and sub-chunks!
    if let Some((inner_lp_codec, inner_chunk_shape)) = sharded_lp {
        let subchunk_grid = array.subchunk_grid();
        let Some(inner_chunks) = subchunk_grid
            .chunks_in_array_subset(subset)
            .map_err(|e| ArrayError::CodecError(CodecError::Other(e.to_string())))?
        else {
            return Err(ArrayError::InvalidArraySubset(
                subset.to_array_subset(),
                array.shape().to_vec(),
            ));
        };
        let shard_cache = ArrayShardedReadableExtCache::new(array);
        let storage_handle = Arc::new(StorageHandle::new(array.storage()));
        let storage_transformer = array
            .storage_transformers()
            .create_readable_transformer(storage_handle)?;
        let shard_shape_grid = array.chunk_grid();

        for inner_indices in inner_chunks.indices().into_iter() {
            let Some(unit_subset) = subchunk_grid
                .subset(&inner_indices)
                .map_err(|e| ArrayError::CodecError(CodecError::Other(e.to_string())))?
            else {
                continue;
            };
            let overlap = unit_subset.overlap(subset)?;
            let rel_in_unit = overlap.relative_to(unit_subset.start())?;
            let rel_in_dst = overlap.relative_to(&subset.start())?;
            let patch_origin: Vec<usize> = rel_in_dst
                .start()
                .iter()
                .map(|&v| v as usize)
                .collect();
            let patch_shape: Vec<usize> = rel_in_dst
                .shape()
                .iter()
                .map(|&v| v as usize)
                .collect();

            match array.subchunk_byte_range(&shard_cache, &inner_indices)? {
                None => {
                    fill_patch_into_subset(
                        &mut dst,
                        &dst_shape,
                        &dst_strides,
                        &patch_origin,
                        &patch_shape,
                        &fv_cast_ne,
                    )
                    .map_err(ArrayError::CodecError)?;
                }
                Some(byte_range) => {
                    let ByteRange::FromStart(byte_off, Some(byte_len)) = byte_range else {
                        return Err(ArrayError::CodecError(CodecError::Other(
                            "unexpected unbounded shard subchunk byte range".into(),
                        )));
                    };
                    // Compute containing outer shard indices from `unit_subset.start()`.
                    let Some(shard_indices) = shard_shape_grid
                        .chunk_indices(unit_subset.start())
                        .map_err(|e| ArrayError::CodecError(CodecError::Other(e.to_string())))?
                    else {
                        return Err(ArrayError::InvalidChunkGridIndicesError(
                            inner_indices.to_vec(),
                        ));
                    };
                    let shard_input: Arc<dyn BytesPartialDecoderTraits> =
                        Arc::new(StoragePartialDecoder::new(
                            storage_transformer.clone(),
                            array.chunk_key(&shard_indices),
                        ));
                    let interval_handle: Arc<dyn BytesPartialDecoderTraits> =
                        Arc::new(ByteIntervalPartialDecoder::new(
                            shard_input,
                            byte_off,
                            byte_len,
                        ));
                    let inner_pd_dyn = inner_lp_codec
                        .clone()
                        .partial_decoder(
                            interval_handle,
                            &inner_chunk_shape,
                            array.data_type(),
                            array.fill_value(),
                            options,
                        )
                        .map_err(ArrayError::CodecError)?;
                    let lp_pd = (inner_pd_dyn.as_ref() as &dyn std::any::Any)
                        .downcast_ref::<LpcodecPartialDecoder>()
                        .expect("LpcodecCodec::partial_decoder returns LpcodecPartialDecoder");
                    let patch_bytes = lp_pd
                        .partial_decode_as(&rel_in_unit, out_spec, options)
                        .map_err(ArrayError::CodecError)?;
                    copy_patch_into_subset(
                        &mut dst,
                        &dst_shape,
                        &dst_strides,
                        &patch_origin,
                        &patch_shape,
                        &patch_bytes,
                        elem_out_bytes,
                    )
                    .map_err(ArrayError::CodecError)?;
                }
            }
        }
        return Ok(dst);
    }

    // Standard unsharded `LpcodecCodec` chunk grid path:
    let Some(chunks) = array.chunks_in_array_subset(subset)? else {
        return Err(ArrayError::InvalidArraySubset(
            subset.to_array_subset(),
            array.shape().to_vec(),
        ));
    };

    for chunk_indices in chunks.indices().into_iter() {
        let chunk_subset = array.chunk_subset(&chunk_indices)?;
        let overlap = chunk_subset.overlap(subset)?;
        let rel_in_chunk: ArraySubset = overlap.relative_to(chunk_subset.start())?;
        let rel_in_dst = overlap.relative_to(&subset.start())?;
        let patch_origin: Vec<usize> = rel_in_dst.start().iter().map(|&v| v as usize).collect();
        let patch_shape: Vec<usize> = rel_in_dst.shape().iter().map(|&v| v as usize).collect();

        let pd = array.partial_decoder_opt(&chunk_indices, options)?;
        let lp_pd = (pd.as_ref() as &dyn std::any::Any)
            .downcast_ref::<LpcodecPartialDecoder>()
            .ok_or_else(|| {
                ArrayError::CodecError(CodecError::Other(
                    "expected LpcodecPartialDecoder on LpcodecCodec-backed Array".into(),
                ))
            })?;
        let patch_bytes = lp_pd
            .partial_decode_as(&rel_in_chunk, out_spec, options)
            .map_err(ArrayError::CodecError)?;

        copy_patch_into_subset(
            &mut dst,
            &dst_shape,
            &dst_strides,
            &patch_origin,
            &patch_shape,
            &patch_bytes,
            elem_out_bytes,
        )
        .map_err(ArrayError::CodecError)?;
    }

    Ok(dst)
}

/// Error returned by [`decode_chunk_subchunks_with`] and [`decode_chunk_subchunks_as_with`].
#[derive(Debug, PartialEq, Eq)]
pub enum SubchunkVisitError<E> {
    /// Failed to parse or decode the `LPCodec1` chunk or sub-chunk.
    Codec(lpcodec::LpcodecError),
    /// User visitor callback returned `Err(E)`.
    Callback(E),
}

impl<E: std::fmt::Display> std::fmt::Display for SubchunkVisitError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Codec(e) => write!(f, "lpcodec decode error: {e}"),
            Self::Callback(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for SubchunkVisitError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Codec(e) => Some(e),
            Self::Callback(e) => Some(e),
        }
    }
}

/// Stream every decoded ND sub-chunk of an `LPCodec1` chunk (in stored wire `dtype`) to visitor `f`
/// `(tile_index, origin, shape, tile_le_bytes)` using up to `num_threads` worker threads
/// (`0` = automatic `available_parallelism()`, `1` = single-threaded).
pub fn decode_chunk_subchunks_with<E, F>(
    encoded: &[u8],
    num_threads: usize,
    f: F,
) -> Result<(), SubchunkVisitError<E>>
where
    E: Send,
    F: Fn(usize, &[usize], &[usize], &[u8]) -> Result<(), E> + Sync,
{
    let dir = parse_chunk_directory(encoded, usize::MAX).map_err(SubchunkVisitError::Codec)?;
    decode_directory_subchunks_as_with(
        &dir,
        encoded,
        num_threads,
        DecodeOutputSpec::new(dir.dtype()),
        f,
    )
}

/// Stream every decoded ND sub-chunk of an `LPCodec1` chunk converted into `out_spec.out_dtype`
/// to visitor `f` `(tile_index, origin, shape, tile_le_bytes)` using up to `num_threads` threads.
pub fn decode_chunk_subchunks_as_with<E, F>(
    encoded: &[u8],
    max_elements: usize,
    num_threads: usize,
    out_spec: DecodeOutputSpec,
    f: F,
) -> Result<(), SubchunkVisitError<E>>
where
    E: Send,
    F: Fn(usize, &[usize], &[usize], &[u8]) -> Result<(), E> + Sync,
{
    let dir = parse_chunk_directory(encoded, max_elements).map_err(SubchunkVisitError::Codec)?;
    decode_directory_subchunks_as_with(&dir, encoded, num_threads, out_spec, f)
}

fn decode_directory_subchunks_as_with<E, F>(
    dir: &ChunkDirectory,
    encoded: &[u8],
    num_threads: usize,
    out_spec: DecodeOutputSpec,
    f: F,
) -> Result<(), SubchunkVisitError<E>>
where
    E: Send,
    F: Fn(usize, &[usize], &[usize], &[u8]) -> Result<(), E> + Sync,
{
    if !out_spec.is_supported_from(dir.dtype()) {
        return Err(SubchunkVisitError::Codec(
            lpcodec::LpcodecError::UnsupportedDtype,
        ));
    }
    let n_tiles = dir.sc_lens().len();
    if dir.num_elems() == 0 || n_tiles == 0 {
        return Ok(());
    }

    let eff_threads = if num_threads == 0 {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(n_tiles)
    } else {
        num_threads.min(n_tiles)
    };

    if eff_threads <= 1 {
        for tid in 0..n_tiles {
            let meta = dir.tile_meta(tid).map_err(SubchunkVisitError::Codec)?;
            let tile_slice = encoded
                .get(meta.byte_offset..meta.byte_offset + meta.byte_len)
                .ok_or(SubchunkVisitError::Codec(
                    lpcodec::LpcodecError::TruncatedInput,
                ))?;
            let tile_bytes = dir
                .decode_tile_as_le(tile_slice, tid, out_spec)
                .map_err(SubchunkVisitError::Codec)?;
            f(tid, &meta.origin, &meta.shape, &tile_bytes).map_err(SubchunkVisitError::Callback)?;
        }
        return Ok(());
    }

    let stop = std::sync::atomic::AtomicBool::new(false);
    let next_tid = std::sync::atomic::AtomicUsize::new(0);
    let first_err: std::sync::Mutex<Option<(usize, SubchunkVisitError<E>)>> =
        std::sync::Mutex::new(None);

    std::thread::scope(|s| {
        for _ in 0..eff_threads {
            let stop_ref = &stop;
            let next_ref = &next_tid;
            let err_ref = &first_err;
            let f_ref = &f;
            s.spawn(move || {
                while !stop_ref.load(std::sync::atomic::Ordering::Relaxed) {
                    let tid = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if tid >= n_tiles {
                        break;
                    }
                    let res: Result<(), SubchunkVisitError<E>> = (|| {
                        let meta = dir.tile_meta(tid).map_err(SubchunkVisitError::Codec)?;
                        let tile_slice = encoded
                            .get(meta.byte_offset..meta.byte_offset + meta.byte_len)
                            .ok_or(SubchunkVisitError::Codec(
                                lpcodec::LpcodecError::TruncatedInput,
                            ))?;
                        let tile_bytes = dir
                            .decode_tile_as_le(tile_slice, tid, out_spec)
                            .map_err(SubchunkVisitError::Codec)?;
                        f_ref(tid, &meta.origin, &meta.shape, &tile_bytes)
                            .map_err(SubchunkVisitError::Callback)
                    })();
                    if let Err(err) = res {
                        stop_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                        let mut guard = err_ref.lock().unwrap();
                        if guard.as_ref().is_none_or(|(prev_tid, _)| tid < *prev_tid) {
                            *guard = Some((tid, err));
                        }
                        break;
                    }
                }
            });
        }
    });

    if let Some((_, err)) = first_err.into_inner().unwrap() {
        return Err(err);
    }
    Ok(())
}

/// Optional broadcastable heteroscedastic map passed to [`store_subset_heteroscedastic`].
#[derive(Debug, Clone, Copy)]
pub enum HeteroMapRef<'a> {
    /// Use the array's configured `LpcodecCodec` tolerance (`Lossless`, `Absolute`, `PerAxisAbsolute`, etc.).
    CodecDefault,
    /// Broadcastable `max_error` map (`f64` little-endian bytes of shape `shape`, right-aligned
    /// broadcastable to `subset.shape()`, with zero global `8 * N` expansion).
    MaxError {
        f64_le: &'a [u8],
        shape: &'a [usize],
    },
    /// Broadcastable uncertainty `sigma` map (`Δ_i = step_over_sigma * sigma_i`, so
    /// `|err_i| <= 0.5 * step_over_sigma * sigma_i`, with zero global `8 * N` expansion).
    /// When `step_over_sigma` is `None`, inherits `step_over_sigma` from `LpcodecToleranceConfig::HeteroscedasticNoiseSigma`.
    NoiseSigma {
        f64_le: &'a [u8],
        shape: &'a [usize],
        step_over_sigma: Option<f64>,
    },
}

/// Options for [`store_subset_heteroscedastic`].
#[derive(Debug, Clone, Copy)]
pub struct HeteroWriteOptions<'a> {
    /// Heteroscedastic map (`CodecDefault`, `MaxError`, or `NoiseSigma`).
    pub map: HeteroMapRef<'a>,
    /// Optional 128-bit dataset seed; if `Some(seed)`, must match `DatasetSeeded*` in codec metadata
    /// (if `None`, inherits `DatasetSeeded*` from codec metadata automatically).
    pub dataset_seed: Option<u128>,
    /// Optional policy override when a valid finite element has `NaN`, `±Inf`, or `< 0` in `map`
    /// (`None` inherits `nan_sigma_policy` from codec metadata; `Some(p)` must match codec metadata).
    pub invalid_map_entry_policy: Option<InvalidMapEntryPolicy>,
    /// When `true` (default), chunks or inner shard slots whose elements all equal `fill_value`
    /// (including `NaN` when `fill_value` is `NaN` and `nodata` masks `NaN`) are omitted/erased (`0 B`).
    pub elide_fill_chunks: bool,
}

impl<'a> Default for HeteroWriteOptions<'a> {
    fn default() -> Self {
        Self {
            map: HeteroMapRef::CodecDefault,
            dataset_seed: None,
            invalid_map_entry_policy: None,
            elide_fill_chunks: true,
        }
    }
}

impl<'a> HeteroWriteOptions<'a> {
    /// Construct default options (`CodecDefault` tolerance, `elide_fill_chunks = true`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach a broadcastable `max_error` map (`f64` little-endian bytes + `shape`).
    /// Requires the array's `LpcodecCodec` metadata to declare `HeteroscedasticMaxError`.
    pub fn with_max_error_map(mut self, f64_le: &'a [u8], shape: &'a [usize]) -> Self {
        self.map = HeteroMapRef::MaxError { f64_le, shape };
        self
    }

    /// Attach a broadcastable `noise_sigma` map (`f64` little-endian bytes + `shape` + `step_over_sigma`).
    /// Requires the array's `LpcodecCodec` metadata to declare `HeteroscedasticNoiseSigma` with matching `step_over_sigma`.
    pub fn with_noise_sigma_map(
        mut self,
        f64_le: &'a [u8],
        shape: &'a [usize],
        step_over_sigma: f64,
    ) -> Self {
        self.map = HeteroMapRef::NoiseSigma {
            f64_le,
            shape,
            step_over_sigma: Some(step_over_sigma),
        };
        self
    }

    /// Attach a broadcastable `noise_sigma` map inheriting `step_over_sigma` directly from the array's
    /// `LpcodecToleranceConfig::HeteroscedasticNoiseSigma` metadata.
    pub fn with_noise_sigma_map_from_codec(mut self, f64_le: &'a [u8], shape: &'a [usize]) -> Self {
        self.map = HeteroMapRef::NoiseSigma {
            f64_le,
            shape,
            step_over_sigma: None,
        };
        self
    }

    /// Supply a 128-bit `dataset_seed` (must match `DatasetSeeded*` in the array's `LpcodecCodec` metadata).
    pub fn with_dataset_seed(mut self, seed: u128) -> Self {
        self.dataset_seed = Some(seed);
        self
    }

    /// Supply how `NaN` / `±Inf` / `< 0` entries at valid finite pixels in `map` are handled
    /// (must match `nan_sigma_policy` in the array's `LpcodecCodec` metadata).
    pub fn with_invalid_map_entry_policy(mut self, policy: InvalidMapEntryPolicy) -> Self {
        self.invalid_map_entry_policy = Some(policy);
        self
    }

    /// Control whether all-`fill_value` chunks (and empty inner shard slots / shards) are omitted (`0 B`).
    pub fn with_elide_fill_chunks(mut self, elide: bool) -> Self {
        self.elide_fill_chunks = elide;
        self
    }
}

struct ValidatedBroadcastMap<'a> {
    f64_le: &'a [u8],
    padded_shape: Vec<usize>,
    padded_strides: Vec<usize>,
    is_sigma: bool,
    step_over_sigma: f64,
}

fn validate_write_opts_against_codec_config(
    cfg: &LpcodecCodecConfiguration,
    write_opts: &HeteroWriteOptions<'_>,
) -> Result<(f64, InvalidMapEntryPolicy), CodecError> {
    // 1. Validate `dataset_seed` against `cfg.dither` so `zarr.json` never omits or misstates the seed.
    let cfg_seed = cfg.dither.dataset_seed_u128();
    if let Some(arg_seed) = write_opts.dataset_seed {
        match cfg_seed {
            None => {
                return Err(CodecError::Other(format!(
                    "write options passed dataset_seed={arg_seed:#x}, but array LpcodecCodec metadata declares dither={:?}; configure LpcodecDitherConfig::DatasetSeeded so zarr.json truthfully records the seed",
                    cfg.dither
                )));
            }
            Some(cs) if cs != arg_seed => {
                return Err(CodecError::Other(format!(
                    "write options dataset_seed={arg_seed:#x} conflicts with codec metadata dataset_seed={cs:#x}"
                )));
            }
            Some(_) => {}
        }
    }

    // 2. Validate heteroscedastic map, `step_over_sigma`, and `nan_sigma_policy` against `cfg.tolerance`.
    match (&write_opts.map, &cfg.tolerance) {
        (
            HeteroMapRef::NoiseSigma {
                step_over_sigma: arg_step_opt,
                ..
            },
            LpcodecToleranceConfig::HeteroscedasticNoiseSigma {
                step_over_sigma: cfg_step,
                nan_sigma_policy: cfg_pol,
                ..
            },
        ) => {
            if let Some(arg_step) = *arg_step_opt {
                if !arg_step.is_finite() || arg_step < 0.0 {
                    return Err(CodecError::Other(
                        "step_over_sigma must be finite and >= 0".into(),
                    ));
                }
                if arg_step != *cfg_step {
                    return Err(CodecError::Other(format!(
                        "write options step_over_sigma={arg_step} conflicts with codec metadata step_over_sigma={cfg_step}"
                    )));
                }
            }
            let expected_pol: InvalidMapEntryPolicy = (*cfg_pol).into();
            if let Some(arg_pol) = write_opts.invalid_map_entry_policy
                && arg_pol != expected_pol
            {
                return Err(CodecError::Other(format!(
                    "write options invalid_map_entry_policy={arg_pol:?} conflicts with codec metadata nan_sigma_policy={cfg_pol:?}"
                )));
            }
            Ok((*cfg_step, expected_pol))
        }
        (HeteroMapRef::NoiseSigma { .. }, other_tol) => Err(CodecError::Other(format!(
            "noise_sigma_map passed to array whose LpcodecCodec metadata declares tolerance={other_tol:?}; configure LpcodecToleranceConfig::HeteroscedasticNoiseSigma so zarr.json truthfully records bounded-error compression"
        ))),
        (
            HeteroMapRef::MaxError { .. },
            LpcodecToleranceConfig::HeteroscedasticMaxError {
                nan_sigma_policy: cfg_pol,
                ..
            },
        ) => {
            let expected_pol: InvalidMapEntryPolicy = (*cfg_pol).into();
            if let Some(arg_pol) = write_opts.invalid_map_entry_policy
                && arg_pol != expected_pol
            {
                return Err(CodecError::Other(format!(
                    "write options invalid_map_entry_policy={arg_pol:?} conflicts with codec metadata nan_sigma_policy={cfg_pol:?}"
                )));
            }
            Ok((1.0, expected_pol))
        }
        (HeteroMapRef::MaxError { .. }, other_tol) => Err(CodecError::Other(format!(
            "max_error_map passed to array whose LpcodecCodec metadata declares tolerance={other_tol:?}; configure LpcodecToleranceConfig::HeteroscedasticMaxError so zarr.json truthfully records bounded-error compression"
        ))),
        (
            HeteroMapRef::CodecDefault,
            LpcodecToleranceConfig::HeteroscedasticNoiseSigma { .. }
            | LpcodecToleranceConfig::HeteroscedasticMaxError { .. },
        ) => Err(CodecError::Other(format!(
            "array LpcodecCodec metadata declares {:?}, which requires passing the matching noise_sigma_map or max_error_map",
            cfg.tolerance
        ))),
        (HeteroMapRef::CodecDefault, _) => {
            if write_opts.invalid_map_entry_policy.is_some() {
                return Err(CodecError::Other(
                    "invalid_map_entry_policy requires a heteroscedastic noise_sigma_map or max_error_map".into(),
                ));
            }
            Ok((1.0, InvalidMapEntryPolicy::Error))
        }
    }
}

fn validate_subset_broadcast_map<'a>(
    map: HeteroMapRef<'a>,
    eff_step_over_sigma: f64,
    sub_shape: &[usize],
) -> Result<Option<ValidatedBroadcastMap<'a>>, CodecError> {
    let (f64_le, raw_shape, is_sigma, step_over_sigma) = match map {
        HeteroMapRef::CodecDefault => return Ok(None),
        HeteroMapRef::MaxError { f64_le, shape } => (f64_le, shape, false, 1.0),
        HeteroMapRef::NoiseSigma { f64_le, shape, .. } => {
            if !eff_step_over_sigma.is_finite() || eff_step_over_sigma < 0.0 {
                return Err(CodecError::Other(
                    "step_over_sigma must be finite and >= 0".into(),
                ));
            }
            (f64_le, shape, true, eff_step_over_sigma)
        }
    };
    let ndim = sub_shape.len();
    if raw_shape.len() > ndim {
        return Err(CodecError::Other(format!(
            "broadcast map rank {} exceeds subset dimensionality {ndim}",
            raw_shape.len()
        )));
    }
    let pad = ndim - raw_shape.len();
    let mut padded_shape = Vec::with_capacity(ndim);
    let mut map_elems: usize = 1;
    for d in 0..ndim {
        let md = if d < pad { 1usize } else { raw_shape[d - pad] };
        if md != sub_shape[d] && md != 1usize {
            return Err(CodecError::Other(format!(
                "map shape {raw_shape:?} is not broadcast-compatible with subset shape {sub_shape:?}"
            )));
        }
        padded_shape.push(md);
        map_elems = map_elems
            .checked_mul(md)
            .ok_or_else(|| CodecError::Other("broadcast map element count overflow".into()))?;
    }
    let expected_bytes = map_elems
        .checked_mul(8)
        .ok_or_else(|| CodecError::Other("broadcast map byte count overflow".into()))?;
    if f64_le.len() != expected_bytes {
        return Err(CodecError::Other(format!(
            "broadcast map byte length {} != expected {expected_bytes}",
            f64_le.len()
        )));
    }
    let padded_strides = if map_elems > 0 {
        compute_row_major_strides(&padded_shape)?
    } else {
        vec![0usize; ndim]
    };
    Ok(Some(ValidatedBroadcastMap {
        f64_le,
        padded_shape,
        padded_strides,
        is_sigma,
        step_over_sigma,
    }))
}

fn slice_broadcast_map_for_chunk<'a>(
    vmap: &'a ValidatedBroadcastMap<'a>,
    rel_origin: &[usize],
    valid_shape: &[usize],
    full_chunk_shape: &[usize],
    is_complex: bool,
) -> Result<(Cow<'a, [u8]>, Vec<usize>), CodecError> {
    let ndim = full_chunk_shape.len();
    let mut out_shape = Vec::with_capacity(ndim + usize::from(is_complex));
    let mut all_one = true;
    let mut exact_full_view = true;
    for d in 0..ndim {
        if vmap.padded_shape[d] == 1 {
            out_shape.push(1);
        } else {
            let ext = full_chunk_shape[d];
            out_shape.push(ext);
            if ext != 1 {
                all_one = false;
            }
            if rel_origin[d] != 0
                || valid_shape[d] != vmap.padded_shape[d]
                || ext != vmap.padded_shape[d]
            {
                exact_full_view = false;
            }
        }
    }
    if is_complex {
        out_shape.push(1);
    }
    if all_one {
        return Ok((Cow::Borrowed(&vmap.f64_le[..8]), out_shape));
    }
    if exact_full_view {
        return Ok((Cow::Borrowed(vmap.f64_le), out_shape));
    }
    let out_elems: usize = out_shape[..ndim].iter().try_fold(1usize, |a, &b| {
        a.checked_mul(b)
            .ok_or_else(|| CodecError::Other("chunk map element count overflow".into()))
    })?;
    let mut buf = Vec::with_capacity(out_elems * 8);
    let mut coord = vec![0usize; ndim];
    for i in 0..out_elems {
        let mut src_flat = 0usize;
        for d in 0..ndim {
            if vmap.padded_shape[d] != 1 {
                let c = rel_origin[d] + coord[d].min(valid_shape[d].saturating_sub(1));
                src_flat += c * vmap.padded_strides[d];
            }
        }
        buf.extend_from_slice(&vmap.f64_le[src_flat * 8..src_flat * 8 + 8]);
        if i + 1 < out_elems {
            for d in (0..ndim).rev() {
                coord[d] += 1;
                if coord[d] < out_shape[d] {
                    break;
                }
                coord[d] = 0;
            }
        }
    }
    Ok((Cow::Owned(buf), out_shape))
}

fn extract_chunk_from_subset_ne<'a>(
    subset_bytes: &'a [u8],
    sub_shape: &[usize],
    sub_strides: &[usize],
    rel_origin: &[usize],
    valid_shape: &[usize],
    full_chunk_shape: &[usize],
    fill_elem_ne: &[u8],
) -> Result<Cow<'a, [u8]>, CodecError> {
    let elem_bytes = fill_elem_ne.len();
    if valid_shape == full_chunk_shape
        && sub_shape == full_chunk_shape
        && rel_origin.iter().all(|&x| x == 0)
    {
        return Ok(Cow::Borrowed(subset_bytes));
    }
    let chunk_elems: usize = full_chunk_shape.iter().try_fold(1usize, |a, &b| {
        a.checked_mul(b)
            .ok_or_else(|| CodecError::Other("chunk element count overflow".into()))
    })?;
    let mut out = if valid_shape == full_chunk_shape {
        vec![0u8; chunk_elems * elem_bytes]
    } else {
        let mut v = Vec::with_capacity(chunk_elems * elem_bytes);
        for _ in 0..chunk_elems {
            v.extend_from_slice(fill_elem_ne);
        }
        v
    };
    if sub_shape.is_empty() {
        out[..elem_bytes].copy_from_slice(&subset_bytes[..elem_bytes]);
        return Ok(Cow::Owned(out));
    }
    let ndim = full_chunk_shape.len();
    let chunk_strides = compute_row_major_strides(full_chunk_shape)?;
    let valid_elems: usize = valid_shape.iter().product();
    if valid_elems == 0 {
        return Ok(Cow::Owned(out));
    }
    let row_elems = valid_shape[ndim - 1];
    let row_bytes = row_elems * elem_bytes;
    let outer_rows = valid_elems / row_elems;
    let mut coord = vec![0usize; ndim];
    for r in 0..outer_rows {
        let mut src_flat = 0usize;
        let mut dst_flat = 0usize;
        for d in 0..ndim {
            src_flat += (rel_origin[d] + coord[d]) * sub_strides[d];
            dst_flat += coord[d] * chunk_strides[d];
        }
        let src_off = src_flat * elem_bytes;
        let dst_off = dst_flat * elem_bytes;
        out[dst_off..dst_off + row_bytes]
            .copy_from_slice(&subset_bytes[src_off..src_off + row_bytes]);
        if r + 1 < outer_rows {
            for d in (0..ndim - 1).rev() {
                coord[d] += 1;
                if coord[d] < valid_shape[d] {
                    break;
                }
                coord[d] = 0;
            }
        }
    }
    Ok(Cow::Owned(out))
}

fn is_all_fill_value_le(
    le_bytes: &[u8],
    dtype: Dtype,
    is_complex: bool,
    fill_value: &FillValue,
    nodata_mode: LpcodecNodataMode,
    exact_special_bits: Option<u64>,
) -> Result<bool, CodecError> {
    let bw = dtype.byte_width();
    let comps = if is_complex { 2usize } else { 1usize };
    let fv_ne = fill_value.as_ne_bytes();
    if fv_ne.len() != comps * bw {
        return Err(CodecError::Other("fill_value byte width mismatch".into()));
    }
    let nodata = map_fill_value_to_nodata_ext(dtype, is_complex, fill_value, nodata_mode)?;
    let mut fv_le = [0u64; 2];
    let mut fv_is_nan = [false; 2];
    for c in 0..comps {
        fv_le[c] = native_bytes_to_le_u64(&fv_ne[c * bw..(c + 1) * bw]);
        fv_is_nan[c] = matches!(nodata, NodataValue::FloatNaN)
            && dtype.is_float()
            && NodataValue::FloatNaN.is_nodata_raw(dtype, fv_le[c]);
    }
    for (idx, word) in le_bytes.chunks_exact(bw).enumerate() {
        let c = idx % comps;
        let raw = match bw {
            1 => word[0] as u64,
            2 => u16::from_le_bytes([word[0], word[1]]) as u64,
            4 => u32::from_le_bytes([word[0], word[1], word[2], word[3]]) as u64,
            8 => u64::from_le_bytes([
                word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7],
            ]),
            _ => return Ok(false),
        };
        if exact_special_bits == Some(raw) {
            if raw != fv_le[c] {
                return Ok(false);
            }
        } else if fv_is_nan[c] {
            if !NodataValue::FloatNaN.is_nodata_raw(dtype, raw) {
                return Ok(false);
            }
        } else if raw != fv_le[c] {
            return Ok(false);
        }
    }
    Ok(true)
}

fn dither_override_for_seed(
    dither_cfg: &LpcodecDitherConfig,
    seed: Option<u128>,
    chunk_coords: &[u64],
) -> Result<Option<DitherMode>, CodecError> {
    if let LpcodecDitherConfig::UnknownEncoderMode(ref m) = *dither_cfg {
        return Err(CodecError::Other(format!(
            "unrecognized future LPCodec dither mode {:?} cannot be used for encoding",
            m.get("mode")
        )));
    }
    let Some(seed_val) = seed.or_else(|| dither_cfg.dataset_seed_u128()) else {
        return Ok(None);
    };
    let k = derive_chunk_key(seed_val, chunk_coords);
    let key = [
        k as u32,
        (k >> 32) as u32,
        (k >> 64) as u32,
        (k >> 96) as u32,
    ];
    Ok(Some(match *dither_cfg {
        LpcodecDitherConfig::None => DitherMode::None,
        LpcodecDitherConfig::Auto
        | LpcodecDitherConfig::Seeded { .. }
        | LpcodecDitherConfig::DatasetSeeded { .. } => DitherMode::Seeded(key),
        LpcodecDitherConfig::AutoWithRelative
        | LpcodecDitherConfig::SeededWithRelative { .. }
        | LpcodecDitherConfig::DatasetSeededWithRelative { .. } => {
            DitherMode::SeededWithRelative(key)
        }
        LpcodecDitherConfig::UnknownEncoderMode(_) => unreachable!(),
    }))
}

/// Write a chunk-aligned (or shard-aligned on `sharding_indexed` arrays) native-endian `subset_bytes`
/// region into a Zarr v3 `Array`, supporting:
/// - Broadcastable heteroscedastic `max_error` or `noise_sigma` maps (`HeteroMapRef`, zero `8 * N` expansion),
/// - Coordinate-deterministic per-chunk `Threefry-4x32-12` dithering (`dataset_seed`), and
/// - Automatic `0 B` elision of all-`fill_value`/`NaN` chunks, inner shard slots, and empty shards.
pub fn store_subset_heteroscedastic<TStorage: ?Sized + ReadableWritableStorageTraits + 'static>(
    array: &Array<TStorage>,
    subset: &dyn ArraySubsetTraits,
    subset_bytes: &[u8],
    write_opts: HeteroWriteOptions<'_>,
    codec_opts: &CodecOptions,
) -> Result<(), ArrayError> {
    if subset.dimensionality() != array.dimensionality() {
        return Err(ArrayError::InvalidArraySubset(
            subset.to_array_subset(),
            array.shape().to_vec(),
        ));
    }
    if !subset.inbounds_shape(array.shape()) {
        return Err(ArrayError::InvalidArraySubset(
            subset.to_array_subset(),
            array.shape().to_vec(),
        ));
    }

    let (dtype, is_complex) =
        zarrs_to_lpcodec_dtype_ext(array.data_type()).map_err(ArrayError::CodecError)?;
    let bw = dtype.byte_width();
    let comps = if is_complex { 2usize } else { 1usize };
    let elem_bytes = comps * bw;
    let fill_ne = array.fill_value().as_ne_bytes();
    if fill_ne.len() != elem_bytes {
        return Err(ArrayError::CodecError(CodecError::Other(
            "fill_value byte width mismatch".into(),
        )));
    }

    let sub_start = subset.start();
    let sub_shape_u64 = subset.shape();
    let sub_end = subset.end_exc();
    let ndim = sub_shape_u64.len();
    let sub_shape: Vec<usize> = sub_shape_u64
        .iter()
        .map(|&d| usize::try_from(d))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| ArrayError::CodecError(CodecError::Other("subset dim exceeds usize".into())))?;
    let sub_elems: usize = sub_shape.iter().try_fold(1usize, |a, &b| {
        a.checked_mul(b)
            .ok_or_else(|| ArrayError::CodecError(CodecError::Other("subset count overflow".into())))
    })?;
    let expected_sub_bytes = sub_elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| ArrayError::CodecError(CodecError::Other("subset byte overflow".into())))?;
    if subset_bytes.len() != expected_sub_bytes {
        return Err(ArrayError::InvalidBytesInputSize(
            subset_bytes.len(),
            expected_sub_bytes as u64,
        ));
    }

    let target_codec_cfg = extract_array_lpcodec_config(array).ok_or_else(|| {
        ArrayError::CodecError(CodecError::Other(
            "store_subset_heteroscedastic requires an Array backed exclusively by LpcodecCodec or sharding_indexed(LpcodecCodec)".into(),
        ))
    })?;
    let (eff_step_over_sigma, eff_map_policy) =
        validate_write_opts_against_codec_config(&target_codec_cfg, &write_opts)
            .map_err(ArrayError::CodecError)?;
    let validated_map =
        validate_subset_broadcast_map(write_opts.map, eff_step_over_sigma, &sub_shape)
            .map_err(ArrayError::CodecError)?;
    if sub_elems == 0 {
        return Ok(());
    }
    let sub_strides = compute_row_major_strides(&sub_shape).map_err(ArrayError::CodecError)?;

    let storage_handle = Arc::new(StorageHandle::new(array.storage()));
    let writable_storage = array
        .storage_transformers()
        .create_readable_writable_transformer(storage_handle)?;

    // Check if the array is exclusively sharded (`sharding_indexed` with inner `LpcodecCodec`).
    if array.is_exclusively_sharded() {
        let cfg = array
            .codecs()
            .array_to_bytes_codec()
            .configuration(ZarrVersion::V3, &CodecMetadataOptions::default())
            .ok_or_else(|| {
                ArrayError::CodecError(CodecError::Other(
                    "missing sharding_indexed configuration".into(),
                ))
            })?;
        let ShardingCodecConfiguration::V1(sharding_cfg) =
            ShardingCodecConfiguration::try_from_configuration(cfg)
                .map_err(|e| ArrayError::CodecError(CodecError::Other(e.to_string())))?
        else {
            return Err(ArrayError::CodecError(CodecError::Other(
                "unsupported sharding configuration version".into(),
            )));
        };
        let inner_chain = CodecChain::from_metadata(&sharding_cfg.codecs)
            .map_err(|e| ArrayError::CodecError(CodecError::Other(e.to_string())))?;
        if !inner_chain.array_to_array_codecs().is_empty()
            || !inner_chain.bytes_to_bytes_codecs().is_empty()
        {
            return Err(ArrayError::CodecError(CodecError::Other(
                "store_subset_heteroscedastic requires inner sharding codecs to be exclusively LpcodecCodec".into(),
            )));
        }
        let inner_lp = inner_chain
            .array_to_bytes_codec()
            .as_any()
            .downcast_ref::<LpcodecCodec>()
            .ok_or_else(|| {
                ArrayError::CodecError(CodecError::Other(
                    "sharding_indexed inner codec is not LpcodecCodec".into(),
                ))
            })?;

        let Some(shards) = array.chunks_in_array_subset(subset)? else {
            return Err(ArrayError::InvalidArraySubset(
                subset.to_array_subset(),
                array.shape().to_vec(),
            ));
        };
        // Verify shard-boundary alignment so partial shards are never clobbered.
        let shard_origin0 = vec![0u64; ndim];
        let shard_shape_nz = array.chunk_shape(&shard_origin0)?;
        for d in 0..ndim {
            let sd = shard_shape_nz[d].get();
            if !sub_start[d].is_multiple_of(sd)
                || (!sub_end[d].is_multiple_of(sd) && sub_end[d] != array.shape()[d])
            {
                return Err(ArrayError::CodecError(CodecError::Other(format!(
                    "store_subset_heteroscedastic requires shard-aligned subset on sharded arrays (axis {d}: range {}..{} is not aligned to shard extent {sd})",
                    sub_start[d], sub_end[d]
                ))));
            }
        }

        let inner_shape_usize: Vec<usize> = sharding_cfg
            .chunk_shape
            .iter()
            .map(|nz| usize::try_from(nz.get()).unwrap())
            .collect();
        let mut inner_grid = Vec::with_capacity(ndim);
        let mut index_shape_nz = Vec::with_capacity(ndim + 1);
        for (&sd_nz, &id_nz) in shard_shape_nz
            .iter()
            .zip(&sharding_cfg.chunk_shape)
            .take(ndim)
        {
            let sd = sd_nz.get();
            let id = id_nz.get();
            if !sd.is_multiple_of(id) {
                return Err(ArrayError::CodecError(CodecError::Other(
                    "shard extent is not a multiple of inner chunk extent".into(),
                )));
            }
            let gd = sd / id;
            inner_grid.push(gd as usize);
            index_shape_nz.push(NonZeroU64::new(gd).unwrap());
        }
        index_shape_nz.push(NonZeroU64::new(2).unwrap());
        let num_inner: usize = inner_grid.iter().product();
        let index_chain = CodecChain::from_metadata(&sharding_cfg.index_codecs)
            .map_err(|e| ArrayError::CodecError(CodecError::Other(e.to_string())))?;
        let idx_prefix_bytes: u64 = if sharding_cfg.index_location == ShardingIndexLocation::Start {
            match index_chain
                .encoded_representation(
                    &index_shape_nz,
                    &data_type::uint64(),
                    &FillValue::from(u64::MAX),
                )
                .map_err(ArrayError::CodecError)?
            {
                BytesRepresentation::FixedSize(sz) => sz,
                _ => {
                    return Err(ArrayError::CodecError(CodecError::Other(
                        "sharding_indexed index_codecs must produce FixedSize representation".into(),
                    )));
                }
            }
        } else {
            0
        };

        for shard_indices in shards.indices().into_iter() {
            let shard_sub = array.chunk_subset(&shard_indices)?;
            let shard_start = shard_sub.start();
            let mut payload = Vec::<u8>::new();
            let mut index_pairs = vec![u64::MAX; num_inner * 2];
            let mut any_present = false;
            let mut local_ic = vec![0usize; ndim];

            for slot in 0..num_inner {
                let mut ic_global_coords = Vec::with_capacity(ndim);
                let mut ic_start = Vec::with_capacity(ndim);
                let mut in_array = true;
                for d in 0..ndim {
                    let gc = shard_indices[d] * (inner_grid[d] as u64) + (local_ic[d] as u64);
                    ic_global_coords.push(gc);
                    let st = shard_start[d] + (local_ic[d] * inner_shape_usize[d]) as u64;
                    if st >= array.shape()[d] {
                        in_array = false;
                    }
                    ic_start.push(st);
                }

                if in_array || !write_opts.elide_fill_chunks {
                    let (rel_origin, valid_shape): (Vec<usize>, Vec<usize>) = if in_array {
                        let mut ro = Vec::with_capacity(ndim);
                        let mut vs = Vec::with_capacity(ndim);
                        for d in 0..ndim {
                            ro.push((ic_start[d] - sub_start[d]) as usize);
                            let avail = (sub_end[d] - ic_start[d]) as usize;
                            vs.push(avail.min(inner_shape_usize[d]));
                        }
                        (ro, vs)
                    } else {
                        (vec![0usize; ndim], vec![0usize; ndim])
                    };

                    let chunk_ne = extract_chunk_from_subset_ne(
                        subset_bytes,
                        &sub_shape,
                        &sub_strides,
                        &rel_origin,
                        &valid_shape,
                        &inner_shape_usize,
                        fill_ne,
                    )
                    .map_err(ArrayError::CodecError)?;
                    let chunk_le = ne_to_le_cow(chunk_ne, bw);

                    let elide = write_opts.elide_fill_chunks
                        && is_all_fill_value_le(
                            &chunk_le,
                            dtype,
                            is_complex,
                            array.fill_value(),
                            inner_lp.config.nodata_mode,
                            inner_lp.config.exact_special_bits,
                        )
                        .map_err(ArrayError::CodecError)?;

                    if !elide {
                        let dither_ov = dither_override_for_seed(
                            &inner_lp.config.dither,
                            write_opts.dataset_seed,
                            &ic_global_coords,
                        )
                        .map_err(ArrayError::CodecError)?;
                        let sliced_map = match validated_map {
                            Some(ref vm) => Some(
                                slice_broadcast_map_for_chunk(
                                    vm,
                                    &rel_origin,
                                    &valid_shape,
                                    &inner_shape_usize,
                                    is_complex,
                                )
                                .map_err(ArrayError::CodecError)?,
                            ),
                            None => None,
                        };
                        let hetero_ov = match (&validated_map, &sliced_map) {
                            (Some(vm), Some((m_bytes, m_shape))) => Some((
                                m_bytes.as_ref(),
                                m_shape.as_slice(),
                                vm.is_sigma,
                                vm.step_over_sigma,
                                eff_map_policy,
                            )),
                            _ => None,
                        };
                        let enc = inner_lp
                            .encode_chunk_le(
                                &chunk_le,
                                dtype,
                                is_complex,
                                &inner_shape_usize,
                                array.fill_value(),
                                dither_ov,
                                hetero_ov,
                                codec_opts.concurrent_target(),
                            )
                            .map_err(ArrayError::CodecError)?;
                        let off = idx_prefix_bytes + (payload.len() as u64);
                        let len = enc.len() as u64;
                        index_pairs[slot * 2] = off;
                        index_pairs[slot * 2 + 1] = len;
                        payload.extend_from_slice(&enc);
                        any_present = true;
                    }
                }

                if slot + 1 < num_inner {
                    for d in (0..ndim).rev() {
                        local_ic[d] += 1;
                        if local_ic[d] < inner_grid[d] {
                            break;
                        }
                        local_ic[d] = 0;
                    }
                }
            }

            let shard_key = array.chunk_key(&shard_indices);
            if !any_present && write_opts.elide_fill_chunks {
                writable_storage.erase(&shard_key)?;
            } else {
                let mut idx_ne_bytes = Vec::with_capacity(index_pairs.len() * 8);
                for &v in &index_pairs {
                    idx_ne_bytes.extend_from_slice(&v.to_ne_bytes());
                }
                let idx_encoded = index_chain
                    .encode(
                        ArrayBytes::from(idx_ne_bytes),
                        &index_shape_nz,
                        &data_type::uint64(),
                        &FillValue::from(u64::MAX),
                        codec_opts,
                    )
                    .map_err(ArrayError::CodecError)?;
                let mut shard_bytes = Vec::with_capacity(payload.len() + idx_encoded.len());
                if sharding_cfg.index_location == ShardingIndexLocation::Start {
                    shard_bytes.extend_from_slice(&idx_encoded);
                    shard_bytes.extend_from_slice(&payload);
                } else {
                    shard_bytes.extend_from_slice(&payload);
                    shard_bytes.extend_from_slice(&idx_encoded);
                }
                writable_storage.set(&shard_key, Bytes::from(shard_bytes))?;
            }
        }
        return Ok(());
    }

    // Standard unsharded `LpcodecCodec` array:
    if !array.codecs().array_to_array_codecs().is_empty()
        || !array.codecs().bytes_to_bytes_codecs().is_empty()
    {
        return Err(ArrayError::CodecError(CodecError::Other(
            "store_subset_heteroscedastic requires an Array backed exclusively by LpcodecCodec or sharding_indexed(LpcodecCodec)".into(),
        )));
    }
    let lp_codec = array
        .codecs()
        .array_to_bytes_codec()
        .as_any()
        .downcast_ref::<LpcodecCodec>()
        .cloned()
        .ok_or_else(|| {
            ArrayError::CodecError(CodecError::Other(
                "array_to_bytes codec is not LpcodecCodec".into(),
            ))
        })?;

    let chunk_origin0 = vec![0u64; ndim];
    let chunk_shape_nz = array.chunk_shape(&chunk_origin0)?;
    for d in 0..ndim {
        let cd = chunk_shape_nz[d].get();
        if !sub_start[d].is_multiple_of(cd)
            || (!sub_end[d].is_multiple_of(cd) && sub_end[d] != array.shape()[d])
        {
            return Err(ArrayError::CodecError(CodecError::Other(format!(
                "store_subset_heteroscedastic requires chunk-aligned subset (axis {d}: range {}..{} is not aligned to chunk extent {cd})",
                sub_start[d], sub_end[d]
            ))));
        }
    }

    let Some(chunks) = array.chunks_in_array_subset(subset)? else {
        return Err(ArrayError::InvalidArraySubset(
            subset.to_array_subset(),
            array.shape().to_vec(),
        ));
    };

    for chunk_indices in chunks.indices().into_iter() {
        let chunk_sub = array.chunk_subset(&chunk_indices)?;
        let c_shape_nz = array.chunk_shape(&chunk_indices)?;
        let full_chunk_shape: Vec<usize> = c_shape_nz
            .iter()
            .map(|nz| usize::try_from(nz.get()).unwrap())
            .collect();
        let overlap = chunk_sub.overlap(subset)?;
        let rel_in_sub = overlap.relative_to(&sub_start)?;
        let rel_origin: Vec<usize> = rel_in_sub.start().iter().map(|&v| v as usize).collect();
        let valid_shape: Vec<usize> = rel_in_sub.shape().iter().map(|&v| v as usize).collect();

        let chunk_ne = extract_chunk_from_subset_ne(
            subset_bytes,
            &sub_shape,
            &sub_strides,
            &rel_origin,
            &valid_shape,
            &full_chunk_shape,
            fill_ne,
        )
        .map_err(ArrayError::CodecError)?;
        let chunk_le = ne_to_le_cow(chunk_ne, bw);

        let chunk_key = array.chunk_key(&chunk_indices);
        let elide = write_opts.elide_fill_chunks
            && is_all_fill_value_le(
                &chunk_le,
                dtype,
                is_complex,
                array.fill_value(),
                lp_codec.config.nodata_mode,
                lp_codec.config.exact_special_bits,
            )
            .map_err(ArrayError::CodecError)?;
        if elide {
            writable_storage.erase(&chunk_key)?;
            continue;
        }

        let dither_ov = dither_override_for_seed(
            &lp_codec.config.dither,
            write_opts.dataset_seed,
            &chunk_indices,
        )
        .map_err(ArrayError::CodecError)?;
        let sliced_map = match validated_map {
            Some(ref vm) => Some(
                slice_broadcast_map_for_chunk(
                    vm,
                    &rel_origin,
                    &valid_shape,
                    &full_chunk_shape,
                    is_complex,
                )
                .map_err(ArrayError::CodecError)?,
            ),
            None => None,
        };
        let hetero_ov = match (&validated_map, &sliced_map) {
            (Some(vm), Some((m_bytes, m_shape))) => Some((
                m_bytes.as_ref(),
                m_shape.as_slice(),
                vm.is_sigma,
                vm.step_over_sigma,
                eff_map_policy,
            )),
            _ => None,
        };

        let encoded = lp_codec
            .encode_chunk_le(
                &chunk_le,
                dtype,
                is_complex,
                &full_chunk_shape,
                array.fill_value(),
                dither_ov,
                hetero_ov,
                codec_opts.concurrent_target(),
            )
            .map_err(ArrayError::CodecError)?;
        writable_storage.set(&chunk_key, Bytes::from(encoded))?;
    }

    Ok(())
}


