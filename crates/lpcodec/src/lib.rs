#[cfg(verus_only)]
#[allow(unused_imports)]
use vstd::prelude::*;

pub mod bitstream;
pub mod decoder;
pub mod dtype;
pub mod error;
pub mod float_map;
pub mod mask;
pub mod nd;
pub mod ols;
pub mod order;
pub mod predictor;
pub mod quant;
pub mod subexp;

pub use decoder::{
    ChunkDirectory, DecodedArray, MAGIC, decode_array, decode_one_subchunk, parse_chunk_directory,
    parse_chunk_directory_prefix,
};
pub use dtype::{Dtype, NodataValue};
pub use error::LpcodecError;
pub use nd::{
    Effort, EncodeConfig, EncodeStats, compute_subchunk_shape, compute_subchunk_shape_corr_aware,
    encode_array,
};
pub use order::{DimPlan, OrderStrategy};
pub use quant::{
    Tolerance, bitround_buffer, bitround_raw, uniform_dequantize_from_i64, uniform_quantize_to_i64,
};
