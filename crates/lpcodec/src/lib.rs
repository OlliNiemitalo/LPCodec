#![cfg_attr(not(verus_only), allow(unused_variables, unused_imports, unused_assignments))]

#[cfg(verus_only)]
#[allow(unused_imports)]
use vstd::prelude::*;

pub mod bitstream;
pub mod cascade_exec;
pub mod cascade_proofs;
pub mod decoder;
pub mod dtype;
pub mod error;
pub mod float_map;
pub mod framing_proof;
pub mod layer_entropy;
pub mod lp_decode;
pub mod lp_encode;
pub mod mask;
pub mod nd;
pub mod ols;
pub mod order;
pub mod predictor;
pub mod quant;
pub mod subexp;
pub mod tile_proof;

pub use decoder::{
    ChunkDirectory, DecodedArray, MAGIC, decode_array, decode_one_subchunk, parse_chunk_directory,
    parse_chunk_directory_prefix,
};
#[cfg(verus_only)]
pub use decoder::spec_decode_array;
pub use dtype::{Dtype, NodataValue};
pub use error::LpcodecError;
pub use nd::{
    Effort, EncodeConfig, EncodeStats, compute_subchunk_shape, compute_subchunk_shape_corr_aware,
    encode_array, encode_then_decode_lossless_verified,
};
#[cfg(verus_only)]
pub use nd::lemma_encode_decode_lossless_roundtrip;
pub use order::{DimPlan, OrderStrategy};
pub use quant::{
    Tolerance, bitround_buffer, bitround_raw, uniform_dequantize_from_i64, uniform_quantize_to_i64,
};
