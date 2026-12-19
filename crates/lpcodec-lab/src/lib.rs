pub mod bitstream;
pub mod dither;
pub mod dtype;
pub mod entropy_eval;
pub mod error;
pub mod float_map;
pub mod lossy_subchunk;
pub mod mask;
pub mod nd;
pub mod ols;
pub mod order;
pub mod predictor;
pub mod pretransform;
pub mod quant;
pub mod subexp;

pub use dither::{
    DitherMode, PipeEntropyAudit, derive_chunk_key, fill_subchunk_global_r64, threefry4x32_12,
    with_pipe_entropy_audit,
};
pub use dtype::{
    Dtype, NodataValue, f64_to_raw_float_rne, int_raw_to_signed, int_signed_to_raw,
    pack_int_elements, pack_raw_elements, raw_elem_cmp, raw_float_is_finite, raw_float_is_nan,
    raw_float_to_f64, raw_float_total_order_key, read_raw_element, read_raw_element_checked,
    unpack_int_elements, unpack_raw_elements, write_raw_element,
};
pub use error::LpcodecError;
pub use float_map::FloatMode;
pub use mask::MaskCoding;
pub use entropy_eval::{
    EntropyTotals, PARTITION_BLOCK_SIZES, PairTotals, PartitionTotals, evaluate_pair_group,
};
pub use nd::{
    BitBreakdown, ChannelMode, DecodedArray, DeltaPolicy, Effort, EncodeConfig, EncodeStats,
    KalmanMaMode, MAGIC, SubchunkPolicy, compute_subchunk_shape, compute_subchunk_shape_corr_aware,
    decode_array, decode_array_with_threads, decode_subchunks_box, encode_array,
    encode_array_max_error_map_with_policy, encode_array_noise_sigma_map_with_policy,
    evaluate_entropy_coders, evaluate_pair_coders, evaluate_partition_coders,
    inspect_chunk_dither_key, inspect_chunk_valid_range, reencode_preserving_dither,
};
pub use order::{DimPlan, OrderStrategy};
pub use predictor::{ShadowMode, StartupMode, stepdown_ar2_for_mode, stepdown_ar2_to_ar1};
pub use quant::{InvalidMapEntryPolicy, ResolvedValidRange, Tolerance, ValidRange};
