pub mod bitstream;
pub mod dtype;
pub mod entropy_eval;
pub mod error;
pub mod float_map;
pub mod mask;
pub mod nd;
pub mod ols;
pub mod order;
pub mod predictor;
pub mod subexp;

pub use dtype::{Dtype, NodataValue};
pub use error::LpcodecError;
pub use float_map::FloatMode;
pub use mask::MaskCoding;
pub use entropy_eval::{
    EntropyTotals, PARTITION_BLOCK_SIZES, PairTotals, PartitionTotals, evaluate_pair_group,
};
pub use nd::{
    BitBreakdown, ChannelMode, DecodedArray, DeltaPolicy, EncodeConfig, EncodeStats, KalmanMaMode,
    MAGIC, SubchunkPolicy, compute_subchunk_shape, compute_subchunk_shape_corr_aware, decode_array,
    encode_array, evaluate_entropy_coders, evaluate_pair_coders, evaluate_partition_coders,
};
pub use order::{DimPlan, OrderStrategy};
pub use predictor::{ShadowMode, StartupMode, stepdown_ar2_for_mode, stepdown_ar2_to_ar1};
