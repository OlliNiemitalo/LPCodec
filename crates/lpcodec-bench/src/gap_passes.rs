//! Factorial study of predictor gap propagation across 1st-order differenced (`DeltaAr2State`,
//! Pass 0 / anchor faces) vs. non-differenced (`Ar2State`, Passes p >= 1) dimensions.
//!
//! Evaluates all 7 `ShadowMode` variants in `lpcodec-lab` (with `LPCodec1`-matched settings:
//! `Q4`, `k_min = 0`, `AdaptiveSignMagFast`, `enable_rice = true`, `mag_corr_probe = true`):
//!   1. `ZeroReset`              — both `DeltaAr2State` and `Ar2State` reset lags to 0 (`LPCodec1`)
//!   2. `DeltaOnlyFreeRun`       — `DeltaAr2State` free-runs; `Ar2State` resets to 0
//!   3. `ResidualOnlyFreeRun`    — `DeltaAr2State` resets; `Ar2State` free-runs (`predict_ar2_trunc`)
//!   4. `ResidualOnlyKalman`     — `DeltaAr2State` resets; `Ar2State` free-runs + Kalman back-smoothing
//!   5. `ResidualOnlyHoldReentry`— zero free-run & zero divisions; `Ar2State` sets `x2 <- sample` on
//!                                 re-entry when `c1 > 0 && c2 < 0`
//!   6. `FreeRunDamped`          — both `DeltaAr2State` and `Ar2State` free-run
//!   7. `FreeRunKalman`          — both free-run + `Ar2State` Kalman back-smoothing
//!
//! Runs across:
//!   - Part A: All real development datasets with `nodata > 0%` (measuring gap-length statistics
//!     along secondary axes, exact sub-chunk bits, compressed bytes, and decode MB/s).
//!   - Part B: Controlled random speckled-dropout sweeps (`5%`, `15%`, `30%` isolated missing
//!     voxels, where `70%-95%` of gaps have length 1-2) on 6 multi-dimensional datasets.
//!
//! Saves structured JSON to `docs/experiments/gap_propagation_passes.json`.

use crate::LoadedDataset;
use lpcodec_lab::{
    Dtype, EncodeConfig, FloatMode, NodataValue, ShadowMode, decode_array, encode_array,
};
use serde::Serialize;
use std::fs;
use std::path::Path;
use std::time::Instant;

const MODES: [(ShadowMode, &str); 8] = [
    (ShadowMode::ZeroReset, "zero_reset"),
    (ShadowMode::DeltaOnlyFreeRun, "delta_only_freerun"),
    (ShadowMode::ResidualOnlyFreeRun, "residual_only_freerun"),
    (ShadowMode::ResidualOnlyKalman, "residual_only_kalman"),
    (ShadowMode::ResidualOnlyHoldReentry, "residual_only_hold_reentry"),
    (ShadowMode::FreeRunDamped, "both_freerun_damped"),
    (ShadowMode::FreeRunKalman, "both_freerun_kalman"),
    (ShadowMode::ShortGapKalman, "short_gap_le2_kalman"),
];

#[derive(Debug, Clone, Serialize)]
struct ModeMetrics {
    mode: String,
    encoded_bytes: usize,
    subchunk_bits: usize,
    residual_bits: usize,
    ratio: f64,
    delta_bits_vs_zero_reset: i64,
    delta_pct_vs_zero_reset: f64,
    dec_mb_s: f64,
}

#[derive(Debug, Clone, Serialize)]
struct GapStats {
    nodata_pct: f64,
    chosen_perm: Vec<usize>,
    secondary_axes_total_gaps: usize,
    secondary_axes_gaps_len_1_2_pct: f64,
    secondary_axes_mean_gap_len: f64,
}

#[derive(Debug, Clone, Serialize)]
struct DatasetGapResult {
    name: String,
    ndim: usize,
    shape: Vec<usize>,
    dtype: String,
    raw_bytes: usize,
    gap_stats: GapStats,
    modes: Vec<ModeMetrics>,
}

#[derive(Debug, Clone, Serialize)]
struct SpeckleCaseResult {
    dataset: String,
    dropout_pct: f64,
    effective_nodata_pct: f64,
    secondary_axes_gaps_len_1_2_pct: f64,
    modes: Vec<ModeMetrics>,
}

#[derive(Debug, Serialize)]
struct GapPassesReport {
    real_nodata_datasets: Vec<DatasetGapResult>,
    real_nd_aggregate_bytes: Vec<(String, usize, f64)>,
    speckled_dropout_sweep: Vec<SpeckleCaseResult>,
}

fn prod_matched_config(nodata: NodataValue, shadow_mode: ShadowMode) -> EncodeConfig {
    EncodeConfig {
        nodata,
        shadow_mode,
        float_mode: FloatMode::AdaptiveSignMagFast,
        enable_rice: true,
        mag_corr_probe: true,
        ..EncodeConfig::default()
    }
}

fn raw_elem_u64(data: &[u8], bw: usize, idx: usize) -> u64 {
    let off = idx * bw;
    let mut buf = [0u8; 8];
    buf[..bw].copy_from_slice(&data[off..off + bw]);
    u64::from_le_bytes(buf)
}

fn is_nodata_elem(dtype: Dtype, nodata: NodataValue, raw_u64: u64) -> bool {
    nodata.is_nodata_raw(dtype, raw_u64)
}

/// Measure interior `nodata` gap lengths (`valid -> nodata^G -> valid`) along all secondary axes
/// (`chosen_perm[1..]`), which are the exact axes processed by non-differenced `Ar2State`.
fn compute_secondary_gap_stats(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    perm: &[usize],
) -> GapStats {
    let bw = dtype.byte_width();
    let n = data.len() / bw;
    let mut valid = vec![true; n];
    let mut nd_cnt = 0usize;
    for (i, slot) in valid.iter_mut().enumerate() {
        let is_nd = is_nodata_elem(dtype, nodata, raw_elem_u64(data, bw, i));
        *slot = !is_nd;
        if is_nd {
            nd_cnt += 1;
        }
    }
    let nodata_pct = if n == 0 {
        0.0
    } else {
        100.0 * (nd_cnt as f64) / (n as f64)
    };

    let ndim = shape.len();
    let mut strides = vec![1usize; ndim];
    for d in (0..ndim.saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * shape[d + 1];
    }

    let mut total_gaps = 0usize;
    let mut short_1_2 = 0usize;
    let mut total_gap_elems = 0usize;

    for &ax in perm.iter().skip(1) {
        let len_ax = shape[ax];
        if len_ax < 3 {
            continue;
        }
        let st_ax = strides[ax];
        let outer = n / (len_ax * st_ax);
        for o in 0..outer {
            let base_o = o * len_ax * st_ax;
            for r in 0..st_ax {
                let base = base_o + r;
                let mut seen_valid = false;
                let mut cur_gap = 0usize;
                for t in 0..len_ax {
                    if valid[base + t * st_ax] {
                        if seen_valid && cur_gap > 0 {
                            total_gaps += 1;
                            total_gap_elems += cur_gap;
                            if cur_gap <= 2 {
                                short_1_2 += 1;
                            }
                        }
                        seen_valid = true;
                        cur_gap = 0;
                    } else if seen_valid {
                        cur_gap += 1;
                    }
                }
            }
        }
    }

    GapStats {
        nodata_pct: (nodata_pct * 100.0).round() / 100.0,
        chosen_perm: perm.to_vec(),
        secondary_axes_total_gaps: total_gaps,
        secondary_axes_gaps_len_1_2_pct: if total_gaps == 0 {
            0.0
        } else {
            (1000.0 * (short_1_2 as f64) / (total_gaps as f64)).round() / 10.0
        },
        secondary_axes_mean_gap_len: if total_gaps == 0 {
            0.0
        } else {
            (100.0 * (total_gap_elems as f64) / (total_gaps as f64)).round() / 100.0
        },
    }
}

fn eval_seven_modes(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
) -> (Vec<ModeMetrics>, Vec<usize>) {
    let raw_len = data.len();
    let num_elems = raw_len / dtype.byte_width();
    let mut raw_res = Vec::with_capacity(MODES.len());
    let mut chosen_perm = Vec::new();
    let mut base_sc_bits: usize = 0;

    for (idx, &(sm, name)) in MODES.iter().enumerate() {
        let cfg = prod_matched_config(nodata, sm);
        let (enc, stats) = encode_array(data, dtype, shape, &cfg).expect("encode_array");
        let t0 = Instant::now();
        let dec = decode_array(&enc, num_elems).expect("decode_array");
        let mut dec_s = t0.elapsed().as_secs_f64();
        assert_eq!(dec.data, data, "bit-exact mismatch in {name}");
        if dec_s < 0.03 {
            let t1 = Instant::now();
            for _ in 0..2 {
                let d2 = decode_array(&enc, num_elems).expect("decode_array");
                std::hint::black_box(d2.data.len());
            }
            dec_s = dec_s.min(t1.elapsed().as_secs_f64() / 2.0);
        }
        let sc_bits = stats.bits.total_bits() - stats.bits.chunk_hdr_bits;
        if idx == 0 {
            chosen_perm = stats.chosen_plan.perm.clone();
            base_sc_bits = sc_bits;
        }
        let d_bits = (sc_bits as i64) - (base_sc_bits as i64);
        let d_pct = if base_sc_bits == 0 {
            0.0
        } else {
            100.0 * (d_bits as f64) / (base_sc_bits as f64)
        };
        raw_res.push(ModeMetrics {
            mode: name.to_string(),
            encoded_bytes: enc.len(),
            subchunk_bits: sc_bits,
            residual_bits: stats.bits.residual_bits,
            ratio: ((raw_len as f64 / enc.len() as f64) * 10000.0).round() / 10000.0,
            delta_bits_vs_zero_reset: d_bits,
            delta_pct_vs_zero_reset: (d_pct * 1000.0).round() / 1000.0,
            dec_mb_s: (((raw_len as f64 / 1e6) / dec_s) * 10.0).round() / 10.0,
        });
    }
    (raw_res, chosen_perm)
}

fn inject_speckle_dropout(
    data: &[u8],
    dtype: Dtype,
    existing_nodata: NodataValue,
    drop_frac: f64,
    seed: u64,
) -> (Vec<u8>, NodataValue) {
    let bw = dtype.byte_width();
    let n = data.len() / bw;
    let (nodata, sentinel_u64) = match existing_nodata {
        NodataValue::FloatNaN => (
            NodataValue::FloatNaN,
            match dtype {
                Dtype::F32 => 0x7FC0_0000,
                Dtype::F64 => 0x7FF8_0000_0000_0000,
                _ => unreachable!(),
            },
        ),
        NodataValue::Bits(b) => (NodataValue::Bits(b), b),
        NodataValue::None => {
            if dtype.is_float() {
                (
                    NodataValue::FloatNaN,
                    match dtype {
                        Dtype::F32 => 0x7FC0_0000,
                        Dtype::F64 => 0x7FF8_0000_0000_0000,
                        _ => unreachable!(),
                    },
                )
            } else {
                let w = dtype.bit_width();
                let s = if dtype.is_unsigned_int() {
                    if w == 64 { u64::MAX } else { (1u64 << w) - 1 }
                } else {
                    1u64 << (w - 1)
                };
                (NodataValue::Bits(s), s)
            }
        }
    };

    let thresh = (drop_frac * (u32::MAX as f64)) as u64;
    let mut out = data.to_vec();
    let sentinel_bytes = sentinel_u64.to_le_bytes();
    let mut x = seed;
    for i in 0..n {
        // SplitMix64 deterministic PRNG
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        if (z & 0xFFFF_FFFF) < thresh {
            out[i * bw..(i + 1) * bw].copy_from_slice(&sentinel_bytes[..bw]);
        }
    }
    (out, nodata)
}

pub(crate) fn run_gap_passes_study(datasets: &[LoadedDataset]) {
    let nd_datasets: Vec<&LoadedDataset> = datasets
        .iter()
        .filter(|d| !matches!(d.nodata, NodataValue::None) && d.meta.nodata_fraction > 0.0)
        .collect();

    println!(
        "\n=== PART A: PASS-DECOUPLED GAP PROPAGATION ON {} REAL NODATA DATASETS ===",
        nd_datasets.len()
    );
    println!(
        "{:30} {:>5} {:>6} {:>6} | {:>8} | {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
        "Dataset",
        "ND%",
        "G1-2%",
        "MeanG",
        "ZeroRst",
        "DelOnly",
        "ResFree",
        "ResKalm",
        "ResHold",
        "BothDmp",
        "BothKlm",
        "Gap<=2K"
    );
    println!("{}", "-".repeat(126));

    let mut real_results = Vec::new();
    let mut agg_raw_nd = 0usize;
    let mut agg_sc_bits = vec![0usize; MODES.len()];
    let mut agg_bytes = vec![0usize; MODES.len()];

    for ds in &nd_datasets {
        let (modes, perm) = eval_seven_modes(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, ds.nodata);
        let gs = compute_secondary_gap_stats(
            &ds.arr.data,
            ds.arr.dtype,
            &ds.arr.shape,
            ds.nodata,
            &perm,
        );
        if ds.arr.shape.len() >= 2 {
            agg_raw_nd += ds.arr.data.len();
            for (k, m) in modes.iter().enumerate() {
                agg_sc_bits[k] += m.subchunk_bits;
                agg_bytes[k] += m.encoded_bytes;
            }
        }
        println!(
            "{:30} {:>4.1}% {:>5.1}% {:>6.1} | {:>7.3}x | {:>+6.2}% {:>+6.2}% {:>+6.2}% {:>+6.2}% {:>+6.2}% {:>+6.2}% {:>+6.2}%",
            ds.meta.name,
            gs.nodata_pct,
            gs.secondary_axes_gaps_len_1_2_pct,
            gs.secondary_axes_mean_gap_len,
            modes[0].ratio,
            modes[1].delta_pct_vs_zero_reset,
            modes[2].delta_pct_vs_zero_reset,
            modes[3].delta_pct_vs_zero_reset,
            modes[4].delta_pct_vs_zero_reset,
            modes[5].delta_pct_vs_zero_reset,
            modes[6].delta_pct_vs_zero_reset,
            modes[7].delta_pct_vs_zero_reset,
        );
        real_results.push(DatasetGapResult {
            name: ds.meta.name.clone(),
            ndim: ds.arr.shape.len(),
            shape: ds.arr.shape.clone(),
            dtype: ds.arr.dtype.name().to_string(),
            raw_bytes: ds.arr.data.len(),
            gap_stats: gs,
            modes,
        });
    }

    let mut agg_summary = Vec::new();
    if agg_raw_nd > 0 {
        println!("{}", "-".repeat(118));
        print!(
            "{:30} {:>5} {:>6} {:>6} | {:>7.3}x |",
            "AGGREGATE (>=2D nodata arrays)",
            "",
            "",
            "",
            (agg_raw_nd as f64) / (agg_bytes[0] as f64)
        );
        for k in 0..MODES.len() {
            let dpct =
                100.0 * ((agg_sc_bits[k] as f64) - (agg_sc_bits[0] as f64)) / (agg_sc_bits[0] as f64);
            if k >= 1 {
                print!(" {:>+6.3}%", dpct);
            }
            agg_summary.push((
                MODES[k].1.to_string(),
                agg_bytes[k],
                (dpct * 1000.0).round() / 1000.0,
            ));
        }
        println!();
    }

    // Part B: Controlled random speckled-dropout sweep (`5%`, `15%`, `30%` isolated missing pixels)
    let speckle_targets = [
        "cmip6_ocean_thetao_4d",
        "cmip6_ocean_thetao_bitround_4d",
        "aviris_cuprite_3d",
        "openneuro_fmri_bold_4d",
        "goes18_abi_radm_4d",
        "tropomi_co_ak_3d",
    ];
    println!(
        "\n=== PART B: CONTROLLED SPECKLED-DROPOUT SWEEP (5%, 15%, 30% isolated random gaps) ==="
    );
    println!(
        "{:30} {:>5} {:>6} | {:>8} | {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
        "Dataset",
        "Drop%",
        "G1-2%",
        "ZeroRst",
        "DelOnly",
        "ResFree",
        "ResKalm",
        "ResHold",
        "BothDmp",
        "BothKlm",
        "Gap<=2K"
    );
    println!("{}", "-".repeat(119));

    let mut speckle_results = Vec::new();
    for &tname in &speckle_targets {
        let Some(ds) = datasets.iter().find(|d| d.meta.name == tname) else {
            continue;
        };
        for &(drop_frac, seed_off) in &[(0.05, 1u64), (0.15, 2u64), (0.30, 3u64)] {
            let (sp_data, sp_nodata) = inject_speckle_dropout(
                &ds.arr.data,
                ds.arr.dtype,
                ds.nodata,
                drop_frac,
                0x2026_1210 ^ seed_off,
            );
            let (modes, perm) =
                eval_seven_modes(&sp_data, ds.arr.dtype, &ds.arr.shape, sp_nodata);
            let gs = compute_secondary_gap_stats(
                &sp_data,
                ds.arr.dtype,
                &ds.arr.shape,
                sp_nodata,
                &perm,
            );
            println!(
                "{:30} {:>4.0}% {:>5.1}% | {:>7.3}x | {:>+6.2}% {:>+6.2}% {:>+6.2}% {:>+6.2}% {:>+6.2}% {:>+6.2}% {:>+6.2}%",
                ds.meta.name,
                drop_frac * 100.0,
                gs.secondary_axes_gaps_len_1_2_pct,
                modes[0].ratio,
                modes[1].delta_pct_vs_zero_reset,
                modes[2].delta_pct_vs_zero_reset,
                modes[3].delta_pct_vs_zero_reset,
                modes[4].delta_pct_vs_zero_reset,
                modes[5].delta_pct_vs_zero_reset,
                modes[6].delta_pct_vs_zero_reset,
                modes[7].delta_pct_vs_zero_reset,
            );
            speckle_results.push(SpeckleCaseResult {
                dataset: ds.meta.name.clone(),
                dropout_pct: drop_frac * 100.0,
                effective_nodata_pct: gs.nodata_pct,
                secondary_axes_gaps_len_1_2_pct: gs.secondary_axes_gaps_len_1_2_pct,
                modes,
            });
        }
    }

    let out_path = Path::new("docs/experiments/gap_propagation_passes.json");
    if let Some(parent) = out_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let report = GapPassesReport {
        real_nodata_datasets: real_results,
        real_nd_aggregate_bytes: agg_summary,
        speckled_dropout_sweep: speckle_results,
    };
    let json = serde_json::to_string_pretty(&report).expect("serialize gap_propagation_passes");
    fs::write(out_path, format!("{json}\n")).expect("write gap_propagation_passes.json");
    println!("\nSaved {}", out_path.display());
}
