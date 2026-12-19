//! Systematic `LPCodecD` predictor-startup, division-free LUT / reduced-precision table,
//! short-axis AR(1), multi-axis 0-lag warmup-margin `k`, adaptive `ShortGapKalman`, and
//! low-cardinality palette study across the development corpus (`tmp/sample_data`).
//!
//! Run via:
//!   cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode lp2
//!
//! Writes structured JSON results to `docs/experiments/lp2_startup_and_candidates.json`.

use crate::LoadedDataset;
use lpcodec_lab::{
    DimPlan, Dtype, EncodeConfig, FloatMode, NodataValue, OrderStrategy, ShadowMode, StartupMode,
    decode_array, encode_array,
};
use serde::Serialize;
use std::fs;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
struct VariantSpec {
    id: &'static str,
    label: &'static str,
    coef_shift: u32,
    startup_mode: StartupMode,
    short_axis_ar1: bool,
    warmup_margin_k: bool,
    adaptive_short_gap: bool,
    palette_subchunk: bool,
}

const VARIANTS: [VariantSpec; 15] = [
    VariantSpec {
        id: "lp1_base",
        label: "LP1-Base (Q4, RawC1)",
        coef_shift: 4,
        startup_mode: StartupMode::RawC1,
        short_axis_ar1: false,
        warmup_margin_k: false,
        adaptive_short_gap: false,
        palette_subchunk: false,
    },
    VariantSpec {
        id: "q3_ar2_raw",
        label: "Q3-AR2 (3b/4b, RawC1)",
        coef_shift: 3,
        startup_mode: StartupMode::RawC1,
        short_axis_ar1: false,
        warmup_margin_k: false,
        adaptive_short_gap: false,
        palette_subchunk: false,
    },
    VariantSpec {
        id: "q3_ar2_sd",
        label: "Q3-AR2 + StepDown",
        coef_shift: 3,
        startup_mode: StartupMode::StepDownAll1Lag,
        short_axis_ar1: false,
        warmup_margin_k: false,
        adaptive_short_gap: false,
        palette_subchunk: false,
    },
    VariantSpec {
        id: "short_ar1",
        label: "ShortAxis-AR1 (LP1-compat)",
        coef_shift: 4,
        startup_mode: StartupMode::RawC1,
        short_axis_ar1: true,
        warmup_margin_k: false,
        adaptive_short_gap: false,
        palette_subchunk: false,
    },
    VariantSpec {
        id: "sd_start_div",
        label: "StepDown-Start (ExactDiv)",
        coef_shift: 4,
        startup_mode: StartupMode::StepDownStart,
        short_axis_ar1: false,
        warmup_margin_k: false,
        adaptive_short_gap: false,
        palette_subchunk: false,
    },
    VariantSpec {
        id: "sd_all_div",
        label: "StepDown-All1Lag (ExactDiv)",
        coef_shift: 4,
        startup_mode: StartupMode::StepDownAll1Lag,
        short_axis_ar1: false,
        warmup_margin_k: false,
        adaptive_short_gap: false,
        palette_subchunk: false,
    },
    VariantSpec {
        id: "sd_lut31b",
        label: "StepDown-LUT31B (0 div, 31 B)",
        coef_shift: 4,
        startup_mode: StartupMode::StepDownLut31B,
        short_axis_ar1: false,
        warmup_margin_k: false,
        adaptive_short_gap: false,
        palette_subchunk: false,
    },
    VariantSpec {
        id: "sd_lut16b",
        label: "StepDown-LUT16B (0 div, 16 B)",
        coef_shift: 4,
        startup_mode: StartupMode::StepDownLut16B,
        short_axis_ar1: false,
        warmup_margin_k: false,
        adaptive_short_gap: false,
        palette_subchunk: false,
    },
    VariantSpec {
        id: "sd_reg8b",
        label: "StepDown-Reg8B (0 div, u64)",
        coef_shift: 4,
        startup_mode: StartupMode::StepDownReg8B,
        short_axis_ar1: false,
        warmup_margin_k: false,
        adaptive_short_gap: false,
        palette_subchunk: false,
    },
    VariantSpec {
        id: "sd_2d_q3_128b",
        label: "StepDown-2D-Q3 (0 mul/div, 128B)",
        coef_shift: 4,
        startup_mode: StartupMode::StepDown2dQ3_128B,
        short_axis_ar1: false,
        warmup_margin_k: false,
        adaptive_short_gap: false,
        palette_subchunk: false,
    },
    VariantSpec {
        id: "sd_dc_clamp",
        label: "StepDown-DC (clamp c1+c2)",
        coef_shift: 4,
        startup_mode: StartupMode::StepDownDcClamp,
        short_axis_ar1: false,
        warmup_margin_k: false,
        adaptive_short_gap: false,
        palette_subchunk: false,
    },
    VariantSpec {
        id: "explicit_a1",
        label: "Explicit-1Lag-A1 (1b+da1)",
        coef_shift: 4,
        startup_mode: StartupMode::Explicit1Lag,
        short_axis_ar1: false,
        warmup_margin_k: false,
        adaptive_short_gap: false,
        palette_subchunk: false,
    },
    VariantSpec {
        id: "margin_k",
        label: "LUT31B + WarmupMarginK",
        coef_shift: 4,
        startup_mode: StartupMode::StepDownLut31B,
        short_axis_ar1: true,
        warmup_margin_k: true,
        adaptive_short_gap: false,
        palette_subchunk: false,
    },
    VariantSpec {
        id: "lp2_combo",
        label: "LP2-Combo (AR1+LUT31+MrgK+ASG+Pal)",
        coef_shift: 4,
        startup_mode: StartupMode::StepDownLut31B,
        short_axis_ar1: true,
        warmup_margin_k: true,
        adaptive_short_gap: true,
        palette_subchunk: true,
    },
    VariantSpec {
        id: "lp2_combo_exp_a1",
        label: "LP2-Combo + Explicit1LagA1",
        coef_shift: 4,
        startup_mode: StartupMode::Explicit1Lag,
        short_axis_ar1: true,
        warmup_margin_k: true,
        adaptive_short_gap: true,
        palette_subchunk: true,
    },
];

#[derive(Debug, Clone, Serialize)]
struct VariantEval {
    id: String,
    encoded_bytes: usize,
    subchunk_bits: usize,
    residual_bits: usize,
    k_hdr_bits: usize,
    pass_hdr_bits: usize,
    ratio: f64,
    delta_subchunk_bits: i64,
    delta_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
struct DatasetLp2Row {
    name: String,
    ndim: usize,
    shape: Vec<usize>,
    subchunk_shape: Vec<usize>,
    dtype: String,
    is_complex: bool,
    raw_bytes: usize,
    nodata_pct: f64,
    variants: Vec<VariantEval>,
}

#[derive(Debug, Clone, Serialize)]
struct AggregateRow {
    id: String,
    label: String,
    total_raw_bytes: usize,
    total_encoded_bytes: usize,
    total_subchunk_bits: usize,
    weighted_ratio: f64,
    geomean_ratio: f64,
    delta_subchunk_bits: i64,
    delta_pct_vs_lp1_base: f64,
    wins_vs_base: usize,
    ties_vs_base: usize,
    losses_vs_base: usize,
    best_dataset_gain_pct: (String, f64),
    worst_dataset_loss_pct: (String, f64),
    enc_mb_s: f64,
    dec_mb_s: f64,
}

#[derive(Debug, Clone, Serialize)]
struct ScaleSweepRow {
    subchunk_target_elems: usize,
    aggregates: Vec<AggregateRow>,
}

#[derive(Debug, Clone, Serialize)]
struct SpeckleEvalRow {
    dataset: String,
    dropout_pct: f64,
    lp1_base_subchunk_bits: usize,
    sd_lut31b_delta_pct: f64,
    margin_k_delta_pct: f64,
    adaptive_short_gap_only_delta_pct: f64,
    lp2_combo_delta_pct: f64,
}

#[derive(Debug, Serialize)]
struct Lp2StudyReport {
    host: String,
    scalar_36_default_16k: Vec<AggregateRow>,
    complex_4_default_16k: Vec<AggregateRow>,
    per_dataset_default_16k: Vec<DatasetLp2Row>,
    palette_only_delta_on_scalar_36: (String, i64, f64, Vec<(String, f64)>),
    adaptive_short_gap_only_on_real_nodata_22: (i64, f64),
    subchunk_granularity_sweep: Vec<ScaleSweepRow>,
    speckled_dropout_cases: Vec<SpeckleEvalRow>,
}

fn make_cfg(nodata: NodataValue, sc_target: usize, v: &VariantSpec) -> EncodeConfig {
    EncodeConfig {
        nodata,
        float_mode: FloatMode::AdaptiveSignMagFast,
        subchunk_target_elems: sc_target,
        coef_shift: v.coef_shift,
        k_min: 0,
        shadow_mode: ShadowMode::ZeroReset,
        enable_rice: true,
        mag_corr_probe: true,
        robust_ols: true,
        startup_mode: v.startup_mode,
        short_axis_ar1: v.short_axis_ar1,
        warmup_margin_k: v.warmup_margin_k,
        adaptive_short_gap: v.adaptive_short_gap,
        palette_subchunk: v.palette_subchunk,
        ..EncodeConfig::default()
    }
}

fn eval_one(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    cfg: &EncodeConfig,
) -> (usize, usize, usize, usize, usize, Vec<usize>, DimPlan, f64, f64) {
    let n_elems: usize = shape.iter().product();
    let t0 = Instant::now();
    let (enc, stats) = encode_array(data, dtype, shape, cfg).expect("lpcodec-lab encode failed");
    let enc_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let dec = decode_array(&enc, n_elems).expect("lpcodec-lab decode failed");
    let dec_s = t1.elapsed().as_secs_f64();
    assert_eq!(dec.dtype, dtype);
    assert_eq!(dec.shape, shape);
    assert_eq!(dec.data, data, "bit-exact roundtrip failed!");

    let total_bits = stats.bits.total_bits();
    let subchunk_bits = total_bits.saturating_sub(stats.bits.chunk_hdr_bits);
    (
        enc.len(),
        subchunk_bits,
        stats.bits.residual_bits,
        stats.bits.k_hdr_bits,
        stats.bits.pass_hdr_bits,
        stats.subchunk_shape,
        stats.chosen_plan,
        enc_s,
        dec_s,
    )
}

fn evaluate_suite(
    datasets: &[LoadedDataset],
    is_complex: bool,
    sc_target: usize,
    variants: &[VariantSpec],
) -> (Vec<AggregateRow>, Vec<DatasetLp2Row>) {
    let nv = variants.len();
    let mut sum_raw = 0usize;
    let mut sum_bytes = vec![0usize; nv];
    let mut sum_sc_bits = vec![0usize; nv];
    let mut geo_log = vec![0.0f64; nv];
    let mut wins = vec![0usize; nv];
    let mut ties = vec![0usize; nv];
    let mut losses = vec![0usize; nv];
    let mut best_gain = vec![(String::new(), 0.0f64); nv];
    let mut worst_loss = vec![(String::new(), 0.0f64); nv];
    let mut sum_enc_s = vec![0.0f64; nv];
    let mut sum_dec_s = vec![0.0f64; nv];
    let mut rows = Vec::with_capacity(datasets.len());

    for ds in datasets {
        let mut eff_shape = ds.arr.shape.clone();
        let nodata = if is_complex {
            eff_shape.push(2);
            NodataValue::FloatNaN
        } else {
            ds.nodata
        };
        let raw_len = ds.arr.data.len();
        sum_raw += raw_len;

        let mut ds_evals = Vec::with_capacity(nv);
        let mut base_sc_bits = 0usize;
        let mut base_sc_shape = Vec::new();
        let mut base_plan: Option<DimPlan> = None;

        for (vi, v) in variants.iter().enumerate() {
            let mut cfg = make_cfg(nodata, sc_target, v);
            if let Some(ref bp) = base_plan {
                cfg.order_strategy = OrderStrategy::Fixed(bp.clone());
            }
            let (ebytes, sc_bits, res_bits, khdr_bits, phdr_bits, sc_shape, chosen_plan, enc_s, dec_s) =
                eval_one(&ds.arr.data, ds.arr.dtype, &eff_shape, &cfg);
            if vi == 0 {
                base_sc_bits = sc_bits;
                base_sc_shape = sc_shape;
                base_plan = Some(chosen_plan);
            }
            let ratio = (raw_len as f64 * 8.0) / (sc_bits.max(1) as f64);
            let d_bits = sc_bits as i64 - base_sc_bits as i64;
            let d_pct = if base_sc_bits == 0 {
                0.0
            } else {
                100.0 * (d_bits as f64) / (base_sc_bits as f64)
            };

            sum_bytes[vi] += ebytes;
            sum_sc_bits[vi] += sc_bits;
            geo_log[vi] += ratio.ln();
            sum_enc_s[vi] += enc_s;
            sum_dec_s[vi] += dec_s;

            if d_bits < 0 {
                wins[vi] += 1;
            } else if d_bits == 0 {
                ties[vi] += 1;
            } else {
                losses[vi] += 1;
            }
            if d_pct < best_gain[vi].1 || best_gain[vi].0.is_empty() {
                best_gain[vi] = (ds.meta.name.clone(), d_pct);
            }
            if d_pct > worst_loss[vi].1 || worst_loss[vi].0.is_empty() {
                worst_loss[vi] = (ds.meta.name.clone(), d_pct);
            }

            ds_evals.push(VariantEval {
                id: v.id.to_string(),
                encoded_bytes: ebytes,
                subchunk_bits: sc_bits,
                residual_bits: res_bits,
                k_hdr_bits: khdr_bits,
                pass_hdr_bits: phdr_bits,
                ratio,
                delta_subchunk_bits: d_bits,
                delta_pct: d_pct,
            });
        }

        rows.push(DatasetLp2Row {
            name: ds.meta.name.clone(),
            ndim: eff_shape.len(),
            shape: eff_shape,
            subchunk_shape: base_sc_shape,
            dtype: ds.meta.dtype.clone(),
            is_complex,
            raw_bytes: raw_len,
            nodata_pct: ds.meta.nodata_fraction * 100.0,
            variants: ds_evals,
        });
    }

    let base_tot_sc_bits = sum_sc_bits[0];
    let nd = datasets.len().max(1) as f64;
    let mut aggs = Vec::with_capacity(nv);
    for (vi, v) in variants.iter().enumerate() {
        let d_bits = sum_sc_bits[vi] as i64 - base_tot_sc_bits as i64;
        let d_pct = if base_tot_sc_bits == 0 {
            0.0
        } else {
            100.0 * (d_bits as f64) / (base_tot_sc_bits as f64)
        };
        let w_ratio = (sum_raw as f64 * 8.0) / (sum_sc_bits[vi].max(1) as f64);
        let g_ratio = (geo_log[vi] / nd).exp();
        aggs.push(AggregateRow {
            id: v.id.to_string(),
            label: v.label.to_string(),
            total_raw_bytes: sum_raw,
            total_encoded_bytes: sum_bytes[vi],
            total_subchunk_bits: sum_sc_bits[vi],
            weighted_ratio: w_ratio,
            geomean_ratio: g_ratio,
            delta_subchunk_bits: d_bits,
            delta_pct_vs_lp1_base: d_pct,
            wins_vs_base: wins[vi],
            ties_vs_base: ties[vi],
            losses_vs_base: losses[vi],
            best_dataset_gain_pct: best_gain[vi].clone(),
            worst_dataset_loss_pct: worst_loss[vi].clone(),
            enc_mb_s: (sum_raw as f64 / 1e6) / sum_enc_s[vi].max(1e-9),
            dec_mb_s: (sum_raw as f64 / 1e6) / sum_dec_s[vi].max(1e-9),
        });
    }
    (aggs, rows)
}

fn print_aggregates(title: &str, aggs: &[AggregateRow], n_ds: usize) {
    println!("\n=== {title} ({n_ds} datasets, 100% bit-exact verified) ===");
    println!(
        "{:34} | {:>7} {:>7} | {:>10} {:>8} | {:>9} | {:>28} {:>26} | {:>6} {:>6}",
        "Variant",
        "WgtRat",
        "GeoRat",
        "dSubBits",
        "dPct%",
        "W/T/L",
        "Best Dataset",
        "Worst Dataset",
        "EncMBs",
        "DecMBs"
    );
    println!("{}", "-".repeat(162));
    for a in aggs {
        println!(
            "{:34} | {:>6.3}x {:>6.3}x | {:>+10} {:>+7.3}% | {:>2}/{:>2}/{:<2} | {:18} ({:>+6.2}%) {:16} ({:>+6.2}%) | {:>6.1} {:>6.1}",
            a.label,
            a.weighted_ratio,
            a.geomean_ratio,
            a.delta_subchunk_bits,
            a.delta_pct_vs_lp1_base,
            a.wins_vs_base,
            a.ties_vs_base,
            a.losses_vs_base,
            &a.best_dataset_gain_pct.0[..a.best_dataset_gain_pct.0.len().min(18)],
            a.best_dataset_gain_pct.1,
            &a.worst_dataset_loss_pct.0[..a.worst_dataset_loss_pct.0.len().min(16)],
            a.worst_dataset_loss_pct.1,
            a.enc_mb_s,
            a.dec_mb_s,
        );
    }
}

fn inject_speckle(
    data: &[u8],
    dtype: Dtype,
    nodata: NodataValue,
    drop_pct: f64,
    seed: u64,
) -> (Vec<u8>, NodataValue) {
    let bw = dtype.byte_width();
    let n = data.len() / bw;
    let eff_nodata = match nodata {
        NodataValue::None => {
            if dtype.is_float() {
                NodataValue::FloatNaN
            } else {
                let min_v = -(1i64 << (dtype.bit_width() - 1));
                NodataValue::from_int(dtype, min_v)
            }
        }
        other => other,
    };
    let fill_u64 = match eff_nodata {
        NodataValue::Bits(b) => b,
        NodataValue::FloatNaN => match dtype {
            Dtype::F32 => 0x7fc0_0000u64,
            Dtype::F64 => 0x7ff8_0000_0000_0000u64,
            _ => 0,
        },
        NodataValue::None => 0,
    };
    let fill_le = fill_u64.to_le_bytes();
    let thresh = ((drop_pct / 100.0) * (u64::MAX as f64)) as u64;
    let mut out = data.to_vec();
    let mut s = seed;
    for i in 0..n {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        if z < thresh {
            let off = i * bw;
            out[off..off + bw].copy_from_slice(&fill_le[..bw]);
        }
    }
    (out, eff_nodata)
}

pub(crate) fn run_lp2_study(
    scalar_datasets: &[LoadedDataset],
    complex_datasets: &[LoadedDataset],
    host: String,
) {
    let (scalar_aggs, mut ds_rows) = evaluate_suite(scalar_datasets, false, 16384, &VARIANTS);
    let scalar_mb = scalar_datasets.iter().map(|d| d.arr.data.len()).sum::<usize>() as f64 / 1e6;
    print_aggregates(
        &format!(
            "PART 1A: {} SCALAR DEV DATASETS ({:.1} MB, sc_target=16384)",
            scalar_datasets.len(),
            scalar_mb
        ),
        &scalar_aggs,
        scalar_datasets.len(),
    );

    // Print top individual dataset movements for key isolated mechanisms!
    println!(
        "\n--- Per-Dataset Deltas vs LP1-Base (sc=16384; negative = smaller / better) ---"
    );
    println!(
        "{:32} {:16} | {:>7} | {:>7} {:>7} {:>7} {:>7} {:>7} | {:>7} {:>7}",
        "Dataset",
        "SC Shape",
        "BaseRat",
        "ShrtAR1",
        "SD-Div",
        "LUT31B",
        "LUT16B",
        "2DQ3",
        "MarginK",
        "LP2Comb"
    );
    println!("{}", "-".repeat(126));
    for r in &ds_rows {
        let idx = |id: &str| r.variants.iter().find(|v| v.id == id).unwrap();
        let b = idx("lp1_base");
        let s_ar1 = idx("short_ar1").delta_pct;
        let sd_div = idx("sd_all_div").delta_pct;
        let sd_31 = idx("sd_lut31b").delta_pct;
        let sd_16 = idx("sd_lut16b").delta_pct;
        let sd_q3 = idx("sd_2d_q3_128b").delta_pct;
        let mrg = idx("margin_k").delta_pct;
        let cmb = idx("lp2_combo").delta_pct;
        if s_ar1.abs() >= 0.02
            || sd_div.abs() >= 0.02
            || mrg.abs() >= 0.05
            || cmb.abs() >= 0.05
        {
            let sc_str = format!("{:?}", r.subchunk_shape);
            println!(
                "{:32} {:16} | {:>6.2}x | {:>+6.2}% {:>+6.2}% {:>+6.2}% {:>+6.2}% {:>+6.2}% | {:>+6.2}% {:>+6.2}%",
                r.name,
                &sc_str[..sc_str.len().min(16)],
                b.ratio,
                s_ar1,
                sd_div,
                sd_31,
                sd_16,
                sd_q3,
                mrg,
                cmb,
            );
        }
    }

    let (complex_aggs, complex_rows) = if !complex_datasets.is_empty() {
        let (ca, cr) = evaluate_suite(complex_datasets, true, 16384, &VARIANTS);
        print_aggregates(
            "PART 1B: 4 COMPLEX DEV DATASETS (36.8 MiB, sc_target=16384)",
            &ca,
            complex_datasets.len(),
        );
        (ca, cr)
    } else {
        (Vec::new(), Vec::new())
    };
    ds_rows.extend(complex_rows);

    // Isolate standalone `palette_subchunk` and standalone `adaptive_short_gap` deltas at sc=16384.
    let pal_only_spec = VariantSpec {
        id: "palette_only",
        label: "Palette-Only (<=16 sym Gray RLC)",
        coef_shift: 4,
        startup_mode: StartupMode::RawC1,
        short_axis_ar1: false,
        warmup_margin_k: false,
        adaptive_short_gap: false,
        palette_subchunk: true,
    };
    let asg_only_spec = VariantSpec {
        id: "asg_only",
        label: "AdaptiveShortGap-Only (1b/nodata sc)",
        coef_shift: 4,
        startup_mode: StartupMode::RawC1,
        short_axis_ar1: false,
        warmup_margin_k: false,
        adaptive_short_gap: true,
        palette_subchunk: false,
    };
    let (iso_aggs, iso_rows) = evaluate_suite(
        scalar_datasets,
        false,
        16384,
        &[VARIANTS[0].clone(), pal_only_spec, asg_only_spec],
    );
    let mut pal_movers = Vec::new();
    for r in &iso_rows {
        let dp = r.variants[1].delta_pct;
        if dp.abs() >= 0.01 {
            pal_movers.push((r.name.clone(), dp));
        }
    }
    let nodata_ds: Vec<&DatasetLp2Row> = iso_rows.iter().filter(|r| r.nodata_pct > 0.0).collect();
    let asg_base_bits: usize = nodata_ds.iter().map(|r| r.variants[0].subchunk_bits).sum();
    let asg_bits: usize = nodata_ds.iter().map(|r| r.variants[2].subchunk_bits).sum();
    let asg_dbits = asg_bits as i64 - asg_base_bits as i64;
    let asg_dpct = 100.0 * (asg_dbits as f64) / (asg_base_bits.max(1) as f64);
    println!(
        "\nIsolated Palette-Only across {} scalar datasets: {:+} bits ({:+.3}%), movers: {:?}",
        scalar_datasets.len(),
        iso_aggs[1].delta_subchunk_bits,
        iso_aggs[1].delta_pct_vs_lp1_base,
        pal_movers
    );
    println!(
        "Isolated AdaptiveShortGap-Only across {} real nodata datasets: {:+} bits ({:+.4}%)",
        nodata_ds.len(),
        asg_dbits,
        asg_dpct
    );

    // 2. Sub-chunk / MCU Packet Granularity Scaling (`2,048` and `512` elements).
    let scale_variants = [
        VARIANTS[0],  // lp1_base
        VARIANTS[3],  // short_ar1
        VARIANTS[5],  // sd_all_div
        VARIANTS[6],  // sd_lut31b
        VARIANTS[7],  // sd_lut16b
        VARIANTS[8],  // sd_reg8b
        VARIANTS[9],  // sd_2d_q3_128b
        VARIANTS[11], // explicit_a1
        VARIANTS[12], // margin_k
        VARIANTS[13], // lp2_combo
        VARIANTS[14], // lp2_combo_exp_a1
    ];
    let mut scale_sweep = Vec::new();
    for &sc_target in &[2048usize, 512usize] {
        let (aggs, _) = evaluate_suite(scalar_datasets, false, sc_target, &scale_variants);
        print_aggregates(
            &format!("PART 2: SUB-CHUNK GRANULARITY SWEEP (sc_target={sc_target})"),
            &aggs,
            scalar_datasets.len(),
        );
        scale_sweep.push(ScaleSweepRow {
            subchunk_target_elems: sc_target,
            aggregates: aggs,
        });
    }

    // 3. Controlled Speckled Interior Dropouts (5% and 15%) on 6 multi-D datasets.
    let speckle_targets = [
        "cmip6_ocean_thetao_4d",
        "cmip6_ocean_thetao_bitround_4d",
        "aviris_cuprite_3d",
        "openneuro_fmri_bold_4d",
        "goes18_abi_radm_4d",
        "tropomi_co_ak_3d",
    ];
    let mut speckle_rows = Vec::new();
    println!(
        "\n=== PART 3: SPECKLED INTERIOR DROPOUTS (5% & 15% random missing voxels, sc=16384) ==="
    );
    println!(
        "{:32} {:>6} | {:>10} | {:>8} {:>8} {:>9} {:>8}",
        "Dataset", "Drop%", "BaseBits", "LUT31B", "MarginK", "ASG-Only", "LP2Combo"
    );
    println!("{}", "-".repeat(94));
    for name in speckle_targets {
        let Some(ds) = scalar_datasets.iter().find(|d| d.meta.name == name) else {
            continue;
        };
        for (di, &drop_pct) in [5.0f64, 15.0].iter().enumerate() {
            let (sp_data, sp_nodata) = inject_speckle(
                &ds.arr.data,
                ds.arr.dtype,
                ds.nodata,
                drop_pct,
                0x1234_5678_9abc_def0u64 ^ (di as u64 * 7919),
            );
            let cfg0 = make_cfg(sp_nodata, 16384, &VARIANTS[0]);
            let (_, b0, _, _, _, _, sp_plan, _, _) =
                eval_one(&sp_data, ds.arr.dtype, &ds.arr.shape, &cfg0);
            let run = |spec: &VariantSpec| -> usize {
                let mut cfg = make_cfg(sp_nodata, 16384, spec);
                cfg.order_strategy = OrderStrategy::Fixed(sp_plan.clone());
                eval_one(&sp_data, ds.arr.dtype, &ds.arr.shape, &cfg).1
            };
            let b_sd = run(&VARIANTS[6]);
            let b_mrg = run(&VARIANTS[12]);
            let b_asg = run(&asg_only_spec);
            let b_cmb = run(&VARIANTS[13]);
            let pct = |b: usize| 100.0 * (b as f64 - b0 as f64) / (b0.max(1) as f64);
            println!(
                "{:32} {:>5.0}% | {:>10} | {:>+7.2}% {:>+7.2}% {:>+8.2}% {:>+7.2}%",
                name,
                drop_pct,
                b0,
                pct(b_sd),
                pct(b_mrg),
                pct(b_asg),
                pct(b_cmb),
            );
            speckle_rows.push(SpeckleEvalRow {
                dataset: name.to_string(),
                dropout_pct: drop_pct,
                lp1_base_subchunk_bits: b0,
                sd_lut31b_delta_pct: pct(b_sd),
                margin_k_delta_pct: pct(b_mrg),
                adaptive_short_gap_only_delta_pct: pct(b_asg),
                lp2_combo_delta_pct: pct(b_cmb),
            });
        }
    }

    let report = Lp2StudyReport {
        host,
        scalar_36_default_16k: scalar_aggs,
        complex_4_default_16k: complex_aggs,
        per_dataset_default_16k: ds_rows,
        palette_only_delta_on_scalar_36: (
            "palette_only".to_string(),
            iso_aggs[1].delta_subchunk_bits,
            iso_aggs[1].delta_pct_vs_lp1_base,
            pal_movers,
        ),
        adaptive_short_gap_only_on_real_nodata_22: (asg_dbits, asg_dpct),
        subchunk_granularity_sweep: scale_sweep,
        speckled_dropout_cases: speckle_rows,
    };

    let out_path = Path::new("docs/experiments/lp2_startup_and_candidates.json");
    if let Some(parent) = out_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let json = serde_json::to_string_pretty(&report).expect("serialize JSON");
    fs::write(out_path, json).expect("write docs/experiments/lp2_startup_and_candidates.json");
    println!("\nSaved full JSON report to {}", out_path.display());
}
