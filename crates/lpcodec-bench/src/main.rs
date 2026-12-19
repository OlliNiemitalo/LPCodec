mod baselines;
mod dither;
mod dither_rng_boundary;
mod gap_passes;
mod lp2_startup;
mod npy;

use baselines::{bench_pco, bench_zstd_bit_shuffle, bench_zstd_byte_shuffle, bench_zstd_raw};
use lpcodec_lab::{
    ChannelMode, DeltaPolicy, DimPlan, Dtype, EncodeConfig, FloatMode, KalmanMaMode, MaskCoding,
    NodataValue, OrderStrategy, ShadowMode, SubchunkPolicy, decode_array, encode_array,
};
use npy::{NpyArray, read_npy};
use serde::Deserialize;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Deserialize)]
struct Manifest {
    datasets: Vec<DatasetEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct StandardErrorMeta {
    pub(crate) kind: String,
    pub(crate) error_model: String,
    #[serde(default)]
    pub(crate) sigma_scalar: Option<f64>,
    #[serde(default)]
    pub(crate) sigma_file: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub(crate) innovation_sigma: Option<f64>,
    #[serde(default)]
    pub(crate) vq_crossover_max_error: Option<f64>,
    #[serde(default)]
    pub(crate) vq_crossover_sigma_mult: Option<f64>,
}

pub(crate) struct LoadedSigmaMap {
    pub(crate) shape: Vec<usize>,
    pub(crate) values: Vec<f64>,
    pub(crate) le_bytes: Vec<u8>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct GlobalVolumeMeta {
    pub(crate) stratum_id: String,
    pub(crate) stratum_label: String,
    pub(crate) stratum_global_share: f64,
}

#[derive(Debug, Deserialize)]
pub(crate) struct DatasetEntry {
    pub(crate) name: String,
    pub(crate) file: String,
    pub(crate) ndim: usize,
    #[allow(dead_code)]
    pub(crate) shape: Vec<usize>,
    pub(crate) axes: Vec<String>,
    #[allow(dead_code)]
    pub(crate) dtype: String,
    pub(crate) nodata: serde_json::Value,
    pub(crate) nodata_fraction: f64,
    pub(crate) valid_min: Option<f64>,
    pub(crate) valid_max: Option<f64>,
    #[allow(dead_code)]
    domain: String,
    #[serde(default)]
    pub(crate) standard_error: Option<StandardErrorMeta>,
    #[serde(default)]
    pub(crate) global_volume: Option<GlobalVolumeMeta>,
}

/// Compute normalized stratified global scientific volume weights `w[i]` (`sum(w) == 1.0`,
/// `0.0` for `non_scientific_reference`) over the evaluated `datasets` slice.
fn compute_global_volume_weights(datasets: &[LoadedDataset]) -> Vec<f64> {
    let mut counts: std::collections::HashMap<String, (usize, f64)> =
        std::collections::HashMap::new();
    for ds in datasets {
        if let Some(gv) = ds.meta.global_volume.as_ref()
            && gv.stratum_global_share > 0.0
        {
            let entry = counts
                .entry(gv.stratum_id.clone())
                .or_insert((0usize, gv.stratum_global_share));
            entry.0 += 1;
        }
    }
    let present_share: f64 = counts.values().map(|&(_, sh)| sh).sum();
    if present_share <= 0.0 {
        return vec![0.0; datasets.len()];
    }
    datasets
        .iter()
        .map(|ds| {
            if let Some(gv) = ds.meta.global_volume.as_ref()
                && gv.stratum_global_share > 0.0
                && let Some(&(cnt, sh)) = counts.get(&gv.stratum_id)
                && cnt > 0
            {
                (sh / (cnt as f64)) / present_share
            } else {
                0.0
            }
        })
        .collect()
}

impl DatasetEntry {
    fn nodata_value(&self, dtype: Dtype) -> NodataValue {
        match &self.nodata {
            serde_json::Value::Null => NodataValue::None,
            serde_json::Value::String(s) if s.eq_ignore_ascii_case("nan") => {
                if dtype.is_float() {
                    NodataValue::FloatNaN
                } else {
                    NodataValue::None
                }
            }
            serde_json::Value::Number(num) => {
                if dtype.is_float() {
                    num.as_f64()
                        .map(|v| NodataValue::from_f64(dtype, v))
                        .unwrap_or(NodataValue::None)
                } else if let Some(i) = num.as_i64() {
                    NodataValue::from_int(dtype, i)
                } else if let Some(u) = num.as_u64() {
                    NodataValue::Bits(u)
                } else if let Some(f) = num.as_f64() {
                    NodataValue::from_f64(dtype, f)
                } else {
                    NodataValue::None
                }
            }
            _ => NodataValue::None,
        }
    }
}

pub(crate) struct LoadedDataset {
    pub(crate) meta: DatasetEntry,
    pub(crate) arr: NpyArray,
    pub(crate) nodata: NodataValue,
    pub(crate) sigma_map: Option<LoadedSigmaMap>,
}

fn load_sigma_map(data_dir: &Path, rel_file: &str) -> Result<LoadedSigmaMap, String> {
    let npy = read_npy(&data_dir.join(rel_file))?;
    let n_elems: usize = npy.shape.iter().product();
    let mut values = Vec::with_capacity(n_elems);
    let mut le_bytes = Vec::with_capacity(n_elems * 8);
    match npy.dtype {
        Dtype::F32 => {
            for chunk in npy.data.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
                values.push(v);
                le_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        Dtype::F64 => {
            for chunk in npy.data.chunks_exact(8) {
                let v = f64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                values.push(v);
                le_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        other => {
            return Err(format!(
                "unsupported sigma map dtype {:?} in {}",
                other, rel_file
            ));
        }
    }
    Ok(LoadedSigmaMap {
        shape: npy.shape,
        values,
        le_bytes,
    })
}

fn load_datasets(
    data_dir: &Path,
    only: &[String],
    domains: &[String],
    ndims: &[usize],
    want_complex: bool,
) -> Result<Vec<LoadedDataset>, String> {
    let manifest_path = data_dir.join("manifest.json");
    let raw = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("failed to read {}: {e}", manifest_path.display()))?;
    let manifest: Manifest =
        serde_json::from_str(&raw).map_err(|e| format!("parse manifest.json: {e}"))?;

    let mut out = Vec::new();
    for entry in manifest.datasets {
        if !only.is_empty() && !only.iter().any(|f| entry.name.contains(f)) {
            continue;
        }
        if !domains.is_empty() && !domains.iter().any(|d| entry.domain.eq_ignore_ascii_case(d)) {
            continue;
        }
        if !ndims.is_empty() && !ndims.contains(&entry.ndim) {
            continue;
        }
        let arr = read_npy(&data_dir.join(&entry.file))?;
        if arr.is_complex != want_complex {
            continue;
        }
        let nodata = entry.nodata_value(arr.dtype);
        let sigma_map = match entry
            .standard_error
            .as_ref()
            .and_then(|se| se.sigma_file.as_deref())
        {
            Some(rel) => Some(load_sigma_map(data_dir, rel)?),
            None => None,
        };
        out.push(LoadedDataset {
            meta: entry,
            arr,
            nodata,
            sigma_map,
        });
    }
    Ok(out)
}

fn base_config(nodata: NodataValue) -> EncodeConfig {
    EncodeConfig {
        nodata,
        ..EncodeConfig::default()
    }
}

fn ratio(raw_bytes: usize, enc_bytes: usize) -> f64 {
    if enc_bytes == 0 {
        0.0
    } else {
        (raw_bytes as f64) / (enc_bytes as f64)
    }
}

fn run_lpcodec_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    cfg: &EncodeConfig,
) -> (usize, f64, f64, lpcodec_lab::EncodeStats) {
    let t0 = Instant::now();
    let (enc, stats) = encode_array(data, dtype, shape, cfg).expect("lpcodec encode failed");
    let enc_s = t0.elapsed().as_secs_f64();

    let n_elems: usize = shape.iter().product();
    let t1 = Instant::now();
    let dec = decode_array(&enc, n_elems).expect("lpcodec decode failed");
    let dec_s = t1.elapsed().as_secs_f64();

    assert_eq!(dec.dtype, dtype);
    assert_eq!(dec.shape, shape);
    if !dtype.is_float() || cfg.float_mode.is_bit_exact() {
        assert_eq!(dec.data, data, "BIT-EXACT ROUNDTRIP FAILURE!");
    }
    (enc.len(), enc_s, dec_s, stats)
}

fn run_baselines(datasets: &[LoadedDataset]) {
    println!(
        "\n=== BASELINES vs LPCodec (bit-exact verified) ===\n{:32} {:7} {:>8} | {:>6} {:>7} {:>7} {:>6} | {:>7} {:>6} {:>6} {:>6} {:12}",
        "Dataset",
        "Dtype",
        "Raw KB",
        "Zstd3",
        "BShf+Z",
        "BitS+Z",
        "Pco8",
        "LPCodec",
        "b/el",
        "EncMBs",
        "DecMBs",
        "Plan"
    );
    println!("{}", "-".repeat(126));

    let mut sum_raw = 0usize;
    let mut sum_zstd = 0usize;
    let mut sum_bshf = 0usize;
    let mut sum_bits = 0usize;
    let mut sum_pco_raw = 0usize;
    let mut sum_pco = 0usize;
    let mut sum_lp = 0usize;
    let mut sum_lp_enc_s = 0.0f64;
    let mut sum_lp_dec_s = 0.0f64;

    let mut geo_zstd = 0.0f64;
    let mut geo_bshf = 0.0f64;
    let mut geo_bits = 0.0f64;
    let mut geo_pco = 0.0f64;
    let mut pco_cnt = 0usize;
    let mut geo_lp = 0.0f64;

    for ds in datasets {
        let raw_len = ds.arr.data.len();
        let n_elems = raw_len / ds.arr.dtype.byte_width();
        let bw = ds.arr.dtype.byte_width();

        let r_zstd = bench_zstd_raw(&ds.arr.data, 3);
        let r_bshf = bench_zstd_byte_shuffle(&ds.arr.data, bw, 3);
        let r_bits = bench_zstd_bit_shuffle(&ds.arr.data, bw, 3);
        let r_pco = bench_pco(&ds.arr.data, ds.arr.dtype, 8);

        let cfg = base_config(ds.nodata);
        let (lp_bytes, lp_enc_s, lp_dec_s, stats) =
            run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg);

        let rz = ratio(raw_len, r_zstd.bytes);
        let rb = ratio(raw_len, r_bshf.bytes);
        let rbit = ratio(raw_len, r_bits.bytes);
        let rlp = ratio(raw_len, lp_bytes);
        let bpe = (lp_bytes as f64 * 8.0) / (n_elems as f64);
        let enc_mbs = (raw_len as f64 / 1e6) / lp_enc_s.max(1e-9);
        let dec_mbs = (raw_len as f64 / 1e6) / lp_dec_s.max(1e-9);

        let pco_str = if let Some(ref p) = r_pco {
            let rp = ratio(raw_len, p.bytes);
            sum_pco_raw += raw_len;
            sum_pco += p.bytes;
            geo_pco += rp.ln();
            pco_cnt += 1;
            format!("{rp:5.2}x")
        } else {
            "   n/a".into()
        };

        sum_raw += raw_len;
        sum_zstd += r_zstd.bytes;
        sum_bshf += r_bshf.bytes;
        sum_bits += r_bits.bytes;
        sum_lp += lp_bytes;
        sum_lp_enc_s += lp_enc_s;
        sum_lp_dec_s += lp_dec_s;

        geo_zstd += rz.ln();
        geo_bshf += rb.ln();
        geo_bits += rbit.ln();
        geo_lp += rlp.ln();

        println!(
            "{:32} {:7} {:>8.1} | {:>5.2}x {:>6.2}x {:>6.2}x {:>6} | {:>6.2}x {:>6.2} {:>6.1} {:>6.1} {:12}",
            ds.meta.name,
            ds.arr.dtype.name(),
            raw_len as f64 / 1024.0,
            rz,
            rb,
            rbit,
            pco_str,
            rlp,
            bpe,
            enc_mbs,
            dec_mbs,
            stats.chosen_plan.label(),
        );
    }

    let n = datasets.len().max(1) as f64;
    println!("{}", "-".repeat(126));
    println!(
        "{:32} {:7} {:>8.1} | {:>5.2}x {:>6.2}x {:>6.2}x {:>5.2}x | {:>6.2}x {:>6} {:>6.1} {:>6.1}",
        "TOTAL (weighted)",
        "",
        sum_raw as f64 / 1024.0,
        ratio(sum_raw, sum_zstd),
        ratio(sum_raw, sum_bshf),
        ratio(sum_raw, sum_bits),
        ratio(sum_pco_raw, sum_pco),
        ratio(sum_raw, sum_lp),
        "",
        (sum_raw as f64 / 1e6) / sum_lp_enc_s.max(1e-9),
        (sum_raw as f64 / 1e6) / sum_lp_dec_s.max(1e-9),
    );
    println!(
        "{:32} {:7} {:>8} | {:>5.2}x {:>6.2}x {:>6.2}x {:>5.2}x | {:>6.2}x",
        "GEOMEAN ratio",
        "",
        "",
        (geo_zstd / n).exp(),
        (geo_bshf / n).exp(),
        (geo_bits / n).exp(),
        if pco_cnt > 0 {
            (geo_pco / pco_cnt as f64).exp()
        } else {
            0.0
        },
        (geo_lp / n).exp(),
    );
}

fn run_order_ablation(datasets: &[LoadedDataset]) {
    println!(
        "\n=== DIMENSION-ORDER SELECTION ABLATION (C-order vs Rev vs GreedyCorr O(n) vs GreedyForward O(n^2) vs Exhaustive O(n!)) ==="
    );
    println!(
        "{:30} {:3} {:>6} {:>6} | {:>6} {:>7} {:10} | {:>6} {:>7} {:10} | {:>6} {:>7} {:10}",
        "Dataset",
        "D",
        "C-ord",
        "Rev",
        "GCorr",
        "regret%",
        "plan",
        "GFwd",
        "regret%",
        "plan",
        "Exh",
        "ms",
        "plan"
    );
    println!("{}", "-".repeat(138));

    let mut reg_c_sum = 0.0;
    let mut reg_gc_sum = 0.0;
    let mut reg_gf_sum = 0.0;
    let mut cnt = 0usize;

    for ds in datasets {
        let ndim = ds.arr.shape.len();
        if ndim < 2 {
            continue;
        }
        let raw_len = ds.arr.data.len();

        let mut cfg = base_config(ds.nodata);
        cfg.order_strategy = OrderStrategy::Fixed(DimPlan::identity(ndim));
        let (b_c, _, _, _) = run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg);

        cfg.order_strategy =
            OrderStrategy::Fixed(DimPlan::from_perm((0..ndim).rev().collect()).unwrap());
        let (b_rev, _, _, _) = run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg);

        cfg.order_strategy = OrderStrategy::GreedyCorr;
        let (b_gc, _, _, st_gc) =
            run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg);

        cfg.order_strategy = OrderStrategy::GreedyForward;
        let (b_gf, _, _, st_gf) =
            run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg);

        cfg.order_strategy = OrderStrategy::Exhaustive;
        let (b_ex, t_ex, _, st_ex) =
            run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg);

        let reg_c = ((b_c as f64) / (b_ex as f64) - 1.0) * 100.0;
        let reg_gc = ((b_gc as f64) / (b_ex as f64) - 1.0) * 100.0;
        let reg_gf = ((b_gf as f64) / (b_ex as f64) - 1.0) * 100.0;
        reg_c_sum += reg_c;
        reg_gc_sum += reg_gc;
        reg_gf_sum += reg_gf;
        cnt += 1;

        println!(
            "{:30} {:>2}D {:>5.2}x {:>5.2}x | {:>5.2}x {:>+6.2}% {:10} | {:>5.2}x {:>+6.2}% {:10} | {:>5.2}x {:>7.0} {:10}",
            ds.meta.name,
            ndim,
            ratio(raw_len, b_c),
            ratio(raw_len, b_rev),
            ratio(raw_len, b_gc),
            reg_gc,
            st_gc.chosen_plan.label(),
            ratio(raw_len, b_gf),
            reg_gf,
            st_gf.chosen_plan.label(),
            ratio(raw_len, b_ex),
            t_ex * 1000.0,
            st_ex.chosen_plan.label(),
        );
    }

    if cnt > 0 {
        println!("{}", "-".repeat(138));
        println!(
            "Mean size overhead vs Exhaustive ({cnt} ND arrays): C-order {:+.2}%, GreedyCorr {:+.2}%, GreedyForward {:+.2}%",
            reg_c_sum / cnt as f64,
            reg_gc_sum / cnt as f64,
            reg_gf_sum / cnt as f64,
        );
    }
}

fn run_flatten_ablation(datasets: &[LoadedDataset]) {
    println!(
        "\n=== FLATTENED-DIMENSION ABLATION (Full ND vs Within-Subchunk Flattenings vs Global Array Flattenings) ==="
    );
    println!(
        "{:28} {:3} {:>7} {:>7} | {:>7} {:>7} {:14} | {:>7} {:>7} {:16} | {:>7}",
        "Dataset",
        "D",
        "ND(C)",
        "ND(GF)",
        "SC-1D",
        "SC-Best",
        "SC-BestPlan",
        "Glb-1D",
        "Glb-Best",
        "Glb-BestShape",
        "Best/ND%"
    );
    println!("{}", "-".repeat(134));

    for ds in datasets {
        let ndim = ds.arr.shape.len();
        if ndim < 2 {
            continue;
        }
        let raw_len = ds.arr.data.len();

        // 1. Full ND (C-order and GreedyForward)
        let mut cfg = base_config(ds.nodata);
        cfg.order_strategy = OrderStrategy::Fixed(DimPlan::identity(ndim));
        let (b_nd_c, _, _, _) =
            run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg);

        cfg.order_strategy = OrderStrategy::GreedyForward;
        let (b_nd_gf, _, _, _) =
            run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg);

        // 2. All 2^(ndim-1) contiguous within-subchunk flattenings
        let plans = DimPlan::contiguous_flattenings(ndim);
        let mut b_sc_1d = usize::MAX;
        let mut best_sc = (usize::MAX, String::new());
        for plan in plans {
            cfg.order_strategy = OrderStrategy::Fixed(plan.clone());
            let (b, _, _, _) =
                run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg);
            if plan.groups.len() == 1 {
                b_sc_1d = b;
            }
            if b < best_sc.0 {
                best_sc = (b, plan.label());
            }
        }

        // 3. Global array flattenings (all 2^(ndim-1) contiguous reshapes BEFORE sub-chunking,
        //    using GreedyForward on the reshaped global array!)
        let global_plans = DimPlan::contiguous_flattenings(ndim);
        let mut b_glb_1d = usize::MAX;
        let mut best_glb = (usize::MAX, String::new());
        for gplan in global_plans {
            let eff_shape = gplan.effective_shape(&ds.arr.shape);
            cfg.order_strategy = OrderStrategy::GreedyForward;
            let (b, _, _, _) = run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &eff_shape, &cfg);
            if eff_shape.len() == 1 {
                b_glb_1d = b;
            }
            if b < best_glb.0 {
                best_glb = (b, gplan.label());
            }
        }

        let best_flat = best_sc.0.min(best_glb.0);
        let delta_pct = ((best_flat as f64) / (b_nd_gf as f64) - 1.0) * 100.0;

        println!(
            "{:28} {:>2}D {:>6.2}x {:>6.2}x | {:>6.2}x {:>6.2}x {:14} | {:>6.2}x {:>6.2}x {:16} | {:>+6.2}%",
            ds.meta.name,
            ndim,
            ratio(raw_len, b_nd_c),
            ratio(raw_len, b_nd_gf),
            ratio(raw_len, b_sc_1d),
            ratio(raw_len, best_sc.0),
            best_sc.1,
            ratio(raw_len, b_glb_1d),
            ratio(raw_len, best_glb.0),
            best_glb.1,
            delta_pct,
        );
    }
}

fn run_format_ablations(datasets: &[LoadedDataset]) {
    println!(
        "\n=== FORMAT PARAMETER ABLATIONS (weighted total & geomean ratio across {} datasets) ===",
        datasets.len()
    );

    let variants: Vec<(&str, Box<dyn Fn(&mut EncodeConfig)>)> = vec![
        (
            "Default (Q4, k0, CorrSC16k, SpZ+Bg, Dec)",
            Box::new(|_| {}),
        ),
        (
            "subchunk_policy = Symmetric (blind halving)",
            Box::new(|c| c.subchunk_policy = SubchunkPolicy::Symmetric),
        ),
        (
            "sparse_zero = false",
            Box::new(|c| c.sparse_zero = false),
        ),
        (
            "dominant_bg = false",
            Box::new(|c| c.dominant_bg = false),
        ),
        (
            "sparse_zero = false & dominant_bg = false",
            Box::new(|c| {
                c.sparse_zero = false;
                c.dominant_bg = false;
            }),
        ),
        (
            "float_mode = TotalOrderTzSqueeze (no Dec)",
            Box::new(|c| c.float_mode = FloatMode::TotalOrderTzSqueeze),
        ),
        (
            "coef_shift = Q4 (COEF_DIVISOR=16)",
            Box::new(|c| c.coef_shift = 4),
        ),
        (
            "coef_shift = Q5 (COEF_DIVISOR=32)",
            Box::new(|c| c.coef_shift = 5),
        ),
        (
            "coef_shift = Q6 (COEF_DIVISOR=64)",
            Box::new(|c| c.coef_shift = 6),
        ),
        (
            "coef_shift = Q8 (COEF_DIVISOR=256)",
            Box::new(|c| c.coef_shift = 8),
        ),
        (
            "k_min = 7 (C++ prototype floor)",
            Box::new(|c| c.k_min = 7),
        ),
        ("k_min = 1", Box::new(|c| c.k_min = 1)),
        (
            "subchunk = 4096 elems",
            Box::new(|c| c.subchunk_target_elems = 4096),
        ),
        (
            "subchunk = 16384 elems",
            Box::new(|c| c.subchunk_target_elems = 16384),
        ),
        (
            "subchunk = 65536 elems",
            Box::new(|c| c.subchunk_target_elems = 65536),
        ),
        (
            "subchunk = FULL array (no subchunking)",
            Box::new(|c| c.subchunk_target_elems = usize::MAX),
        ),
        (
            "delta_policy = DeltaOnce",
            Box::new(|c| c.delta_policy = DeltaPolicy::DeltaOnce),
        ),
        (
            "delta_policy = NoDelta",
            Box::new(|c| c.delta_policy = DeltaPolicy::NoDelta),
        ),
        (
            "channel_mode = Off",
            Box::new(|c| c.channel_mode = ChannelMode::Off),
        ),
        (
            "channel_mode = Force",
            Box::new(|c| c.channel_mode = ChannelMode::Force),
        ),
    ];

    println!(
        "{:45} {:>10} {:>10} {:>10}",
        "Variant", "Total KB", "WgtRatio", "GeoRatio"
    );
    println!("{}", "-".repeat(80));
    for (name, mutate) in &variants {
        let mut tot_raw = 0usize;
        let mut tot_enc = 0usize;
        let mut geo = 0.0f64;
        for ds in datasets {
            let mut cfg = base_config(ds.nodata);
            mutate(&mut cfg);
            let (b, _, _, _) =
                run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg);
            tot_raw += ds.arr.data.len();
            tot_enc += b;
            geo += ratio(ds.arr.data.len(), b).ln();
        }
        println!(
            "{:45} {:>10.1} {:>9.3}x {:>9.3}x",
            name,
            tot_enc as f64 / 1024.0,
            ratio(tot_raw, tot_enc),
            (geo / datasets.len().max(1) as f64).exp()
        );
    }

    let nd_datasets: Vec<&LoadedDataset> = datasets
        .iter()
        .filter(|d| d.meta.nodata_fraction > 0.0)
        .collect();
    if !nd_datasets.is_empty() {
        println!(
            "\n=== NODATA ABLATION ({} datasets with nodata > 0%) ===",
            nd_datasets.len()
        );
        println!(
            "{:28} {:>5} | {:>6} {:>6} {:>6} | {:>6} {:>6} {:>6} {:>6} | {:>6}",
            "Dataset", "ND%", "ZReset", "Damp", "Kalm", "RawM", "RlcM", "XorM", "AutoM", "NoIntp"
        );
        println!("{}", "-".repeat(106));
        for ds in &nd_datasets {
            let raw_len = ds.arr.data.len();
            let eval = |f: &dyn Fn(&mut EncodeConfig)| -> f64 {
                let mut cfg = base_config(ds.nodata);
                f(&mut cfg);
                let (b, _, _, _) =
                    run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg);
                ratio(raw_len, b)
            };
            println!(
                "{:28} {:>4.1}% | {:>5.2}x {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x | {:>5.2}x",
                ds.meta.name,
                ds.meta.nodata_fraction * 100.0,
                eval(&|c| c.shadow_mode = ShadowMode::ZeroReset),
                eval(&|c| c.shadow_mode = ShadowMode::FreeRunDamped),
                eval(&|c| c.shadow_mode = ShadowMode::FreeRunKalman),
                eval(&|c| c.mask_coding = MaskCoding::RawBits),
                eval(&|c| c.mask_coding = MaskCoding::Rlc),
                eval(&|c| c.mask_coding = MaskCoding::XorRlc),
                eval(&|c| c.mask_coding = MaskCoding::Auto),
                eval(&|c| c.ols_interp_1gap = false),
            );
        }
    }

    let fl_datasets: Vec<&LoadedDataset> = datasets
        .iter()
        .filter(|d| d.arr.dtype.is_float())
        .collect();
    if !fl_datasets.is_empty() {
        println!(
            "\n=== FLOATING-POINT ABLATION ({} float datasets: bit-exact vs bounded-error) ===",
            fl_datasets.len()
        );
        println!(
            "{:30} {:7} | {:>6} {:>6} {:>7} {:>7} | {:>7} {:>7} {:>7}",
            "Dataset", "Dtype", "TotOrd", "+Tz", "+Sqz", "+Dec", "BR(11)", "BR(7)", "UQuant"
        );
        println!("{}", "-".repeat(102));
        for ds in &fl_datasets {
            let raw_len = ds.arr.data.len();
            let eval = |fm: FloatMode| -> f64 {
                let mut cfg = base_config(ds.nodata);
                cfg.float_mode = fm;
                let (b, _, _, _) =
                    run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg);
                ratio(raw_len, b)
            };
            let range = match (ds.meta.valid_min, ds.meta.valid_max) {
                (Some(lo), Some(hi)) if hi > lo => hi - lo,
                _ => 1.0,
            };
            let step = range / 10000.0;
            println!(
                "{:30} {:7} | {:>5.2}x {:>5.2}x {:>6.2}x {:>6.2}x | {:>6.2}x {:>6.2}x {:>6.2}x",
                ds.meta.name,
                ds.arr.dtype.name(),
                eval(FloatMode::TotalOrder),
                eval(FloatMode::TotalOrderTz),
                eval(FloatMode::TotalOrderTzSqueeze),
                eval(FloatMode::TotalOrderDecimal),
                eval(FloatMode::BitRound { keepbits: 11 }),
                eval(FloatMode::BitRound { keepbits: 7 }),
                eval(FloatMode::UniformQuant { step }),
            );
        }
    }
}

fn run_kalman_ablation(datasets: &[LoadedDataset]) {
    println!(
        "\n=== STEADY-STATE KALMAN / ARMA(2,q) ABLATION (AR(2) vs MA(1) vs MA(2), Q4 & Q6) ==="
    );
    println!(
        "{:32} {:7} | {:>7} | {:>7} {:>7} | {:>7} {:>7} | {:>7} {:>7}",
        "Dataset", "Dtype", "AR2(Q4)", "MA1(Q4)", "delta%", "MA2(Q4)", "delta%", "MA1(Q6)", "delta%"
    );
    println!("{}", "-".repeat(106));

    let mut tot_raw = 0usize;
    let mut tot_ar = 0usize;
    let mut tot_m1 = 0usize;
    let mut tot_m2 = 0usize;
    let mut tot_m1_q6 = 0usize;
    let mut geo_ar = 0.0f64;
    let mut geo_m1 = 0.0f64;
    let mut geo_m2 = 0.0f64;
    let mut geo_m1_q6 = 0.0f64;
    let mut enc_ar_s = 0.0f64;
    let mut dec_ar_s = 0.0f64;
    let mut enc_m1_s = 0.0f64;
    let mut dec_m1_s = 0.0f64;
    let mut enc_m2_s = 0.0f64;
    let mut dec_m2_s = 0.0f64;

    for ds in datasets {
        let raw_len = ds.arr.data.len();

        let mut cfg_ar = base_config(ds.nodata);
        cfg_ar.kalman_ma = KalmanMaMode::Off;
        let (b_ar, ea, da, _) =
            run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg_ar);

        let mut cfg_m1 = base_config(ds.nodata);
        cfg_m1.kalman_ma = KalmanMaMode::Ma1;
        let (b_m1, e1, d1, _) =
            run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg_m1);

        let mut cfg_m2 = base_config(ds.nodata);
        cfg_m2.kalman_ma = KalmanMaMode::Ma2;
        let (b_m2, e2, d2, _) =
            run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg_m2);

        let mut cfg_m1_q6 = base_config(ds.nodata);
        cfg_m1_q6.kalman_ma = KalmanMaMode::Ma1;
        cfg_m1_q6.coef_shift = 6;
        let (b_m1_q6, _, _, _) =
            run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg_m1_q6);

        tot_raw += raw_len;
        tot_ar += b_ar;
        tot_m1 += b_m1;
        tot_m2 += b_m2;
        tot_m1_q6 += b_m1_q6;
        enc_ar_s += ea;
        dec_ar_s += da;
        enc_m1_s += e1;
        dec_m1_s += d1;
        enc_m2_s += e2;
        dec_m2_s += d2;

        let rar = ratio(raw_len, b_ar);
        let rm1 = ratio(raw_len, b_m1);
        let rm2 = ratio(raw_len, b_m2);
        let rm1_6 = ratio(raw_len, b_m1_q6);
        geo_ar += rar.ln();
        geo_m1 += rm1.ln();
        geo_m2 += rm2.ln();
        geo_m1_q6 += rm1_6.ln();

        let p1 = ((b_m1 as f64) / (b_ar as f64) - 1.0) * 100.0;
        let p2 = ((b_m2 as f64) / (b_ar as f64) - 1.0) * 100.0;
        let p1_6 = ((b_m1_q6 as f64) / (b_ar as f64) - 1.0) * 100.0;

        println!(
            "{:32} {:7} | {:>6.2}x | {:>6.2}x {:>+6.2}% | {:>6.2}x {:>+6.2}% | {:>6.2}x {:>+6.2}%",
            ds.meta.name,
            ds.arr.dtype.name(),
            rar,
            rm1,
            p1,
            rm2,
            p2,
            rm1_6,
            p1_6,
        );
    }

    let n = datasets.len().max(1) as f64;
    println!("{}", "-".repeat(106));
    println!(
        "{:32} {:7} | {:>6.3}x | {:>6.3}x {:>+6.2}% | {:>6.3}x {:>+6.2}% | {:>6.3}x {:>+6.2}%",
        "TOTAL (weighted)",
        "",
        ratio(tot_raw, tot_ar),
        ratio(tot_raw, tot_m1),
        ((tot_m1 as f64) / (tot_ar as f64) - 1.0) * 100.0,
        ratio(tot_raw, tot_m2),
        ((tot_m2 as f64) / (tot_ar as f64) - 1.0) * 100.0,
        ratio(tot_raw, tot_m1_q6),
        ((tot_m1_q6 as f64) / (tot_ar as f64) - 1.0) * 100.0,
    );
    println!(
        "{:32} {:7} | {:>6.3}x | {:>6.3}x         | {:>6.3}x         | {:>6.3}x",
        "GEOMEAN ratio",
        "",
        (geo_ar / n).exp(),
        (geo_m1 / n).exp(),
        (geo_m2 / n).exp(),
        (geo_m1_q6 / n).exp(),
    );
    let mb = tot_raw as f64 / 1e6;
    println!(
        "Throughput MB/s: AR2={:.1} enc / {:.1} dec | MA1={:.1} enc / {:.1} dec | MA2={:.1} enc / {:.1} dec",
        mb / enc_ar_s.max(1e-9),
        mb / dec_ar_s.max(1e-9),
        mb / enc_m1_s.max(1e-9),
        mb / dec_m1_s.max(1e-9),
        mb / enc_m2_s.max(1e-9),
        mb / dec_m2_s.max(1e-9),
    );
}

pub(crate) fn to_prod_dtype(d: Dtype) -> lpcodec::Dtype {
    lpcodec::Dtype::from_id(d.to_id()).expect("matching dtype id")
}

pub(crate) fn to_prod_nodata(nd: NodataValue) -> lpcodec::NodataValue {
    match nd {
        NodataValue::None => lpcodec::NodataValue::None,
        NodataValue::Bits(b) => lpcodec::NodataValue::Bits(b),
        NodataValue::FloatNaN => lpcodec::NodataValue::FloatNaN,
    }
}

fn run_prod_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    effort: lpcodec::Effort,
    num_threads: usize,
) -> (usize, f64, f64, lpcodec::EncodeStats) {
    let pd = to_prod_dtype(dtype);
    let mut cfg = lpcodec::EncodeConfig::with_effort(effort);
    cfg.nodata = to_prod_nodata(nodata);
    cfg.num_threads = num_threads;
    let t0 = Instant::now();
    let (enc, stats) = lpcodec::encode_array(data, pd, shape, &cfg).expect("LPCodec1 encode failed");
    let enc_s = t0.elapsed().as_secs_f64();

    let n_elems: usize = shape.iter().product();
    let t1 = Instant::now();
    let dec = lpcodec::decode_array_with_threads(&enc, n_elems, num_threads)
        .expect("LPCodec1 decode failed");
    let dec_s = t1.elapsed().as_secs_f64();

    assert_eq!(dec.dtype, pd);
    assert_eq!(dec.shape, shape);
    assert_eq!(dec.data, data, "LPCodec1 BIT-EXACT ROUNDTRIP FAILURE!");
    (enc.len(), enc_s, dec_s, stats)
}

fn host_specs_summary() -> String {
    let arch = std::env::consts::ARCH;
    let os = std::env::consts::OS;
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let cpu_model = fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split(':').nth(1))
                .map(|v| v.trim().to_string())
        })
        .unwrap_or_else(|| format!("{arch} CPU"));

    let os_pretty = fs::read_to_string("/etc/os-release")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("PRETTY_NAME="))
                .map(|l| l.trim_start_matches("PRETTY_NAME=").trim_matches('"').to_string())
        })
        .unwrap_or_else(|| os.to_string());

    let kernel = fs::read_to_string("/proc/sys/kernel/osrelease")
        .ok()
        .map(|s| s.trim().to_string())
        .unwrap_or_default();

    let mem_gib = fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("MemTotal:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|kb| kb.parse::<f64>().ok())
                .map(|kb| kb / (1024.0 * 1024.0))
        });

    let mut out = format!("{cpu_model} ({logical_cpus} logical CPUs, {arch}) | {os_pretty}");
    if !kernel.is_empty() {
        out.push_str(&format!(" (kernel {kernel})"));
    }
    if let Some(gib) = mem_gib {
        out.push_str(&format!(" | {gib:.0} GiB RAM"));
    }
    out
}

fn run_lpcodecd_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    num_threads: usize,
) -> (usize, f64, f64, lpcodec_lab::EncodeStats) {
    let eff_threads = if num_threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        num_threads
    };
    let mut cfg = EncodeConfig::lpcodecd_with_threads(eff_threads);
    cfg.nodata = nodata;
    let t0 = Instant::now();
    let (enc, stats) = encode_array(data, dtype, shape, &cfg).expect("LPCodecD encode failed");
    let enc_s = t0.elapsed().as_secs_f64();

    let n_elems: usize = shape.iter().product();
    let t1 = Instant::now();
    let dec = lpcodec_lab::decode_array_with_threads(&enc, n_elems, eff_threads)
        .expect("LPCodecD decode failed");
    let dec_s = t1.elapsed().as_secs_f64();

    assert_eq!(dec.dtype, dtype);
    assert_eq!(dec.shape, shape);
    assert_eq!(dec.data, data, "LPCodecD BIT-EXACT ROUNDTRIP FAILURE!");
    (enc.len(), enc_s, dec_s, stats)
}

fn run_prod(datasets: &[LoadedDataset], num_threads: usize) {
    println!(
        "\n=== LPCodecD (`lpcodec-lab` Phase-1A) vs LPCodec1 (`lpcodec` baseline) & BASELINES (threads={}, bit-exact verified) ===\n{:32} {:7} {:>8} | {:>6} {:>7} {:>6} | {:>8} {:>8} {:>7} {:>6} {:>6} {:12}",
        num_threads,
        "Dataset",
        "Dtype",
        "Raw KB",
        "Zstd3",
        "BShf+Z",
        "Pco8",
        "LPCodecD",
        "LPCodec1",
        "ΔBytes",
        "DEncMB",
        "DDecMB",
        "Plan"
    );
    println!("{}", "-".repeat(130));

    let mut sum_raw = 0usize;
    let mut sum_zstd = 0usize;
    let mut sum_bshf = 0usize;
    let mut sum_pco_raw = 0usize;
    let mut sum_pco = 0usize;
    let mut sum_lpcodecd = 0usize;
    let mut sum_lpcodec1 = 0usize;
    let mut encd_s = 0.0f64;
    let mut decd_s = 0.0f64;
    let mut enc1_s = 0.0f64;
    let mut dec1_s = 0.0f64;
    let gweights = compute_global_volume_weights(datasets);
    let has_gvol = gweights.iter().any(|&w| w > 0.0);
    let mut gv_cf_zstd = 0.0f64;
    let mut gv_cf_bshf = 0.0f64;
    let mut gv_cf_d = 0.0f64;
    let mut gv_cf_1 = 0.0f64;
    let mut gv_ln_zstd = 0.0f64;
    let mut gv_ln_bshf = 0.0f64;
    let mut gv_ln_d = 0.0f64;
    let mut gv_ln_1 = 0.0f64;
    let mut gv_pco_w = 0.0f64;
    let mut gv_cf_pco = 0.0f64;
    let mut gv_ln_pco = 0.0f64;

    let mut geo_zstd = 0.0f64;
    let mut geo_bshf = 0.0f64;
    let mut geo_pco = 0.0f64;
    let mut pco_cnt = 0usize;
    let mut geo_lpcodecd = 0.0f64;
    let mut geo_lpcodec1 = 0.0f64;
    let mut wins_d = 0usize;
    let mut ties_d = 0usize;
    let mut losses_d = 0usize;

    for (di, ds) in datasets.iter().enumerate() {
        let raw_len = ds.arr.data.len();
        let bw = ds.arr.dtype.byte_width();
        let gw = gweights[di];

        let r_zstd = bench_zstd_raw(&ds.arr.data, 3);
        let r_bshf = bench_zstd_byte_shuffle(&ds.arr.data, bw, 3);
        let r_pco = bench_pco(&ds.arr.data, ds.arr.dtype, 8);

        let (bd, ed, dd, std_d) = run_lpcodecd_verified(
            &ds.arr.data,
            ds.arr.dtype,
            &ds.arr.shape,
            ds.nodata,
            num_threads,
        );

        let (b1, e1, d1, _st1) = run_prod_verified(
            &ds.arr.data,
            ds.arr.dtype,
            &ds.arr.shape,
            ds.nodata,
            lpcodec::Effort::Default,
            num_threads,
        );

        if bd < b1 {
            wins_d += 1;
        } else if bd == b1 {
            ties_d += 1;
        } else {
            losses_d += 1;
        }

        let rz = ratio(raw_len, r_zstd.bytes);
        let rb = ratio(raw_len, r_bshf.bytes);
        let rd = ratio(raw_len, bd);
        let r1 = ratio(raw_len, b1);
        let pct_diff = ((bd as f64 - b1 as f64) / (b1 as f64)) * 100.0;

        let pco_str = if let Some(ref p) = r_pco {
            let rp = ratio(raw_len, p.bytes);
            sum_pco_raw += raw_len;
            sum_pco += p.bytes;
            geo_pco += rp.ln();
            pco_cnt += 1;
            if gw > 0.0 {
                gv_pco_w += gw;
                gv_cf_pco += gw * (p.bytes as f64) / (raw_len.max(1) as f64);
                gv_ln_pco += gw * rp.ln();
            }
            format!("{rp:5.2}x")
        } else {
            "   n/a".into()
        };

        if gw > 0.0 {
            let rf = raw_len.max(1) as f64;
            gv_cf_zstd += gw * (r_zstd.bytes as f64) / rf;
            gv_cf_bshf += gw * (r_bshf.bytes as f64) / rf;
            gv_cf_d += gw * (bd as f64) / rf;
            gv_cf_1 += gw * (b1 as f64) / rf;
            gv_ln_zstd += gw * rz.ln();
            gv_ln_bshf += gw * rb.ln();
            gv_ln_d += gw * rd.ln();
            gv_ln_1 += gw * r1.ln();
        }

        sum_raw += raw_len;
        sum_zstd += r_zstd.bytes;
        sum_bshf += r_bshf.bytes;
        sum_lpcodecd += bd;
        sum_lpcodec1 += b1;
        encd_s += ed;
        decd_s += dd;
        enc1_s += e1;
        dec1_s += d1;

        geo_zstd += rz.ln();
        geo_bshf += rb.ln();
        geo_lpcodecd += rd.ln();
        geo_lpcodec1 += r1.ln();

        println!(
            "{:32} {:7} {:>8.1} | {:>5.2}x {:>6.2}x {:>6} | {:>7.2}x {:>7.2}x {:>+6.1}% {:>6.1} {:>6.1} {:12}",
            ds.meta.name,
            ds.arr.dtype.name(),
            raw_len as f64 / 1024.0,
            rz,
            rb,
            pco_str,
            rd,
            r1,
            pct_diff,
            (raw_len as f64 / 1e6) / ed.max(1e-9),
            (raw_len as f64 / 1e6) / dd.max(1e-9),
            std_d.chosen_plan.label(),
        );
    }

    let n = datasets.len().max(1) as f64;
    let tot_pct = ((sum_lpcodecd as f64 - sum_lpcodec1 as f64) / (sum_lpcodec1 as f64)) * 100.0;
    println!("{}", "-".repeat(130));
    println!(
        "{:32} {:7} {:>8.1} | {:>5.2}x {:>6.2}x {:>5.2}x | {:>7.2}x {:>7.2}x {:>+6.2}% {:>6.1} {:>6.1}",
        "TOTAL (weighted)",
        "",
        sum_raw as f64 / 1024.0,
        ratio(sum_raw, sum_zstd),
        ratio(sum_raw, sum_bshf),
        ratio(sum_pco_raw, sum_pco),
        ratio(sum_raw, sum_lpcodecd),
        ratio(sum_raw, sum_lpcodec1),
        tot_pct,
        (sum_raw as f64 / 1e6) / encd_s.max(1e-9),
        (sum_raw as f64 / 1e6) / decd_s.max(1e-9),
    );
    println!(
        "{:32} {:7} {:>8} | {:>5.2}x {:>6.2}x {:>5.2}x | {:>7.2}x {:>7.2}x",
        "GEOMEAN ratio",
        "",
        "",
        (geo_zstd / n).exp(),
        (geo_bshf / n).exp(),
        if pco_cnt > 0 {
            (geo_pco / pco_cnt as f64).exp()
        } else {
            0.0
        },
        (geo_lpcodecd / n).exp(),
        (geo_lpcodec1 / n).exp(),
    );
    if has_gvol {
        let gv_pct = ((gv_cf_d - gv_cf_1) / gv_cf_1.max(1e-12)) * 100.0;
        println!(
            "{:32} {:7} {:>8} | {:>5.2}x {:>6.2}x {:>5.2}x | {:>7.2}x {:>7.2}x {:>+6.2}%",
            "GLOBAL-VOL (storage)",
            "",
            "",
            1.0 / gv_cf_zstd.max(1e-12),
            1.0 / gv_cf_bshf.max(1e-12),
            if gv_pco_w > 0.0 {
                gv_pco_w / gv_cf_pco.max(1e-12)
            } else {
                0.0
            },
            1.0 / gv_cf_d.max(1e-12),
            1.0 / gv_cf_1.max(1e-12),
            gv_pct,
        );
        println!(
            "{:32} {:7} {:>8} | {:>5.2}x {:>6.2}x {:>5.2}x | {:>7.2}x {:>7.2}x",
            "GLOBAL-VOL (geomean)",
            "",
            "",
            gv_ln_zstd.exp(),
            gv_ln_bshf.exp(),
            if gv_pco_w > 0.0 {
                (gv_ln_pco / gv_pco_w).exp()
            } else {
                0.0
            },
            gv_ln_d.exp(),
            gv_ln_1.exp(),
        );
    }
    println!(
        "LPCodecD vs LPCodec1 lossless: {sum_lpcodecd} B vs {sum_lpcodec1} B ({tot_pct:+.2}%), record {wins_d}W / {ties_d}T / {losses_d}L | LPCodec1 speed: {:.1} enc / {:.1} dec MB/s",
        (sum_raw as f64 / 1e6) / enc1_s.max(1e-9),
        (sum_raw as f64 / 1e6) / dec1_s.max(1e-9),
    );
}

fn run_release_summary(
    scalar_datasets: &[LoadedDataset],
    complex_datasets: &[LoadedDataset],
    markdown_out: Option<&Path>,
) {
    use std::fmt::Write as _;

    let mut md = String::new();
    let scalar_raw: usize = scalar_datasets.iter().map(|d| d.arr.data.len()).sum();
    let complex_raw: usize = complex_datasets.iter().map(|d| d.arr.data.len()).sum();

    let mut zstd_bytes = 0usize;
    let mut zstd_enc_s = 0.0f64;
    let mut zstd_dec_s = 0.0f64;
    let mut zstd_geo = 0.0f64;

    let mut bshf_bytes = 0usize;
    let mut bshf_enc_s = 0.0f64;
    let mut bshf_dec_s = 0.0f64;
    let mut bshf_geo = 0.0f64;

    let mut pco_raw_sum = 0usize;
    let mut pco_bytes = 0usize;
    let mut pco_enc_s = 0.0f64;
    let mut pco_dec_s = 0.0f64;
    let mut pco_geo = 0.0f64;
    let mut pco_cnt = 0usize;

    for ds in scalar_datasets {
        let raw_len = ds.arr.data.len();
        let bw = ds.arr.dtype.byte_width();

        let rz = bench_zstd_raw(&ds.arr.data, 3);
        zstd_bytes += rz.bytes;
        zstd_enc_s += rz.encode_secs;
        zstd_dec_s += rz.decode_secs;
        zstd_geo += ratio(raw_len, rz.bytes).ln();

        let rb = bench_zstd_byte_shuffle(&ds.arr.data, bw, 3);
        bshf_bytes += rb.bytes;
        bshf_enc_s += rb.encode_secs;
        bshf_dec_s += rb.decode_secs;
        bshf_geo += ratio(raw_len, rb.bytes).ln();

        if let Some(rp) = bench_pco(&ds.arr.data, ds.arr.dtype, 8) {
            pco_raw_sum += raw_len;
            pco_bytes += rp.bytes;
            pco_enc_s += rp.encode_secs;
            pco_dec_s += rp.decode_secs;
            pco_geo += ratio(raw_len, rp.bytes).ln();
            pco_cnt += 1;
        }
    }

    let efforts = [
        ("Fast", lpcodec::Effort::Fast),
        ("Default", lpcodec::Effort::Default),
        ("Best", lpcodec::Effort::Best),
    ];

    let _ = writeln!(
        md,
        "### Pinned Corpus Benchmark Summary (`LPCodec1` Lossless, 100% Bit-Exact Verified)\n"
    );
    let _ = writeln!(md, "- **Runner / Host:** {}", host_specs_summary());
    let _ = writeln!(
        md,
        "- **Scalar suite:** {} arrays (`{:.1} MB` uncompressed) | **Complex suite:** {} arrays (`{:.1} MB` uncompressed)\n",
        scalar_datasets.len(),
        scalar_raw as f64 / 1e6,
        complex_datasets.len(),
        complex_raw as f64 / 1e6,
    );

    if !scalar_datasets.is_empty() {
        let n_sc = scalar_datasets.len() as f64;
        let _ = writeln!(
            md,
            "| Codec / Preset ({} scalar arrays) | Weighted Ratio | Geomean Ratio | 1T Enc / Dec (MB/s) | Auto-MT Enc / Dec (MB/s) | Encoded Bytes |",
            scalar_datasets.len()
        );
        let _ = writeln!(
            md,
            "| :--- | :---: | :---: | :---: | :---: | ---: |"
        );
        let _ = writeln!(
            md,
            "| Zstd-3 | `{:.2}x` | `{:.2}x` | {:.1} / {:.1} | — | {} |",
            ratio(scalar_raw, zstd_bytes),
            (zstd_geo / n_sc).exp(),
            (scalar_raw as f64 / 1e6) / zstd_enc_s.max(1e-9),
            (scalar_raw as f64 / 1e6) / zstd_dec_s.max(1e-9),
            zstd_bytes,
        );
        let _ = writeln!(
            md,
            "| ByteShuffle + Zstd-3 | `{:.2}x` | `{:.2}x` | {:.1} / {:.1} | — | {} |",
            ratio(scalar_raw, bshf_bytes),
            (bshf_geo / n_sc).exp(),
            (scalar_raw as f64 / 1e6) / bshf_enc_s.max(1e-9),
            (scalar_raw as f64 / 1e6) / bshf_dec_s.max(1e-9),
            bshf_bytes,
        );
        if pco_cnt > 0 {
            let pco_label = if pco_cnt == scalar_datasets.len() {
                "PCodec-8".to_string()
            } else {
                format!("PCodec-8 ({pco_cnt}/{} supported)", scalar_datasets.len())
            };
            let _ = writeln!(
                md,
                "| {} | `{:.2}x` | `{:.2}x` | {:.1} / {:.1} | — | {} |",
                pco_label,
                ratio(pco_raw_sum, pco_bytes),
                (pco_geo / pco_cnt as f64).exp(),
                (pco_raw_sum as f64 / 1e6) / pco_enc_s.max(1e-9),
                (pco_raw_sum as f64 / 1e6) / pco_dec_s.max(1e-9),
                pco_bytes,
            );
        }

        for (ename, eff) in efforts {
            let mut b_sum = 0usize;
            let mut geo = 0.0f64;
            let mut e1_s = 0.0f64;
            let mut d1_s = 0.0f64;
            let mut em_s = 0.0f64;
            let mut dm_s = 0.0f64;
            for ds in scalar_datasets {
                let raw_len = ds.arr.data.len();
                let (b1, e1, d1, _) =
                    run_prod_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, ds.nodata, eff, 1);
                let (bm, em, dm, _) =
                    run_prod_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, ds.nodata, eff, 0);
                assert_eq!(b1, bm, "thread-count byte mismatch on {}", ds.meta.name);
                b_sum += b1;
                geo += ratio(raw_len, b1).ln();
                e1_s += e1;
                d1_s += d1;
                em_s += em;
                dm_s += dm;
            }
            let bold = if ename == "Default" { "**" } else { "" };
            let _ = writeln!(
                md,
                "| {bold}LPCodec1 ({ename}){bold} | {bold}`{:.2}x`{bold} | {bold}`{:.2}x`{bold} | {bold}{:.1} / {:.1}{bold} | {bold}{:.1} / {:.1}{bold} | {} |",
                ratio(scalar_raw, b_sum),
                (geo / n_sc).exp(),
                (scalar_raw as f64 / 1e6) / e1_s.max(1e-9),
                (scalar_raw as f64 / 1e6) / d1_s.max(1e-9),
                (scalar_raw as f64 / 1e6) / em_s.max(1e-9),
                (scalar_raw as f64 / 1e6) / dm_s.max(1e-9),
                b_sum,
            );
        }
        let _ = writeln!(md);
    }

    if !complex_datasets.is_empty() {
        let mut cz_bytes = 0usize;
        let mut cb_bytes = 0usize;
        let mut cp_bytes = 0usize;
        let mut cp_raw = 0usize;
        let mut cl_bytes = 0usize;
        let mut ce1_s = 0.0f64;
        let mut cd1_s = 0.0f64;
        let mut cem_s = 0.0f64;
        let mut cdm_s = 0.0f64;

        for ds in complex_datasets {
            let raw_len = ds.arr.data.len();
            let bw = ds.arr.dtype.byte_width();
            cz_bytes += bench_zstd_raw(&ds.arr.data, 3).bytes;
            cb_bytes += bench_zstd_byte_shuffle(&ds.arr.data, bw, 3).bytes;
            if let Some(rp) = bench_pco(&ds.arr.data, ds.arr.dtype, 8) {
                cp_raw += raw_len;
                cp_bytes += rp.bytes;
            }
            let mut c_shape = ds.arr.shape.clone();
            c_shape.push(2);
            let (b1, e1, d1, _) = run_prod_verified(
                &ds.arr.data,
                ds.arr.dtype,
                &c_shape,
                ds.nodata,
                lpcodec::Effort::Default,
                1,
            );
            let (bm, em, dm, _) = run_prod_verified(
                &ds.arr.data,
                ds.arr.dtype,
                &c_shape,
                ds.nodata,
                lpcodec::Effort::Default,
                0,
            );
            assert_eq!(b1, bm);
            cl_bytes += b1;
            ce1_s += e1;
            cd1_s += d1;
            cem_s += em;
            cdm_s += dm;
        }

        let _ = writeln!(
            md,
            "| Complex Suite ({} arrays, `{:.1} MB`) | Zstd-3 | ByteShf + Zstd-3 | PCodec-8 (Int) | **LPCodec1 (Default)** | **1T Enc / Dec (MB/s)** | **Auto-MT Enc / Dec (MB/s)** |",
            complex_datasets.len(),
            complex_raw as f64 / 1e6,
        );
        let _ = writeln!(
            md,
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
        );
        let pco_c_str = if cp_raw > 0 {
            format!("`{:.2}x`", ratio(cp_raw, cp_bytes))
        } else {
            "—".to_string()
        };
        let _ = writeln!(
            md,
            "| Weighted Ratio / Throughput | `{:.2}x` | `{:.2}x` | {} | **`{:.2}x`** | **{:.1} / {:.1}** | **{:.1} / {:.1}** |",
            ratio(complex_raw, cz_bytes),
            ratio(complex_raw, cb_bytes),
            pco_c_str,
            ratio(complex_raw, cl_bytes),
            (complex_raw as f64 / 1e6) / ce1_s.max(1e-9),
            (complex_raw as f64 / 1e6) / cd1_s.max(1e-9),
            (complex_raw as f64 / 1e6) / cem_s.max(1e-9),
            (complex_raw as f64 / 1e6) / cdm_s.max(1e-9),
        );
    }

    print!("{md}");
    if let Some(out_path) = markdown_out {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).expect("create markdown output parent dir");
        }
        fs::write(out_path, &md).expect("write release benchmark markdown summary");
    }
}

fn run_profile(datasets: &[LoadedDataset], num_threads: usize) {
    println!(
        "\n=== LPCODEC1 PROFILE (Effort::Default, threads={}, {} datasets) ===",
        num_threads,
        datasets.len()
    );
    let mut tot_raw = 0usize;
    let mut tot_enc = 0usize;
    let mut tot_enc_s = 0.0f64;
    let mut tot_dec_s = 0.0f64;
    for ds in datasets {
        let raw_len = ds.arr.data.len();
        let (b1, e1, d1, st1) = run_prod_verified(
            &ds.arr.data,
            ds.arr.dtype,
            &ds.arr.shape,
            ds.nodata,
            lpcodec::Effort::Default,
            num_threads,
        );
        tot_raw += raw_len;
        tot_enc += b1;
        tot_enc_s += e1;
        tot_dec_s += d1;
        println!(
            "{:32} {:7} {:>8.1} KB | {:>6.2}x | {:>6.1} enc {:>6.1} dec MB/s | {}",
            ds.meta.name,
            ds.arr.dtype.name(),
            raw_len as f64 / 1024.0,
            ratio(raw_len, b1),
            (raw_len as f64 / 1e6) / e1.max(1e-9),
            (raw_len as f64 / 1e6) / d1.max(1e-9),
            st1.chosen_plan.label(),
        );
    }
    println!(
        "TOTAL: {:.1} MB -> {} bytes ({:.2}x) | {:.1} enc / {:.1} dec MB/s",
        tot_raw as f64 / 1e6,
        tot_enc,
        ratio(tot_raw, tot_enc),
        (tot_raw as f64 / 1e6) / tot_enc_s.max(1e-9),
        (tot_raw as f64 / 1e6) / tot_dec_s.max(1e-9),
    );
}

fn run_profile_d(datasets: &[LoadedDataset], num_threads: usize, lossy: bool) {
    let eff_threads = if num_threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        num_threads
    };
    println!(
        "\n=== LPCODECD PROFILE ({}, threads={}, {} datasets) ===",
        if lossy { "±0.25σ lossy" } else { "Lossless" },
        eff_threads,
        datasets.len()
    );
    let mut tot_raw = 0usize;
    let mut tot_enc = 0usize;
    let mut tot_enc_s = 0.0f64;
    let mut tot_dec_s = 0.0f64;
    for ds in datasets {
        let raw_len = ds.arr.data.len();
        let n_elems: usize = ds.arr.shape.iter().product();
        let mut cfg = EncodeConfig::lpcodecd_with_threads(eff_threads);
        cfg.nodata = ds.nodata;

        let t0 = Instant::now();
        let (enc, stats) = if !lossy {
            encode_array(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg)
                .expect("LPCodecD profile encode failed")
        } else if let Some(map) = ds.sigma_map.as_ref() {
            lpcodec_lab::encode_array_noise_sigma_map_with_policy(
                &ds.arr.data,
                ds.arr.dtype,
                &ds.arr.shape,
                &cfg,
                &map.le_bytes,
                &map.shape,
                0.5,
                lpcodec_lab::InvalidMapEntryPolicy::Lossless,
            )
            .expect("LPCodecD profile sigma-map encode failed")
        } else {
            let sig = ds
                .meta
                .standard_error
                .as_ref()
                .and_then(|s| s.sigma_scalar)
                .unwrap_or(1.0);
            cfg.tolerance = lpcodec_lab::Tolerance::from_noise_sigma(sig, 0.5);
            encode_array(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg)
                .expect("LPCodecD profile tol encode failed")
        };
        let ed = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let dec = lpcodec_lab::decode_array_with_threads(&enc, n_elems, eff_threads)
            .expect("LPCodecD profile decode failed");
        let dd = t1.elapsed().as_secs_f64();
        if !lossy {
            assert_eq!(dec.data, ds.arr.data);
        } else {
            assert_eq!(dec.data.len(), ds.arr.data.len());
        }

        tot_raw += raw_len;
        tot_enc += enc.len();
        tot_enc_s += ed;
        tot_dec_s += dd;
        println!(
            "{:32} {:7} {:>8.1} KB | {:>6.2}x | {:>6.1} enc {:>6.1} dec MB/s | {}",
            ds.meta.name,
            ds.arr.dtype.name(),
            raw_len as f64 / 1024.0,
            ratio(raw_len, enc.len()),
            (raw_len as f64 / 1e6) / ed.max(1e-9),
            (raw_len as f64 / 1e6) / dd.max(1e-9),
            stats.chosen_plan.label(),
        );
    }
    println!(
        "TOTAL: {:.1} MB -> {} bytes ({:.2}x) | {:.1} enc / {:.1} dec MB/s",
        tot_raw as f64 / 1e6,
        tot_enc,
        ratio(tot_raw, tot_enc),
        (tot_raw as f64 / 1e6) / tot_enc_s.max(1e-9),
        (tot_raw as f64 / 1e6) / tot_dec_s.max(1e-9),
    );
}

fn run_efforts_d(datasets: &[LoadedDataset]) {
    let mt_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let gweights = compute_global_volume_weights(datasets);
    let has_gvol = gweights.iter().any(|&w| w > 0.0);

    for lossy in [false, true] {
        println!(
            "\n=== LPCODECD EFFORT PRESETS ({}, {} datasets, MT={} threads) ===",
            if lossy { "±0.25σ Lossy" } else { "Lossless" },
            datasets.len(),
            mt_threads
        );
        println!(
            "{:16} {:>7} | {:>12} {:>8} {:>9} | {:>10} {:>10}",
            "Preset", "Threads", "Comp Bytes", "Pool CR", "GVol CR", "Enc MB/s", "Dec MB/s"
        );
        println!("{}", "-".repeat(82));

        let configs = [
            ("Fast (1T)", lpcodec_lab::Effort::Fast, 1usize),
            ("Default (1T)", lpcodec_lab::Effort::Default, 1usize),
            ("Best (1T)", lpcodec_lab::Effort::Best, 1usize),
            ("Fast (MT)", lpcodec_lab::Effort::Fast, mt_threads),
            ("Default (MT)", lpcodec_lab::Effort::Default, mt_threads),
            ("Best (MT)", lpcodec_lab::Effort::Best, mt_threads),
        ];

        for (label, effort, th) in configs {
            let mut tot_raw = 0usize;
            let mut tot_enc = 0usize;
            let mut tot_es = 0.0f64;
            let mut tot_ds = 0.0f64;
            let mut gv_cf = 0.0f64;

            for (di, ds) in datasets.iter().enumerate() {
                let raw_len = ds.arr.data.len();
                let n_elems: usize = ds.arr.shape.iter().product();
                let mut cfg = match effort {
                    lpcodec_lab::Effort::Fast => EncodeConfig::lpcodecd_fast(),
                    lpcodec_lab::Effort::Default => EncodeConfig::lpcodecd_default(),
                    lpcodec_lab::Effort::Best => EncodeConfig::lpcodecd_best(),
                };
                cfg.num_threads = th;
                cfg.nodata = ds.nodata;
                if lossy {
                    cfg.dither_mode = lpcodec_lab::DitherMode::Seeded([
                        0x4C50_4344,
                        di as u32,
                        0x2026_0001,
                        0,
                    ]);
                }

                let t0 = Instant::now();
                let (enc, _) = if !lossy {
                    encode_array(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg)
                        .expect("efforts-d lossless encode failed")
                } else if let Some(map) = ds.sigma_map.as_ref() {
                    lpcodec_lab::encode_array_noise_sigma_map_with_policy(
                        &ds.arr.data,
                        ds.arr.dtype,
                        &ds.arr.shape,
                        &cfg,
                        &map.le_bytes,
                        &map.shape,
                        0.5,
                        lpcodec_lab::InvalidMapEntryPolicy::Lossless,
                    )
                    .expect("efforts-d sigma-map encode failed")
                } else {
                    let sig = ds
                        .meta
                        .standard_error
                        .as_ref()
                        .and_then(|s| s.sigma_scalar)
                        .unwrap_or(1.0);
                    cfg.tolerance = lpcodec_lab::Tolerance::from_noise_sigma(sig, 0.5);
                    encode_array(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg)
                        .expect("efforts-d tol encode failed")
                };
                let ed = t0.elapsed().as_secs_f64();

                let t1 = Instant::now();
                let dec = lpcodec_lab::decode_array_with_threads(&enc, n_elems, th)
                    .expect("efforts-d decode failed");
                let dd = t1.elapsed().as_secs_f64();
                if !lossy {
                    assert_eq!(dec.data, ds.arr.data);
                } else {
                    assert_eq!(dec.data.len(), ds.arr.data.len());
                }

                tot_raw += raw_len;
                tot_enc += enc.len();
                tot_es += ed;
                tot_ds += dd;
                if has_gvol && raw_len > 0 {
                    gv_cf += gweights[di] * (enc.len() as f64 / raw_len as f64);
                }
            }

            let gv_cr = if has_gvol && gv_cf > 0.0 {
                1.0 / gv_cf
            } else {
                ratio(tot_raw, tot_enc)
            };
            println!(
                "{:16} {:>7} | {:>12} {:>7.2}x {:>8.2}x | {:>10.1} {:>10.1}",
                label,
                th,
                tot_enc,
                ratio(tot_raw, tot_enc),
                gv_cr,
                (tot_raw as f64 / 1e6) / tot_es.max(1e-9),
                (tot_raw as f64 / 1e6) / tot_ds.max(1e-9),
            );
        }
    }
}

fn run_pipe_bound(datasets: &[LoadedDataset]) {
    let mt_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    println!(
        "\n=== TRACK C AUDIT: ZERO-TABLE `PIPE` vs 1-BIT-GATED `KT-Rng16` & ORACLE H(R|d_bound) ({} datasets, {}T) ===",
        datasets.len(),
        mt_threads
    );
    println!(
        "{:14} {:>8} | {:>7} {:>7} {:>9} {:>9} {:>9} {:>9} | {:>9}",
        "Regime",
        "Subchunk",
        "PIPE%",
        "KTWin%",
        "Uncond H",
        "LPCodecD",
        "+KT-Rng16",
        "+OracleH",
        "ChunkSav%"
    );
    println!("{}", "-".repeat(106));

    for &(label, step_over_sigma) in &[
        ("±0.25σ (0.5σ)", 0.5f64),
        ("±0.50σ (1.0σ)", 1.0f64),
        ("±1.00σ (2.0σ)", 2.0f64),
        ("±2.00σ (4.0σ)", 4.0f64),
        ("±4.00σ (8.0σ)", 8.0f64),
    ] {
        for &sc_target in &[16384usize, 2048usize, 512usize] {
            let mut tot_chunk_bits = 0u64;
            let (_, audit) = lpcodec_lab::with_pipe_entropy_audit(|| {
                for (di, ds) in datasets.iter().enumerate() {
                    let mut cfg = EncodeConfig::lpcodecd_with_threads(mt_threads);
                    cfg.subchunk_target_elems = sc_target;
                    cfg.nodata = ds.nodata;
                    cfg.dither_mode = lpcodec_lab::DitherMode::Seeded([
                        0x5049_5045,
                        di as u32,
                        sc_target as u32,
                        0,
                    ]);
                    let (enc, _) = if let Some(map) = ds.sigma_map.as_ref() {
                        lpcodec_lab::encode_array_noise_sigma_map_with_policy(
                            &ds.arr.data,
                            ds.arr.dtype,
                            &ds.arr.shape,
                            &cfg,
                            &map.le_bytes,
                            &map.shape,
                            step_over_sigma,
                            lpcodec_lab::InvalidMapEntryPolicy::Lossless,
                        )
                        .expect("pipe-bound sigma-map encode failed")
                    } else {
                        let sig = ds
                            .meta
                            .standard_error
                            .as_ref()
                            .and_then(|s| s.sigma_scalar)
                            .unwrap_or(1.0);
                        cfg.tolerance =
                            lpcodec_lab::Tolerance::from_noise_sigma(sig, step_over_sigma);
                        encode_array(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg)
                            .expect("pipe-bound tol encode failed")
                    };
                    tot_chunk_bits += (enc.len() as u64) * 8;
                }
            });

            let ve = (audit.valid_elems.max(1)) as f64;
            let sc_cnt = (audit.subchunks.max(1)) as f64;
            let pipe_pct = 100.0 * (audit.pipe_chosen_tiles as f64) / sc_cnt;
            let kt_pct = 100.0 * (audit.kt_won_tiles as f64) / sc_cnt;
            let uncond_bpe = audit.uncond_shannon_res_bits / ve;
            let actual_bpe = (audit.actual_res_bits as f64) / ve;
            let kt_bpe = audit.gated_kt_res_bits / ve;
            let oracle_bpe = audit.gated_oracle_res_bits / ve;
            let net_res_sav_bits = (audit.actual_res_bits as f64) - audit.gated_kt_res_bits;
            let chunk_sav_pct = 100.0 * net_res_sav_bits / (tot_chunk_bits.max(1) as f64);

            println!(
                "{:14} {:>8} | {:>6.1}% {:>6.1}% {:>8.3}b {:>8.3}b {:>8.3}b {:>8.3}b | {:>+8.2}%",
                label,
                sc_target,
                pipe_pct,
                kt_pct,
                uncond_bpe,
                actual_bpe,
                kt_bpe,
                oracle_bpe,
                chunk_sav_pct,
            );
        }
    }
}

fn run_header_audit(datasets: &[LoadedDataset]) {
    for &sc_target in &[16384usize, 4096usize] {
        println!(
            "\n=== HEADER BIT-BUDGET AUDIT (subchunk_target_elems = {sc_target}) ==="
        );
        println!(
            "{:30} {:>5} | {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} | {:>6} {:>6}",
            "Dataset",
            "SCs",
            "Chunk",
            "Mode",
            "Float",
            "Pass",
            "Crnr",
            "KHdr",
            "HdrKB",
            "Hdr%",
            "Mask%"
        );
        println!("{}", "-".repeat(114));

        let mut tot = lpcodec_lab::BitBreakdown::default();
        for ds in datasets {
            let mut cfg = base_config(ds.nodata);
            cfg.subchunk_target_elems = sc_target;
            let (_, _, _, stats) =
                run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg);
            let b = &stats.bits;
            tot.add_assign(b);
            let total = b.total_bits().max(1) as f64;
            let hdr_bits = b.non_payload_header_bits();
            println!(
                "{:30} {:>5} | {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6.2} | {:>5.2}% {:>5.2}%",
                ds.meta.name,
                stats.num_subchunks,
                b.chunk_hdr_bits / 8,
                (b.sc_mode_bits + b.bg_meta_bits) / 8,
                b.float_meta_bits / 8,
                b.pass_hdr_bits / 8,
                b.corner_bits / 8,
                b.k_hdr_bits / 8,
                hdr_bits as f64 / 8192.0,
                hdr_bits as f64 * 100.0 / total,
                b.mask_bits as f64 * 100.0 / total,
            );
        }
        let total = tot.total_bits().max(1) as f64;
        let hdr_bits = tot.non_payload_header_bits();
        println!("{}", "-".repeat(114));
        println!(
            "{:30} {:>5} | {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6.2} | {:>5.2}% {:>5.2}%",
            "TOTAL (bytes in cols)",
            "",
            tot.chunk_hdr_bits / 8,
            (tot.sc_mode_bits + tot.bg_meta_bits) / 8,
            tot.float_meta_bits / 8,
            tot.pass_hdr_bits / 8,
            tot.corner_bits / 8,
            tot.k_hdr_bits / 8,
            hdr_bits as f64 / 8192.0,
            hdr_bits as f64 * 100.0 / total,
            tot.mask_bits as f64 * 100.0 / total,
        );
    }
}

fn run_entropy_ablation(datasets: &[LoadedDataset]) {
    println!(
        "\n=== ENTROPY CODER ABLATION (exact LPCodec residuals across {} datasets) ===",
        datasets.len()
    );
    println!(
        "{:28} {:7} | {:>6} {:>6} {:>6} {:>6} | {:>6} {:>6} {:>6} | {:>6} {:>6} | {:>7}",
        "Dataset",
        "Dtype",
        "Subexp",
        "EG(k)",
        "RiceE",
        "GolmE",
        "Sb/Rc",
        "Sb/Gl",
        "DHuff",
        "DepH0",
        "FulH0",
        "Sub-H0"
    );
    println!("{}", "-".repeat(124));

    let mut tot_raw = 0u64;
    let mut tot_other = 0u64;
    let mut tot_ent = lpcodec_lab::EntropyTotals::default();

    let mut geo_sub = 0.0f64;
    let mut geo_eg = 0.0f64;
    let mut geo_rice = 0.0f64;
    let mut geo_gol = 0.0f64;
    let mut geo_sr = 0.0f64;
    let mut geo_sg = 0.0f64;
    let mut geo_dh = 0.0f64;
    let mut geo_dh0 = 0.0f64;
    let mut geo_fh0 = 0.0f64;

    for ds in datasets {
        let cfg = base_config(ds.nodata);
        let (enc_bytes, ent) =
            lpcodec_lab::evaluate_entropy_coders(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg)
                .expect("entropy eval failed");
        let raw_bits = (ds.arr.data.len() as u64) * 8;
        let total_sub_bits = (enc_bytes as u64) * 8;
        // Non-residual bits (headers, masks, corners, raw fallback) held constant across coders.
        let other_bits = total_sub_bits.saturating_sub(ent.subexp_bits);

        let r_of = |res_bits: f64| -> f64 {
            let tot = (other_bits as f64) + res_bits;
            if tot <= 0.0 {
                0.0
            } else {
                (raw_bits as f64) / tot
            }
        };

        let r_sub = r_of(ent.subexp_bits as f64);
        let r_eg = r_of(ent.eg_bits as f64);
        let r_rice = r_of(ent.rice_esc_bits as f64);
        let r_gol = r_of(ent.golomb_esc_bits as f64);
        let r_sr = r_of(ent.hybrid_subexp_rice_bits as f64);
        let r_sg = r_of(ent.hybrid_subexp_golomb_bits as f64);
        let r_dh = r_of(ent.depth_huff_total_bits as f64);
        let r_dh0 = r_of(ent.depth_h0_bits);
        let r_fh0 = r_of(ent.full_h0_bits);

        let gap_bpe = if ent.num_symbols > 0 {
            ((ent.subexp_bits as f64) - ent.full_h0_bits) / (ent.num_symbols as f64)
        } else {
            0.0
        };

        tot_raw += raw_bits;
        tot_other += other_bits;
        tot_ent.add_assign(&ent);

        geo_sub += r_sub.ln();
        geo_eg += r_eg.ln();
        geo_rice += r_rice.ln();
        geo_gol += r_gol.ln();
        geo_sr += r_sr.ln();
        geo_sg += r_sg.ln();
        geo_dh += r_dh.ln();
        geo_dh0 += r_dh0.ln();
        geo_fh0 += r_fh0.ln();

        println!(
            "{:28} {:7} | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x | {:>+6.3}",
            ds.meta.name,
            ds.arr.dtype.name(),
            r_sub,
            r_eg,
            r_rice,
            r_gol,
            r_sr,
            r_sg,
            r_dh,
            r_dh0,
            r_fh0,
            gap_bpe,
        );
    }

    let n = datasets.len().max(1) as f64;
    let w_of = |res_bits: f64| -> f64 { (tot_raw as f64) / ((tot_other as f64) + res_bits) };
    let base_tot = (tot_other + tot_ent.subexp_bits) as f64;
    let pct_vs_sub = |res_bits: f64| -> f64 { (((tot_other as f64) + res_bits) / base_tot - 1.0) * 100.0 };
    let syms = tot_ent.num_symbols.max(1) as f64;

    println!("{}", "-".repeat(124));
    println!(
        "{:28} {:7} | {:>5.3}x {:>5.3}x {:>5.3}x {:>5.3}x | {:>5.3}x {:>5.3}x {:>5.3}x | {:>5.3}x {:>5.3}x | {:>+6.3}",
        "TOTAL (weighted)",
        "",
        w_of(tot_ent.subexp_bits as f64),
        w_of(tot_ent.eg_bits as f64),
        w_of(tot_ent.rice_esc_bits as f64),
        w_of(tot_ent.golomb_esc_bits as f64),
        w_of(tot_ent.hybrid_subexp_rice_bits as f64),
        w_of(tot_ent.hybrid_subexp_golomb_bits as f64),
        w_of(tot_ent.depth_huff_total_bits as f64),
        w_of(tot_ent.depth_h0_bits),
        w_of(tot_ent.full_h0_bits),
        ((tot_ent.subexp_bits as f64) - tot_ent.full_h0_bits) / syms,
    );
    println!(
        "{:28} {:7} | {:>5.3}x {:>5.3}x {:>5.3}x {:>5.3}x | {:>5.3}x {:>5.3}x {:>5.3}x | {:>5.3}x {:>5.3}x |",
        "GEOMEAN ratio",
        "",
        (geo_sub / n).exp(),
        (geo_eg / n).exp(),
        (geo_rice / n).exp(),
        (geo_gol / n).exp(),
        (geo_sr / n).exp(),
        (geo_sg / n).exp(),
        (geo_dh / n).exp(),
        (geo_dh0 / n).exp(),
        (geo_fh0 / n).exp(),
    );
    println!(
        "{:28} {:7} | {:>+5.2}% {:>+5.2}% {:>+5.2}% {:>+5.2}% | {:>+5.2}% {:>+5.2}% {:>+5.2}% | {:>+5.2}% {:>+5.2}% |",
        "Total bytes vs Subexp",
        "",
        0.0,
        pct_vs_sub(tot_ent.eg_bits as f64),
        pct_vs_sub(tot_ent.rice_esc_bits as f64),
        pct_vs_sub(tot_ent.golomb_esc_bits as f64),
        pct_vs_sub(tot_ent.hybrid_subexp_rice_bits as f64),
        pct_vs_sub(tot_ent.hybrid_subexp_golomb_bits as f64),
        pct_vs_sub(tot_ent.depth_huff_total_bits as f64),
        pct_vs_sub(tot_ent.depth_h0_bits),
        pct_vs_sub(tot_ent.full_h0_bits),
    );
    println!(
        "\nCoded symbols: {} across {} groups | Mean bits/sym above FullH0: Subexp {:+.3}, EG {:+.3}, Rice+Esc {:+.3}, Golomb+Esc {:+.3}, DepthHuff {:+.3}, DepthH0 {:+.3}",
        tot_ent.num_symbols,
        tot_ent.num_groups,
        ((tot_ent.subexp_bits as f64) - tot_ent.full_h0_bits) / syms,
        ((tot_ent.eg_bits as f64) - tot_ent.full_h0_bits) / syms,
        ((tot_ent.rice_esc_bits as f64) - tot_ent.full_h0_bits) / syms,
        ((tot_ent.golomb_esc_bits as f64) - tot_ent.full_h0_bits) / syms,
        ((tot_ent.depth_huff_total_bits as f64) - tot_ent.full_h0_bits) / syms,
        (tot_ent.depth_h0_bits - tot_ent.full_h0_bits) / syms,
    );
    println!(
        "Uncapped Rice(k) total ratio: {:.3}x ({:+.2}% vs Subexp; demonstrates heavy-tail blowup without escape)",
        w_of(tot_ent.rice_uncapped_bits as f64),
        pct_vs_sub(tot_ent.rice_uncapped_bits as f64),
    );
}

fn run_pair_ablation(datasets: &[LoadedDataset]) {
    // Part 1: Pure synthetic i.i.d. rounded continuous distributions (Gaussian & Laplace).
    println!("\n=== PART 1: SYNTHETIC i.i.d. CONTINUOUS DISTRIBUTIONS (200k samples/scale, bits/sample) ===");
    println!(
        "{:10} {:>6} | {:>6} {:>6} {:>6} | {:>6} {:>6} {:>6} | {:>6} {:>6} {:>6} | {:>7}",
        "Dist", "sigma", "H_true", "Subexp", "Rice16", "PHalfR", "PSumR", "PMort", "Q1Huff", "Q2IndH", "Q1_H0", "Q2-R16"
    );
    println!("{}", "-".repeat(104));

    let mut rng_state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u01 = || -> f64 {
        // xorshift64*
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        let x = rng_state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((x >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    };

    let n_syn = 200_000usize;
    let sigmas = [0.30, 0.50, 0.70, 1.00, 1.41, 2.00, 2.83, 4.00, 5.66, 8.00, 11.31, 16.00];

    for dist_name in ["Gaussian", "Laplace"] {
        for &sigma in &sigmas {
            let mut vals = Vec::with_capacity(n_syn);
            let mut freq = std::collections::HashMap::<i64, u64>::new();
            let mut i = 0;
            while i < n_syn {
                if dist_name == "Gaussian" {
                    let u1 = next_u01();
                    let u2 = next_u01();
                    let r = (-2.0 * u1.ln()).sqrt();
                    let theta = 2.0 * std::f64::consts::PI * u2;
                    let x0 = (sigma * r * theta.cos()).round() as i64;
                    let x1 = (sigma * r * theta.sin()).round() as i64;
                    vals.push(x0);
                    *freq.entry(x0).or_insert(0) += 1;
                    if vals.len() < n_syn {
                        vals.push(x1);
                        *freq.entry(x1).or_insert(0) += 1;
                    }
                    i += 2;
                } else {
                    // Laplace with std sigma => scale b = sigma / sqrt(2)
                    let b = sigma / std::f64::consts::SQRT_2;
                    let u = next_u01() - 0.5;
                    let x = (-b * u.signum() * (1.0 - 2.0 * u.abs()).ln()).round() as i64;
                    vals.push(x);
                    *freq.entry(x).or_insert(0) += 1;
                    i += 1;
                }
            }
            let nf = vals.len() as f64;
            let mut h_true = 0.0f64;
            for &c in freq.values() {
                let p = (c as f64) / nf;
                h_true += (c as f64) * (-p.log2());
            }
            let pt = lpcodec_lab::evaluate_pair_group(&vals, 16);
            let bpe = |b: f64| b / nf;
            println!(
                "{:10} {:>6.2} | {:>6.3} {:>6.3} {:>6.3} | {:>6.3} {:>6.3} {:>6.3} | {:>6.3} {:>6.3} {:>6.3} | {:>+7.3}",
                dist_name,
                sigma,
                bpe(h_true),
                bpe(pt.subexp_bits as f64),
                bpe(pt.rice16_bits as f64),
                bpe(pt.pair_half_rice_bits as f64),
                bpe(pt.pair_sum_rice_bits as f64),
                bpe(pt.pair_morton_subexp_bits as f64),
                bpe(pt.q1d_huff_bits as f64),
                bpe(pt.q2d_indep_huff_bits as f64),
                bpe(pt.q1d_h0_bits),
                bpe(pt.q2d_indep_huff_bits as f64) - bpe(pt.rice16_bits as f64),
            );
        }
    }

    // Part 2: All 30 real datasets (exact residual groups from LPCodec0/LPCodec1).
    println!("\n=== PART 2: PAIR-CODING & 1D/2D ENTROPY DECOMPOSITION ON REAL CORPUS ===");
    println!(
        "{:26} {:7} | {:>5} {:>5} {:>5} {:>5} | {:>5} {:>5} {:>5} | {:>5} {:>5} | {:>6} {:>6}",
        "Dataset",
        "Dtype",
        "LPCodec1",
        "+PHlf",
        "+PSum",
        "+PMrt",
        "Q1Huf",
        "Q2Ind",
        "Q1_H0",
        "Q2Jnt",
        "D2_H0",
        "Disc%",
        "Dep%"
    );
    println!("{}", "-".repeat(118));

    let mut tot_raw = 0u64;
    let mut tot_other = 0u64;
    let mut tot = lpcodec_lab::PairTotals::default();

    for ds in datasets {
        let cfg = base_config(ds.nodata);
        let (enc_bytes, pt) =
            lpcodec_lab::evaluate_pair_coders(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg)
                .expect("pair eval failed");
        let raw_bits = (ds.arr.data.len() as u64) * 8;
        let total_sub_bits = (enc_bytes as u64) * 8;
        let other_bits = total_sub_bits.saturating_sub(pt.subexp_bits);

        let r_of = |res_bits: f64| -> f64 { (raw_bits as f64) / ((other_bits as f64) + res_bits) };
        let lpcodec1_tot = (other_bits + pt.lpcodec1_hybrid_bits) as f64;
        // Pure marginal discretization gain (Q2D_IndepHuff vs LPCodec1) and pure pairwise dependence (Q2D_Joint_MM vs Q1D_H0).
        let disc_pct = (((other_bits as f64) + pt.q2d_indep_huff_bits as f64) / lpcodec1_tot - 1.0) * 100.0;
        let dep_pct = ((pt.q2d_joint_h0_mm_bits - pt.q1d_h0_bits) / lpcodec1_tot) * 100.0;

        tot_raw += raw_bits;
        tot_other += other_bits;
        tot.add_assign(&pt);

        println!(
            "{:26} {:7} | {:>4.2}x {:>4.2}x {:>4.2}x {:>4.2}x | {:>4.2}x {:>4.2}x {:>4.2}x | {:>4.2}x {:>4.2}x | {:>+5.2}% {:>+5.2}%",
            ds.meta.name,
            ds.arr.dtype.name(),
            r_of(pt.lpcodec1_hybrid_bits as f64),
            r_of(pt.hybrid_pair_half_bits as f64),
            r_of(pt.hybrid_pair_sum_bits as f64),
            r_of(pt.hybrid_pair_morton_bits as f64),
            r_of(pt.q1d_huff_bits as f64),
            r_of(pt.q2d_indep_huff_bits as f64),
            r_of(pt.q1d_h0_bits),
            r_of(pt.q2d_joint_h0_mm_bits),
            r_of(pt.depth2d_joint_h0_mm_bits),
            disc_pct,
            dep_pct,
        );
    }

    let w_of = |res_bits: f64| -> f64 { (tot_raw as f64) / ((tot_other as f64) + res_bits) };
    let base_lpcodec1 = (tot_other + tot.lpcodec1_hybrid_bits) as f64;
    let pct_vs_lpcodec1 = |res_bits: f64| -> f64 { (((tot_other as f64) + res_bits) / base_lpcodec1 - 1.0) * 100.0 };
    let syms = tot.num_symbols.max(1) as f64;

    println!("{}", "-".repeat(118));
    println!(
        "{:26} {:7} | {:>4.3}x {:>4.3}x {:>4.3}x {:>4.3}x | {:>4.3}x {:>4.3}x {:>4.3}x | {:>4.3}x {:>4.3}x |",
        "TOTAL (weighted)",
        "",
        w_of(tot.lpcodec1_hybrid_bits as f64),
        w_of(tot.hybrid_pair_half_bits as f64),
        w_of(tot.hybrid_pair_sum_bits as f64),
        w_of(tot.hybrid_pair_morton_bits as f64),
        w_of(tot.q1d_huff_bits as f64),
        w_of(tot.q2d_indep_huff_bits as f64),
        w_of(tot.q1d_h0_bits),
        w_of(tot.q2d_joint_h0_mm_bits),
        w_of(tot.depth2d_joint_h0_mm_bits),
    );
    println!(
        "{:26} {:7} | {:>+5.2}% {:>+5.2}% {:>+5.2}% {:>+5.2}% | {:>+5.2}% {:>+5.2}% {:>+5.2}% | {:>+5.2}% {:>+5.2}% |",
        "Bytes vs LPCodec1 (Sub/Rice16)",
        "",
        0.0,
        pct_vs_lpcodec1(tot.hybrid_pair_half_bits as f64),
        pct_vs_lpcodec1(tot.hybrid_pair_sum_bits as f64),
        pct_vs_lpcodec1(tot.hybrid_pair_morton_bits as f64),
        pct_vs_lpcodec1(tot.q1d_huff_bits as f64),
        pct_vs_lpcodec1(tot.q2d_indep_huff_bits as f64),
        pct_vs_lpcodec1(tot.q1d_h0_bits),
        pct_vs_lpcodec1(tot.q2d_joint_h0_mm_bits),
        pct_vs_lpcodec1(tot.depth2d_joint_h0_mm_bits),
    );
    println!(
        "\nDecomposed savings in bits/symbol (across {} symbols, {} groups):",
        tot.num_symbols, tot.num_groups
    );
    println!(
        "  1. Table-free pair codes vs LPCodec1: PairHalfRice {:+.4} b/s, PairSumRice {:+.4} b/s, PairMorton {:+.4} b/s",
        (tot.hybrid_pair_half_bits as f64 - tot.lpcodec1_hybrid_bits as f64) / syms,
        (tot.hybrid_pair_sum_bits as f64 - tot.lpcodec1_hybrid_bits as f64) / syms,
        (tot.hybrid_pair_morton_bits as f64 - tot.lpcodec1_hybrid_bits as f64) / syms,
    );
    println!(
        "  2. 1D discretization + shape gap (0-hdr): Q1D_Huff {:+.4} b/s, Q2D_IndepHuff {:+.4} b/s, Q1D_H0(rANS limit) {:+.4} b/s",
        (tot.q1d_huff_bits as f64 - tot.lpcodec1_hybrid_bits as f64) / syms,
        (tot.q2d_indep_huff_bits as f64 - tot.lpcodec1_hybrid_bits as f64) / syms,
        (tot.q1d_h0_bits - tot.lpcodec1_hybrid_bits as f64) / syms,
    );
    println!(
        "  3. Pure pair discretization gain (Q2D_IndepHuff - Q1D_Huff): {:+.4} b/s ({:+.2}% total bytes)",
        (tot.q2d_indep_huff_bits as f64 - tot.q1d_huff_bits as f64) / syms,
        (tot.q2d_indep_huff_bits as f64 - tot.q1d_huff_bits as f64) / base_lpcodec1 * 100.0,
    );
    println!(
        "  4. Pure adjacent-pair mutual information (Miller-Madow): Q2D_Joint - Q1D_H0 = {:+.4} b/s ({:+.2}%), Depth2D - Depth1D = {:+.4} b/s ({:+.2}%)",
        (tot.q2d_joint_h0_mm_bits - tot.q1d_h0_bits) / syms,
        (tot.q2d_joint_h0_mm_bits - tot.q1d_h0_bits) / base_lpcodec1 * 100.0,
        (tot.depth2d_joint_h0_mm_bits - tot.depth1d_h0_bits) / syms,
        (tot.depth2d_joint_h0_mm_bits - tot.depth1d_h0_bits) / base_lpcodec1 * 100.0,
    );
}

fn run_partition_ablation(datasets: &[LoadedDataset]) {
    println!("\n=== PART 1: PARTITIONED-k (SUB-SUB-CHUNKS FOR k) AT sc = 16384 ===");
    println!(
        "{:26} {:7} | {:>5} | {:>5} {:>5} {:>5} {:>5} | {:>5} {:>5} {:>5} {:>5} | {:>6}",
        "Dataset",
        "Dtype",
        "LPCodec1",
        "B64",
        "B128",
        "B256",
        "BAuto",
        "NoAZ",
        "PerCd",
        "Slc+B",
        "Tile",
        "Best%"
    );
    println!("{}", "-".repeat(112));

    let mut tot_raw = 0u64;
    let mut tot_other = 0u64;
    let mut tot = lpcodec_lab::PartitionTotals::default();
    let mut geo_lpcodec1 = 0.0f64;
    let mut geo_bauto = 0.0f64;
    let mut geo_percd = 0.0f64;
    let mut geo_slcb = 0.0f64;
    let mut geo_tile = 0.0f64;
    let mut geo_best = 0.0f64;

    for ds in datasets {
        let cfg = base_config(ds.nodata);
        let (enc_bytes, pt) =
            lpcodec_lab::evaluate_partition_coders(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg)
                .expect("partition eval failed");
        let raw_bits = (ds.arr.data.len() as u64) * 8;
        let total_lpcodec0_bits = (enc_bytes as u64) * 8;
        let other_bits = total_lpcodec0_bits.saturating_sub(pt.lpcodec0_layer_bits);

        let r_of = |layer_bits: u64| -> f64 { (raw_bits as f64) / ((other_bits + layer_bits) as f64) };
        let lpcodec1_tot = (other_bits + pt.lpcodec1_bits) as f64;
        let best_pct = (((other_bits + pt.best_block_or_tile_bits) as f64) / lpcodec1_tot - 1.0) * 100.0;

        let rl1 = r_of(pt.lpcodec1_bits);
        let rba = r_of(pt.block_auto_shared_bits);
        let rpc = r_of(pt.block_auto_per_coder_bits);
        let rsb = r_of(pt.slice_block_auto_bits);
        let rtl = r_of(pt.tile_auto_shared_bits);
        let rbt = r_of(pt.best_block_or_tile_bits);

        tot_raw += raw_bits;
        tot_other += other_bits;
        tot.add_assign(&pt);
        geo_lpcodec1 += rl1.ln();
        geo_bauto += rba.ln();
        geo_percd += rpc.ln();
        geo_slcb += rsb.ln();
        geo_tile += rtl.ln();
        geo_best += rbt.ln();

        println!(
            "{:26} {:7} | {:>4.2}x | {:>4.2}x {:>4.2}x {:>4.2}x {:>4.2}x | {:>4.2}x {:>4.2}x {:>4.2}x {:>4.2}x | {:>+5.2}%",
            ds.meta.name,
            ds.arr.dtype.name(),
            rl1,
            r_of(pt.fixed_block_bits[1]),
            r_of(pt.fixed_block_bits[2]),
            r_of(pt.fixed_block_bits[3]),
            rba,
            r_of(pt.block_auto_no_az_bits),
            rpc,
            rsb,
            rtl,
            best_pct,
        );
    }

    let n = datasets.len().max(1) as f64;
    let w_of = |layer_bits: u64| -> f64 { (tot_raw as f64) / ((tot_other + layer_bits) as f64) };
    let base_lpcodec1 = (tot_other + tot.lpcodec1_bits) as f64;
    let pct = |layer_bits: u64| -> f64 { (((tot_other + layer_bits) as f64) / base_lpcodec1 - 1.0) * 100.0 };

    println!("{}", "-".repeat(112));
    println!(
        "{:26} {:7} | {:>4.3}x | {:>4.3}x {:>4.3}x {:>4.3}x {:>4.3}x | {:>4.3}x {:>4.3}x {:>4.3}x {:>4.3}x | {:>+5.2}%",
        "TOTAL (weighted)",
        "",
        w_of(tot.lpcodec1_bits),
        w_of(tot.fixed_block_bits[1]),
        w_of(tot.fixed_block_bits[2]),
        w_of(tot.fixed_block_bits[3]),
        w_of(tot.block_auto_shared_bits),
        w_of(tot.block_auto_no_az_bits),
        w_of(tot.block_auto_per_coder_bits),
        w_of(tot.slice_block_auto_bits),
        w_of(tot.tile_auto_shared_bits),
        pct(tot.best_block_or_tile_bits),
    );
    println!(
        "{:26} {:7} | {:>4.3}x | {:>5} {:>5} {:>5} {:>4.3}x | {:>5} {:>4.3}x {:>4.3}x {:>4.3}x |",
        "GEOMEAN ratio",
        "",
        (geo_lpcodec1 / n).exp(),
        "",
        "",
        "",
        (geo_bauto / n).exp(),
        "",
        (geo_percd / n).exp(),
        (geo_slcb / n).exp(),
        (geo_tile / n).exp(),
    );
    println!(
        "{:26} {:7} | {:>+5.2}% | {:>+5.2}% {:>+5.2}% {:>+5.2}% {:>+5.2}% | {:>+5.2}% {:>+5.2}% {:>+5.2}% {:>+5.2}% | {:>+5.2}%",
        "Bytes vs LPCodec1",
        "",
        0.0,
        pct(tot.fixed_block_bits[1]),
        pct(tot.fixed_block_bits[2]),
        pct(tot.fixed_block_bits[3]),
        pct(tot.block_auto_shared_bits),
        pct(tot.block_auto_no_az_bits),
        pct(tot.block_auto_per_coder_bits),
        pct(tot.slice_block_auto_bits),
        pct(tot.tile_auto_shared_bits),
        pct(tot.best_block_or_tile_bits),
    );
    println!(
        "Fixed-B bytes vs LPCodec1: B32 {:+.2}%, B64 {:+.2}%, B128 {:+.2}%, B256 {:+.2}%, B512 {:+.2}%, B1024 {:+.2}% | TilePerCoder {:+.2}% | Best(Slc+B/Tile) {:.3}x (geo {:.3}x)",
        pct(tot.fixed_block_bits[0]),
        pct(tot.fixed_block_bits[1]),
        pct(tot.fixed_block_bits[2]),
        pct(tot.fixed_block_bits[3]),
        pct(tot.fixed_block_bits[4]),
        pct(tot.fixed_block_bits[5]),
        pct(tot.tile_auto_per_coder_bits),
        w_of(tot.best_block_or_tile_bits),
        (geo_best / n).exp(),
    );

    // Part 2: Decoupling LP sub-chunk size vs k sub-sub-chunk size!
    println!("\n=== PART 2: DECOUPLING LP SUB-CHUNK SIZE vs k SUB-SUB-CHUNK SIZE (30 datasets, 162.5 MB) ===");
    println!(
        "{:>10} | {:>8} {:>8} | {:>8} {:>8} | {:>8} {:>8} | {:>8} {:>8}",
        "sc_target",
        "LPCodec1 Wgt",
        "LPCodec1 Geo",
        "BAuto W",
        "BAuto G",
        "Slc+B W",
        "Slc+B G",
        "Tile W",
        "Tile G"
    );
    println!("{}", "-".repeat(92));
    for &sc_target in &[4096usize, 8192, 16384, 32768, 65536] {
        let mut s_raw = 0u64;
        let mut s_other = 0u64;
        let mut s_tot = lpcodec_lab::PartitionTotals::default();
        let mut g_l1 = 0.0f64;
        let mut g_ba = 0.0f64;
        let mut g_sb = 0.0f64;
        let mut g_tl = 0.0f64;
        for ds in datasets {
            let mut cfg = base_config(ds.nodata);
            cfg.subchunk_target_elems = sc_target;
            let (enc_bytes, pt) = lpcodec_lab::evaluate_partition_coders(
                &ds.arr.data,
                ds.arr.dtype,
                &ds.arr.shape,
                &cfg,
            )
            .expect("partition sc sweep failed");
            let raw_bits = (ds.arr.data.len() as u64) * 8;
            let other = ((enc_bytes as u64) * 8).saturating_sub(pt.lpcodec0_layer_bits);
            s_raw += raw_bits;
            s_other += other;
            s_tot.add_assign(&pt);
            g_l1 += ((raw_bits as f64) / ((other + pt.lpcodec1_bits) as f64)).ln();
            g_ba += ((raw_bits as f64) / ((other + pt.block_auto_shared_bits) as f64)).ln();
            g_sb += ((raw_bits as f64) / ((other + pt.slice_block_auto_bits) as f64)).ln();
            g_tl += ((raw_bits as f64) / ((other + pt.tile_auto_shared_bits) as f64)).ln();
        }
        let w = |b: u64| (s_raw as f64) / ((s_other + b) as f64);
        println!(
            "{:>10} | {:>7.3}x {:>7.3}x | {:>7.3}x {:>7.3}x | {:>7.3}x {:>7.3}x | {:>7.3}x {:>7.3}x",
            sc_target,
            w(s_tot.lpcodec1_bits),
            (g_l1 / n).exp(),
            w(s_tot.block_auto_shared_bits),
            (g_ba / n).exp(),
            w(s_tot.slice_block_auto_bits),
            (g_sb / n).exp(),
            w(s_tot.tile_auto_shared_bits),
            (g_tl / n).exp(),
        );
    }
}

#[derive(serde::Serialize)]
struct ParetoDatasetEntry {
    name: String,
    dtype: String,
    raw_bytes: usize,
    enc_bytes: usize,
    ratio: f64,
    enc_mb_s: f64,
    dec_mb_s: f64,
}

#[derive(serde::Serialize)]
struct ParetoPoint {
    id: String,
    label: String,
    group: String,
    n_datasets: usize,
    raw_bytes: usize,
    enc_bytes: usize,
    weighted_ratio: f64,
    geomean_ratio: f64,
    enc_mb_s: f64,
    dec_mb_s: f64,
    // Same metrics restricted to the 27 datasets supported by Pcodec (non-u8/i8) for apple-to-apple baseline comparison.
    pco27_weighted_ratio: f64,
    pco27_geomean_ratio: f64,
    pco27_enc_mb_s: f64,
    pco27_dec_mb_s: f64,
    datasets: Vec<ParetoDatasetEntry>,
}

fn eval_pareto_lpcodec1(
    id: &str,
    label: &str,
    group: &str,
    datasets: &[LoadedDataset],
    num_threads: usize,
    configure: impl Fn(&mut lpcodec::EncodeConfig, usize),
) -> ParetoPoint {
    let mut tot_raw = 0usize;
    let mut tot_enc = 0usize;
    let mut tot_enc_s = 0.0f64;
    let mut tot_dec_s = 0.0f64;
    let mut geo = 0.0f64;

    let mut p27_raw = 0usize;
    let mut p27_enc = 0usize;
    let mut p27_enc_s = 0.0f64;
    let mut p27_dec_s = 0.0f64;
    let mut p27_geo = 0.0f64;
    let mut p27_cnt = 0usize;

    let mut per_ds = Vec::with_capacity(datasets.len());

    for ds in datasets {
        let mut cfg = lpcodec::EncodeConfig {
            nodata: to_prod_nodata(ds.nodata),
            num_threads,
            ..lpcodec::EncodeConfig::default()
        };
        configure(&mut cfg, ds.arr.shape.len());

        let dtype = to_prod_dtype(ds.arr.dtype);
        let t0 = Instant::now();
        let (enc, _st) =
            lpcodec::encode_array(&ds.arr.data, dtype, &ds.arr.shape, &cfg).expect("lpcodec1 enc");
        let es = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let dec = lpcodec::decode_array_with_threads(&enc, 100_000_000, cfg.num_threads)
            .expect("lpcodec1 dec");
        let ds_t = t1.elapsed().as_secs_f64();
        assert_eq!(dec.data, ds.arr.data, "LPCodec1 mismatch on {}", ds.meta.name);

        let raw_len = ds.arr.data.len();
        let r = ratio(raw_len, enc.len());
        tot_raw += raw_len;
        tot_enc += enc.len();
        tot_enc_s += es;
        tot_dec_s += ds_t;
        geo += r.ln();

        if !matches!(ds.arr.dtype, Dtype::U8 | Dtype::I8) {
            p27_raw += raw_len;
            p27_enc += enc.len();
            p27_enc_s += es;
            p27_dec_s += ds_t;
            p27_geo += r.ln();
            p27_cnt += 1;
        }

        per_ds.push(ParetoDatasetEntry {
            name: ds.meta.name.clone(),
            dtype: ds.arr.dtype.name().to_string(),
            raw_bytes: raw_len,
            enc_bytes: enc.len(),
            ratio: r,
            enc_mb_s: (raw_len as f64 / 1e6) / es.max(1e-9),
            dec_mb_s: (raw_len as f64 / 1e6) / ds_t.max(1e-9),
        });
    }

    let n = datasets.len().max(1) as f64;
    let pt = ParetoPoint {
        id: id.to_string(),
        label: label.to_string(),
        group: group.to_string(),
        n_datasets: datasets.len(),
        raw_bytes: tot_raw,
        enc_bytes: tot_enc,
        weighted_ratio: ratio(tot_raw, tot_enc),
        geomean_ratio: (geo / n).exp(),
        enc_mb_s: (tot_raw as f64 / 1e6) / tot_enc_s.max(1e-9),
        dec_mb_s: (tot_raw as f64 / 1e6) / tot_dec_s.max(1e-9),
        pco27_weighted_ratio: ratio(p27_raw, p27_enc),
        pco27_geomean_ratio: if p27_cnt > 0 {
            (p27_geo / p27_cnt as f64).exp()
        } else {
            0.0
        },
        pco27_enc_mb_s: (p27_raw as f64 / 1e6) / p27_enc_s.max(1e-9),
        pco27_dec_mb_s: (p27_raw as f64 / 1e6) / p27_dec_s.max(1e-9),
        datasets: per_ds,
    };
    println!(
        "{:30} {:10} | {:>6.3}x {:>6.3}x | {:>6.1} {:>6.1} | (Pco-shared: {:>5.3}x / {:>5.3}x); {} encoded bytes",
        pt.label,
        pt.group,
        pt.weighted_ratio,
        pt.geomean_ratio,
        pt.enc_mb_s,
        pt.dec_mb_s,
        pt.pco27_weighted_ratio,
        pt.pco27_geomean_ratio,
        pt.enc_bytes,
    );
    pt
}

fn eval_pareto_lpcodec0(
    id: &str,
    label: &str,
    group: &str,
    datasets: &[LoadedDataset],
    configure: impl Fn(&mut EncodeConfig),
) -> ParetoPoint {
    let mut tot_raw = 0usize;
    let mut tot_enc = 0usize;
    let mut tot_enc_s = 0.0f64;
    let mut tot_dec_s = 0.0f64;
    let mut geo = 0.0f64;

    let mut p27_raw = 0usize;
    let mut p27_enc = 0usize;
    let mut p27_enc_s = 0.0f64;
    let mut p27_dec_s = 0.0f64;
    let mut p27_geo = 0.0f64;
    let mut p27_cnt = 0usize;

    let mut per_ds = Vec::with_capacity(datasets.len());
    for ds in datasets {
        let mut cfg = base_config(ds.nodata);
        configure(&mut cfg);
        let (enc_b, es, ds_t, _) =
            run_lpcodec_verified(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg);
        let raw_len = ds.arr.data.len();
        let r = ratio(raw_len, enc_b);
        tot_raw += raw_len;
        tot_enc += enc_b;
        tot_enc_s += es;
        tot_dec_s += ds_t;
        geo += r.ln();
        if !matches!(ds.arr.dtype, Dtype::U8 | Dtype::I8) {
            p27_raw += raw_len;
            p27_enc += enc_b;
            p27_enc_s += es;
            p27_dec_s += ds_t;
            p27_geo += r.ln();
            p27_cnt += 1;
        }
        per_ds.push(ParetoDatasetEntry {
            name: ds.meta.name.clone(),
            dtype: ds.arr.dtype.name().to_string(),
            raw_bytes: raw_len,
            enc_bytes: enc_b,
            ratio: r,
            enc_mb_s: (raw_len as f64 / 1e6) / es.max(1e-9),
            dec_mb_s: (raw_len as f64 / 1e6) / ds_t.max(1e-9),
        });
    }
    let n = datasets.len().max(1) as f64;
    let pt = ParetoPoint {
        id: id.to_string(),
        label: label.to_string(),
        group: group.to_string(),
        n_datasets: datasets.len(),
        raw_bytes: tot_raw,
        enc_bytes: tot_enc,
        weighted_ratio: ratio(tot_raw, tot_enc),
        geomean_ratio: (geo / n).exp(),
        enc_mb_s: (tot_raw as f64 / 1e6) / tot_enc_s.max(1e-9),
        dec_mb_s: (tot_raw as f64 / 1e6) / tot_dec_s.max(1e-9),
        pco27_weighted_ratio: ratio(p27_raw, p27_enc),
        pco27_geomean_ratio: if p27_cnt > 0 {
            (p27_geo / p27_cnt as f64).exp()
        } else {
            0.0
        },
        pco27_enc_mb_s: (p27_raw as f64 / 1e6) / p27_enc_s.max(1e-9),
        pco27_dec_mb_s: (p27_raw as f64 / 1e6) / p27_dec_s.max(1e-9),
        datasets: per_ds,
    };
    println!(
        "{:30} {:10} | {:>6.3}x {:>6.3}x | {:>6.1} {:>6.1} | (27-ds: {:>5.3}x / {:>5.3}x)",
        pt.label,
        pt.group,
        pt.weighted_ratio,
        pt.geomean_ratio,
        pt.enc_mb_s,
        pt.dec_mb_s,
        pt.pco27_weighted_ratio,
        pt.pco27_geomean_ratio,
    );
    pt
}

fn eval_pareto_baseline(
    id: &str,
    label: &str,
    datasets: &[LoadedDataset],
    run_one: impl Fn(&LoadedDataset) -> Option<baselines::BaselineResult>,
) -> ParetoPoint {
    let mut tot_raw = 0usize;
    let mut tot_enc = 0usize;
    let mut tot_enc_s = 0.0f64;
    let mut tot_dec_s = 0.0f64;
    let mut geo = 0.0f64;
    let mut cnt = 0usize;

    let mut p27_raw = 0usize;
    let mut p27_enc = 0usize;
    let mut p27_enc_s = 0.0f64;
    let mut p27_dec_s = 0.0f64;
    let mut p27_geo = 0.0f64;
    let mut p27_cnt = 0usize;

    let mut per_ds = Vec::new();
    for ds in datasets {
        if let Some(res) = run_one(ds) {
            let raw_len = ds.arr.data.len();
            let r = ratio(raw_len, res.bytes);
            tot_raw += raw_len;
            tot_enc += res.bytes;
            tot_enc_s += res.encode_secs;
            tot_dec_s += res.decode_secs;
            geo += r.ln();
            cnt += 1;
            if !matches!(ds.arr.dtype, Dtype::U8 | Dtype::I8) {
                p27_raw += raw_len;
                p27_enc += res.bytes;
                p27_enc_s += res.encode_secs;
                p27_dec_s += res.decode_secs;
                p27_geo += r.ln();
                p27_cnt += 1;
            }
            per_ds.push(ParetoDatasetEntry {
                name: ds.meta.name.clone(),
                dtype: ds.arr.dtype.name().to_string(),
                raw_bytes: raw_len,
                enc_bytes: res.bytes,
                ratio: r,
                enc_mb_s: (raw_len as f64 / 1e6) / res.encode_secs.max(1e-9),
                dec_mb_s: (raw_len as f64 / 1e6) / res.decode_secs.max(1e-9),
            });
        }
    }
    let pt = ParetoPoint {
        id: id.to_string(),
        label: label.to_string(),
        group: "baseline".to_string(),
        n_datasets: cnt,
        raw_bytes: tot_raw,
        enc_bytes: tot_enc,
        weighted_ratio: ratio(tot_raw, tot_enc),
        geomean_ratio: if cnt > 0 { (geo / cnt as f64).exp() } else { 0.0 },
        enc_mb_s: (tot_raw as f64 / 1e6) / tot_enc_s.max(1e-9),
        dec_mb_s: (tot_raw as f64 / 1e6) / tot_dec_s.max(1e-9),
        pco27_weighted_ratio: ratio(p27_raw, p27_enc),
        pco27_geomean_ratio: if p27_cnt > 0 {
            (p27_geo / p27_cnt as f64).exp()
        } else {
            0.0
        },
        pco27_enc_mb_s: (p27_raw as f64 / 1e6) / p27_enc_s.max(1e-9),
        pco27_dec_mb_s: (p27_raw as f64 / 1e6) / p27_dec_s.max(1e-9),
        datasets: per_ds,
    };
    println!(
        "{:30} {:10} | {:>6.3}x {:>6.3}x | {:>6.1} {:>6.1} | (Pco-shared: {:>5.3}x / {:>5.3}x)",
        pt.label,
        pt.group,
        pt.weighted_ratio,
        pt.geomean_ratio,
        pt.enc_mb_s,
        pt.dec_mb_s,
        pt.pco27_weighted_ratio,
        pt.pco27_geomean_ratio,
    );
    pt
}

fn run_pareto_sweep(datasets: &[LoadedDataset]) {
    let raw_mb: f64 = datasets.iter().map(|d| d.arr.data.len() as f64).sum::<f64>() / 1e6;
    println!(
        "\n=== FULL PARETO SWEEP (Ratio vs Encode/Decode MB/s, {} datasets, {:.1} MB) ===",
        datasets.len(),
        raw_mb
    );
    println!(
        "{:30} {:10} | {:>7} {:>7} | {:>6} {:>6} | {}",
        "Configuration", "Group", "WgtRat", "GeoRat", "EncMBs", "DecMBs", "Pco-shared"
    );
    println!("{}", "-".repeat(100));

    let mut points: Vec<ParetoPoint> = Vec::new();

    // 1. External baselines.
    points.push(eval_pareto_baseline("zstd3", "Zstd-3", datasets, |ds| {
        Some(bench_zstd_raw(&ds.arr.data, 3))
    }));
    points.push(eval_pareto_baseline("zstd9", "Zstd-9", datasets, |ds| {
        Some(bench_zstd_raw(&ds.arr.data, 9))
    }));
    points.push(eval_pareto_baseline(
        "bitshuf_zstd3",
        "BitShuf+Zstd-3",
        datasets,
        |ds| Some(bench_zstd_bit_shuffle(&ds.arr.data, ds.arr.dtype.byte_width(), 3)),
    ));
    points.push(eval_pareto_baseline(
        "byteshuf_zstd3",
        "ByteShuf+Zstd-3",
        datasets,
        |ds| Some(bench_zstd_byte_shuffle(&ds.arr.data, ds.arr.dtype.byte_width(), 3)),
    ));
    points.push(eval_pareto_baseline(
        "byteshuf_zstd9",
        "ByteShuf+Zstd-9",
        datasets,
        |ds| Some(bench_zstd_byte_shuffle(&ds.arr.data, ds.arr.dtype.byte_width(), 9)),
    ));
    points.push(eval_pareto_baseline("pco0", "Pcodec-0", datasets, |ds| {
        bench_pco(&ds.arr.data, ds.arr.dtype, 0)
    }));
    points.push(eval_pareto_baseline("pco8", "Pcodec-8", datasets, |ds| {
        bench_pco(&ds.arr.data, ds.arr.dtype, 8)
    }));

    // 2. Cumulative LPCodec1 single-threaded feature ladder (all emitting valid LPCodec1!).
    points.push(eval_pareto_lpcodec1(
        "ladder_0_min",
        "0. Minimal (C-ord, Subexp)",
        "ladder",
        datasets,
        1,
        |c, nd| {
            c.order_strategy = lpcodec::OrderStrategy::Fixed(lpcodec::DimPlan::identity(nd));
            c.enable_corr_aware_subchunk = false;
            c.enable_decimal_float = false;
            c.enable_sign_mag_float = false;
            c.enable_sparse_bg = false;
            c.enable_slice_k = false;
            c.enable_rice = false;
        },
    ));
    points.push(eval_pareto_lpcodec1(
        "ladder_1_order",
        "1. + Auto axis order",
        "ladder",
        datasets,
        1,
        |c, _| {
            c.order_strategy = lpcodec::OrderStrategy::GreedyForward;
            c.enable_corr_aware_subchunk = false;
            c.enable_decimal_float = false;
            c.enable_sign_mag_float = false;
            c.enable_sparse_bg = false;
            c.enable_slice_k = false;
            c.enable_rice = false;
        },
    ));
    points.push(eval_pareto_lpcodec1(
        "ladder_2_dec",
        "2. + DecimalScale float",
        "ladder",
        datasets,
        1,
        |c, _| {
            c.order_strategy = lpcodec::OrderStrategy::GreedyForward;
            c.enable_corr_aware_subchunk = false;
            c.enable_decimal_float = true;
            c.enable_sign_mag_float = false;
            c.enable_sparse_bg = false;
            c.enable_slice_k = false;
            c.enable_rice = false;
        },
    ));
    points.push(eval_pareto_lpcodec1(
        "ladder_3_sparse",
        "3. + SparseZero & DomBg",
        "ladder",
        datasets,
        1,
        |c, _| {
            c.order_strategy = lpcodec::OrderStrategy::GreedyForward;
            c.enable_corr_aware_subchunk = false;
            c.enable_decimal_float = true;
            c.enable_sign_mag_float = false;
            c.enable_sparse_bg = true;
            c.enable_slice_k = false;
            c.enable_rice = false;
        },
    ));
    points.push(eval_pareto_lpcodec1(
        "ladder_4_corrsc",
        "4. + Corr-aware subchunk",
        "ladder",
        datasets,
        1,
        |c, _| {
            c.order_strategy = lpcodec::OrderStrategy::GreedyForward;
            c.enable_corr_aware_subchunk = true;
            c.enable_decimal_float = true;
            c.enable_sign_mag_float = false;
            c.enable_sparse_bg = true;
            c.enable_slice_k = false;
            c.enable_rice = false;
        },
    ));
    points.push(eval_pareto_lpcodec1(
        "ladder_5_slicek",
        "5. + SliceK (First/Last)",
        "ladder",
        datasets,
        1,
        |c, _| {
            c.order_strategy = lpcodec::OrderStrategy::GreedyForward;
            c.enable_corr_aware_subchunk = true;
            c.enable_decimal_float = true;
            c.enable_sign_mag_float = false;
            c.enable_sparse_bg = true;
            c.enable_slice_k = true;
            c.enable_rice = false;
        },
    ));
    points.push(eval_pareto_lpcodec1(
        "ladder_6_rice",
        "6. + Rice16 hybrid",
        "ladder",
        datasets,
        1,
        |c, _| {
            c.enable_sign_mag_float = false;
        },
    ));
    points.push(eval_pareto_lpcodec1(
        "ladder_7_signmag",
        "7. + SignMag [LPCodec1 1T]",
        "ladder",
        datasets,
        1,
        |_, _| {},
    ));

    // 3. Effort presets (single-threaded 1T + multi-threaded MT).
    points.push(eval_pareto_lpcodec1(
        "effort_fast",
        "LPCodec1 Fast (1T)",
        "effort",
        datasets,
        1,
        |c, _| {
            c.order_strategy = lpcodec::OrderStrategy::GreedyCorr;
        },
    ));
    points.push(eval_pareto_lpcodec1(
        "effort_best",
        "LPCodec1 Best (1T)",
        "effort",
        datasets,
        1,
        |c, _| {
            c.order_strategy = lpcodec::OrderStrategy::Exhaustive;
        },
    ));
    points.push(eval_pareto_lpcodec1(
        "effort_fast_mt",
        "LPCodec1 Fast (MT)",
        "effort_mt",
        datasets,
        0,
        |c, _| {
            c.order_strategy = lpcodec::OrderStrategy::GreedyCorr;
        },
    ));
    points.push(eval_pareto_lpcodec1(
        "default_mt",
        "LPCodec1 Default (MT)",
        "effort_mt",
        datasets,
        0,
        |_, _| {},
    ));
    points.push(eval_pareto_lpcodec1(
        "effort_best_mt",
        "LPCodec1 Best (MT)",
        "effort_mt",
        datasets,
        0,
        |c, _| {
            c.order_strategy = lpcodec::OrderStrategy::Exhaustive;
        },
    ));

    // 4. Leave-one-out feature ablations from LPCodec1 Default (1T).
    points.push(eval_pareto_lpcodec1(
        "loo_no_order",
        "LOO: -AutoOrder (C-order)",
        "loo",
        datasets,
        1,
        |c, nd| c.order_strategy = lpcodec::OrderStrategy::Fixed(lpcodec::DimPlan::identity(nd)),
    ));
    points.push(eval_pareto_lpcodec1(
        "loo_no_dec",
        "LOO: -DecimalScale",
        "loo",
        datasets,
        1,
        |c, _| c.enable_decimal_float = false,
    ));
    points.push(eval_pareto_lpcodec1(
        "loo_no_signmag",
        "LOO: -SignSplitCenteredMag",
        "loo",
        datasets,
        1,
        |c, _| c.enable_sign_mag_float = false,
    ));
    points.push(eval_pareto_lpcodec1(
        "loo_no_sparse",
        "LOO: -SparseZero/DomBg",
        "loo",
        datasets,
        1,
        |c, _| c.enable_sparse_bg = false,
    ));
    points.push(eval_pareto_lpcodec1(
        "loo_no_corrsc",
        "LOO: -CorrAwareSC",
        "loo",
        datasets,
        1,
        |c, _| c.enable_corr_aware_subchunk = false,
    ));
    points.push(eval_pareto_lpcodec1(
        "loo_no_slicek",
        "LOO: -SliceK",
        "loo",
        datasets,
        1,
        |c, _| c.enable_slice_k = false,
    ));
    points.push(eval_pareto_lpcodec1(
        "loo_no_rice",
        "LOO: -Rice16 (Subexp only)",
        "loo",
        datasets,
        1,
        |c, _| c.enable_rice = false,
    ));

    // 5. Sub-chunk size sweep (1T).
    for &sc in &[4096usize, 8192, 32768, 65536] {
        points.push(eval_pareto_lpcodec1(
            &format!("sc_{sc}"),
            &format!("LPCodec1 sc={sc}"),
            "subchunk",
            datasets,
            1,
            move |c, _| c.subchunk_target_elems = sc,
        ));
    }

    // 6. Rejected/alternative LPCodec0 design points (for full context).
    points.push(eval_pareto_lpcodec0(
        "alt_q8",
        "Alt: LPCodec0 Q8 coefs",
        "rejected",
        datasets,
        |c| c.coef_shift = 8,
    ));
    points.push(eval_pareto_lpcodec0(
        "alt_freerun_kalman",
        "Alt: LPCodec0 FreeRunKalman",
        "rejected",
        datasets,
        |c| c.shadow_mode = ShadowMode::FreeRunKalman,
    ));
    points.push(eval_pareto_lpcodec0(
        "alt_kalman_ma1",
        "Alt: LPCodec0 Kalman MA1(Q4)",
        "rejected",
        datasets,
        |c| c.kalman_ma = KalmanMaMode::Ma1,
    ));

    let out_path = Path::new("docs/experiments/pareto_results.json");
    if let Some(parent) = out_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let json = serde_json::to_string_pretty(&points).expect("serialize pareto json");
    fs::write(out_path, json).expect("write pareto json");
    println!("\nSaved {} Pareto points to {}", points.len(), out_path.display());
}

fn run_efforts_matrix(datasets: &[LoadedDataset], num_threads: usize) {
    println!(
        "\n=== ORDER STRATEGY / EFFORT COMPARISON ({} datasets, {:.1} MB, threads={}, bit-exact verified) ===",
        datasets.len(),
        datasets.iter().map(|d| d.arr.data.len()).sum::<usize>() as f64 / 1e6,
        num_threads
    );
    println!(
        "{:30} {:10} | {:>7} {:>7} | {:>6} {:>6} | {}",
        "Configuration", "Group", "WgtRat", "GeoRat", "EncMBs", "DecMBs", "Pco-shared"
    );
    println!("{}", "-".repeat(100));
    eval_pareto_lpcodec1("fast", "Fast (GreedyCorr)", "effort", datasets, num_threads, |c, _| {
        c.order_strategy = lpcodec::OrderStrategy::GreedyCorr;
    });
    eval_pareto_lpcodec1(
        "default",
        "Default (GreedyForward)",
        "effort",
        datasets,
        num_threads,
        |c, _| {
            c.order_strategy = lpcodec::OrderStrategy::GreedyForward;
        },
    );
    eval_pareto_lpcodec1("best", "Best (Exhaustive)", "effort", datasets, num_threads, |c, _| {
        c.order_strategy = lpcodec::OrderStrategy::Exhaustive;
    });
}

fn verify_and_time_tolerance(
    ds: &LoadedDataset,
    tol: lpcodec::Tolerance,
) -> (usize, f64, f64, f64, f64) {
    let pd = to_prod_dtype(ds.arr.dtype);
    let nd = to_prod_nodata(ds.nodata);
    let cfg = lpcodec::EncodeConfig {
        nodata: nd,
        tolerance: tol,
        ..lpcodec::EncodeConfig::default()
    };
    let t0 = Instant::now();
    let (enc, _st) = lpcodec::encode_array(&ds.arr.data, pd, &ds.arr.shape, &cfg)
        .expect("tolerance encode failed");
    let enc_s = t0.elapsed().as_secs_f64();

    let n_elems: usize = ds.arr.shape.iter().product();
    let t1 = Instant::now();
    let dec = lpcodec::decode_array(&enc, n_elems).expect("tolerance decode failed");
    let dec_s = t1.elapsed().as_secs_f64();

    assert_eq!(dec.dtype, pd);
    assert_eq!(dec.shape, ds.arr.shape);

    // Exhaustively verify error bound & exact nodata/NaN/Inf preservation on EVERY element!
    let mut max_abs_err = 0.0f64;
    let mut max_rel_err = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut n_valid = 0u64;

    for i in 0..n_elems {
        let r0 = lpcodec::read_raw_element_checked(&ds.arr.data, pd, i).unwrap();
        let r1 = lpcodec::read_raw_element_checked(&dec.data, pd, i).unwrap();
        if nd.is_nodata_raw(pd, r0) {
            assert_eq!(r1, r0, "nodata mismatch on {} idx={}", ds.meta.name, i);
            continue;
        }
        if matches!(tol, lpcodec::Tolerance::Lossless) {
            assert_eq!(r1, r0, "lossless mismatch on {} idx={}", ds.meta.name, i);
            continue;
        }
        if pd.is_float() {
            let v0 = match pd {
                lpcodec::Dtype::F32 => f32::from_bits(r0 as u32) as f64,
                lpcodec::Dtype::F64 => f64::from_bits(r0),
                _ => 0.0,
            };
            let v1 = match pd {
                lpcodec::Dtype::F32 => f32::from_bits(r1 as u32) as f64,
                lpcodec::Dtype::F64 => f64::from_bits(r1),
                _ => 0.0,
            };
            if !v0.is_finite() {
                assert_eq!(r1, r0, "non-finite mismatch on {} idx={}", ds.meta.name, i);
                continue;
            }
            let err = (v1 - v0).abs();
            if err > max_abs_err {
                max_abs_err = err;
            }
            if v0 != 0.0 {
                let rel = err / v0.abs();
                if rel > max_rel_err {
                    max_rel_err = rel;
                }
            }
            sum_sq += err * err;
            n_valid += 1;
        } else {
            let err = if pd.is_unsigned_int() {
                r1.abs_diff(r0) as f64
            } else {
                let v0 = lpcodec::int_raw_to_signed(pd, r0) as i128;
                let v1 = lpcodec::int_raw_to_signed(pd, r1) as i128;
                (v1 - v0).abs() as f64
            };
            if err > max_abs_err {
                max_abs_err = err;
            }
            sum_sq += err * err;
            n_valid += 1;
        }
    }

    match tol {
        lpcodec::Tolerance::Absolute { max_error } => {
            assert!(
                max_abs_err <= max_error * (1.0 + 1e-12),
                "{}: max_abs_err {} exceeded bound {}",
                ds.meta.name,
                max_abs_err,
                max_error
            );
        }
        lpcodec::Tolerance::Relative { keepbits }
        | lpcodec::Tolerance::RelativeUnsignedZero { keepbits } => {
            let bound = 2.0_f64.powi(-(keepbits as i32) - 1) * (1.0 + 1e-6);
            assert!(
                max_rel_err <= bound,
                "{}: max_rel_err {} exceeded bound {}",
                ds.meta.name,
                max_rel_err,
                bound
            );
        }
        lpcodec::Tolerance::Lossless | lpcodec::Tolerance::LosslessUnsignedZero => {}
    }

    let rmse = if n_valid > 0 {
        (sum_sq / (n_valid as f64)).sqrt()
    } else {
        0.0
    };
    (enc.len(), enc_s, dec_s, max_abs_err, rmse)
}

/// Primary-source physical noise-floor calibration for each dataset:
/// returns `(regime_label, conservative_tol_0.5sigma, moderate_tol_1.0sigma)`.
pub(crate) fn physical_noise_tolerances(name: &str) -> (&'static str, lpcodec::Tolerance, lpcodec::Tolerance) {
    use lpcodec::Tolerance;
    match name {
        // Categorical / already noise-matched / already bit-groomed: keep Lossless at 0.5σ!
        "hls_s30_fmask_3d" | "esa_worldcover_2d" => (
            "Cat(mask)",
            Tolerance::Lossless,
            Tolerance::Lossless,
        ),
        "pco_airq_timestamp_1d" | "pco_airq_kafkats_1d" => (
            "Clock(exact)",
            Tolerance::Lossless,
            Tolerance::Lossless,
        ),
        "pco_airq_pm25_1d" | "pco_airq_p03_1d" => (
            "Count(i16)",
            Tolerance::Lossless,
            Tolerance::Absolute { max_error: 1.0 },
        ),
        "xiph_ed_audio_stereo_2d" | "xiph_ed_audio_mono_1d" => (
            "PCM16(dither)",
            Tolerance::Lossless,
            Tolerance::Absolute { max_error: 1.0 },
        ),
        "jason3_altitude_1d" => ("Matched(0.6)", Tolerance::Lossless, Tolerance::Lossless),
        "cmip6_ocean_thetao_bitround_4d" => (
            "Groomed(BR11)",
            Tolerance::Lossless,
            Tolerance::Relative { keepbits: 9 },
        ),
        "goes18_abi_radm_4d" => (
            "Add(σ=1.8)",
            Tolerance::Lossless,
            Tolerance::Absolute { max_error: 1.0 },
        ),
        "tessera_embeddings_4d" => (
            "Quant(i8)",
            Tolerance::Lossless,
            Tolerance::Absolute { max_error: 1.0 },
        ),
        // Additive over-scaled CF integers (int16/uint16/int32)
        "jason3_range_ocean_1d" => (
            "Add(σ=3829)",
            Tolerance::from_noise_sigma(3829.0, 0.5),
            Tolerance::from_noise_sigma(3829.0, 1.0),
        ),
        "jason3_waveforms_2d" => (
            "AddFlr(σ=15)",
            Tolerance::from_noise_sigma(15.0, 0.5),
            Tolerance::from_noise_sigma(15.0, 1.0),
        ),
        "aviris_cuprite_3d" | "hsi_indian_pines_3d" | "hsi_salinas_3d" | "hsi_paviau_3d" => (
            "Add(σ=14.5)",
            Tolerance::from_noise_sigma(14.5, 0.5),
            Tolerance::from_noise_sigma(14.5, 1.0),
        ),
        "silesia_mr_3d" | "silesia_xray_2d" => (
            "Add(σ=8.0)",
            Tolerance::from_noise_sigma(8.0, 0.5),
            Tolerance::from_noise_sigma(8.0, 1.0),
        ),
        "goes18_abi_limb_3d" => (
            "Add(σ=258)",
            Tolerance::from_noise_sigma(258.0, 0.5),
            Tolerance::from_noise_sigma(258.0, 1.0),
        ),
        "goes18_abi_rrqpe_3d" => (
            "Add(σ=65)",
            Tolerance::from_noise_sigma(65.0, 0.5),
            Tolerance::from_noise_sigma(65.0, 1.0),
        ),
        "hls_s30_ard_4d" | "hls_s30_sits_4d" | "hls_s30_sits_clear_4d" | "sentinel2_l2a_4d" => (
            "Add(σ=15DN)",
            Tolerance::from_noise_sigma(15.0, 0.5),
            Tolerance::from_noise_sigma(15.0, 1.0),
        ),
        "janelia_fibsem_3d" => (
            "Add(σ=3.6)",
            Tolerance::Absolute { max_error: 1.0 },
            Tolerance::Absolute { max_error: 2.0 },
        ),
        "openneuro_mri_t1w_3d" | "openneuro_fmri_bold_4d" => (
            "Add(σ=8.5)",
            Tolerance::from_noise_sigma(8.5, 0.5),
            Tolerance::from_noise_sigma(8.5, 1.0),
        ),
        "cells3d_confocal_4d" => (
            "ShotFlr(133)",
            Tolerance::from_noise_sigma(133.0, 0.5),
            Tolerance::from_noise_sigma(133.0, 1.0),
        ),
        // Additive floats (in-file uncertainty / physical precision)
        "cloudnet_radar_z_2d" => (
            "Add(0.15dBZ)",
            Tolerance::from_noise_sigma(0.15, 0.5),
            Tolerance::from_noise_sigma(0.15, 1.0),
        ),
        "tropomi_co_2d" => (
            "Add(9.8e-4)",
            Tolerance::from_noise_sigma(9.8e-4, 0.5),
            Tolerance::from_noise_sigma(9.8e-4, 1.0),
        ),
        "tropomi_co_qa_2d" => (
            "Add(0.01QA)",
            Tolerance::Absolute { max_error: 0.005 },
            Tolerance::Absolute { max_error: 0.01 },
        ),
        "tropomi_co_ak_3d" => (
            "Add(0.005)",
            Tolerance::from_noise_sigma(0.005, 0.5),
            Tolerance::from_noise_sigma(0.005, 1.0),
        ),
        "noaa_ssh_sla_3d" => (
            "Add(0.008m)",
            Tolerance::from_noise_sigma(0.008, 0.5),
            Tolerance::from_noise_sigma(0.008, 1.0),
        ),
        "cmip6_ocean_thetao_4d" => (
            "Add(0.004C)",
            Tolerance::from_noise_sigma(0.004, 0.5),
            Tolerance::from_noise_sigma(0.004, 1.0),
        ),
        "cris_fs_lwir_4d" => (
            "Add(NEdN=.072)",
            Tolerance::from_noise_sigma(0.072, 0.5),
            Tolerance::from_noise_sigma(0.072, 1.0),
        ),
        "cris_fs_swir_4d" => (
            "Add(NEdN=.0084)",
            Tolerance::from_noise_sigma(0.0084, 0.5),
            Tolerance::from_noise_sigma(0.0084, 1.0),
        ),
        "wb2_ifs_ens_5d" | "era5_u10_wind_3d" => (
            "Add(0.1m/s)",
            Tolerance::from_noise_sigma(0.1, 0.5),
            Tolerance::from_noise_sigma(0.1, 1.0),
        ),
        "era5_mslp_3d" => (
            "Add(2.0Pa)",
            Tolerance::from_noise_sigma(2.0, 0.5),
            Tolerance::from_noise_sigma(2.0, 1.0),
        ),
        "era5_sst_3d" => (
            "Add(0.02K)",
            Tolerance::from_noise_sigma(0.02, 0.5),
            Tolerance::from_noise_sigma(0.02, 1.0),
        ),
        "era5_precip_6hr_3d" => (
            "Add(1e-4m)",
            Tolerance::from_noise_sigma(1e-4, 0.5),
            Tolerance::from_noise_sigma(1e-4, 1.0),
        ),
        // Astrophysics observatories (in-file ERR / radiometer / Zeeman / shot noise)
        "ligo_gw150914_strain_1d" => (
            "Add(1.4e-22)",
            Tolerance::from_noise_sigma(1.4e-22, 0.5),
            Tolerance::from_noise_sigma(1.4e-22, 1.0),
        ),
        "wmap_cmb_healpix_1d" => (
            "Add(.061mK)",
            Tolerance::from_noise_sigma(0.061, 0.5),
            Tolerance::from_noise_sigma(0.061, 1.0),
        ),
        "chime_frb_waterfall_2d" => (
            "Add(10.4Jyms)",
            Tolerance::from_noise_sigma(10.4, 0.5),
            Tolerance::from_noise_sigma(10.4, 1.0),
        ),
        "jwst_smacs0723_nircam_3d" => (
            "Add(.002MJy)",
            Tolerance::from_noise_sigma(0.0020, 0.5),
            Tolerance::from_noise_sigma(0.0020, 1.0),
        ),
        "jwst_stephans_quintet_ifu_3d" => (
            "Add(12.2MJy)",
            Tolerance::from_noise_sigma(12.2, 0.5),
            Tolerance::from_noise_sigma(12.2, 1.0),
        ),
        "sdo_hmi_bvec_4d" => (
            "Add(10.0G)",
            Tolerance::from_noise_sigma(10.0, 0.5),
            Tolerance::from_noise_sigma(10.0, 1.0),
        ),
        // Multiplicative / constant-dB floats (lidar backscatter, SAR speckle, positive scales)
        "cloudnet_lidar_beta_2d" => (
            "Rel(0.5dB)",
            Tolerance::Relative { keepbits: 7 },
            Tolerance::Relative { keepbits: 5 },
        ),
        "sentinel1_rtc_4d" => (
            "Rel(SAR 1.5dB)",
            Tolerance::Relative { keepbits: 5 },
            Tolerance::Relative { keepbits: 4 },
        ),
        "tessera_scales_3d" => (
            "Rel(scale)",
            Tolerance::Relative { keepbits: 10 },
            Tolerance::Relative { keepbits: 7 },
        ),
        // Native-sigma expansion datasets (scalar fallback for dither / boundary studies)
        "tess_wasp18b_lc_1d" => (
            "Nat(12.6e-/s)",
            Tolerance::from_noise_sigma(12.63, 0.5),
            Tolerance::from_noise_sigma(12.63, 1.0),
        ),
        "argo_socean_temp_2d" => (
            "Nat(0.002C)",
            Tolerance::from_noise_sigma(0.002, 0.5),
            Tolerance::from_noise_sigma(0.002, 1.0),
        ),
        "argo_socean_psal_2d" => (
            "Nat(0.01PSU)",
            Tolerance::from_noise_sigma(0.01, 0.5),
            Tolerance::from_noise_sigma(0.01, 1.0),
        ),
        "desi_galaxy_spectra_2d" => (
            "Nat(IVAR)",
            Tolerance::from_noise_sigma(0.52, 0.5),
            Tolerance::from_noise_sigma(0.52, 1.0),
        ),
        "noaa_oisst_3d" => (
            "Nat(0.13C)",
            Tolerance::from_noise_sigma(13.0, 0.5),
            Tolerance::from_noise_sigma(13.0, 1.0),
        ),
        "itslive_glacier_vel_3d" => (
            "Nat(71m/yr)",
            Tolerance::from_noise_sigma(71.0, 0.5),
            Tolerance::from_noise_sigma(71.0, 1.0),
        ),
        "emdb_cryoem_map_3d" => (
            "Nat(halfmap)",
            Tolerance::from_noise_sigma(0.0052, 0.5),
            Tolerance::from_noise_sigma(0.0052, 1.0),
        ),
        _ => ("Lossless", Tolerance::Lossless, Tolerance::Lossless),
    }
}

fn sigma_source_label(ds: &LoadedDataset) -> String {
    match ds.meta.standard_error.as_ref() {
        Some(se) => match se.kind.as_str() {
            "companion_array" => "NativeMap".to_string(),
            "metadata_multiplicative" => "NativeMetaRel".to_string(),
            "matryoshka_weighted" => "MatryoshkaWt".to_string(),
            "empirical_per_slice" => "EstPerBand".to_string(),
            "empirical_multiplicative" => "EstRelSpeckle".to_string(),
            "empirical_scalar" => "EstScalar".to_string(),
            "exact_discrete" => "ExactDiscrete".to_string(),
            other => other.to_string(),
        },
        None => "Fallback".to_string(),
    }
}

fn is_native_sigma_dataset(ds: &LoadedDataset) -> bool {
    matches!(
        ds.meta.standard_error.as_ref().map(|s| s.kind.as_str()),
        Some("companion_array" | "metadata_multiplicative")
    )
}

/// Encode, decode, and exhaustively verify element-wise error bounds at `|x_hat - x| <= tol_sigma * sigma_i`
/// (`step_over_sigma = 2.0 * tol_sigma`). Returns `(enc_bytes, enc_s, dec_s, norm_rmse_over_sigma)`.
fn verify_and_time_sigma_tolerance(
    ds: &LoadedDataset,
    tol_sigma: f64,
) -> (usize, f64, f64, f64) {
    let pd = to_prod_dtype(ds.arr.dtype);
    let nd = to_prod_nodata(ds.nodata);

    if tol_sigma <= 0.0 {
        let (b, e, d, _, _) = verify_and_time_tolerance(ds, lpcodec::Tolerance::Lossless);
        return (b, e, d, 0.0);
    }

    let Some(se) = ds.meta.standard_error.as_ref() else {
        let (_, t025, t050) = physical_noise_tolerances(&ds.meta.name);
        let fallback_tol = if tol_sigma <= 0.25 { t025 } else { t050 };
        let (b, e, d, _, _) = verify_and_time_tolerance(ds, fallback_tol);
        return (b, e, d, 0.0);
    };

    if se.kind == "exact_discrete" || se.error_model == "exact" {
        let (b, e, d, _, _) = verify_and_time_tolerance(ds, lpcodec::Tolerance::Lossless);
        return (b, e, d, 0.0);
    }

    if let Some(map) = ds.sigma_map.as_ref() {
        let step_over_sigma = 2.0 * tol_sigma;
        let cfg = lpcodec::EncodeConfig {
            nodata: nd,
            ..lpcodec::EncodeConfig::default()
        };
        let t0 = Instant::now();
        let (enc, _st) = lpcodec::encode_array_noise_sigma_map_with_policy(
            &ds.arr.data,
            pd,
            &ds.arr.shape,
            &cfg,
            &map.le_bytes,
            &map.shape,
            step_over_sigma,
            lpcodec::InvalidMapEntryPolicy::Lossless,
        )
        .unwrap_or_else(|e| panic!("sigma-map encode failed on {}: {:?}", ds.meta.name, e));
        let enc_s = t0.elapsed().as_secs_f64();

        let n_elems: usize = ds.arr.shape.iter().product();
        let t1 = Instant::now();
        let dec = lpcodec::decode_array(&enc, n_elems).expect("sigma-map decode failed");
        let dec_s = t1.elapsed().as_secs_f64();

        assert_eq!(dec.dtype, pd);
        assert_eq!(dec.shape, ds.arr.shape);

        let same_shape = map.shape == ds.arr.shape;
        let d_rank = ds.arr.shape.len();
        let m_rank = map.shape.len();
        let mut data_strides = vec![1usize; d_rank];
        for ax in (0..d_rank.saturating_sub(1)).rev() {
            data_strides[ax] = data_strides[ax + 1] * ds.arr.shape[ax + 1];
        }
        let mut map_strides = vec![1usize; m_rank];
        for ax in (0..m_rank.saturating_sub(1)).rev() {
            map_strides[ax] = map_strides[ax + 1] * map.shape[ax + 1];
        }
        let offset_rank = d_rank - m_rank;

        let mut sum_norm_sq = 0.0f64;
        let mut n_norm = 0u64;

        for i in 0..n_elems {
            let r0 = lpcodec::read_raw_element_checked(&ds.arr.data, pd, i).unwrap();
            let r1 = lpcodec::read_raw_element_checked(&dec.data, pd, i).unwrap();
            if nd.is_nodata_raw(pd, r0) {
                assert_eq!(r1, r0, "nodata mismatch on {} idx={}", ds.meta.name, i);
                continue;
            }
            let sig_i = if same_shape {
                map.values[i]
            } else {
                let mut rem = i;
                let mut m_idx = 0usize;
                for ax in 0..d_rank {
                    let coord = rem / data_strides[ax];
                    rem %= data_strides[ax];
                    if ax >= offset_rank {
                        let m_ax = ax - offset_rank;
                        if map.shape[m_ax] > 1 {
                            m_idx += coord * map_strides[m_ax];
                        }
                    }
                }
                map.values[m_idx]
            };

            if !sig_i.is_finite() || sig_i <= 0.0 {
                assert_eq!(
                    r1, r0,
                    "invalid/zero sigma pixel not preserved losslessly on {} idx={}",
                    ds.meta.name, i
                );
                continue;
            }

            let bound = tol_sigma * sig_i;
            if pd.is_float() {
                let v0 = match pd {
                    lpcodec::Dtype::F32 => f32::from_bits(r0 as u32) as f64,
                    lpcodec::Dtype::F64 => f64::from_bits(r0),
                    _ => 0.0,
                };
                let v1 = match pd {
                    lpcodec::Dtype::F32 => f32::from_bits(r1 as u32) as f64,
                    lpcodec::Dtype::F64 => f64::from_bits(r1),
                    _ => 0.0,
                };
                if !v0.is_finite() {
                    assert_eq!(r1, r0, "non-finite mismatch on {} idx={}", ds.meta.name, i);
                    continue;
                }
                let err = (v1 - v0).abs();
                assert!(
                    err <= bound * (1.0 + 1e-12),
                    "{} idx={}: abs err {} exceeded {}*sigma bound {}",
                    ds.meta.name,
                    i,
                    err,
                    tol_sigma,
                    bound
                );
                let norm = err / sig_i;
                sum_norm_sq += norm * norm;
                n_norm += 1;
            } else {
                let err = if pd.is_unsigned_int() {
                    r1.abs_diff(r0) as f64
                } else {
                    let v0 = lpcodec::int_raw_to_signed(pd, r0) as i128;
                    let v1 = lpcodec::int_raw_to_signed(pd, r1) as i128;
                    (v1 - v0).abs() as f64
                };
                assert!(
                    err <= bound * (1.0 + 1e-12),
                    "{} idx={}: int err {} exceeded {}*sigma bound {}",
                    ds.meta.name,
                    i,
                    err,
                    tol_sigma,
                    bound
                );
                let norm = err / sig_i;
                sum_norm_sq += norm * norm;
                n_norm += 1;
            }
        }
        let norm_rmse = if n_norm > 0 {
            (sum_norm_sq / (n_norm as f64)).sqrt()
        } else {
            0.0
        };
        return (enc.len(), enc_s, dec_s, norm_rmse);
    }

    let sigma_scalar = se.sigma_scalar.unwrap_or(0.0);
    if sigma_scalar <= 0.0 || !sigma_scalar.is_finite() {
        let (b, e, d, _, _) = verify_and_time_tolerance(ds, lpcodec::Tolerance::Lossless);
        return (b, e, d, 0.0);
    }

    if se.error_model == "multiplicative" {
        let tol = lpcodec::Tolerance::relative_max_error(tol_sigma * sigma_scalar);
        let (b, e, d, _, _) = verify_and_time_tolerance(ds, tol);
        return (b, e, d, 0.0);
    }

    let tol = lpcodec::Tolerance::from_noise_sigma(sigma_scalar, 2.0 * tol_sigma);
    let (b, e, d, _, rmse) = verify_and_time_tolerance(ds, tol);
    (b, e, d, rmse / sigma_scalar)
}

/// Encode, decode, and exhaustively verify **`LPCodecD`** (`crates/lpcodec-lab`) at `|x_hat - x| <= tol_sigma * sigma_i`.
fn verify_and_time_lpcodecd_sigma_tolerance(
    ds: &LoadedDataset,
    tol_sigma: f64,
) -> (usize, f64, f64, f64) {
    let dt = ds.arr.dtype;
    let nd = ds.nodata;
    let n_elems: usize = ds.arr.shape.iter().product();

    if tol_sigma <= 0.0 {
        let mut cfg = EncodeConfig::lpcodecd_default();
        cfg.nodata = nd;
        let t0 = Instant::now();
        let (enc, _) = encode_array(&ds.arr.data, dt, &ds.arr.shape, &cfg).expect("LPCodecD ll encode");
        let enc_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let dec = decode_array(&enc, n_elems).expect("LPCodecD ll decode");
        let dec_s = t1.elapsed().as_secs_f64();
        assert_eq!(dec.data, ds.arr.data, "LPCodecD lossless mismatch on {}", ds.meta.name);
        return (enc.len(), enc_s, dec_s, 0.0);
    }

    let Some(se) = ds.meta.standard_error.as_ref() else {
        return verify_and_time_lpcodecd_sigma_tolerance(ds, 0.0);
    };
    if se.kind == "exact_discrete" || se.error_model == "exact" {
        return verify_and_time_lpcodecd_sigma_tolerance(ds, 0.0);
    }

    if let Some(map) = ds.sigma_map.as_ref() {
        let step_over_sigma = 2.0 * tol_sigma;
        let mut cfg = EncodeConfig::lpcodecd_default();
        cfg.nodata = nd;
        let t0 = Instant::now();
        let (enc, _) = lpcodec_lab::encode_array_noise_sigma_map_with_policy(
            &ds.arr.data,
            dt,
            &ds.arr.shape,
            &cfg,
            &map.le_bytes,
            &map.shape,
            step_over_sigma,
            lpcodec_lab::InvalidMapEntryPolicy::Lossless,
        )
        .unwrap_or_else(|e| panic!("LPCodecD sigma-map encode failed on {}: {:?}", ds.meta.name, e));
        let enc_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let dec = decode_array(&enc, n_elems).expect("LPCodecD sigma-map decode failed");
        let dec_s = t1.elapsed().as_secs_f64();
        assert_eq!(dec.dtype, dt);
        assert_eq!(dec.shape, ds.arr.shape);

        let same_shape = map.shape == ds.arr.shape;
        let d_rank = ds.arr.shape.len();
        let m_rank = map.shape.len();
        let mut data_strides = vec![1usize; d_rank];
        for ax in (0..d_rank.saturating_sub(1)).rev() {
            data_strides[ax] = data_strides[ax + 1] * ds.arr.shape[ax + 1];
        }
        let mut map_strides = vec![1usize; m_rank];
        for ax in (0..m_rank.saturating_sub(1)).rev() {
            map_strides[ax] = map_strides[ax + 1] * map.shape[ax + 1];
        }
        let offset_rank = d_rank - m_rank;

        let mut sum_norm_sq = 0.0f64;
        let mut n_norm = 0u64;
        for i in 0..n_elems {
            let r0 = lpcodec_lab::read_raw_element_checked(&ds.arr.data, dt, i).unwrap();
            let r1 = lpcodec_lab::read_raw_element_checked(&dec.data, dt, i).unwrap();
            if nd.is_nodata_raw(dt, r0) {
                assert_eq!(r1, r0, "LPCodecD nodata mismatch on {} idx={}", ds.meta.name, i);
                continue;
            }
            let sig_i = if same_shape {
                map.values[i]
            } else {
                let mut rem = i;
                let mut m_idx = 0usize;
                for ax in 0..d_rank {
                    let coord = rem / data_strides[ax];
                    rem %= data_strides[ax];
                    if ax >= offset_rank {
                        let m_ax = ax - offset_rank;
                        if map.shape[m_ax] > 1 {
                            m_idx += coord * map_strides[m_ax];
                        }
                    }
                }
                map.values[m_idx]
            };
            if !sig_i.is_finite() || sig_i <= 0.0 {
                assert_eq!(r1, r0, "LPCodecD zero-sigma pixel mismatch on {} idx={}", ds.meta.name, i);
                continue;
            }
            let bound = tol_sigma * sig_i;
            if dt.is_float() {
                let v0 = lpcodec_lab::raw_float_to_f64(dt, r0);
                let v1 = lpcodec_lab::raw_float_to_f64(dt, r1);
                if !v0.is_finite() {
                    assert_eq!(r1, r0, "LPCodecD non-finite mismatch on {} idx={}", ds.meta.name, i);
                    continue;
                }
                let err = (v1 - v0).abs();
                assert!(
                    err <= bound * (1.0 + 1e-12),
                    "LPCodecD {} idx={}: abs err {} > {}",
                    ds.meta.name,
                    i,
                    err,
                    bound
                );
                let norm = err / sig_i;
                sum_norm_sq += norm * norm;
                n_norm += 1;
            } else {
                let err = if dt.is_unsigned_int() {
                    r1.abs_diff(r0) as f64
                } else {
                    (lpcodec_lab::int_raw_to_signed(dt, r1) as i128
                        - lpcodec_lab::int_raw_to_signed(dt, r0) as i128)
                        .abs() as f64
                };
                assert!(
                    err <= bound * (1.0 + 1e-12),
                    "LPCodecD {} idx={}: int err {} > {}",
                    ds.meta.name,
                    i,
                    err,
                    bound
                );
                let norm = err / sig_i;
                sum_norm_sq += norm * norm;
                n_norm += 1;
            }
        }
        let norm_rmse = if n_norm > 0 {
            (sum_norm_sq / (n_norm as f64)).sqrt()
        } else {
            0.0
        };
        return (enc.len(), enc_s, dec_s, norm_rmse);
    }

    let sigma_scalar = se.sigma_scalar.unwrap_or(0.0);
    if sigma_scalar <= 0.0 || !sigma_scalar.is_finite() {
        return verify_and_time_lpcodecd_sigma_tolerance(ds, 0.0);
    }

    let mut cfg = EncodeConfig::lpcodecd_default();
    cfg.nodata = nd;
    let is_mult = se.error_model == "multiplicative";
    cfg.tolerance = if is_mult {
        lpcodec_lab::Tolerance::relative_max_error(tol_sigma * sigma_scalar)
    } else {
        lpcodec_lab::Tolerance::from_noise_sigma(sigma_scalar, 2.0 * tol_sigma)
    };
    let t0 = Instant::now();
    let (enc, _) = encode_array(&ds.arr.data, dt, &ds.arr.shape, &cfg).expect("LPCodecD tol encode");
    let enc_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let dec = decode_array(&enc, n_elems).expect("LPCodecD tol decode");
    let dec_s = t1.elapsed().as_secs_f64();

    let rel_bound = cfg.tolerance.effective_max_rel_error(dt).unwrap_or(0.0);
    let abs_bound = tol_sigma * sigma_scalar;
    let mut sum_sq = 0.0f64;
    let mut n_val = 0u64;
    for i in 0..n_elems {
        let r0 = lpcodec_lab::read_raw_element_checked(&ds.arr.data, dt, i).unwrap();
        let r1 = lpcodec_lab::read_raw_element_checked(&dec.data, dt, i).unwrap();
        if nd.is_nodata_raw(dt, r0) {
            assert_eq!(r1, r0, "LPCodecD nodata mismatch on {} idx={}", ds.meta.name, i);
            continue;
        }
        if dt.is_float() {
            let v0 = lpcodec_lab::raw_float_to_f64(dt, r0);
            let v1 = lpcodec_lab::raw_float_to_f64(dt, r1);
            if !v0.is_finite() {
                assert_eq!(r1, r0);
                continue;
            }
            let err = (v1 - v0).abs();
            if is_mult {
                if v0 != 0.0 {
                    assert!(
                        err / v0.abs() <= rel_bound * (1.0 + 1e-6),
                        "LPCodecD {} idx={}: rel err {} > {}",
                        ds.meta.name,
                        i,
                        err / v0.abs(),
                        rel_bound
                    );
                }
            } else {
                assert!(
                    err <= abs_bound * (1.0 + 1e-12),
                    "LPCodecD {} idx={}: abs err {} > {}",
                    ds.meta.name,
                    i,
                    err,
                    abs_bound
                );
                sum_sq += err * err;
                n_val += 1;
            }
        } else {
            let err = if dt.is_unsigned_int() {
                r1.abs_diff(r0) as f64
            } else {
                (lpcodec_lab::int_raw_to_signed(dt, r1) as i128
                    - lpcodec_lab::int_raw_to_signed(dt, r0) as i128)
                    .abs() as f64
            };
            assert!(err <= abs_bound * (1.0 + 1e-12));
            sum_sq += err * err;
            n_val += 1;
        }
    }
    let norm_rmse = if !is_mult && n_val > 0 {
        (sum_sq / (n_val as f64)).sqrt() / sigma_scalar
    } else {
        0.0
    };
    (enc.len(), enc_s, dec_s, norm_rmse)
}

/// Evaluate `LPCodec1` at the approximate VQ-LPCodec crossover threshold (`vq_crossover_max_error`).
fn verify_and_time_vq_crossover_lpcodec1(ds: &LoadedDataset) -> (usize, f64, f64) {
    let Some(se) = ds.meta.standard_error.as_ref() else {
        let (b, e, d, _) = verify_and_time_sigma_tolerance(ds, 0.0);
        return (b, e, d);
    };
    let vq_emax = se.vq_crossover_max_error.unwrap_or(0.0);
    if vq_emax <= 0.0 || !vq_emax.is_finite() {
        let (b, e, d, _) = verify_and_time_sigma_tolerance(ds, 0.0);
        return (b, e, d);
    }
    let vq_mult = se.vq_crossover_sigma_mult.unwrap_or(0.0);
    if ds.sigma_map.is_some() && vq_mult > 0.0 {
        let (b, e, d, _) = verify_and_time_sigma_tolerance(ds, vq_mult);
        return (b, e, d);
    }
    let sig_s = se.sigma_scalar.unwrap_or(0.0);
    if se.kind != "exact_discrete" && se.error_model != "exact" && sig_s > 0.0 {
        let (b, e, d, _) = verify_and_time_sigma_tolerance(ds, vq_emax / sig_s);
        return (b, e, d);
    }
    let tol = if se.error_model == "multiplicative" {
        lpcodec::Tolerance::relative_max_error(vq_emax)
    } else {
        lpcodec::Tolerance::Absolute { max_error: vq_emax }
    };
    let (b, e, d, _, _) = verify_and_time_tolerance(ds, tol);
    (b, e, d)
}

/// Evaluate `LPCodecD` at the approximate VQ-LPCodec crossover threshold (`vq_crossover_max_error`).
fn verify_and_time_vq_crossover_lpcodecd(ds: &LoadedDataset) -> (usize, f64, f64) {
    let Some(se) = ds.meta.standard_error.as_ref() else {
        let (b, e, d, _) = verify_and_time_lpcodecd_sigma_tolerance(ds, 0.0);
        return (b, e, d);
    };
    let vq_emax = se.vq_crossover_max_error.unwrap_or(0.0);
    if vq_emax <= 0.0 || !vq_emax.is_finite() {
        let (b, e, d, _) = verify_and_time_lpcodecd_sigma_tolerance(ds, 0.0);
        return (b, e, d);
    }
    let vq_mult = se.vq_crossover_sigma_mult.unwrap_or(0.0);
    if ds.sigma_map.is_some() && vq_mult > 0.0 {
        let (b, e, d, _) = verify_and_time_lpcodecd_sigma_tolerance(ds, vq_mult);
        return (b, e, d);
    }
    let sig_s = se.sigma_scalar.unwrap_or(0.0);
    if se.kind != "exact_discrete" && se.error_model != "exact" && sig_s > 0.0 {
        let (b, e, d, _) = verify_and_time_lpcodecd_sigma_tolerance(ds, vq_emax / sig_s);
        return (b, e, d);
    }

    // Continuous array stored as pre-quantized / embedding grid (`tessera_embeddings_4d`, `cmip6_ocean_thetao_bitround_4d`).
    let dt = ds.arr.dtype;
    let nd = ds.nodata;
    let n_elems: usize = ds.arr.shape.iter().product();
    let mut cfg = EncodeConfig::lpcodecd_default();
    cfg.nodata = nd;
    cfg.tolerance = lpcodec_lab::Tolerance::Absolute { max_error: vq_emax };

    let t0 = Instant::now();
    let (enc, _) =
        encode_array(&ds.arr.data, dt, &ds.arr.shape, &cfg).expect("LPCodecD VQ-Xovr encode");
    let enc_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let dec = decode_array(&enc, n_elems).expect("LPCodecD VQ-Xovr decode");
    let dec_s = t1.elapsed().as_secs_f64();

    for i in 0..n_elems {
        let r0 = lpcodec_lab::read_raw_element_checked(&ds.arr.data, dt, i).unwrap();
        let r1 = lpcodec_lab::read_raw_element_checked(&dec.data, dt, i).unwrap();
        if nd.is_nodata_raw(dt, r0) {
            assert_eq!(r1, r0, "LPCodecD VQ-Xovr nodata mismatch on {} idx={}", ds.meta.name, i);
            continue;
        }
        if dt.is_float() {
            let v0 = lpcodec_lab::raw_float_to_f64(dt, r0);
            let v1 = lpcodec_lab::raw_float_to_f64(dt, r1);
            if !v0.is_finite() {
                assert_eq!(r1, r0);
                continue;
            }
            assert!(
                (v1 - v0).abs() <= vq_emax * (1.0 + 1e-12),
                "LPCodecD VQ-Xovr {} idx={}: abs err {} > {}",
                ds.meta.name,
                i,
                (v1 - v0).abs(),
                vq_emax
            );
        } else {
            let err = if dt.is_unsigned_int() {
                r1.abs_diff(r0) as f64
            } else {
                (lpcodec_lab::int_raw_to_signed(dt, r1) as i128
                    - lpcodec_lab::int_raw_to_signed(dt, r0) as i128)
                    .abs() as f64
            };
            assert!(
                err <= vq_emax * (1.0 + 1e-12),
                "LPCodecD VQ-Xovr {} idx={}: int err {} > {}",
                ds.meta.name,
                i,
                err,
                vq_emax
            );
        }
    }
    (enc.len(), enc_s, dec_s)
}

fn run_tolerance_benchmark(datasets: &[LoadedDataset], json_out: Option<&Path>) {
    let raw_mb_hdr = datasets.iter().map(|d| d.arr.data.len()).sum::<usize>() as f64 / 1e6;
    let n_native = datasets.iter().filter(|d| is_native_sigma_dataset(d)).count();
    let n_complex = datasets.iter().filter(|d| d.arr.is_complex).count();
    println!(
        "\n=== STANDARD-ERROR, VQ-CROSSOVER & GLOBAL-VOLUME BENCHMARK: LPCodecD vs LPCodec1 ({} arrays: {} scalar + {} complex, {} native-σ, {:.1} MB) ===",
        datasets.len(),
        datasets.len() - n_complex,
        n_complex,
        n_native,
        raw_mb_hdr
    );
    println!(
        "Tiers: Lossless | ±0.25σ (+1.0% RMS) | ±0.50σ (+4.1% RMS) | ±1.00σ (+15.5% RMS) | VQ-Xovr (max(2σ, 1.5·σ_innov), ~1 b/el VQ-LPCodec crossover)"
    );
    println!(
        "Every element verified on BOTH codecs: exact nodata/NaN/Inf + strict |x_hat - x| <= e_max,i\n"
    );
    println!(
        "{:31} {:7} {:13} | {:>6} {:>6} | {:>6} {:>6} {:>6} {:>6} | {:>6} {:>6} {:>6} {:>6} | {:>5} {:>7}",
        "Dataset",
        "Dtype",
        "SigmaSource",
        "D:Loss",
        "1:Loss",
        "D:.25σ",
        "D:.50σ",
        "D:1.0σ",
        "D:VQXo",
        "1:.25σ",
        "1:.50σ",
        "1:1.0σ",
        "1:VQXo",
        "b/el",
        "Δ.25σ%"
    );
    println!("{}", "-".repeat(157));

    let mut sum_raw = 0usize;
    let mut sum_elems = 0usize;
    let mut sum_vq_elems = 0usize;
    let mut sum_vq_bytes = 0usize;
    let mut d_sum = [0usize; 5];
    let mut v1_sum = [0usize; 5];
    let mut d_geo = [0.0f64; 5];
    let mut v1_geo = [0.0f64; 5];

    let mut nat_raw = 0usize;
    let mut d_nat_sum = [0usize; 5];
    let mut v1_nat_sum = [0usize; 5];
    let mut d_nat_geo = [0.0f64; 5];
    let mut v1_nat_geo = [0.0f64; 5];
    let nat_cnt_init = 0usize;
    let mut nat_cnt = nat_cnt_init;

    let mut d_enc_s = [0.0f64; 5];
    let mut d_dec_s = [0.0f64; 5];
    let mut v1_enc_s = [0.0f64; 5];
    let mut v1_dec_s = [0.0f64; 5];
    let mut wins_025 = 0usize;
    let mut ties_025 = 0usize;
    let mut losses_025 = 0usize;
    let mut wins_vq = 0usize;
    let mut ties_vq = 0usize;
    let mut losses_vq = 0usize;

    let gweights = compute_global_volume_weights(datasets);
    let has_gvol = gweights.iter().any(|&w| w > 0.0);
    let mut gv_d_cf = [0.0f64; 5];
    let mut gv_v1_cf = [0.0f64; 5];
    let mut gv_d_ln = [0.0f64; 5];
    let mut gv_v1_ln = [0.0f64; 5];
    // Per-stratum `(label, share, count, d_cf[5], v1_cf[5])` ordered by global share descending.
    let mut strata_acc: std::collections::HashMap<
        String,
        (String, f64, usize, [f64; 5], [f64; 5]),
    > = std::collections::HashMap::new();

    let tols = [0.0f64, 0.25, 0.50, 1.00];
    let mut json_rows: Vec<serde_json::Value> = Vec::with_capacity(datasets.len());

    for (di, ds) in datasets.iter().enumerate() {
        let raw_len = ds.arr.data.len();
        let n_el: usize = ds.arr.shape.iter().product();
        let src_lbl = sigma_source_label(ds);
        let gw = gweights[di];

        let mut db = [0usize; 5];
        let mut vb = [0usize; 5];
        for (ti, &ts) in tols.iter().enumerate() {
            let (b_d, e_d, d_d, _) = verify_and_time_lpcodecd_sigma_tolerance(ds, ts);
            let (b_1, e_1, d_1, _) = verify_and_time_sigma_tolerance(ds, ts);
            db[ti] = b_d;
            vb[ti] = b_1;
            d_sum[ti] += b_d;
            v1_sum[ti] += b_1;
            d_geo[ti] += ratio(raw_len, b_d).ln();
            v1_geo[ti] += ratio(raw_len, b_1).ln();
            d_enc_s[ti] += e_d;
            d_dec_s[ti] += d_d;
            v1_enc_s[ti] += e_1;
            v1_dec_s[ti] += d_1;
        }

        let (b_dvq, e_dvq, d_dvq) = verify_and_time_vq_crossover_lpcodecd(ds);
        let (b_1vq, e_1vq, d_1vq) = verify_and_time_vq_crossover_lpcodec1(ds);
        db[4] = b_dvq;
        vb[4] = b_1vq;
        d_sum[4] += b_dvq;
        v1_sum[4] += b_1vq;
        d_geo[4] += ratio(raw_len, b_dvq).ln();
        v1_geo[4] += ratio(raw_len, b_1vq).ln();
        d_enc_s[4] += e_dvq;
        d_dec_s[4] += d_dvq;
        v1_enc_s[4] += e_1vq;
        v1_dec_s[4] += d_1vq;

        sum_raw += raw_len;
        sum_elems += n_el;
        let vq_active = ds
            .meta
            .standard_error
            .as_ref()
            .and_then(|s| s.vq_crossover_max_error)
            .unwrap_or(0.0)
            > 0.0;
        if vq_active {
            sum_vq_elems += n_el;
            sum_vq_bytes += b_dvq;
        }

        if db[1] < vb[1] {
            wins_025 += 1;
        } else if db[1] == vb[1] {
            ties_025 += 1;
        } else {
            losses_025 += 1;
        }
        if db[4] < vb[4] {
            wins_vq += 1;
        } else if db[4] == vb[4] {
            ties_vq += 1;
        } else {
            losses_vq += 1;
        }

        if gw > 0.0 {
            let rf = raw_len.max(1) as f64;
            for ti in 0..5 {
                let c_d = (db[ti] as f64) / rf;
                let c_1 = (vb[ti] as f64) / rf;
                gv_d_cf[ti] += gw * c_d;
                gv_v1_cf[ti] += gw * c_1;
                gv_d_ln[ti] += gw * ratio(raw_len, db[ti]).ln();
                gv_v1_ln[ti] += gw * ratio(raw_len, vb[ti]).ln();
            }
            if let Some(gv) = ds.meta.global_volume.as_ref() {
                let ent = strata_acc.entry(gv.stratum_id.clone()).or_insert_with(|| {
                    (
                        gv.stratum_label.clone(),
                        gv.stratum_global_share,
                        0usize,
                        [0.0; 5],
                        [0.0; 5],
                    )
                });
                ent.2 += 1;
                for ti in 0..5 {
                    ent.3[ti] += (db[ti] as f64) / rf;
                    ent.4[ti] += (vb[ti] as f64) / rf;
                }
            }
        }

        if is_native_sigma_dataset(ds) {
            nat_raw += raw_len;
            for ti in 0..5 {
                d_nat_sum[ti] += db[ti];
                v1_nat_sum[ti] += vb[ti];
                d_nat_geo[ti] += ratio(raw_len, db[ti]).ln();
                v1_nat_geo[ti] += ratio(raw_len, vb[ti]).ln();
            }
            nat_cnt += 1;
        }

        let dt_lbl = if ds.arr.is_complex {
            match ds.arr.dtype {
                Dtype::F32 => "c64",
                Dtype::F64 => "c128",
                _ => ds.arr.dtype.name(),
            }
        } else {
            ds.arr.dtype.name()
        };
        let bpe_vq = (b_dvq as f64 * 8.0) / (n_el.max(1) as f64);
        let delta_025_pct = ((db[1] as f64 - vb[1] as f64) / (vb[1].max(1) as f64)) * 100.0;
        json_rows.push(serde_json::json!({
            "name": ds.meta.name,
            "dtype": dt_lbl,
            "is_complex": ds.arr.is_complex,
            "raw_bytes": raw_len,
            "num_scalar_elements": n_el,
            "sigma_source": src_lbl,
            "global_volume_weight": gw,
            "lpcodecd_bytes": db,
            "lpcodec1_bytes": vb,
            "lpcodecd_ratios": db.map(|b| ratio(raw_len, b)),
            "lpcodec1_ratios": vb.map(|b| ratio(raw_len, b)),
            "vq_xovr_bits_per_el": bpe_vq,
            "delta_025_pct": delta_025_pct,
        }));
        println!(
            "{:31} {:7} {:13} | {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x | {:>5.2} {:>+6.1}%",
            ds.meta.name,
            dt_lbl,
            src_lbl,
            ratio(raw_len, db[0]),
            ratio(raw_len, vb[0]),
            ratio(raw_len, db[1]),
            ratio(raw_len, db[2]),
            ratio(raw_len, db[3]),
            ratio(raw_len, db[4]),
            ratio(raw_len, vb[1]),
            ratio(raw_len, vb[2]),
            ratio(raw_len, vb[3]),
            ratio(raw_len, vb[4]),
            bpe_vq,
            delta_025_pct,
        );
    }

    let n = datasets.len().max(1) as f64;
    let mb = sum_raw as f64 / 1e6;
    let tot_d025_pct = ((d_sum[1] as f64 - v1_sum[1] as f64) / (v1_sum[1].max(1) as f64)) * 100.0;
    let tot_dvq_pct = ((d_sum[4] as f64 - v1_sum[4] as f64) / (v1_sum[4].max(1) as f64)) * 100.0;
    let tot_bpe_vq = (d_sum[4] as f64 * 8.0) / (sum_elems.max(1) as f64);
    let cont_bpe_vq = (sum_vq_bytes as f64 * 8.0) / (sum_vq_elems.max(1) as f64);
    println!("{}", "-".repeat(157));
    println!(
        "{:31} {:7} {:13} | {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x | {:>5.2} {:>+6.2}%",
        "CORPUS CROP-BYTES (weighted)",
        "",
        "",
        ratio(sum_raw, d_sum[0]),
        ratio(sum_raw, v1_sum[0]),
        ratio(sum_raw, d_sum[1]),
        ratio(sum_raw, d_sum[2]),
        ratio(sum_raw, d_sum[3]),
        ratio(sum_raw, d_sum[4]),
        ratio(sum_raw, v1_sum[1]),
        ratio(sum_raw, v1_sum[2]),
        ratio(sum_raw, v1_sum[3]),
        ratio(sum_raw, v1_sum[4]),
        tot_bpe_vq,
        tot_d025_pct,
    );
    println!(
        "{:31} {:7} {:13} | {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x | {:>5.2}",
        "EQUAL-ARRAY (geomean)",
        "",
        "",
        (d_geo[0] / n).exp(),
        (v1_geo[0] / n).exp(),
        (d_geo[1] / n).exp(),
        (d_geo[2] / n).exp(),
        (d_geo[3] / n).exp(),
        (d_geo[4] / n).exp(),
        (v1_geo[1] / n).exp(),
        (v1_geo[2] / n).exp(),
        (v1_geo[3] / n).exp(),
        (v1_geo[4] / n).exp(),
        cont_bpe_vq,
    );
    if has_gvol {
        let gv_d025_pct =
            ((gv_d_cf[1] - gv_v1_cf[1]) / gv_v1_cf[1].max(1e-12)) * 100.0;
        println!(
            "{:31} {:7} {:13} | {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x |       {:>+6.2}%",
            "GLOBAL-VOL (storage)",
            "",
            "",
            1.0 / gv_d_cf[0].max(1e-12),
            1.0 / gv_v1_cf[0].max(1e-12),
            1.0 / gv_d_cf[1].max(1e-12),
            1.0 / gv_d_cf[2].max(1e-12),
            1.0 / gv_d_cf[3].max(1e-12),
            1.0 / gv_d_cf[4].max(1e-12),
            1.0 / gv_v1_cf[1].max(1e-12),
            1.0 / gv_v1_cf[2].max(1e-12),
            1.0 / gv_v1_cf[3].max(1e-12),
            1.0 / gv_v1_cf[4].max(1e-12),
            gv_d025_pct,
        );
        println!(
            "{:31} {:7} {:13} | {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x |",
            "GLOBAL-VOL (geomean)",
            "",
            "",
            gv_d_ln[0].exp(),
            gv_v1_ln[0].exp(),
            gv_d_ln[1].exp(),
            gv_d_ln[2].exp(),
            gv_d_ln[3].exp(),
            gv_d_ln[4].exp(),
            gv_v1_ln[1].exp(),
            gv_v1_ln[2].exp(),
            gv_v1_ln[3].exp(),
            gv_v1_ln[4].exp(),
        );
    }
    if nat_cnt > 0 {
        let nf = nat_cnt as f64;
        let nat_d025_pct =
            ((d_nat_sum[1] as f64 - v1_nat_sum[1] as f64) / (v1_nat_sum[1].max(1) as f64)) * 100.0;
        println!(
            "{:31} {:7} {:13} | {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x |       {:>+6.2}%",
            format!("NATIVE-σ ({} arrays, wt)", nat_cnt),
            "",
            "",
            ratio(nat_raw, d_nat_sum[0]),
            ratio(nat_raw, v1_nat_sum[0]),
            ratio(nat_raw, d_nat_sum[1]),
            ratio(nat_raw, d_nat_sum[2]),
            ratio(nat_raw, d_nat_sum[3]),
            ratio(nat_raw, d_nat_sum[4]),
            ratio(nat_raw, v1_nat_sum[1]),
            ratio(nat_raw, v1_nat_sum[2]),
            ratio(nat_raw, v1_nat_sum[3]),
            ratio(nat_raw, v1_nat_sum[4]),
            nat_d025_pct,
        );
        println!(
            "{:31} {:7} {:13} | {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x |",
            format!("NATIVE-σ ({} arrays, gm)", nat_cnt),
            "",
            "",
            (d_nat_geo[0] / nf).exp(),
            (v1_nat_geo[0] / nf).exp(),
            (d_nat_geo[1] / nf).exp(),
            (d_nat_geo[2] / nf).exp(),
            (d_nat_geo[3] / nf).exp(),
            (d_nat_geo[4] / nf).exp(),
            (v1_nat_geo[1] / nf).exp(),
            (v1_nat_geo[2] / nf).exp(),
            (v1_nat_geo[3] / nf).exp(),
            (v1_nat_geo[4] / nf).exp(),
        );
    }
    println!(
        "\nLPCodecD vs LPCodec1 at ±0.25σ : {:.2} MB vs {:.2} MB ({:+.2}%), record {}W / {}T / {}L",
        d_sum[1] as f64 / 1e6,
        v1_sum[1] as f64 / 1e6,
        tot_d025_pct,
        wins_025,
        ties_025,
        losses_025,
    );
    println!(
        "LPCodecD vs LPCodec1 at VQ-Xovr: {:.2} MB vs {:.2} MB ({:+.2}%), record {}W / {}T / {}L (continuous avg {:.2} bits/el)",
        d_sum[4] as f64 / 1e6,
        v1_sum[4] as f64 / 1e6,
        tot_dvq_pct,
        wins_vq,
        ties_vq,
        losses_vq,
        cont_bpe_vq,
    );
    println!(
        "LPCodecD throughput (1T MB/s): Lossless {:.1} enc / {:.1} dec | ±0.25σ {:.1} enc / {:.1} dec | ±1.00σ {:.1} enc / {:.1} dec | VQ-Xovr {:.1} enc / {:.1} dec",
        mb / d_enc_s[0].max(1e-9),
        mb / d_dec_s[0].max(1e-9),
        mb / d_enc_s[1].max(1e-9),
        mb / d_dec_s[1].max(1e-9),
        mb / d_enc_s[3].max(1e-9),
        mb / d_dec_s[3].max(1e-9),
        mb / d_enc_s[4].max(1e-9),
        mb / d_dec_s[4].max(1e-9),
    );
    println!(
        "LPCodec1 throughput (1T MB/s): Lossless {:.1} enc / {:.1} dec | ±0.25σ {:.1} enc / {:.1} dec | ±1.00σ {:.1} enc / {:.1} dec | VQ-Xovr {:.1} enc / {:.1} dec",
        mb / v1_enc_s[0].max(1e-9),
        mb / v1_dec_s[0].max(1e-9),
        mb / v1_enc_s[1].max(1e-9),
        mb / v1_dec_s[1].max(1e-9),
        mb / v1_enc_s[3].max(1e-9),
        mb / v1_dec_s[3].max(1e-9),
        mb / v1_enc_s[4].max(1e-9),
        mb / v1_dec_s[4].max(1e-9),
    );

    if strata_acc.len() >= 2 {
        let mut ordered_strata: Vec<_> = strata_acc.into_iter().collect();
        ordered_strata.sort_by(|a, b| {
            b.1.1
                .partial_cmp(&a.1.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        println!("\n--- Stratified Global Scientific Array Volume Breakdown (12 Modalities) ---");
        println!(
            "{:52} {:>6} {:>4} | {:>6} {:>6} | {:>6} {:>6} {:>+7} | {:>6} {:>6}",
            "Scientific Modality Stratum",
            "Share",
            "Arr",
            "D:Loss",
            "1:Loss",
            "D:.25σ",
            "1:.25σ",
            "Δ.25σ%",
            "D:VQXo",
            "1:VQXo",
        );
        println!("{}", "-".repeat(118));
        for (_sid, (lbl, share, cnt, d_cf_sum, v1_cf_sum)) in &ordered_strata {
            let c = (*cnt).max(1) as f64;
            let d0 = c / d_cf_sum[0].max(1e-12);
            let v0 = c / v1_cf_sum[0].max(1e-12);
            let d1 = c / d_cf_sum[1].max(1e-12);
            let v1 = c / v1_cf_sum[1].max(1e-12);
            let d4 = c / d_cf_sum[4].max(1e-12);
            let v4 = c / v1_cf_sum[4].max(1e-12);
            let dpct = ((d_cf_sum[1] - v1_cf_sum[1]) / v1_cf_sum[1].max(1e-12)) * 100.0;
            let short_lbl: String = lbl.chars().take(52).collect();
            println!(
                "{:52} {:>5.1}% {:>4} | {:>5.2}x {:>5.2}x | {:>5.2}x {:>5.2}x {:>+6.1}% | {:>5.2}x {:>5.2}x",
                short_lbl,
                share * 100.0,
                cnt,
                d0,
                v0,
                d1,
                v1,
                dpct,
                d4,
                v4,
            );
        }
    }

    if let Some(jpath) = json_out {
        if let Some(parent) = jpath.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let payload = serde_json::json!({
            "host": host_specs_summary(),
            "tiers": ["lossless", "pm_0.25_sigma", "pm_0.50_sigma", "pm_1.00_sigma", "vq_crossover"],
            "num_datasets": datasets.len(),
            "total_raw_bytes": sum_raw,
            "crop_weighted_lpcodecd_ratios": d_sum.map(|b| ratio(sum_raw, b)),
            "crop_weighted_lpcodec1_ratios": v1_sum.map(|b| ratio(sum_raw, b)),
            "equal_geomean_lpcodecd_ratios": d_geo.map(|g| (g / n).exp()),
            "equal_geomean_lpcodec1_ratios": v1_geo.map(|g| (g / n).exp()),
            "global_vol_storage_lpcodecd_ratios": gv_d_cf.map(|cf| 1.0 / cf.max(1e-12)),
            "global_vol_storage_lpcodec1_ratios": gv_v1_cf.map(|cf| 1.0 / cf.max(1e-12)),
            "global_vol_geomean_lpcodecd_ratios": gv_d_ln.map(|ln| ln.exp()),
            "global_vol_geomean_lpcodec1_ratios": gv_v1_ln.map(|ln| ln.exp()),
            "datasets": json_rows,
        });
        fs::write(jpath, serde_json::to_string_pretty(&payload).unwrap() + "\n")
            .expect("write tolerance json_out");
        println!("\nWrote per-dataset tolerance JSON to {}", jpath.display());
    }
}

fn split_complex_planes(raw: &[u8], comp_bw: usize) -> (Vec<u8>, Vec<u8>) {
    let elem_bw = comp_bw * 2;
    let n = raw.len() / elem_bw;
    let mut re = Vec::with_capacity(n * comp_bw);
    let mut im = Vec::with_capacity(n * comp_bw);
    for i in 0..n {
        let base = i * elem_bw;
        re.extend_from_slice(&raw[base..base + comp_bw]);
        im.extend_from_slice(&raw[base + comp_bw..base + elem_bw]);
    }
    (re, im)
}

fn estimate_component_noise_sigma(plane: &[u8], dtype: Dtype, shape: &[usize]) -> f64 {
    // Estimate high-frequency noise floor via MAD of 2nd-order finite differences along the
    // trailing axis of length >= 3 (e.g., `frequency` when a trailing `polarization` axis has len 2),
    // divided by sqrt(6) * 0.67448975 (standard Donoho-Johnstone / 2nd-diff noise estimator).
    let bw = dtype.byte_width();
    let Some(ax) = shape.iter().rposition(|&d| d >= 3) else {
        return 0.0;
    };
    let n_ax = shape[ax];
    let inner: usize = shape[ax + 1..].iter().product::<usize>().max(1);
    let outer: usize = shape[..ax].iter().product::<usize>().max(1);
    let n_fibers = outer * inner;
    let mut d2_abs: Vec<f64> = Vec::new();
    let stride_f = (n_fibers / 2048).max(1);
    let read_f = |idx: usize| -> f64 {
        let off = idx * bw;
        match dtype {
            Dtype::F32 => f32::from_le_bytes(plane[off..off + 4].try_into().unwrap()) as f64,
            Dtype::F64 => f64::from_le_bytes(plane[off..off + 8].try_into().unwrap()),
            _ => 0.0,
        }
    };
    for f in (0..n_fibers).step_by(stride_f) {
        let o = f / inner;
        let r = f % inner;
        let base = o * (n_ax * inner) + r;
        for j in 0..(n_ax - 2) {
            let a = read_f(base + j * inner);
            let b = read_f(base + (j + 1) * inner);
            let c = read_f(base + (j + 2) * inner);
            if a.is_finite() && b.is_finite() && c.is_finite() && (a != 0.0 || b != 0.0 || c != 0.0) {
                d2_abs.push((c - 2.0 * b + a).abs());
            }
        }
    }
    if d2_abs.is_empty() {
        return 0.0;
    }
    d2_abs.sort_by(|a, b| a.total_cmp(b));
    let mad = d2_abs[d2_abs.len() / 2];
    mad / (0.6744897501960817 * 6.0f64.sqrt())
}

fn run_prod_lpcodec1_verified(
    data: &[u8],
    dtype: lpcodec::Dtype,
    shape: &[usize],
    cfg: &lpcodec::EncodeConfig,
    check_exact: bool,
) -> (usize, f64, f64, lpcodec::EncodeStats, Vec<u8>) {
    let t0 = Instant::now();
    let (enc, stats) = lpcodec::encode_array(data, dtype, shape, cfg).expect("LPCodec1 encode failed");
    let enc_s = t0.elapsed().as_secs_f64();

    let n_elems: usize = shape.iter().product();
    let t1 = Instant::now();
    let dec = lpcodec::decode_array_with_threads(&enc, n_elems, cfg.num_threads)
        .expect("LPCodec1 decode failed");
    let dec_s = t1.elapsed().as_secs_f64();

    assert_eq!(dec.dtype, dtype);
    assert_eq!(dec.shape, shape);
    if check_exact {
        assert_eq!(dec.data, data, "LPCodec1 BIT-EXACT ROUNDTRIP FAILURE!");
    }
    (enc.len(), enc_s, dec_s, stats, dec.data)
}

fn run_complex_benchmark(datasets: &[LoadedDataset], num_threads: usize) {
    let config = |effort| lpcodec::EncodeConfig {
        num_threads,
        nodata: lpcodec::NodataValue::FloatNaN,
        ..lpcodec::EncodeConfig::with_effort(effort)
    };
    println!(
        "\n=== COMPLEX DATA ADAPTER BASELINES (LPCodec1 vs External Baselines, threads={}, bit-exact lossless) ===",
        num_threads
    );
    println!(
        "{:32} {:10} {:>7} | {:>6} {:>7} {:>7} {:>7} {:>7} {:>7} | {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} | {:>6} {:>6} {:16}",
        "Dataset",
        "Dtype",
        "Raw MB",
        "Zstd3",
        "BShfC",
        "BShfE",
        "BitSC",
        "PcoInt",
        "PcoSpl",
        "LPC-F",
        "LPC-D",
        "LPC-B",
        "Planar",
        "Split",
        "SpFrst",
        "EncMBs",
        "DecMBs",
        "LPC-D Plan"
    );
    println!("{}", "-".repeat(178));

    let mut tot_raw = 0usize;
    let mut tot_zstd = 0usize;
    let mut tot_bshfc = 0usize;
    let mut tot_bshfe = 0usize;
    let mut tot_bitsc = 0usize;
    let mut tot_pco_int = 0usize;
    let mut tot_pco_spl = 0usize;
    let mut tot_lpc_f = 0usize;
    let mut tot_lpc_d = 0usize;
    let mut tot_lpc_b = 0usize;
    let mut tot_lpc_pl = 0usize;
    let mut tot_lpc_sp = 0usize;
    let mut tot_lpc_sf = 0usize;
    let mut tot_enc_s = 0.0f64;
    let mut tot_dec_s = 0.0f64;
    let mut tot_enc_f_s = 0.0f64;
    let mut tot_dec_f_s = 0.0f64;
    let mut tot_enc_b_s = 0.0f64;
    let mut tot_dec_b_s = 0.0f64;

    for ds in datasets {
        let raw = &ds.arr.data;
        let raw_len = raw.len();
        let comp_bw = ds.arr.dtype.byte_width();
        let prod_dt = match ds.arr.dtype {
            Dtype::F32 => lpcodec::Dtype::F32,
            Dtype::F64 => lpcodec::Dtype::F64,
            other => panic!("unexpected complex component dtype {other:?}"),
        };
        let (re_plane, im_plane) = split_complex_planes(raw, comp_bw);
        let mut planar_buf = Vec::with_capacity(raw_len);
        planar_buf.extend_from_slice(&re_plane);
        planar_buf.extend_from_slice(&im_plane);

        // External baselines
        let b_zstd = bench_zstd_raw(raw, 3).bytes;
        let b_bshfc = bench_zstd_byte_shuffle(raw, comp_bw, 3).bytes;
        let b_bshfe = bench_zstd_byte_shuffle(raw, comp_bw * 2, 3).bytes;
        let b_bitsc = bench_zstd_bit_shuffle(raw, comp_bw, 3).bytes;
        let b_pco_int = bench_pco(raw, ds.arr.dtype, 8).unwrap().bytes;
        let b_pco_spl = bench_pco(&re_plane, ds.arr.dtype, 8).unwrap().bytes
            + bench_pco(&im_plane, ds.arr.dtype, 8).unwrap().bytes;

        // Adapter 1: trailing (..., 2) interleaved [re, im] axis
        let mut shape_inter = ds.arr.shape.clone();
        shape_inter.push(2);

        let cfg_f = config(lpcodec::Effort::Fast);
        let (b_lpc_f, enc_f_s, dec_f_s, _, _) =
            run_prod_lpcodec1_verified(raw, prod_dt, &shape_inter, &cfg_f, true);

        let cfg_d = config(lpcodec::Effort::Default);
        let (b_lpc_d, enc_s, dec_s, stats_d, _) =
            run_prod_lpcodec1_verified(raw, prod_dt, &shape_inter, &cfg_d, true);

        let cfg_b = config(lpcodec::Effort::Best);
        let (b_lpc_b, enc_b_s, dec_b_s, _, _) =
            run_prod_lpcodec1_verified(raw, prod_dt, &shape_inter, &cfg_b, true);

        // Adapter 2: leading (2, ...) planar [re, im] axis
        let mut shape_planar = Vec::with_capacity(ds.arr.shape.len() + 1);
        shape_planar.push(2);
        shape_planar.extend_from_slice(&ds.arr.shape);
        let (b_lpc_pl, _, _, _, _) =
            run_prod_lpcodec1_verified(&planar_buf, prod_dt, &shape_planar, &cfg_d, true);

        // Adapter 3: Split independent Re + Im LPCodec1 chunks
        let (b_re, _, _, _, _) =
            run_prod_lpcodec1_verified(&re_plane, prod_dt, &ds.arr.shape, &cfg_d, true);
        let (b_im, _, _, _, _) =
            run_prod_lpcodec1_verified(&im_plane, prod_dt, &ds.arr.shape, &cfg_d, true);
        let b_lpc_sp = b_re + b_im;

        // Adapter 4: trailing (..., 2) with forced spatial-first, component-last dim_order
        let forced_perm: Vec<usize> = (0..shape_inter.len()).collect();
        let mut cfg_sf = config(lpcodec::Effort::Default);
        cfg_sf.order_strategy =
            lpcodec::OrderStrategy::Fixed(lpcodec::DimPlan::from_perm(forced_perm).unwrap());
        let (b_lpc_sf, _, _, _, _) =
            run_prod_lpcodec1_verified(raw, prod_dt, &shape_inter, &cfg_sf, true);

        let enc_mbs = (raw_len as f64 / 1e6) / enc_s.max(1e-9);
        let dec_mbs = (raw_len as f64 / 1e6) / dec_s.max(1e-9);
        let plan_str = format!("{:?}", stats_d.chosen_plan.perm());
        println!(
            "{:32} {:10} {:>7.2} | {:>5.2}x {:>6.2}x {:>6.2}x {:>6.2}x {:>6.2}x {:>6.2}x | {:>6.2}x {:>6.2}x {:>6.2}x {:>6.2}x {:>6.2}x {:>6.2}x | {:>6.1} {:>6.1} {:16}",
            ds.meta.name,
            ds.meta.dtype,
            raw_len as f64 / (1024.0 * 1024.0),
            ratio(raw_len, b_zstd),
            ratio(raw_len, b_bshfc),
            ratio(raw_len, b_bshfe),
            ratio(raw_len, b_bitsc),
            ratio(raw_len, b_pco_int),
            ratio(raw_len, b_pco_spl),
            ratio(raw_len, b_lpc_f),
            ratio(raw_len, b_lpc_d),
            ratio(raw_len, b_lpc_b),
            ratio(raw_len, b_lpc_pl),
            ratio(raw_len, b_lpc_sp),
            ratio(raw_len, b_lpc_sf),
            enc_mbs,
            dec_mbs,
            plan_str,
        );

        tot_raw += raw_len;
        tot_zstd += b_zstd;
        tot_bshfc += b_bshfc;
        tot_bshfe += b_bshfe;
        tot_bitsc += b_bitsc;
        tot_pco_int += b_pco_int;
        tot_pco_spl += b_pco_spl;
        tot_lpc_f += b_lpc_f;
        tot_lpc_d += b_lpc_d;
        tot_lpc_b += b_lpc_b;
        tot_lpc_pl += b_lpc_pl;
        tot_lpc_sp += b_lpc_sp;
        tot_lpc_sf += b_lpc_sf;
        tot_enc_s += enc_s;
        tot_dec_s += dec_s;
        tot_enc_f_s += enc_f_s;
        tot_dec_f_s += dec_f_s;
        tot_enc_b_s += enc_b_s;
        tot_dec_b_s += dec_b_s;
    }

    println!("{}", "-".repeat(178));
    println!(
        "{:32} {:10} {:>7.2} | {:>5.2}x {:>6.2}x {:>6.2}x {:>6.2}x {:>6.2}x {:>6.2}x | {:>6.2}x {:>6.2}x {:>6.2}x {:>6.2}x {:>6.2}x {:>6.2}x | {:>6.1} {:>6.1}",
        "WEIGHTED TOTAL",
        "",
        tot_raw as f64 / (1024.0 * 1024.0),
        ratio(tot_raw, tot_zstd),
        ratio(tot_raw, tot_bshfc),
        ratio(tot_raw, tot_bshfe),
        ratio(tot_raw, tot_bitsc),
        ratio(tot_raw, tot_pco_int),
        ratio(tot_raw, tot_pco_spl),
        ratio(tot_raw, tot_lpc_f),
        ratio(tot_raw, tot_lpc_d),
        ratio(tot_raw, tot_lpc_b),
        ratio(tot_raw, tot_lpc_pl),
        ratio(tot_raw, tot_lpc_sp),
        ratio(tot_raw, tot_lpc_sf),
        (tot_raw as f64 / 1e6) / tot_enc_s.max(1e-9),
        (tot_raw as f64 / 1e6) / tot_dec_s.max(1e-9),
    );
    println!(
        "LPCodec1 Complex (threads={}): Fast {:.1}/{:.1} MB/s ({} B) | Default {:.1}/{:.1} MB/s ({} B) | Best {:.1}/{:.1} MB/s ({} B)",
        num_threads,
        (tot_raw as f64 / 1e6) / tot_enc_f_s.max(1e-9),
        (tot_raw as f64 / 1e6) / tot_dec_f_s.max(1e-9),
        tot_lpc_f,
        (tot_raw as f64 / 1e6) / tot_enc_s.max(1e-9),
        (tot_raw as f64 / 1e6) / tot_dec_s.max(1e-9),
        tot_lpc_d,
        (tot_raw as f64 / 1e6) / tot_enc_b_s.max(1e-9),
        (tot_raw as f64 / 1e6) / tot_dec_b_s.max(1e-9),
        tot_lpc_b,
    );

    // Bounded-error Tolerance baselines on the (..., 2) adapter and Split Re+Im adapter
    println!(
        "\n=== COMPLEX DATA BOUNDED-ERROR TOLERANCE BASELINES (LPCodec1 (...,2) vs Split Re+Im) ==="
    );
    println!(
        "{:32} {:>10} | {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} | {:>8} {:>8}",
        "Dataset",
        "est sigma",
        "Lossless",
        "Keep11",
        "Keep7",
        "0.1 dB",
        "0.5 dB",
        "Abs 0.5s",
        "Abs 1.0s",
        "Spl 1.0s"
    );
    println!("{}", "-".repeat(128));
    for ds in datasets {
        let raw = &ds.arr.data;
        let raw_len = raw.len();
        let comp_bw = ds.arr.dtype.byte_width();
        let prod_dt = match ds.arr.dtype {
            Dtype::F32 => lpcodec::Dtype::F32,
            Dtype::F64 => lpcodec::Dtype::F64,
            _ => unreachable!(),
        };
        let (re_plane, im_plane) = split_complex_planes(raw, comp_bw);
        let sigma_re = estimate_component_noise_sigma(&re_plane, ds.arr.dtype, &ds.arr.shape);
        let sigma_im = estimate_component_noise_sigma(&im_plane, ds.arr.dtype, &ds.arr.shape);
        let sigma = 0.5 * (sigma_re + sigma_im);

        let mut shape_inter = ds.arr.shape.clone();
        shape_inter.push(2);

        let run_tol = |tol: lpcodec::Tolerance| -> f64 {
            let mut cfg = config(lpcodec::Effort::Default);
            cfg.tolerance = tol;
            let (b, _, _, _, _) = run_prod_lpcodec1_verified(raw, prod_dt, &shape_inter, &cfg, false);
            ratio(raw_len, b)
        };

        let r_lossless = run_tol(lpcodec::Tolerance::Lossless);
        let r_k11 = run_tol(lpcodec::Tolerance::Relative { keepbits: 11 });
        let r_k7 = run_tol(lpcodec::Tolerance::Relative { keepbits: 7 });
        let r_db01 = run_tol(lpcodec::Tolerance::relative_db(0.1));
        let r_db05 = run_tol(lpcodec::Tolerance::relative_db(0.5));
        let r_abs05 = run_tol(lpcodec::Tolerance::from_noise_sigma(sigma, 0.5));
        let r_abs10 = run_tol(lpcodec::Tolerance::from_noise_sigma(sigma, 1.0));

        let mut cfg_sp = config(lpcodec::Effort::Default);
        cfg_sp.tolerance = lpcodec::Tolerance::from_noise_sigma(sigma, 1.0);
        let (b_re, _, _, _, _) =
            run_prod_lpcodec1_verified(&re_plane, prod_dt, &ds.arr.shape, &cfg_sp, false);
        let (b_im, _, _, _, _) =
            run_prod_lpcodec1_verified(&im_plane, prod_dt, &ds.arr.shape, &cfg_sp, false);
        let r_spl10 = ratio(raw_len, b_re + b_im);

        println!(
            "{:32} {:>10.3e} | {:>7.2}x {:>7.2}x {:>7.2}x {:>7.2}x {:>7.2}x {:>7.2}x | {:>7.2}x {:>7.2}x",
            ds.meta.name,
            sigma,
            r_lossless,
            r_k11,
            r_k7,
            r_db01,
            r_db05,
            r_abs05,
            r_abs10,
            r_spl10,
        );
    }

    // Prototype ablation in `lpcodec-lab`: SignSplitCenteredMag + Rice16 + MagProbe (100% bit-exact verified)
    println!(
        "\n=== COMPLEX PROTOTYPE ABLATION (lpcodec-lab SignSplitCenteredMag + Rice16 + MagProbe, bit-exact verified) ==="
    );
    println!(
        "{:30} | {:>7} {:>7} {:>7} | {:>7} {:>7} {:>7} {:>7} {:>7} | {:>8} {:>13} {:14}",
        "Dataset",
        "PcoInt",
        "PcoSpl",
        "LPC-D",
        "LabBase",
        "SignMag",
        "AdpFast",
        "AdpExct",
        "AdpF+MP",
        "SM/SCs",
        "Enc/Dec MB/s",
        "AdpF+MP SC/Plan"
    );
    println!("{}", "-".repeat(164));

    let mut pr_raw = 0usize;
    let mut pr_pco_i = 0usize;
    let mut pr_pco_s = 0usize;
    let mut pr_lpcd = 0usize;
    let mut pr_base = 0usize;
    let mut pr_sm = 0usize;
    let mut pr_af = 0usize;
    let mut pr_ae = 0usize;
    let mut pr_afmp = 0usize;
    let mut pr_afmp_es = 0.0f64;
    let mut pr_afmp_ds = 0.0f64;

    for ds in datasets {
        let raw = &ds.arr.data;
        let raw_len = raw.len();
        let comp_bw = ds.arr.dtype.byte_width();
        let prod_dt = match ds.arr.dtype {
            Dtype::F32 => lpcodec::Dtype::F32,
            Dtype::F64 => lpcodec::Dtype::F64,
            _ => unreachable!(),
        };
        let (re_plane, im_plane) = split_complex_planes(raw, comp_bw);
        let b_pco_i = bench_pco(raw, ds.arr.dtype, 8).unwrap().bytes;
        let b_pco_s = bench_pco(&re_plane, ds.arr.dtype, 8).unwrap().bytes
            + bench_pco(&im_plane, ds.arr.dtype, 8).unwrap().bytes;

        let mut shape_inter = ds.arr.shape.clone();
        shape_inter.push(2);

        let cfg_d = config(lpcodec::Effort::Default);
        let (b_lpcd, _, _, _, _) =
            run_prod_lpcodec1_verified(raw, prod_dt, &shape_inter, &cfg_d, true);

        let lab_base = EncodeConfig {
            nodata: NodataValue::FloatNaN,
            float_mode: FloatMode::TotalOrderDecimal,
            enable_rice: true,
            ..EncodeConfig::default()
        };
        let (b_base, _, _, _) =
            run_lpcodec_verified(raw, ds.arr.dtype, &shape_inter, &lab_base);

        let lab_sm = EncodeConfig {
            float_mode: FloatMode::SignSplitCenteredMag,
            ..lab_base.clone()
        };
        let (b_sm, _, _, _) = run_lpcodec_verified(raw, ds.arr.dtype, &shape_inter, &lab_sm);

        let lab_af = EncodeConfig {
            float_mode: FloatMode::AdaptiveSignMagFast,
            ..lab_base.clone()
        };
        let (b_af, _, _, _) = run_lpcodec_verified(raw, ds.arr.dtype, &shape_inter, &lab_af);

        let lab_ae = EncodeConfig {
            float_mode: FloatMode::AdaptiveSignMag,
            ..lab_base.clone()
        };
        let (b_ae, _, _, _) = run_lpcodec_verified(raw, ds.arr.dtype, &shape_inter, &lab_ae);

        let lab_afmp = EncodeConfig {
            float_mode: FloatMode::AdaptiveSignMagFast,
            mag_corr_probe: true,
            ..lab_base.clone()
        };
        let (b_afmp, es_afmp, ds_afmp, st_afmp) =
            run_lpcodec_verified(raw, ds.arr.dtype, &shape_inter, &lab_afmp);

        println!(
            "{:30} | {:>6.3}x {:>6.3}x {:>6.3}x | {:>6.3}x {:>6.3}x {:>6.3}x {:>6.3}x {:>6.3}x | {:>3}/{:<4} {:>5.1}/{:<6.1} {:?}/{:?}",
            ds.meta.name,
            ratio(raw_len, b_pco_i),
            ratio(raw_len, b_pco_s),
            ratio(raw_len, b_lpcd),
            ratio(raw_len, b_base),
            ratio(raw_len, b_sm),
            ratio(raw_len, b_af),
            ratio(raw_len, b_ae),
            ratio(raw_len, b_afmp),
            st_afmp.mode_sign_mag,
            st_afmp.num_subchunks,
            (raw_len as f64 / 1e6) / es_afmp.max(1e-9),
            (raw_len as f64 / 1e6) / ds_afmp.max(1e-9),
            st_afmp.subchunk_shape,
            st_afmp.chosen_plan.perm,
        );

        pr_raw += raw_len;
        pr_pco_i += b_pco_i;
        pr_pco_s += b_pco_s;
        pr_lpcd += b_lpcd;
        pr_base += b_base;
        pr_sm += b_sm;
        pr_af += b_af;
        pr_ae += b_ae;
        pr_afmp += b_afmp;
        pr_afmp_es += es_afmp;
        pr_afmp_ds += ds_afmp;
    }
    println!("{}", "-".repeat(164));
    let tot_mib_lbl = format!("WEIGHTED TOTAL ({:.2} MiB)", pr_raw as f64 / (1024.0 * 1024.0));
    println!(
        "{:30} | {:>6.3}x {:>6.3}x {:>6.3}x | {:>6.3}x {:>6.3}x {:>6.3}x {:>6.3}x {:>6.3}x | {:>8} {:>5.1}/{:<6.1}",
        tot_mib_lbl,
        ratio(pr_raw, pr_pco_i),
        ratio(pr_raw, pr_pco_s),
        ratio(pr_raw, pr_lpcd),
        ratio(pr_raw, pr_base),
        ratio(pr_raw, pr_sm),
        ratio(pr_raw, pr_af),
        ratio(pr_raw, pr_ae),
        ratio(pr_raw, pr_afmp),
        "",
        (pr_raw as f64 / 1e6) / pr_afmp_es.max(1e-9),
        (pr_raw as f64 / 1e6) / pr_afmp_ds.max(1e-9),
    );
}

fn run_signmag_corpus_ablation(datasets: &[LoadedDataset]) {
    let raw_mb_hdr = datasets.iter().map(|d| d.arr.data.len()).sum::<usize>() as f64 / 1e6;
    println!(
        "\n=== {}-DATASET CORPUS SIGN-MAG PROTOTYPE ABLATION ({:.1} MB, bit-exact verified) ===",
        datasets.len(),
        raw_mb_hdr
    );
    println!(
        "{:32} {:7} {:>7} | {:>8} {:>8} {:>8} {:>8} | {:>9}",
        "Dataset (float arrays shown)",
        "Dtype",
        "Raw MB",
        "LabBase",
        "AdpFast",
        "AdpF+MP",
        "AdpExct",
        "SM/SCs"
    );
    println!("{}", "-".repeat(104));

    let mut tot_raw = 0usize;
    let mut b_tot = [0usize; 4];
    let mut es_tot = [0.0f64; 4];
    let mut ds_tot = [0.0f64; 4];
    let mut geo = [0.0f64; 4];

    for ds in datasets {
        let raw = &ds.arr.data;
        let raw_len = raw.len();
        let cfgs = [
            EncodeConfig {
                nodata: ds.nodata,
                float_mode: FloatMode::TotalOrderDecimal,
                enable_rice: true,
                ..EncodeConfig::default()
            },
            EncodeConfig {
                nodata: ds.nodata,
                float_mode: FloatMode::AdaptiveSignMagFast,
                enable_rice: true,
                mag_corr_probe: false,
                ..EncodeConfig::default()
            },
            EncodeConfig {
                nodata: ds.nodata,
                float_mode: FloatMode::AdaptiveSignMagFast,
                enable_rice: true,
                mag_corr_probe: true,
                ..EncodeConfig::default()
            },
            EncodeConfig {
                nodata: ds.nodata,
                float_mode: FloatMode::AdaptiveSignMag,
                enable_rice: true,
                mag_corr_probe: true,
                ..EncodeConfig::default()
            },
        ];

        let mut lens = [0usize; 4];
        let mut sm_cnt = (0usize, 0usize);
        for (k, cfg) in cfgs.iter().enumerate() {
            let (b, es, decs, st) = run_lpcodec_verified(raw, ds.arr.dtype, &ds.arr.shape, cfg);
            lens[k] = b;
            b_tot[k] += b;
            es_tot[k] += es;
            ds_tot[k] += decs;
            geo[k] += ratio(raw_len, b).ln();
            if k == 2 {
                sm_cnt = (st.mode_sign_mag, st.num_subchunks);
            }
        }
        tot_raw += raw_len;

        if ds.arr.dtype.is_float() {
            println!(
                "{:32} {:7} {:>7.2} | {:>7.3}x {:>7.3}x {:>7.3}x {:>7.3}x | {:>4}/{:<4}",
                ds.meta.name,
                ds.arr.dtype.name(),
                raw_len as f64 / 1e6,
                ratio(raw_len, lens[0]),
                ratio(raw_len, lens[1]),
                ratio(raw_len, lens[2]),
                ratio(raw_len, lens[3]),
                sm_cnt.0,
                sm_cnt.1,
            );
        }
    }

    let n = datasets.len().max(1) as f64;
    println!("{}", "-".repeat(104));
    println!(
        "{:32} {:7} {:>7.1} | {:>7.3}x {:>7.3}x {:>7.3}x {:>7.3}x |",
        "ALL 30 DATASETS (weighted)",
        "",
        tot_raw as f64 / 1e6,
        ratio(tot_raw, b_tot[0]),
        ratio(tot_raw, b_tot[1]),
        ratio(tot_raw, b_tot[2]),
        ratio(tot_raw, b_tot[3]),
    );
    println!(
        "{:32} {:7} {:>7} | {:>7.3}x {:>7.3}x {:>7.3}x {:>7.3}x |",
        "ALL 30 DATASETS (geomean)",
        "",
        "",
        (geo[0] / n).exp(),
        (geo[1] / n).exp(),
        (geo[2] / n).exp(),
        (geo[3] / n).exp(),
    );
    println!(
        "{:32} {:7} {:>7} | {:>6.1}M {:>6.1}M {:>6.1}M {:>6.1}M | (Enc MB/s)",
        "Encode throughput",
        "",
        "",
        (tot_raw as f64 / 1e6) / es_tot[0].max(1e-9),
        (tot_raw as f64 / 1e6) / es_tot[1].max(1e-9),
        (tot_raw as f64 / 1e6) / es_tot[2].max(1e-9),
        (tot_raw as f64 / 1e6) / es_tot[3].max(1e-9),
    );
    println!(
        "{:32} {:7} {:>7} | {:>6.1}M {:>6.1}M {:>6.1}M {:>6.1}M | (Dec MB/s)",
        "Decode throughput",
        "",
        "",
        (tot_raw as f64 / 1e6) / ds_tot[0].max(1e-9),
        (tot_raw as f64 / 1e6) / ds_tot[1].max(1e-9),
        (tot_raw as f64 / 1e6) / ds_tot[2].max(1e-9),
        (tot_raw as f64 / 1e6) / ds_tot[3].max(1e-9),
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut data_dir = PathBuf::from("tmp/sample_data");
    let mut mode = String::from("all");
    let mut only: Vec<String> = Vec::new();
    let mut domains: Vec<String> = Vec::new();
    let mut ndims: Vec<usize> = Vec::new();
    let mut num_threads: usize = 0;
    let mut markdown_out: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data-dir" => {
                i += 1;
                data_dir = PathBuf::from(&args[i]);
            }
            "--mode" => {
                i += 1;
                mode = args[i].clone();
            }
            "--markdown-out" => {
                i += 1;
                markdown_out = Some(PathBuf::from(&args[i]));
            }
            "--json-out" => {
                i += 1;
                json_out = Some(PathBuf::from(&args[i]));
            }
            "--threads" => {
                i += 1;
                num_threads = args[i].parse::<usize>().unwrap_or(0);
            }
            "--only" => {
                i += 1;
                only.extend(args[i].split(',').map(|s| s.to_string()));
            }
            "--domain" => {
                i += 1;
                domains.extend(args[i].split(',').map(|s| s.to_string()));
            }
            "--ndim" => {
                i += 1;
                for s in args[i].split(',') {
                    if let Ok(d) = s.parse::<usize>() {
                        ndims.push(d);
                    }
                }
            }
            "--help" | "-h" => {
                println!(
                    "Usage: lpcodec-bench [--mode prod|release-summary|profile|all|baselines|order|flatten|ablations|kalman|gap-passes|lp2|headers|entropy|pairs|partition|pareto|efforts|tolerance|dither|dither-rng|complex|signmag] [--markdown-out FILE] [--threads N] [--only substr,...] [--domain dom,...] [--ndim 2,3,...] [--data-dir tmp/sample_data]"
                );
                return;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    let want_complex = mode == "complex";
    let datasets = load_datasets(&data_dir, &only, &domains, &ndims, want_complex).unwrap_or_else(|e| {
        eprintln!("Error loading datasets: {e}");
        std::process::exit(1);
    });
    println!("Host: {}", host_specs_summary());
    println!(
        "Loaded {} datasets ({:.1} MB uncompressed) from {}",
        datasets.len(),
        datasets.iter().map(|d| d.arr.data.len()).sum::<usize>() as f64 / 1e6,
        data_dir.display()
    );
    for ds in &datasets {
        if only.len() == 1 {
            println!(
                "  {} shape={:?} axes={:?} dtype={} nodata={:?} ({:.1}%)",
                ds.meta.name,
                ds.arr.shape,
                ds.meta.axes,
                ds.arr.dtype.name(),
                ds.nodata,
                ds.meta.nodata_fraction * 100.0
            );
        }
    }

    match mode.as_str() {
        "prod" => run_prod(&datasets, num_threads),
        "release-summary" => {
            let complex_datasets =
                load_datasets(&data_dir, &only, &domains, &ndims, true).unwrap_or_default();
            run_release_summary(&datasets, &complex_datasets, markdown_out.as_deref());
        }
        "profile" => run_profile(&datasets, num_threads),
        "profile-d" => run_profile_d(&datasets, num_threads, false),
        "profile-d-lossy" => run_profile_d(&datasets, num_threads, true),
        "efforts-d" => run_efforts_d(&datasets),
        "pipe-bound" => run_pipe_bound(&datasets),
        "baselines" => run_baselines(&datasets),
        "order" => run_order_ablation(&datasets),
        "flatten" => run_flatten_ablation(&datasets),
        "ablations" => run_format_ablations(&datasets),
        "kalman" => run_kalman_ablation(&datasets),
        "gap-passes" => gap_passes::run_gap_passes_study(&datasets),
        "lp2" => {
            let complex_datasets =
                load_datasets(&data_dir, &only, &domains, &ndims, true).unwrap_or_default();
            lp2_startup::run_lp2_study(&datasets, &complex_datasets, host_specs_summary());
        }
        "headers" => run_header_audit(&datasets),
        "entropy" => run_entropy_ablation(&datasets),
        "pairs" => run_pair_ablation(&datasets),
        "partition" => run_partition_ablation(&datasets),
        "pareto" => run_pareto_sweep(&datasets),
        "efforts" => run_efforts_matrix(&datasets, num_threads),
        "tolerance" => {
            let mut all_tol = datasets;
            let mut complex_tol =
                load_datasets(&data_dir, &only, &domains, &ndims, true).unwrap_or_default();
            for cds in &mut complex_tol {
                cds.arr.shape.push(2);
            }
            all_tol.extend(complex_tol);
            all_tol.sort_by(|a, b| {
                a.meta
                    .ndim
                    .cmp(&b.meta.ndim)
                    .then_with(|| a.meta.name.cmp(&b.meta.name))
            });
            run_tolerance_benchmark(&all_tol, json_out.as_deref());
        }
        "dither" => dither::run_dither_benchmark(&datasets),
        "dither-rng" => dither_rng_boundary::run_dither_rng_and_boundary_study(&datasets),
        "complex" => run_complex_benchmark(&datasets, num_threads),
        "signmag" => run_signmag_corpus_ablation(&datasets),
        "all" => {
            run_baselines(&datasets);
            run_order_ablation(&datasets);
            run_flatten_ablation(&datasets);
            run_format_ablations(&datasets);
        }
        other => {
            eprintln!("Unknown --mode: {other}");
            std::process::exit(1);
        }
    }
}
