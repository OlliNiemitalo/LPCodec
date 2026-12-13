# Case Study: Holistic Zarr v3 Structuring & Compression of Native `float32` TESSERA v2 Earth Foundation-Model Embeddings

![TESSERA v2 Earth-Embedding Case Study](../images/tessera_v2_case_study.png)

## 1. Motivation & Experimental Setup

Global 10 m geospatial foundation-model embeddings — specifically **TESSERA** (`ucam-eo/tessera`, `geotessera`, and dClimate's global Icechunk/Zarr store) — currently split each logical `(time, y, x, 128)` `float32` embedding cube into **two coupled arrays**:
1. `embeddings`: symmetric per-pixel quantized `int8` codes (`round(emb / scale)`, clipped to `[-127, +127]`); and
2. `scales`: companion `float32` per-pixel scale factors (`max_b |emb_b| / 127.0`), with open-water / missing pixels encoded indirectly via `0` `int8` codes + `NaN` `scales` (plus an optional third `uint8` `s2_obs_count` array in planned v2 stores).

While per-pixel `int8 + scale` reduces raw `float32` volume by `3.88×` (`512 B → 132 B/pixel`), it introduces four structural bottlenecks across cloud-native Zarr v3 workflows:
- **Two-array I/O & schema friction:** Every spatial, temporal, or Matryoshka prefix read must open, range-fetch, and join two separate Zarr arrays (`embeddings` + `scales`), and breaks single-array scalar-scale conventions (`STAC embeddings` extension, `xarray` / `rioxarray`).
- **Over-precision relative to satellite revisit noise:** `int8 + scale` achieves `RMSE = 0.0086`, which is **`~9.5×` smaller** than TESSERA v2's intrinsic satellite-observation sampling noise floor ($\sigma_{\text{obs}} = 0.0816\text{–}0.0912$), spending `~96–110 B/land pixel` encoding random cloud/revisit realization noise.
- **Per-pixel `absmax` scaling jitter & poor LZ compressibility:** Dividing every pixel by its own noisy `max_b |emb_b|` perturbs smooth spatial fields across adjacent pixels (`Zstd` achieves only `1.04×–1.19×` over raw `int8`).
- **Fixed reader RAM dtype:** Dequantizing `int8 * float32_scale` materializes `4 B/dim` `float32` buffers in client RAM unless custom post-processing is written.

### Ground-Truth Native `float32` TESSERA v2 Inference (`416 MiB` Total)

Rather than starting from already `int8`-quantized archives, [scripts/prepare_tessera_v2_case_study.py](../../scripts/prepare_tessera_v2_case_study.py) fetches raw **Sentinel-2 L2A** (`10` bands + `SCL` in exact TESSERA band order) and **Sentinel-1 RTC** (`ascending` + `descending` `[VV, VH]` in exact `(20*log10(rtc)+50)*200` `int16` dB units) stacks from Microsoft Planetary Computer and runs **exact IEEE `float32` GPU inference** (`TF32` disabled; verified `max |gpu_encode_tile - upstream encode_tile| = 1.91e-6`) using the official 43.83M-parameter **`geotessera/TESSERA-V-2.0-2B-L`** provider-side global inference student (`128-d` Matryoshka `{16, 32, 64, 128}`, final non-affine `LayerNorm(128)` so $\|x\|_2 = \sqrt{128}$) and **`TESSERA-V-2.0-2B-M`** (21.03M default student):

1. **Primary 4D Multi-Year Estuarine-Agricultural Cube (`ca_delta`, `2019–2021`, `3 × 512 × 512 × 128` `float32` = `402.65 MB` / `384.0 MiB`):**
   - Strictly inside MGRS `T10SFH` (`EPSG:32610`, `x = [616960, 622080]`, `y = [4210160, 4215280]`, Franks Tract / San Joaquin River Delta, CA; `51–65` valid S2 dates + `179–211` S1 ascending/descending date-orbits per year).
   - Paired with authoritative annual **USDA Cropland Data Layer (`usda-cdl`)** labels (`31.9%` open estuarine water spanning **1 full `128×128` all-water Zarr chunk** + **13 partial shoreline chunks** + **2 pure land chunks**, and **16 well-populated crop, orchard, wetland, pasture, and developed classes** with `29,224` real crop-rotation pixel transitions across `2019 → 2020 → 2021`).
2. **Cloudy Maritime High-Latitude Cube (`cambridge_uk`, `2023`, `256 × 256 × 128` `float32` = `33.55 MB` / `32.0 MiB`):**
   - Inside TESSERA's `grid_0.15_52.25` home region (`EPSG:32631`), with spatially varying clear Sentinel-2 counts (`n_s2 ∈ [22, 43]`, median `34`).

---

## 2. Intrinsic Physical Noise Calibration

Before choosing any error bound, we measured two model-intrinsic uncertainty floors on `ca_delta` (`2020`) and `cambridge_uk` (`2023`):
- **Split-half temporal revisit uncertainty (`odd` vs. `even` clear S2 + S1 acquisitions — the exact Barlow-Twins invariance objective TESSERA is trained on):**
  - `CA Delta 2020` (median `60` clear S2 dates): **$\sigma_{\text{obs}} = 0.0816$** per component (`d_cos = 0.00666`).
  - `Cambridge UK 2023` (median `34` clear S2 dates): **$\sigma_{\text{obs}} = 0.0912$** per component (`d_cos = 0.00762`), following $\hat{\sigma}_{\text{obs}}(n_{\text{s2}}) \approx 0.070 + 0.113 / \sqrt{n_{\text{s2}}}$.
- **Cross-student distillation spread (`Medium` 21.0M vs. `Large` 43.8M after orthogonal Procrustes basis alignment):**
  - **`RMSE = 0.1090`** (`d_cos = 0.00594`) — closely matching the satellite revisit floor (`d_cos ≈ 0.006`).

---

## 3. Storage, Holistic `LPCodec1`, Reader Views & `LPCodec2` Comparison (`CA Delta` 4D `402.65 MB`)

All measurements below are generated by [scripts/bench_tessera_v2_case_study.py](../../scripts/bench_tessera_v2_case_study.py) and archived in [tessera_v2_case_study.json](./tessera_v2_case_study.json). Unwritten `100%`-water chunks (`128×128`) are elided (`0 B`) across all chunked Zarr v3 layouts; we report both **total store MB** (`grid_ratio = 402.65 MB / store_bytes`) and **bytes per valid land pixel** (`store_bytes / 535,549`, vs. `512.0 B/px` raw `float32`).

| Storage Structure / Codec | Zarr Arrays | Store Size | Land B/px (vs `f32`) | `K=16` 1-Yr I/O | `64×64` `K=32` Box I/O | RMSE | Parcel 3-NN F1 | Spat.-Blk Lin F1 | `R@10` (`K=16 / 128`) | Cross-View `Prec@10` (`K=128`) | Rot. Change AUC | Terrace % |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **`FP32` Ground Truth** | 1 | 402.65 MB | 512.0 B (`1.00×`) | 16,777 KB | 524.3 KB | 0.0000 | 0.518 | 0.371 | 1.000 / 1.000 | **38.44%** | 0.9279 | 0.000% |
| `FP32` Lossless (`PCodec-8`) | 1 | 226.04 MB | 422.1 B (`1.21×`) | 9,166 KB | 1,348.9 KB | 0.0000 | 0.518 | 0.371 | 1.000 / 1.000 | 38.44% | 0.9279 | 0.000% |
| `FP32` Lossless (`LPCodec1`) | 1 | 212.48 MB | 396.8 B (`1.29×`) | 8,602 KB | 330.6 KB | 0.0000 | 0.518 | 0.371 | 1.000 / 1.000 | 38.44% | 0.9279 | 0.000% |
| `PreCast float16 + Blosc2-Shf` | 1 | 109.90 MB | 205.2 B (`2.49×`) | 4,415 KB | 650.8 KB | 0.0002 | 0.518 | 0.368 | 0.999 / 1.000 | 38.43% | 0.9279 | 0.161% |
| `TESSERA Raw NPY (int8 + scale)` | 2 | 103.81 MB | 193.8 B (`2.64×`) | 34,603 KB | 2,162.7 KB | 0.0086 | 0.520 | 0.371 | 0.952 / 0.970 | 38.34% | 0.9279 | 0.310% |
| `PreCast bfloat16 + Blosc2-Shf` | 1 | 87.91 MB | 164.1 B (`3.12×`) | 3,525 KB | 518.6 KB | 0.0016 | 0.518 | 0.369 | 0.989 / 0.994 | 38.43% | 0.9279 | 1.279% |
| `dClimate v1.1 (int8 Zstd3 + scale Pco8)` | 2 | 59.10 MB | 110.3 B (`4.64×`) | 19,674 KB | 1,381.3 KB | 0.0086 | 0.520 | 0.371 | 0.952 / 0.970 | 38.34% | 0.9279 | 0.310% |
| `dClimate ADR-031 v2 (sharded Zstd1 + scale)` | 2 | 55.26 MB | 103.2 B (`4.96×`) | 3,132 KB | 388.9 KB | 0.0086 | 0.520 | 0.371 | 0.952 / 0.970 | 38.34% | 0.9279 | 0.310% |
| `Lloyd-Max int8 + scale + Zstd3` | 2 | 54.03 MB | 100.9 B (`5.08×`) | — | — | 0.0085 | 0.518 | 0.370 | 0.953 / 0.971 | — | 0.9279 | — |
| `dClimate ADR-031 v2 (Blosc2-Shf + scale)` | 2 | 51.63 MB | 96.4 B (`5.31×`) | 2,998 KB | 373.3 KB | 0.0086 | 0.520 | 0.371 | 0.952 / 0.970 | 38.34% | 0.9279 | 0.310% |
| **`Int8 + Scale` + Lossless `LPCodec1`** | 2 | **36.76 MB** | **68.6 B (`7.46×`)** | 2,128 KB | 93.8 KB | 0.0086 | 0.520 | 0.371 | 0.952 / 0.970 | 38.34% | 0.9279 | 0.310% |
| **Holistic `LP1` Exact-`int8`-RMSE (`0.015`, SubDith)** | **1** | **36.12 MB** | **67.5 B (`7.59×`)** | **1,676 KB** | **61.8 KB** | **0.0086** | **0.521** | **0.371** | **0.950 / 0.969** | — | **0.9279** | **<0.01%** |
| **Holistic `LP1` (`0.025`, SubDith)** | **1** | **30.45 MB** | **56.9 B (`9.00×`)** | **1,429 KB** | **52.8 KB** | 0.0144 | 0.518 | 0.369 | 0.919 / 0.947 | — | 0.9279 | <0.01% |
| `LP1 0.5σ_obs` (`0.0408`, **Undithered**) | 1 | 24.27 MB | 45.3 B (`11.30×`) | 1,164 KB | 43.0 KB | 0.0235 | 0.513 | 0.371 | 0.872 / 0.921 | 38.46% | 0.9279 | **28.85%** |
| **Holistic `LP1 0.5σ_obs` (`0.0408`, SubDith)** | **1** | **25.64 MB** | **47.9 B (`10.69×`)** | **1,212 KB** | **44.7 KB** | 0.0235 | **0.514** | **0.370** | **0.881 / 0.924** | **38.49%** | **0.9277** | **0.007%** |
| ↳ *same store* via `zarr_view(out_dtype="bfloat16", stochastic)` | **1** | *25.64 MB* | *47.9 B (`192 MiB` RAM)* | *1,212 KB* | *44.7 KB* | 0.0236 | 0.511 | **0.372** | 0.878 / 0.922 | — | 0.9277 | 1.149% |
| ↳ *same store* via `zarr_view(out_dtype="float16", stochastic)` | **1** | *25.64 MB* | *47.9 B (`192 MiB` RAM)* | *1,212 KB* | *44.7 KB* | 0.0235 | **0.514** | 0.370 | 0.881 / 0.924 | — | 0.9277 | — |
| **Holistic `LP1 0.5σ_obs` 4D Temporal (`t_chunk=3`)** | **1** | **24.21 MB** | **45.2 B (`11.32×`)** | 3,468 KB | 126.3 KB | 0.0235 | 0.511 | **0.371** | 0.880 / 0.922 | — | **0.9279** | 0.007% |
| **`LP1/LP2` Matryoshka-Graded (`[0.026..0.069]`, SubDith)** | **1** | **23.71 MB** | **44.3 B (`11.57×`)** | **1,407 KB** | **49.2 KB** | 0.0328 | **0.517** | 0.369 | **0.919** / 0.902 | **38.57%** | **0.9278** | **0.009%** |
| `LP1 1.0σ_obs` (`0.0816`, **Undithered**) | 1 | 17.87 MB | 33.4 B (`15.34×`) | 875 KB | 31.9 KB | 0.0469 | 0.514 | 0.368 | 0.767 / 0.850 | 38.29% | 0.9274 | **47.83%** |
| **Holistic `LP1 1.0σ_obs` (`0.0816`, SubDith)** | **1** | **19.92 MB** | **37.2 B (`13.76×`)** | **954 KB** | **35.0 KB** | 0.0469 | 0.507 | **0.371** | 0.766 / 0.848 | **38.36%** | **0.9274** | **0.012%** |
| **Holistic `LP1 1.5σ_obs` (`0.1224`, SubDith)** | **1** | **17.63 MB** | **32.9 B (`15.56×`)** | **826 KB** | **30.6 KB** | 0.0704 | **0.520** | 0.368 | 0.667 / 0.782 | — | 0.9270 | <0.02% |
| `LP2` Block-16 `WHT-16` (`0.5σ_obs`, SubDith) | 1 | 25.72 MB | 48.0 B (`10.66×`) | 1,213 KB | 44.6 KB | 0.0235 | 0.520 | **0.373** | 0.877 / 0.920 | — | 0.9278 | — |

---

## 4. Key Architectural & `LPCodec2` Findings

1. **Absorbing `scales` into a single `float32` `LPCodec1` Zarr v3 array beats `int8 + scale` on every axis simultaneously:**
   - Even at **matched `RMSE = 0.0086`** (`e_max = 0.015`), single-array `float32` `LPCodec1 + SubDith` (`36.12 MB`, `67.5 B/land px`) is **`38.9%` smaller than `dClimate v1.1`** (`59.10 MB`) and **`34.6%` smaller than planned `dClimate ADR-031 v2`** (`55.26 MB`), while eliminating the companion `scales` array (`1` array vs. `2`) and cutting `64×64` `K=32` parcel reads by **`6.3×–22.4×`** (`61.8 KB` vs. `388.9 KB` / `1,381.3 KB`).
   - Calibrating to `0.5 σ_obs` (`e_max = 0.0408`) shrinks storage to **`25.64 MB` (`47.9 B/land px`, `2.30×` smaller than `dClimate v1.1`)** while preserving identical real cross-revisit retrieval (`38.49%` vs. `38.44%` `FP32`), linear-probe classification (`0.370` vs. `0.371`), and crop-rotation change detection (`0.9277` vs. `0.9279`).
2. **Why `Threefry` subtractive dithering matters on embeddings:**
   - Undithered quantization at `0.5 σ_obs` and `1.0 σ_obs` locks **`28.85%` to `47.83%`** of adjacent land pixels onto identical quantized plateaus (erasing subtle intra-field soil/phenology gradients) and increases 64,099-pixel regional alfalfa mean error by `+13%–17%`. `Threefry-4x32-12` subtractive RPDF dithering cuts terracing by **`>4,000×` (`0.007%–0.012%`)** at only `+5.6%` bytes (`0.5 σ_obs`).
3. **Reader-side `out_dtype` views & `8 KiB` zero-materialization L1 streaming:**
   - Reading the same `LP1-0.5sig-SubDith` archive via `zarr_view(..., out_dtype="bfloat16" | "float16", rounding="stochastic")` halves client/GPU RAM (`192 MiB` vs. `384 MiB`) with zero duplicate cloud storage and preserves iterated-expectation regional-mean unbiasedness (`0.951×` vs. ideal i.i.d. scaling on 64k-pixel alfalfa means).
   - `iter_zarr_subchunks(..., out_dtype="bfloat16")` streams all `960` non-empty `K=16` `2020` tiles (automatically skipping unwritten water chunks) in **`56 ms` with an `8,192 B` (`8 KiB`) peak tile buffer**.
4. **What helps vs. what is unnecessary for `LPCodec2`:**
   - **Matryoshka prefix-graded tolerances (`LP1/LP2-Matryoshka-Graded`, `[0.026, 0.037, 0.049, 0.069]`):** Shrinks total size another **`-7.5%` (`23.71 MB` = `44.3 B/land px`, `2.49×` smaller than `dClimate v1.1`)** while lifting `K=16` `Recall@10` from `0.881` to **`0.919`** (`+3.8%`) and matching `FP32` cross-revisit precision (`37.96%` vs. `37.92%` at `K=16`; `38.57%` vs. `38.44%` at `K=128`). Works in frozen `LPCodec1` today via `max_error_map` whenever `subchunk_shape[band] = 1`, and motivates a compact per-channel/per-prefix step header in `LPCodec2`.
   - **Observation-uncertainty smooth-knot sidebands (`LP2-SmoothKnot` on cloudy `Cambridge UK 2023`):** Adapting $\Delta(y, x)$ continuously to clear-observation density $\hat{\sigma}_{\text{obs}}(n_{\text{s2}})$ via a shared 2D $C^0$ Q4 knot grid costs **`66 B` (`0.00006 bits/element`)** and saves **`-3.5%`** over flat-minimum tolerances (`3.11 MB` vs. `3.22 MB`, and **`2.30×` smaller** than `dClimate v1.1`'s `7.15 MB`) without shipping an auxiliary `s2_obs_count` array to decoders.
   - **Block-16 Walsh–Hadamard rotation (`LP2-WHT16`) is unnecessary (`0.0%` gain: `25.72 MB` vs. `25.64 MB`):** Because TESSERA v2 ends with a dense `Linear(512, 128) + non-affine LayerNorm(128)`, per-channel kurtosis is already near-Gaussian (`mean = 3.22`), so orthogonal channel pre-rotation brings no bitrate advantage while spatial AR(2) already exploits 2D/3D correlation directly.
