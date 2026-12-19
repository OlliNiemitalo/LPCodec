# `LPCodecD` Development Corpus: Guide, Visual Tour & Global Scientific Volume Weighting (`71` Arrays)

This document introduces the **71-array (`44`-group, `587.9 MB` / `560.7 MiB` uncompressed across 10 domains, plus `30` companion `sigma/` standard-error arrays totaling `89.6 MB` / `85.4 MiB`)** development corpus used on the `lpcodec2` branch (`67` real-valued integer/floating-point arrays and `4` complex-valued arrays), downloaded by [scripts/download_samples.py](../scripts/download_samples.py), calibrated with native, Matryoshka-weighted, or statistically estimated standard errors via [scripts/noise_estimation.py](../scripts/noise_estimation.py), weighted by worldwide scientific archive shares via [scripts/volume_weights.py](../scripts/volume_weights.py), and verified against SHA-256 checksums in [scripts/sample_checksums.json](../scripts/sample_checksums.json).

Because this corpus spans ten domains — **Earth Observation (`EO`)**, **Satellite Image Time Series (`SITS`)**, **Learned Embeddings**, **Microscopy & Light-Source Detectors**, **Medical Imaging**, **Astrophysics**, **Geophysics & Ocean Acoustics**, **HPC Numerical Simulations**, **Tabular Sensor Logs**, and **Digital Audio** — each entry below explains what the physical measurement represents and why its structure matters for array compression, without assuming domain-specific background.

### How to Read the Diagnostic Figures & Summary Table

- **Left & middle panels**: Representative 2D image slices, vertical cross-sections, 1D traces, or wavelength spectra. For complex-valued arrays ($z = \text{real} + i\cdot\text{imag}$, used in radar and magnetic resonance imaging to record both wave strength and phase), panels show wave amplitude $|z|$ and phase angle $\arg(z)$. Missing data (`nodata` or IEEE 754 `NaN`, "Not-a-Number") is left blank (white in 2D plots, gaps in 1D lines).
- **Right panel (top)**: Distribution of valid values (clipped to the 0.5–99.5th percentiles for readability, or plotted on a $\log_{10}$ scale when values span many orders of magnitude), noting the fraction of missing values (`nodata`), exact zeros (`Exact 0`), and shared trailing zero bits in floating-point significands (`min_tz`, which indicates data that was previously rounded to fewer binary digits).
- **Right panel (bottom) & `Lag-1 ρ` column**: Neighbor-to-neighbor correlation ($\rho$, Pearson correlation between adjacent valid samples from `-1` to `+1`) along each array axis. Values near `1.00` indicate smooth, predictable variation along that axis; values near `0.00` indicate uncorrelated noise or unordered categories; for complex arrays, $|\rho_{\mathbb{C}}|$ measures correlation allowing a constant phase rotation angle.

## Downloading & Verifying the 71-Array Development Corpus

To support compression research, sub-chunking studies, and standard-error-calibrated lossy benchmarking across **1D–5D**, integer, floating-point, and complex dtypes (`int8`, `uint8`, `int16`, `uint16`, `int32`, `int64`, `float32`, `float64`, `complex64`, `complex128`), and diverse `nodata`/`NaN` geometries without requiring Earthdata or Copernicus logins, [scripts/download_samples.py](../scripts/download_samples.py) incrementally downloads all 71 development arrays into `./tmp/sample_data/` (gitignored) as little-endian C-contiguous NumPy `.npy` files, writes per-element or per-band standard-error maps into `./tmp/sample_data/sigma/`, and records complete provenance, noise metadata, and 12-stratum global scientific volume weights in `manifest.json`.

> **Post-Freeze Held-Out Isolation (`lpcodec_heldout_v2`):** All 71 arrays in this document are open for `LPCodecD` prototyping, profiling, and ablation tuning. Final evaluation after format freeze will use a **new, strictly unseen `lpcodec_heldout_v2` suite**; never inspect or tune against `lpcodec_heldout_v2` candidates during development.

```sh
# Inspect available dataset groups, domains, dimensionalities, dtypes, and download sizes
python3 scripts/download_samples.py --list

# Incrementally download and verify the full 1D-5D suite (44 groups, 71 arrays, ~560.7 MiB / 587.9 MB uncompressed)
python3 scripts/download_samples.py

# Or fetch a subset by group, domain (eo/sits/embeddings/microscopy/medical/astrophysics/geophysics/simulation/tabular/audio), or dimensionality
python3 scripts/download_samples.py --domain geophysics simulation medical microscopy embeddings
python3 scripts/download_samples.py --only medical_ct porotomo_das mbari_acoustics sdrbench_hydro_dns exafel_detector tessera_v2
python3 scripts/download_samples.py --ndim 3 4 5

# Verify all 71 primary arrays and all 30 companion sigma arrays against committed SHA-256 checksums
python3 scripts/download_samples.py --verify
```

**Incremental & verifiable design:**
- `manifest.json` is atomically committed after each completed group, so interrupted runs resume cleanly by re-running the same command.
- Each group records a `recipe_hash`; newly added or amended groups are automatically downloaded on re-run without re-fetching unchanged groups.
- Pinned upstream object keys and STAC item IDs live in [scripts/sample_sources.json](../scripts/sample_sources.json), and [scripts/sample_checksums.json](../scripts/sample_checksums.json) stores expected `shape`, `dtype`, `.npy` file SHA-256 (`npy_sha256`), and container-agnostic raw little-endian byte SHA-256 (`data_sha256`).
- Dependencies: Python 3.9+ standard library, `numpy`, `netCDF4` (for NetCDF/HDF5 groups), and `soundfile` / system `libsndfile` / `ffmpeg` / `flac` (for `xiph_audio`).

---

## Corpus Overview (`71` Arrays)

![Corpus overview of sparsity and directional correlation](images/samples/corpus_overview.png)

| Domain | Dim | Dataset | Shape | Dtype | Size | `nodata` | Exact `0` | Lag-1 $\rho$ (per axis) |
| :--- | :---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **EO** | 1D | [`jason3_altitude_1d`](#jason3_altitude_1d) | `35167` | `int32` | 141 KB | 0.0% | 0.0% | `along_track=1.00` |
| **EO** | 1D | [`jason3_range_ocean_1d`](#jason3_range_ocean_1d) | `35167` | `int32` | 141 KB | 24.4% | 0.0% | `along_track=1.00` *(native `σ`)* |
| **EO** | 2D | [`argo_socean_psal_2d`](#8-native-standard-error-expansion--noise-estimation-protocol) | `304 × 396` | `float32` | 482 KB | 28.0% | 0.0% | `profile=0.99, pressure_level=1.00` *(native `σ`)* |
| **EO** | 2D | [`argo_socean_temp_2d`](#8-native-standard-error-expansion--noise-estimation-protocol) | `304 × 396` | `float32` | 482 KB | 28.0% | 0.0% | `profile=0.99, pressure_level=1.00` *(native `σ`)* |
| **EO** | 2D | [`cloudnet_lidar_beta_2d`](#cloudnet_lidar_beta_2d) | `2880 × 370` | `float32` | 4.26 MB | 74.7% | 0.0% | `time=0.88, height=0.82` *(native `σ`)* |
| **EO** | 2D | [`cloudnet_radar_z_2d`](#cloudnet_radar_z_2d) | `2880 × 370` | `float32` | 4.26 MB | 77.6% | 0.0% | `time=0.97, height=0.99` *(native `σ`)* |
| **EO** | 2D | [`esa_worldcover_2d`](#folded-v1-holdout-datasets-16-arrays) | `4096 × 4096` | `uint8` | 16.78 MB | 0.0% | 0.0% | `y=0.92, x=0.95` *(9 nominal classes)* |
| **EO** | 2D | [`jason3_waveforms_2d`](#jason3_waveforms_2d) | `4096 × 104` | `int32` | 1.70 MB | 0.0% | 9.3% | `shot=0.61, range_gate=0.78` |
| **EO** | 2D | [`tropomi_co_2d`](#tropomi_co_2d) | `372 × 215` | `float32` | 320 KB | 36.2% | 0.0% | `scanline=0.82, ground_pixel=0.41` *(native `σ`)* |
| **EO** | 2D | [`tropomi_co_qa_2d`](#tropomi_co_qa_2d) | `372 × 215` | `float32` | 320 KB | 50.9% | 0.0% | `scanline=0.83, ground_pixel=0.44` *(native `σ`)* |
| **EO** | 2D | [`umbra_sar_slc_2d`](#umbra_sar_slc_2d) | `512 × 1024` | `complex64` | 4.19 MB | 0.0% | 0.0% | `azimuth: Re=0.25, \|ρ_C\|=0.24 (-8°), \|z\|=0.60; range: Re=0.19, \|ρ_C\|=0.32 (-14°), \|z\|=0.75` |
| **EO** | 3D | [`aviris_cuprite_3d`](#aviris_cuprite_3d) | `128 × 128 × 224` | `int16` | 7.34 MB | 8.0% | 0.0% | `y=0.85, x=0.84, wavelength=0.67` |
| **EO** | 3D | [`era5_mslp_3d`](#folded-v1-holdout-datasets-16-arrays) | `32 × 512 × 256` | `float32` | 16.78 MB | 0.0% | 0.0% | `time=0.98, lon=1.00, lat=1.00` |
| **EO** | 3D | [`era5_precip_6hr_3d`](#folded-v1-holdout-datasets-16-arrays) | `32 × 512 × 256` | `float32` | 16.78 MB | 6.2% | 8.6% | `time=0.59, lon=0.87, lat=0.83` |
| **EO** | 3D | [`era5_sst_3d`](#folded-v1-holdout-datasets-16-arrays) | `32 × 512 × 256` | `float32` | 16.78 MB | 30.5% | 0.0% | `time=1.00, lon=1.00, lat=1.00` (`-NaN`) |
| **EO** | 3D | [`era5_u10_wind_3d`](#folded-v1-holdout-datasets-16-arrays) | `32 × 512 × 256` | `float32` | 16.78 MB | 0.0% | 0.0% | `time=0.93, lon=0.99, lat=0.97` |
| **EO** | 3D | [`goes18_abi_limb_3d`](#goes18_abi_limb_3d) | `36 × 256 × 256` | `uint16` | 4.72 MB | 19.2% | 0.0% | `time=0.95, y=0.87, x=0.94` |
| **EO** | 3D | [`goes18_abi_rrqpe_3d`](#goes18_abi_rrqpe_3d) | `36 × 256 × 256` | `uint16` | 4.72 MB | 0.0% | 69.3% | `time=0.95, y=0.98, x=0.94` |
| **EO** | 3D | [`hsi_indian_pines_3d`](#folded-v1-holdout-datasets-16-arrays) | `200 × 145 × 145` | `uint16` | 8.41 MB | 0.0% | 0.0% | `band=0.98, y=0.99, x=0.99` |
| **EO** | 3D | [`hsi_paviau_3d`](#folded-v1-holdout-datasets-16-arrays) | `103 × 610 × 340` | `uint16` | 42.72 MB | 0.0% | 0.0% | `band=1.00, y=0.93, x=0.93` |
| **EO** | 3D | [`hsi_salinas_3d`](#folded-v1-holdout-datasets-16-arrays) | `204 × 512 × 217` | `int16` | 45.33 MB | 0.0% | 0.0% | `band=0.98, y=0.99, x=0.99` |
| **EO** | 3D | [`itslive_glacier_vel_3d`](#8-native-standard-error-expansion--noise-estimation-protocol) | `512 × 30 × 30` | `int16` | 922 KB | 6.2% | 0.3% | `observation=0.27, y=0.96, x=0.97` *(native `σ`)* |
| **EO** | 3D | [`noaa_oisst_3d`](#8-native-standard-error-expansion--noise-estimation-protocol) | `16 × 360 × 720` | `int16` | 8.29 MB | 33.4% | 0.0% | `day=1.00, lat=1.00, lon=1.00` *(native `σ`)* |
| **EO** | 3D | [`noaa_ssh_sla_3d`](#noaa_ssh_sla_3d) | `61 × 65 × 129` | `float64` | 4.09 MB | 9.8% | 0.0% | `time=0.97, lat=0.93, lon=0.96` |
| **EO** | 3D | [`tropomi_co_ak_3d`](#tropomi_co_ak_3d) | `128 × 215 × 50` | `float32` | 5.50 MB | 27.9% | 0.0% | `scanline=0.90, ground_pixel=0.85, layer=0.97` |
| **EO** | 4D | [`cmip6_ocean_thetao_4d`](#cmip6_ocean_thetao_4d) | `36 × 40 × 32 × 48` | `float32` | 8.85 MB | 33.3% | 0.0% | `time=1.00, depth=1.00, lat=1.00, lon=1.00` |
| **EO** | 4D | [`cmip6_ocean_thetao_bitround_4d`](#cmip6_ocean_thetao_bitround_4d) | `36 × 40 × 32 × 48` | `float32` | 8.85 MB | 33.3% | 0.0% | `time=1.00, depth=1.00, lat=1.00, lon=1.00` (`min_tz=12`) |
| **EO** | 4D | [`cris_fs_lwir_4d`](#cris_fs_lwir_4d) | `16 × 30 × 9 × 717` | `float32` | 12.39 MB | 0.0% | 0.0% | `scan=0.98, for=0.98, fov=0.99, channel=0.94` *(native `σ`)* |
| **EO** | 4D | [`cris_fs_swir_4d`](#cris_fs_swir_4d) | `16 × 30 × 9 × 637` | `float32` | 11.01 MB | 0.0% | 0.0% | `scan=0.96, for=0.96, fov=0.98, channel=0.97` *(native `σ`)* |
| **EO** | 4D | [`goes18_abi_radm_4d`](#goes18_abi_radm_4d) | `48 × 4 × 128 × 128` | `int16` | 6.29 MB | 0.0% | 0.0% | `time=1.00, band=0.77, y=0.99, x=0.99` |
| **EO** | 5D | [`wb2_ifs_ens_5d`](#wb2_ifs_ens_5d) | `4 × 8 × 32 × 64 × 32` | `float32` | 8.39 MB | 0.0% | 0.0% | `init=0.81, member=0.88, lead=0.95, lon=0.92, lat=0.64` |
| **SITS** | 3D | [`hls_s30_fmask_3d`](#hls_s30_fmask_3d) | `32 × 128 × 128` | `uint8` | 0.52 MB | 38.6% | 0.0% | `time=-0.09, y=0.96, x=0.97` |
| **SITS** | 4D | [`hls_s30_ard_4d`](#hls_s30_ard_4d) | `32 × 6 × 128 × 128` | `int16` | 6.29 MB | 37.2% | 0.0% | `time=0.21, band=0.85, y=0.99, x=0.99` |
| **SITS** | 4D | [`hls_s30_sits_4d`](#hls_s30_sits_4d) | `64 × 4 × 128 × 128` | `int16` | 8.39 MB | 0.0% | 0.0% | `time=0.24, band=0.93, y=0.99, x=0.99` |
| **SITS** | 4D | [`hls_s30_sits_clear_4d`](#hls_s30_sits_clear_4d) | `64 × 4 × 128 × 128` | `int16` | 8.39 MB | 43.6% | 0.0% | `time=0.99, band=0.65, y=0.98, x=0.98` |
| **SITS** | 4D | [`sentinel1_rtc_4d`](#sentinel1_rtc_4d) | `32 × 2 × 128 × 128` | `float32` | 4.19 MB | 0.0% | 0.0% | `time=0.90, pol=0.69, y=0.78, x=0.57` |
| **SITS** | 4D | [`sentinel2_l2a_4d`](#sentinel2_l2a_4d) | `32 × 4 × 128 × 128` | `uint16` | 4.19 MB | 0.0% | 0.0% | `time=0.32, band=0.93, y=1.00, x=1.00` |
| **Embeddings** | 3D | [`tessera_scales_3d`](#tessera_scales_3d) | `9 × 64 × 128` | `float32` | 295 KB | 0.0% | 0.0% | `year=-0.02, y=0.71, x=0.73` |
| **Embeddings** | 4D | [`tessera_embeddings_4d`](#tessera_embeddings_4d) | `9 × 64 × 128 × 128` | `int8` | 9.44 MB | 0.0% | 0.9% | `year=0.69, y=0.94, x=0.95, channel=0.03` |
| **Embeddings** | 4D | [`tessera_v2_matryoshka_4d`](#83-tessera-v2-matryoshka-prefix-weighted-error-tolerances-2-arrays) | `4 × 128 × 64 × 64` | `float32` | 8.39 MB | 0.0% | 2.5% | `year=0.88, band=-0.01, y=0.99, x=0.99` *(Matryoshka `σ`)* |
| **Embeddings** | 4D | [`tessera_v2_matryoshka_int8_4d`](#83-tessera-v2-matryoshka-prefix-weighted-error-tolerances-2-arrays) | `4 × 128 × 64 × 64` | `int8` | 2.10 MB | 0.0% | 2.5% | `year=0.87, band=0.00, y=0.99, x=0.99` *(Matryoshka `σ`)* |
| **Microscopy** | 3D | [`emdb_cryoem_map_3d`](#8-native-standard-error-expansion--noise-estimation-protocol) | `128 × 128 × 128` | `float32` | 8.39 MB | 0.0% | 0.0% | `z=0.88, y=0.88, x=0.87` *(native `σ`)* |
| **Microscopy** | 3D | [`janelia_fibsem_3d`](#janelia_fibsem_3d) | `128 × 128 × 128` | `uint8` | 2.10 MB | 0.0% | 0.0% | `z=0.73, y=0.77, x=0.73` |
| **Microscopy** | 4D | [`cells3d_confocal_4d`](#cells3d_confocal_4d) | `60 × 2 × 128 × 128` | `uint16` | 3.93 MB | 0.0% | 0.0% | `z=0.95, channel=-0.21, y=0.94, x=0.94` |
| **Microscopy** | 4D | [`exafel_diffraction_4d`](#92-corpus-omissions-added-from-the-global-checklist-6-arrays) | `4 × 32 × 185 × 388` | `uint16` | 18.38 MB | 0.0% | 0.0% | `event=0.90, panel=0.20, y=0.31, x=0.29` *(native dark `σ`)* |
| **Medical** | 2D | [`silesia_xray_2d`](#folded-v1-holdout-datasets-16-arrays) | `2230 × 1900` | `uint16` | 8.47 MB | 0.0% | 0.0% | `y=1.00, x=1.00` |
| **Medical** | 3D | [`medical_ct_abdo_3d`](#92-corpus-omissions-added-from-the-global-checklist-6-arrays) | `256 × 178 × 255` | `int16` | 23.24 MB | 46.9% | 0.2% | `z=0.96, y=0.91, x=0.93` *(Hounsfield units)* |
| **Medical** | 3D | [`mri_kspace_complex_3d`](#mri_kspace_complex_3d) | `8 × 320 × 256` | `complex128` | 10.49 MB | 0.0% | 0.0% | `coil: \|ρ_C\|=0.18 (+55°); kx: Re=-0.17, \|ρ_C\|=0.53 (+107°), \|z\|=0.94; ky_line: \|ρ_C\|=0.51 (+50°), \|z\|=0.94` |
| **Medical** | 3D | [`openneuro_mri_t1w_3d`](#openneuro_mri_t1w_3d) | `128 × 160 × 160` | `int16` | 6.55 MB | 12.2% | 0.0% | `z=0.94, y=0.94, x=0.96` |
| **Medical** | 3D | [`openneuro_mri_t2star_complex_3d`](#openneuro_mri_t2star_complex_3d) | `28 × 256 × 256` | `complex64` | 14.68 MB | 0.0% | 6.0% | `z: \|ρ_C\|=0.82 (+4°); y: \|ρ_C\|=0.98 (-1°); x: \|ρ_C\|=0.98 (-0°)` |
| **Medical** | 3D | [`silesia_mr_3d`](#folded-v1-holdout-datasets-16-arrays) | `19 × 512 × 512` | `uint16` | 9.96 MB | 0.0% | 28.1% | `z=0.82, y=0.99, x=0.99` |
| **Medical** | 4D | [`openneuro_fmri_bold_4d`](#openneuro_fmri_bold_4d) | `121 × 32 × 48 × 40` | `int16` | 14.87 MB | 2.5% | 0.0% | `time=1.00, z=0.96, y=0.97, x=0.96` |
| **Astrophysics** | 1D | [`ligo_gw150914_strain_1d`](#ligo_gw150914_strain_1d) | `524288` | `float64` | 4.19 MB | 0.0% | 0.0% | `time=1.00` |
| **Astrophysics** | 1D | [`tess_wasp18b_lc_1d`](#8-native-standard-error-expansion--noise-estimation-protocol) | `20076` | `float32` | 80 KB | 9.0% | 0.0% | `cadence=0.50` *(native `σ`)* |
| **Astrophysics** | 1D | [`wmap_cmb_healpix_1d`](#wmap_cmb_healpix_1d) | `1048576` | `float32` | 4.19 MB | 0.0% | 0.0% | `healpix_nested=0.69` *(native `σ`)* |
| **Astrophysics** | 2D | [`chime_frb_waterfall_2d`](#chime_frb_waterfall_2d) | `8192 × 96` | `float64` | 6.29 MB | 55.4% | 0.1% | `frequency=-0.00, time=0.00` |
| **Astrophysics** | 2D | [`desi_galaxy_spectra_2d`](#8-native-standard-error-expansion--noise-estimation-protocol) | `750 × 2751` | `float32` | 8.25 MB | 19.7% | 0.0% | `target=0.01, wavelength=0.64` *(native `σ`)* |
| **Astrophysics** | 3D | [`jwst_smacs0723_nircam_3d`](#jwst_smacs0723_nircam_3d) | `3 × 512 × 512` | `float32` | 3.15 MB | 0.0% | 0.0% | `filter=0.90, y=0.90, x=0.92` *(native `σ`)* |
| **Astrophysics** | 3D | [`jwst_stephans_quintet_ifu_3d`](#jwst_stephans_quintet_ifu_3d) | `1050 × 43 × 47` | `float32` | 8.48 MB | 44.8% | 0.0% | `wavelength=1.00, y=0.80, x=0.74` *(native `σ`)* |
| **Astrophysics** | 4D | [`alma_antennae_vis_4d`](#alma_antennae_vis_4d) | `70 × 86 × 96 × 2` | `complex64` | 9.25 MB | 34.9% | 0.0% | `time: \|ρ_C\|=0.54, \|z\|=0.80; baseline: \|ρ_C\|=0.55; freq: \|ρ_C\|=0.41; pol: \|ρ_C\|=0.54` |
| **Astrophysics** | 4D | [`sdo_hmi_bvec_4d`](#sdo_hmi_bvec_4d) | `15 × 3 × 256 × 256` | `float32` | 11.80 MB | 14.3% | 0.0% | `time=0.33, component=-0.10, y=0.22, x=0.22` |
| **Geophysics** | 1D | [`mbari_hydrophone_1d`](#92-corpus-omissions-added-from-the-global-checklist-6-arrays) | `2097152` | `int32` | 8.39 MB | 0.0% | 0.0% | `sample=0.99` *(24-bit @ 256 kHz)* |
| **Geophysics** | 2D | [`porotomo_das_2d`](#92-corpus-omissions-added-from-the-global-checklist-6-arrays) | `4096 × 384` | `float32` | 6.29 MB | 0.0% | 0.0% | `time=0.84, channel=0.97` *(borehole DAS)* |
| **Simulation** | 3D | [`miranda_density_3d`](#92-corpus-omissions-added-from-the-global-checklist-6-arrays) | `12 × 384 × 384` | `float64` | 14.16 MB | 0.0% | 0.0% | `z=1.00, y=0.99, x=0.99` *(Rayleigh–Taylor DNS)* |
| **Simulation** | 3D | [`nyx_baryon_density_3d`](#92-corpus-omissions-added-from-the-global-checklist-6-arrays) | `8 × 512 × 512` | `float32` | 8.39 MB | 0.0% | 0.0% | `z=0.67, y=0.77, x=0.74` *(cosmology hydro)* |
| **Tabular** | 1D | [`pco_airq_kafkats_1d`](#folded-v1-holdout-datasets-16-arrays) | `823743` | `int64` | 6.59 MB | 0.0% | 0.0% | `row=1.00` (`GCD = 10⁶`, trimodal cadence) |
| **Tabular** | 1D | [`pco_airq_p03_1d`](#folded-v1-holdout-datasets-16-arrays) | `823743` | `int16` | 1.65 MB | 0.0% | 0.0% | `row=1.00` (`GCD = 3`) |
| **Tabular** | 1D | [`pco_airq_pm25_1d`](#folded-v1-holdout-datasets-16-arrays) | `823743` | `int16` | 1.65 MB | 0.0% | 12.0% | `row=0.99` |
| **Tabular** | 1D | [`pco_airq_timestamp_1d`](#folded-v1-holdout-datasets-16-arrays) | `823743` | `int64` | 6.59 MB | 0.0% | 0.0% | `row=1.00` (`GCD = 10³`) |
| **Audio** | 1D | [`xiph_ed_audio_mono_1d`](#folded-v1-holdout-datasets-16-arrays) | `2880000` | `int16` | 5.76 MB | 0.0% | 0.3% | `sample=0.98` |
| **Audio** | 2D | [`xiph_ed_audio_stereo_2d`](#folded-v1-holdout-datasets-16-arrays) | `2880000 × 2` | `int16` | 11.52 MB | 0.0% | 0.3% | `sample=0.98, channel=0.46` |

---

## 1. Earth Observation (1D–5D)

### 1.1 1D Altimetry

#### `jason3_altitude_1d`
- **Array**: `1D (35167)` `[along_track]`, `int32` (137 KB), `nodata=2147483647` (0.0% missing).
- **Source**: NOAA NCEI Jason-3 GDR-F SGDR (Cycle 300, Pass 159).

![jason3_altitude_1d](images/samples/jason3_altitude_1d.png)

A continuous 20 Hz orbital trajectory spanning half a revolution. The 1st difference $\Delta x$ is a smooth ramp and the 2nd difference $\Delta^2 x$ stays near zero with tiny integer quantization noise — an ideal test case for 2nd-order linear prediction (exact 2nd-order differencing collapses almost all dynamic range).

#### `jason3_range_ocean_1d`
- **Array**: `1D (35167)` `[along_track]`, `int32` (137 KB), `nodata=2147483647` (24.4% missing).
- **Source**: NOAA NCEI Jason-3 GDR-F SGDR (Cycle 300, Pass 159).

![jason3_range_ocean_1d](images/samples/jason3_range_ocean_1d.png)

Ku-band ocean altimeter range along the same pass as `jason3_altitude_1d`, but interrupted by land, sea-ice, and coastal fill gaps. The zoomed window shows short, irregular 1D dropouts interspersed with smooth ocean segments, testing how predictors handle gap re-entry without velocity-shock spikes.

---

### 1.2 2D Curtains, Waveforms & Swaths

#### `cloudnet_lidar_beta_2d`
- **Array**: `2D (2880 × 370)` `[time, height]`, `float32` (4.06 MB), `nodata=NaN` (74.7% missing).
- **Source**: FMI / ACTRIS Cloudnet Hyytiälä Categorize (2024-07-05).

![cloudnet_lidar_beta_2d](images/samples/cloudnet_lidar_beta_2d.png)

A 24-hour vertical lidar attenuated backscatter curtain (`30 s` time steps × `370` height bins). Three-quarters of the array is clear-sky/attenuated `NaN`; valid values are strictly positive and span ~7 orders of magnitude ($10^{-11}$ to $6\times 10^{-4}$), with strong horizontal layering and sharp cloud-base spikes.

#### `cloudnet_radar_z_2d`
- **Array**: `2D (2880 × 370)` `[time, height]`, `float32` (4.06 MB), `nodata=NaN` (77.6% missing).
- **Source**: FMI / ACTRIS Cloudnet Hyytiälä Categorize (2024-07-05).

![cloudnet_radar_z_2d](images/samples/cloudnet_radar_z_2d.png)

Co-located cloud radar reflectivity (dBZ) from the same day. Like the lidar curtain it is ~78% `NaN`, but values are smooth in both time ($\rho=0.97$) and height ($\rho=0.99$) and cross `0 dBZ` smoothly inside precipitating columns, exercising zero-crossing `float32` prediction alongside heavy `NaN` sparsity.

#### `jason3_waveforms_2d`
- **Array**: `2D (4096 × 104)` `[shot, range_gate]`, `int32` (1.62 MB), no `nodata` (9.3% exact `0`).
- **Source**: NOAA NCEI Jason-3 GDR-F SGDR (Cycle 300, Pass 159).

![jason3_waveforms_2d](images/samples/jason3_waveforms_2d.png)

20 Hz radar altimeter return echoes (`4096` shots × `104` range gates). Each waveform consists of a low-amplitude thermal-noise floor (`gates 0–25`, many exact `0`s), a steep leading edge around gate ~32, and a noisy exponential trailing decay — creating strongly non-stationary variance along the `range_gate` axis.

#### `tropomi_co_2d`
- **Array**: `2D (372 × 215)` `[scanline, ground_pixel]`, `float32` (312 KB), `nodata=NaN` (36.2% missing).
- **Source**: ESA Sentinel-5P TROPOMI NRTI `L2__CO` (2024-07-01).

![tropomi_co_2d](images/samples/tropomi_co_2d.png)

Total-column carbon monoxide over a push-broom orbital swath. Missing values form heavily fragmented, cloud-peppered holes rather than clean contiguous blocks. Along-track correlation (`scanline`, $\rho=0.82$) is roughly twice as strong as across-track correlation (`ground_pixel`, $\rho=0.41$), which also reflects across-track striping.

#### `tropomi_co_qa_2d`
- **Array**: `2D (372 × 215)` `[scanline, ground_pixel]`, `float32` (312 KB), `nodata=NaN` (50.9% missing).
- **Source**: ESA Sentinel-5P TROPOMI NRTI `L2__CO` (2024-07-01, `qa_value > 0.5` filtered).

![tropomi_co_qa_2d](images/samples/tropomi_co_qa_2d.png)

The same CO swath after quality-assurance filtering, raising `NaN` sparsity from 36.2% to 50.9% and fragmenting valid runs even further while preserving the anisotropic `scanline` vs. `ground_pixel` correlation structure.

#### `umbra_sar_slc_2d`
- **Array**: `2D (512 × 1024)` `[azimuth, range]`, `complex64` (4.00 MB), `nodata=NaN` (0.0% missing).
- **Source**: Umbra Space Open Data X-band Spotlight SAR SICD (`RE32F_IM32F`, Melbourne, Australia, VV polarization, AWS Open Data, CC BY 4.0).

![umbra_sar_slc_2d](images/samples/umbra_sar_slc_2d.png)

Native `complex64` Single-Look Complex (SLC) X-band Spotlight SAR over urban Melbourne. The amplitude image shows sharp street grids, buildings, and bright point-target sidelobes spanning >5 decades ($2.6 \times 10^{-5}$ to $25.2$), while phase varies rapidly across coherent speckle with modest complex autocorrelation ($|\rho_{\mathbb{C}}| = 0.24$ in azimuth at $-8^\circ$, $0.32$ in range at $-14^\circ$) and strong amplitude envelope correlation ($\rho_{|z|} = 0.60 / 0.75$). Nearly half of adjacent real/imaginary pairs cross zero (`47.6%`).

---

### 1.3 3D Cubes & Spatio-Temporal Grids

#### `aviris_cuprite_3d`
- **Array**: `3D (128 × 128 × 224)` `[y, x, wavelength]`, `int16` (7.00 MB), `nodata=0` (8.0% missing).
- **Source**: NASA AVIRIS Cuprite hyperspectral scene (`danaroth/cuprite`).

![aviris_cuprite_3d](images/samples/aviris_cuprite_3d.png)

A 224-band airborne hyperspectral radiance cube over Cuprite, Nevada. The spectral traces show smooth reflectance/radiance curves interrupted by two contiguous bands of dead $\text{H}_2\text{O}$ absorption channels (`nodata=0`, 8% of the cube) that occur at identical `wavelength` indices across all pixels.

#### `goes18_abi_limb_3d`
- **Array**: `3D (36 × 256 × 256)` `[time, y, x]`, `uint16` (4.50 MB), `nodata=65535` (19.2% missing).
- **Source**: NOAA GOES-18 ABI Full-Disk (AWS Open Data, 6 h at 10-min cadence).

![goes18_abi_limb_3d](images/samples/goes18_abi_limb_3d.png)

Geostationary infrared/radiance crop straddling the circular Earth limb. Outer space produces a stationary curved `nodata=65535` region (19.2%) visible in both the spatial frame and the `time × x` Hovmöller slice, while clouds advect smoothly across the valid Earth disk ($\rho_t=0.95, \rho_x=0.94$).

#### `goes18_abi_rrqpe_3d`
- **Array**: `3D (36 × 256 × 256)` `[time, y, x]`, `uint16` (4.50 MB), `nodata=65535` (0.0% missing, **69.3% exact `0`**).
- **Source**: NOAA GOES-18 ABI Rain Rate / QPE (AWS Open Data, 6 h at 10-min cadence).

![goes18_abi_rrqpe_3d](images/samples/goes18_abi_rrqpe_3d.png)

Quantitative precipitation estimate over 6 hours. Almost 70% of all samples are exact `0` (no rain), punctuated by compact, smoothly advecting convective rain cores. This is the primary benchmark for sparse-zero / dominant-background coding where symbol-by-symbol prefix codes would otherwise hit a 1 bit/sample floor.

#### `noaa_ssh_sla_3d`
- **Array**: `3D (61 × 65 × 129)` `[time, lat, lon]`, `float64` (3.90 MB), `nodata=NaN` (9.8% missing).
- **Source**: NOAA CoastWatch ERDDAP Sea-Level Anomaly (61 daily grids).

![noaa_ssh_sla_3d](images/samples/noaa_ssh_sla_3d.png)

Daily sea-surface height anomaly (`float64`) around complex coastlines (9.8% land `NaN`). Values cross zero smoothly in space and time ($\rho \in [0.93, 0.97]$ on all three axes) and originate from a `1e-4 m` decimal scale grid stored in `float64`, testing both zero-crossing float prediction and bit-exact decimal-scale coding.

#### `tropomi_co_ak_3d`
- **Array**: `3D (128 × 215 × 50)` `[scanline, ground_pixel, layer]`, `float32` (5.25 MB), `nodata=NaN` (27.9% missing).
- **Source**: ESA Sentinel-5P TROPOMI NRTI `L2__CO` averaging kernels (2024-07-01).

![tropomi_co_ak_3d](images/samples/tropomi_co_ak_3d.png)

50-layer vertical averaging kernels paired with the TROPOMI CO retrieval. Missingness is column-invariant (entire 50-layer vertical profiles are either valid or `NaN`), and valid profiles vary very smoothly with pressure layer ($\rho_{\text{layer}}=0.97$).

---

### 1.4 4D Ocean, Sounder & Geostationary Cubes

#### `cmip6_ocean_thetao_4d`
- **Array**: `4D (36 × 40 × 32 × 48)` `[time, depth, lat, lon]`, `float32` (8.44 MB), `nodata=NaN` (33.3% missing).
- **Source**: CMIP6 NASA-GISS ocean potential temperature (`thetao`, 36 monthly steps).

![cmip6_ocean_thetao_4d](images/samples/cmip6_ocean_thetao_4d.png)

Three years of monthly 3D ocean temperature (`°C`). One-third of the volume is static land and seafloor bathymetry `NaN` (clearly visible as a stepped terrain profile in the `depth × lon` section). Valid water cells are strictly positive and extremely smooth along all four axes ($\rho = 1.00$).

#### `cmip6_ocean_thetao_bitround_4d`
- **Array**: `4D (36 × 40 × 32 × 48)` `[time, depth, lat, lon]`, `float32` (8.44 MB), `nodata=NaN` (33.3% missing, `min_tz=12`).
- **Source**: Same CMIP6 `thetao` volume after `BitRound(keepbits=11)` mantissa grooming.

![cmip6_ocean_thetao_bitround_4d](images/samples/cmip6_ocean_thetao_bitround_4d.png)

Physically indistinguishable from `cmip6_ocean_thetao_4d` at the slice level, but the IEEE 754 bit-plane occupancy chart reveals that the bottom 12 mantissa bits (`bits 0–11`) are identically `0` across every valid value (`min_tz=12`). This directly tests trailing-zero stripping in bit-exact float codecs.

#### `cris_fs_lwir_4d`
- **Array**: `4D (16 × 30 × 9 × 717)` `[scan, for, fov, channel]`, `float32` (11.82 MB), no `nodata`.
- **Source**: NOAA-20 JPSS CrIS Full-Spectral-Resolution LWIR radiances (AWS Open Data).

![cris_fs_lwir_4d](images/samples/cris_fs_lwir_4d.png)

Hyperspectral longwave infrared sounder radiances (`16` scans × `30` fields of regard × `9` fields of view × `717` spectral channels). All values are strictly positive (`6.8–84.8`) and highly correlated across all four axes ($\rho \in [0.94, 0.99]$), with rich atmospheric absorption structure across channels.

#### `cris_fs_swir_4d`
- **Array**: `4D (16 × 30 × 9 × 637)` `[scan, for, fov, channel]`, `float32` (10.50 MB), no `nodata`.
- **Source**: NOAA-20 JPSS CrIS Full-Spectral-Resolution SWIR radiances (AWS Open Data).

![cris_fs_swir_4d](images/samples/cris_fs_swir_4d.png)

Shortwave infrared companion to `cris_fs_lwir_4d` (`637` channels). Unlike LWIR, SWIR radiances drop to tiny amplitudes and cross zero (`-0.035` to `+1.05`) in dark absorption bands, exposing the IEEE 754 zero-crossing exponent chasm if floats are mapped naively.

#### `goes18_abi_radm_4d`
- **Array**: `4D (48 × 4 × 128 × 128)` `[time, band, y, x]`, `int16` (6.00 MB), `nodata=4095` (0.0% missing).
- **Source**: NOAA GOES-18 ABI Mesoscale (`RadM`, 48 1-minute frames × 4 IR bands).

![goes18_abi_radm_4d](images/samples/goes18_abi_radm_4d.png)

High-cadence (1-minute) geostationary mesoscale imagery across 4 infrared bands. Spatial ($\rho_{xy}=0.99$) and temporal ($\rho_t=1.00$) continuity are both exceptionally high, while cross-band correlation ($\rho_{\text{band}}=0.77$) is moderate because the 4 IR channels sense different atmospheric levels.

---

### 1.5 5D Ensemble Weather Forecast

#### `wb2_ifs_ens_5d`
- **Array**: `5D (4 × 8 × 32 × 64 × 32)` `[init_time, member, lead_time, lon, lat]`, `float32` (8.00 MB), `nodata=NaN` (0.0% missing).
- **Source**: Google Cloud WeatherBench2 ECMWF IFS Ensemble (Zarr).

![wb2_ifs_ens_5d](images/samples/wb2_ifs_ens_5d.png)

A 5D global ensemble forecast cube (`4` init times × `8` members × `32` 6-hourly lead times × `64 × 32` grid) of a zero-crossing atmospheric field. The ensemble plume shows tight agreement among the 8 members at short lead times that gradually diverges over the 8-day forecast window, with strong correlation along `lead_time` ($\rho=0.95$), `lon` ($\rho=0.92$), and `member` ($\rho=0.88$).

---

## 2. Satellite Image Time Series (SITS)

#### `hls_s30_fmask_3d`
- **Array**: `3D (32 × 128 × 128)` `[time, y, x]`, `uint8` (0.50 MB), `nodata=255` (38.6% missing).
- **Source**: NASA Harmonized Landsat Sentinel-2 (HLS S30, Microsoft Planetary Computer).

![hls_s30_fmask_3d](images/samples/hls_s30_fmask_3d.png)

Categorical cloud/shadow/water quality bitmask (`Fmask`) across 32 dates. Diagonal satellite swath boundaries produce 38.6% `nodata=255` fill, and valid pixels take only ~35 discrete bitmask codes that form large constant spatial regions ($\rho_{xy} \approx 0.96$) but jump abruptly from date to date ($\rho_t = -0.09$) as clouds come and go.

#### `hls_s30_ard_4d`
- **Array**: `4D (32 × 6 × 128 × 128)` `[time, band, y, x]`, `int16` (6.00 MB), `nodata=-9999` (37.2% missing).
- **Source**: NASA HLS S30 Analysis-Ready Data (6 spectral bands × 32 dates).

![hls_s30_ard_4d](images/samples/hls_s30_ard_4d.png)

Six-band surface reflectance stack paired with `hls_s30_fmask_3d`. Notice the sharp diagonal swath edge in the spatial frame (`nodata=-9999`) and the large unmasked cloud spikes in the pixel time series, which pull temporal autocorrelation down to $\rho_t = 0.21$ even though spatial ($\rho_{xy}=0.99$) and spectral ($\rho_{\text{band}}=0.85$) correlations remain high.

#### `hls_s30_sits_4d`
- **Array**: `4D (64 × 4 × 128 × 128)` `[time, band, y, x]`, `int16` (8.00 MB), `nodata=-9999` (0.0% missing).
- **Source**: NASA HLS S30 1-year time series (64 dates × 4 bands, all-weather).

![hls_s30_sits_4d](images/samples/hls_s30_sits_4d.png)

A full-year (64-date) 4-band Sentinel-2/HLS reflectance series with zero swath gaps. Unmasked clouds appear as frequent high-reflectance spikes across all 4 bands, keeping $\rho_t = 0.24$ while spatial ($\rho_{xy}=0.99$) and cross-band ($\rho_{\text{band}}=0.93$) correlations are very strong.

#### `hls_s30_sits_clear_4d`
- **Array**: `4D (64 × 4 × 128 × 128)` `[time, band, y, x]`, `int16` (8.00 MB), `nodata=-9999` (43.6% missing).
- **Source**: Same 64-date HLS S30 stack with Fmask cloud/shadow pixels masked to `-9999`.

![hls_s30_sits_clear_4d](images/samples/hls_s30_sits_clear_4d.png)

Masking out clouds (`43.6%` dynamic irregular holes, visible in the spatial slice) removes the bright cloud spikes and reveals the underlying seasonal vegetation phenology cycle in the time series — jumping temporal autocorrelation from `0.24` to **`0.99`**. Comparing `hls_s30_sits_4d` vs. `hls_s30_sits_clear_4d` illustrates how cloud masking fundamentally changes which axes are most predictable.

#### `sentinel1_rtc_4d`
- **Array**: `4D (32 × 2 × 128 × 128)` `[time, pol, y, x]`, `float32` (4.00 MB), `nodata=NaN` (0.0% missing).
- **Source**: Copernicus Sentinel-1 Radiometrically Terrain-Corrected (RTC) SAR (Planetary Computer).

![sentinel1_rtc_4d](images/samples/sentinel1_rtc_4d.png)

32-pass dual-polarization (`VV`, `VH`) synthetic aperture radar backscatter over 1+ year. Multiplicative SAR speckle makes single frames granular ($\rho_x=0.57, \rho_y=0.78$) with a heavy right tail spanning several orders of magnitude, whereas persistent ground scatterers make the `time` axis significantly more correlated ($\rho_t=0.90$) than space.

#### `sentinel2_l2a_4d`
- **Array**: `4D (32 × 4 × 128 × 128)` `[time, band, y, x]`, `uint16` (4.00 MB), `nodata=0` (0.0% missing).
- **Source**: Element84 `sentinel-cogs` Sentinel-2 L2A 10 m bands (AWS Open Data).

![sentinel2_l2a_4d](images/samples/sentinel2_l2a_4d.png)

32-date × 4-band 10 m multispectral `uint16` series. Like `hls_s30_sits_4d`, unmasked clouds create sporadic temporal jumps ($\rho_t=0.32$), while within each date the 10 m spatial field ($\rho_{xy}=1.00$) and the 4 optical bands ($\rho_{\text{band}}=0.93$) are tightly correlated.

---

## 3. Geospatial Embeddings

#### `tessera_scales_3d`
- **Array**: `3D (9 × 64 × 128)` `[year, y, x]`, `float32` (288 KB), `nodata=0.0` (0.0% missing).
- **Source**: Cambridge TESSERA v1 geospatial foundation-model embeddings (2017–2025).

![tessera_scales_3d](images/samples/tessera_scales_3d.png)

Per-pixel dequantization scale factors accompanying the 9-year TESSERA embeddings. Values are spatially structured ($\rho_{xy} \approx 0.72$) over a narrow positive range (`0.038–0.092`), but vary independently from year to year ($\rho_{\text{year}} = -0.02$).

#### `tessera_embeddings_4d`
- **Array**: `4D (9 × 64 × 128 × 128)` `[year, y, x, channel]`, `int8` (9.00 MB), no `nodata` (0.9% exact `0`).
- **Source**: Cambridge TESSERA v1 128-D annual embeddings (2017–2025).

![tessera_embeddings_4d](images/samples/tessera_embeddings_4d.png)

Quantized `int8` 128-dimensional learned feature maps over 9 years. The `year × channel` heatmap at a single pixel makes the axis asymmetry unmistakable: adjacent spatial pixels ($\rho_{xy} \approx 0.94$) and consecutive years ($\rho_{\text{year}} = 0.69$) are strongly coherent, whereas adjacent embedding channels are nearly orthogonal ($\rho_{\text{channel}} = 0.03$) — demonstrating why correlation-aware sub-chunking should shrink the `channel` dimension rather than predict across it.

---

## 4. Microscopy

#### `janelia_fibsem_3d`
- **Array**: `3D (128 × 128 × 128)` `[z, y, x]`, `uint8` (2.00 MB), no `nodata`.
- **Source**: HHMI Janelia OpenOrganelle FIB-SEM volume electron microscopy.

![janelia_fibsem_3d](images/samples/janelia_fibsem_3d.png)

Isotropic 3D focused-ion-beam scanning electron microscopy (`uint8`). Both orthogonal slices show fine-grained ultrastructural membranes and acquisition shot noise; all three spatial axes exhibit nearly identical moderate autocorrelation ($\rho \in [0.73, 0.77]$) and a narrow bell-shaped intensity distribution centered near `153`.

#### `cells3d_confocal_4d`
- **Array**: `4D (60 × 2 × 128 × 128)` `[z, channel, y, x]`, `uint16` (3.75 MB), no `nodata`.
- **Source**: Allen Institute for Cell Science 3D confocal fluorescence microscopy (`cells3d`).

![cells3d_confocal_4d](images/samples/cells3d_confocal_4d.png)

Two-channel 3D fluorescence stack of human cells: channel 0 stains cell membranes (green) and channel 1 stains nuclei (magenta). Spatial correlation is high in all three dimensions ($\rho_{z,y,x} \in [0.94, 0.95]$), while the two biological channels are spatially mutually exclusive and thus negatively correlated ($\rho_{\text{channel}} = -0.21$) with distinct intensity histograms.

---

## 5. Medical Imaging

#### `openneuro_mri_t1w_3d`
- **Array**: `3D (128 × 160 × 160)` `[z, y, x]`, `int16` (6.25 MB), `nodata=0` (12.2% missing).
- **Source**: OpenNeuro structural T1-weighted brain MRI (AWS Open Data).

![openneuro_mri_t1w_3d](images/samples/openneuro_mri_t1w_3d.png)

Isotropic 3D structural brain scan (`int16`). Exact-zero air background outside the head accounts for 12.2% of the volume (`nodata=0`), while anatomical tissue exhibits smooth 3D continuity ($\rho_{z,y,x} \in [0.94, 0.96]$) and a right-skewed multi-tissue intensity distribution.

#### `openneuro_fmri_bold_4d`
- **Array**: `4D (121 × 32 × 48 × 40)` `[time, z, y, x]`, `int16` (14.18 MB), `nodata=0` (2.5% missing).
- **Source**: OpenNeuro resting-state BOLD fMRI time series (AWS Open Data, 121 volumes).

![openneuro_fmri_bold_4d](images/samples/openneuro_fmri_bold_4d.png)

Four-dimensional functional MRI volume (`121` repetition times × `32 × 48 × 40` voxels). Each voxel's BOLD trace fluctuates only slightly around a nearly constant baseline intensity ($\rho_t = 1.00$), making `time` by far the strongest prediction axis alongside smooth 3D anatomy ($\rho_{z,y,x} \in [0.96, 0.97]$).

#### `mri_kspace_complex_3d`
- **Array**: `3D (8 × 320 × 256)` `[coil, kx, ky_line]`, `complex128` (10.00 MB), `nodata=NaN` (0.0% missing).
- **Source**: Zenodo `19086853` Multi-Coil Free-Breathing Breast MRI k-space (Isaieva et al., MRM 2023, CC BY 4.0).

![mri_kspace_complex_3d](images/samples/mri_kspace_complex_3d.png)

Raw multi-coil scanner k-space in native `complex128` centered on the $k=0$ DC peak (6 decades of magnitude range, $5.7\times 10^{-9}$ to $7.2\times 10^{-3}$). An off-center anatomical field of view induces a strong linear phase ramp across k-space: along `kx`, real-only autocorrelation looks weakly negative ($\rho_{\text{Re}} = -0.17$), whereas complex autocorrelation is strong ($|\rho_{\mathbb{C}}| = 0.53$ at $+107^\circ$ rotation per sample; $+50^\circ$ along `ky_line`, $|\rho_{\mathbb{C}}| = 0.51$) and magnitude envelope correlation exceeds `0.93` on both spatial frequency axes.

#### `openneuro_mri_t2star_complex_3d`
- **Array**: `3D (28 × 256 × 256)` `[z, y, x]`, `complex64` (14.00 MB), `nodata=NaN` (0.0% missing, `6.0%` exact `0+0j`).
- **Source**: OpenNeuro `ds003990` sub-01 7-Tesla T2\*-weighted Complex Brain MRI (`part-mag` + `part-phase`, AWS Open Data, CC0).

![openneuro_mri_t2star_complex_3d](images/samples/openneuro_mri_t2star_complex_3d.png)

Spatial-domain 7-Tesla high-resolution complex brain MRI combining native magnitude and phase images. Unlike raw k-space or SAR SLC, both real and imaginary components are smooth across cortical and vascular anatomy ($\rho_{y,x} \approx 0.98$, $\rho_z \approx 0.82$, negligible inter-voxel phase offset $\theta \in [-1^\circ, +4^\circ]$), punctuated by smooth $2\pi$ magnetic-susceptibility phase wraps and `6.0%` exact `0+0j` air background outside the skull.

---

## 6. Astrophysics & Radio / Solar Astronomy (1D–4D)

#### `ligo_gw150914_strain_1d`
- **Array**: `1D (524288)` `[time]`, `float64` (4.00 MB), no `nodata`.
- **Source**: LIGO/Virgo GWOSC `GW150914` Hanford `H1` 16,384 Hz Strain (`GWTC-1 v3`, CC BY 4.0).

![ligo_gw150914_strain_1d](images/samples/ligo_gw150914_strain_1d.png)

32-second 16,384 Hz gravitational-wave strain time series centered on the first binary black hole detection `GW150914`. Although sample-to-sample correlation is $\rho = 0.996$ (dominated by the steep $f^{-4}$ low-frequency seismic wall below 20 Hz), the amplitude spectral density spans $>4$ orders of magnitude with narrow 60 Hz power harmonics, ~500 Hz suspension violin-mode spectral lines, and high-frequency quantum shot noise around zero (`±7.9e-19`).

#### `wmap_cmb_healpix_1d`
- **Array**: `1D (1048576)` `[healpix_nested]`, `float32` (4.00 MB), `nodata=NaN` (0.0% missing).
- **Source**: NASA GSFC LAMBDA WMAP DR5 9-Year W-Band (`94 GHz`) Sky Map (`Nside=512`, `NESTED`, Public Domain).

![wmap_cmb_healpix_1d](images/samples/wmap_cmb_healpix_1d.png)

Spherical Cosmic Microwave Background thermodynamic temperature map (`mK`) stored in **1D `NESTED` HEALPix** (Morton Z-order quadtree indexing, the native pixel ordering of `HATS` and `healpy` Zarr catalogs). Folding the 2D sphere along a Z-order curve yields multiscale 1D jumps ($\rho = 0.69$) across zero-crossing CMB anisotropies (`-0.22..+0.28 mK`, 41% negative) plus bright Galactic foreground radio point sources (`+11.3 mK`).

#### `chime_frb_waterfall_2d`
- **Array**: `2D (8192 × 96)` `[frequency, time]`, `float64` (6.00 MB), `nodata=NaN` (55.4% missing).
- **Source**: CHIME/FRB Catalog 1 `FRB20180911A` Calibrated Dynamic Spectrum (CANFAR DOI `10.11570/21.0007`).

![chime_frb_waterfall_2d](images/samples/chime_frb_waterfall_2d.png)

De-dispersed radio time-frequency waterfall across the central 500–700 MHz band (`8,192` narrow channels × `96` 0.983 ms bins). Terrestrial TV/LTE Radio Frequency Interference (RFI) excises `55.4%` of the array in contiguous horizontal `NaN` channel stripes, while unflagged channels carry zero-mean radiometer noise ($\rho \approx 0.00$, 50% zero-crossings) punctuated by a sharp single-bin extragalactic Fast Radio Burst at `t=42`.

#### `jwst_smacs0723_nircam_3d`
- **Array**: `3D (3 × 512 × 512)` `[filter, y, x]`, `float32` (3.00 MB), `nodata=NaN` (0.0% missing).
- **Source**: STScI MAST JWST Early Release Observations `jw02736` SMACS J0723.3-7327 NIRCam (`F277W`, `F356W`, `F444W`, AWS Open Data, Public Domain).

![jwst_smacs0723_nircam_3d](images/samples/jwst_smacs0723_nircam_3d.png)

Co-registered 3-filter long-wavelength NIRCam cutout of the **JWST First Deep Field** galaxy cluster SMACS 0723 (`MJy/sr`). Over 85% of pixels sit on a low-variance zodiacal sky-background noise floor (`~0.12–0.25 MJy/sr`, $\sigma_{\text{sky}} \approx 0.002\text{ MJy/sr}$), punctuated by gravitationally lensed galaxy arcs and $>1.7\times 10^5 \sigma_{\text{sky}}$ foreground stars (`373.7 MJy/sr`) with 6-point diffraction spikes — the canonical astronomical regime for both heavy-tailed lossless coding and `fpack`-style sky-$`\sigma`$ quantization.

#### `jwst_stephans_quintet_ifu_3d`
- **Array**: `3D (1050 × 43 × 47)` `[wavelength, y, x]`, `float32` (8.09 MB), `nodata=NaN` (44.8% missing).
- **Source**: STScI MAST JWST ERO `jw02732` Stephan's Quintet MIRI MRS CH1-short IFU Spectral Cube (AWS Open Data, Public Domain).

![jwst_stephans_quintet_ifu_3d](images/samples/jwst_stephans_quintet_ifu_3d.png)

1,050-channel Mid-Infrared Instrument Integral-Field-Unit (IFU) spectral cube centered on the Seyfert 2 active galactic nucleus of NGC 7319 in Stephan's Quintet. The rotated rectangular IFU sky footprint leaves `44.8%` `NaN` border voxels, while valid spaxels combine strong spectral continuity ($\rho_\lambda = 1.00$), Doppler-broadened emission lines peaking at `5,399 MJy/sr` in the AGN core, and zero-crossing background noise (`p5 = -28.5 MJy/sr`, `median_err = 12.2 MJy/sr`) in outer halo spaxels.

#### `sdo_hmi_bvec_4d`
- **Array**: `4D (15 × 3 × 256 × 256)` `[time, component, y, x]`, `float32` (11.25 MB), `nodata=0.0` (14.3% off-limb space).
- **Source**: NASA HelioCloud `SDOML v2` SDO/HMI Photospheric Vector Magnetogram (`2014` Solar Cycle 24 Maximum, AWS Open Data, CC BY 4.0).

![sdo_hmi_bvec_4d](images/samples/sdo_hmi_bvec_4d.png)

3-hour (`15 × 12-min` cadence) 3-component solar photospheric magnetic field cube (`[Bx, By, Bz]` in Gauss) spanning an active bipolar sunspot group (`-2,367` to `+1,743 G`) and the eastern solar limb (`14.3%` circular `0.0` off-disk space). Quiet-Sun granulation crosses `0.0 G` every few pixels ($\rho_{y,x} \approx 0.22$, $\rho_t = 0.33$), while the three vector components are weakly negatively correlated ($\rho_{\text{comp}} = -0.10$).

#### `alma_antennae_vis_4d`
- **Array**: `4D (70 × 86 × 96 × 2)` `[time, baseline, frequency, polarization]`, `complex64` (8.82 MB), `nodata=NaN` (34.9% missing).
- **Source**: NRAO `XRADIO` MeasurementSet v4 (`ps.zarr`) ALMA Band 7 CO(3–2) Visibilities of the Antennae Galaxies (`NGC 4038/4039`).

![alma_antennae_vis_4d](images/samples/alma_antennae_vis_4d.png)

Four-dimensional radio interferometry visibility tensor from NRAO's `XRADIO` Zarr v2/v3 MeasurementSet v4 test archive, combining `70` time integrations, `86` antenna-pair baselines, `96` spectral channels across the bright CO(3–2) emission line (peaking at channel 47), and dual linear polarizations (`[XX, YY]`), with `34.9%` `NaN`-flagged shadowed/offline baselines. Magnitude correlation is strong across `time`, `baseline`, and `polarization` ($\rho_{|z|} \approx 0.81$), making this our first **4D and `NaN`-masked complex dataset**.

---

## 7. Folded v1 Holdout Datasets (16 Arrays)

The 16 primary datasets from `LPCodec1`'s former held-out evaluation (`232.54 MB`) are downloaded into `./tmp/sample_data/` by [scripts/download_samples.py](../scripts/download_samples.py):

- ** Airborne & Satellite Hyperspectral Imaging Cubes (`hsi_benchmark`, domain `eo`):** `hsi_indian_pines_3d` (`200×145×145` `uint16`), `hsi_salinas_3d` (`204×512×217` `int16`), and `hsi_paviau_3d` (`103×610×340` `uint16`). Each 3D cube records `103`–`204` narrow color/infrared wavelength bands over a 2D ground scene (`[band, y, x]`), with strong smoothness both spatially and from one wavelength band to the next (`13–14`-bit sensor range).
- **16-Bit Medical Scans from the Silesia Corpus (`silesia_medical`, domain `medical`):** `silesia_mr_3d` (`19×512×512` `uint16`, a 19-slice 3D head magnetic resonance scan where `28.1%` of voxels are exact `0` air outside the head) and `silesia_xray_2d` (`2230×1900` `uint16`, a high-resolution 2D medical X-ray image).
- **Global Climate Reanalysis Grids (`arco_era5`, domain `eo`):** Four `32×512×256` `float32` 6-hourly global weather grids from the Copernicus ERA5 archive: `era5_mslp_3d` (smooth sea-level atmospheric pressure), `era5_u10_wind_3d` (eastward surface wind speed that crosses positive and negative values), `era5_precip_6hr_3d` (6-hour rainfall with `6.2%` missing `NaN` values and `8.6%` exact `0.0` dry cells), and `era5_sst_3d` (ocean surface temperature where `30.5%` of grid cells are land marked with negative-sign `NaN` bit patterns `0xffc00000`).
- **Categorical Land-Cover Map (`esa_worldcover`, domain `eo`):** `esa_worldcover_2d` (`4096×4096` `uint8`), a 10-meter-resolution map of southern Finland where each pixel stores one of 9 unordered category codes (`10 = tree cover`, `40 = cropland`, `30 = grassland`, `50 = built-up`, `80 = water`, etc.) — testing discrete label maps where numerical subtraction between class numbers has no physical meaning.
- **Tabular Air-Quality Sensor Logs (`pco_air_quality`, domain `tabular`):** Four `823,743`-row 1D columns from a particulate-matter sensor streaming into a message broker: `pco_airq_timestamp_1d` (`int64` nanosecond timestamps that are all exact multiples of `1,000`, i.e., microsecond resolution), `pco_airq_kafkats_1d` (`int64` nanosecond broker timestamps that are all exact multiples of `1,000,000`, i.e., millisecond resolution, arriving in steps of roughly 1, 2, or 3 sensor cycles), `pco_airq_pm25_1d` (`int16` fine-particle concentration), and `pco_airq_p03_1d` (`int16` raw particle counts that are all exact multiples of `3`).
- **Digital Audio Waveforms (`xiph_audio`, domain `audio`):** A 60-second excerpt (`t = 120s..180s`) of the *Elephants Dream* film soundtrack sampled at 48,000 samples per second (`16`-bit signed integers), stored both as 2-channel stereo `xiph_ed_audio_stereo_2d` (`2,880,000×2`) and single-channel mono `xiph_ed_audio_mono_1d` (`2,880,000`).

---

## 8. Native Standard-Error Expansion & Noise Estimation Protocol

Every physical measurement carries random uncertainty characterized by its **standard error** $\sigma$ (the typical one-standard-deviation spread of repeated measurements). When LPCodec compresses a sample $x_i$ with subtractively dithered maximum error $|\hat{x}_i - x_i| \le c\,\sigma_i$ (using quantization step $\Delta_i = 2c\,\sigma_i$), the compression error is independent of both the true signal and the sensor noise and is uniformly distributed on $[-c\,\sigma_i, +c\,\sigma_i)$, which has variance $(c\,\sigma_i)^2 / 3$. Adding two independent noise sources adds their variances, so the combined measurement-plus-compression standard error is:

$$\sigma_{\text{total},i} \;=\; \sqrt{\sigma_i^2 + \frac{(c\,\sigma_i)^2}{3}} \;=\; \sigma_i\sqrt{1 + \frac{c^2}{3}}.$$

At **`±0.25σ` error tolerance** ($c = 0.25$, quantization step $\Delta_i = 0.5\,\sigma_i$), $\sqrt{1 + 1/48} \approx 1.0104$ — **just `1.04%` additional root-mean-square noise**, while stripping random noise bits that prevent lossless floating-point compression (`8.60×` weighted / `9.20×` geometric-mean compression across the 17 native-`σ` datasets, `4.65×` smaller than lossless). At `±0.50σ` ($c = 0.50$), noise rises by `+4.08%`; at `±1.00σ` ($c = 1.00$), by `+15.47%`.

### 8.1 Datasets with Official Instrument or Archive Standard Errors (`17` Arrays)

Seven newly added datasets and ten existing datasets include official per-sample or in-file standard-error metadata from the instrument pipeline (saved alongside the primary data under `tmp/sample_data/sigma/<name>_sigma.npy` and checksum-verified in `scripts/sample_checksums.json`):

- **New native-`σ` expansion datasets (`7` arrays across `6` groups):**
  1. **`tess_wasp18b_lc_1d`** (`astrophysics`, `1D`, `20,076` `float32` samples): NASA TESS 2-minute brightness time series (*light curve*) of the exoplanet host star WASP-18 (`PDCSAP_FLUX` in electrons/s, showing periodic planet transits and secondary eclipses), paired with the mission pipeline's per-cadence photon-and-readout uncertainty column `PDCSAP_FLUX_ERR` (median $\sigma \approx 12.6\text{ e}^-/\text{s}$).
  2. **`argo_socean_temp_2d` & `argo_socean_psal_2d`** (`eo`, `2D`, `304 × 396` `float32` each): Delayed-mode quality-controlled vertical ocean temperature (`°C`) and salinity (`PSU`) profiles collected by autonomous profiling float `5905023` in the Southern Ocean, paired with per-sample `TEMP_ADJUSTED_ERROR` (median $\sigma = 0.002\,^\circ\text{C}$) and `PSAL_ADJUSTED_ERROR` (median $\sigma = 0.01\text{ PSU}$).
  3. **`desi_galaxy_spectra_2d`** (`astrophysics`, `2D`, `750 × 2,751` `float32`): Blue-channel optical spectra of galaxies and quasars from the Dark Energy Spectroscopic Instrument (DESI) Early Data Release (`coadd-sv3-dark-25909`), paired with per-wavelength inverse-variance array `B_IVAR` via $\sigma = 1/\sqrt{\text{B\_IVAR}}$ (unobserved fibers with `B_IVAR == 0` are marked `NaN`).
  4. **`noaa_oisst_3d`** (`eo`, `3D`, `16 × 360 × 720` `int16` in `0.01 °C` units): 16 consecutive days of NOAA's global Daily Optimum Interpolation Sea Surface Temperature v2.1 grid (`33.4%` land `-999`), paired with the archive's daily optimum-interpolation analysis error grid `err` (median $\sigma = 0.13\,^\circ\text{C}$).
  5. **`itslive_glacier_vel_3d`** (`eo`, `3D`, `512 × 30 × 30` `int16` in `m/yr`): Multi-mission satellite ice-surface speed time series over Greenland's Jakobshavn Isbræ outlet glacier from NASA MEaSUREs `ITS_LIVE v2`, paired with per-observation image-matching uncertainty `v_error` (median $\sigma = 71\text{ m/yr}$).
  6. **`emdb_cryoem_map_3d`** (`microscopy`, `3D`, `128 × 128 × 128` `float32`): Gold-standard 3D cryo-electron microscopy macromolecular density volume (`EMD-17000`, average of two independent half-set reconstructions $\frac{1}{2}(H_1 + H_2)$), paired with local voxel standard error $\sigma(\mathbf{r}) = \sqrt{\text{mean}_{5\times 5\times 5}\!\big((\frac{1}{2}(H_1 - H_2))^2\big)}$ computed directly from the deposited independent half-maps.
- **Existing datasets upgraded with in-archive standard-error arrays (`10` arrays):**
  `jason3_range_ocean_1d` (`range_ocean_mle3_rms`), `wmap_cmb_healpix_1d` ($6.549\,\text{mK}/\sqrt{N_{\text{obs}}}$), `cloudnet_radar_z_2d` (`Z_error`), `cloudnet_lidar_beta_2d` (in-file `beta_error = 0.5 dB` $\implies 12.2\%$ relative standard error), `tropomi_co_2d` and `tropomi_co_qa_2d` (`carbonmonoxide_total_column_precision`), `jwst_smacs0723_nircam_3d` and `jwst_stephans_quintet_ifu_3d` (FITS HDU 2 `ERR` cubes), and `cris_fs_lwir_4d` and `cris_fs_swir_4d` (per-channel radiometric noise `ES_NEdNLW` and `ES_NEdNSW`).

### 8.2 Good-Practice Noise Estimation When Error Metadata Is Absent (`46` Arrays)

When an archive omits explicit standard-error arrays, [scripts/noise_estimation.py](../scripts/noise_estimation.py) applies domain-appropriate, outlier-resistant statistical noise estimators (`manifest.json` field `standard_error`):

1. **Quiet-patch 2D spatial second-difference filter (`empirical_scalar` / `empirical_per_slice`):** On 2D–5D images and grids, convolving with the $3\times 3$ separable second-difference stencil $[1, -2, 1]^\top [1, -2, 1]$ cancels smooth linear gradients and gentle curvature while scaling white noise by $\sqrt{36} = 6$ (Immerkaer, *Comput. Vis. Image Underst.* 1996). Taking the median absolute deviation (`MAD / 0.6745`) inside $16\times 16$ patches and selecting a low patch percentile (`10th–20th`, cf. FITS `fpack` / Pence et al. 2009) isolates background noise without upward bias from sharp coastlines, clouds, or stars. Multi-band optical, solar-magnetogram, and microscopy stacks (`sentinel2_l2a_4d`, `hls_s30_*`, `goes18_abi_radm_4d`, `sdo_hmi_bvec_4d`, `cells3d_confocal_4d`) estimate a separate noise level per channel (`sigma/<name>_sigma.npy`).
2. **Spatial-by-wavelength cross differences on 100–224-band hyperspectral cubes (`empirical_per_slice`):** Subtracting adjacent pixels *and* adjacent wavelength bands ($\Delta_{\text{band}}\Delta_x$, cf. Roger & Arnold 1996) removes both ground edges and shared spectral curves, recovering per-band detector noise across `aviris_cuprite_3d` and `hsi_*_3d`.
3. **Modality-specific physical estimators:**
   - *3D structural MRI (`silesia_mr_3d`, `openneuro_mri_t1w_3d`):* Clinical MRI consoles often interpolate images to $2\times$ finer pixel grids in frequency space, artificially smoothing pixel-to-pixel differences; estimating $\sigma = \text{median}(r_{\text{air}}) / \sqrt{2\ln 2}$ from unmasked background air outside the head (Gudbjartsson & Patz, *Magn. Reson. Med.* 1995) recovers true scanner coil noise.
   - *Raw MRI frequency space (`mri_kspace_complex_3d`) & radio interferometry (`alma_antennae_vis_4d`):* High-frequency outer corners (Henkelman 1985) and emission-line-free continuum channels yield component-wise thermal noise.
   - *Gravitational-wave strain (`ligo_gw150914_strain_1d`):* Median-corrected Welch power spectral density integrated across the `50–400 Hz` sensitivity band (`1.50 × 10⁻²²` strain, Abbott et al. 2020) avoids upward bias from huge low-frequency ground-motion noise.
   - *Multiplicative radar speckle & scale maps (`sentinel1_rtc_4d`, `tessera_scales_3d`):* Applying the 2D quiet-patch filter to $\ln(x)$ estimates constant fractional relative error $\sigma_{\text{rel}}$ (Oliver & Quegan 2004).
   - *1D/time-series sequences (`openneuro_fmri_bold_4d`, `xiph_ed_audio_*`, `pco_airq_pm25_1d`, `pco_airq_p03_1d`, `jason3_altitude_1d`):* Windowed high-order temporal differences ($\Delta^2 / \sqrt{6}$ or $\Delta^3 / \sqrt{20}$) with `MAD / 0.6745` normalization (Donoho & Johnstone 1994).
4. **Exact discrete / pre-rounded arrays (`6` arrays, `exact_discrete`):** Unordered categorical class masks (`esa_worldcover_2d`, `hls_s30_fmask_3d`), exact clock timestamps (`pco_airq_timestamp_1d`, `pco_airq_kafkats_1d`), quantized `int8` feature vectors (`tessera_embeddings_4d`), and already bit-rounded arrays (`cmip6_ocean_thetao_bitround_4d`) carry $\sigma = 0$ and remain strictly lossless at all `σ`-calibrated sensor-noise tolerances (`±0.25σ`, `±0.50σ`, `±1.00σ`).

### 8.3 TESSERA v2 Matryoshka Prefix-Weighted Error Tolerances (`2` Arrays)

Unlike first-generation `TESSERA v1` (`tessera_embeddings_4d`, whose 128 coordinates have no priority order), **TESSERA v2** (`geotessera/TESSERA-V-2.0-2B-L`, public domain CC0-1.0 on Source Cooperative `v2-2B-L~beta1`) trains its 128-number pixel feature vectors with a **nested-prefix ("Matryoshka", after nested Russian dolls) objective**: a user can read just the leading $K \in \{4, 16, 32, 64, 128\}$ coordinates along the band axis (`[year, band, y, x]`) and immediately obtain a valid $K$-dimensional representation (`K = 4` for fast preview and 3-channel map visualization in `geoemb:depths`; `K = 16, 32, 64` for fast regional similarity search and classification; `K = 128` for full detail, scale-locked so $\|\mathbf{x}\|_2 = \sqrt{128} \approx 11.31$).

- **Why equal error across all 128 coordinates is suboptimal on nested prefixes:** Coordinates `0:4` and `4:16` participate in *every* shortened prefix query (and carry higher spatial signal variance: empirical squared prefix norms on `grid_0.15_52.25` are $E_4 = 11.8$, $E_{16} = 45.3$, $E_{32} = 54.8$, $E_{64} = 61.5$, $E_{128} = 128.0$), whereas coordinates `64:128` are read *only* in full 128-coordinate queries. Minimizing total compressed bits subject to equal-weight relative squared error $\sum_{K \in \{4,16,32,64,128\}} \frac{1}{5 E_K}\sum_{b < K} \Delta_b^2 / 12$ across all five prefixes yields coordinate importance $\mu_b = \frac{1}{5}\sum_{K > b} \frac{1}{E_K}$ and exact root-mean-square-preserving error weights ([build_matryoshka_standard_error](../scripts/noise_estimation.py)):
  $$m_b \;=\; \frac{1/\sqrt{\mu_b}}{\sqrt{\frac{1}{128}\sum_{j=0}^{127} \mu_j^{-1}}}, \qquad \sigma_{\text{Matryoshka},b} \;=\; m_b \,\sigma_{\text{obs}} \qquad \left(\frac{1}{128}\sum_{b=0}^{127} m_b^2 = 1\right).$$
  Calibrated to Cambridge UK split-half satellite revisit noise $\sigma_{\text{obs}} = 0.0912$ ([tessera_v2_case_study.md](./experiments/tessera_v2_case_study.md)), the five nested shells `[0:4], [4:16], [16:32], [32:64], [64:128]` receive weights $\mathbf{m} = (0.292,\; 0.443,\; 0.547,\; 0.725,\; 1.273)$ — **preserving the exact same full-128-D root-mean-square noise budget as uniform $\sigma_{\text{obs}}$ while tightening error bounds on `K = 4` by `3.4×` and `K = 16` by `2.3×`**.
- **Two corpus testbeds (`tessera_v2` group, `domain = embeddings`):**
  1. **`tessera_v2_matryoshka_4d`** (`float32`, `4 × 128 × 64 × 64` = `8.39 MB`, `[year, band, y, x]`, `2021–2024`): Holistic single-array `float32` embeddings paired with `sigma/tessera_v2_matryoshka_4d_sigma.npy` (`(128, 1, 1)`, shell $\sigma_b = [0.0266, 0.0404, 0.0499, 0.0661, 0.1161]$). In `LPCodecD`, `±0.25σ` reaches `9.72×` (`52.7 B/px`), `±0.50σ` reaches **`12.94×` (`39.6 B/px`, `-9.6%` vs. `LPCodec1`)**, `±1.00σ` reaches `16.97×` (`30.2 B/px`), and `VQ-Xovr` reaches `21.43×` (`23.9 B/px`, `1.49 bits/value`).
  2. **`tessera_v2_matryoshka_int8_4d`** (`int8`, `4 × 128 × 64 × 64` = `2.10 MB`, `[year, band, y, x]`): Published `ADR-031 v2` `int8` codes paired with `sigma/tessera_v2_matryoshka_int8_4d_sigma.npy` (`shell σ_b = [0.84, 1.28, 1.58, 2.09, 3.67]` `int8` units). Because integer rounding activates only once $c\,\sigma_b \ge 1$, Matryoshka weighting naturally keeps all 128 channels lossless at `±0.25σ` (`2.29×`), keeps `band[0:32]` lossless while coarsening `band[32:128]` to `step = 3` at `±0.50σ` (`3.17×`), keeps `band[0:4]` lossless while grading outer shells (`steps 3, 3, 5, 7`) at `±1.00σ` (`4.29×`), and grades all 5 shells at `VQ-Xovr` (`5.43×`, `1.47 bits/value`).

### 8.4 Approximate Vector Quantization Cross-Over Threshold (`VQ-Xovr`)

Alongside instrument-noise and Matryoshka-weighted tolerances (`±0.25σ`, `±0.50σ`, `±1.00σ`), `manifest.json` and `lpcodec-bench --mode tolerance` include a coarser fifth benchmark tier, **`VQ-Xovr`**, calibrated to the **approximate cross-over point between `LPCodec` and vector quantization (`VQ`)**:

- **What vector quantization is (in plain language):** Rather than rounding one array number at a time, *vector quantization* groups many numbers together (for instance, all 128 feature channels at one map pixel, or a small block of neighboring pixels) and replaces the entire group with the closest entry in a pre-learned dictionary (*codebook*) of representative patterns.
- **Why predictive white-error coding and `VQ` cross over near ~`1 bit per value`:** When the allowed error is fine or comparable to measurement noise (`Lossless` through `±1.00σ`), a fixed dictionary would need astronomically many entries to honor strict per-sample error bounds, and `LPCodec` wins cleanly while keeping errors unbiased and uncorrelated from pixel to pixel. Conversely, once the allowed maximum error grows large enough that a neighbor-based predictor's typical step-to-step prediction jump $\sigma_{\text{innov}}$ is only about one-third of the rounding step $\Delta = 2 e_{\max}$ ($e_{\max} \approx 1.5\,\sigma_{\text{innov}}$), the theoretical information content of unbiased dithered steps drops to roughly **`0.7–1.1 bits per array value`** (Zamir & Feder, *IEEE Trans. Inf. Theory* 1992; empirically `~12–18 bytes/pixel` = `~0.75–1.1 bits/value` against 68-stage residual vector quantization on 128-channel `TESSERA` satellite embeddings in [tessera_v2_case_study.md](./experiments/tessera_v2_case_study.md)). Below `~1 bit per value`, coding one prediction error at a time hits a one-bit-per-value prefix-coding floor unless zero runs or multi-sample probabilities are grouped together, whereas dictionary-based `VQ` can spend a single 10-bit dictionary index across 16–128 values (`< 1 bit/value`) at the cost of pulling rare anomalies toward dictionary averages (*shrinkage bias*).
- **Per-dataset calibration (`vq_crossover_max_error`, `vq_crossover_sigma_mult`):** [scripts/noise_estimation.py](../scripts/noise_estimation.py) measures each continuous array's outlier-resistant neighbor-difference innovation scale $\sigma_{\text{innov}}$ across its axes and sets
  $$e_{\text{VQ},i} \;=\; \max\!\left(2.0\,\sigma_i,\; 1.5\,\sigma_{\text{innov}}\cdot\frac{\sigma_i}{\sigma_{\text{med}}}\right)$$
  (preserving per-pixel, per-band, and Matryoshka per-shell error weighting wherever `sigma/<name>_sigma.npy` exists, and activating coarse continuous quantization on `tessera_embeddings_4d` at `±17.79` `int8` units and `cmip6_ocean_thetao_bitround_4d` at `±0.0174 °C`, while keeping unordered categorical class maps `esa_worldcover_2d` / `hls_s30_fmask_3d` and exact server timestamps `pco_airq_*timestamp*` strictly lossless). Across all 71 datasets (`587.9 MB`: `67` scalar + `4` complex), Phase-1A `LPCodecD` achieves **`15.24×` global-volume storage compression (`18.46×` global-volume geomean; `12.86×` crop-weighted / `15.89×` equal-array geomean, `1.61 bits/value` across continuous arrays)** at `VQ-Xovr` versus `8.99×` (`12.41×` gm) for `LPCodec1`, providing a direct benchmark for Phase-1B sub-bit zero-run and range-coding improvements.

---

## 9. Stratified Global Scientific Array Volume Weighting (`GLOBAL-VOL`)

Summing raw sample file bytes (`CORPUS CROP-BYTES`) or giving every `.npy` file an identical `1/N` vote (`EQUAL-ARRAY`) introduces large sampling distortions: for instance, airborne hyperspectral scenes (`~5–10 PB` worldwide) occupied `22.7%` of local sample bytes while spaceborne synthetic-aperture radar (`~100+ PB` worldwide) occupied only `1.1%` of scalar sample bytes. Conversely, assigning weights to individual datasets directly cannot cover the thousands of operational instruments and models worldwide.

### 9.1 12-Stratum Worldwide Scientific Array Census (`scripts/volume_weights.py`)

[scripts/volume_weights.py](../scripts/volume_weights.py) partitions **worldwide scientific regular multi-dimensional numerical array and waveform storage** (explicitly excluding non-array formats such as genomic `FASTQ`/`CRAM` nucleotide strings, sparse `ROOT` particle-event trees, unstructured meshes, and RGB-JPEG histopathology slides, as well as giving the `2` non-scientific film-soundtrack files `xiph_ed_audio_*` `0%` scientific weight) into **12 mutually exclusive modality strata**. Each stratum $s$ receives a literature-grounded global share $W_s$ ($\sum_{s=1}^{12} W_s = 1.00$), split equally across its $n_s$ representative corpus arrays ($w_i = W_{s(i)} / n_{s(i)}$) and applied to size-normalized compression fractions $c_i = \text{comp\_bytes}_i / \text{raw\_bytes}_i$ so arbitrary local crop sizes cancel out:

- **`GLOBAL-VOL (storage)`** $= \big(\sum_i w_i \, c_i\big)^{-1}$: expected compressed petabytes per uncompressed petabyte of worldwide scientific arrays.
- **`GLOBAL-VOL (geomean)`** $= \exp\!\big(\sum_i w_i \ln(1 / c_i)\big)$: global-volume-weighted geometric mean ratio.

| # | Scientific Array Stratum | Share $W_s$ | Corpus Arrays | Published Global Archive & Annual Ingest Evidence |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **Weather NWP, Climate Reanalysis & Ocean Grids** | **`28.0%`** | `11` | ECMWF MARS `>450 PB` primary / `700 PB` w/ backup, `+175 PB/yr` (2026); DestinE `>1 PB/day` prod; CMIP6 `~21 PB` (Cimadevilla et al., *GMD* 2025); NOAA NODD GFS/GEFS/HRRR `>7 PiB` (Willett et al., *Sci. Adv.* 2023); ERA5 `~5 PB` |
| **2** | **Spaceborne & Airborne SAR (`SLC`, `RTC` & Ice Velocity)** | **`16.0%`** | `3` | NASA ESDIS `127.7 PB` FY24 $\to$ `400 PB` by 2030 led by ASF SAR + NISAR `80 TB/day` (`29.2 PB/yr`, NASA 2025); Copernicus CDSE Sentinel-1 `32.77 PB` (`+4.12 PB` published in 2025, CDSE Annual Report 2025) |
| **3** | **Multispectral Optical & Geostationary Earth Imagers** | **`15.0%`** | `9` | CDSE Sentinel-2 `42.87 PB` (`+13.46 PB` in 2025), Sentinel-3 `4.62 PB`; USGS Landsat `>13.8 PB` (`+1.1 PB/yr`, 2025); NOAA GOES-16/18 `>4.7 PiB` |
| **4** | **Medical Volumetric Radiology (`3D CT`, `3D/4D MRI`, X-Ray & `k`-Space)** | **`11.0%`** | `7` | UK Biobank `>30 PB` across 100,000 scanned participants (2025); NIH NCI Imaging Data Commons `99.9 TB` open CT/MRI (2026); NAKO (30k MRI); OpenNeuro; fastMRI; hospital research PACS |
| **5** | **Radio Interferometry Visibilities & Dynamic Spectra** | **`9.0%`** | `2` | ASTRON LOFAR LTA `~60 PB` (2024); MWA `43 PB`; CSIRO ASKAP `~5 PB/yr` science-ready (`75 PB/yr` raw); NRAO ALMA/VLA `2.5 PB`; SKAO `>700 PB/yr` projected |
| **6** | **HPC Direct Numerical Simulations (Turbulence, Cosmology Hydro & CFD)** | **`7.0%`** | `2` | Johns Hopkins Turbulence Database `>1 PB` (`0.5 PB` per $32768^3$ snapshot); FLAMINGO `>2.3 PB` (2026); AbacusSummit `2 PB`; IllustrisTNG `1.1 PB`; DOE ECP/SDRBench (`NYX`, `Miranda`, `XGC`) |
| **7** | **Bioimaging, Volume EM, Cryo-EM & X-Ray Light-Source Detectors** | **`5.0%`** | `4` | EMBL-EBI EMPIAR `10.0 PiB` (`11.3 PB`, `+2.1 PB/yr`, 2026) & BioImage Archive ecosystem `>11 PB`; Brain Image Library `>6 PB`; MICrONS `2 PB`; H01 `1.4 PB`; IDR `416 TB`; SLAC LCLS XFEL & synchrotron micro-CT |
| **8** | **Hyperspectral Imaging & Atmospheric Infrared/UV Sounders** | **`3.0%`** | `9` | CDSE Sentinel-5P TROPOMI `1.76 PB`; NOAA JPSS CrIS & EUMETSAT IASI; NASA EMIT / PACE / AVIRIS; DLR EnMAP (`~5–15 PB`) |
| **9** | **Optical/IR/Solar Space & Ground Survey Cubes, Sky Maps & Spectra** | **`3.0%`** | `6` | Vera Rubin LSST `60 PB` 10-yr raw; NASA SDO/HMI `~10+ PB`; STScI MAST `>4 PB` (`JWST`, `HST`, `Roman`, `TESS`); DESI DR1 `270 TB`; SDSS `~850 TB`; Simons Observatory `~2 PB` |
| **10** | **Geophysics: Seismology, Fiber-Optic `DAS`, Radar & Ocean Acoustics** | **`2.0%`** | `8` | EarthScope/IRIS `~882 TB–1.8 PB`; Fiber-Optic `DAS` `~1.7 TB/day/cable` (`PubDAS 90 TB`); NOAA NEXRAD `1.1 PB` compressed (`~10 PB` raw); MBARI/NOAA ocean acoustics `>0.5 PB`; GWOSC |
| **11** | **Planetary Geospatial Foundation-Model Embeddings** | **`0.5%`** | `4` | Google AlphaEarth (`>1.4T` 10m vectors $\approx 90\text{ TB/yr}$ logical); TESSERA v1/v2 `2017–2025` global 10m cubes (`~0.5–2 PB`) |
| **12** | **Environmental Station & Sensor Telemetry Columns** | **`0.5%`** | `4` | AmeriFlux, ICOS, NEON, WMO, and OpenAQ station time-series tables (`~0.5–1 PB`) |

### 9.2 Corpus Omissions Added from the Global Checklist (`6` Arrays)

Auditing the corpus against the 12 global strata above revealed four high-volume scientific modalities previously missing (`3D X-ray CT`, `3D/4D HPC PDE & turbulence simulations`, `X-ray free-electron laser diffraction detectors`, and `fiber-optic DAS + deep-ocean passive acoustics`), now included in [scripts/download_samples.py](../scripts/download_samples.py):

1. **`medical_ct_abdo_3d`** (`medical`, `3D`, `256 × 178 × 255` `int16` = `23.24 MB`, `nodata = -1024`): Clinical abdominal X-ray computed tomography volume in calibrated Hounsfield units (`-1024` out-of-FOV padding, `-1000 HU` lung/bowel air, `0..+80 HU` organs/muscle, `+3302 HU` bone/contrast), with quantum noise $\sigma = 4.70\text{ HU}$ estimated from homogeneous `8×8` soft-tissue regions (Christianson et al., *Med. Phys.* 2015). `LPCodecD` achieves `7.07×` vs. `LPCodec1` `3.94×` (`-44.3%` bytes) at `±0.25σ`.
2. **`nyx_baryon_density_3d`** (`simulation`, `3D`, `8 × 512 × 512` `float32` = `8.39 MB`): LBNL `NYX` adaptive-mesh cosmological hydrodynamics baryon overdensity slab (`SDRBench`), spanning five orders of magnitude from smooth cosmic voids (`0.14`) to dense galaxy-cluster halos (`14,130`), calibrated with fractional log-density error $\sigma_{\text{rel}} = 0.24\%$.
3. **`miranda_density_3d`** (`simulation`, `3D`, `12 × 384 × 384` `float64` = `14.16 MB`): LLNL `Miranda` double-precision Rayleigh–Taylor instability direct numerical simulation (`SDRBench`) across the active Kelvin–Helmholtz turbulent mixing zone ($\rho \in [1.00, 2.95]$; `12.17×` at `±0.25σ`, `27.92×` at `VQ-Xovr`).
4. **`exafel_diffraction_4d`** (`microscopy`, `4D`, `4 × 32 × 185 × 388` `uint16` = `18.38 MB`): SLAC Linac Coherent Light Source (`LCLS` CXI `cxif5315`, `SDRBench`) 32-panel CSPAD X-ray free-electron laser serial femtosecond crystallography frames, paired with **native per-pixel detector dark-run noise** `sigma/exafel_diffraction_4d_sigma.npy` (`32 × 185 × 388`, median $\sigma = 3.19\text{ ADU}$) computed from the 10-event dark pedestal run (`r129`).
5. **`porotomo_das_2d`** (`geophysics`, `2D`, `4096 × 384` `float32` = `6.29 MB`): US DOE Open Energy Data Initiative PoroTomo Natural Laboratory vertical borehole fiber-optic Distributed Acoustic Sensing (`DASV`, `1,000 Hz` across `384` optical-fiber strain-rate channels at Brady Hot Springs, NV).
6. **`mbari_hydrophone_1d`** (`geophysics`, `1D`, `2,097,152` `int32` = `8.39 MB`): MBARI Monterey Accelerated Research System (`MARS`) deep-ocean cabled-observatory passive acoustic hydrophone (`8.192 s` at `256 kHz`, exact 24-bit signed PCM stored in `int32`).

---

## 10. Upstream Provenance & License Attributions

No dataset binaries are stored in git; [scripts/download_samples.py](../scripts/download_samples.py) fetches slices directly from public scientific open-data archives into `./tmp/sample_data/` and records `source_name`, `source_url`, and `license_or_origin` per array in `manifest.json`. Derived visualizations and published benchmarks acknowledge the following data providers and licenses:

- **Copernicus Sentinel, ESA WorldCover, International Argo & ECMWF / ARCO-ERA5 / WeatherBench 2 (`sentinel1_rtc_4d`, `sentinel2_l2a_4d`, `hls_s30_*`, `tropomi_co_*`, `era5_*_3d`, `wb2_ifs_ens_5d`, `esa_worldcover_2d`, `argo_socean_*_2d`):** Contains modified Copernicus Sentinel and Copernicus Climate Change Service (C3S) ERA5 data processed by ESA, NASA/USGS Harmonized Landsat Sentinel-2 (HLS), KNMI, and Google ARCO-ERA5; © ESA WorldCover project 2021 (**CC BY 4.0**); Argo float `5905023` data collected and made freely available by the International Argo Program and CSIRO (**CC BY 4.0**); ECMWF IFS ensemble subset via WeatherBench 2 (Rasp et al., 2024, **CC BY 4.0**).
- **NOAA / NASA Earth, Cryosphere & Space Science (`jason3_*`, `goes18_abi_*`, `noaa_ssh_sla_3d`, `noaa_oisst_3d`, `itslive_glacier_vel_3d`, `cris_fs_*`, `aviris_cuprite_3d`, `hsi_*_3d`, `tess_wasp18b_lc_1d`, `wmap_cmb_healpix_1d`, `jwst_*_3d`):** U.S. Government public-domain datasets courtesy of NOAA NESDIS/NCEI/CoastWatch (including Daily OISST v2.1), CNES/EUMETSAT (Jason-3), NASA JPL AVIRIS and MEaSUREs `ITS_LIVE v2`, NASA GSFC LAMBDA (WMAP DR5), and NASA/MIT/ESA/CSA/STScI MAST (TESS Sector 1 TIC `25155310` and JWST `jw02732`/`jw02736`), plus ROSIS-03 Pavia University courtesy Prof. Paolo Gamba (University of Pavia).
- **ACTRIS / FMI Cloudnet (`cloudnet_lidar_beta_2d`, `cloudnet_radar_z_2d`):** Finnish Meteorological Institute / ACTRIS Cloudnet data portal (Hyytiälä station, **CC BY 4.0**).
- **WCRP CMIP6 (`cmip6_ocean_thetao_4d`, `cmip6_ocean_thetao_bitround_4d`):** NASA Goddard Institute for Space Studies (`GISS-E2-1-G` historical `r1i1p1f1`, AWS Open Data `cmip6-pds`, **CC BY 4.0**).
- **GeoTessera (`tessera_embeddings_4d`, `tessera_scales_3d`, `tessera_v2_matryoshka_4d`, `tessera_v2_matryoshka_int8_4d`):** University of Cambridge Conservation Research Institute / Source Cooperative (`ucam-eo/geotessera`, **CC BY 4.0** / **CC0 1.0**).
- **Microscopy, Structural Biology & Light-Source Detectors (`janelia_fibsem_3d`, `cells3d_confocal_4d`, `emdb_cryoem_map_3d`, `exafel_diffraction_4d`):** HHMI Janelia Research Campus OpenOrganelle (`jrc_hela-2` FIB-SEM, **CC BY 4.0**), Allen Institute for Cell Science (`cells3d`, **CC0**), Electron Microscopy Data Bank / wwPDB entry `EMD-17000` half-maps (**CC0 1.0**), and SLAC Linac Coherent Light Source (`LCLS` CXI `cxif5315`) via DOE `SDRBench` (Zhao et al., 2020).
- **Medical Imaging (`medical_ct_abdo_3d`, `openneuro_mri_t1w_3d`, `openneuro_fmri_bold_4d`, `openneuro_mri_t2star_complex_3d`, `mri_kspace_complex_3d`, `silesia_mr_3d`, `silesia_xray_2d`):** NiiVue clinical abdominal CT open demo (**BSD-2-Clause**), OpenNeuro public-domain neuroimaging archives (**CC0 1.0**), Zenodo `19086853` multi-coil breast MRI k-space (Isaieva et al., *Magn. Reson. Med.* 2023, **CC BY 4.0**), and the Silesia Compression Corpus (`mr`, `x-ray`, S. Deorowicz).
- **Geophysics, Ocean Acoustics & HPC Simulations (`porotomo_das_2d`, `mbari_hydrophone_1d`, `nyx_baryon_density_3d`, `miranda_density_3d`):** US DOE Open Energy Data Initiative PoroTomo Natural Laboratory Borehole DAS (**CC BY 4.0**), Monterey Bay Aquarium Research Institute (`MBARI` Pacific Sound `256 kHz`, **CC BY 4.0**), and LBNL `NYX` / LLNL `Miranda` simulation benchmarks via Argonne National Laboratory `SDRBench` (Zhao et al., 2020).
- **Tabular Sensor Telemetry & Audio (`pco_airq_*_1d`, `xiph_ed_audio_*`):** Plantower PMS5003 Air Quality Parquet benchmark courtesy Devin R. Smith / PCodec (`pcodec/pcodec`, arXiv:2502.06112), and *Elephants Dream* 48 kHz 16-bit PCM soundtrack © 2006 Blender Foundation / Netherlands Media Art Institute / Xiph.org (**CC BY 2.5**).
- **SAR & Astrophysics (`umbra_sar_slc_2d`, `ligo_gw150914_strain_1d`, `chime_frb_waterfall_2d`, `desi_galaxy_spectra_2d`, `sdo_hmi_bvec_4d`, `alma_antennae_vis_4d`):** © Umbra Lab Inc. Open Data Program (**CC BY 4.0**); Gravitational Wave Open Science Center (GWOSC) LIGO/Virgo `GW150914` (`doi:10.7935/K5MW2F23`, **CC BY 4.0**); CHIME/FRB Collaboration Catalog 1 (`FRB20180911A`, CANFAR DOI `10.11570/21.0007`); DESI Collaboration Early Data Release (`coadd-sv3-dark-25909`, **CC BY 4.0**); NASA SDO/HMI & FDL `SDOML v2` (**CC BY 4.0**); and ALMA / NRAO `XRADIO` MeasurementSet v4 public test archive (NGC 4038/4039 Band 7).


