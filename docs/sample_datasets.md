# `LPCodecD` Development Corpus: Unified 71-Dataset Visual Gallery & Global Volume Guide

This document is the unified visual reference and technical guide for all **71 arrays (`44` groups, `587.9 MB` / `560.7 MiB` uncompressed across 10 domains: `67` scalar integer/floating-point arrays and `4` complex-valued arrays, paired with `30` companion `sigma/` standard-error arrays)** in the `lpcodec2` development corpus. Every dataset below is fetched reproducibly by [scripts/download_samples.py](../scripts/download_samples.py), calibrated by [scripts/noise_estimation.py](../scripts/noise_estimation.py), weighted by worldwide scientific archive volume via [scripts/volume_weights.py](../scripts/volume_weights.py), verified against SHA-256 checksums in [scripts/sample_checksums.json](../scripts/sample_checksums.json), and rendered with a uniform three-panel diagnostic figure by [scripts/visualize_samples.py](../scripts/visualize_samples.py) and [scripts/render_corpus_gallery.py](../scripts/render_corpus_gallery.py).

Each dataset entry is written in plain language for a multidisciplinary readership — explaining what physical instrument or numerical model produced the array, what its three diagnostic panels show, how its uncertainty tolerance is calibrated, and how `LPCodecD` (Phase-1A) compares against `LPCodec1` across lossless and bounded-error modes.

### How to Read Each Three-Panel Gallery Figure & Overview Table

- **Left & middle panels**: Representative 2D image slices, vertical/temporal cross-sections, 1D waveforms, wavelength spectra, or companion standard-error (`σ`) maps. For complex-valued arrays ($z = \text{real} + i\cdot\text{imag}$, recording wave strength and phase angle in radar and magnetic resonance imaging), panels display wave magnitude $|z|$ and phase angle $\arg(z) \in [-\pi, +\pi]$. Missing data (`nodata` or IEEE 754 `NaN`, "Not-a-Number") is rendered in white in 2D images and as gaps in 1D curves.
- **Right panel (top)**: Histogram of valid values (clipped to the `0.5–99.5`th percentiles for readability, or plotted on a $\log_{10}$ axis when positive values span many orders of magnitude), noting missing-data fraction (`nodata`), exact-zero fraction (`exact 0`), and shared trailing zero significand bits (`min_tz`, indicating prior binary rounding).
- **Right panel (bottom) & `Lag-1 ρ` column**: Neighbor-to-neighbor Pearson correlation $\rho \in [-1, +1]$ along each array axis. Values near `1.00` indicate smooth continuity along that axis; values near `0.00` indicate uncorrelated noise, independent targets, or unordered channels; for complex arrays, $|\rho_{\mathbb{C}}|$ measures correlation allowing a constant phase rotation per step.

## Downloading, Verifying & Re-Rendering the 71-Array Gallery

> **Post-Freeze Held-Out Isolation (`lpcodec_heldout_v2`):** All 71 arrays in this gallery are open for `LPCodecD` prototyping, profiling, and ablation studies. Final evaluation after format freeze will use a **new, strictly unseen `lpcodec_heldout_v2` benchmark**; never inspect or tune against `lpcodec_heldout_v2` candidates during development.

```sh
# List all 44 dataset groups, download incrementally into ./tmp/sample_data/, and verify 71 + 30 SHA-256 checksums
python3 scripts/download_samples.py --list
python3 scripts/download_samples.py
python3 scripts/download_samples.py --verify

# Re-render diagnostic PNGs and regenerate this unified Markdown gallery (or a LaTeX paper appendix)
uv run --with matplotlib --with numpy python3 scripts/visualize_samples.py --missing-only --stats-json docs/experiments/corpus_diagnostics.json
python3 scripts/render_corpus_gallery.py
```

---

## Corpus Overview (`71` Arrays Across 10 Domains)

![Corpus overview of sparsity and directional correlation](images/samples/corpus_overview.png)

| Domain | Dim | Dataset | Shape | Dtype | Size | `nodata` | Exact `0` | Lag-1 $\rho$ (per axis) |
| :--- | :---: | :--- | :--- | :---: | ---: | ---: | ---: | :--- |
| **EO** | 1D | [`jason3_altitude_1d`](#jason3_altitude_1d) | `35167` | `int32` | 141 KB | 0.0% | 0.0% | `along_track=1.00` |
| **EO** | 1D | [`jason3_range_ocean_1d`](#jason3_range_ocean_1d) | `35167` | `int32` | 141 KB | 24.4% | 0.0% | `along_track=1.00` |
| **EO** | 2D | [`argo_socean_psal_2d`](#argo_socean_psal_2d) | `304 × 396` | `float32` | 482 KB | 28.0% | 0.0% | `profile=0.99, pressure_level=1.00` |
| **EO** | 2D | [`argo_socean_temp_2d`](#argo_socean_temp_2d) | `304 × 396` | `float32` | 482 KB | 28.0% | 0.0% | `profile=0.99, pressure_level=1.00` |
| **EO** | 2D | [`cloudnet_lidar_beta_2d`](#cloudnet_lidar_beta_2d) | `2880 × 370` | `float32` | 4.26 MB | 74.7% | 0.0% | `time=0.88, height=0.82` |
| **EO** | 2D | [`cloudnet_radar_z_2d`](#cloudnet_radar_z_2d) | `2880 × 370` | `float32` | 4.26 MB | 77.6% | 0.0% | `time=0.97, height=0.99` |
| **EO** | 2D | [`esa_worldcover_2d`](#esa_worldcover_2d) | `4096 × 4096` | `uint8` | 16.78 MB | 0.0% | 0.0% | `y=0.92, x=0.95` |
| **EO** | 2D | [`jason3_waveforms_2d`](#jason3_waveforms_2d) | `4096 × 104` | `int32` | 1.70 MB | 0.0% | 9.3% | `shot=0.61, range_gate=0.78` |
| **EO** | 2D | [`tropomi_co_2d`](#tropomi_co_2d) | `372 × 215` | `float32` | 320 KB | 36.2% | 0.0% | `scanline=0.82, ground_pixel=0.41` |
| **EO** | 2D | [`tropomi_co_qa_2d`](#tropomi_co_qa_2d) | `372 × 215` | `float32` | 320 KB | 50.9% | 0.0% | `scanline=0.83, ground_pixel=0.44` |
| **EO** | 2D | [`umbra_sar_slc_2d`](#umbra_sar_slc_2d) | `512 × 1024` | `complex64` | 4.19 MB | 0.0% | 0.0% | `azimuth: \|ρ_C\|=0.24 (-8°), \|z\|=0.60`; `range: \|ρ_C\|=0.32 (-14°), \|z\|=0.75` |
| **EO** | 3D | [`aviris_cuprite_3d`](#aviris_cuprite_3d) | `128 × 128 × 224` | `int16` | 7.34 MB | 8.0% | 0.0% | `y=0.85, x=0.84, wavelength=0.67` |
| **EO** | 3D | [`era5_mslp_3d`](#era5_mslp_3d) | `32 × 512 × 256` | `float32` | 16.78 MB | 0.0% | 0.0% | `time=0.98, lon=1.00, lat=1.00` |
| **EO** | 3D | [`era5_precip_6hr_3d`](#era5_precip_6hr_3d) | `32 × 512 × 256` | `float32` | 16.78 MB | 6.2% | 8.1% | `time=0.58, lon=0.87, lat=0.83` |
| **EO** | 3D | [`era5_sst_3d`](#era5_sst_3d) | `32 × 512 × 256` | `float32` | 16.78 MB | 30.6% | 0.0% | `time=1.00, lon=1.00, lat=1.00` |
| **EO** | 3D | [`era5_u10_wind_3d`](#era5_u10_wind_3d) | `32 × 512 × 256` | `float32` | 16.78 MB | 0.0% | 0.0% | `time=0.93, lon=0.99, lat=0.97` |
| **EO** | 3D | [`goes18_abi_limb_3d`](#goes18_abi_limb_3d) | `36 × 256 × 256` | `uint16` | 4.72 MB | 19.2% | 0.0% | `time=0.95, y=0.87, x=0.94` |
| **EO** | 3D | [`goes18_abi_rrqpe_3d`](#goes18_abi_rrqpe_3d) | `36 × 256 × 256` | `uint16` | 4.72 MB | 0.0% | 69.3% | `time=0.95, y=0.98, x=0.94` |
| **EO** | 3D | [`hsi_indian_pines_3d`](#hsi_indian_pines_3d) | `200 × 145 × 145` | `uint16` | 8.41 MB | 0.0% | 0.0% | `band=0.98, y=0.99, x=0.99` |
| **EO** | 3D | [`hsi_paviau_3d`](#hsi_paviau_3d) | `103 × 610 × 340` | `uint16` | 42.72 MB | 0.0% | 0.0% | `band=1.00, y=0.93, x=0.93` |
| **EO** | 3D | [`hsi_salinas_3d`](#hsi_salinas_3d) | `204 × 512 × 217` | `int16` | 45.33 MB | 0.0% | 0.0% | `band=0.98, y=0.99, x=0.99` |
| **EO** | 3D | [`itslive_glacier_vel_3d`](#itslive_glacier_vel_3d) | `512 × 30 × 30` | `int16` | 0.92 MB | 6.2% | 0.3% | `observation=0.27, y=0.96, x=0.97` |
| **EO** | 3D | [`noaa_oisst_3d`](#noaa_oisst_3d) | `16 × 360 × 720` | `int16` | 8.29 MB | 33.4% | 0.0% | `day=1.00, lat=1.00, lon=1.00` |
| **EO** | 3D | [`noaa_ssh_sla_3d`](#noaa_ssh_sla_3d) | `61 × 65 × 129` | `float64` | 4.09 MB | 9.8% | 0.0% | `time=0.97, lat=0.93, lon=0.96` |
| **EO** | 3D | [`tropomi_co_ak_3d`](#tropomi_co_ak_3d) | `128 × 215 × 50` | `float32` | 5.50 MB | 27.9% | 0.0% | `scanline=0.90, ground_pixel=0.85, layer=0.97` |
| **EO** | 4D | [`cmip6_ocean_thetao_4d`](#cmip6_ocean_thetao_4d) | `36 × 40 × 32 × 48` | `float32` | 8.85 MB | 33.3% | 0.0% | `time=1.00, depth=1.00, lat=1.00, lon=1.00` |
| **EO** | 4D | [`cmip6_ocean_thetao_bitround_4d`](#cmip6_ocean_thetao_bitround_4d) | `36 × 40 × 32 × 48` | `float32` | 8.85 MB | 33.3% | 0.0% | `time=1.00, depth=1.00, lat=1.00, lon=1.00` |
| **EO** | 4D | [`cris_fs_lwir_4d`](#cris_fs_lwir_4d) | `16 × 30 × 9 × 717` | `float32` | 12.39 MB | 0.0% | 0.0% | `scan=0.98, for=0.98, fov=0.99, channel=0.94` |
| **EO** | 4D | [`cris_fs_swir_4d`](#cris_fs_swir_4d) | `16 × 30 × 9 × 637` | `float32` | 11.01 MB | 0.0% | 0.0% | `scan=0.96, for=0.96, fov=0.98, channel=0.97` |
| **EO** | 4D | [`goes18_abi_radm_4d`](#goes18_abi_radm_4d) | `48 × 4 × 128 × 128` | `int16` | 6.29 MB | 0.0% | 0.0% | `time=1.00, band=0.77, y=0.99, x=0.99` |
| **EO** | 5D | [`wb2_ifs_ens_5d`](#wb2_ifs_ens_5d) | `4 × 8 × 32 × 64 × 32` | `float32` | 8.39 MB | 0.0% | 0.0% | `init_time=0.81, member=0.88, lead_time=0.95, lon=0.92, lat=0.64` |
| **SITS** | 3D | [`hls_s30_fmask_3d`](#hls_s30_fmask_3d) | `32 × 128 × 128` | `uint8` | 0.52 MB | 38.6% | 0.0% | `time=-0.09, y=0.96, x=0.97` |
| **SITS** | 4D | [`hls_s30_ard_4d`](#hls_s30_ard_4d) | `32 × 6 × 128 × 128` | `int16` | 6.29 MB | 37.2% | 0.0% | `time=0.21, band=0.85, y=0.99, x=0.99` |
| **SITS** | 4D | [`hls_s30_sits_4d`](#hls_s30_sits_4d) | `64 × 4 × 128 × 128` | `int16` | 8.39 MB | 0.0% | 0.0% | `time=0.24, band=0.93, y=0.99, x=0.99` |
| **SITS** | 4D | [`hls_s30_sits_clear_4d`](#hls_s30_sits_clear_4d) | `64 × 4 × 128 × 128` | `int16` | 8.39 MB | 43.6% | 0.0% | `time=0.99, band=0.65, y=0.98, x=0.98` |
| **SITS** | 4D | [`sentinel1_rtc_4d`](#sentinel1_rtc_4d) | `32 × 2 × 128 × 128` | `float32` | 4.19 MB | 0.0% | 0.0% | `time=0.90, pol=0.69, y=0.78, x=0.57` |
| **SITS** | 4D | [`sentinel2_l2a_4d`](#sentinel2_l2a_4d) | `32 × 4 × 128 × 128` | `uint16` | 4.19 MB | 0.0% | 0.0% | `time=0.32, band=0.93, y=1.00, x=1.00` |
| **Embeddings** | 3D | [`tessera_scales_3d`](#tessera_scales_3d) | `9 × 64 × 128` | `float32` | 295 KB | 0.0% | 0.0% | `year=-0.02, y=0.71, x=0.73` |
| **Embeddings** | 4D | [`tessera_embeddings_4d`](#tessera_embeddings_4d) | `9 × 64 × 128 × 128` | `int8` | 9.44 MB | 0.0% | 0.9% | `year=0.69, y=0.94, x=0.95, channel=0.03` |
| **Embeddings** | 4D | [`tessera_v2_matryoshka_4d`](#tessera_v2_matryoshka_4d) | `4 × 128 × 64 × 64` | `float32` | 8.39 MB | 0.0% | 2.5% | `year=0.88, band=-0.01, y=0.99, x=0.99` |
| **Embeddings** | 4D | [`tessera_v2_matryoshka_int8_4d`](#tessera_v2_matryoshka_int8_4d) | `4 × 128 × 64 × 64` | `int8` | 2.10 MB | 0.0% | 2.5% | `year=0.87, band=0.00, y=0.99, x=0.99` |
| **Microscopy** | 3D | [`emdb_cryoem_map_3d`](#emdb_cryoem_map_3d) | `128 × 128 × 128` | `float32` | 8.39 MB | 0.0% | 0.0% | `z=0.88, y=0.88, x=0.87` |
| **Microscopy** | 3D | [`janelia_fibsem_3d`](#janelia_fibsem_3d) | `128 × 128 × 128` | `uint8` | 2.10 MB | 0.0% | 0.0% | `z=0.73, y=0.77, x=0.73` |
| **Microscopy** | 4D | [`cells3d_confocal_4d`](#cells3d_confocal_4d) | `60 × 2 × 128 × 128` | `uint16` | 3.93 MB | 0.0% | 0.0% | `z=0.95, channel=-0.21, y=0.94, x=0.94` |
| **Microscopy** | 4D | [`exafel_diffraction_4d`](#exafel_diffraction_4d) | `4 × 32 × 185 × 388` | `uint16` | 18.38 MB | 0.0% | 0.0% | `event=0.89, panel=0.21, y=0.30, x=0.29` |
| **Medical** | 2D | [`silesia_xray_2d`](#silesia_xray_2d) | `2230 × 1900` | `uint16` | 8.47 MB | 0.0% | 0.0% | `y=1.00, x=1.00` |
| **Medical** | 3D | [`medical_ct_abdo_3d`](#medical_ct_abdo_3d) | `256 × 178 × 255` | `int16` | 23.24 MB | 46.9% | 0.1% | `z=0.96, y=0.91, x=0.93` |
| **Medical** | 3D | [`mri_kspace_complex_3d`](#mri_kspace_complex_3d) | `8 × 320 × 256` | `complex128` | 10.49 MB | 0.0% | 0.0% | `coil: \|ρ_C\|=0.18 (+54°), \|z\|=0.63`; `kx: Re=-0.17, \|ρ_C\|=0.53 (+107°), \|z\|=0.94`; `ky_line: \|ρ_C\|=0.51 (+50°), \|z\|=0.94` |
| **Medical** | 3D | [`openneuro_mri_t1w_3d`](#openneuro_mri_t1w_3d) | `128 × 160 × 160` | `int16` | 6.55 MB | 12.2% | 0.0% | `z=0.94, y=0.94, x=0.96` |
| **Medical** | 3D | [`openneuro_mri_t2star_complex_3d`](#openneuro_mri_t2star_complex_3d) | `28 × 256 × 256` | `complex64` | 14.68 MB | 0.0% | 6.0% | `z: \|ρ_C\|=0.82 (+4°)`; `y: \|ρ_C\|=0.98 (-1°)`; `x: \|ρ_C\|=0.98` |
| **Medical** | 3D | [`silesia_mr_3d`](#silesia_mr_3d) | `19 × 512 × 512` | `uint16` | 9.96 MB | 0.0% | 28.1% | `z=0.82, y=0.99, x=0.99` |
| **Medical** | 4D | [`openneuro_fmri_bold_4d`](#openneuro_fmri_bold_4d) | `121 × 32 × 48 × 40` | `int16` | 14.87 MB | 2.5% | 0.0% | `time=1.00, z=0.96, y=0.97, x=0.96` |
| **Astrophysics** | 1D | [`ligo_gw150914_strain_1d`](#ligo_gw150914_strain_1d) | `524288` | `float64` | 4.19 MB | 0.0% | 0.0% | `time=1.00` |
| **Astrophysics** | 1D | [`tess_wasp18b_lc_1d`](#tess_wasp18b_lc_1d) | `20076` | `float32` | 80 KB | 9.0% | 0.0% | `cadence=0.50` |
| **Astrophysics** | 1D | [`wmap_cmb_healpix_1d`](#wmap_cmb_healpix_1d) | `1048576` | `float32` | 4.19 MB | 0.0% | 0.0% | `healpix_nested=0.69` |
| **Astrophysics** | 2D | [`chime_frb_waterfall_2d`](#chime_frb_waterfall_2d) | `8192 × 96` | `float64` | 6.29 MB | 55.4% | 0.1% | `frequency=-0.00, time=0.00` |
| **Astrophysics** | 2D | [`desi_galaxy_spectra_2d`](#desi_galaxy_spectra_2d) | `750 × 2751` | `float32` | 8.25 MB | 19.7% | 0.0% | `target=0.00, wavelength=0.64` |
| **Astrophysics** | 3D | [`jwst_smacs0723_nircam_3d`](#jwst_smacs0723_nircam_3d) | `3 × 512 × 512` | `float32` | 3.15 MB | 0.0% | 0.0% | `filter=0.90, y=0.90, x=0.92` |
| **Astrophysics** | 3D | [`jwst_stephans_quintet_ifu_3d`](#jwst_stephans_quintet_ifu_3d) | `1050 × 43 × 47` | `float32` | 8.49 MB | 44.8% | 0.0% | `wavelength=1.00, y=0.80, x=0.74` |
| **Astrophysics** | 4D | [`alma_antennae_vis_4d`](#alma_antennae_vis_4d) | `70 × 86 × 96 × 2` | `complex64` | 9.25 MB | 34.9% | 0.0% | `time: \|ρ_C\|=0.54, \|z\|=0.80`; `baseline: \|ρ_C\|=0.55, \|z\|=0.82`; `frequency: \|ρ_C\|=0.41`; `polarization: \|ρ_C\|=0.54, \|z\|=0.81` |
| **Astrophysics** | 4D | [`sdo_hmi_bvec_4d`](#sdo_hmi_bvec_4d) | `15 × 3 × 256 × 256` | `float32` | 11.80 MB | 14.3% | 0.0% | `time=0.33, component=-0.10, y=0.22, x=0.22` |
| **Geophysics** | 1D | [`mbari_hydrophone_1d`](#mbari_hydrophone_1d) | `2097152` | `int32` | 8.39 MB | 0.0% | 0.0% | `sample=0.99` |
| **Geophysics** | 2D | [`porotomo_das_2d`](#porotomo_das_2d) | `4096 × 384` | `float32` | 6.29 MB | 0.0% | 0.0% | `time=0.81, channel=0.97` |
| **Simulation** | 3D | [`miranda_density_3d`](#miranda_density_3d) | `12 × 384 × 384` | `float64` | 14.16 MB | 0.0% | 0.0% | `z=1.00, y=0.99, x=0.99` |
| **Simulation** | 3D | [`nyx_baryon_density_3d`](#nyx_baryon_density_3d) | `8 × 512 × 512` | `float32` | 8.39 MB | 0.0% | 0.0% | `z=0.82, y=0.79, x=0.86` |
| **Tabular** | 1D | [`pco_airq_kafkats_1d`](#pco_airq_kafkats_1d) | `823743` | `int64` | 6.59 MB | 0.0% | 0.0% | `row=1.00` |
| **Tabular** | 1D | [`pco_airq_p03_1d`](#pco_airq_p03_1d) | `823743` | `int16` | 1.65 MB | 0.0% | 0.0% | `row=1.00` |
| **Tabular** | 1D | [`pco_airq_pm25_1d`](#pco_airq_pm25_1d) | `823743` | `int16` | 1.65 MB | 0.0% | 12.0% | `row=0.99` |
| **Tabular** | 1D | [`pco_airq_timestamp_1d`](#pco_airq_timestamp_1d) | `823743` | `int64` | 6.59 MB | 0.0% | 0.0% | `row=1.00` |
| **Audio** | 1D | [`xiph_ed_audio_mono_1d`](#xiph_ed_audio_mono_1d) | `2880000` | `int16` | 5.76 MB | 0.0% | 0.3% | `sample=0.98` |
| **Audio** | 2D | [`xiph_ed_audio_stereo_2d`](#xiph_ed_audio_stereo_2d) | `2880000 × 2` | `int16` | 11.52 MB | 0.0% | 0.3% | `sample=0.98, channel=0.46` |

---

## 1. Earth Observation (`EO`, 1D–5D — 31 Arrays)

Satellite, airborne, and in-situ measurements of Earth's oceans, atmosphere, ice sheets, and land surface, spanning 1D orbital tracks, 2D vertical profiles and swaths, 3D global reanalysis and hyperspectral cubes, 4D infrared sounders, and 5D weather forecast ensembles.

#### `jason3_altitude_1d`
- **Array**: `1D (35167)` `[along_track]`, `int32` (141 KB), `nodata=2147483647` (0.0% missing).
- **Uncertainty & Stratum**: Estimated noise (`σ = 0.3315`, stored array units; `VQ-Xovr`: `±2.224`) · Stratum: *Geophysics: Seismology, Fiber-Optic DAS, Altimetry/Cloud Radar & Ocean Acoustics (`2.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`13.07×`** (`13.07×`) · `±0.25σ` **`13.07×`** (`13.07×`) · `±0.50σ` **`13.07×`** (`13.07×`) · `±1.00σ` **`13.07×`** (`13.07×`) · `VQ-Xovr` **`12.28×`** (`12.02×`, `2.60 bits/val`).
- **Source**: NOAA NCEI Jason-3 GDR-F SGDR (Cycle 300, Pass 159) (NOAA / CNES / NASA / EUMETSAT Public Domain).

![jason3_altitude_1d](images/samples/jason3_altitude_1d.png)

Spacecraft orbital altitude recorded 20 times per second along half an orbit of the Jason-3 radar altimeter satellite. Because orbital motion follows smooth gravity dynamics, first differences form a gentle slope and second differences collapse almost to zero apart from tiny integer rounding steps — a textbook test for second-order prediction along a 1D trajectory.

#### `jason3_range_ocean_1d`
- **Array**: `1D (35167)` `[along_track]`, `int32` (141 KB), `nodata=2147483647` (24.4% missing).
- **Uncertainty & Stratum**: Native archive/calibration `sigma/` map (median `σ = 825`, 0.1 mm scaled int32 range units (`scale_factor = 1e-4 m`); `VQ-Xovr`: `±1.407e+04` median) · Stratum: *Geophysics: Seismology, Fiber-Optic DAS, Altimetry/Cloud Radar & Ocean Acoustics (`2.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.48×`** (`2.48×`) · `±0.25σ` **`4.85×`** (`4.68×`) · `±0.50σ` **`5.35×`** (`5.25×`) · `±1.00σ` **`6.11×`** (`5.99×`) · `VQ-Xovr` **`11.80×`** (`11.69×`, `2.71 bits/val`).
- **Source**: NOAA NCEI Jason-3 GDR-F SGDR (Cycle 300, Pass 159) (NOAA / CNES / NASA / EUMETSAT Public Domain).

![jason3_range_ocean_1d](images/samples/jason3_range_ocean_1d.png)

Radar travel-time distance between the Jason-3 satellite and the ocean surface along the same orbital pass, paired with the instrument's per-measurement range uncertainty (`range_ocean_mle3_rms`). Whenever the ground track crosses islands, coastlines, or sea ice (`24.4%` of samples), valid ocean measurements drop out and resume abruptly, testing whether predictors reset cleanly across gaps.

#### `argo_socean_psal_2d`
- **Array**: `2D (304 × 396)` `[profile, pressure_level]`, `float32` (482 KB), `nodata=NaN` (28.0% missing).
- **Uncertainty & Stratum**: Native archive/calibration `sigma/` map (median `σ = 0.01`, PSU (PSS-78); `VQ-Xovr`: `±0.02` median) · Stratum: *Weather NWP, Climate Reanalysis & Ocean Grids (`28.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`4.07×`** (`4.05×`) · `±0.25σ` **`21.49×`** (`21.16×`) · `±0.50σ` **`26.34×`** (`24.47×`) · `±1.00σ` **`33.60×`** (`28.02×`) · `VQ-Xovr` **`40.88×`** (`29.34×`, `0.78 bits/val`).
- **Source**: Argo GDAC / CSIRO Delayed-Mode Southern Ocean Float WMO 5905023 (`5905023_prof.nc`) (CC BY 4.0 (International Argo Program / CSIRO)).

![argo_socean_psal_2d](images/samples/argo_socean_psal_2d.png)

Vertical ocean salinity profiles (`practical salinity units`, `PSU`) collected across 304 surfacing cycles by an autonomous profiling float drifting through the Southern Ocean, paired with delayed-mode calibrated measurement uncertainty (`PSAL_ADJUSTED_ERROR`, median `0.01 PSU`). Shallow or bathymetry-limited casts leave `28.0%` `NaN` padding at depth, while valid water masses vary smoothly in both depth and cycle number.

#### `argo_socean_temp_2d`
- **Array**: `2D (304 × 396)` `[profile, pressure_level]`, `float32` (482 KB), `nodata=NaN` (28.0% missing).
- **Uncertainty & Stratum**: Native archive/calibration `sigma/` map (median `σ = 0.002`, degC (ITS-90); `VQ-Xovr`: `±0.008893` median) · Stratum: *Weather NWP, Climate Reanalysis & Ocean Grids (`28.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.86×`** (`2.85×`) · `±0.25σ` **`7.97×`** (`7.91×`) · `±0.50σ` **`9.44×`** (`9.38×`) · `±1.00σ` **`11.31×`** (`11.25×`) · `VQ-Xovr` **`17.29×`** (`17.35×`, `1.85 bits/val`).
- **Source**: Argo GDAC / CSIRO Delayed-Mode Southern Ocean Float WMO 5905023 (`5905023_prof.nc`) (CC BY 4.0 (International Argo Program / CSIRO)).

![argo_socean_temp_2d](images/samples/argo_socean_temp_2d.png)

Co-located Southern Ocean vertical temperature profiles (`°C`) from the same autonomous profiling float (`5905023`), paired with per-sample sensor calibration uncertainty (`TEMP_ADJUSTED_ERROR`, median `0.002 °C`). Comparing temperature (`±0.002 °C` error) against salinity (`±0.01 PSU` error) on the identical ocean cast geometry tests per-dataset physical error scaling across ocean hydrography.

#### `cloudnet_lidar_beta_2d`
- **Array**: `2D (2880 × 370)` `[time, height]`, `float32` (4.26 MB), `nodata=NaN` (74.7% missing).
- **Uncertainty & Stratum**: Native archive multiplicative relative error (`σ_rel = 12.20%`; `VQ-Xovr`: `±24.4%`) · Stratum: *Geophysics: Seismology, Fiber-Optic DAS, Altimetry/Cloud Radar & Ocean Acoustics (`2.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`5.48×`** (`5.48×`) · `±0.25σ` **`29.49×`** (`29.45×`) · `±0.50σ` **`36.07×`** (`36.00×`) · `±1.00σ` **`44.92×`** (`44.79×`) · `VQ-Xovr` **`59.08×`** (`61.97×`, `0.54 bits/val`).
- **Source**: FMI / ACTRIS Cloudnet Hyytiala Categorize (2024-07-05) (ACTRIS / FMI CC BY 4.0).

![cloudnet_lidar_beta_2d](images/samples/cloudnet_lidar_beta_2d.png)

Twenty-four hours of vertical laser (`lidar`) cloud and aerosol backscatter profiles (`30 s` steps × `370` altitude bins) over Hyytiälä, Finland, with a `0.5 dB` (`12.2%`) relative instrument error reported in file metadata. Nearly three-quarters (`74.7%`) of the time-height curtain is clear sky or laser-extinguished (`NaN`), while valid cloud echoes are strictly positive and span seven orders of magnitude.

#### `cloudnet_radar_z_2d`
- **Array**: `2D (2880 × 370)` `[time, height]`, `float32` (4.26 MB), `nodata=NaN` (77.6% missing).
- **Uncertainty & Stratum**: Native archive/calibration `sigma/` map (median `σ = 0.1491`, dBZ; `VQ-Xovr`: `±0.8068` median) · Stratum: *Geophysics: Seismology, Fiber-Optic DAS, Altimetry/Cloud Radar & Ocean Acoustics (`2.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`6.41×`** (`6.41×`) · `±0.25σ` **`17.62×`** (`16.10×`) · `±0.50σ` **`20.05×`** (`18.14×`) · `±1.00σ` **`23.14×`** (`20.72×`) · `VQ-Xovr` **`34.97×`** (`30.60×`, `0.92 bits/val`).
- **Source**: FMI / ACTRIS Cloudnet Hyytiala Categorize (2024-07-05) (ACTRIS / FMI CC BY 4.0).

![cloudnet_radar_z_2d](images/samples/cloudnet_radar_z_2d.png)

Co-located 24-hour millimeter-wave cloud radar reflectivity curtain (`dBZ`) over the same station, paired with per-pixel radar retrieval standard error (`Z_error`). Unlike the positive-only laser backscatter, logarithmic `dBZ` reflectivity crosses zero smoothly inside rain and ice clouds while sharing `77.6%` clear-sky `NaN` sparsity.

#### `esa_worldcover_2d`
- **Array**: `2D (4096 × 4096)` `[y, x]`, `uint8` (16.78 MB), no `nodata`.
- **Uncertainty & Stratum**: Exact discrete / nominal categories (`σ = 0`, strictly lossless across all tiers) · Stratum: *Multispectral Optical & Geostationary Earth Imagers (`15.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`30.32×`** (`18.00×`) · `±0.25σ` **`30.32×`** (`18.00×`) · `±0.50σ` **`30.32×`** (`18.00×`) · `±1.00σ` **`30.32×`** (`18.00×`) · `VQ-Xovr` **`30.32×`** (`18.00×`, `0.26 bits/val`).
- **Source**: ESA WorldCover 10 m 2021 v200 Land Cover Classification (`N60E024`, Southern Finland) (CC BY 4.0 (ESA WorldCover 2021 / Modified Copernicus Sentinel data)).

![esa_worldcover_2d](images/samples/esa_worldcover_2d.png)

Ten-meter-resolution land-cover classification map of a `41 × 41 km` region of southern Finland from the European Space Agency WorldCover archive. Each pixel stores one of nine unordered category codes (`10` = tree cover, `30` = grassland, `40` = cropland, `50` = built-up, `80` = open water, etc.): subtracting adjacent numbers has no physical meaning, making this a direct test for compact categorical palette and neighbor-match coding.

#### `jason3_waveforms_2d`
- **Array**: `2D (4096 × 104)` `[shot, range_gate]`, `int32` (1.70 MB), `nodata=2147483647` (0.0% missing) (9.3% exact `0`).
- **Uncertainty & Stratum**: Estimated noise (`σ = 634.3`, scaled waveform power counts; `VQ-Xovr`: `±9042`) · Stratum: *Geophysics: Seismology, Fiber-Optic DAS, Altimetry/Cloud Radar & Ocean Acoustics (`2.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.16×`** (`2.16×`) · `±0.25σ` **`4.83×`** (`4.81×`) · `±0.50σ` **`5.58×`** (`5.56×`) · `±1.00σ` **`6.60×`** (`6.54×`) · `VQ-Xovr` **`16.31×`** (`14.37×`, `1.96 bits/val`).
- **Source**: NOAA NCEI Jason-3 GDR-F SGDR (Cycle 300, Pass 159) (NOAA / CNES / NASA / EUMETSAT Public Domain).

![jason3_waveforms_2d](images/samples/jason3_waveforms_2d.png)

Individual 20 Hz radar return echo waveforms (`4,096` pulses × `104` time-delay range gates) reflected from the sea surface. Each pulse begins with a quiet pre-arrival thermal-noise floor (`gates 0–17`, including `9.3%` exact zeros), rises sharply at the wave-crest leading edge near gate 32, and decays slowly across the trailing wake — creating strong variance changes from column to column.

#### `tropomi_co_2d`
- **Array**: `2D (372 × 215)` `[scanline, ground_pixel]`, `float32` (320 KB), `nodata=NaN` (36.2% missing).
- **Uncertainty & Stratum**: Native archive/calibration `sigma/` map (median `σ = 0.0009794`, mol/m^2; `VQ-Xovr`: `±0.002025` median) · Stratum: *Hyperspectral Imaging & Atmospheric Infrared/UV Sounders (`3.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.26×`** (`2.27×`) · `±0.25σ` **`9.31×`** (`8.68×`) · `±0.50σ` **`11.34×`** (`10.44×`) · `±1.00σ` **`14.28×`** (`12.92×`) · `VQ-Xovr` **`18.97×`** (`16.48×`, `1.69 bits/val`).
- **Source**: ESA Sentinel-5P TROPOMI NRTI L2__CO (AWS Open Data meeo-s5p, 2024-07-01 12:00Z) (Copernicus Sentinel-5P Open Data (via MEEO AWS Open Data)).

![tropomi_co_2d](images/samples/tropomi_co_2d.png)

Total atmospheric carbon-monoxide column density captured along an orbital swath of the Sentinel-5P `TROPOMI` spectrometer, paired with per-pixel retrieval precision (`carbonmonoxide_total_column_precision`). Cloud screening leaves fragmented, irregular `NaN` holes (`36.2%`), and correlation along the flight path (`0.82`) is twice as strong as across the sensor row (`0.41`) due to detector row-to-row striping.

#### `tropomi_co_qa_2d`
- **Array**: `2D (372 × 215)` `[scanline, ground_pixel]`, `float32` (320 KB), `nodata=NaN` (50.9% missing).
- **Uncertainty & Stratum**: Native archive/calibration `sigma/` map (median `σ = 0.0009805`, mol/m^2; `VQ-Xovr`: `±0.002009` median) · Stratum: *Hyperspectral Imaging & Atmospheric Infrared/UV Sounders (`3.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.87×`** (`2.88×`) · `±0.25σ` **`10.96×`** (`10.39×`) · `±0.50σ` **`13.06×`** (`12.30×`) · `±1.00σ` **`15.89×`** (`14.87×`) · `VQ-Xovr` **`19.88×`** (`18.44×`, `1.61 bits/val`).
- **Source**: ESA Sentinel-5P TROPOMI NRTI L2__CO qa>=0.5 (AWS Open Data meeo-s5p, 2024-07-01 12:00Z) (Copernicus Sentinel-5P Open Data (via MEEO AWS Open Data)).

![tropomi_co_qa_2d](images/samples/tropomi_co_qa_2d.png)

The same Sentinel-5P carbon-monoxide orbital swath after applying the mission's recommended quality filter (`qa_value > 0.5`), paired with per-pixel precision. Stricter cloud and haze rejection raises missing-data `NaN` fraction to `50.9%` and breaks valid rows into shorter segments.

#### `umbra_sar_slc_2d`
- **Array**: `2D (512 × 1024)` `[azimuth, range]`, `complex64` (4.19 MB), `nodata=NaN` (0.0% missing).
- **Uncertainty & Stratum**: Estimated noise (`σ = 0.006718`, per Re/Im component; `VQ-Xovr`: `±0.02919`) · Stratum: *Spaceborne & Airborne SAR (SLC, RTC & Ice Velocity) (`16.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.19×`** (`1.19×`) · `±0.25σ` **`6.87×`** (`6.79×`) · `±0.50σ` **`8.65×`** (`8.51×`) · `±1.00σ` **`11.45×`** (`11.15×`) · `VQ-Xovr` **`26.32×`** (`22.69×`, `1.22 bits/val`).
- **Source**: Umbra Open Data X-band Spotlight SAR SICD (Melbourne, Australia, VV, AWS Open Data) (CC BY 4.0 (Umbra Space Open Data)).

![umbra_sar_slc_2d](images/samples/umbra_sar_slc_2d.png)

High-resolution X-band Spotlight Synthetic Aperture Radar (`SAR`) Single-Look Complex (`complex64`) image over Melbourne, Australia, where each pixel records reflected microwave amplitude and phase (`real + i·imag`). Urban buildings and bridges create over five orders of magnitude of amplitude contrast, while sub-wavelength surface roughness rotates phase rapidly from pixel to pixel.

#### `aviris_cuprite_3d`
- **Array**: `3D (128 × 128 × 224)` `[y, x, wavelength]`, `int16` (7.34 MB), `nodata=0` (8.0% missing).
- **Uncertainty & Stratum**: Estimated per-band `sigma/` map (median `σ = 11.86`, sensor DN per spectral band (broadcast along spatial axes); `VQ-Xovr`: `±51.15` median) · Stratum: *Hyperspectral Imaging & Atmospheric Infrared/UV Sounders (`3.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.38×`** (`2.41×`) · `±0.25σ` **`3.77×`** (`3.40×`) · `±0.50σ` **`4.71×`** (`4.09×`) · `±1.00σ` **`6.18×`** (`5.08×`) · `VQ-Xovr` **`10.96×`** (`7.87×`, `1.46 bits/val`).
- **Source**: NASA AVIRIS Cuprite 224-Band Hyperspectral Cube (via HuggingFace danaroth/cuprite) (NASA JPL AVIRIS Public Data (HuggingFace mirror)).

![aviris_cuprite_3d](images/samples/aviris_cuprite_3d.png)

Airborne visible-to-shortwave-infrared imaging spectrometer cube (`128 × 128` ground pixels × `224` narrow wavelength bands) over the Cuprite mineral district in Nevada. Smooth mineral absorption spectra are interrupted by two contiguous blocks of atmospheric water-vapor channels zeroed out across the entire scene (`8.0%` `nodata = 0`), while detector noise varies strongly across wavelengths.

#### `era5_mslp_3d`
- **Array**: `3D (32 × 512 × 256)` `[time, lon, lat]`, `float32` (16.78 MB), no `nodata`.
- **Uncertainty & Stratum**: Estimated noise (`σ = 0.5412`, stored array units; `VQ-Xovr`: `±10.96`) · Stratum: *Weather NWP, Climate Reanalysis & Ocean Grids (`28.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.74×`** (`2.72×`) · `±0.25σ` **`4.81×`** (`4.70×`) · `±0.50σ` **`5.37×`** (`5.44×`) · `±1.00σ` **`6.54×`** (`6.38×`) · `VQ-Xovr` **`14.58×`** (`13.57×`, `2.19 bits/val`).
- **Source**: Copernicus C3S / Google ARCO-ERA5 `mean_sea_level_pressure` (Blosc2 Zarr benchmark) (Copernicus C3S License (ECMWF ERA5 / Google Public Data)).

![era5_mslp_3d](images/samples/era5_mslp_3d.png)

Eight days of 6-hourly global mean sea-level atmospheric pressure (`Pa`, shown in `hPa`) from the Copernicus `ERA5` climate reanalysis on a 0.7° global longitude-latitude grid. Synoptic highs, lows, and mid-latitude storm tracks vary extremely smoothly across all three dimensions (`lag-1 correlation 0.98–1.00`) with zero missing cells.

#### `era5_precip_6hr_3d`
- **Array**: `3D (32 × 512 × 256)` `[time, lon, lat]`, `float32` (16.78 MB), `nodata=NaN` (6.2% missing) (8.1% exact `0`).
- **Uncertainty & Stratum**: Estimated noise (`σ = 2.396e-06`, stored precipitation units on active rain cells; `VQ-Xovr`: `±3.192e-05`) · Stratum: *Weather NWP, Climate Reanalysis & Ocean Grids (`28.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.49×`** (`1.32×`) · `±0.25σ` **`4.78×`** (`4.71×`) · `±0.50σ` **`5.42×`** (`5.30×`) · `±1.00σ` **`6.23×`** (`6.04×`) · `VQ-Xovr` **`12.10×`** (`11.36×`, `2.65 bits/val`).
- **Source**: Copernicus C3S / Google ARCO-ERA5 `total_precipitation_6hr` (Blosc2 Zarr benchmark) (Copernicus C3S License (ECMWF ERA5 / Google Public Data)).

![era5_precip_6hr_3d](images/samples/era5_precip_6hr_3d.png)

Global 6-hour accumulated precipitation (`m`) from the same `ERA5` reanalysis grid. Dry anticyclonic belts produce `8.6%` exact `0.0` cells and `6.2%` masked cells alongside narrow, fast-moving frontal rainbands and tropical convection, combining sparse exact zeros with skewed positive tails.

#### `era5_sst_3d`
- **Array**: `3D (32 × 512 × 256)` `[time, lon, lat]`, `float32` (16.78 MB), `nodata=NaN` (30.6% missing).
- **Uncertainty & Stratum**: Estimated noise (`σ = 0.02202`, stored array units; `VQ-Xovr`: `±0.04405`) · Stratum: *Weather NWP, Climate Reanalysis & Ocean Grids (`28.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`18.42×`** (`2.78×`) · `±0.25σ` **`25.05×`** (`21.92×`) · `±0.50σ` **`25.16×`** (`24.81×`) · `±1.00σ` **`30.39×`** (`27.36×`) · `VQ-Xovr` **`36.10×`** (`27.70×`, `0.89 bits/val`).
- **Source**: Copernicus C3S / Google ARCO-ERA5 `sea_surface_temperature` (Blosc2 Zarr benchmark) (Copernicus C3S License (ECMWF ERA5 / Google Public Data)).

![era5_sst_3d](images/samples/era5_sst_3d.png)

Global 6-hourly sea-surface temperature (`K`, shown in `°C`) from `ERA5`. Continental land masses (`30.5%` of the grid) are marked with negative-sign IEEE 754 `NaN` bit patterns (`0xffc00000` rather than standard `0x7fc00000`), testing whether lossless floating-point codecs preserve non-standard `NaN` payloads concisely while predicting smooth ocean temperatures across coastlines.

#### `era5_u10_wind_3d`
- **Array**: `3D (32 × 512 × 256)` `[time, lon, lat]`, `float32` (16.78 MB), no `nodata`.
- **Uncertainty & Stratum**: Estimated noise (`σ = 0.03225`, stored array units; `VQ-Xovr`: `±0.442`) · Stratum: *Weather NWP, Climate Reanalysis & Ocean Grids (`28.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.38×`** (`1.37×`) · `±0.25σ` **`5.32×`** (`5.24×`) · `±0.50σ` **`6.26×`** (`6.13×`) · `±1.00σ` **`7.51×`** (`7.31×`) · `VQ-Xovr` **`18.32×`** (`16.06×`, `1.75 bits/val`).
- **Source**: Copernicus C3S / Google ARCO-ERA5 `10m_u_component_of_wind` (Blosc2 Zarr benchmark) (Copernicus C3S License (ECMWF ERA5 / Google Public Data)).

![era5_u10_wind_3d](images/samples/era5_u10_wind_3d.png)

Global 6-hourly eastward wind speed at 10 meters height (`m/s`) from `ERA5`. Trade winds (negative, westward) and mid-latitude westerlies (positive, eastward) cross `0.0 m/s` continuously along shear lines and weather fronts, testing floating-point prediction across zero crossings.

#### `goes18_abi_limb_3d`
- **Array**: `3D (36 × 256 × 256)` `[time, y, x]`, `uint16` (4.72 MB), `nodata=65535` (19.2% missing).
- **Uncertainty & Stratum**: Estimated noise (`σ = 376.8`, stored array units; `VQ-Xovr`: `±753.6`) · Stratum: *Multispectral Optical & Geostationary Earth Imagers (`15.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.62×`** (`1.62×`) · `±0.25σ` **`4.13×`** (`3.51×`) · `±0.50σ` **`5.02×`** (`3.46×`) · `±1.00σ` **`6.22×`** (`3.05×`) · `VQ-Xovr` **`7.71×`** (`3.02×`, `2.08 bits/val`).
- **Source**: NOAA GOES-18 AWS Open Data ABI-L2-ACHAF Cloud-Top Height (36 x 10-min, 2024-06-28 12:00-17:50Z) (NOAA Public Domain (AWS Open Data)).

![goes18_abi_limb_3d](images/samples/goes18_abi_limb_3d.png)

Six hours (`36` ten-minute frames) of geostationary infrared cloud-top imagery from NOAA `GOES-18` straddling the curved edge of Earth's disk. Cold outer space beyond the horizon forms a stationary `19.2%` `nodata = 65535` mask, while cloud decks drift smoothly across the illuminated hemisphere.

#### `goes18_abi_rrqpe_3d`
- **Array**: `3D (36 × 256 × 256)` `[time, y, x]`, `uint16` (4.72 MB), `nodata=65535` (0.0% missing) (69.3% exact `0`).
- **Uncertainty & Stratum**: Estimated noise (`σ = 168.7`, stored precipitation units on active rain cells; `VQ-Xovr`: `±656.1`) · Stratum: *Multispectral Optical & Geostationary Earth Imagers (`15.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`3.74×`** (`3.66×`) · `±0.25σ` **`7.93×`** (`3.76×`) · `±0.50σ` **`9.25×`** (`4.03×`) · `±1.00σ` **`10.95×`** (`4.32×`) · `VQ-Xovr` **`16.01×`** (`1.58×`, `1.00 bits/val`).
- **Source**: NOAA GOES-18 AWS Open Data ABI-L2-RRQPEF (36 x 10-min, 2024-06-28 15:00-20:50Z) (NOAA Public Domain (AWS Open Data)).

![goes18_abi_rrqpe_3d](images/samples/goes18_abi_rrqpe_3d.png)

Six hours (`36` ten-minute frames) of geostationary satellite rainfall rate estimates from `GOES-18`. Nearly `70%` of all grid points are exact `0` (rain-free sky), punctuated by compact propagating storm cells — a classic test for separating an exact-zero dry background from lossy wet-cell rounding.

#### `hsi_indian_pines_3d`
- **Array**: `3D (200 × 145 × 145)` `[band, y, x]`, `uint16` (8.41 MB), no `nodata`.
- **Uncertainty & Stratum**: Estimated per-band `sigma/` map (median `σ = 10.38`, sensor DN per spectral band (broadcast along spatial axes); `VQ-Xovr`: `±55.6` median) · Stratum: *Hyperspectral Imaging & Atmospheric Infrared/UV Sounders (`3.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.31×`** (`2.26×`) · `±0.25σ` **`3.30×`** (`2.75×`) · `±0.50σ` **`4.17×`** (`3.49×`) · `±1.00σ` **`5.32×`** (`4.27×`) · `VQ-Xovr` **`9.82×`** (`7.20×`, `1.63 bits/val`).
- **Source**: AVIRIS Indian Pines (Purdue / mhaut HSI-datasets, BSQ uint16, 14-bit range) (Public Research Benchmark (NASA JPL AVIRIS / Purdue)).

![hsi_indian_pines_3d](images/samples/hsi_indian_pines_3d.png)

Airborne `AVIRIS` hyperspectral reflectance cube (`200` wavelength bands × `145 × 145` pixels) over agricultural fields and woodland in northwestern Indiana. Adjacent wavelength bands (`0.98`) and neighboring field pixels (`0.99`) are both strongly correlated, while ultraviolet and water-vapor edge bands carry higher sensor noise.

#### `hsi_paviau_3d`
- **Array**: `3D (103 × 610 × 340)` `[band, y, x]`, `uint16` (42.72 MB), no `nodata`.
- **Uncertainty & Stratum**: Estimated per-band `sigma/` map (median `σ = 13.34`, sensor DN per spectral band (broadcast along spatial axes); `VQ-Xovr`: `±35.58` median) · Stratum: *Hyperspectral Imaging & Atmospheric Infrared/UV Sounders (`3.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.40×`** (`2.40×`) · `±0.25σ` **`3.64×`** (`3.60×`) · `±0.50σ` **`4.57×`** (`4.30×`) · `±1.00σ` **`6.02×`** (`5.33×`) · `VQ-Xovr` **`8.54×`** (`7.31×`, `1.87 bits/val`).
- **Source**: ROSIS-03 Pavia University (Prof. P. Gamba / mhaut HSI-datasets, BSQ uint16, 13-bit range) (Academic Research Benchmark (University of Pavia)).

![hsi_paviau_3d](images/samples/hsi_paviau_3d.png)

Airborne `ROSIS-03` reflective-optics hyperspectral cube (`103` visible/near-infrared bands × `610 × 340` pixels at `1.3 m` ground resolution) over the University of Pavia, Italy. Sharp urban roofs, roads, trees, and shadows reduce spatial correlation (`0.93`) relative to rural farmland while spectral continuity reaches `1.00`.

#### `hsi_salinas_3d`
- **Array**: `3D (204 × 512 × 217)` `[band, y, x]`, `int16` (45.33 MB), no `nodata`.
- **Uncertainty & Stratum**: Estimated per-band `sigma/` map (median `σ = 3.707`, sensor DN per spectral band (broadcast along spatial axes); `VQ-Xovr`: `±20.02` median) · Stratum: *Hyperspectral Imaging & Atmospheric Infrared/UV Sounders (`3.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.87×`** (`2.87×`) · `±0.25σ` **`3.51×`** (`3.33×`) · `±0.50σ` **`4.77×`** (`4.36×`) · `±1.00σ` **`6.02×`** (`5.30×`) · `VQ-Xovr` **`11.09×`** (`8.33×`, `1.44 bits/val`).
- **Source**: AVIRIS Salinas Valley (mhaut HSI-datasets, BSQ int16, 14-bit range) (Public Research Benchmark (NASA JPL AVIRIS)).

![hsi_salinas_3d](images/samples/hsi_salinas_3d.png)

Airborne `AVIRIS` 204-band hyperspectral cube (`204 × 512 × 217` `int16`) over irrigated vegetable fields and vineyards in Salinas Valley, California. Large uniform crop parcels and smooth reflectance curves yield `0.98–0.99` correlation along all three axes with band-dependent detector noise.

#### `itslive_glacier_vel_3d`
- **Array**: `3D (512 × 30 × 30)` `[observation, y, x]`, `int16` (0.92 MB), `nodata=-32767` (6.2% missing).
- **Uncertainty & Stratum**: Native archive/calibration `sigma/` map (median `σ = 71`, m/yr integer ice-surface speed; `VQ-Xovr`: `±142` median) · Stratum: *Spaceborne & Airborne SAR (SLC, RTC & Ice Velocity) (`16.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.23×`** (`2.23×`) · `±0.25σ` **`5.10×`** (`2.62×`) · `±0.50σ` **`6.46×`** (`3.00×`) · `±1.00σ` **`8.19×`** (`3.50×`) · `VQ-Xovr` **`10.10×`** (`4.04×`, `1.58 bits/val`).
- **Source**: NASA MEaSUREs ITS_LIVE v2 Jakobshavn Isbrae Ice Velocity Cube (`X-250000_Y-2250000.zarr`, AWS Open Data) (Public Domain (NASA JPL MEaSUREs ITS_LIVE)).

![itslive_glacier_vel_3d](images/samples/itslive_glacier_vel_3d.png)

Multi-mission satellite ice-surface speed time series (`512` repeat-image pairs over `30 × 30` grid cells in `m/yr`) across Greenland's fast-flowing Jakobshavn Isbræ outlet glacier (`NASA MEaSUREs ITS_LIVE v2`), paired with per-observation image-correlation velocity error (`v_error`, median `71 m/yr`). Irregular satellite revisit intervals and variable cloud/matching noise make temporal correlation low (`0.27`) despite smooth spatial velocity shear (`0.96–0.97`).

#### `noaa_oisst_3d`
- **Array**: `3D (16 × 360 × 720)` `[day, lat, lon]`, `int16` (8.29 MB), `nodata=-999` (33.4% missing).
- **Uncertainty & Stratum**: Native archive/calibration `sigma/` map (median `σ = 13`, 0.01 degC scaled int16 units (`scale_factor = 0.01`); `VQ-Xovr`: `±26` median) · Stratum: *Weather NWP, Climate Reanalysis & Ocean Grids (`28.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`6.18×`** (`6.14×`) · `±0.25σ` **`10.66×`** (`7.58×`) · `±0.50σ` **`13.36×`** (`8.67×`) · `±1.00σ` **`16.49×`** (`9.79×`) · `VQ-Xovr` **`20.49×`** (`10.39×`, `0.78 bits/val`).
- **Source**: NOAA NCEI Daily Optimum Interpolation Sea Surface Temperature v2.1 (2024-07-01..16, AWS Open Data) (Public Domain (NOAA NCEI)).

![noaa_oisst_3d](images/samples/noaa_oisst_3d.png)

Sixteen consecutive daily global `0.25°` sea-surface temperature grids (`0.01 °C` integer units, `33.4%` land `-999`) from NOAA's Daily Optimum Interpolation SST v2.1 archive, paired with the product's spatially varying daily analysis error grid (`err`, right-center panel, showing elevated uncertainty along sea-ice margins and western boundary currents).

#### `noaa_ssh_sla_3d`
- **Array**: `3D (61 × 65 × 129)` `[time, lat, lon]`, `float64` (4.09 MB), `nodata=NaN` (9.8% missing).
- **Uncertainty & Stratum**: Estimated noise (`σ = 0.003064`, stored array units; `VQ-Xovr`: `±0.0238`) · Stratum: *Weather NWP, Climate Reanalysis & Ocean Grids (`28.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`7.82×`** (`7.81×`) · `±0.25σ` **`13.78×`** (`10.71×`) · `±0.50σ` **`16.94×`** (`12.49×`) · `±1.00σ` **`21.59×`** (`14.70×`) · `VQ-Xovr` **`48.60×`** (`21.79×`, `1.32 bits/val`).
- **Source**: NOAA CoastWatch ERDDAP Multi-Satellite Altimetry SLA (nesdisSSH1day, 64 days May-Jul 2024) (NOAA CoastWatch / NESDIS Public Domain).

![noaa_ssh_sla_3d](images/samples/noaa_ssh_sla_3d.png)

Sixty-one daily satellite-altimetry sea-level anomaly grids (`float64`, in meters relative to a multi-year mean sea surface) spanning coastal waters (`9.8%` land `NaN`). Eddies and geostrophic currents cross zero smoothly (`0.93–0.97` correlation), and stored values originate from a `0.0001 m` decimal grid that tests exact integer decimal-scale recovery.

#### `tropomi_co_ak_3d`
- **Array**: `3D (128 × 215 × 50)` `[scanline, ground_pixel, layer]`, `float32` (5.50 MB), `nodata=NaN` (27.9% missing).
- **Uncertainty & Stratum**: Estimated noise (`σ = 6.832e-05`, stored array units; `VQ-Xovr`: `±0.003527`) · Stratum: *Hyperspectral Imaging & Atmospheric Infrared/UV Sounders (`3.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.79×`** (`2.80×`) · `±0.25σ` **`6.24×`** (`6.28×`) · `±0.50σ` **`7.17×`** (`7.20×`) · `±1.00σ` **`8.35×`** (`8.31×`) · `VQ-Xovr` **`20.08×`** (`16.75×`, `1.59 bits/val`).
- **Source**: ESA Sentinel-5P TROPOMI NRTI L2__CO Averaging Kernel (AWS Open Data meeo-s5p, 2024-07-01 12:00Z) (Copernicus Sentinel-5P Open Data (via MEEO AWS Open Data)).

![tropomi_co_ak_3d](images/samples/tropomi_co_ak_3d.png)

Fifty-layer vertical atmospheric sensitivity profiles (*averaging kernels*) accompanying the Sentinel-5P carbon-monoxide retrieval (`27.9%` `NaN` columns). Whenever a ground pixel is cloud-masked, all 50 vertical pressure layers are missing together, while valid columns vary very smoothly with altitude (`0.97`).

#### `cmip6_ocean_thetao_4d`
- **Array**: `4D (36 × 40 × 32 × 48)` `[time, depth, lat, lon]`, `float32` (8.85 MB), `nodata=NaN` (33.3% missing).
- **Uncertainty & Stratum**: Estimated noise (`σ = 0.0007913`, stored array units; `VQ-Xovr`: `±0.01559`) · Stratum: *Weather NWP, Climate Reanalysis & Ocean Grids (`28.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`3.10×`** (`3.15×`) · `±0.25σ` **`7.75×`** (`7.79×`) · `±0.50σ` **`8.86×`** (`8.79×`) · `±1.00σ` **`10.18×`** (`9.99×`) · `VQ-Xovr` **`20.03×`** (`17.98×`, `1.60 bits/val`).
- **Source**: CMIP6 NASA-GISS GISS-E2-1-G Ocean Potential Temperature (36 months, AWS Open Data cmip6-pds) (CMIP6 CC BY 4.0 (AWS Open Data)).

![cmip6_ocean_thetao_4d](images/samples/cmip6_ocean_thetao_4d.png)

Three years (`36` monthly steps × `40` depth levels × `32 × 48` horizontal cells) of 3D ocean potential temperature (`°C`) from a `CMIP6` global climate model (`NASA GISS-E2-1-G`). Continental land and stepped seafloor topography form a static `33.3%` `NaN` mask, while ocean interior temperatures are smooth along time, depth, latitude, and longitude (`1.00`).

#### `cmip6_ocean_thetao_bitround_4d`
- **Array**: `4D (36 × 40 × 32 × 48)` `[time, depth, lat, lon]`, `float32` (8.85 MB), `nodata=NaN` (33.3% missing) (`min_tz=12`).
- **Uncertainty & Stratum**: Exact discrete at sensor-noise tiers (`σ = 0`); `VQ-Xovr`: `±0.01737` (exact discrete / pre-quantized values) · Stratum: *Weather NWP, Climate Reanalysis & Ocean Grids (`28.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`11.45×`** (`11.34×`) · `±0.25σ` **`11.45×`** (`11.34×`) · `±0.50σ` **`11.45×`** (`11.34×`) · `±1.00σ` **`11.45×`** (`11.34×`) · `VQ-Xovr` **`20.88×`** (`18.19×`, `1.53 bits/val`).
- **Source**: CMIP6 NASA-GISS GISS-E2-1-G Ocean Temperature BitRound(keepbits=11) (36 months) (CMIP6 CC BY 4.0 (derived via IEEE-754 half-to-even BitRound)).

![cmip6_ocean_thetao_bitround_4d](images/samples/cmip6_ocean_thetao_bitround_4d.png)

The same 4D `CMIP6` ocean temperature volume after rounding floating-point significands to `11` binary digits (`BitRound`), zeroing the lowest `12` bits of every valid `float32` word (`min_tz = 12`). At sensor-noise tiers it is treated as pre-rounded exact data (`Lossless`), while at the `VQ-Xovr` tier (`±0.0174 °C`) it tests coarse re-quantization without double-rounding artifacts.

#### `cris_fs_lwir_4d`
- **Array**: `4D (16 × 30 × 9 × 717)` `[scan, for, fov, channel]`, `float32` (12.39 MB), no `nodata`.
- **Uncertainty & Stratum**: Native archive/calibration `sigma/` map (median `σ = 0.07188`, mW/(m^2 sr cm^-1); `VQ-Xovr`: `±0.9484` median) · Stratum: *Hyperspectral Imaging & Atmospheric Infrared/UV Sounders (`3.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.75×`** (`1.74×`) · `±0.25σ` **`6.79×`** (`6.37×`) · `±0.50σ` **`8.52×`** (`7.88×`) · `±1.00σ` **`11.00×`** (`9.99×`) · `VQ-Xovr` **`25.84×`** (`18.35×`, `1.24 bits/val`).
- **Source**: NOAA-20 JPSS CrIS-FS-SDR (AWS Open Data, 4 consecutive granules / 16 scans, 2024-07-01) (NOAA JPSS Public Domain (AWS Open Data)).

![cris_fs_lwir_4d](images/samples/cris_fs_lwir_4d.png)

Four-dimensional longwave infrared atmospheric sounder radiance cube (`16` scanlines × `30` fields of regard × `9` detector footprints × `717` spectral channels) from the `NOAA-20` `CrIS` instrument, paired with official per-channel radiometric noise (`ES_NEdNLW`). Thermal Earth emission keeps all values strictly positive with dense rotational-vibrational `CO₂`, `O₃`, and `H₂O` absorption lines.

#### `cris_fs_swir_4d`
- **Array**: `4D (16 × 30 × 9 × 637)` `[scan, for, fov, channel]`, `float32` (11.01 MB), no `nodata`.
- **Uncertainty & Stratum**: Native archive/calibration `sigma/` map (median `σ = 0.008411`, mW/(m^2 sr cm^-1); `VQ-Xovr`: `±0.02042` median) · Stratum: *Hyperspectral Imaging & Atmospheric Infrared/UV Sounders (`3.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.37×`** (`1.37×`) · `±0.25σ` **`8.62×`** (`7.79×`) · `±0.50σ` **`11.37×`** (`10.04×`) · `±1.00σ` **`15.95×`** (`13.43×`) · `VQ-Xovr` **`23.73×`** (`18.65×`, `1.35 bits/val`).
- **Source**: NOAA-20 JPSS CrIS-FS-SDR (AWS Open Data, 4 consecutive granules / 16 scans, 2024-07-01) (NOAA JPSS Public Domain (AWS Open Data)).

![cris_fs_swir_4d](images/samples/cris_fs_swir_4d.png)

Shortwave infrared companion cube (`637` spectral channels) from the same `NOAA-20` `CrIS` soundergranule, paired with per-channel radiometric noise (`ES_NEdNSW`). In deep molecular absorption bands on the nightside/twilight swath, calibrated radiances fluctuate symmetrically around `0.0` (`-0.035` to `+1.05`), testing zero-crossing floating-point handling.

#### `goes18_abi_radm_4d`
- **Array**: `4D (48 × 4 × 128 × 128)` `[time, band, y, x]`, `int16` (6.29 MB), `nodata=4095` (0.0% missing).
- **Uncertainty & Stratum**: Estimated per-band `sigma/` map (median `σ = 10.34`, stored array units per channel/band; `VQ-Xovr`: `±20.68` median) · Stratum: *Multispectral Optical & Geostationary Earth Imagers (`15.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`3.46×`** (`3.53×`) · `±0.25σ` **`5.10×`** (`3.53×`) · `±0.50σ` **`6.24×`** (`3.53×`) · `±1.00σ` **`7.25×`** (`3.53×`) · `VQ-Xovr` **`9.74×`** (`4.84×`, `1.64 bits/val`).
- **Source**: NOAA GOES-18 AWS Open Data ABI-L1b-RadM1 (48 min x 4 IR bands, 2024-06-28 18:00-18:47Z) (NOAA Public Domain (AWS Open Data)).

![goes18_abi_radm_4d](images/samples/goes18_abi_radm_4d.png)

Forty-eight 1-minute rapid-scan geostationary frames across four infrared channels (`128 × 128` pixels) from `GOES-18`, paired with per-band noise estimates. Because the four infrared bands have very different numeric dynamic ranges and detector noise floors, per-band step sizing (`LPCodecD`) avoids locking all four bands to the finest channel's step.

#### `wb2_ifs_ens_5d`
- **Array**: `5D (4 × 8 × 32 × 64 × 32)` `[init_time, member, lead_time, lon, lat]`, `float32` (8.39 MB), `nodata=NaN` (0.0% missing).
- **Uncertainty & Stratum**: Estimated noise (`σ = 0.193`, m/s (10m eastward wind analysis spread); `VQ-Xovr`: `±1.495`) · Stratum: *Weather NWP, Climate Reanalysis & Ocean Grids (`28.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.28×`** (`1.29×`) · `±0.25σ` **`6.56×`** (`6.51×`) · `±0.50σ` **`8.12×`** (`7.99×`) · `±1.00σ` **`10.39×`** (`9.99×`) · `VQ-Xovr` **`22.84×`** (`18.37×`, `1.40 bits/val`).
- **Source**: Google Cloud WeatherBench2 ECMWF IFS Ensemble (10m_u_component_of_wind, 32 x 6h leads) (ECMWF / WeatherBench2 CC BY 4.0 (Google Cloud Public Data)).

![wb2_ifs_ens_5d](images/samples/wb2_ifs_ens_5d.png)

Five-dimensional global weather forecast ensemble (`4` forecast start dates × `8` perturbed ensemble members × `32` six-hourly lead times × `64 × 32` grid) of 10-meter wind (`m/s`) from the European Centre (`ECMWF` `IFS`, via `WeatherBench 2`). At early lead times all 8 members agree closely (setting the empirical `±1σ` analysis spread), then fan out chaotically over the 8-day forecast.


---

## 2. Satellite Image Time Series (`SITS`, 3D–4D — 6 Arrays)

Repeated optical and synthetic-aperture radar image stacks acquired over the same ground footprint across dozens of satellite passes, testing how compression adapts to cloud cover, diagonal swath borders, and seasonal vegetation cycles.

#### `hls_s30_fmask_3d`
- **Array**: `3D (32 × 128 × 128)` `[time, y, x]`, `uint8` (0.52 MB), `nodata=255` (38.6% missing).
- **Uncertainty & Stratum**: Exact discrete / nominal categories (`σ = 0`, strictly lossless across all tiers) · Stratum: *Multispectral Optical & Geostationary Earth Imagers (`15.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`22.70×`** (`11.27×`) · `±0.25σ` **`22.70×`** (`11.27×`) · `±0.50σ` **`22.70×`** (`11.27×`) · `±1.00σ` **`22.70×`** (`11.27×`) · `VQ-Xovr` **`22.70×`** (`11.27×`, `0.35 bits/val`).
- **Source**: NASA HLS S30 v2.0 Fmask via Microsoft Planetary Computer (MGRS T35VLG, 32 dates) (NASA / USGS / ESA Public Data (via Planetary Computer)).

![hls_s30_fmask_3d](images/samples/hls_s30_fmask_3d.png)

Thirty-two-date cloud, cloud-shadow, snow, and water quality bitmask stack (`uint8`) from Harmonized Landsat Sentinel-2 (`HLS S30`), with `38.6%` diagonal orbital-swath `nodata = 255` borders. Pixels take a small set of discrete bit-flag integers that form coherent spatial patches (`0.96–0.97`) but switch unpredictably between passes (`-0.09`).

#### `hls_s30_ard_4d`
- **Array**: `4D (32 × 6 × 128 × 128)` `[time, band, y, x]`, `int16` (6.29 MB), `nodata=-9999` (37.2% missing).
- **Uncertainty & Stratum**: Estimated per-band `sigma/` map (median `σ = 26.93`, stored array units per channel/band; `VQ-Xovr`: `±169` median) · Stratum: *Multispectral Optical & Geostationary Earth Imagers (`15.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.87×`** (`3.02×`) · `±0.25σ` **`5.29×`** (`4.25×`) · `±0.50σ` **`6.59×`** (`5.07×`) · `±1.00σ` **`8.34×`** (`5.96×`) · `VQ-Xovr` **`16.21×`** (`9.35×`, `0.99 bits/val`).
- **Source**: NASA HLS S30 v2.0 via Microsoft Planetary Computer (MGRS T35VLG, 32 dates Apr-Jul 2024) (NASA / USGS / ESA Public Data (via Planetary Computer)).

![hls_s30_ard_4d](images/samples/hls_s30_ard_4d.png)

Six-band optical surface-reflectance time series (`32` dates × `6` bands × `128 × 128` pixels, `int16` in `0.0001` reflectance units) paired with `hls_s30_fmask_3d` (`37.2%` swath `nodata = -9999`). Bright unmasked clouds create abrupt temporal spikes (`time` correlation `0.21`) while spatial (`0.99`) and cross-band (`0.85`) smoothness remain strong.

#### `hls_s30_sits_4d`
- **Array**: `4D (64 × 4 × 128 × 128)` `[time, band, y, x]`, `int16` (8.39 MB), `nodata=-9999` (0.0% missing).
- **Uncertainty & Stratum**: Estimated per-band `sigma/` map (median `σ = 31.45`, stored array units per channel/band; `VQ-Xovr`: `±186.8` median) · Stratum: *Multispectral Optical & Geostationary Earth Imagers (`15.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.93×`** (`1.90×`) · `±0.25σ` **`3.53×`** (`3.18×`) · `±0.50σ` **`4.36×`** (`3.90×`) · `±1.00σ` **`5.39×`** (`4.74×`) · `VQ-Xovr` **`10.04×`** (`8.19×`, `1.59 bits/val`).
- **Source**: NASA HLS S30 v2.0 Seasonal SITS via Planetary Computer (MGRS T29SQB, 64 dates Aug 2023-Aug 2024) (NASA / USGS / ESA Public Data (via Planetary Computer)).

![hls_s30_sits_4d](images/samples/hls_s30_sits_4d.png)

Full-year (`64`-date × `4`-band × `128 × 128`) optical surface-reflectance stack with complete spatial coverage (`0%` missing) but unmasked weather: intermittent bright clouds interrupt an otherwise smooth seasonal land-surface trajectory (`time` correlation `0.24`, spatial `0.99`, band `0.93`).

#### `hls_s30_sits_clear_4d`
- **Array**: `4D (64 × 4 × 128 × 128)` `[time, band, y, x]`, `int16` (8.39 MB), `nodata=-9999` (43.6% missing).
- **Uncertainty & Stratum**: Estimated per-band `sigma/` map (median `σ = 40.48`, stored array units per channel/band; `VQ-Xovr`: `±117.9` median) · Stratum: *Multispectral Optical & Geostationary Earth Imagers (`15.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`3.65×`** (`3.67×`) · `±0.25σ` **`7.54×`** (`6.63×`) · `±0.50σ` **`9.23×`** (`8.14×`) · `±1.00σ` **`11.39×`** (`9.77×`) · `VQ-Xovr` **`16.18×`** (`13.00×`, `0.99 bits/val`).
- **Source**: NASA HLS S30 v2.0 Cloud-Masked Seasonal SITS via Planetary Computer (MGRS T29SQB, 64 dates) (NASA / USGS / ESA Public Data (via Planetary Computer)).

![hls_s30_sits_clear_4d](images/samples/hls_s30_sits_clear_4d.png)

The identical `64`-date `HLS S30` stack after replacing cloud- and shadow-contaminated observations with `nodata = -9999` (`43.6%` irregular spatio-temporal holes). Removing cloud spikes exposes the smooth seasonal greening and senescence of crops and forests, raising temporal correlation from `0.24` to `0.99`.

#### `sentinel1_rtc_4d`
- **Array**: `4D (32 × 2 × 128 × 128)` `[time, pol, y, x]`, `float32` (4.19 MB), `nodata=NaN` (0.0% missing).
- **Uncertainty & Stratum**: Estimated multiplicative relative error (`σ_rel = 6.85%`; `VQ-Xovr`: `±45.0%`) · Stratum: *Spaceborne & Airborne SAR (SLC, RTC & Ice Velocity) (`16.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.35×`** (`1.35×`) · `±0.25σ` **`5.62×`** (`5.62×`) · `±0.50σ` **`6.80×`** (`6.79×`) · `±1.00σ` **`8.53×`** (`8.52×`) · `VQ-Xovr` **`19.66×`** (`19.66×`, `1.63 bits/val`).
- **Source**: Copernicus Sentinel-1 RTC (Orbit 80, 32 x 12-day passes Aug 2023-Sep 2024, Planetary Computer) (Copernicus Sentinel-1 Open Data (via Planetary Computer)).

![sentinel1_rtc_4d](images/samples/sentinel1_rtc_4d.png)

Thirty-two-date dual-polarization (`VV`, `VH`) C-band radar backscatter stack (`float32` linear power) from `Copernicus Sentinel-1`. Coherent radar interference (*speckle*) produces multiplicative proportional noise (`σ_i ∝ x_i`) and a heavy positive tail within each image, while permanent ground structures keep temporal correlation high (`0.90`).

#### `sentinel2_l2a_4d`
- **Array**: `4D (32 × 4 × 128 × 128)` `[time, band, y, x]`, `uint16` (4.19 MB), `nodata=0` (0.0% missing).
- **Uncertainty & Stratum**: Estimated per-band `sigma/` map (median `σ = 12.24`, stored array units per channel/band; `VQ-Xovr`: `±106.7` median) · Stratum: *Multispectral Optical & Geostationary Earth Imagers (`15.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.07×`** (`1.98×`) · `±0.25σ` **`3.03×`** (`2.76×`) · `±0.50σ` **`3.72×`** (`3.39×`) · `±1.00σ` **`4.68×`** (`4.20×`) · `VQ-Xovr` **`10.60×`** (`7.34×`, `1.51 bits/val`).
- **Source**: Element84 Sentinel-2 L2A COGs (AWS Open Data, Tile 34VFM, 32 dates May-Jul 2024) (Copernicus Sentinel Data (Open Access)).

![sentinel2_l2a_4d](images/samples/sentinel2_l2a_4d.png)

Thirty-two-date × four-band (`blue, green, red, near-infrared`) 10-meter surface-reflectance cube (`uint16`) from `Copernicus Sentinel-2 L2A`. Within each acquisition date, 10 m land parcels (`1.00`) and optical bands (`0.93`) are tightly coupled, whereas intermittent cloud cover lowers date-to-date correlation (`0.32`).


---

## 3. Learned Geospatial Embeddings (3D–4D — 4 Arrays)

Dense 128-number pixel representations distilled from annual satellite time series by Earth foundation models (`TESSERA v1` and nested-prefix `TESSERA v2`), where neighboring map pixels are smooth while feature channels are nearly uncorrelated.

#### `tessera_scales_3d`
- **Array**: `3D (9 × 64 × 128)` `[year, y, x]`, `float32` (295 KB), `nodata=0.0` (0.0% missing).
- **Uncertainty & Stratum**: Estimated multiplicative relative error (`σ_rel = 4.50%`; `VQ-Xovr`: `±13.1%`) · Stratum: *Planetary Geospatial Foundation-Model Embeddings (`0.5%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.44×`** (`1.44×`) · `±0.25σ` **`6.17×`** (`6.17×`) · `±0.50σ` **`7.61×`** (`7.61×`) · `±1.00σ` **`9.84×`** (`9.84×`) · `VQ-Xovr` **`19.54×`** (`19.10×`, `1.64 bits/val`).
- **Source**: Cambridge TESSERA v1 Per-Pixel Dequantization Scales (grid_0.15_52.25, 2017-2025) (TESSERA Open Data (University of Cambridge / Source Cooperative)).

![tessera_scales_3d](images/samples/tessera_scales_3d.png)

Nine-year (`2017–2025`) companion array of positive `float32` per-pixel scale factors (`max_b |emb_b| / 127`) used to dequantize `TESSERA v1` `int8` feature vectors over Cambridge, UK. Scale factors reflect local landscape contrast (`spatial correlation ~0.72`) but reset independently each calendar year (`year correlation -0.02`).

#### `tessera_embeddings_4d`
- **Array**: `4D (9 × 64 × 128 × 128)` `[year, y, x, channel]`, `int8` (9.44 MB), no `nodata` (0.9% exact `0`).
- **Uncertainty & Stratum**: Exact discrete at sensor-noise tiers (`σ = 0`); `VQ-Xovr`: `±17.79` (exact discrete / pre-quantized values) · Stratum: *Planetary Geospatial Foundation-Model Embeddings (`0.5%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.38×`** (`1.38×`) · `±0.25σ` **`1.38×`** (`1.38×`) · `±0.50σ` **`1.38×`** (`1.38×`) · `±1.00σ` **`1.38×`** (`1.38×`) · `VQ-Xovr` **`5.73×`** (`4.44×`, `1.40 bits/val`).
- **Source**: Cambridge TESSERA v1 Annual Embeddings (grid_0.15_52.25, 2017-2025, source.coop) (TESSERA Open Data (University of Cambridge / Source Cooperative)).

![tessera_embeddings_4d](images/samples/tessera_embeddings_4d.png)

Nine-year (`2017–2025`) 128-channel `int8` feature cube (`9 × 64 × 128 × 128`, `[year, y, x, channel]`) from first-generation `TESSERA v1`. Neighboring 10 m ground pixels (`0.94–0.95`) and consecutive years (`0.69`) vary smoothly, whereas unordered embedding channels are mutually uncorrelated (`0.03`).

#### `tessera_v2_matryoshka_4d`
- **Array**: `4D (4 × 128 × 64 × 64)` `[year, band, y, x]`, `float32` (8.39 MB), `nodata=NaN` (0.0% missing) (2.5% exact `0`).
- **Uncertainty & Stratum**: Matryoshka prefix-weighted `sigma/` map across `K ∈ {4,16,32,64,128}` (`σ_b ∈ [0.02659, 0.1161]`, LayerNorm(128) float32 Matryoshka embedding units; `VQ-Xovr`: `2.0× σ_b`) · Stratum: *Planetary Geospatial Foundation-Model Embeddings (`0.5%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.34×`** (`1.34×`) · `±0.25σ` **`9.72×`** (`9.15×`) · `±0.50σ` **`12.92×`** (`11.69×`) · `±1.00σ` **`17.58×`** (`14.58×`) · `VQ-Xovr` **`24.13×`** (`17.35×`, `1.33 bits/val`).
- **Source**: TESSERA v2 Large (`TESSERA-V-2.0-2B-L`) Matryoshka Embeddings (grid_0.15_52.25, 2021-2024, Source Cooperative) (CC0-1.0 Public Domain (University of Cambridge / geotessera)).

![tessera_v2_matryoshka_4d](images/samples/tessera_v2_matryoshka_4d.png)

Four-year (`2021–2024`) `float32` **Matryoshka** ('nested-doll') Earth foundation-model embedding cube (`4 × 128 × 64 × 64`, stored band-first `[year, band, y, x]`) from `TESSERA v2` (`TESSERA-V-2.0-2B-L`, CC0), trained so any leading slice `band[0:K]` for `K ∈ {4, 16, 32, 64, 128}` works standalone. Its companion `sigma` map weights the five nested shells by `[0.29, 0.44, 0.55, 0.73, 1.27] × σ_obs` (`σ_obs = 0.0912`), preserving the exact full-128-D noise budget while giving heavily reused inner `K=4` and `K=16` prefixes `3.4×` and `2.3×` tighter error bounds.

#### `tessera_v2_matryoshka_int8_4d`
- **Array**: `4D (4 × 128 × 64 × 64)` `[year, band, y, x]`, `int8` (2.10 MB), no `nodata` (2.5% exact `0`).
- **Uncertainty & Stratum**: Matryoshka prefix-weighted `sigma/` map across `K ∈ {4,16,32,64,128}` (`σ_b ∈ [0.8415, 3.674]`, quantized int8 Matryoshka codes (median scale = 0.03159); `VQ-Xovr`: `2.0× σ_b`) · Stratum: *Planetary Geospatial Foundation-Model Embeddings (`0.5%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.29×`** (`2.29×`) · `±0.25σ` **`2.29×`** (`2.29×`) · `±0.50σ` **`3.17×`** (`2.89×`) · `±1.00σ` **`4.46×`** (`3.65×`) · `VQ-Xovr` **`6.19×`** (`4.31×`, `1.29 bits/val`).
- **Source**: TESSERA v2 Large (`TESSERA-V-2.0-2B-L`) Quantized int8 Matryoshka Codes (grid_0.15_52.25, 2021-2024, Source Cooperative) (CC0-1.0 Public Domain (University of Cambridge / geotessera)).

![tessera_v2_matryoshka_int8_4d](images/samples/tessera_v2_matryoshka_int8_4d.png)

Published `ADR-031 v2` `int8` quantized representation (`4 × 128 × 64 × 64`, `[year, band, y, x]`) of the same `TESSERA v2` Matryoshka cube, paired with its Matryoshka-weighted `int8` `sigma` map (`[0.84, 1.28, 1.58, 2.09, 3.67]` counts). Because integer rounding activates only once allowed error reaches `±1` count, Matryoshka weighting automatically keeps all 128 bands lossless at `±0.25σ`, keeps inner `band[0:32]` lossless at `±0.50σ`, and keeps `band[0:4]` lossless at `±1.00σ` while grading outer shells.


---

## 4. Microscopy, Cryo-EM & Light-Source Detectors (3D–4D — 4 Arrays)

Three- and four-dimensional biological and structural-biology volumes spanning focused-ion-beam electron microscopy, cryo-electron microscopy density maps, two-channel fluorescence microscopy, and 32-panel X-ray free-electron laser crystallography detectors.

#### `emdb_cryoem_map_3d`
- **Array**: `3D (128 × 128 × 128)` `[z, y, x]`, `float32` (8.39 MB), no `nodata`.
- **Uncertainty & Stratum**: Native archive/calibration `sigma/` map (median `σ = 0.005175`, cryo-EM electrostatic potential density units; `VQ-Xovr`: `±0.01035` median) · Stratum: *Bioimaging, Volume EM, Cryo-EM & X-ray Light-Source Detectors (`5.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.21×`** (`1.22×`) · `±0.25σ` **`9.08×`** (`8.91×`) · `±0.50σ` **`11.89×`** (`11.35×`) · `±1.00σ` **`16.18×`** (`14.81×`) · `VQ-Xovr` **`22.17×`** (`18.93×`, `1.44 bits/val`).
- **Source**: EMDB EMD-17000 Cryo-EM Gold-Standard Half-Map Reconstruction (`files.wwpdb.org`, CC0) (CC0 1.0 Public Domain (EMDB / wwPDB)).

![emdb_cryoem_map_3d](images/samples/emdb_cryoem_map_3d.png)

Three-dimensional cryo-electron microscopy macromolecular density volume (`128 × 128 × 128` `float32`, `EMDB EMD-17000`), reconstructed by averaging two independent half-dataset volumes `(H₁ + H₂)/2` and paired with local 3D voxel standard error `σ(z, y, x)` computed directly from the half-map difference `(H₁ − H₂)/2` (middle panel). High-contrast protein density sits in the center surrounded by vitreous-ice background noise.

#### `janelia_fibsem_3d`
- **Array**: `3D (128 × 128 × 128)` `[z, y, x]`, `uint8` (2.10 MB), no `nodata`.
- **Uncertainty & Stratum**: Estimated noise (`σ = 2.471`, stored array units; `VQ-Xovr`: `±8.896`) · Stratum: *Bioimaging, Volume EM, Cryo-EM & X-ray Light-Source Detectors (`5.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.70×`** (`1.70×`) · `±0.25σ` **`1.70×`** (`1.70×`) · `±0.50σ` **`2.55×`** (`2.44×`) · `±1.00σ` **`3.16×`** (`2.93×`) · `VQ-Xovr` **`5.45×`** (`4.43×`, `1.47 bits/val`).
- **Source**: HHMI Janelia OpenOrganelle jrc_hela-2 FIB-SEM s2 (AWS Open Data OME-Zarr) (CC BY 4.0 (HHMI Janelia OpenOrganelle)).

![janelia_fibsem_3d](images/samples/janelia_fibsem_3d.png)

Isotropic 3D focused-ion-beam scanning electron microscopy (`FIB-SEM`) volume (`128 × 128 × 128` `uint8` at nanometer voxel pitch) of intracellular organelles (`HHMI Janelia OpenOrganelle jrc_hela-2`). Fine lipid membranes and electron shot noise produce isotropic moderate correlation (`0.73–0.77`) across all three spatial axes.

#### `cells3d_confocal_4d`
- **Array**: `4D (60 × 2 × 128 × 128)` `[z, channel, y, x]`, `uint16` (3.93 MB), no `nodata`.
- **Uncertainty & Stratum**: Estimated per-band `sigma/` map (median `σ = 404.2`, stored array units per channel/band; `VQ-Xovr`: `±808.3` median) · Stratum: *Bioimaging, Volume EM, Cryo-EM & X-ray Light-Source Detectors (`5.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.41×`** (`1.42×`) · `±0.25σ` **`3.82×`** (`3.75×`) · `±0.50σ` **`4.93×`** (`4.78×`) · `±1.00σ` **`6.66×`** (`6.34×`) · `VQ-Xovr` **`9.06×`** (`8.22×`, `1.77 bits/val`).
- **Source**: Allen Institute for Cell Science cells3d (via scikit-image data repository) (CC0 / Allen Institute for Cell Science).

![cells3d_confocal_4d](images/samples/cells3d_confocal_4d.png)

Four-dimensional two-channel spinning-disk confocal fluorescence microscopy stack (`60` focal planes × `2` stain channels × `128 × 128` pixels, `uint16`) of dividing human cells. Channel 0 labels cell membranes and channel 1 labels cell nuclei: each 3D biological structure is spatially smooth (`0.94–0.95`), whereas the two mutually exclusive stains are negatively correlated (`-0.21`).

#### `exafel_diffraction_4d`
- **Array**: `4D (4 × 32 × 185 × 388)` `[event, panel, y, x]`, `uint16` (18.38 MB), no `nodata`.
- **Uncertainty & Stratum**: Native archive/calibration `sigma/` map (median `σ = 3.19`, detector ADU counts; `VQ-Xovr`: `±53.37` median) · Stratum: *Bioimaging, Volume EM, Cryo-EM & X-ray Light-Source Detectors (`5.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.15×`** (`2.19×`) · `±0.25σ` **`2.15×`** (`2.19×`) · `±0.50σ` **`2.30×`** (`2.19×`) · `±1.00σ` **`2.87×`** (`2.45×`) · `VQ-Xovr` **`7.96×`** (`5.94×`, `2.01 bits/val`).
- **Source**: SLAC LCLS CXI 32-Panel CSPAD X-Ray Free-Electron Laser Diffraction (`cxif5315`, SDRBench) (SDRBench Open Scientific Benchmark (SLAC LCLS / ANL)).

![exafel_diffraction_4d](images/samples/exafel_diffraction_4d.png)

Four-dimensional X-ray free-electron laser (`XFEL`) serial femtosecond crystallography detector frames (`4` X-ray pulses × `32` `CSPAD` silicon sensor tiles × `185 × 388` pixels, `uint16` `ADU`) from `SLAC LCLS CXI` (`SDRBench`), paired with per-pixel detector readout noise (`median σ = 3.19 ADU`) measured directly from the instrument's 10-pulse dark-pedestal calibration run. Smooth detector pedestals (`~1,540 ADU`) are punctuated by needle-sharp single-crystal Bragg diffraction peaks (`>16,000 ADU`).


---

## 5. Medical Imaging (2D–4D — 7 Arrays)

Clinical and research radiology datasets spanning 2D digital X-rays, 3D abdominal X-ray computed tomography (`CT` in calibrated Hounsfield units), 3D structural and 4D functional brain magnetic resonance imaging (`MRI`), and complex-valued scanner frequency-space (`k`-space) and phase volumes.

#### `silesia_xray_2d`
- **Array**: `2D (2230 × 1900)` `[y, x]`, `uint16` (8.47 MB), no `nodata`.
- **Uncertainty & Stratum**: Estimated noise (`σ = 8.525`, stored array units; `VQ-Xovr`: `±37.81`) · Stratum: *Medical Volumetric Radiology (3D CT, 3D/4D MRI, X-ray & k-Space) (`11.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.33×`** (`2.33×`) · `±0.25σ` **`3.56×`** (`3.49×`) · `±0.50σ` **`4.35×`** (`4.22×`) · `±1.00σ` **`5.60×`** (`5.36×`) · `VQ-Xovr` **`11.46×`** (`9.39×`, `1.40 bits/val`).
- **Source**: Silesia Compression Corpus `x-ray` 16-bit Medical X-Ray (S. Deorowicz) (Public Compression Benchmark Corpus (Silesia Corpus)).

![silesia_xray_2d](images/samples/silesia_xray_2d.png)

High-resolution 16-bit digital medical X-ray radiograph (`2,230 × 1,900` `uint16`) from the Silesia benchmark corpus. Continuous soft-tissue attenuation gradients and skeletal edges vary smoothly across the detector plane (`lag-1 correlation 1.00` on both axes) over an 11–12-bit intensity range overlaid with X-ray photon quantum mottle.

#### `medical_ct_abdo_3d`
- **Array**: `3D (256 × 178 × 255)` `[z, y, x]`, `int16` (23.24 MB), `nodata=-1024` (46.9% missing).
- **Uncertainty & Stratum**: Estimated noise (`σ = 4.704`, Hounsfield units (HU); `VQ-Xovr`: `±11.12`) · Stratum: *Medical Volumetric Radiology (3D CT, 3D/4D MRI, X-ray & k-Space) (`11.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`5.52×`** (`5.55×`) · `±0.25σ` **`7.09×`** (`3.94×`) · `±0.50σ` **`8.04×`** (`4.20×`) · `±1.00σ` **`9.35×`** (`4.53×`) · `VQ-Xovr` **`11.96×`** (`5.05×`, `1.34 bits/val`).
- **Source**: Clinical Abdominal X-Ray Computed Tomography (`CT_Abdo.nii.gz`, NiiVue / TCIA Open Data) (BSD-2-Clause / Open Clinical Demo (niivue-demo-images)).

![medical_ct_abdo_3d](images/samples/medical_ct_abdo_3d.png)

Three-dimensional clinical abdominal X-ray computed tomography (`CT`) volume (`256 × 178 × 255` `int16`) stored in calibrated physical Hounsfield units (`-1000 HU` = air, `0 HU` = water, `+40..+80 HU` = liver/muscle, `>+400 HU` = cortical bone and contrast). Circular scanner field-of-view masking marks `46.9%` of exterior corners as `nodata = -1024`, while `-1000 HU` lung and surrounding air plateaus test background separation (`LPCodecD` cuts compressed size at `±0.25σ` by `44.3%` over `LPCodec1`).

#### `mri_kspace_complex_3d`
- **Array**: `3D (8 × 320 × 256)` `[coil, kx, ky_line]`, `complex128` (10.49 MB), `nodata=NaN` (0.0% missing).
- **Uncertainty & Stratum**: Estimated noise (`σ = 4.345e-06`, per Re/Im k-space component; `VQ-Xovr`: `±1.33e-05`) · Stratum: *Medical Volumetric Radiology (3D CT, 3D/4D MRI, X-ray & k-Space) (`11.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.15×`** (`1.15×`) · `±0.25σ` **`15.97×`** (`15.86×`) · `±0.50σ` **`20.76×`** (`20.58×`) · `±1.00σ` **`28.12×`** (`27.59×`) · `VQ-Xovr` **`53.38×`** (`43.90×`, `1.20 bits/val`).
- **Source**: Zenodo 19086853 Multi-Coil Free-Breathing Breast MRI k-space (Isaieva et al., MRM 2023) (CC BY 4.0 (Zenodo)).

![mri_kspace_complex_3d](images/samples/mri_kspace_complex_3d.png)

Raw multi-coil magnetic resonance scanner measurements (`8` receiver coils × `320 × 256` spatial-frequency samples, `complex128`) from free-breathing breast `MRI` (`Zenodo 19086853`). Signal amplitude spans six orders of magnitude from the central `k = 0` peak to outer thermal-noise corners, while an off-center field of view multiplies adjacent samples by a ~`107°` phase rotation per step (`ρ(Re) = -0.17` vs. `|ρ_C| = 0.53`).

#### `openneuro_mri_t1w_3d`
- **Array**: `3D (128 × 160 × 160)` `[z, y, x]`, `int16` (6.55 MB), `nodata=0` (12.2% missing).
- **Uncertainty & Stratum**: Estimated noise (`σ = 9.343`, scanner magnitude intensity units; `VQ-Xovr`: `±22.24`) · Stratum: *Medical Volumetric Radiology (3D CT, 3D/4D MRI, X-ray & k-Space) (`11.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.93×`** (`2.97×`) · `±0.25σ` **`4.72×`** (`4.63×`) · `±0.50σ` **`5.86×`** (`5.63×`) · `±1.00σ` **`7.78×`** (`7.27×`) · `VQ-Xovr` **`11.22×`** (`9.84×`, `1.43 bits/val`).
- **Source**: OpenNeuro ds000001 sub-01 T1w Structural Brain MRI (AWS Open Data) (CC0 / PDDL (OpenNeuro)).

![openneuro_mri_t1w_3d](images/samples/openneuro_mri_t1w_3d.png)

Three-dimensional structural T1-weighted brain `MRI` scan (`128 × 160 × 160` `int16`, `OpenNeuro`), with `12.2%` zeroed background outside the head (`nodata = 0`). Gray matter, white matter, and cerebrospinal fluid vary smoothly in all three anatomical directions (`0.94–0.96`), while scanner zero-padding in frequency space smooths pixel-to-pixel coil noise.

#### `openneuro_mri_t2star_complex_3d`
- **Array**: `3D (28 × 256 × 256)` `[z, y, x]`, `complex64` (14.68 MB), `nodata=NaN` (0.0% missing) (6.0% exact `0`).
- **Uncertainty & Stratum**: Estimated noise (`σ = 11.18`, per Re/Im component; `VQ-Xovr`: `±98.7`) · Stratum: *Medical Volumetric Radiology (3D CT, 3D/4D MRI, X-ray & k-Space) (`11.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.31×`** (`1.31×`) · `±0.25σ` **`5.82×`** (`4.40×`) · `±0.50σ` **`7.01×`** (`5.01×`) · `±1.00σ` **`8.70×`** (`5.71×`) · `VQ-Xovr` **`19.28×`** (`8.45×`, `1.66 bits/val`).
- **Source**: OpenNeuro ds003990 sub-01 7T T2*w Complex Brain MRI (part-mag + part-phase, AWS Open Data) (CC0 (OpenNeuro)).

![openneuro_mri_t2star_complex_3d](images/samples/openneuro_mri_t2star_complex_3d.png)

High-field 7-Tesla 3D complex-valued brain `MRI` volume (`28 × 256 × 256` `complex64`, `OpenNeuro ds003990`) combining anatomical magnitude with magnetic-susceptibility phase (`6.0%` exact `0+0j` exterior air). Unlike raw `k`-space, image-domain real and imaginary parts are both spatially smooth (`0.98` in-plane, `0.82` through-plane) apart from localized `±π` phase wraps along veins and air-tissue sinuses.

#### `silesia_mr_3d`
- **Array**: `3D (19 × 512 × 512)` `[z, y, x]`, `uint16` (9.96 MB), no `nodata` (28.1% exact `0`).
- **Uncertainty & Stratum**: Estimated noise (`σ = 6.795`, scanner magnitude intensity units; `VQ-Xovr`: `±13.59`) · Stratum: *Medical Volumetric Radiology (3D CT, 3D/4D MRI, X-ray & k-Space) (`11.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`5.28×`** (`5.28×`) · `±0.25σ` **`7.47×`** (`5.11×`) · `±0.50σ` **`9.71×`** (`4.57×`) · `±1.00σ` **`11.88×`** (`3.50×`) · `VQ-Xovr` **`14.83×`** (`2.49×`, `1.08 bits/val`).
- **Source**: Silesia Compression Corpus `mr` DICOM 16-bit Cranial MRI (S. Deorowicz) (Public Compression Benchmark Corpus (Silesia Corpus)).

![silesia_mr_3d](images/samples/silesia_mr_3d.png)

Nineteen-slice 3D clinical head magnetic resonance volume (`19 × 512 × 512` `uint16`) from the Silesia corpus. Unmasked exterior air around the skull occupies `28.1%` exact `0` voxels plus low-level Rayleigh coil noise, making this a sensitive detector for open-loop dither chatter on zero-clamped backgrounds (`LPCodecD` `7.45×` vs. `LPCodec1` `5.11×` at `±0.25σ`).

#### `openneuro_fmri_bold_4d`
- **Array**: `4D (121 × 32 × 48 × 40)` `[time, z, y, x]`, `int16` (14.87 MB), `nodata=0` (2.5% missing).
- **Uncertainty & Stratum**: Estimated noise (`σ = 10.29`, NIfTI int16 intensity units; `VQ-Xovr`: `±20.58`) · Stratum: *Medical Volumetric Radiology (3D CT, 3D/4D MRI, X-ray & k-Space) (`11.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.89×`** (`2.89×`) · `±0.25σ` **`4.73×`** (`4.69×`) · `±0.50σ` **`6.44×`** (`6.34×`) · `±1.00σ` **`8.43×`** (`8.19×`) · `VQ-Xovr` **`10.44×`** (`9.69×`, `1.53 bits/val`).
- **Source**: OpenNeuro ds000105 sub-1 Functional BOLD Brain MRI (AWS Open Data) (CC0 / PDDL (OpenNeuro)).

![openneuro_fmri_bold_4d](images/samples/openneuro_fmri_bold_4d.png)

Four-dimensional resting-state functional brain `MRI` (`fMRI`) time series (`121` whole-brain volumes × `32 × 48 × 40` `int16` voxels, `2.5%` `nodata = 0`). Blood-oxygenation-level-dependent (`BOLD`) physiological fluctuations alter each voxel by less than `1–2%` around its static anatomical baseline, giving `1.00` correlation along time alongside `0.96–0.97` 3D spatial correlation.


---

## 6. Astrophysics & Solar Physics (1D–4D — 9 Arrays)

Observational astronomy arrays across gravitational-wave interferometry, exoplanet transit photometry, cosmic microwave background sky maps, fast radio burst dynamic spectra, optical galaxy redshift spectroscopy, infrared space-telescope imaging and spectral cubes, solar vector magnetograms, and radio-interferometer visibilities.

#### `ligo_gw150914_strain_1d`
- **Array**: `1D (524288)` `[time]`, `float64` (4.19 MB), no `nodata`.
- **Uncertainty & Stratum**: Estimated noise (`σ = 1.5e-22`, dimensionless strain h; `VQ-Xovr`: `±2.923e-20`) · Stratum: *Geophysics: Seismology, Fiber-Optic DAS, Altimetry/Cloud Radar & Ocean Acoustics (`2.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.22×`** (`1.22×`) · `±0.25σ` **`6.41×`** (`6.40×`) · `±0.50σ` **`7.13×`** (`7.11×`) · `±1.00σ` **`8.02×`** (`8.00×`) · `VQ-Xovr` **`54.03×`** (`40.72×`, `1.18 bits/val`).
- **Source**: LIGO/Virgo GWOSC GW150914 Hanford H1 16 kHz Strain (GWTC-1 v3) (CC BY 4.0 (Gravitational Wave Open Science Center)).

![ligo_gw150914_strain_1d](images/samples/ligo_gw150914_strain_1d.png)

Thirty-two seconds of `16,384 Hz` laser-interferometer dimensionless gravitational-wave strain (`524,288` `float64` samples) recorded by the `LIGO` Hanford detector around binary-black-hole merger `GW150914`. Large low-frequency ground-motion microseisms (`< 20 Hz`) give `0.996` sample-to-sample correlation while the astrophysical `50–400 Hz` sensitivity bucket sits four orders of magnitude lower in amplitude (`σ ≈ 1.5 × 10⁻²²`).

#### `tess_wasp18b_lc_1d`
- **Array**: `1D (20076)` `[cadence]`, `float32` (80 KB), `nodata=NaN` (9.0% missing).
- **Uncertainty & Stratum**: Native archive/calibration `sigma/` map (median `σ = 12.63`, e-/s; `VQ-Xovr`: `±25.68` median) · Stratum: *Optical/IR/Solar Space & Ground Survey Cubes, Sky Maps & Spectra (`3.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.18×`** (`2.18×`) · `±0.25σ` **`10.14×`** (`9.65×`) · `±0.50σ` **`13.72×`** (`12.59×`) · `±1.00σ` **`19.35×`** (`17.20×`) · `VQ-Xovr` **`30.22×`** (`22.54×`, `1.06 bits/val`).
- **Source**: NASA MAST TESS Sector 1 TIC 25155310 (WASP-18b) 2-min Light Curve (`stpubdata` AWS Open Data) (Public Domain (NASA / MIT / STScI MAST)).

![tess_wasp18b_lc_1d](images/samples/tess_wasp18b_lc_1d.png)

Twenty-eight-day, 2-minute-cadence space-photometry brightness series (`20,076` `float32` samples in electrons/s, `9.0%` `NaN` during spacecraft momentum dumps) of exoplanet host star `WASP-18` from NASA `TESS`, paired with mission pipeline photon-and-readout uncertainties (`PDCSAP_FLUX_ERR`, median `12.6 e⁻/s`). Periodic `~1%` brightness dips every `22.6 hours` trace transits of the close-in giant planet `WASP-18b`.

#### `wmap_cmb_healpix_1d`
- **Array**: `1D (1048576)` `[healpix_nested]`, `float32` (4.19 MB), `nodata=NaN` (0.0% missing).
- **Uncertainty & Stratum**: Native archive/calibration `sigma/` map (median `σ = 0.06066`, mK thermodynamic temperature; `VQ-Xovr`: `±0.1326` median) · Stratum: *Optical/IR/Solar Space & Ground Survey Cubes, Sky Maps & Spectra (`3.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.21×`** (`1.21×`) · `±0.25σ` **`8.66×`** (`8.49×`) · `±0.50σ` **`11.58×`** (`11.22×`) · `±1.00σ` **`16.47×`** (`15.70×`) · `VQ-Xovr` **`27.02×`** (`20.47×`, `1.18 bits/val`).
- **Source**: NASA LAMBDA WMAP DR5 9-Year W-Band (94 GHz) Sky Map (HEALPix r9 Nside=512 NESTED) (Public Domain (NASA GSFC LAMBDA)).

![wmap_cmb_healpix_1d](images/samples/wmap_cmb_healpix_1d.png)

Full-sky `94 GHz` cosmic microwave background temperature-anisotropy map (`1,048,576` `float32` pixels in millikelvin) from NASA's 9-year `WMAP` release, paired with per-pixel radiometer noise `σ_0 / √N_obs` and stored in 1D `HEALPix NESTED` (hierarchical Z-order quadtree) pixel numbering (`lag-1 correlation 0.69`), combining zero-crossing primordial fluctuations with bright Galactic plane and point-source peaks.

#### `chime_frb_waterfall_2d`
- **Array**: `2D (8192 × 96)` `[frequency, time]`, `float64` (6.29 MB), `nodata=NaN` (55.4% missing).
- **Uncertainty & Stratum**: Estimated noise (`σ = 7.699`, stored array units; `VQ-Xovr`: `±21.8`) · Stratum: *Radio Interferometry Visibilities & Dynamic Spectra (`9.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.62×`** (`2.61×`) · `±0.25σ` **`38.12×`** (`3.66×`) · `±0.50σ` **`50.69×`** (`3.75×`) · `±1.00σ` **`72.24×`** (`3.83×`) · `VQ-Xovr` **`147.73×`** (`3.91×`, `0.43 bits/val`).
- **Source**: CHIME/FRB Catalog 1 FRB20180911A Calibrated Dynamic Spectrum (CANFAR DOI 10.11570/21.0007) (CHIME/FRB Public Data Release (CANFAR Data Citation DOI 10.11570/21.0007)).

![chime_frb_waterfall_2d](images/samples/chime_frb_waterfall_2d.png)

Dispersion-corrected radio dynamic spectrum (`8,192` frequency channels across `400–800 MHz` × `96` millisecond time bins, `float64`) of extragalactic Fast Radio Burst `FRB20180911A` from `CHIME/FRB`. Human television and cellular interference excises `55.4%` of frequency rows as contiguous `NaN` stripes, while clean channels contain uncorrelated zero-mean radiometer noise (`ρ = 0.00`) plus the brief dispersed burst.

#### `desi_galaxy_spectra_2d`
- **Array**: `2D (750 × 2751)` `[target, wavelength]`, `float32` (8.25 MB), `nodata=NaN` (19.7% missing).
- **Uncertainty & Stratum**: Native archive/calibration `sigma/` map (median `σ = 0.5202`, 10^-17 erg / (s cm^2 Angstrom); `VQ-Xovr`: `±1.276` median) · Stratum: *Optical/IR/Solar Space & Ground Survey Cubes, Sky Maps & Spectra (`3.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.49×`** (`1.48×`) · `±0.25σ` **`10.46×`** (`8.44×`) · `±0.50σ` **`13.58×`** (`10.54×`) · `±1.00σ` **`19.00×`** (`13.84×`) · `VQ-Xovr` **`31.03×`** (`20.53×`, `1.03 bits/val`).
- **Source**: DESI Early Data Release SV3 Dark Tile 25909 Blue Coadd Spectra (`coadd-sv3-dark-25909.fits`) (CC BY 4.0 (DESI Collaboration / NOIRLab / NERSC)).

![desi_galaxy_spectra_2d](images/samples/desi_galaxy_spectra_2d.png)

Seven hundred fifty optical fiber spectra (`750` galaxies/quasars × `2,751` blue-arm wavelength bins spanning `3600–5800 Å`, `float32`) from the Dark Energy Spectroscopic Instrument (`DESI` Early Data Release), paired with per-wavelength inverse-variance noise `σ = 1/√B_IVAR` (`19.7%` masked `NaN` fibers). Adjacent fibers target unrelated galaxies (`target` correlation `0.01`), whereas each spectrum is continuous along wavelength (`0.64`) with sharp emission lines.

#### `jwst_smacs0723_nircam_3d`
- **Array**: `3D (3 × 512 × 512)` `[filter, y, x]`, `float32` (3.15 MB), `nodata=NaN` (0.0% missing).
- **Uncertainty & Stratum**: Native archive/calibration `sigma/` map (median `σ = 0.002277`, MJy/sr; `VQ-Xovr`: `±0.004555` median) · Stratum: *Optical/IR/Solar Space & Ground Survey Cubes, Sky Maps & Spectra (`3.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.61×`** (`1.61×`) · `±0.25σ` **`8.18×`** (`8.14×`) · `±0.50σ` **`10.34×`** (`10.28×`) · `±1.00σ` **`13.85×`** (`12.98×`) · `VQ-Xovr` **`17.76×`** (`16.17×`, `1.80 bits/val`).
- **Source**: STScI MAST JWST ERO jw02736 SMACS J0723.3-7327 NIRCam L3 (F277W/F356W/F444W, AWS Open Data) (Public Domain (NASA / ESA / CSA / STScI MAST)).

![jwst_smacs0723_nircam_3d](images/samples/jwst_smacs0723_nircam_3d.png)

Three-filter near-infrared image cube (`F277W, F356W, F444W`, `3 × 512 × 512` `float32` in `MJy/sr`) of gravitationally lensed galaxy cluster `SMACS J0723.3-7327` from the James Webb Space Telescope (`JWST`), paired with the pipeline's per-pixel detector+photon `ERR` cube. Over `85%` of pixels lie near a faint zodiacal-light sky floor (`σ ≈ 0.002 MJy/sr`), punctuated by foreground stars over `100,000×` brighter (`374 MJy/sr`).

#### `jwst_stephans_quintet_ifu_3d`
- **Array**: `3D (1050 × 43 × 47)` `[wavelength, y, x]`, `float32` (8.49 MB), `nodata=NaN` (44.8% missing).
- **Uncertainty & Stratum**: Native archive/calibration `sigma/` map (median `σ = 12.19`, MJy/sr; `VQ-Xovr`: `±24.38` median) · Stratum: *Optical/IR/Solar Space & Ground Survey Cubes, Sky Maps & Spectra (`3.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`2.20×`** (`2.19×`) · `±0.25σ` **`15.15×`** (`14.80×`) · `±0.50σ` **`19.50×`** (`18.81×`) · `±1.00σ` **`26.38×`** (`24.10×`) · `VQ-Xovr` **`35.17×`** (`30.05×`, `0.91 bits/val`).
- **Source**: STScI MAST JWST ERO jw02732 Stephan's Quintet MIRI MRS CH1-short IFU Cube (AWS Open Data) (Public Domain (NASA / ESA / CSA / STScI MAST)).

![jwst_stephans_quintet_ifu_3d](images/samples/jwst_stephans_quintet_ifu_3d.png)

Mid-infrared 3D integral-field spectroscopy cube (`1,050` wavelength channels × `43 × 47` sky spaxels, `float32` in `MJy/sr`) of the active galactic nucleus `NGC 7319` in Stephan's Quintet (`JWST MIRI MRS`), paired with its 3D `ERR` uncertainty cube. The rotated sky footprint leaves `44.8%` `NaN` border voxels, while valid spaxels combine `1.00` spectral continuity, bright shock-excited emission lines, and zero-crossing halo noise.

#### `alma_antennae_vis_4d`
- **Array**: `4D (70 × 86 × 96 × 2)` `[time, baseline, frequency, polarization]`, `complex64` (9.25 MB), `nodata=NaN` (34.9% missing).
- **Uncertainty & Stratum**: Estimated noise (`σ = 0.2631`, Jy per Re/Im visibility component; `VQ-Xovr`: `±0.6935`) · Stratum: *Radio Interferometry Visibilities & Dynamic Spectra (`9.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.84×`** (`1.83×`) · `±0.25σ` **`12.63×`** (`12.56×`) · `±0.50σ` **`16.51×`** (`16.33×`) · `±1.00σ` **`22.98×`** (`22.34×`) · `VQ-Xovr` **`39.62×`** (`32.73×`, `0.81 bits/val`).
- **Source**: NRAO XRADIO MeasurementSet v4 ALMA Band 7 Antennae Galaxies CO(3-2) Visibilities (ps.zarr) (ALMA / NRAO Public Test Archive (XRADIO MSv4)).

![alma_antennae_vis_4d](images/samples/alma_antennae_vis_4d.png)

Four-dimensional millimeter-wave radio-interferometer visibility tensor (`70` time integrations × `86` antenna-pair baselines × `96` spectral channels across the `CO(3–2)` molecular line × `2` polarizations, `complex64`) of colliding galaxies `NGC 4038/4039` from `ALMA` (`NRAO XRADIO MeasurementSet v4`, `34.9%` `NaN`-flagged baselines). Visibility magnitudes correlate strongly (`0.80`) while interferometer phases rotate across baselines and frequency.

#### `sdo_hmi_bvec_4d`
- **Array**: `4D (15 × 3 × 256 × 256)` `[time, component, y, x]`, `float32` (11.80 MB), `nodata=0.0` (14.3% missing).
- **Uncertainty & Stratum**: Estimated per-band `sigma/` map (median `σ = 55.03`, stored array units per channel/band; `VQ-Xovr`: `±110.1` median) · Stratum: *Optical/IR/Solar Space & Ground Survey Cubes, Sky Maps & Spectra (`3.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.40×`** (`1.39×`) · `±0.25σ` **`10.08×`** (`6.22×`) · `±0.50σ` **`13.42×`** (`7.40×`) · `±1.00σ` **`19.60×`** (`9.02×`) · `VQ-Xovr` **`30.29×`** (`11.27×`, `1.06 bits/val`).
- **Source**: NASA HelioCloud SDOML v2 SDO/HMI Photospheric Vector Magnetogram (2014 Solar Max, AWS Open Data) (CC BY 4.0 / NASA SDO & FDL SDOML v2).

![sdo_hmi_bvec_4d](images/samples/sdo_hmi_bvec_4d.png)

Three-hour (`15` twelve-minute frames × `3` vector field components `[Bx, By, Bz]` × `256 × 256` pixels, `float32` in Gauss) solar photospheric vector magnetogram from NASA's Solar Dynamics Observatory (`SDO/HMI`), straddling an active sunspot group (`±2,300 G`) and `14.3%` circular off-limb space (`nodata = 0.0`). Fine quiet-Sun magnetic granulation crosses zero every few pixels (`spatial correlation 0.22`), with distinct noise floors between line-of-sight and transverse field components.


---

## 7. Geophysics & Ocean Acoustics (1D–2D — 2 Arrays)

Continuous solid-Earth and deep-ocean wavefield recordings: a 256 kHz cabled-observatory seafloor hydrophone stream and a 384-channel vertical borehole fiber-optic Distributed Acoustic Sensing (`DAS`) seismic strain-rate array.

#### `mbari_hydrophone_1d`
- **Array**: `1D (2097152)` `[sample]`, `int32` (8.39 MB), no `nodata`.
- **Uncertainty & Stratum**: Estimated noise (`σ = 60.5`, stored array units; `VQ-Xovr`: `±195.7`) · Stratum: *Geophysics: Seismology, Fiber-Optic DAS, Altimetry/Cloud Radar & Ocean Acoustics (`2.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`3.51×`** (`3.51×`) · `±0.25σ` **`7.64×`** (`7.61×`) · `±0.50σ` **`9.72×`** (`9.67×`) · `±1.00σ` **`13.03×`** (`12.73×`) · `VQ-Xovr` **`23.41×`** (`19.35×`, `1.37 bits/val`).
- **Source**: MBARI MARS Deep-Ocean Cabled Observatory 256 kHz Passive Acoustic Hydrophone (AWS Open Data) (CC BY 4.0 (Monterey Bay Aquarium Research Institute)).

![mbari_hydrophone_1d](images/samples/mbari_hydrophone_1d.png)

Eight-second (`2,097,152`-sample) continuous `256 kHz` deep-sea passive acoustic pressure waveform recorded at `891 m` depth on Monterey Canyon's cabled `MARS` observatory (`MBARI`, exact signed 24-bit `PCM` samples stored in `int32`). Combines a static sensor DC offset (`-30,675` counts), smooth low-frequency ocean microseisms and shipping (`lag-1 correlation 0.99`), and broadband ultrasonic ambient acoustic noise up to `128 kHz`.

#### `porotomo_das_2d`
- **Array**: `2D (4096 × 384)` `[time, channel]`, `float32` (6.29 MB), no `nodata`.
- **Uncertainty & Stratum**: Estimated noise (`σ = 0.0003782`, stored array units; `VQ-Xovr`: `±0.002675`) · Stratum: *Geophysics: Seismology, Fiber-Optic DAS, Altimetry/Cloud Radar & Ocean Acoustics (`2.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.31×`** (`1.31×`) · `±0.25σ` **`6.65×`** (`6.58×`) · `±0.50σ` **`8.24×`** (`8.08×`) · `±1.00σ` **`10.40×`** (`9.93×`) · `VQ-Xovr` **`19.70×`** (`17.55×`, `1.62 bits/val`).
- **Source**: DOE OEDI PoroTomo Natural Laboratory Borehole Fiber-Optic DAS (`iDAS025`, Brady Hot Springs NV) (CC BY 4.0 / US DOE Open Energy Data Initiative (AWS Open Data)).

![porotomo_das_2d](images/samples/porotomo_das_2d.png)

Four-second (`4,096` millisecond samples × `384` depth channels at `~1 m` spacing, `float32`) vertical borehole fiber-optic Distributed Acoustic Sensing (`DAS`) strain-rate recording from the `DOE PoroTomo` geothermal laboratory at Brady Hot Springs, Nevada. Laser interferometry along an optical fiber turns the cable into a dense seismic array where propagating seismic wavefronts correlate strongly across adjacent depth channels (`0.97`) and time (`0.84`).


---

## 8. HPC Direct Numerical Simulations (3D — 2 Arrays)

Three-dimensional partial-differential-equation simulation cubes from the Department of Energy `SDRBench` benchmark suite, covering five-decade cosmological baryon hydrodynamics (`float32`) and double-precision Rayleigh–Taylor turbulent fluid mixing (`float64`).

#### `miranda_density_3d`
- **Array**: `3D (12 × 384 × 384)` `[z, y, x]`, `float64` (14.16 MB), no `nodata`.
- **Uncertainty & Stratum**: Estimated noise (`σ = 6.779e-05`, dimensionless fluid density; `VQ-Xovr`: `±0.007222`) · Stratum: *HPC Direct Numerical Simulations (Turbulence, Cosmology Hydro & CFD) (`7.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.46×`** (`1.46×`) · `±0.25σ` **`12.29×`** (`11.62×`) · `±0.50σ` **`13.26×`** (`12.41×`) · `±1.00σ` **`14.44×`** (`13.37×`) · `VQ-Xovr` **`27.93×`** (`25.81×`, `2.29 bits/val`).
- **Source**: DOE SDRBench LLNL Miranda Rayleigh-Taylor Instability DNS (`density`, float64) (SDRBench Open Scientific Benchmark (LLNL / ANL)).

![miranda_density_3d](images/samples/miranda_density_3d.png)

Three-dimensional double-precision (`float64`) fluid density slab (`12 × 384 × 384`) across the active turbulent mixing layer of a Rayleigh–Taylor hydrodynamic instability simulated with Lawrence Livermore National Laboratory's `Miranda` code (`DOE SDRBench`). Buoyant mushroom plumes and Kelvin–Helmholtz vortices between light (`ρ = 1.0`) and heavy (`ρ = 3.0`) fluids produce ultra-smooth high-order PDE solutions (`lag-1 correlation 0.99–1.00` on all three axes).

#### `nyx_baryon_density_3d`
- **Array**: `3D (8 × 512 × 512)` `[z, y, x]`, `float32` (8.39 MB), no `nodata`.
- **Uncertainty & Stratum**: Estimated multiplicative relative error (`σ_rel = 0.24%`; `VQ-Xovr`: `±11.8%`) · Stratum: *HPC Direct Numerical Simulations (Turbulence, Cosmology Hydro & CFD) (`7.0%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.57×`** (`1.57×`) · `±0.25σ` **`4.36×`** (`4.37×`) · `±0.50σ` **`5.04×`** (`5.06×`) · `±1.00σ` **`5.95×`** (`5.98×`) · `VQ-Xovr` **`21.42×`** (`21.39×`, `1.49 bits/val`).
- **Source**: DOE SDRBench LBNL NYX Cosmological Hydrodynamics (`baryon_density`, 512^3 AMR) (SDRBench Open Scientific Benchmark (LBNL / ANL)).

![nyx_baryon_density_3d](images/samples/nyx_baryon_density_3d.png)

Three-dimensional cosmological hydrodynamics slab (`8 × 512 × 512` `float32`) of dimensionless baryon overdensity `ρ_b / ρ̄_b` from Lawrence Berkeley National Laboratory's `NYX` adaptive-mesh code (`DOE SDRBench`). Strictly positive densities span five orders of magnitude from smooth underdense cosmic voids (`0.14`) across intersecting filament sheets up to collapsed galaxy-cluster halo cores (`14,130`), testing proportional relative-error bounds.


---

## 9. Tabular Sensor Telemetry (1D — 4 Arrays)

Long one-dimensional sensor-log columns (`823,743` rows each) recording event and message-broker nanosecond timestamps alongside integer particulate-matter air-quality counts.

#### `pco_airq_kafkats_1d`
- **Array**: `1D (823743)` `[row]`, `int64` (6.59 MB), no `nodata`.
- **Uncertainty & Stratum**: Exact discrete / nominal categories (`σ = 0`, strictly lossless across all tiers) · Stratum: *Environmental Station & Sensor Telemetry Columns (`0.5%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`7.49×`** (`2.25×`) · `±0.25σ` **`7.49×`** (`2.25×`) · `±0.50σ` **`7.49×`** (`2.25×`) · `±1.00σ` **`7.49×`** (`2.25×`) · `VQ-Xovr` **`7.49×`** (`2.25×`, `8.55 bits/val`).
- **Source**: Devin R. Smith / PCodec Air Quality Parquet `KafkaTimestamp` (Public Benchmark Dataset (pcodec/pcodec, arXiv:2502.06112)).

![pco_airq_kafkats_1d](images/samples/pco_airq_kafkats_1d.png)

Message-broker ingestion timestamps (`823,743` `int64` nanosecond values) from a long-running particulate-matter air-quality stream (`PCodec` benchmark). Every timestamp is an exact integer multiple of `1,000,000 ns` (`1 ms` clock resolution), and network batching clusters inter-event steps around `~0, 1, 2, or 3` sensor intervals — directly exercising `LPCodecD`'s binary greatest-common-divisor (`IntMult`) scaling (`7.49×` vs. `LPCodec1` `2.25×`).

#### `pco_airq_p03_1d`
- **Array**: `1D (823743)` `[row]`, `int16` (1.65 MB), no `nodata`.
- **Uncertainty & Stratum**: Estimated noise (`σ = 11.93`, stored array units; `VQ-Xovr`: `±33.36`) · Stratum: *Environmental Station & Sensor Telemetry Columns (`0.5%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`3.02×`** (`2.33×`) · `±0.25σ` **`3.50×`** (`3.48×`) · `±0.50σ` **`4.59×`** (`4.55×`) · `±1.00σ` **`6.26×`** (`6.12×`) · `VQ-Xovr` **`10.46×`** (`9.18×`, `1.53 bits/val`).
- **Source**: Devin R. Smith / PCodec Air Quality Parquet `p_0_3` (Public Benchmark Dataset (pcodec/pcodec, arXiv:2502.06112)).

![pco_airq_p03_1d](images/samples/pco_airq_p03_1d.png)

Raw `0.3 µm` optical particle counter column (`823,743` `int16` rows) from the same air-quality sensor table. Sensor firmware reports values strictly as exact integer multiples of `3` (`0, 3, 6, 9, ...`), testing automatic integer stride detection alongside slow atmospheric aerosol trends (`lag-1 correlation 1.00`).

#### `pco_airq_pm25_1d`
- **Array**: `1D (823743)` `[row]`, `int16` (1.65 MB), no `nodata` (12.0% exact `0`).
- **Uncertainty & Stratum**: Estimated noise (`σ = 0.3315`, stored array units; `VQ-Xovr`: `±1.309`) · Stratum: *Environmental Station & Sensor Telemetry Columns (`0.5%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`11.46×`** (`11.25×`) · `±0.25σ` **`11.46×`** (`11.25×`) · `±0.50σ` **`11.46×`** (`11.25×`) · `±1.00σ` **`11.46×`** (`11.25×`) · `VQ-Xovr` **`23.18×`** (`12.07×`, `0.69 bits/val`).
- **Source**: Devin R. Smith / PCodec Air Quality Parquet `pm_2_5` (Public Benchmark Dataset (pcodec/pcodec, arXiv:2502.06112)).

![pco_airq_pm25_1d](images/samples/pco_airq_pm25_1d.png)

Derived fine particulate matter concentration (`PM2.5` in integer `µg/m³`, `823,743` `int16` rows, `12.0%` exact `0` clean-air readings) from the same sensor log. Slowly varying pollution episodes produce long integer staircase runs of identical or `±1` adjacent readings (`11.46×` lossless compression).

#### `pco_airq_timestamp_1d`
- **Array**: `1D (823743)` `[row]`, `int64` (6.59 MB), no `nodata`.
- **Uncertainty & Stratum**: Exact discrete / nominal categories (`σ = 0`, strictly lossless across all tiers) · Stratum: *Environmental Station & Sensor Telemetry Columns (`0.5%` global share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`3.39×`** (`2.22×`) · `±0.25σ` **`3.39×`** (`2.22×`) · `±0.50σ` **`3.39×`** (`2.22×`) · `±1.00σ` **`3.39×`** (`2.22×`) · `VQ-Xovr` **`3.39×`** (`2.22×`, `18.86 bits/val`).
- **Source**: Devin R. Smith / PCodec Air Quality Parquet `timestamp` (Public Benchmark Dataset (pcodec/pcodec, arXiv:2502.06112)).

![pco_airq_timestamp_1d](images/samples/pco_airq_timestamp_1d.png)

Device-side event clock column (`823,743` `int64` nanosecond values) paired with `pco_airq_kafkats_1d`. All timestamps are exact multiples of `1,000 ns` (`1 µs` resolution) advancing at a steady `~2.3 s` sensor cadence punctuated by occasional multi-minute power/telemetry gaps (`LPCodecD` `3.39×` vs. `LPCodec1` `2.22×`).


---

## 10. Reference Digital Audio (1D–2D — 2 Arrays)

Mono (`1D`) and two-channel stereo (`2D`) 48 kHz 16-bit digital soundtrack waveforms included as general waveform-compression reference benchmarks (assigned `0%` weight in scientific global-volume aggregates).

#### `xiph_ed_audio_mono_1d`
- **Array**: `1D (2880000)` `[sample]`, `int16` (5.76 MB), no `nodata`.
- **Uncertainty & Stratum**: Estimated noise (`σ = 10.21`, stored array units; `VQ-Xovr`: `±222.4`) · Stratum: *Non-scientific reference (`0%` scientific share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.74×`** (`1.74×`) · `±0.25σ` **`2.32×`** (`2.30×`) · `±0.50σ` **`2.76×`** (`2.73×`) · `±1.00σ` **`3.26×`** (`3.20×`) · `VQ-Xovr` **`8.83×`** (`7.88×`, `1.81 bits/val`).
- **Source**: Xiph.org Elephants Dream 48 kHz 16-bit Left-Channel Mono PCM (`t = 120s..180s`) (CC BY 2.5 (Blender Foundation / Xiph.org Test Media)).

![xiph_ed_audio_mono_1d](images/samples/xiph_ed_audio_mono_1d.png)

Sixty-second (`2,880,000`-sample) `48 kHz` 16-bit signed integer mono audio excerpt (`t = 120..180 s`) from the *Elephants Dream* open-movie soundtrack (`Xiph.org`). Combines quiet dialogue/ambient passages, tonal harmonic oscillations (`lag-1 correlation 0.98`), and percussive broadband transients.

#### `xiph_ed_audio_stereo_2d`
- **Array**: `2D (2880000 × 2)` `[sample, channel]`, `int16` (11.52 MB), no `nodata`.
- **Uncertainty & Stratum**: Estimated noise (`σ = 10.41`, 16-bit PCM amplitude units; `VQ-Xovr`: `±222.4`) · Stratum: *Non-scientific reference (`0%` scientific share)*.
- **Phase-1A Compression (`LPCodecD` vs. `LPCodec1`)**: Lossless **`1.82×`** (`1.82×`) · `±0.25σ` **`2.46×`** (`2.44×`) · `±0.50σ` **`2.95×`** (`2.91×`) · `±1.00σ` **`3.51×`** (`3.43×`) · `VQ-Xovr` **`9.30×`** (`8.11×`, `1.72 bits/val`).
- **Source**: Xiph.org Elephants Dream 48 kHz 16-bit Stereo PCM (`t = 120s..180s`) (CC BY 2.5 (Blender Foundation / Xiph.org Test Media)).

![xiph_ed_audio_stereo_2d](images/samples/xiph_ed_audio_stereo_2d.png)

Two-channel stereo (`2,880,000 × 2` `[sample, channel]`, `int16`) version of the same 60-second `48 kHz` soundtrack excerpt. Strong temporal smoothness along `sample` (`0.98`) pairs with moderate left-right inter-channel correlation (`0.46`) from wide stereo panning and reverberation.

---

## 11. Standard-Error Calibration, Matryoshka Prefix Weighting & `VQ-Xovr` Protocol

1. **Native & estimated measurement standard error (`±0.25σ`, `±0.50σ`, `±1.00σ`):** Every physical sensor has a one-standard-deviation random uncertainty $\sigma_i > 0$. Under subtractively dithered rounding with maximum error $|\hat{x}_i - x_i| \le c\,\sigma_i$ (step $\Delta_i = 2c\,\sigma_i$), compression error is independent and uniform on $[-c\,\sigma_i, +c\,\sigma_i)$ with variance $(c\,\sigma_i)^2 / 3$, raising total root-mean-square uncertainty from $\sigma_i$ to $\sigma_i\sqrt{1 + c^2/3}$ (`+1.04%` at `c = 0.25`, `+4.08%` at `c = 0.50`, `+15.47%` at `c = 1.00`). Eighteen datasets provide official archive or detector dark-run standard-error maps (`sigma/<name>_sigma.npy`), while forty-five noisy datasets lacking archive error bars are calibrated via outlier-resistant quiet-patch difference or background estimators in [scripts/noise_estimation.py](../scripts/noise_estimation.py).
2. **Nested-prefix (*Matryoshka*) channel weighting (`tessera_v2_matryoshka_4d`, `tessera_v2_matryoshka_int8_4d`):** When a 128-channel feature vector is queried across nested leading prefixes $K \in \{4, 16, 32, 64, 128\}$, early channels appear in every shortened query whereas outer channels (`64..127`) appear only in full 128-channel reads. Minimizing total compressed bits subject to equal-weight relative squared prefix error $\frac{1}{5}\sum_K E_K^{-1}\sum_{b < K} \Delta_b^2 / 12$ ($E_K = \mathbb{E}[\|\mathbf{x}_{0:K}\|_2^2]$) yields coordinate importance $\mu_b = \frac{1}{5}\sum_{K > b} E_K^{-1}$ and RMS-normalized weights $m_b = \mu_b^{-1/2} / \sqrt{\frac{1}{128}\sum_j \mu_j^{-1}} = (0.292, 0.443, 0.547, 0.725, 1.273)$ across shells `[0:4], [4:16], [16:32], [32:64], [64:128]` — keeping overall 128-D RMS noise unchanged while tightening `K=4` and `K=16` bounds by `3.4×` and `2.3×`.
3. **Approximate Vector Quantization cross-over threshold (`VQ-Xovr`):** Dictionary-based *vector quantization* (`VQ`, which replaces groups of 16–128 values with the nearest pattern in a pre-learned codebook) begins to compete in compressed size once neighbor-prediction jumps $\sigma_{\text{innov}}$ drop to roughly one-third of the rounding step ($e_{\text{VQ},i} = \max(2.0\,\sigma_i,\; 1.5\,\sigma_{\text{innov}}\cdot\sigma_i / \sigma_{\text{med}})$), where theoretical dither-conditioned entropy falls to `~0.7–1.1 bits/value` (Zamir & Feder, *IEEE Trans. Inf. Theory* 1992). Unordered categorical maps (`esa_worldcover_2d`, `hls_s30_fmask_3d`) and exact server clocks (`pco_airq_*timestamp*`) remain strictly lossless (`0.0`).

---

## 12. Stratified Global Scientific Array Volume Weighting (`GLOBAL-VOL`)

Because local sample crops vary in file size for convenience (from `80 KB` light curves to `45 MB` hyperspectral cubes), [scripts/volume_weights.py](../scripts/volume_weights.py) partitions worldwide scientific regular-array storage into **12 mutually exclusive modality strata** with published archive shares $W_s$ ($\sum_{s=1}^{12} W_s = 1.00$), split equally across each stratum's $n_s$ corpus datasets ($w_i = W_{s(i)} / n_{s(i)}$) over size-normalized compression fractions $c_i = \text{comp}_i / \text{raw}_i$ (`GLOBAL-VOL (storage)` $= (\sum_i w_i c_i)^{-1}$, `GLOBAL-VOL (geomean)` $= \exp(\sum_i w_i \ln c_i^{-1})$):

| # | Scientific Modality Stratum | Share $W_s$ | Published Global Archive & Ingest Evidence |
| :---: | :--- | :---: | :--- |
| **1** | **Weather NWP, Climate Reanalysis & Ocean Grids** | **`28.0%`** | >500 PB primary (ECMWF MARS >450 PB primary / 700 PB w/ backup, +175 PB/yr; CMIP6 ~21 PB; NOAA NODD GFS/GEFS/HRRR >7 PiB; ERA5 ~5 PB) |
| **2** | **Spaceborne & Airborne SAR (SLC, RTC & Ice Velocity)** | **`16.0%`** | ~90-120+ PB (NASA EOSDIS 127.7 PB FY24 -> 400 PB by 2030 led by ASF SAR + NISAR +29.2 PB/yr; CDSE Sentinel-1 32.8 PB) |
| **3** | **Multispectral Optical & Geostationary Earth Imagers** | **`15.0%`** | ~80-100 PB (CDSE Sentinel-2 42.9 PB +13.5 PB/yr, Sentinel-3 4.6 PB; USGS Landsat >13.8 PB +1.1 PB/yr; NOAA GOES >4.7 PiB) |
| **4** | **Medical Volumetric Radiology (3D CT, 3D/4D MRI, X-ray & k-Space)** | **`11.0%`** | Multi-PB research biobanks / hundreds of PB clinical research PACS (UK Biobank >30 PB across 100k imaging subjects; NIH IDC/TCIA 100 TB; NAKO; OpenNeuro; fastMRI) |
| **5** | **Radio Interferometry Visibilities & Dynamic Spectra** | **`9.0%`** | ~110+ PB today, >700 PB/yr projected w/ SKA (LOFAR LTA ~60 PB; MWA 43 PB; ASKAP ~5 PB/yr science-ready; NRAO ALMA/VLA 2.5 PB) |
| **6** | **HPC Direct Numerical Simulations (Turbulence, Cosmology Hydro & CFD)** | **`7.0%`** | ~15-50+ PB open snapshots (JHTDB >1 PB; FLAMINGO >2.3 PB; AbacusSummit 2 PB; IllustrisTNG 1.1 PB; DOE ECP/SDRBench NYX, Miranda, XGC) |
| **7** | **Bioimaging, Volume EM, Cryo-EM & X-ray Light-Source Detectors** | **`5.0%`** | ~25-35+ PB open research (EMPIAR 11.3 PB +2.1 PB/yr; Brain Image Library 6+ PB; MICrONS 2 PB; H01 1.4 PB; IDR 416 TB; SLAC LCLS XFEL & synchrotron micro-CT) |
| **8** | **Hyperspectral Imaging & Atmospheric Infrared/UV Sounders** | **`3.0%`** | ~5-15 PB (Sentinel-5P TROPOMI 1.76 PB; NOAA JPSS CrIS & EUMETSAT IASI; NASA EMIT / PACE / AVIRIS; EnMAP) |
| **9** | **Optical/IR/Solar Space & Ground Survey Cubes, Sky Maps & Spectra** | **`3.0%`** | ~20-80 PB (Vera Rubin LSST 60 PB 10-yr raw; NASA SDO/HMI ~10+ PB; STScI MAST >4 PB; DESI DR1 270 TB; SDSS ~850 TB; Simons Obs ~2 PB) |
| **10** | **Geophysics: Seismology, Fiber-Optic DAS, Altimetry/Cloud Radar & Ocean Acoustics** | **`2.0%`** | ~5-15+ PB (EarthScope/IRIS ~1-2 PB; Fiber-Optic DAS ~1.7 TB/day/cable, PubDAS 90 TB; NOAA NEXRAD 1.1 PB compressed / ~10 PB raw; MBARI/NOAA ocean acoustics >0.5 PB; GWOSC) |
| **11** | **Planetary Geospatial Foundation-Model Embeddings** | **`0.5%`** | ~0.5-2 PB emerging (Google AlphaEarth >1.4T 10m vectors ~90 TB/yr logical; TESSERA v1/v2 2017-2025 global 10m Zarr/NPY) |
| **12** | **Environmental Station & Sensor Telemetry Columns** | **`0.5%`** | ~0.5-1 PB scientific station/flux/air-quality telemetry tables (AmeriFlux, ICOS, NEON, WMO, OpenAQ) |

---

## 13. Upstream Provenance & License Attributions

No dataset binaries are committed to git; [scripts/download_samples.py](../scripts/download_samples.py) fetches slices directly from public open-data archives into `./tmp/sample_data/` and records `source_name`, `source_url`, and `license_or_origin` per array in `manifest.json`:

- **Copernicus Sentinel, ESA WorldCover, International Argo & ECMWF / ARCO-ERA5 / WeatherBench 2 (`sentinel1_rtc_4d`, `sentinel2_l2a_4d`, `hls_s30_*`, `tropomi_co_*`, `era5_*_3d`, `wb2_ifs_ens_5d`, `esa_worldcover_2d`, `argo_socean_*_2d`):** Modified Copernicus Sentinel and C3S ERA5 data processed by ESA, NASA/USGS HLS, KNMI, and Google ARCO-ERA5; © ESA WorldCover 2021 (**CC BY 4.0**); International Argo Program / CSIRO float `5905023` (**CC BY 4.0**); WeatherBench 2 (Rasp et al., 2024, **CC BY 4.0**).
- **NOAA / NASA Earth, Cryosphere & Space Science (`jason3_*`, `goes18_abi_*`, `noaa_ssh_sla_3d`, `noaa_oisst_3d`, `itslive_glacier_vel_3d`, `cris_fs_*`, `aviris_cuprite_3d`, `hsi_*_3d`, `tess_wasp18b_lc_1d`, `wmap_cmb_healpix_1d`, `jwst_*_3d`):** U.S. Government public-domain archives courtesy of NOAA NESDIS/NCEI/CoastWatch, CNES/EUMETSAT, NASA JPL AVIRIS & MEaSUREs `ITS_LIVE v2`, NASA GSFC LAMBDA, and NASA/MIT/ESA/CSA/STScI MAST, plus ROSIS-03 Pavia University courtesy Prof. Paolo Gamba.
- **ACTRIS / FMI Cloudnet & WCRP CMIP6 (`cloudnet_*_2d`, `cmip6_ocean_*_4d`):** Finnish Meteorological Institute / ACTRIS Cloudnet (Hyytiälä, **CC BY 4.0**) and NASA GISS (`GISS-E2-1-G`, **CC BY 4.0**).
- **GeoTessera (`tessera_embeddings_4d`, `tessera_scales_3d`, `tessera_v2_matryoshka_*_4d`):** University of Cambridge / Source Cooperative (`ucam-eo/geotessera`, **CC BY 4.0** / **CC0 1.0**).
- **Microscopy, Cryo-EM & Light-Source Detectors (`janelia_fibsem_3d`, `cells3d_confocal_4d`, `emdb_cryoem_map_3d`, `exafel_diffraction_4d`):** HHMI Janelia OpenOrganelle (**CC BY 4.0**), Allen Institute for Cell Science (**CC0**), EMDB / wwPDB `EMD-17000` (**CC0 1.0**), and SLAC `LCLS` CXI `cxif5315` via `SDRBench`.
- **Medical Imaging (`medical_ct_abdo_3d`, `openneuro_*`, `mri_kspace_complex_3d`, `silesia_*`):** NiiVue clinical CT open demo (**BSD-2-Clause**), OpenNeuro (**CC0 1.0**), Zenodo `19086853` breast MRI k-space (Isaieva et al., 2023, **CC BY 4.0**), and Silesia Corpus (`mr`, `x-ray`, S. Deorowicz).
- **Geophysics, Ocean Acoustics & HPC Simulations (`porotomo_das_2d`, `mbari_hydrophone_1d`, `nyx_baryon_density_3d`, `miranda_density_3d`):** US DOE OEDI PoroTomo Natural Laboratory (**CC BY 4.0**), Monterey Bay Aquarium Research Institute `MBARI` Pacific Sound (**CC BY 4.0**), and LBNL `NYX` / LLNL `Miranda` via Argonne `SDRBench` (Zhao et al., 2020).
- **SAR, Astrophysics, Tabular & Audio (`umbra_sar_slc_2d`, `ligo_gw150914_strain_1d`, `chime_frb_waterfall_2d`, `desi_galaxy_spectra_2d`, `sdo_hmi_bvec_4d`, `alma_antennae_vis_4d`, `pco_airq_*_1d`, `xiph_ed_audio_*`):** © Umbra Lab Inc. (**CC BY 4.0**); GWOSC LIGO/Virgo (**CC BY 4.0**); CHIME/FRB Catalog 1; DESI EDR (**CC BY 4.0**); NASA `SDOML v2` (**CC BY 4.0**); ALMA/NRAO `XRADIO`; PCodec air-quality benchmark (D. R. Smith / M. Loncaric); and *Elephants Dream* © Blender Foundation / Xiph.org (**CC BY 2.5**).
