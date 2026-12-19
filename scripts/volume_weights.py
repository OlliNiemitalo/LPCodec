#!/usr/bin/env python3
"""Stratified global scientific N-D array volume weighting for the LPCodec corpus.

Because no benchmark corpus can literally include every dataset on Earth—and because
local sample crops vary arbitrarily in file size (from 80 KB light curves to 45 MB
hyperspectral scenes)—we partition worldwide scientific gridded/waveform numerical array
storage into 12 mutually exclusive, collectively exhaustive modality strata grounded in
published agency and repository holdings (NASA EOSDIS, ESA Copernicus CDSE, ECMWF MARS,
CMIP6, NOAA NODD/NCEI, UK Biobank, NIH IDC, LOFAR/MWA/NRAO/SKA, DOE SDRBench/JHTDB,
EMBL-EBI EMPIAR/BIA, STScI MAST/Rubin/DESI/SDO, and EarthScope/PubDAS/MBARI).

Each stratum `s` carries an estimated global scientific array volume share `W_s`
(`sum_s W_s == 1.0`), split equally across the `n_s` corpus datasets representing that
stratum (`w_i = W_s / n_s`, applied to size-normalized compression ratios `comp_i / raw_i`
so arbitrary local crop sizes cancel out). Non-scientific reference files (`xiph_audio`
film soundtrack) carry `W_0 = 0.0` in scientific global-volume aggregates.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

VOLUME_STRATA: List[Dict[str, Any]] = [
    {
        "id": "nwp_climate_ocean_grids",
        "label": "Weather NWP, Climate Reanalysis & Ocean Grids",
        "global_share": 0.280,
        "approx_global_pb_note": ">500 PB primary (ECMWF MARS >450 PB primary / 700 PB w/ backup, +175 PB/yr; CMIP6 ~21 PB; NOAA NODD GFS/GEFS/HRRR >7 PiB; ERA5 ~5 PB)",
        "citations": [
            "ECMWF MARS Focus 2026 (>450 PB primary, +480 TB/day)",
            "Cimadevilla et al., GMD 18, 2461 (2025) (CMIP6 ~21 PB)",
            "Willett et al., Sci. Adv. 9, eadh0032 (2023) (NOAA NODD)",
        ],
    },
    {
        "id": "sar_backscatter_slc",
        "label": "Spaceborne & Airborne SAR (SLC, RTC & Ice Velocity)",
        "global_share": 0.160,
        "approx_global_pb_note": "~90-120+ PB (NASA EOSDIS 127.7 PB FY24 -> 400 PB by 2030 led by ASF SAR + NISAR +29.2 PB/yr; CDSE Sentinel-1 32.8 PB)",
        "citations": [
            "NASA ESDIS FY2024 Repository Metrics (127.7 PB, +28 PB/yr)",
            "NASA NISAR Mission by the Numbers 2025 (80 TB/day)",
            "Copernicus Data Space Ecosystem Annual Report 2025 (Sentinel-1 32.77 PB)",
        ],
    },
    {
        "id": "optical_geostationary_eo",
        "label": "Multispectral Optical & Geostationary Earth Imagers",
        "global_share": 0.150,
        "approx_global_pb_note": "~80-100 PB (CDSE Sentinel-2 42.9 PB +13.5 PB/yr, Sentinel-3 4.6 PB; USGS Landsat >13.8 PB +1.1 PB/yr; NOAA GOES >4.7 PiB)",
        "citations": [
            "Copernicus Data Space Ecosystem Annual Report 2025 (Sentinel-2 42.87 PB)",
            "USGS Landsat Project Statistics 2025 (>13.8 PB)",
            "Willett et al., Sci. Adv. 9, eadh0032 (2023) (GOES-16/17 >4.7 PiB)",
        ],
    },
    {
        "id": "medical_radiology_tomography",
        "label": "Medical Volumetric Radiology (3D CT, 3D/4D MRI, X-ray & k-Space)",
        "global_share": 0.110,
        "approx_global_pb_note": "Multi-PB research biobanks / hundreds of PB clinical research PACS (UK Biobank >30 PB across 100k imaging subjects; NIH IDC/TCIA 100 TB; NAKO; OpenNeuro; fastMRI)",
        "citations": [
            "UK Biobank 100,000-Participant Imaging Milestone 2025 (>30 PB)",
            "NIH NCI Imaging Data Commons v25 2026 (99.9 TB open CT/MRI)",
        ],
    },
    {
        "id": "radio_interferometry",
        "label": "Radio Interferometry Visibilities & Dynamic Spectra",
        "global_share": 0.090,
        "approx_global_pb_note": "~110+ PB today, >700 PB/yr projected w/ SKA (LOFAR LTA ~60 PB; MWA 43 PB; ASKAP ~5 PB/yr science-ready; NRAO ALMA/VLA 2.5 PB)",
        "citations": [
            "ASTRON LOFAR Data Services 2024 (~60 PB LTA)",
            "MWA Data Archive (~43 PB)",
            "SKAO Big Data Projections (>700 PB/yr)",
        ],
    },
    {
        "id": "hpc_pde_simulations",
        "label": "HPC Direct Numerical Simulations (Turbulence, Cosmology Hydro & CFD)",
        "global_share": 0.070,
        "approx_global_pb_note": "~15-50+ PB open snapshots (JHTDB >1 PB; FLAMINGO >2.3 PB; AbacusSummit 2 PB; IllustrisTNG 1.1 PB; DOE ECP/SDRBench NYX, Miranda, XGC)",
        "citations": [
            "Johns Hopkins Turbulence Database (0.5 PB per 32768^3 snapshot)",
            "Zhao et al., SDRBench (arXiv:2101.03201); FLAMINGO 2026 (>2.3 PB)",
        ],
    },
    {
        "id": "bioimaging_em_xfel",
        "label": "Bioimaging, Volume EM, Cryo-EM & X-ray Light-Source Detectors",
        "global_share": 0.050,
        "approx_global_pb_note": "~25-35+ PB open research (EMPIAR 11.3 PB +2.1 PB/yr; Brain Image Library 6+ PB; MICrONS 2 PB; H01 1.4 PB; IDR 416 TB; SLAC LCLS XFEL & synchrotron micro-CT)",
        "citations": [
            "EMBL-EBI EMPIAR & BioImage Archive 2026 (10.0 PiB / >11 PB)",
            "Brain Image Library (>6 PB); MICrONS 2025 (2 PB); H01 2024 (1.4 PB)",
        ],
    },
    {
        "id": "hyperspectral_sounders",
        "label": "Hyperspectral Imaging & Atmospheric Infrared/UV Sounders",
        "global_share": 0.030,
        "approx_global_pb_note": "~5-15 PB (Sentinel-5P TROPOMI 1.76 PB; NOAA JPSS CrIS & EUMETSAT IASI; NASA EMIT / PACE / AVIRIS; EnMAP)",
        "citations": [
            "Copernicus Data Space Ecosystem Annual Report 2025 (Sentinel-5P 1.76 PB)",
        ],
    },
    {
        "id": "optical_ir_solar_astro",
        "label": "Optical/IR/Solar Space & Ground Survey Cubes, Sky Maps & Spectra",
        "global_share": 0.030,
        "approx_global_pb_note": "~20-80 PB (Vera Rubin LSST 60 PB 10-yr raw; NASA SDO/HMI ~10+ PB; STScI MAST >4 PB; DESI DR1 270 TB; SDSS ~850 TB; Simons Obs ~2 PB)",
        "citations": [
            "Rubin Observatory Data Deluge (60 PB raw); STScI MAST 2025 (>4 PB); DESI DR1 (270 TB)",
        ],
    },
    {
        "id": "seismology_das_radar_acoustics",
        "label": "Geophysics: Seismology, Fiber-Optic DAS, Altimetry/Cloud Radar & Ocean Acoustics",
        "global_share": 0.020,
        "approx_global_pb_note": "~5-15+ PB (EarthScope/IRIS ~1-2 PB; Fiber-Optic DAS ~1.7 TB/day/cable, PubDAS 90 TB; NOAA NEXRAD 1.1 PB compressed / ~10 PB raw; MBARI/NOAA ocean acoustics >0.5 PB; GWOSC)",
        "citations": [
            "Spica et al. / PubDAS 2023 (IRIS ~882 TB, FOSSA DAS ~1.67 TB/day); NOAA NCEI NEXRAD (1.1 PB compressed); MBARI Open Acoustic Data",
        ],
    },
    {
        "id": "geospatial_embeddings",
        "label": "Planetary Geospatial Foundation-Model Embeddings",
        "global_share": 0.005,
        "approx_global_pb_note": "~0.5-2 PB emerging (Google AlphaEarth >1.4T 10m vectors ~90 TB/yr logical; TESSERA v1/v2 2017-2025 global 10m Zarr/NPY)",
        "citations": [
            "Brown et al., AlphaEarth Foundations (arXiv:2507.22291); Feng et al., TESSERA v2 (arXiv:2607.03949)",
        ],
    },
    {
        "id": "environmental_sensor_tables",
        "label": "Environmental Station & Sensor Telemetry Columns",
        "global_share": 0.005,
        "approx_global_pb_note": "~0.5-1 PB scientific station/flux/air-quality telemetry tables (AmeriFlux, ICOS, NEON, WMO, OpenAQ)",
        "citations": [
            "AmeriFlux / NEON / OpenAQ environmental telemetry archives",
        ],
    },
    {
        "id": "non_scientific_reference",
        "label": "Non-Scientific Reference Data (Excluded from Scientific Volume Weighting)",
        "global_share": 0.000,
        "approx_global_pb_note": "0% scientific weight (film soundtrack audio retained solely for general audio codec regression checks)",
        "citations": [],
    },
]

STRATUM_BY_ID: Dict[str, Dict[str, Any]] = {s["id"]: s for s in VOLUME_STRATA}

DATASET_TO_STRATUM: Dict[str, str] = {
    # S1: Weather NWP, Climate Reanalysis & Ocean Grids (28.0%)
    "era5_mslp_3d": "nwp_climate_ocean_grids",
    "era5_u10_wind_3d": "nwp_climate_ocean_grids",
    "era5_precip_6hr_3d": "nwp_climate_ocean_grids",
    "era5_sst_3d": "nwp_climate_ocean_grids",
    "wb2_ifs_ens_5d": "nwp_climate_ocean_grids",
    "cmip6_ocean_thetao_4d": "nwp_climate_ocean_grids",
    "cmip6_ocean_thetao_bitround_4d": "nwp_climate_ocean_grids",
    "noaa_oisst_3d": "nwp_climate_ocean_grids",
    "noaa_ssh_sla_3d": "nwp_climate_ocean_grids",
    "argo_socean_temp_2d": "nwp_climate_ocean_grids",
    "argo_socean_psal_2d": "nwp_climate_ocean_grids",
    # S2: Spaceborne & Airborne SAR (16.0%)
    "umbra_sar_slc_2d": "sar_backscatter_slc",
    "sentinel1_rtc_4d": "sar_backscatter_slc",
    "itslive_glacier_vel_3d": "sar_backscatter_slc",
    # S3: Multispectral Optical & Geostationary Earth Imagers (15.0%)
    "sentinel2_l2a_4d": "optical_geostationary_eo",
    "hls_s30_ard_4d": "optical_geostationary_eo",
    "hls_s30_fmask_3d": "optical_geostationary_eo",
    "hls_s30_sits_4d": "optical_geostationary_eo",
    "hls_s30_sits_clear_4d": "optical_geostationary_eo",
    "goes18_abi_limb_3d": "optical_geostationary_eo",
    "goes18_abi_rrqpe_3d": "optical_geostationary_eo",
    "goes18_abi_radm_4d": "optical_geostationary_eo",
    "esa_worldcover_2d": "optical_geostationary_eo",
    # S4: Medical Volumetric Radiology (11.0%)
    "medical_ct_abdo_3d": "medical_radiology_tomography",
    "openneuro_mri_t1w_3d": "medical_radiology_tomography",
    "openneuro_fmri_bold_4d": "medical_radiology_tomography",
    "silesia_mr_3d": "medical_radiology_tomography",
    "silesia_xray_2d": "medical_radiology_tomography",
    "mri_kspace_complex_3d": "medical_radiology_tomography",
    "openneuro_mri_t2star_complex_3d": "medical_radiology_tomography",
    # S5: Radio Interferometry Visibilities & Dynamic Spectra (9.0%)
    "alma_antennae_vis_4d": "radio_interferometry",
    "chime_frb_waterfall_2d": "radio_interferometry",
    # S6: HPC Direct Numerical Simulations (7.0%)
    "nyx_baryon_density_3d": "hpc_pde_simulations",
    "miranda_density_3d": "hpc_pde_simulations",
    # S7: Bioimaging, Volume EM, Cryo-EM & X-ray Light-Source Detectors (5.0%)
    "emdb_cryoem_map_3d": "bioimaging_em_xfel",
    "janelia_fibsem_3d": "bioimaging_em_xfel",
    "cells3d_confocal_4d": "bioimaging_em_xfel",
    "exafel_diffraction_4d": "bioimaging_em_xfel",
    # S8: Hyperspectral Imaging & Atmospheric Sounders (3.0%)
    "cris_fs_lwir_4d": "hyperspectral_sounders",
    "cris_fs_swir_4d": "hyperspectral_sounders",
    "tropomi_co_2d": "hyperspectral_sounders",
    "tropomi_co_qa_2d": "hyperspectral_sounders",
    "tropomi_co_ak_3d": "hyperspectral_sounders",
    "aviris_cuprite_3d": "hyperspectral_sounders",
    "hsi_indian_pines_3d": "hyperspectral_sounders",
    "hsi_salinas_3d": "hyperspectral_sounders",
    "hsi_paviau_3d": "hyperspectral_sounders",
    # S9: Optical/IR/Solar Space & Ground Survey Cubes, Sky Maps & Spectra (3.0%)
    "jwst_smacs0723_nircam_3d": "optical_ir_solar_astro",
    "jwst_stephans_quintet_ifu_3d": "optical_ir_solar_astro",
    "sdo_hmi_bvec_4d": "optical_ir_solar_astro",
    "desi_galaxy_spectra_2d": "optical_ir_solar_astro",
    "tess_wasp18b_lc_1d": "optical_ir_solar_astro",
    "wmap_cmb_healpix_1d": "optical_ir_solar_astro",
    # S10: Geophysics: Seismology, Fiber-Optic DAS, Radar & Ocean Acoustics (2.0%)
    "porotomo_das_2d": "seismology_das_radar_acoustics",
    "mbari_hydrophone_1d": "seismology_das_radar_acoustics",
    "jason3_altitude_1d": "seismology_das_radar_acoustics",
    "jason3_range_ocean_1d": "seismology_das_radar_acoustics",
    "jason3_waveforms_2d": "seismology_das_radar_acoustics",
    "cloudnet_radar_z_2d": "seismology_das_radar_acoustics",
    "cloudnet_lidar_beta_2d": "seismology_das_radar_acoustics",
    "ligo_gw150914_strain_1d": "seismology_das_radar_acoustics",
    # S11: Planetary Geospatial Foundation-Model Embeddings (0.5%)
    "tessera_embeddings_4d": "geospatial_embeddings",
    "tessera_scales_3d": "geospatial_embeddings",
    "tessera_v2_matryoshka_4d": "geospatial_embeddings",
    "tessera_v2_matryoshka_int8_4d": "geospatial_embeddings",
    # S12: Environmental Station & Sensor Telemetry Columns (0.5%)
    "pco_airq_timestamp_1d": "environmental_sensor_tables",
    "pco_airq_kafkats_1d": "environmental_sensor_tables",
    "pco_airq_pm25_1d": "environmental_sensor_tables",
    "pco_airq_p03_1d": "environmental_sensor_tables",
    # Non-scientific general audio reference (0.0% scientific weight)
    "xiph_ed_audio_mono_1d": "non_scientific_reference",
    "xiph_ed_audio_stereo_2d": "non_scientific_reference",
}


def stratum_for_dataset(name: str) -> Dict[str, Any]:
    sid = DATASET_TO_STRATUM.get(name)
    if sid is None:
        raise KeyError(f"Dataset {name!r} is missing a global scientific volume stratum in scripts/volume_weights.py")
    st = STRATUM_BY_ID[sid]
    return {
        "stratum_id": sid,
        "stratum_label": st["label"],
        "stratum_global_share": st["global_share"],
    }


def attach_normalized_volume_weights(entries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Populate `global_volume` (`stratum_id`, `stratum_global_share`, `weight_all`, `weight_scalar`) on all manifest entries."""
    total_share = sum(s["global_share"] for s in VOLUME_STRATA)
    assert abs(total_share - 1.0) < 1e-9, f"VOLUME_STRATA shares sum to {total_share}, expected 1.0"

    cnt_all: Dict[str, int] = {}
    cnt_scalar: Dict[str, int] = {}
    for e in entries:
        info = stratum_for_dataset(e["name"])
        sid = info["stratum_id"]
        cnt_all[sid] = cnt_all.get(sid, 0) + 1
        if not str(e.get("dtype", "")).startswith("complex"):
            cnt_scalar[sid] = cnt_scalar.get(sid, 0) + 1

    present_share_all = sum(STRATUM_BY_ID[sid]["global_share"] for sid, c in cnt_all.items() if c > 0)
    present_share_scalar = sum(STRATUM_BY_ID[sid]["global_share"] for sid, c in cnt_scalar.items() if c > 0)

    for e in entries:
        info = stratum_for_dataset(e["name"])
        sid = info["stratum_id"]
        sh = float(info["stratum_global_share"])
        w_all = (sh / cnt_all[sid]) / present_share_all if (sh > 0.0 and present_share_all > 0.0) else 0.0
        is_complex = str(e.get("dtype", "")).startswith("complex")
        w_scalar = (
            (sh / cnt_scalar[sid]) / present_share_scalar
            if (not is_complex and sh > 0.0 and cnt_scalar.get(sid, 0) > 0 and present_share_scalar > 0.0)
            else 0.0
        )
        e["global_volume"] = {
            "stratum_id": sid,
            "stratum_label": info["stratum_label"],
            "stratum_global_share": sh,
            "weight_all": round(w_all, 8),
            "weight_scalar": round(w_scalar, 8),
        }

    return VOLUME_STRATA
