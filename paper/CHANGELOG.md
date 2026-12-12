# Paper Changelog (`aixiv.261209.000004`)

Live aiXiv page: <https://aixiv.science/abs/aixiv.261209.000004>

`paper/main.tex` and `paper/main.pdf` are maintained continuously in-repository as the working draft for the next aiXiv version; minor additions accumulate under **Unreleased** below until a batch release is submitted via `scripts/submit-aixiv --version aixiv.261209.000004`.

---

## Unreleased (`v1.3` Draft — In-Repository Only)

- **Title block, PDF metadata, links & aiXiv citation (`paper/main.tex`, `scripts/submit-aixiv`):**
  - Added a `\paperdrafttrue` / `\paperdraftfalse` toggle in `paper/main.tex` displaying the version or working-draft status (`Draft of v1.3` vs. `Version 1.3`), the `https://yehar.com/LPCodec/paper/main.pdf` draft PDF & `https://yehar.com/LPCodec/` docs links, the live aiXiv link (`https://aixiv.science/abs/aixiv.261209.000004`), a formatted aiXiv citation line, and synced PDF metadata (`pdftitle`, `pdfauthor`, `pdfsubject`).
  - Added a guard in `scripts/submit-aixiv` refusing submission while `\paperdrafttrue` is still active.

---

## `v1.2` — Published on aiXiv (`submission_id: 2236`, 2026-12-11)

- **Responses to `v1.1` aiXiv Official Review `2257` (Author Reply `273`, Sections 2, 3.6, 5.2, 8 & 9, Table 5):**
  - Clarified exact $0\text{D}\text{--}15\text{D}$ chunk-header ($19\text{--}153\text{ B}$) and sub-chunk byte-length directory ($0\text{ B}$ at $K = 1$, $2K/4K\text{ B}$ at $K > 1$) overhead in Section 2; unified $b(r) = \lfloor\log_2 z(r)\rfloor + 1$ notation, added the in-text derivation of $\lfloor z/2^k\rfloor = \lfloor(8+m_3)/2^{k+4-b}\rfloor$, and included a concrete numerical example ($r = 22$) in Section 3.6; defined the empirical zero-gradient terracing metric and pair counts ($2.6\times 10^5\text{--}4.2\times 10^6$) in Section 5.2; added a dedicated Verification Scope & Trusted Computing Base table (`Table 5`) in Section 8; and detailed the strict dev/held-out anti-overfitting protocol, workspace layout, and reproduction commands in Sections 9–10.
- **Section 7.1 & Section 8 (Multi-generation lossy recompression, IEEE 754 dither-projector analysis, `LPCodec-Micro` gateway transcoding & Verus-verified seed-replay APIs):**
  - Analyzed multi-generation ($G = 1\dots 10$) lossy recompression (`docs/experiments/multigen_recompression.md`, new `Figure 8` / `fig_multigen.pdf`) across `cmip6_ocean_thetao_4d`, `noaa_ssh_sla_3d`, `cloudnet_lidar_beta_2d`, `jwst_smacs0723_nircam_3d`, `goes18_abi_radm_4d`, and `openneuro_fmri_bold_4d`, contrasting exact projection under `DitherMode::None` ($Q(Q(x)) = Q(x)$) against $\sqrt{G}$ random-walk MSE growth under fresh `DitherMode::Auto` seeds, `CorrelationAware` `sc_shape` shifts under naive seed reuse (`[1,128,128] -> [2,128,64]` on `jwst_smacs0723_nircam_3d`), `< 36 B` edge remainder tiles, and the $+3\text{ dB}$ / $2\times e_{\max}$ `LPCodec-Micro` gateway `Auto`-dither trap (`4.13x -> 6.15x` and `2.97x -> 6.73x` with `0` drift under 4D `dither=none`).
  - Added Verus-verified wire-compatible seed-inspection and deductively verified zero-additional-error transcoding APIs (`ChunkDirectory::subchunk_dither_keys`, `ChunkDirectory::extract_subchunk_dither`, `encode_array_with_subchunk_dither`, `reencode_preserving_dither` proving `spec_decode_array(reencoded@) == Some((dtype, shape_seq, orig_bytes))` via direct `0xA6` inner-lattice transcoding, standalone sentinel `audit_e2e_reencode_zero_additional_error`, `EncodeStats::dither_chunk_key`, and Python `lpcodec.reencode` / `reencode_with_stats`; `2,876` verified items, `0` errors across all 14 sentinels and 34 public entrypoints).
- **Section 5.3, Section 6.4, Section 8 & Section 9 (ZFP/SZ3/SZ2/MGARD comparisons, per-(sub-)chunk seam analysis, `LPCodec2` decode-blind knot tolerances & TCB vs. adapter boundary):**
  - Added head-to-head empirical comparisons (`Table 4`, `docs/experiments/error_bounded_codecs.md`) against `ZFP 1.0.1` (`REVERSIBLE` lossless across 21 development and 6 held-out arrays + `FIXED_ACCURACY`/`FIXED_PRECISION`), `SZ3 3.4.0`, `SZ2 2.1.6.2` (`ABS` & `PW_REL`), and `MGARD 1.7.0` (`mgard-x` $L^\infty$), measuring compression ratio (`LPCodec1` leads on 9/9 real `Absolute` datasets and all pointwise `Relative` datasets), error autocorrelation (`AC1 = +0.48..+0.98` vs. `+0.0007`), wavenumber PSD excess (`1,523x–2,332x` in `MGARD`/`SZ3`), $64\times 64$ basin-averaging penalties (`16.0x–18.0x`), periodic block-boundary gradient spikes (`Seam BGER = 2.82x–6.10x`), value-range `REL` violations (`91%–99%`), and `NaN`-mask corruption in `ZFP`/`MGARD`.
  - Analyzed per-(sub-)chunk heteroscedastic error seams with and without subtractive dithering (first-order lattice step edges without dithering vs. second-order $\Delta_B^2/\Delta_A^2$ variance steps masked at `step_over_sigma <= 1.0` under additive sensor noise, and zero-seam per-sample scaling under `Tolerance::Relative`).
  - Prototyped and validated an `LPCodec2` decode-blind per-element tolerance candidate using $C^0$ convex-bounded multilinear Q4 log-step knot maps (`build_c0_multilinear_q4_step_map`, `0.006–0.069 bits/element` sidebands, zero auxiliary $\sigma_i$ at decode time), beating flat-minimum tolerances by `5.4%–16.4%` and `LPCodec1` per-subchunk `min` by `0.6%–5.2%` across all five TROPOMI, Cloudnet, and JWST datasets while cutting sub-chunk quantization RMS jumps from `2.01x` to `1.03x`.
  - Added explicit trust-boundary delineation between the Verus-verified `lpcodec` core and unverified ecosystem adapters (`lpcodec-zarrs`, `lpcodec-py`, `lpcodec-wasm`, `lpcodec-cli`, `lpcodec-capi`) and independent `lpcodec-micro` Rust/C99 encoders, alongside expanded 3-way Zarr v3 (`complex64/128`, `step_over_sigma`, `zarrita` $\leftrightarrow$ `zarr-python` $\leftrightarrow$ `zarrs`), CLI, and 648-case C99 UBSan tests.
- **Section 6.4 & Section 9 (Verus-verified heteroscedastic uncertainty maps & WebAssembly/`zarrita` Zarr v3 browser support):**
  - Added Verus-verified heteroscedastic per-element/per-subchunk encoding (`encode_array_heteroscedastic` and `encode_array_noise_sigma_map`, plus independent theorem sentinel `audit_e2e_heteroscedastic_and_sigma_map`; `2,824` verified items, `0` errors) adapting each sub-chunk's quantization step to $\min_{i\in\text{tile}}\sigma_i$ (ignoring `NaN`/`nodata` slots) with zero wire-format changes.
  - Added `crates/lpcodec-wasm` (`wasm32-unknown-unknown`) and its `zarrita` Zarr v3 `array_to_bytes` codec + HTTP byte-range sub-chunk partial reader (`getSubchunkBox`) for browser-based Zarr v3 viewers.
- **Section 3.4 & Section 9 (`--mode gap-passes` pass-decoupled gap propagation & `LPCodec2` outlook):**
  - Added the factorial separation between 1st-order differenced passes (`DeltaOnlyFreeRun`: `+0.045%` bits on real archive masks due to coastline/cloud velocity overshoot) and already zero-mean non-differenced residual passes (`ResidualOnlyKalman`: `-0.013%` overall, up to `-0.39%` on `tropomi_co_ak_3d`, confirming `ZeroReset` for `LPCodec1`).
  - Documented the interior speckled-dropout regime (`5%–30%` isolated 1–2 voxel dropouts, `-0.7%` to `-7.29%` bit savings across 18/18 cases) and added a 1-bit per-subchunk `ShortGapKalman` (`G <= 2`, snapping back to `ZeroReset` at `G >= 3`; `-6.52%` on mixed bathymetry + 5% speckle) to the `LPCodec2` design candidates in Section 9.

---

## `v1.1` — Published on aiXiv (`submission_id: 2224`, 2026-12-10)

- **Zarr `scale_offset` vs. CF Conventions vs. native `LPCodec1` (Section 6.3):**
  - Added comparison of Zarr's `scale_offset` + `cast_value` (`numcodecs.fixedscaleoffset`) pipeline against CF `scale_factor`/`add_offset` and native `LPCodec1` (`DecimalScale` / `Tolerance::Absolute`), documenting the reciprocal `scale = 1 / scale_factor` convention, Verus-verified `Tolerance::from_scale_offset_error`, float-without-cast pitfalls (`7.81x` `0`-ULP native vs. `1.33x` `scale_offset`-only on `noaa_ssh_sla_3d`), `int64` `> 2^53` Unix-ns epoch precision limits, and upstream `cast_value` dithering constraints.
- **User `float16` rounding (± additive RPDF/TPDF dither) vs. `LPCodec1` subtractive RPDF (Section 5.1–5.2, Figure 4b & Figure 6):**
  - Demonstrated on ERA5 sea-surface temperature (`ULP_f16 = 0.25 K`) why user-applied additive RPDF/TPDF before `.astype(float16)` multiplies worst-case error by `2x–3x` (`0.250–0.374 K` vs. `0.125 K`) while leaving `25.0%–26.8%` discrete `0.25 K` lattice terracing, whereas `LPCodec1` subtractive RPDF holds strict bounds with `< 0.01%` terracing at `26.8x–31.8x`.
  - Added Figure 6: 8-day Pacific SST mean error maps, 1D meridional slope recovery, and tolerance ladder $`e_{\max} \in \{0.25, 0.125, 0.05, 0.02, 0.01\}\,\text{K}`$ (`2.1x–2.9x` lower multi-day mean RMSE down to `1.0 mK`).
- **Visualizations, linear split-axis held-out chart, and dataset attributions:**
  - Added Figure 1 (6-domain scientific dataset gallery), switched Figure 8a to a linear compression-ratio scale with split y-axis (`0–7.3x` and `15–30.5x`) for 2D categorical land cover, and added full third-party dataset license attributions.
- **Responses to `v1.0` aiXiv Review `2254` (Author Reply `270`, Appendices A & B):**
  - Clarified signed bit depth $b(r)$ and explicit piecewise `Subexp(k)` / `Rice(k)+Esc16` codeword lengths in Section 3.6 + full step-by-step proof in Appendix A; added complete 16-dataset (+ 5 CF Air Quality) held-out breakdown in Appendix B (Table 5); reported 5-trial throughput mean ± SD and host/cache/compiler details in Section 8; and noted GPU codec context (§1.1) and ~3-minute Verus CI runtime (§7).

---

## `v1.0` — Initial aiXiv Release (`submission_id: 2221`, 2026-12-10)

- Initial release covering the frozen `LPCodec1` N-D architecture, Verus formal verification model, `Tolerance` vs. `f16`/`bf16` pre-casting, `Threefry-4x32-12` subtractive dithering theory & PSD/moments, CF Conventions air-quality & `-NaN` studies, `LPCodec-Micro` (`RV32IMAC` / ESP32-C6) implementation & sensor benchmarks, and 16-dataset held-out evaluation.
