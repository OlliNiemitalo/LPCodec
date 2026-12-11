# Paper Changelog (`aixiv.261209.000004`)

Live aiXiv page: <https://aixiv.science/abs/aixiv.261209.000004>

`paper/main.tex` and `paper/main.pdf` are maintained continuously in-repository as the working draft for the next aiXiv version; minor additions accumulate under **Unreleased** below until a batch release is submitted via `scripts/submit-aixiv --version aixiv.261209.000004`.

---

## Unreleased (`v1.2` Draft — In-Repository Only)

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
