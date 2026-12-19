# Paper Changelog (`lpcodec2` Standalone Rewrite — `aixiv.261209.000004`)

aiXiv series page: <https://aixiv.science/abs/aixiv.261209.000004>

On the `lpcodec2` branch, `paper/main.tex` and `paper/main.pdf` are written **from scratch as a completely standalone work** with **zero exposition dependencies** on the earlier `LPCodec1` manuscript (`aixiv.261209.000004` `v1.0`–`v1.7`; final `LPCodec1` repository commit `7d9fe95fb8fd2be2cdaf255e55f33503fce1348f`). Once the next-generation format freezes and completes deductive Verus verification and unseen held-out evaluation, the finished standalone paper may be published as a new version (`v2.0`) under `aixiv.261209.000004` while citing `v1.7` purely for historical baseline comparison.

---

## Unreleased (`v2.0` Working Draft — `LPCodecD` Pre-Freeze Phase)

- **Clean-slate, multidisciplinary mathematical exposition (`paper/main.tex`, `paper/metadata.json`, `scripts/render_exposition_diagrams.py`):**
  - Authored `paper/main.tex` from scratch on the `lpcodec2` branch with `\paperdrafttrue` active (preventing premature submission via `scripts/submit-aixiv`) and zero exposition dependencies on `aixiv.261209.000004 v1.7`.
  - Written for a **multidisciplinary scientific and engineering readership** without unexplained compression, signal-processing, verification, or domain jargon/abbreviations.
  - Built a self-contained mathematical exposition starting from explicit definitions, encoder/decoder signal-flow diagrams (`paper/fig_signal_flow.pdf`, `paper/fig_2d_cascade.pdf`), and worked numerical examples in **1D** and **2D** before generalizing to $n$ dimensions — covering wrapping integer prediction, why differences are taken at most once, closed-loop subtractive dithering with uniform white error, single-pass variable-length bit coding, integer-only floating-point mappings, machine-checked Verus verification, and standard-error-calibrated lossy evaluation (`±0.25σ`, `+1.04%` root-mean-square noise inflation) across the 63-array (`498.6 MB`, 8-domain) development corpus (`17` arrays with native archive standard-error maps + `40` arrays with good-practice statistical noise estimation + `6` exact discrete arrays) under the living `"LPCodecD"` (`b"LPCodecD"`) format identifier.
- **Phase-1A `LPCodecD` framing & baseline results (`crates/lpcodec-lab`, `paper/main.tex` §5):**
  - Recorded initial Phase-1A `LPCodecD` empirical verification across all 59 real-valued arrays (`2.33×` wt / `2.90×` gm lossless; `4.83×` wt / `6.66×` gm at `±0.25σ`, and `8.91×` wt / `9.35×` gm on the 17 native-`σ` datasets), validating chunk-global `Threefry-4x32-12` re-tiling invariance, decoupled `nodata`/background/outlier handling, per-band step maps, closed-loop `Q8` dither-conditioned prediction, binary-`GCD` integer scaling, and causal neighbor-match palette coding.
