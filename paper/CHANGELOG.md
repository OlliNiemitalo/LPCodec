# Paper Changelog (`lpcodec2` Standalone Rewrite — `aixiv.261209.000004`)

aiXiv series page: <https://aixiv.science/abs/aixiv.261209.000004>

On the `lpcodec2` branch, `paper/main.tex` and `paper/main.pdf` are written **from scratch as a completely standalone work** with **zero exposition dependencies** on the earlier `LPCodec1` manuscript (`aixiv.261209.000004` `v1.0`–`v1.7`; final `LPCodec1` repository commit `7d9fe95fb8fd2be2cdaf255e55f33503fce1348f`). Once the next-generation format freezes and completes deductive Verus verification and unseen held-out evaluation, the finished standalone paper may be published as a new version (`v2.0`) under `aixiv.261209.000004` while citing `v1.7` purely for historical baseline comparison.

---

## Unreleased (`v2.0` Working Draft — `LPCodecD` Pre-Freeze Phase)

- **Clean-slate standalone manuscript initialization (`paper/main.tex`, `paper/metadata.json`):**
  - Reset `paper/` from scratch on the `lpcodec2` branch with `\paperdrafttrue` active (preventing premature submission via `scripts/submit-aixiv`), removing legacy v1 figure assets and establishing a self-contained outline with zero exposition dependencies on `aixiv.261209.000004 v1.7`.
  - Standardized on `"LPCodecD"` (`b"LPCodecD"`) as the living in-development format identifier throughout active research, reserving the frozen format identifier strictly until specification freeze.
  - Documented the expanded 56-array (`471.7 MB` / `449.9 MiB`, 8-domain) development corpus (incorporating the 16 primary datasets from `LPCodec1`'s former holdout set) and the post-freeze unseen held-out evaluation protocol.
