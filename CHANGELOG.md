# Changelog

## 1.0.1

The patch and whole-slide demo launchers support Bash 3.2, including the system shell on macOS, when optional arguments are omitted.

## 1.0.0

Public code release accompanying the TMAplex manuscript:

* **Standalone halo-buffered TMAplex predictor (`tmaplex infer`)**: 97.5 µm (`192 px`) target windows with symmetric `32 px` peripheral context halos, four-layer MUSK token pyramid (blocks 6, 12, 18 and 24), halo-aware depthwise-separable token convolutions, 33 global and subregion-conditioned protein queries over `3 × 3` target subregions of `32.5 µm`, and zero-initialised `33 × 33` cross-marker co-expression residual readout. Inference requires a separately authorized TMAplex checkpoint (`model.safetensors`).
* **Frozen CODEX-calibrated spatial readouts (`tmaplex readouts`)**: per-protein abundance statistics (`mean`, `p90`, `sd`), neighbourhood colocalisation (`cov_r3`), double-positive area fractions (`dpos`), six frozen spatial niches (`0–5`) and inter-niche interface proportions, periepithelial immune dispersion, and `FOXP3/CD8a` ratios.
* **TileFuse multiple-instance learning (`tmaplex tilefuse`)**: window-level scalar-gated residual fusion (`h_i = f(x_i) + σ(g)·φ(p_i)`) alongside matched `he_only` and `concat` baselines.
* **Reproducible public demos (`examples/`)**: instant 2-patch inference demo with reference verification (`examples/patch_demo/`), processed TCGA-STAD cohort reproduction suite (`examples/tcga_stad_reproduce/`), and full-WSI GDC pipeline (`examples/wsi_demo/`).
