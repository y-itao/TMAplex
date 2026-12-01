# TMAplex

**TMAplex maps T cell niches in gastric cancer histology using spatial proteomics from tissue microarrays.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: Academic Non-Commercial](https://img.shields.io/badge/license-Academic%20Non--Commercial-green.svg)](LICENSE)

**TMAplex** learns the mapping between routine haematoxylin and eosin (H&E) morphology and the
regional expression of **33 proteins** from gastric cancer tissue microarrays (TMAs) imaged
sequentially by CODEX multiplexed immunofluorescence and H&E on the *exact same tissue section*.
Applied directly to routine surgical whole-slide images (WSIs), diagnostic endoscopic biopsies or
histology patches, TMAplex generates seamless `32.5 µm` virtual proteomic maps, exports frozen
CODEX-calibrated spatial readouts, and fuses virtual proteins into H&E-anchored clinical prediction
models through its **TileFuse** module.

| Command | Description |
|---|---|
| `tmaplex infer` | H&E WSI or image patch → 33-protein regional maps (`.maps.npz`), per-window MUSK embeddings (`.emb.npz`), PNG previews |
| `tmaplex readouts` | Virtual maps → per-protein abundance, neighbourhood colocalization (`cov_r3`), dual-high fractions (`dpos`), six frozen spatial niches (`0–5`) and niche interfaces, periepithelial immune dispersion, `FOXP3/CD8a` ratios |
| `tmaplex tilefuse cv / train / predict` | **TileFuse** multiple-instance learning (`tilefuse`: scalar-gated residual fusion $h_i = f(x_i) + \sigma(g)\,\phi(p_i)$) alongside matched `he_only` and `concat` baselines |
| `tmaplex preview` | Composite and per-marker PNG visualizations of existing `.maps.npz` files |

---

## Architecture overview

* **Halo-buffered TMAplex predictor.** Each `192 × 192 px` (`0.5076 µm/px`, `≈97.5 µm`) target H&E
  window is extracted with a symmetric `32 px` (`16.2 µm`) peripheral context halo (`256 × 256 px`
  crop, mirror-padded at borders) and resampled to `384 × 384 px` for the `MUSK` vision encoder
  (`musk_large_patch16_384`; blocks `0–17` frozen, blocks `18–23` + final `LayerNorm` fine-tuned).
  Token sequences from blocks `6, 12, 18, 24` are fused into a `256-d` multi-layer pyramid and
  processed by two halo-aware depthwise-separable `3 × 3` convolutions over the `24 × 24` spatial
  grid. Next, `33` learnable global protein queries retrieve window-wide context $c_k$, and
  subregion-conditioned queries $\tilde q_{k,m} = \mathrm{LayerNorm}(c_k + r_m)$ attend over each of
  the central `3 × 3` target subregions (`6 × 6` tokens = `64 px` ≈ `32.5 µm`). After `3 × 3`
  inter-subregion mixing and per-protein linear readout, a zero-initialized `33 × 33` cross-marker
  co-expression residual module outputs the `9 × 33` subregional protein matrix in a single pass.
* **Frozen CODEX-calibrated spatial readouts.** Regional quantile thresholds, epithelial cutoffs and
  the 14-marker 6-niche dictionary calibrated once on development-set CODEX data are shipped frozen
  in [`src/tmaplex/data/`](src/tmaplex/data/) for directly comparable readouts across cohorts.
* **TileFuse module.** Representing each slide as a bag of windows carrying frozen MUSK embedding
  $x_i \in \mathbb{R}^{1024}$ and 33-dimensional mean virtual protein vector $p_i \in \mathbb{R}^{33}$,
  TileFuse injects virtual proteins residually into the H&E trunk via a learnable scalar gate $g$:
  $h_i = f(x_i) + \sigma(g)\,\phi(p_i)$, followed by gated-attention pooling for binary or
  discrete-time survival prediction.

**The 33 target proteins:** PanCK, E-cadherin, β-catenin, CD45, CD3e, CD4, CD8a, CD45RO, FOXP3,
Granzyme B, PD-1, TCF-1, TOX, CD20, CD79a, CD21, CD68, CD14, HLA-DR, SPP1, IDO1, SMA, Vimentin,
Collagen IV, Caveolin-1, CD31, CD34, Podoplanin, Ki67, PD-L1, CD44, IFN-γ, and β-actin
(channel identifiers in [`src/tmaplex/data/markers.json`](src/tmaplex/data/markers.json)).

---

## Installation

```bash
conda create -n tmaplex python=3.10 -y
conda activate tmaplex

# Install PyTorch matching your CUDA toolkit (https://pytorch.org), then:
git clone https://github.com/y-itao/TMAplex.git
cd TMAplex
pip install -r requirements.txt
pip install -e .
```

### Model weights

Download `model.safetensors` (1.83 GiB) from the [TMAplex weights folder on Google Drive](https://drive.google.com/drive/folders/1fiZo8yoG_Kf5Y5-3tHovscPnY5mMPpnm?usp=drive_link).
Save it as `weights/model.safetensors` in the cloned repository. This single file contains the
weights for patch and whole-slide inference. To verify the download, follow the
[checksum instructions](weights/README.md#verify-the-download).

---

## Quick start & reproducibility demos

### 1. Patch inference and reference verification (requires local weights)

[`examples/patch_demo/`](examples/patch_demo/README.md) ships two de-identified, open-access
`TCGA-STAD` H&E patches (`MSI-H` and `MSS`, `1,024 × 1,024 px` at `0.4937 µm/px`) together with
pre-computed reference `.maps.npz` and `reference_readouts.csv`:

```bash
bash examples/patch_demo/run_patch_demo.sh
```

The demo prints `Verification Summary (PASS)` when both predicted protein maps match the
references within tolerance. It saves the results in `examples/patch_demo/outputs/`.

To compute spatial readouts directly from the supplied reference maps, run:

```bash
tmaplex readouts examples/patch_demo/reference --out outputs/reference_readouts.csv
```

### 2. Reproduce manuscript TCGA-STAD results from processed cohort tables (CPU, no checkpoint required)

[`examples/tcga_stad_reproduce/`](examples/tcga_stad_reproduce/README.md) provides processed
patient-level virtual spatial proteomic readouts and public clinicomolecular annotations for
`TCGA-STAD` (`n = 375` patients) and reproduces the Lauren subtype comparison (**Fig. 2d**),
`MSI-H` and 4-subtype 5-fold cross-validation (**Supplementary Fig. 4d**), low-dimensional `OS`/`DSS`/`PFI`
survival benchmarks (**Supplementary Fig. 4b**), TileFuse `OS` risk tertiles (**Fig. 3c**),
`niche 3–4` interface associations (**Fig. 4e**), epithelial adhesion associations (**Fig. 4f**),
and the `FOXP3/CD8a` & `CD8a` nodal burden axis (**Fig. 5c**):

```bash
python examples/tcga_stad_reproduce/reproduce_tcga_results.py
```

### 3. Whole-slide inference & TileFuse on your own H&E slides

```bash
# 1. Infer 33-protein regional maps (32.5 um grid) + MUSK window embeddings
tmaplex infer slides/ --out maps/

# 2. Compute frozen CODEX-calibrated spatial readouts (per slide and per patient)
tmaplex readouts maps/ --out readouts/slides.csv \
    --groups slide_to_patient.csv --slide-col slide_id --group-col patient_id

# 3. Run 5-fold patient-level cross-validation with TileFuse and matched baselines
tmaplex tilefuse cv --table cohort.csv --maps-dir maps/ \
    --task binary --label-col label --fold-col fold --out tilefuse_cv/
```

For end-to-end whole-slide download and inference on open-access GDC `.svs` slides, see
[`examples/wsi_demo/`](examples/wsi_demo/README.md).

---

## Python API

```python
from tmaplex.model import load_tmaplex
from tmaplex.infer import infer_slide
from tmaplex.readouts import load_map, slide_readouts

# Load the downloaded checkpoint from the repository root
model, info = load_tmaplex("weights/model.safetensors", device="cuda")

# Run inference on an H&E whole-slide image (.svs/.ndpi/.tiff) or image patch (with mpp)
infer_slide(model, "examples/patch_demo/patches/tcga_stad_msi_h_patch.png",
            "outputs/demo", mpp=0.4937, device="cuda", model_info=info)

# Compute frozen CODEX-calibrated spatial readouts
m = load_map("outputs/demo/tcga_stad_msi_h_patch.maps.npz")
r = slide_readouts(m["pred"], m["valid"], m["markers"])
print(r["cov_r3__CD4__CD8a"], r["niche3__edge__niche4"], r["FOXP3_CD8a__ratio"])
```

---

## Tests

```bash
python tests/run_tests.py      # or: pytest tests
```

---

## Repository structure

```text
src/tmaplex/                     core package (cli, infer, model, slide, tiling, readouts, tilefuse, viz, params)
src/tmaplex/data/                frozen CODEX parameters (markers.json, thresholds.json, niche_dictionary.npz, niche_centers.csv)
src/musk/                        unmodified MUSK backbone implementation (lilab-stanford/MUSK)
examples/patch_demo/             instant 2-patch H&E demo + reference outputs & verification script
examples/tcga_stad_reproduce/    processed TCGA-STAD cohort tables (n = 375) & manuscript reproduction script
examples/wsi_demo/               open-access GDC whole-slide download, inference and visualization pipeline
scripts/export_full_weights.py   standalone model.safetensors export utility
weights/                         local weight directory & documentation (see weights/README.md)
tests/                           unit and smoke test suite
```

---

## Citation

If you use TMAplex in your research, please cite our study and the MUSK pathology foundation model:

```bibtex
@article{wang2026tmaplex,
  title   = {TMAplex maps T cell niches in gastric cancer histology using spatial proteomics from tissue microarrays},
  author  = {Wang, Jiawei and Pan, Siwei and Wang, Zhiqing and Wang, Gangjian and Zhang, Ruolan and Zhu, Weiwei and Xu, Zhiyuan and Cheng, Xiangdong and Yang, Yitao and Hu, Can},
  year    = {2026}
}

@article{xiang2025musk,
  title   = {A vision--language foundation model for precision oncology},
  author  = {Xiang, Jinxi and Wang, Xiyue and Zhang, Xiaoming and Ying, Yinghua and Eweje, Feyisope and Chen, Yijiang and Li, Yuchen and Bergstrom, Colin and Gopaulchan, Matthew and Kim, Ted and others},
  journal = {Nature},
  volume  = {638},
  pages   = {769--778},
  year    = {2025},
  doi     = {10.1038/s41586-024-08378-w}
}
```

## License

Source code in this repository is provided for non-commercial academic research use (see
[`LICENSE`](LICENSE)). The third-party notices identify the terms for the bundled MUSK and TorchScale source code.
