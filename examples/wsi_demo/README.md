# Demo: End-to-End Whole-Slide Inference on Open-Access TCGA-STAD `.svs`

Downloads one open-access diagnostic whole-slide image from the NCI Genomic Data Commons (`TCGA-HU-A4GN-01Z-00-DX1`, `77 MB`), runs halo-buffered `tmaplex infer` across the full slide, extracts CODEX-calibrated spatial readouts, and renders spatial overview panels.

## Run the demo

Follow the [model weight setup](../../weights/README.md), then run from the repository root.

```bash
bash examples/wsi_demo/run_wsi_demo.sh
```

To download and process all `400` TCGA-STAD slides listed in `examples/tcga_stad_reproduce/data/tcga_stad_slides.csv`:

```bash
python examples/wsi_demo/download_gdc.py \
    --uuid-list examples/tcga_stad_reproduce/data/tcga_stad_slides.csv --out data/tcga_wsi
tmaplex infer data/tcga_wsi --out outputs/tcga_maps
tmaplex readouts outputs/tcga_maps --out outputs/tcga_slides.csv \
    --groups examples/tcga_stad_reproduce/data/tcga_stad_slides.csv \
    --slide-col slide_id --group-col case_id --workers 8
```
