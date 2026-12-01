# Quick Patch Demo (with Reference Values)

This demo runs **TMAplex** on two open-access TCGA-STAD H&E
image patches (`0.4937 µm/px`, `1,024 × 1,024 px`, covering `5 × 5 = 25` windows and `15 × 15 = 225`
subregions of `32.5 µm`) and verifies numerical agreement against pre-computed reference outputs:

| Patch | Public source slide (GDC UUID) | Subtype | Biological profile |
|---|---|---|---|
| `patches/tcga_stad_msi_h_patch.png` | `TCGA-HU-A4GN-01Z-00-DX1` (`e0a4cd26-126f-4b2d-9db5-2976a4599de1`) | MSI-H | Dense cytotoxic/helper T-cell infiltration (`CD8a`, `CD4`, `Granzyme B`) and strong `CD4–CD8a` colocalization |
| `patches/tcga_stad_mss_patch.png` | `TCGA-HU-A4GY-01Z-00-DX1` (`4737f507-5b7a-4eaf-a4a4-75332da7e951`) | MSS | Stroma-interspersed glandular epithelium with lower `CD8a`, higher `FOXP3/CD8a` ratio and elevated `niche 3–4` interface |

No whole-slide `.svs` download or OpenSlide installation is required for this demo.

## Run

Follow the [model weight setup](../../weights/README.md), then run from the repository root:

```bash
bash examples/patch_demo/run_patch_demo.sh
```

A successful run prints `Verification Summary (PASS)`. The protein maps, readouts and
`verification_summary.json` are saved in `examples/patch_demo/outputs/`.

Inference time depends on hardware. The release check took approximately 51 seconds per patch on a CPU after model loading.

## Reference files (`reference/`)

* `reference_readouts.csv` — exact reference spatial readouts for both patches
* `tcga_stad_msi_h_patch.maps.npz`, `tcga_stad_mss_patch.maps.npz` — reference `(15, 15, 33)` virtual protein maps
* `tcga_stad_msi_h_patch.preview.png`, `tcga_stad_mss_patch.preview.png` — composite visual previews
