# TMAplex model weights

Download `model.safetensors` (1,966,156,442 bytes, 1.83 GiB) from the
[TMAplex weights folder on Google Drive](https://drive.google.com/drive/folders/1fiZo8yoG_Kf5Y5-3tHovscPnY5mMPpnm?usp=drive_link).
Save it as `weights/model.safetensors` in the cloned repository. Run the commands below from the repository root.

## Verify the download

On macOS, run:

```bash
shasum -a 256 -c weights/SHA256SUMS
```

On Linux, run:

```bash
sha256sum -c weights/SHA256SUMS
```

The expected output is `weights/model.safetensors: OK`.

## Run the patch demo

```bash
bash examples/patch_demo/run_patch_demo.sh
```

The demo predicts protein maps for two TCGA-STAD patches and compares them with the reference maps.
A successful run prints `Verification Summary (PASS)` and writes
`examples/patch_demo/outputs/verification_summary.json`.

To keep the checkpoint elsewhere, set `TMAPLEX_WEIGHTS` to its absolute path or pass the path to
`tmaplex infer` with `--weights`.

## Checkpoint contents

The checkpoint includes the fine-tuned MUSK visual encoder, the TMAplex decoder for the 33 protein
channels and the frozen MUSK layers used to extract window embeddings for TileFuse. For upstream
model terms, see the [MUSK model card](https://huggingface.co/xiangjx/musk).
