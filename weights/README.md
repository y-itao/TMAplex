# Using a local TMAplex checkpoint

Inference on new H&E images requires the complete TMAplex checkpoint. The public code release
includes reference maps and processed TCGA-STAD data. The complete checkpoint contains MUSK
parameters and is outside this release. The upstream MUSK checkpoint alone does not include the
trained TMAplex decoder or fine-tuned encoder blocks. See the [MUSK model terms](https://huggingface.co/xiangjx/musk).

If you already have authorized access to a complete TMAplex checkpoint, pass its path with
`--weights`, set `TMAPLEX_WEIGHTS`, or place the file at `weights/model.safetensors`:

```bash
export TMAPLEX_WEIGHTS=/path/to/model.safetensors
bash examples/patch_demo/run_patch_demo.sh
```

The full checkpoint used for the reference run has SHA-256
`0ab42399c4dee1a9ca6940fcd3848d527647e5f8dd524023c80616d00358dc9a`.

## Standalone completeness

Unlike split backbone/head checkpoints, `model.safetensors` contains **100% of the parameters** needed
for TMAplex inference and downstream **TileFuse** feature extraction in a single file:

* Full visual encoder backbone (`visual.*`: frozen blocks `0–17` + fine-tuned blocks `18–23` and `LayerNorm`)
* TMAplex decoder head (`head.*`: 4-layer token pyramid `[blocks 6, 12, 18, 24]`, halo-aware token convolutions, 33 global and subregion-conditioned protein queries, inter-subregion mixing, linear readout, and `33 × 33` co-expression residual)
* Frozen top visual blocks (`raw_layers.*`, `raw_layer_norm.*`) for extracting raw MUSK window embeddings (`--embeddings raw`, used by `TileFuse`) in a single shared-trunk forward pass.
