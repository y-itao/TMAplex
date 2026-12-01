#!/usr/bin/env bash
# End-to-end whole-slide inference demo on one open-access TCGA-STAD diagnostic slide (.svs).
set -euo pipefail
UUID=${UUID:-e0a4cd26-126f-4b2d-9db5-2976a4599de1}   # TCGA-HU-A4GN-01Z-00-DX1 (77 MB, MSI-H)
DATA=${DATA:-data/tcga_wsi}
OUT=${OUT:-outputs/wsi_demo}

WEIGHT_ARGS=()
if [[ -n "${WEIGHTS:-}" ]]; then WEIGHT_ARGS=(--weights "$WEIGHTS"); fi

SLIDE=$(python examples/wsi_demo/download_gdc.py --uuid "$UUID" --out "$DATA" | tail -n 1)
tmaplex infer "$SLIDE" --out "$OUT" "${WEIGHT_ARGS[@]}" --png-all
tmaplex readouts "$OUT" --out "$OUT/readouts.csv"
python examples/wsi_demo/show_maps.py "$OUT"/*.maps.npz --out "$OUT/figures"
echo "done: see $OUT"
