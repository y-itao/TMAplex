#!/usr/bin/env python3
"""Quick patch-level TMAplex demo with reference-value verification.

Runs ``tmaplex`` inference and frozen spatial readout extraction on two de-identified,
open-access TCGA-STAD H&E patches (``tcga_stad_msi_h_patch.png`` and ``tcga_stad_mss_patch.png``,
0.4937 um/px, 1024 x 1024 px -> 15 x 15 subregions of 32.5 um) and verifies agreement against
the reference maps and readout table in ``examples/patch_demo/reference/``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tmaplex.cli import main as cli_main  # noqa: E402

PATCH_MPP = 0.4937
KEY_COLS = [
    "n_regions",
    "E-Cadherin__mean",
    "CD8a__mean",
    "CD4__mean",
    "GranzymeB__mean",
    "FOXP3__mean",
    "CD68__mean",
    "Vimentin__mean",
    "cov_r3__CD4__CD8a",
    "cov_r3__GranzymeB__CD8a",
    "dpos__FOXP3__CD4",
    "niche3__edge__niche4",
    "FOXP3_CD8a__ratio",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", help="path to model.safetensors or hf_hub:<owner>/<repo>")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--precision", choices=["bf16", "fp32"], help="default bf16 on GPU, fp32 on CPU")
    ap.add_argument("--out", default=str(HERE / "outputs"), help="output directory")
    a = ap.parse_args()

    patches = sorted((HERE / "patches").glob("*.png"))
    if not patches:
        raise SystemExit(f"no patches found in {HERE / 'patches'}")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    infer_args = ["infer", *[str(p) for p in patches], "--mpp", str(PATCH_MPP),
                  "--out", str(out_dir), "--device", a.device, "--workers", "0", "--overwrite"]
    if a.weights:
        infer_args += ["--weights", a.weights]
    if a.precision:
        infer_args += ["--precision", a.precision]
    rc = cli_main(infer_args)
    if rc != 0:
        return rc

    readout_csv = out_dir / "patch_readouts.csv"
    rc = cli_main(["readouts", str(out_dir), "--out", str(readout_csv)])
    if rc != 0:
        return rc

    got = pd.read_csv(readout_csv).sort_values("slide_id").reset_index(drop=True)
    ref_csv = HERE / "reference" / "reference_readouts.csv"
    if not ref_csv.is_file():
        print(f"[patch_demo] wrote {readout_csv} (no reference CSV yet)")
        return 0

    ref = pd.read_csv(ref_csv).sort_values("slide_id").reset_index(drop=True)
    assert list(got["slide_id"]) == list(ref["slide_id"]), "slide_id mismatch against reference"

    print("\n=== Patch Demo: Inferred vs Reference Key Readouts ===")
    rows_summary = []
    for i, sid in enumerate(got["slide_id"]):
        print(f"\n[{sid}]")
        for col in KEY_COLS:
            gv, rv = float(got.loc[i, col]), float(ref.loc[i, col])
            print(f"  {col:28s}  inferred={gv:9.4f}   reference={rv:9.4f}   |diff|={abs(gv - rv):.5f}")

        g_map = np.load(out_dir / f"{sid}.maps.npz")["pred"].astype(np.float32)
        r_map = np.load(HERE / "reference" / f"{sid}.maps.npz")["pred"].astype(np.float32)
        mask = np.isfinite(g_map) & np.isfinite(r_map)
        pearson_r = float(np.corrcoef(g_map[mask], r_map[mask])[0, 1])
        mean_abs_diff = float(np.abs(g_map[mask] - r_map[mask]).mean())
        max_abs_diff = float(np.abs(g_map[mask] - r_map[mask]).max())
        assert pearson_r > 0.999, f"{sid}: map correlation {pearson_r:.6f} below 0.999"
        assert mean_abs_diff < 0.005, f"{sid}: map mean |diff| {mean_abs_diff:.6f} >= 0.005"
        rows_summary.append({
            "patch": sid,
            "n_regions": int(got.loc[i, "n_regions"]),
            "map_pearson_r_vs_ref": round(pearson_r, 6),
            "map_mean_abs_diff_vs_ref": round(mean_abs_diff, 6),
            "map_max_abs_diff_vs_ref": round(max_abs_diff, 6),
        })

    check_path = out_dir / "verification_summary.json"
    check_path.write_text(json.dumps({"status": "PASS", "patches": rows_summary}, indent=2) + "\n")
    print("\n=== Verification Summary (PASS) ===")
    print(json.dumps(rows_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
