#!/usr/bin/env python3
"""Plot TMAplex maps of a slide: selected proteins, the six frozen niches, and readout highlights.

    python examples/tcga_demo/show_maps.py outputs/tcga_demo/<slide>.maps.npz --out outputs/tcga_demo/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from tmaplex.params import display_names, quantile_thresholds  # noqa: E402
from tmaplex.readouts import load_map, niche_label_map, slide_readouts  # noqa: E402

SHOW = ["PanCK", "E-Cadherin", "Ki67", "CD3e", "CD4", "CD8a", "FOXP3", "CD20", "CD68", "SMA"]
NICHE_COLORS = ["#d9d9d9", "#e6550d", "#3182bd", "#31a354", "#756bb1", "#fdae6b"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("maps", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    disp = display_names()
    for path in a.maps:
        m = load_map(path)
        pred, valid, names = m["pred"], m["valid"], m["markers"]
        x = np.clip(pred, 0, 1)
        r = slide_readouts(pred, valid, names)
        fig, axes = plt.subplots(3, 5, figsize=(16, 10))
        for ax, mk in zip(axes.flat, SHOW):
            a2 = np.where(valid, x[..., names.index(mk)], np.nan)
            hi = max(float(np.nanquantile(a2, .99)), 1e-3)
            ax.imshow(a2, cmap="magma", vmin=0, vmax=hi, interpolation="nearest")
            ax.set_title(f"{disp.get(mk, mk)}  mean {r[mk + '__mean']:.3f}", fontsize=9)
        ni = niche_label_map(pred, valid, names).astype(float)
        ni[~valid] = np.nan
        axes.flat[10].imshow(ni, cmap=ListedColormap(NICHE_COLORS), vmin=-0.5, vmax=5.5, interpolation="nearest")
        axes.flat[10].set_title("frozen niches 0-5", fontsize=9)
        from matplotlib.patches import Patch

        axes.flat[10].legend(handles=[Patch(color=c, label=f"niche {k}") for k, c in enumerate(NICHE_COLORS)],
                             fontsize=6, loc="lower left", frameon=False, ncol=2)
        thr = quantile_thresholds(80)
        both = valid & (x[..., names.index("CD4")] > thr["CD4"]) & (x[..., names.index("CD8a")] > thr["CD8a"])
        show = np.where(valid, 0.25, np.nan)
        show[both] = 1.0
        axes.flat[11].imshow(show, cmap="Greens", vmin=0, vmax=1, interpolation="nearest")
        axes.flat[11].set_title(f"CD4+CD8a+ regions (q80)  cov_r3 {r['cov_r3__CD4__CD8a']:.3f}", fontsize=9)
        fox = np.where(valid, x[..., names.index("FOXP3")] - x[..., names.index("CD8a")], np.nan)
        axes.flat[12].imshow(fox, cmap="coolwarm", vmin=-0.5, vmax=0.5, interpolation="nearest")
        axes.flat[12].set_title(f"FOXP3 - CD8a   ratio {r['FOXP3_CD8a__ratio']:.2f}", fontsize=9)
        txt = "\n".join([f"regions: {r['n_regions']}",
                         f"niche 3-4 contact: {r['niche3__edge__niche4']:.4f}",
                         f"immune dispersion: {r['immune_dispersion__peri_epithelial_sd']:.4f}",
                         f"FOXP3+CD4+ fraction: {r['dpos__FOXP3__CD4']:.4f}",
                         f"GzmB+CD8a+ fraction: {r['dpos__GranzymeB__CD8a']:.4f}"])
        axes.flat[13].text(0.02, 0.5, txt, fontsize=10, va="center", family="monospace")
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
        axes.flat[13].axis("off")
        axes.flat[14].axis("off")
        fig.suptitle(f"{m['slide_id']}: TMAplex virtual protein maps (32.5 um regions)")
        fig.tight_layout()
        dest = out / f"{m['slide_id']}.maps_overview.png"
        fig.savefig(dest, dpi=120)
        plt.close(fig)
        print(dest)


if __name__ == "__main__":
    main()
