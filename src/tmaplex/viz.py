"""PNG previews of TMAplex maps (matplotlib, headless)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .params import display_names

PREVIEW_MARKERS = ["PanCK", "E-Cadherin", "Ki67", "CD45", "CD3e", "CD4", "CD8a", "FOXP3",
                   "CD20", "CD68", "SMA"]


def _scale(a: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    v = a[valid & np.isfinite(a)]
    if v.size == 0:
        return 0.0, 1.0
    hi = float(np.quantile(np.clip(v, 0, 1), 0.99))
    return 0.0, max(hi, 1e-3)


def save_previews(map_path: str | Path, out_dir: str | Path, thumb: np.ndarray | None = None,
                  overview: bool = True, per_marker: bool = False,
                  markers_to_show: list[str] | None = None) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    map_path, out_dir = Path(map_path), Path(out_dir)
    with np.load(map_path, allow_pickle=False) as z:
        pred = z["pred"].astype(np.float32)
        valid = z["coverage"] > 0
        names = z["markers"].astype(str).tolist()
        stem = str(z["stem"]) if "stem" in z.files else map_path.name.split(".")[0]
    disp = display_names()
    cmap = matplotlib.colormaps["magma"].copy()
    cmap.set_bad("white")
    written = {}
    if overview:
        show = [m for m in (markers_to_show or PREVIEW_MARKERS) if m in names]
        n = len(show) + (1 if thumb is not None else 0)
        ncol = 4
        nrow = int(np.ceil(n / ncol))
        h, w = pred.shape[:2]
        aspect = h / max(w, 1)
        fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 3.0, nrow * 3.0 * min(max(aspect, 0.4), 2.5) + 0.4),
                                 squeeze=False)
        k = 0
        if thumb is not None:
            axes.flat[0].imshow(thumb)
            axes.flat[0].set_title("H&E", fontsize=9)
            k = 1
        for m in show:
            a = pred[..., names.index(m)].copy()
            a[~valid] = np.nan
            lo, hi = _scale(a, valid)
            ax = axes.flat[k]
            ax.imshow(np.ma.masked_invalid(a), cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_title(f"{disp.get(m, m)} (0-{hi:.2f})", fontsize=9)
            k += 1
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
            if not ax.images:
                ax.axis("off")
        short = stem if len(stem) <= 40 else stem[:40] + "..."
        fig.suptitle(f"{short}\nTMAplex virtual protein maps (32.5 um regions)", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        p = out_dir / f"{stem}.preview.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        written["overview"] = p.name
    if per_marker:
        d = out_dir / f"{stem}_maps"
        d.mkdir(exist_ok=True)
        for i, m in enumerate(names):
            a = pred[..., i].copy()
            a[~valid] = np.nan
            lo, hi = _scale(a, valid)
            rgba = cmap(np.clip((np.nan_to_num(a, nan=-1) - lo) / (hi - lo), 0, 1))
            rgba[~valid] = 1.0
            img = (rgba[..., :3] * 255).astype(np.uint8)
            img = np.repeat(np.repeat(img, 4, axis=0), 4, axis=1)
            plt.imsave(d / f"{m}.png", img)
        written["per_marker_dir"] = d.name
    return written
