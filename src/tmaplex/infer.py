"""Whole-slide and patch inference: H&E image -> 33-protein regional maps (+ window embeddings).

Outputs per slide or patch (``<stem>`` = file name without extension, or ``--name``):

``<stem>.maps.npz``
    pred      (ny, nx, 33) float16  regional predictions, NaN where no window was inferred
    coverage  (ny, nx) uint16       number of windows covering each region (0 = background)
    markers   (33,)                 channel names (order of the last axis of ``pred``)
    mpp, width, height, Wt, Ht, origin, win, halo, cell, stride, n_win, n_skip, model, ...
``<stem>.emb.npz`` (unless ``--embeddings none``)
    cls       (N, 1024) float16     per-window MUSK global embedding
    wy, wx    (N,) int32            resampled (0.5076 um/px) target-window origins
    embedding ``"musk_raw"`` (frozen MUSK) or ``"tmaplex"`` (fine-tuned backbone)
``<stem>.json``                     run metadata (never stores local absolute directory paths)
``<stem>.preview.png``              H&E thumbnail + selected protein maps (``--png``)
``<stem>_maps/<marker>.png``        one image per protein (``--png-all``)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import MODEL_NAME, __version__
from .constants import CELL, HALO, MAX_MPP_RATIO, NC, ORIGIN, STRIDE, TARGET_MPP, WIN
from .params import markers as marker_names
from .slide import open_slide
from .tiling import SlideGrid, crop_window, is_blank, make_grid, read_row, target_window, to_model_input


class _RowDataset:
    """One item = one window row: (ty, non-blank x-origins, input tensor, number of windows)."""

    def __init__(self, path: str, mpp: float | None, grid: SlideGrid, halo: int):
        self.path, self.mpp, self.grid, self.halo = str(path), mpp, grid, int(halo)
        self._slide = None

    def __len__(self) -> int:
        return len(self.grid.rows)

    def __getitem__(self, i: int):
        import torch

        if self._slide is None:
            if torch.utils.data.get_worker_info() is not None:
                try:
                    import cv2

                    cv2.setNumThreads(1)
                except ImportError:
                    pass
                torch.set_num_threads(1)
            self._slide = open_slide(self.path, self.mpp)
        ty = self.grid.rows[i]
        strip = read_row(self._slide, self.grid, ty, self.halo)
        size = WIN + 2 * self.halo
        txs, xs, n_win = [], [], 0
        for tx in self.grid.cols:
            crop = crop_window(strip, tx, self.halo)
            if crop.shape != (size, size, 3):
                continue
            n_win += 1
            if is_blank(target_window(crop, self.halo)):
                continue
            txs.append(tx)
            xs.append(to_model_input(crop))
        x = torch.stack(xs) if xs else torch.zeros((0, 3, 1, 1))
        return int(ty), np.asarray(txs, np.int64), x, n_win


def _identity_collate(batch):
    return batch[0]


def _autocast(device: str, precision: str):
    import contextlib

    import torch

    if precision == "bf16":
        return torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def infer_slide(model, slide_path: str | Path, out_dir: str | Path, *, name: str | None = None,
                mpp: float | None = None, device: str = "cuda", batch: int = 32, workers: int = 4,
                embeddings: str = "raw", precision: str = "bf16", png: bool = True,
                png_all: bool = False, overwrite: bool = False, stride: int = STRIDE,
                model_info: dict | None = None, verbose: bool = True) -> dict:
    """Run TMAplex on one slide or image patch and write ``<stem>.maps.npz`` (+ embeddings, previews)."""
    import torch
    from torch.utils.data import DataLoader

    slide_path = Path(slide_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mi = model_info or {}
    halo = int(mi.get("halo", HALO))
    if stride % CELL or stride > WIN:
        raise ValueError(f"stride must be a multiple of {CELL} and <= {WIN}, got {stride}")

    stem = name or slide_path.stem
    map_path = out_dir / f"{stem}.maps.npz"
    emb_path = out_dir / f"{stem}.emb.npz"
    meta_path = out_dir / f"{stem}.json"
    if map_path.exists() and not overwrite and (embeddings == "none" or emb_path.exists()):
        if verbose:
            print(f"[tmaplex] skip existing {map_path}", flush=True)
        return {"stem": stem, "status": "exists"}
    t0 = time.time()
    with open_slide(slide_path, mpp) as slide:
        info = {"stem": stem, "slide": slide_path.name, "backend": slide.backend,
                "width": int(slide.width), "height": int(slide.height), "mpp": float(slide.mpp),
                "mpp_y": float(slide.mpp_y), "mpp_source": slide.mpp_source}
        if slide.mpp > TARGET_MPP * MAX_MPP_RATIO:
            info.update(status="skipped", reason=f"scan resolution {slide.mpp:.4f} um/px is coarser "
                        f"than {TARGET_MPP} um/px; up-sampling is not supported")
            meta_path.write_text(json.dumps(info, indent=2) + "\n")
            if verbose:
                print(f"[tmaplex] {stem}: {info['reason']}", flush=True)
            return info
        grid = make_grid(slide.width, slide.height, slide.mpp, stride)
        thumb = slide.thumbnail(1024) if png else None
    if grid.ny == 0:
        info.update(status="skipped", reason="slide smaller than one window")
        meta_path.write_text(json.dumps(info, indent=2) + "\n")
        return info
    names = marker_names()
    K = len(names)
    acc = np.zeros((grid.ny, grid.nx, K), np.float64)
    cov = np.zeros((grid.ny, grid.nx), np.float64)
    cls_chunks, wys, wxs = [], [], []
    n_win = n_skip = 0
    ds = _RowDataset(str(slide_path), mpp, grid, halo)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers,
                        collate_fn=_identity_collate,
                        **({"prefetch_factor": 2, "persistent_workers": False} if workers > 0 else {}))
    for ty, txs, x, nw in loader:
        n_win += nw
        n_skip += nw - len(txs)
        cy0 = (ty - ORIGIN) // CELL
        for s in range(0, len(txs), batch):
            xb = x[s:s + batch].to(device, non_blocking=True)
            with torch.no_grad(), _autocast(device, precision):
                p, c = model.forward_all(xb, embeddings)
            p = p.float().cpu().numpy().reshape(-1, K, NC, NC)
            cx = (txs[s:s + batch] - ORIGIN) // CELL
            for b in range(p.shape[0]):
                acc[cy0:cy0 + NC, cx[b]:cx[b] + NC, :] += p[b].transpose(1, 2, 0)
                cov[cy0:cy0 + NC, cx[b]:cx[b] + NC] += 1.0
            if c is not None:
                cls_chunks.append(c.float().cpu().numpy().astype(np.float16))
                wys.extend([ty] * p.shape[0])
                wxs.extend(int(t) for t in txs[s:s + batch])

    with np.errstate(invalid="ignore", divide="ignore"):
        pred = (acc / np.maximum(cov[..., None], 1.0)).astype(np.float32)
    pred[cov == 0] = np.nan
    np.savez_compressed(
        map_path, pred=pred.astype(np.float16), coverage=cov.astype(np.uint16),
        markers=np.array(names), width=np.int32(grid.width), height=np.int32(grid.height),
        mpp=np.float32(grid.mpp), Wt=np.int32(grid.Wt), Ht=np.int32(grid.Ht),
        stride=np.int32(stride), origin=np.int32(ORIGIN), win=np.int32(WIN), halo=np.int32(halo),
        cell=np.int32(CELL), target_mpp=np.float32(TARGET_MPP), stem=np.array(stem), n_win=np.int32(n_win),
        n_skip=np.int32(n_skip), model=np.array(MODEL_NAME), tmaplex_version=np.array(__version__))
    if embeddings != "none":
        cls = np.concatenate(cls_chunks, 0) if cls_chunks else np.zeros((0, 1024), np.float16)
        np.savez_compressed(
            emb_path, cls=cls, wy=np.asarray(wys, np.int32), wx=np.asarray(wxs, np.int32),
            embed=np.int32(cls.shape[1]), origin=np.int32(ORIGIN), win=np.int32(WIN), halo=np.int32(halo),
            cell=np.int32(CELL), stride=np.int32(stride), stem=np.array(stem),
            embedding=np.array("musk_raw" if embeddings == "raw" else "tmaplex"),
            n_win=np.int32(n_win), n_skip=np.int32(n_skip))
    info.update(status="completed", Wt=grid.Wt, Ht=grid.Ht, grid=[grid.ny, grid.nx], stride=stride,
                halo=halo, n_win=n_win, n_skip=n_skip, n_inferred=n_win - n_skip,
                n_regions=int((cov > 0).sum()), embeddings=embeddings, precision=precision,
                device=device, seconds=round(time.time() - t0, 1), tmaplex_version=__version__,
                model=MODEL_NAME, weights=Path(mi["weights"]).name if mi.get("weights") else None,
                outputs={"maps": map_path.name, "embeddings": emb_path.name if embeddings != "none" else None})
    if png or png_all:
        from .viz import save_previews

        info["previews"] = save_previews(map_path, out_dir, thumb=thumb, overview=png, per_marker=png_all)
    meta_path.write_text(json.dumps(info, indent=2) + "\n")
    if verbose:
        print(f"[tmaplex] {stem}: windows={n_win} inferred={n_win - n_skip} grid={grid.ny}x{grid.nx} "
              f"time={info['seconds']}s", flush=True)
    return info
