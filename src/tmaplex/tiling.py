"""Window grid, halo-context strips and model-input preprocessing for whole-slide inference.

Geometry (resampled 0.5076 um/px frame):

* target windows of 192 x 192 px start at (32, 32) and step by 192 px (non-overlapping);
* each target window is split into 3 x 3 subregions of 64 px (~32.5 um); region (iy, ix) of the
  output map covers resampled pixels ``[32 + 64*iy, 32 + 64*(iy+1)) x [32 + 64*ix, 32 + 64*(ix+1))``;
* the model receives the window plus a symmetric 32 px context halo on every side (256 x 256 px),
  reflect-padded (OpenCV ``BORDER_REFLECT_101``) where the halo leaves the slide.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import (BLANK_MAX_STD, BLANK_MIN_MEAN, CELL, CROP_SIZE, HALO, INPUT_SIZE, NC, ORIGIN,
                        PIXEL_MEAN, PIXEL_STD, STRIDE, TARGET_MPP, WIN)


@dataclass(frozen=True)
class SlideGrid:
    width: int          # level-0 width
    height: int         # level-0 height
    mpp: float          # level-0 um / px
    Wt: int             # resampled width
    Ht: int             # resampled height
    rows: tuple         # window-row origins (resampled y)
    cols: tuple         # window-column origins (resampled x)
    ny: int             # region-grid rows
    nx: int             # region-grid cols
    stride: int = STRIDE

    @property
    def n_windows(self) -> int:
        return len(self.rows) * len(self.cols)


def make_grid(width: int, height: int, mpp: float, stride: int = STRIDE) -> SlideGrid:
    Wt = int(round(width * mpp / TARGET_MPP))
    Ht = int(round(height * mpp / TARGET_MPP))
    rows = tuple(range(ORIGIN, Ht - WIN + 1, stride))
    cols = tuple(range(ORIGIN, Wt - WIN + 1, stride))
    if rows and cols:
        ny = (rows[-1] + WIN - ORIGIN) // CELL
        nx = (cols[-1] + WIN - ORIGIN) // CELL
    else:
        ny = nx = 0
    return SlideGrid(int(width), int(height), float(mpp), Wt, Ht, rows, cols, ny, nx, int(stride))


def read_row(slide, grid: SlideGrid, ty: int, halo: int = HALO) -> np.ndarray:
    """Resampled, reflect-padded RGB strip (WIN + 2*halo, Wt + 2*halo, 3) for the window row at ty."""
    import cv2

    y_top, y_bot = ty - halo, ty + WIN + halo
    pad_t, pad_b = max(0, -y_top), max(0, y_bot - grid.Ht)
    yt0, yt1 = max(0, y_top), min(grid.Ht, y_bot)
    scale = TARGET_MPP / slide.mpp
    ny0 = max(int(np.floor(yt0 * scale)), 0)
    ny1 = min(int(np.ceil(yt1 * scale)), slide.height)
    strip = slide.read_region(0, ny0, slide.width, max(1, ny1 - ny0))
    strip = cv2.resize(strip, (grid.Wt, yt1 - yt0), interpolation=cv2.INTER_AREA)
    if halo == 0 and pad_t == 0 and pad_b == 0:
        return strip
    return cv2.copyMakeBorder(strip, pad_t, pad_b, halo, halo, cv2.BORDER_REFLECT_101)


def crop_window(strip: np.ndarray, tx: int, halo: int = HALO) -> np.ndarray:
    """Model crop (WIN + 2*halo square) of the window starting at resampled column tx."""
    return strip[:, tx:tx + WIN + 2 * halo]


def target_window(crop: np.ndarray, halo: int = HALO) -> np.ndarray:
    """Central WIN x WIN target window of a halo crop."""
    return crop[halo:halo + WIN, halo:halo + WIN]


def is_blank(window: np.ndarray) -> bool:
    """Glass-background rule on a 192 x 192 target window (pass ``target_window(crop)``)."""
    return float(window.std()) < BLANK_MAX_STD and float(window.mean()) > BLANK_MIN_MEAN


def to_model_input(crop_u8: np.ndarray):
    """(192 + 2*halo)^2 x 3 uint8 crop -> normalised 3 x 384 x 384 float32 tensor."""
    import torch

    x = torch.from_numpy(np.ascontiguousarray(crop_u8)).permute(2, 0, 1).float().div_(255.0)
    x = torch.nn.functional.interpolate(
        x.unsqueeze(0), size=(INPUT_SIZE, INPUT_SIZE), mode="bicubic", antialias=True,
        align_corners=False).squeeze(0).clamp_(0.0, 1.0)
    return x.sub_(PIXEL_MEAN).div_(PIXEL_STD)


def region_origin(iy: int, ix: int) -> tuple[int, int]:
    """Resampled-pixel (y, x) of the top-left corner of region (iy, ix)."""
    return ORIGIN + CELL * iy, ORIGIN + CELL * ix


def window_region_index(wy: np.ndarray, wx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Top-left region index of windows whose resampled origins are (wy, wx)."""
    return (np.asarray(wy, np.int64) - ORIGIN) // CELL, (np.asarray(wx, np.int64) - ORIGIN) // CELL


def window_protein_vectors(pred: np.ndarray, coverage: np.ndarray, wy: np.ndarray,
                           wx: np.ndarray) -> np.ndarray:
    """Mean predicted 33-protein vector over the valid 3x3 subregions of each window (TileFuse input)."""
    h, w, k = pred.shape
    cy0, cx0 = window_region_index(wy, wx)
    pred_f = np.nan_to_num(np.asarray(pred, np.float32), nan=0.0)
    valid = np.asarray(coverage) > 0
    acc = np.zeros((len(cy0), k), np.float32)
    cnt = np.zeros((len(cy0), 1), np.float32)
    for dy in range(NC):
        for dx in range(NC):
            yy, xx = cy0 + dy, cx0 + dx
            inb = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            yy2, xx2 = np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)
            m = inb & valid[yy2, xx2]
            if m.any():
                acc[m] += pred_f[yy2[m], xx2[m]]
                cnt[m] += 1
    return acc / np.maximum(cnt, 1.0)


__all__ = ["SlideGrid", "make_grid", "read_row", "crop_window", "target_window", "is_blank",
           "to_model_input", "region_origin", "window_region_index", "window_protein_vectors",
           "CROP_SIZE"]
