"""Whole-slide image access with a single ``read_region`` contract.

``open_slide(path)`` returns an object with ``width``, ``height`` (level-0
pixels), ``mpp`` (um / pixel, x), ``mpp_y``, ``mpp_source`` and
``read_region(x, y, w, h) -> uint8 RGB (h, w, 3)`` at level 0.

Backends
--------
* OpenSlide (``openslide-python``) for every format it supports (Aperio .svs,
  Hamamatsu, Leica, MIRAX, generic tiled TIFF, ...).
* A plain-image fallback (PIL / tifffile) for small RGB images such as PNG,
  JPEG or untiled TIFF crops.  These carry no reliable resolution, so ``mpp``
  must be given explicitly.

Resolution (um / pixel) is resolved in this order:
1. ``mpp`` passed by the user;
2. ``openslide.mpp-x`` / ``openslide.mpp-y``;
3. an ``MPP = <value>`` field in the slide properties (Aperio description);
4. objective power exactly "40" or "20" (0.25 / 0.50 um / px);
5. TIFF X/YResolution with a centimetre or inch unit;
6. a numeric objective power or ``AppMag`` (10 / magnification).
Values from steps 5-6 are accepted only within 0.2-0.6 um / px.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np


def _rgba_to_rgb(a: np.ndarray) -> np.ndarray:
    """Drop alpha; fully or partly transparent pixels are composited on white."""
    if a.ndim == 2:
        return np.repeat(a[..., None], 3, axis=-1).astype(np.uint8)
    if a.shape[-1] == 4:
        alpha = a[..., 3:4]
        rgb = a[..., :3]
        if alpha.min() < 255:
            f = alpha.astype(np.float32) / 255.0
            rgb = (rgb.astype(np.float32) * f + 255.0 * (1.0 - f)).round().astype(np.uint8)
        return np.ascontiguousarray(rgb)
    return np.ascontiguousarray(a[..., :3])


def _primary_mpp(props) -> tuple[float | None, float | None, str]:
    mx = props.get("openslide.mpp-x")
    my = props.get("openslide.mpp-y")
    if mx is not None:
        return float(mx), float(my) if my is not None else float(mx), "openslide.mpp"
    blob = " ".join(str(props.get(k, "")) for k in props)
    m = re.search(r"MPP\s*=\s*([0-9.]+)", blob, re.I)
    if m:
        v = float(m.group(1))
        return v, float(my) if my is not None else v, "description_mpp"
    mag = props.get("openslide.objective-power")
    if mag == "40":
        return 0.25, 0.25, "objective_power_40"
    if mag == "20":
        return 0.50, 0.50, "objective_power_20"
    return None, None, "none"


def _fallback_mpp(props) -> tuple[float | None, float | None, str]:
    unit = str(props.get("tiff.ResolutionUnit", "")).lower()
    xr, yr = props.get("tiff.XResolution"), props.get("tiff.YResolution")
    if xr and unit in ("centimeter", "inch"):
        f = 1e4 if unit == "centimeter" else 25400.0
        mx = f / float(xr)
        my = f / float(yr) if yr else mx
        return mx, my, f"tiff_resolution_{unit}"
    obj = props.get("openslide.objective-power") or props.get("aperio.AppMag")
    if obj is None:
        m = re.search(r"AppMag\s*=\s*([0-9.]+)", str(props.get("tiff.ImageDescription", "")), re.I)
        obj = m.group(1) if m else None
    if obj is not None:
        try:
            mag = float(obj)
        except ValueError:
            mag = 0.0
        if mag > 0:
            return 10.0 / mag, 10.0 / mag, f"objective_power_{obj}"
    return None, None, "none"


def resolve_mpp(props, user_mpp: float | None = None) -> tuple[float, float, str]:
    """Resolve the level-0 resolution of a slide from its OpenSlide properties."""
    if user_mpp is not None:
        return float(user_mpp), float(user_mpp), "user"
    mx, my, src = _primary_mpp(props)
    if mx is not None:
        return mx, my, src
    mx, my, src = _fallback_mpp(props)
    if mx is None or not (0.2 <= mx <= 0.6):
        raise ValueError(f"no usable resolution in slide metadata ({src}, {mx}); pass --mpp")
    return float(mx), float(my), src


class OpenSlideWSI:
    backend = "openslide"

    def __init__(self, path: str | Path, mpp: float | None = None):
        import openslide  # lazy: optional dependency

        self.path = Path(path)
        self._s = openslide.OpenSlide(str(self.path))
        self.width, self.height = self._s.dimensions
        try:
            self.mpp, self.mpp_y, self.mpp_source = resolve_mpp(self._s.properties, mpp)
        except ValueError:
            self._s.close()
            raise
        self.properties = dict(self._s.properties)

    def read_region(self, x: int, y: int, w: int, h: int) -> np.ndarray:
        im = self._s.read_region((int(x), int(y)), 0, (int(w), int(h)))
        return _rgba_to_rgb(np.asarray(im))

    def thumbnail(self, max_side: int = 1024) -> np.ndarray:
        im = self._s.get_thumbnail((max_side, max_side))
        return _rgba_to_rgb(np.asarray(im))

    def close(self) -> None:
        self._s.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class ImageWSI:
    """In-memory RGB image (PNG/JPEG/TIFF) with a user-supplied resolution."""

    backend = "image"

    def __init__(self, path: str | Path, mpp: float | None = None, array: np.ndarray | None = None):
        if mpp is None:
            raise ValueError("plain images carry no reliable resolution; pass --mpp (um/pixel)")
        self.path = Path(path) if path is not None else Path("<array>")
        if array is None:
            array = self._load(self.path)
        self._a = _rgba_to_rgb(np.asarray(array))
        self.height, self.width = self._a.shape[:2]
        self.mpp = self.mpp_y = float(mpp)
        self.mpp_source = "user"
        self.properties = {}

    @staticmethod
    def _load(path: Path) -> np.ndarray:
        if path.suffix.lower() in (".tif", ".tiff"):
            try:
                import tifffile

                return tifffile.imread(str(path))
            except ImportError:
                pass
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            return np.asarray(im.convert("RGBA"))

    def read_region(self, x: int, y: int, w: int, h: int) -> np.ndarray:
        out = np.zeros((int(h), int(w), 3), np.uint8)
        y0, x0 = max(int(y), 0), max(int(x), 0)
        y1, x1 = min(int(y) + int(h), self.height), min(int(x) + int(w), self.width)
        if y1 > y0 and x1 > x0:
            out[y0 - int(y):y1 - int(y), x0 - int(x):x1 - int(x)] = self._a[y0:y1, x0:x1]
        return out

    def thumbnail(self, max_side: int = 1024) -> np.ndarray:
        s = max(self.width, self.height) / float(max_side)
        if s <= 1:
            return self._a.copy()
        import cv2

        return cv2.resize(self._a, (max(1, int(self.width / s)), max(1, int(self.height / s))),
                          interpolation=cv2.INTER_AREA)

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def open_slide(path: str | Path, mpp: float | None = None):
    """Open a slide with OpenSlide, or as a plain image when OpenSlide cannot read it."""
    path = Path(path)
    if path.suffix.lower() in _IMAGE_SUFFIXES:
        return ImageWSI(path, mpp)
    try:
        return OpenSlideWSI(path, mpp)
    except ImportError:
        if mpp is None:
            raise ImportError("openslide-python is required for whole-slide formats "
                              "(pip install openslide-python openslide-bin)")
        return ImageWSI(path, mpp)
    except Exception as exc:  # OpenSlideUnsupportedFormatError and friends
        if type(exc).__name__.startswith("OpenSlide") and mpp is not None:
            return ImageWSI(path, mpp)
        raise
