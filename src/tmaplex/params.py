"""Access to the frozen CODEX-calibrated parameters shipped with TMAplex.

* ``markers.json``         - the 33 protein channels in model output order
* ``thresholds.json``      - development-set CODEX quantile thresholds
* ``niche_dictionary.npz`` - the six frozen spatial niches (k-means centres on
                             z-scored 14-lineage-protein profiles of real CODEX)
* ``niche_centers.csv``    - the same centres on the original intensity scale
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"


@lru_cache(maxsize=None)
def _json(name: str) -> dict:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def markers() -> list[str]:
    """The 33 channel names in model output order."""
    return list(_json("markers.json")["markers"])


def display_names() -> dict[str, str]:
    return dict(_json("markers.json")["display_names"])


def thresholds() -> dict:
    return _json("thresholds.json")


def quantile_thresholds(q: str | int = 80) -> dict[str, float]:
    """Development-set regional quantile thresholds (q in {75, 80, 90})."""
    return {k: float(v) for k, v in thresholds()["regional_quantiles"]["values"][str(q)].items()}


def epithelium_thresholds() -> dict[str, float]:
    return {k: float(v) for k, v in thresholds()["epithelium"]["values"].items()}


def panck_high_threshold() -> float:
    return float(thresholds()["panck_high"]["values"]["PanCK"])


@lru_cache(maxsize=None)
def niche_dictionary() -> dict[str, np.ndarray]:
    """Frozen niche dictionary: ``markers`` (14), ``mean``/``scale`` (z-scoring), ``centers`` (6 x 14)."""
    with np.load(DATA_DIR / "niche_dictionary.npz", allow_pickle=False) as z:
        d = {k: z[k].copy() for k in z.files}
    d["markers"] = d["markers"].astype(str)
    assert d["centers"].shape == (6, len(d["markers"]))
    return d


NICHE_MARKERS = ["CD3e", "CD4", "CD8a", "CD68", "CD14", "CD20", "CD21", "CD79a",
                 "E-Cadherin", "B-Catenin1", "CD45", "CD45RO", "CD34", "TCF-1"]
