"""Spatial readouts of TMAplex maps (NumPy/SciPy only).

All readouts are computed on the valid regions of one slide (regions covered
by at least one inferred window), after clipping predictions to [0, 1], and
can then be aggregated to patients with region-count weights.

Slide-level columns
-------------------
n_regions                         number of valid 32.5 um regions
<P>__mean, <P>__p90, <P>__sd       regional mean, 90th percentile and SD of protein P
cov_r3__<A>__<B>                  neighbourhood co-localisation: maps z-scored within the
                                  slide; for every region, its A value times the mean B
                                  value of the surrounding 7x7 window (centre excluded),
                                  symmetrised over (A, B) and averaged over regions;
                                  ``cov_r3__<A>__<A>`` is self-clustering.  (~100 um scale)
dpos__<A>__<B>                    fraction of regions where A and B both exceed the frozen
                                  development-set q80 thresholds (double-positive regions)
PanCK__high_fraction              fraction of regions above the frozen PanCK threshold
niche<k>__fraction                area fraction of frozen niche k (k = 0..5)
niche<i>__edge__niche<j>          fraction of all 4-neighbour region contacts that join
                                  niche i and niche j (niche boundary fractions)
niche<i>__enrichment__niche<j>    the same contact fraction divided by its expectation
                                  under random placement
niche__shannon_normalized         niche diversity (0-1)
immune_dispersion__peri_epithelial_sd
                                  SD of the immune score S=(CD45+CD3e+CD8a)/3 over regions
                                  within 500 um of epithelium (E-cadherin or beta-catenin
                                  above the frozen q75); NaN if fewer than 10 such regions
immune_score__peri_epithelial_mean, n_peri_epithelial_regions
FOXP3_CD8a__ratio                 (mean FOXP3 + 1e-6) / (mean CD8a + 1e-6)
FOXP3_CD8a__log_ratio             natural log of the ratio

Patient level: every slide-level column is averaged across a patient's slides
with weights equal to the number of valid regions; ratio columns are then
recomputed from the patient-level means.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from .constants import REGION_UM
from .params import (epithelium_thresholds, markers as default_markers, niche_dictionary,
                     panck_high_threshold, quantile_thresholds)

ABUNDANCE_STATS = ("mean", "p90", "sd")

DEFAULT_COV_PAIRS = [
    ("CD4", "CD8a"), ("CD3e", "CD4"), ("FOXP3", "CD8a"), ("GranzymeB", "CD8a"), ("PD-1", "CD8a"),
    ("TCF-1", "CD8a"), ("TOX", "CD8a"), ("CD3e", "CD20"), ("CD20", "CD21"), ("CD3e", "CD68"),
    ("HLA-DR", "CD68"), ("HLA-DR", "CD3e"), ("CD68", "CD14"), ("CD68", "SPP1"),
    ("CD68", "E-Cadherin"), ("CD68", "B-Catenin1"), ("SPP1", "SMA"), ("SPP1", "CollagenIV"),
    ("SMA", "CD3e"), ("PanCK", "CD3e"), ("CollagenIV", "CD3e"), ("CD8a", "SMA"),
    ("CD8a", "CollagenIV"), ("E-Cadherin", "B-Catenin1"),
]
DOUBLE_POSITIVE_PAIRS = [("FOXP3", "CD4"), ("GranzymeB", "CD8a"), ("PD-1", "CD8a"),
                         ("TCF-1", "CD4"), ("TOX", "CD8a")]
IMMUNE_SCORE_MARKERS = ("CD45", "CD3e", "CD8a")
PERI_EPITHELIAL_UM = 500.0
MIN_PERI_REGIONS = 10
EPS = 1e-6
COUNT_COLUMNS = ("n_peri_epithelial_regions",)


# ----------------------------------------------------------------------------- IO

def load_map(path: str | Path) -> dict:
    """Load a TMAplex map (``.maps.npz`` or any NPZ with pred/coverage/markers)."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        pred = z["pred"].astype(np.float32)
        coverage = z["coverage"]
        names = z["markers"].astype(str).tolist()
        stem = str(z["stem"]) if "stem" in z.files else None
        mpp = float(z["mpp"]) if "mpp" in z.files else None
    canon = default_markers()
    if names != canon:
        if sorted(names) != sorted(canon):
            raise ValueError(f"{path}: unexpected marker panel")
        pred = pred[..., [names.index(m) for m in canon]]
    if stem is None:
        stem = path.name
        for suf in (".maps.npz", ".npz"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
                break
    return {"pred": pred, "valid": np.asarray(coverage) > 0, "markers": canon, "slide_id": stem,
            "mpp": mpp, "path": str(path)}


def find_maps(inputs: list[str | Path]) -> list[Path]:
    """Expand files/directories into map files (``*.maps.npz``; plain ``*.npz`` maps also accepted)."""
    out: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            found = sorted(p.glob("*.maps.npz"))
            if not found:
                found = sorted(q for q in p.glob("*.npz")
                               if not q.name.endswith((".emb.npz", ".cls.npz")))
            out.extend(found)
        else:
            out.append(p)
    return out


# ------------------------------------------------------------------------ readouts

def _uniform(a: np.ndarray, size) -> np.ndarray:
    from scipy.ndimage import uniform_filter

    return uniform_filter(a, size=size, mode="constant")


def neighbourhood_covariance(x: np.ndarray, valid: np.ndarray, markers: list[str],
                             pairs: list[tuple[str, str]], self_markers: list[str],
                             radii=(3,)) -> dict[str, float]:
    """cov_r(A, B) on within-slide z-scored maps, (2r+1)^2 window without its centre."""
    sel = list(dict.fromkeys(list(self_markers) + [m for p in pairs for m in p]))
    if not sel:
        return {}
    ii = {m: i for i, m in enumerate(sel)}
    # float64 filtering: identical to the published float32 values within ~1e-7 and independent of
    # the NumPy/SciPy version (float32 box filters of some versions drift by up to ~1e-3).
    dt = np.float64
    vals = x[valid][:, [markers.index(m) for m in sel]].astype(dt)
    z = np.zeros((*valid.shape, len(sel)), dt)
    z[valid] = (vals - vals.mean(0)) / np.maximum(vals.std(0), EPS)
    out = {}
    vf = valid.astype(dt)
    for r in radii:
        size = 2 * r + 1
        area = float(size * size)
        den = _uniform(vf, size) * area - valid
        local = (_uniform(z, (size, size, 1)) * area - z) / np.maximum(den[..., None], 1)
        mask = valid & (den > 0)

        def mean(a):
            return float(np.mean(a[mask])) if mask.any() else np.nan

        for m in self_markers:
            i = ii[m]
            out[f"cov_r{r}__{m}__{m}"] = mean(z[..., i] * local[..., i])
        for a, b in pairs:
            i, j = ii[a], ii[b]
            out[f"cov_r{r}__{a}__{b}"] = .5 * mean(z[..., i] * local[..., j] + z[..., j] * local[..., i])
    return out


def niche_readouts(v: np.ndarray, valid: np.ndarray, markers: list[str]) -> tuple[dict, np.ndarray]:
    """Assign valid regions to the six frozen niches; area and contact fractions."""
    dic = niche_dictionary()
    nm = dic["markers"].tolist()
    nx_ = (v[:, [markers.index(m) for m in nm]] - dic["mean"]) / dic["scale"]
    centers = dic["centers"]
    k = len(centers)
    assigned = np.empty(len(nx_), np.int16)
    for s in range(0, len(nx_), 50000):
        b = nx_[s:s + 50000]
        dd = (b * b).sum(1)[:, None] + (centers * centers).sum(1)[None, :] - 2 * b @ centers.T
        assigned[s:s + len(b)] = dd.argmin(1)
    ni = np.full(valid.shape, -1, np.int16)
    ni[valid] = assigned
    frac = np.bincount(assigned, minlength=k) / len(assigned)
    out = {f"niche{i}__fraction": float(frac[i]) for i in range(k)}
    out["niche__shannon_normalized"] = float(-sum(f * np.log(f) for f in frac if f > 0) / np.log(k))
    ec = np.zeros((k, k), np.int64)
    nedge = 0
    for sa, sb in [((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                   ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))]:
        mask = valid[sa] & valid[sb]
        nedge += int(mask.sum())
        a, b = ni[sa][mask], ni[sb][mask]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        ec += np.bincount(lo.astype(np.int64) * k + hi, minlength=k * k).reshape(k, k)
    for i in range(k):
        for j in range(i, k):
            observed = float(ec[i, j] / nedge) if nedge else np.nan
            expected = frac[i] * frac[j] * (1 if i == j else 2)
            out[f"niche{i}__edge__niche{j}"] = observed
            out[f"niche{i}__enrichment__niche{j}"] = observed / (expected + EPS)
    return out, ni


def peri_epithelial_immune(x: np.ndarray, valid: np.ndarray, markers: list[str]) -> dict:
    from scipy.ndimage import distance_transform_edt

    q = epithelium_thresholds()
    e = valid & ((x[..., markers.index("E-Cadherin")] > q["E-Cadherin"]) |
                 (x[..., markers.index("B-Catenin1")] > q["B-Catenin1"]))
    if e.any():
        r = valid & (distance_transform_edt(~e) * REGION_UM <= PERI_EPITHELIAL_UM)
    else:
        r = np.zeros(valid.shape, bool)
    s = np.mean(x[..., [markers.index(m) for m in IMMUNE_SCORE_MARKERS]], axis=-1, dtype=np.float64)
    nr = int(r.sum())
    out = {"n_peri_epithelial_regions": nr, "epithelial_fraction": float(e.sum() / valid.sum()),
           "immune_score__peri_epithelial_mean": np.nan, "immune_dispersion__peri_epithelial_sd": np.nan}
    if nr >= MIN_PERI_REGIONS:
        vals = s[r]
        out["immune_score__peri_epithelial_mean"] = float(vals.mean())
        out["immune_dispersion__peri_epithelial_sd"] = float(vals.std())
    return out


def slide_readouts(pred: np.ndarray, valid: np.ndarray, markers: list[str] | None = None, *,
                   cov_pairs: list[tuple[str, str]] | None = None, all_pairs: bool = False,
                   self_cov: bool = True, radii=(3,)) -> dict[str, float]:
    """All readouts for one slide map ``pred`` (ny, nx, 33) with validity mask ``valid`` (ny, nx)."""
    markers = list(markers or default_markers())
    valid = np.asarray(valid, bool)
    x = np.clip(np.asarray(pred, np.float32), 0, 1)
    finite = np.isfinite(x).all(-1)
    valid = valid & finite
    if not valid.any():
        raise ValueError("map has no valid regions")
    x = np.where(valid[..., None], x, np.float32(0))
    v = x[valid]
    out: dict[str, float] = {"n_regions": int(valid.sum())}
    mu, sd = v.mean(0), v.std(0)
    for i, m in enumerate(markers):
        out[f"{m}__mean"] = float(mu[i])
        out[f"{m}__p90"] = float(np.quantile(v[:, i], .9))
        out[f"{m}__sd"] = float(sd[i])
    pairs = (list(itertools.combinations(markers, 2)) if all_pairs
             else list(cov_pairs if cov_pairs is not None else DEFAULT_COV_PAIRS))
    out.update(neighbourhood_covariance(x, valid, markers, pairs, markers if self_cov else [], radii))
    thr = quantile_thresholds(80)
    for a, b in DOUBLE_POSITIVE_PAIRS:
        both = valid & (x[..., markers.index(a)] > thr[a]) & (x[..., markers.index(b)] > thr[b])
        out[f"dpos__{a}__{b}"] = float(both.sum() / valid.sum())
    out["PanCK__high_fraction"] = float((valid & (x[..., markers.index("PanCK")] > panck_high_threshold())).sum()
                                        / valid.sum())
    niches, _ = niche_readouts(v, valid, markers)
    out.update(niches)
    out.update(peri_epithelial_immune(x, valid, markers))
    add_ratios(out)
    return out


def add_ratios(d: dict) -> dict:
    f, c = d.get("FOXP3__mean"), d.get("CD8a__mean")
    if f is not None and c is not None and np.isfinite(f) and np.isfinite(c):
        d["FOXP3_CD8a__ratio"] = float((f + EPS) / (c + EPS))
        d["FOXP3_CD8a__log_ratio"] = float(np.log((f + EPS) / (c + EPS)))
    else:
        d["FOXP3_CD8a__ratio"] = d["FOXP3_CD8a__log_ratio"] = np.nan
    return d


def niche_label_map(pred: np.ndarray, valid: np.ndarray, markers: list[str] | None = None) -> np.ndarray:
    """(ny, nx) int16 map of frozen niche labels (-1 = background)."""
    markers = list(markers or default_markers())
    x = np.clip(np.asarray(pred, np.float32), 0, 1)
    valid = np.asarray(valid, bool) & np.isfinite(x).all(-1)
    _, ni = niche_readouts(x[valid], valid, markers)
    return ni


def map_readouts(path: str | Path, **kw) -> dict:
    m = load_map(path)
    r = slide_readouts(m["pred"], m["valid"], m["markers"], **kw)
    return {"slide_id": m["slide_id"], **r}


# --------------------------------------------------------------------- aggregation

def aggregate(slide_table, group_col: str = "patient_id"):
    """Region-weighted patient-level readouts from a slide-level table (pandas DataFrame)."""
    import pandas as pd

    id_cols = {"slide_id", group_col, "n_regions"}
    feats = [c for c in slide_table.columns if c not in id_cols and np.issubdtype(slide_table[c].dtype, np.number)]
    rows = []
    for g, t in slide_table.groupby(group_col, sort=True):
        w = t["n_regions"].to_numpy(float)[:, None]
        v = t[feats].to_numpy(float)
        fin = np.isfinite(v)
        den = (fin * w).sum(0)
        num = (np.where(fin, v, 0) * w).sum(0)
        avg = np.divide(num, den, out=np.full(len(feats), np.nan), where=den > 0)
        r = {group_col: g, "n_slides": len(t), "n_regions": int(t["n_regions"].sum()),
             "slide_ids": ";".join(map(str, t["slide_id"]))}
        r.update(dict(zip(feats, avg)))
        for c in COUNT_COLUMNS:
            if c in t:
                r[c] = int(np.nansum(t[c].to_numpy(float)))
        add_ratios(r)
        rows.append(r)
    return pd.DataFrame(rows)


def abundance_columns(markers: list[str] | None = None) -> list[str]:
    """The 99 patient-level abundance features (mean, p90, SD per protein; marker-major order)."""
    return [f"{m}__{s}" for m in (markers or default_markers()) for s in ABUNDANCE_STATS]
