"""CPU smoke tests that require only NumPy/SciPy/pandas (no PyTorch or OpenSlide)."""
from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tmaplex import MODEL_NAME, __version__, params, readouts  # noqa: E402
from tmaplex.constants import CELL, ORIGIN, TARGET_MPP, WIN  # noqa: E402
from tmaplex.tiling import make_grid, window_protein_vectors  # noqa: E402

M = params.markers()


def synthetic_map(ny=24, nx=30, seed=0, hole=True):
    rng = np.random.default_rng(seed)
    pred = rng.random((ny, nx, 33)).astype(np.float32) * 0.6
    valid = np.ones((ny, nx), bool)
    if hole:
        valid[:3, :] = False
        valid[10:13, 5:9] = False
    pred[~valid] = np.nan
    return pred, valid


def test_package_metadata_and_frozen_parameters():
    assert __version__ == "1.0.0" and MODEL_NAME == "TMAplex"
    assert len(M) == 33 and len(set(M)) == 33
    for q in (75, 80, 90):
        t = params.quantile_thresholds(q)
        assert set(t) == set(M)
    assert params.quantile_thresholds(75)["CD8a"] < params.quantile_thresholds(80)["CD8a"] < \
        params.quantile_thresholds(90)["CD8a"]
    d = params.niche_dictionary()
    assert d["centers"].shape == (6, 14) and d["mean"].shape == (14,) and d["scale"].shape == (14,)
    assert d["markers"].tolist() == params.NICHE_MARKERS
    digest = hashlib.sha256((params.DATA_DIR / "niche_dictionary.npz").read_bytes()).hexdigest()
    assert digest == "14c419fecc17f9d76a7d48224f06c6a3abfc55b01455966374bd9d3b1a4f31a6"
    e = params.epithelium_thresholds()
    assert e["E-Cadherin"] == params.quantile_thresholds(75)["E-Cadherin"]


def test_covariance_matches_bruteforce():
    pred, valid = synthetic_map(9, 11)
    x = np.clip(np.nan_to_num(pred), 0, 1)
    pairs = [("CD4", "CD8a"), ("FOXP3", "CD8a")]
    got = readouts.neighbourhood_covariance(x, valid, M, pairs, ["CD4", "CD8a"], radii=(3,))
    v = x[valid]
    z = np.zeros_like(x)
    z[valid] = (v - v.mean(0)) / v.std(0)
    yy, xx = np.indices(valid.shape)
    a, b = [], []
    for y, c in np.argwhere(valid):
        m = valid & (abs(yy - y) <= 3) & (abs(xx - c) <= 3)
        m[y, c] = False
        a.append(z[y, c])
        b.append(z[m].mean(0))
    a, b = np.stack(a), np.stack(b)
    i, j, f = M.index("CD4"), M.index("CD8a"), M.index("FOXP3")
    assert np.isclose(got["cov_r3__CD4__CD4"], np.mean(a[:, i] * b[:, i]), atol=2e-6)
    assert np.isclose(got["cov_r3__CD4__CD8a"], .5 * np.mean(a[:, i] * b[:, j] + a[:, j] * b[:, i]), atol=2e-6)
    assert np.isclose(got["cov_r3__FOXP3__CD8a"], .5 * np.mean(a[:, f] * b[:, j] + a[:, j] * b[:, f]), atol=2e-6)


def test_constant_map_and_mask_invariance():
    pred, valid = synthetic_map()
    r1 = readouts.slide_readouts(pred, valid, M)
    other = pred.copy()
    other[~valid] = 0.9
    r2 = readouts.slide_readouts(other, valid, M)
    for k in r1:
        assert np.isclose(r1[k], r2[k], equal_nan=True), k
    const = np.full_like(pred, 0.25)
    r3 = readouts.slide_readouts(const, valid, M)
    assert abs(r3["cov_r3__CD4__CD8a"]) < 1e-9 and abs(r3["CD4__sd"]) < 1e-9


def test_niches_and_double_positive():
    pred, valid = synthetic_map()
    r = readouts.slide_readouts(pred, valid, M)
    assert abs(sum(r[f"niche{k}__fraction"] for k in range(6)) - 1) < 1e-9
    assert abs(sum(v for k, v in r.items() if "__edge__" in k) - 1) < 1e-9
    assert 0 <= r["niche__shannon_normalized"] <= 1
    x = np.zeros((10, 10, 33), np.float32)
    v = np.ones((10, 10), bool)
    thr = params.quantile_thresholds(80)
    x[:5, :, M.index("FOXP3")] = thr["FOXP3"] + 0.01
    x[:, :4, M.index("CD4")] = thr["CD4"] + 0.01
    x[:, :, M.index("E-Cadherin")] = 0.9
    r = readouts.slide_readouts(x, v, M)
    assert np.isclose(r["dpos__FOXP3__CD4"], 0.2)
    assert r["dpos__GranzymeB__CD8a"] == 0


def test_peri_epithelial_dispersion():
    ny, nx = 40, 40
    x = np.zeros((ny, nx, 33), np.float32)
    v = np.ones((ny, nx), bool)
    x[:5, :, M.index("E-Cadherin")] = 0.9
    for m in ("CD45", "CD3e", "CD8a"):
        x[:, :, M.index(m)] = np.linspace(0, 1, nx)[None, :]
    r = readouts.slide_readouts(x, v, M)
    reach = int(np.floor(500 / (CELL * TARGET_MPP)))
    assert r["n_peri_epithelial_regions"] == (5 + reach) * nx
    assert np.isclose(r["immune_dispersion__peri_epithelial_sd"], np.linspace(0, 1, nx).std(), atol=1e-6)
    x[:5, :, M.index("E-Cadherin")] = 0
    r = readouts.slide_readouts(x, v, M)
    assert np.isnan(r["immune_dispersion__peri_epithelial_sd"])


def test_aggregation_and_ratio():
    import pandas as pd

    t = pd.DataFrame({"slide_id": ["a", "b", "c"], "patient_id": ["p1", "p1", "p2"],
                      "n_regions": [100, 300, 50], "CD8a__mean": [0.1, 0.3, 0.2],
                      "FOXP3__mean": [0.2, 0.2, np.nan], "cov_r3__CD4__CD8a": [np.nan, 0.5, 0.1]})
    p = readouts.aggregate(t, "patient_id").set_index("patient_id")
    assert np.isclose(p.loc["p1", "CD8a__mean"], (0.1 * 100 + 0.3 * 300) / 400)
    assert np.isclose(p.loc["p1", "cov_r3__CD4__CD8a"], 0.5)
    assert np.isclose(p.loc["p1", "FOXP3_CD8a__ratio"], (0.2 + 1e-6) / (0.25 + 1e-6))
    assert np.isnan(p.loc["p2", "FOXP3_CD8a__ratio"]) and p.loc["p1", "n_regions"] == 400


def test_grid_geometry_and_window_vectors():
    g = make_grid(width=5000, height=3000, mpp=0.25)
    assert g.Wt == round(5000 * 0.25 / TARGET_MPP) and g.rows[0] == ORIGIN and g.cols[0] == ORIGIN
    assert all(b - a == WIN for a, b in zip(g.cols, g.cols[1:]))
    assert g.ny == (g.rows[-1] + WIN - ORIGIN) // CELL and g.nx == len(g.cols) * 3
    pred = np.random.default_rng(1).random((6, 9, 33)).astype(np.float32)
    cov = np.ones((6, 9), np.uint16)
    cov[0, 0] = 0
    p = window_protein_vectors(pred, cov, np.array([32, 224]), np.array([32, 416]))
    assert np.allclose(p[0], pred[:3, :3].reshape(9, 33)[1:].mean(0), atol=1e-6)
    assert np.allclose(p[1], pred[3:6, 6:9].reshape(9, 33).mean(0), atol=1e-6)


def test_cli_readouts_roundtrip():
    import pandas as pd

    from tmaplex.cli import main

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for i, sid in enumerate(["s1", "s2"]):
            pred, valid = synthetic_map(seed=i)
            np.savez_compressed(d / f"{sid}.maps.npz", pred=pred.astype(np.float16),
                                coverage=valid.astype(np.uint16), markers=np.array(M), stem=np.array(sid))
        pd.DataFrame({"slide_id": ["s1", "s2"], "patient_id": ["p", "p"]}).to_csv(d / "g.csv", index=False)
        assert main(["readouts", str(d), "--out", str(d / "r.csv"), "--groups", str(d / "g.csv")]) == 0
        r = pd.read_csv(d / "r.csv")
        p = pd.read_csv(d / "r_by_patient_id.csv")
        assert len(r) == 2 and len(p) == 1 and "cov_r3__CD4__CD8a" in r and "niche3__edge__niche4" in r
        assert len(readouts.abundance_columns()) == 99 and set(readouts.abundance_columns()) <= set(p.columns)


def test_image_slide_and_previews():
    from PIL import Image

    from tmaplex.slide import open_slide
    from tmaplex.viz import save_previews

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        a = np.full((300, 400, 3), 255, np.uint8)
        a[50:150, 60:200] = (180, 60, 140)
        Image.fromarray(a).save(d / "img.png")
        with open_slide(d / "img.png", mpp=0.5) as s:
            assert (s.width, s.height, s.mpp) == (400, 300, 0.5)
            r = s.read_region(380, 290, 40, 20)
            assert r.shape == (20, 40, 3) and (r[:10, :20] == 255).all() and (r[10:] == 0).all()
        pred, valid = synthetic_map()
        np.savez_compressed(d / "x.maps.npz", pred=pred.astype(np.float16), coverage=valid.astype(np.uint16),
                            markers=np.array(M), stem=np.array("x"))
        w = save_previews(d / "x.maps.npz", d, thumb=a, overview=True, per_marker=True)
        assert (d / w["overview"]).stat().st_size > 1000 and len(list((d / "x_maps").glob("*.png"))) == 33


def test_halo_window_geometry():
    from tmaplex import constants as C
    from tmaplex.tiling import crop_window, target_window

    assert (C.WIN, C.HALO, C.CROP_SIZE, C.CELL, C.NC, C.ORIGIN, C.STRIDE) == (192, 32, 256, 64, 3, 32, 192)
    assert (C.INPUT_SIZE, C.TOKEN_GRID, C.HALO_TOK, C.CELL_TOK) == (384, 24, 3, 6)
    assert C.TAPS == (5, 11, 17, 23) and C.FIRST_TUNED_LAYER == 18
    assert C.HALO_TOK * C.CROP_SIZE / C.TOKEN_GRID == C.HALO and C.CELL_TOK * C.CROP_SIZE / C.TOKEN_GRID == C.CELL

    rng = np.random.default_rng(3)
    img = rng.integers(0, 255, size=(256, 1000, 3), dtype=np.uint8)
    for tx in (32, 224, 416):
        crop = crop_window(img, tx)
        assert crop.shape == (256, 256, 3)
        assert np.array_equal(target_window(crop), img[32:224, tx + 32:tx + 224])
