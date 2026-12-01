"""CPU smoke tests that require PyTorch (skipped when PyTorch is not installed)."""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = nn = None

from tmaplex import MODEL_NAME, params  # noqa: E402
from tmaplex.constants import CELL, HALO, INPUT_SIZE, NC, ORIGIN, WIN  # noqa: E402

M = params.markers()


def need_torch():
    if torch is None:
        raise unittest.SkipTest("torch not installed")


class StubPredictor:
    """Stub TMAplex predictor for fast synthetic-slide tiling/stitching tests."""

    def forward_all(self, x, embeddings="raw"):
        b = x.shape[0]
        m = INPUT_SIZE * HALO // (WIN + 2 * HALO)
        inner = x[:, 0, m:INPUT_SIZE - m, m:INPUT_SIZE - m]
        r = inner.reshape(b, NC, inner.shape[1] // NC, NC, inner.shape[2] // NC).mean(dim=(2, 4))
        pred = r.reshape(b, 1, NC * NC) + 0.001 * torch.arange(33, dtype=x.dtype)[None, :, None]
        cls = None if embeddings == "none" else x.mean(dim=(2, 3)).repeat(1, 342)[:, :1024]
        return pred, cls


def synthetic_slide(path: Path):
    from PIL import Image

    rng = np.random.default_rng(0)
    a = np.full((700, 1000, 3), 250, np.uint8)
    tissue = np.zeros((700, 1000), bool)
    tissue[40:400, 230:620] = True
    noise = rng.integers(-25, 25, size=(700, 1000, 3))
    a[tissue] = np.clip(np.array([200, 120, 170]) + noise[tissue], 0, 255).astype(np.uint8)
    Image.fromarray(a).save(path)
    return a


def test_infer_engine_on_synthetic_slide():
    need_torch()
    from tmaplex.infer import infer_slide

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        img = synthetic_slide(d / "toy.png")
        info = infer_slide(StubPredictor(), d / "toy.png", d / "out", mpp=0.5076, device="cpu", batch=3,
                           workers=0, embeddings="raw", precision="fp32", png=True, png_all=False,
                           model_info={"weights": str(d / "secret_dir" / "model.safetensors"), "halo": HALO})
        assert info["status"] == "completed", info
        with np.load(d / "out" / "toy.maps.npz") as z:
            pred, cov = z["pred"].astype(np.float32), z["coverage"]
            assert z["markers"].tolist() == M and int(z["halo"]) == HALO and str(z["model"]) == MODEL_NAME
        assert pred.shape == (9, 15, 33) and info["n_win"] == 15
        inferred = info["n_win"] - info["n_skip"]
        assert inferred == 6 and int((cov > 0).sum()) == 9 * inferred
        assert np.isnan(pred[cov == 0]).all() and np.isfinite(pred[cov > 0]).all()
        iy, ix = np.argwhere(cov > 0)[4]
        y0, x0 = ORIGIN + CELL * iy, ORIGIN + CELL * ix
        expect = img[y0:y0 + CELL, x0:x0 + CELL, 0].mean() / 255 * 2 - 1
        assert abs(pred[iy, ix, 0] - expect) < 0.03
        with np.load(d / "out" / "toy.emb.npz") as z:
            assert z["cls"].shape == (inferred, 1024) and len(z["wy"]) == inferred
        meta = json.loads((d / "out" / "toy.json").read_text())
        assert meta["weights"] == "model.safetensors" and meta["model"] == MODEL_NAME
        assert "secret_dir" not in (d / "out" / "toy.json").read_text()
        info2 = infer_slide(StubPredictor(), d / "toy.png", d / "s64", mpp=0.5076, device="cpu", workers=0,
                            precision="fp32", png=False, stride=64)
        with np.load(d / "s64" / "toy.maps.npz") as z:
            assert z["pred"].shape == (10, 15, 33) and int(z["coverage"].max()) > 1
        assert info2["status"] == "completed"
        info3 = infer_slide(StubPredictor(), d / "toy.png", d / "coarse", mpp=1.0, device="cpu", workers=0,
                            precision="fp32")
        assert info3["status"] == "skipped"


def test_head_shapes_and_whitelist():
    need_torch()
    from tmaplex.model import TMAplexHead, check_head_state

    torch.manual_seed(0)
    for halo, ct in ((32, 6), (0, 8)):
        h = TMAplexHead(halo=halo).eval()
        assert h.cell_tok == ct
        taps = [torch.randn(2, 577, 1024) for _ in range(4)]
        with torch.no_grad():
            y = h(taps)
        assert y.shape == (2, 33, 9) and torch.isfinite(y).all()
        assert float(h.coexpr[-1].weight.abs().sum()) == 0.0

    sd = TMAplexHead().state_dict()
    check_head_state(sd)
    bad = dict(sd)
    bad["extra_branch.weight"] = torch.zeros(1)
    for wrong in (bad, {k: v for k, v in sd.items() if k != "readout"}):
        try:
            check_head_state(wrong)
        except ValueError:
            continue
        raise AssertionError("foreign / incomplete head state accepted")


class _Layer(nn.Module if nn else object):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.randn(d) * 0.1)
        self.b = nn.Parameter(torch.randn(d) * 0.1)

    def forward(self, x, encoder_padding_mask=None, attn_mask=None, rel_pos=None, multiway_split_position=None,
                incremental_state=None):
        return x + 0.5 * torch.tanh(x * self.w + self.b), None


def _toy_visual(d=1024, n=24):
    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_Layer(d) for _ in range(n)])
            self.layer_norm = nn.LayerNorm(d)
            self.relative_position = None
            self.output_projection = None

        def forward_embedding(self, src, tok, pos):
            return tok, tok

    class Beit3(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(3, d)
            self.encoder = Enc()

        def vision_embed(self, x, mask):
            p = torch.nn.functional.avg_pool2d(x, 16).flatten(2).transpose(1, 2)
            t = self.proj(p)
            return torch.cat([t.mean(1, keepdim=True), t], dim=1)

    v = nn.Module()
    v.beit3 = Beit3()
    return v


def test_shared_trunk_forward_matches_sequential_pass():
    need_torch()
    from tmaplex.model import TMAplex, TMAplexHead

    torch.manual_seed(1)
    visual = _toy_visual()
    enc = visual.beit3.encoder
    raw_tail = (copy.deepcopy(enc.layers[18:]), copy.deepcopy(enc.layer_norm))
    official = copy.deepcopy(visual)
    with torch.no_grad():
        for layer in enc.layers[18:]:
            layer.w.add_(0.3)
        enc.layer_norm.weight.mul_(1.5)
    model = TMAplex(visual, TMAplexHead(), 18, raw_tail).eval()
    x = torch.randn(2, 3, 384, 384)

    def sequential(vis):
        h = vis.beit3.vision_embed(x, None)
        outs = []
        for layer in vis.beit3.encoder.layers:
            h, _ = layer(h)
            outs.append(h)
        return outs, vis.beit3.encoder.layer_norm(h)

    with torch.no_grad():
        outs, last = sequential(visual)
        ref_pred = model.head([outs[5], outs[11], outs[17], last])
        p_t, c_t = model.forward_all(x, "tmaplex")
        p_r, c_r = model.forward_all(x, "raw")
        p_n, c_n = model.forward_all(x, "none")
        _, last_official = sequential(official)
    assert torch.allclose(p_t, ref_pred, atol=1e-5) and torch.allclose(p_r, p_t) and torch.allclose(p_n, p_t)
    assert torch.allclose(c_t, last[:, 0], atol=1e-5) and c_n is None
    assert torch.allclose(c_r, last_official[:, 0], atol=1e-5)
    assert not torch.allclose(c_r, c_t)


def _toy_cohort(d: Path, n=40, seed=0):
    import pandas as pd

    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        y = int(i % 3 == 0)
        nwin = int(rng.integers(12, 30))
        wy = ORIGIN + WIN * (np.arange(nwin) // 5)
        wx = ORIGIN + WIN * (np.arange(nwin) % 5)
        ny, nx = (wy.max() - ORIGIN) // CELL + NC, 15
        pred = rng.random((ny, nx, 33)).astype(np.float32) * 0.3
        pred[..., M.index("CD8a")] += 0.4 * y
        np.savez_compressed(d / f"s{i}.maps.npz", pred=pred.astype(np.float16),
                            coverage=np.ones((ny, nx), np.uint16), markers=np.array(M), stem=np.array(f"s{i}"))
        np.savez_compressed(d / f"s{i}.emb.npz", cls=rng.normal(size=(nwin, 1024)).astype(np.float16),
                            wy=wy.astype(np.int32), wx=wx.astype(np.int32))
        rows.append({"patient_id": f"p{i // 2}", "slide_id": f"s{i}", "label": y,
                     "time": float(rng.integers(5, 60)), "event": int(rng.random() < .6), "fold": (i // 2) % 4})
    t = pd.DataFrame(rows)
    for c in ("label", "time", "event"):
        t[c] = t.groupby("patient_id")[c].transform("first")
    t.to_csv(d / "table.csv", index=False)
    return t


def test_tilefuse_cv_train_predict_and_shared_trunk():
    need_torch()
    import pandas as pd

    from tmaplex.cli import main
    from tmaplex.tilefuse import ARMS, TrainConfig, build_model

    assert ARMS == ("tilefuse", "he_only", "concat")
    torch.manual_seed(0)
    he = build_model(TrainConfig(arm="he_only", dropout=0.0)).eval()
    torch.manual_seed(0)
    tf = build_model(TrainConfig(arm="tilefuse", dropout=0.0)).eval()
    for k, v in he.state_dict().items():
        assert torch.equal(v, tf.state_dict()[k]), k

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _toy_cohort(d)
        assert main(["tilefuse", "cv", "--table", str(d / "table.csv"), "--maps-dir", str(d), "--task", "binary",
                     "--epochs", "2", "--device", "cpu", "--out", str(d / "cv")]) == 0
        s = json.loads((d / "cv" / "cv_summary.json").read_text())
        assert [r["arm"] for r in s] == list(ARMS) and all(r["pooled_oof"] is not None for r in s)
        assert main(["tilefuse", "cv", "--table", str(d / "table.csv"), "--maps-dir", str(d), "--task",
                     "survival", "--epochs", "1", "--arms", "tilefuse", "--device", "cpu",
                     "--out", str(d / "cv_s")]) == 0
        assert main(["tilefuse", "train", "--table", str(d / "table.csv"), "--maps-dir", str(d), "--task",
                     "binary", "--epochs", "2", "--device", "cpu", "--out", str(d / "model")]) == 0
        assert main(["tilefuse", "predict", "--table", str(d / "table.csv"), "--maps-dir", str(d),
                     "--model", str(d / "model"), "--device", "cpu", "--out", str(d / "pred.csv"),
                     "--attention-out", str(d / "att.npz")]) == 0
        p = pd.read_csv(d / "pred.csv")
        assert len(p) == 20 and p.probability.between(0, 1).all()
        cfg = json.loads((d / "model" / "config.json").read_text())
        assert cfg["arm"] == "tilefuse" and cfg["epochs"] == 2
