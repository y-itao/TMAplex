"""TileFuse: window-level residual fusion of H&E embeddings and virtual proteins.

Each slide (or patient, when multiple slides are pooled) is represented as a bag of windows.
Window i carries an H&E morphological embedding ``x_i`` (MUSK global token, 1024-d) and a 33-d
mean virtual-protein vector ``p_i`` over its 3x3 subregions. Three matched arms share an
identical gated-attention MIL backbone (Ilse et al., ICML 2018):

    he_only   h_i = f(x_i)
    concat    h_i = f([x_i ; p_i])
    tilefuse  h_i = f(x_i) + sigmoid(g) * phi(p_i)        g: learnable scalar gate

Attention-pooled slide representations ``z = sum_i a_i h_i`` feed an MLP and a binary
cross-entropy or discrete-time survival (negative log-likelihood, 4 time bins) output head.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .constants import N_MARKERS
from .tiling import window_protein_vectors

ARMS = ("tilefuse", "he_only", "concat")


# --------------------------------------------------------------------------- config

@dataclass
class TrainConfig:
    arm: str = "tilefuse"
    task: str = "binary"           # "binary" or "survival"
    epochs: int = 20
    lr: float = 2e-4
    weight_decay: float = 1e-5
    grad_accum: int = 8
    dropout: float = 0.25
    hidden: int = 256
    gate_init: float = -2.0
    n_bins: int = 4
    seed: int = 0
    emb_dim: int = 1024
    n_prot: int = N_MARKERS
    bins: list = field(default_factory=list)   # survival bin edges (filled at training time)

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {self.arm!r}")


# -------------------------------------------------------------------------- network

def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    return torch, nn, F


def build_model(cfg: TrainConfig):
    torch, nn, F = _torch()

    class GatedAttention(nn.Module):
        def __init__(self, L: int, D: int, dropout: float):
            super().__init__()
            self.tanh_branch = nn.Sequential(nn.Linear(L, D), nn.Tanh(), nn.Dropout(dropout))
            self.sigm_branch = nn.Sequential(nn.Linear(L, D), nn.Sigmoid(), nn.Dropout(dropout))
            self.score = nn.Linear(D, 1)

        def forward(self, h):
            return self.score(self.tanh_branch(h) * self.sigm_branch(h))   # (N, 1)

    class TileFuseMIL(nn.Module):
        def __init__(self):
            super().__init__()
            self.arm = cfg.arm
            hid, dr = cfg.hidden, cfg.dropout
            n_out = cfg.n_bins if cfg.task == "survival" else 1
            d_in = cfg.emb_dim + (cfg.n_prot if cfg.arm == "concat" else 0)
            # Shared H&E trunk created first so he_only and tilefuse start from identical trunk weights
            self.wsi_net = nn.Sequential(nn.Linear(d_in, hid), nn.ReLU(), nn.Dropout(dr))
            self.path_attn = GatedAttention(hid, hid, dr)
            self.path_rho = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(dr))
            self.mm = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU())
            self.classifier = nn.Linear(hid, n_out)
            if cfg.arm == "tilefuse":
                self.prot_net = nn.Sequential(nn.Linear(cfg.n_prot, hid), nn.ReLU(), nn.Dropout(dr))
                self.gate = nn.Parameter(torch.tensor(float(cfg.gate_init)))

        def forward(self, x, p=None):
            if self.arm == "he_only":
                h = self.wsi_net(x)
            elif self.arm == "concat":
                h = self.wsi_net(torch.cat([x, p], dim=1))
            else:
                h = self.wsi_net(x) + torch.sigmoid(self.gate) * self.prot_net(p)
            a = self.path_attn(h)
            att = F.softmax(a.transpose(1, 0), dim=1)            # (1, N)
            z = self.path_rho(torch.mm(att, h)).squeeze(0)
            return self.classifier(self.mm(z)).unsqueeze(0), att.squeeze(0)

    return TileFuseMIL()


def nll_survival_loss(logits, label, censor, eps: float = 1e-7):
    """Discrete-time survival negative log-likelihood (censor = 1 - event)."""
    torch, _, _ = _torch()
    hazards = torch.sigmoid(logits)
    S = torch.cumprod(1 - hazards, dim=1)
    S_pad = torch.cat([torch.ones_like(censor).unsqueeze(1), S], 1)
    y = label.view(-1, 1).long()
    c = censor.view(-1, 1).float()
    uncensored = -(1 - c) * (torch.log(S_pad.gather(1, y).clamp(min=eps)) +
                             torch.log(hazards.gather(1, y).clamp(min=eps)))
    censored = -c * torch.log(S_pad.gather(1, y + 1).clamp(min=eps))
    return (censored + uncensored).mean()


def survival_bins(time: np.ndarray, event: np.ndarray, n_bins: int) -> np.ndarray:
    q = np.quantile(np.asarray(time, float)[np.asarray(event) == 1], np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.concatenate([[-np.inf], q, [np.inf]])


# ---------------------------------------------------------------------------- bags

def _find(directory: Path, slide_id: str, kinds: tuple[str, ...]) -> Path:
    for suf in kinds:
        p = directory / f"{slide_id}{suf}"
        if p.exists():
            return p
    raise FileNotFoundError(f"no {' / '.join(kinds)} file for slide '{slide_id}' in {directory}")


def slide_bag(slide_id: str, maps_dir: str | Path, emb_dir: str | Path | None = None):
    """Return (x, p) of one slide: (N, 1024) H&E embeddings and (N, 33) mean virtual proteins."""
    from .readouts import load_map

    maps_dir = Path(maps_dir)
    emb_dir = Path(emb_dir) if emb_dir else maps_dir
    ep = _find(emb_dir, slide_id, (".emb.npz", ".cls.npz"))
    mp = _find(maps_dir, slide_id, (".maps.npz", ".npz"))
    with np.load(ep, allow_pickle=False) as z:
        x = z["cls"].astype(np.float32)
        wy, wx = z["wy"], z["wx"]
    m = load_map(mp)
    p = window_protein_vectors(m["pred"], m["valid"], wy, wx)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError(f"slide {slide_id}: empty or non-finite bag")
    return x, p


def load_bags(table, maps_dir, emb_dir=None, id_col="patient_id", slide_col="slide_id",
              device="cpu") -> dict:
    """Patient bags: windows of all slides of a patient concatenated in table order."""
    torch, _, _ = _torch()
    dt = torch.float16 if str(device).startswith("cuda") else torch.float32
    bags = {}
    for pid, t in table.groupby(id_col, sort=False):
        xs, ps = [], []
        for sid in dict.fromkeys(t[slide_col].astype(str)):
            x, p = slide_bag(sid, maps_dir, emb_dir)
            xs.append(x)
            ps.append(p)
        bags[str(pid)] = (torch.as_tensor(np.concatenate(xs), dtype=dt, device=device),
                          torch.as_tensor(np.concatenate(ps), dtype=dt, device=device))
    return bags


def patient_table(table, task: str, id_col="patient_id", label_col="label", time_col="time",
                  event_col="event", fold_col: str | None = None):
    """One row per patient with label(s) and optional fold."""
    import pandas as pd

    cols = [label_col] if task == "binary" else [time_col, event_col]
    if fold_col:
        cols.append(fold_col)
    rows = []
    for pid, t in table.groupby(id_col, sort=False):
        r = {"patient_id": str(pid)}
        for c in cols:
            vals = t[c].dropna().unique()
            if len(vals) != 1:
                raise ValueError(f"patient {pid}: column '{c}' must have exactly one value, got {vals}")
            r[c] = vals[0]
        rows.append(r)
    out = pd.DataFrame(rows)
    if task == "binary":
        out["y"] = out[label_col].astype(int)
    else:
        out["time"] = out[time_col].astype(float)
        out["event"] = out[event_col].astype(int)
    if fold_col:
        out["fold"] = out[fold_col].astype(int)
    return out


# ------------------------------------------------------------------- train/predict

def fit(bags: dict, pt, cfg: TrainConfig, device: str = "cpu", log=print):
    """Train one model on patients ``pt`` (DataFrame from ``patient_table``)."""
    torch, nn, _ = _torch()
    if cfg.task == "survival" and not cfg.bins:
        cfg.bins = survival_bins(pt.time.to_numpy(), pt.event.to_numpy(), cfg.n_bins).tolist()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = build_model(cfg).to(device)
    uids = pt.patient_id.astype(str).to_numpy()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.lr,
                           weight_decay=cfg.weight_decay)
    if cfg.task == "binary":
        y = pt.y.to_numpy(int)
        pos = int(y.sum())
        lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(y) - pos) / max(pos, 1)], device=device))
    else:
        edges = np.asarray(cfg.bins, float)
        y = np.clip(np.digitize(pt.time.to_numpy(float), edges) - 1, 0, cfg.n_bins - 1)
        c = 1 - pt.event.to_numpy(int)
    order = np.arange(len(uids))
    for ep in range(cfg.epochs):
        model.train()
        np.random.default_rng(cfg.seed + ep).shuffle(order)
        opt.zero_grad()
        total = 0.0
        for step, i in enumerate(order):
            x, p = bags[uids[i]]
            logits, _ = model(x.float(), p.float())
            if cfg.task == "binary":
                loss = lossf(logits.view(1), torch.tensor([float(y[i])], device=device))
            else:
                loss = nll_survival_loss(logits, torch.tensor([int(y[i])], device=device),
                                         torch.tensor([float(c[i])], device=device))
            (loss / cfg.grad_accum).backward()
            total += float(loss.detach())
            if (step + 1) % cfg.grad_accum == 0 or (step + 1) == len(order):
                opt.step()
                opt.zero_grad()
        if log:
            log(f"[tilefuse] {cfg.arm} epoch {ep + 1}/{cfg.epochs} loss={total / len(order):.4f}")
    return model


def predict(model, bags: dict, uids, cfg: TrainConfig, return_attention: bool = False):
    """Binary: probability; survival: risk = -(expected discrete survival)."""
    torch, _, _ = _torch()
    model.eval()
    out, atts = [], {}
    with torch.no_grad():
        for u in uids:
            x, p = bags[str(u)]
            logits, att = model(x.float(), p.float())
            if cfg.task == "binary":
                out.append(float(torch.sigmoid(logits).view(-1)[0]))
            else:
                out.append(float(-torch.sum(torch.cumprod(1 - torch.sigmoid(logits), dim=1))))
            if return_attention:
                atts[str(u)] = att.float().cpu().numpy()
    return (np.asarray(out), atts) if return_attention else np.asarray(out)


def concordance(time, risk, event) -> float:
    try:
        from lifelines.utils import concordance_index

        return float(concordance_index(time, -np.asarray(risk), event))
    except ImportError:
        t, r, e = map(np.asarray, (time, risk, event))
        num = den = 0.0
        for i in range(len(t)):
            if not e[i]:
                continue
            m = t > t[i]
            den += m.sum()
            num += (r[i] > r[m]).sum() + 0.5 * (r[i] == r[m]).sum()
        return float(num / den) if den else float("nan")


def score(task: str, pt, pred) -> float | None:
    if task == "binary":
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(pt.y, pred)) if pt.y.nunique() == 2 else None
    try:
        return concordance(pt.time.to_numpy(), pred, pt.event.to_numpy())
    except ZeroDivisionError:
        return None


def save_model(model, cfg: TrainConfig, out_dir: str | Path, extra: dict | None = None) -> None:
    torch, _, _ = _torch()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), **(extra or {})}, indent=2, default=str))


def load_model(model_dir: str | Path, device: str = "cpu"):
    torch, _, _ = _torch()
    model_dir = Path(model_dir)
    d = json.loads((model_dir / "config.json").read_text())
    cfg = TrainConfig(**{k: v for k, v in d.items() if k in TrainConfig.__dataclass_fields__})
    model = build_model(cfg)
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))
    return model.to(device).eval(), cfg


def cross_validate(bags: dict, pt, cfg: TrainConfig, out_dir: str | Path | None = None,
                   device: str = "cpu", log=print) -> dict:
    """Patient-level k-fold CV over ``pt.fold`` (fold < 0: training only, never scored)."""
    import copy

    folds = sorted(int(f) for f in pt.fold.unique() if int(f) >= 0)
    oof = np.full(len(pt), np.nan)
    fold_scores = {}
    for k in folds:
        tr = pt[pt.fold != k].reset_index(drop=True)
        te_mask = (pt.fold == k).to_numpy()
        c = copy.deepcopy(cfg)
        c.bins = []
        model = fit(bags, tr, c, device, log=None)
        oof[te_mask] = predict(model, bags, pt.patient_id[te_mask], c)
        fold_scores[k] = score(cfg.task, pt[te_mask], oof[te_mask])
        if log:
            log(f"[tilefuse] {cfg.arm} fold {k}: {fold_scores[k]}")
        if out_dir:
            save_model(model, c, Path(out_dir) / cfg.arm / f"fold{k}")
    scored = pt.fold.to_numpy() >= 0
    vals = [v for v in fold_scores.values() if v is not None]
    result = {"arm": cfg.arm, "task": cfg.task, "metric": "auc" if cfg.task == "binary" else "c_index",
              "fold_scores": fold_scores, "fold_mean": float(np.mean(vals)) if vals else None,
              "pooled_oof": score(cfg.task, pt[scored], oof[scored]), "n_patients_scored": int(scored.sum())}
    return {"summary": result, "oof": oof}
