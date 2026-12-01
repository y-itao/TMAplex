"""TMAplex predictor: halo-buffered multi-layer MUSK + regional marker queries + co-expression residual.

Forward pass for one 192 x 192 target window (0.5076 um/px) with a symmetric 32 px peripheral
context halo (256 x 256 crop, resampled to 384 x 384):

1. **Multi-layer MUSK pyramid.** MUSK (``musk_large_patch16_384``) encodes the crop into 577
   tokens (1 global + 24 x 24 spatial, width 1024). Tokens are extracted after encoder blocks
   6, 12, 18 and 24 (0-indexed 5, 11, 17 and 23 + final LayerNorm); each tap is projected
   (LayerNorm -> Linear 1024 -> 256) and fused via learnable per-channel softmax weights; a
   learnable 2-D positional embedding is added to the spatial tokens.
2. **Halo-aware token convolution.** Two residual depthwise-separable 3 x 3 blocks over the
   24 x 24 token grid propagate peripheral context from the halo into the target window.
3. **Global protein queries.** 33 learnable protein queries cross-attend over all 577 tokens
   (+ feed-forward residual) -> ``c_k``.
4. **Subregion-conditioned queries.** The central 18 x 18 tokens (excluding the 3 outer halo
   tokens on each side) align with 3 x 3 target subregions of 6 x 6 tokens (64 px, ~32.5 um).
   Concatenated mean- and max-pooled subregion tokens form ``r_m``; subregion-conditioned
   queries ``LayerNorm(c_k + r_m)`` cross-attend over each subregion's 36 local tokens -> ``c_{k,m}``.
5. **Inter-subregion mixing and linear readout.** One residual depthwise-separable 3 x 3 block
   mixes neighbouring subregions and a per-protein linear readout gives ``y0[k, m] = <c'_{k,m}, w_k> + b_k``.
6. **Co-expression residual.** ``y = y0 + Psi_co(y0)`` with ``Psi_co`` = 1x1 conv (33 -> 64) ->
   GELU -> depthwise 3 x 3 -> GELU -> zero-initialised 1x1 conv (64 -> 33).

Output: (B, 33, 9) subregional predictions on the per-TMA q99-normalised CODEX intensity scale.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import MODEL_NAME
from .constants import (DEFAULT_WEIGHTS_FILENAME, EMBED_DIM, FIRST_TUNED_LAYER,
                        HALO, HEAD_DIM, HEAD_HEADS, MUSK_ARCH, MUSK_VOCAB, N_MARKERS, NC, TAPS,
                        TOKEN_GRID, WIN)

GRID = TOKEN_GRID
N_REGIONS = NC * NC
HEAD_DEFAULTS = dict(k=N_MARKERS, d=HEAD_DIM, heads=HEAD_HEADS, halo=HALO, n_tap=len(TAPS))


# ---------------------------------------------------------------------------- head

class DWSepBlock(nn.Module):
    """Residual depthwise-separable 3x3: DW -> GroupNorm -> GELU -> PW 1x1."""

    def __init__(self, d: int, groups: int = 16):
        super().__init__()
        self.dw = nn.Conv2d(d, d, 3, padding=1, groups=d)
        self.gn = nn.GroupNorm(groups, d)
        self.pw = nn.Conv2d(d, d, 1)

    def forward(self, x):
        return x + self.pw(F.gelu(self.gn(self.dw(x))))


def _ffn(d: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))


class TMAplexHead(nn.Module):
    """Multi-layer token pyramid -> halo-aware token conv -> global & subregion protein queries."""

    def __init__(self, k: int = N_MARKERS, d: int = HEAD_DIM, heads: int = HEAD_HEADS, halo: int = HALO,
                 n_tap: int = len(TAPS)):
        super().__init__()
        src = WIN + 2 * halo
        assert (GRID * halo) % src == 0, f"halo={halo}: halo is not a whole number of tokens"
        self.halo_tok = GRID * halo // src                 # 3 at halo=32, 0 at halo=0
        self.cell_tok = (GRID - 2 * self.halo_tok) // NC   # 6 at halo=32, 8 at halo=0
        assert self.cell_tok * NC + 2 * self.halo_tok == GRID
        self.k, self.d = k, d
        # 1. multi-layer pyramid
        self.tap_ln = nn.ModuleList([nn.LayerNorm(EMBED_DIM) for _ in range(n_tap)])
        self.tap_proj = nn.ModuleList([nn.Linear(EMBED_DIM, d) for _ in range(n_tap)])
        self.w_layer = nn.Parameter(torch.zeros(n_tap, d))
        self.pos_embed = nn.Parameter(torch.zeros(1, GRID * GRID, d))
        # 2. halo-aware token conv
        self.tok_conv = nn.Sequential(DWSepBlock(d), DWSepBlock(d))
        # 3a. global protein context
        self.query = nn.Parameter(torch.zeros(1, k, d))
        self.q_ln, self.kv_ln = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn_g = nn.MultiheadAttention(d, heads, batch_first=True)
        self.g_ln1, self.g_ffn, self.g_ln2 = nn.LayerNorm(d), _ffn(d), nn.LayerNorm(d)
        # 3b. subregion embedding + local protein cross-attention
        self.reg_proj, self.reg_ln = nn.Linear(2 * d, d), nn.LayerNorm(d)
        self.qreg_ln, self.kvr_ln = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn_r = nn.MultiheadAttention(d, heads, batch_first=True)
        self.r_ln1, self.r_ffn, self.r_ln2 = nn.LayerNorm(d), _ffn(d), nn.LayerNorm(d)
        # 3c. 3x3 inter-subregion mixing + per-protein readout
        self.mix = DWSepBlock(d)
        self.out_ln = nn.LayerNorm(d)
        self.readout = nn.Parameter(torch.zeros(k, d))
        self.bias_k = nn.Parameter(torch.zeros(k))
        # 4. cross-marker co-expression residual (zero-initialised output projection)
        self.coexpr = nn.Sequential(
            nn.Conv2d(k, 64, 1), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1, groups=64), nn.GELU(),
            nn.Conv2d(64, k, 1))
        nn.init.zeros_(self.coexpr[-1].weight)
        nn.init.zeros_(self.coexpr[-1].bias)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.query, std=0.02)
        nn.init.trunc_normal_(self.readout, std=0.02)

    def forward(self, taps: list) -> torch.Tensor:
        b, d, k = taps[0].shape[0], self.d, self.k
        assert taps[0].shape[1] == GRID * GRID + 1, taps[0].shape
        w = torch.softmax(self.w_layer, dim=0)                               # (4, d)
        tok = sum(w[i] * self.tap_proj[i](self.tap_ln[i](t)) for i, t in enumerate(taps))
        cls, loc = tok[:, :1], tok[:, 1:] + self.pos_embed                  # (B,1,d) (B,576,d)
        g = self.tok_conv(loc.transpose(1, 2).reshape(b, d, GRID, GRID))    # (B,d,24,24)
        kv = self.kv_ln(torch.cat([cls, g.flatten(2).transpose(1, 2)], dim=1))
        q = self.query.expand(b, -1, -1)
        att, _ = self.attn_g(self.q_ln(q), kv, kv, need_weights=False)
        c = self.g_ln1(q + att)
        c_glob = self.g_ln2(c + self.g_ffn(c))                              # (B,K,d)

        h, ct = self.halo_tok, self.cell_tok
        inner = g[:, :, h:GRID - h, h:GRID - h]                             # (B,d,3ct,3ct)
        reg = inner.reshape(b, d, NC, ct, NC, ct).permute(0, 2, 4, 3, 5, 1)
        reg = reg.reshape(b, NC * NC, ct * ct, d)                           # (B,9,M,d)
        r_m = self.reg_ln(self.reg_proj(torch.cat([reg.mean(2), reg.amax(2)], dim=-1)))
        q_reg = self.qreg_ln(c_glob.unsqueeze(1) + r_m.unsqueeze(2)).reshape(b * NC * NC, k, d)
        kv_r = self.kvr_ln(reg).reshape(b * NC * NC, ct * ct, d)
        att_r, _ = self.attn_r(q_reg, kv_r, kv_r, need_weights=False)
        c2 = self.r_ln1(q_reg + att_r)
        c_reg = self.r_ln2(c2 + self.r_ffn(c2))                             # (B*9,K,d)
        x = c_reg.reshape(b, NC * NC, k, d).permute(0, 2, 3, 1)             # (B,K,d,9)
        x = self.mix(x.reshape(b * k, d, NC, NC)).reshape(b, k, d, NC * NC)
        x = self.out_ln(x.transpose(2, 3)).transpose(2, 3)                  # LN over d
        y0 = torch.einsum("bkdc,kd->bkc", x, self.readout) + self.bias_k[None, :, None]
        y = y0.reshape(b, k, NC, NC)
        return (y + self.coexpr(y)).reshape(b, k, NC * NC)                  # (B,K,9)


def head_key_set(cfg: dict | None = None) -> set:
    """Exact parameter names of a TMAplex head."""
    return set(TMAplexHead(**{**HEAD_DEFAULTS, **(cfg or {})}).state_dict())


def check_head_state(head_sd: dict, cfg: dict | None = None) -> None:
    expected = head_key_set(cfg)
    extra, missing = sorted(set(head_sd) - expected), sorted(expected - set(head_sd))
    if extra or missing:
        raise ValueError(f"weights do not match the TMAplex head: unexpected {extra[:5]}, missing {missing[:5]}")


# --------------------------------------------------------------------------- MUSK

def sha256_file(path: str | Path, block: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def build_musk(musk_weights: str | None = None):
    """Instantiate the MUSK-large backbone architecture (shipped under ``musk``)."""
    from timm import create_model
    from musk import modeling as _musk_modeling  # noqa: F401  (registers musk_large_patch16_384)
    from musk import utils as musk_utils

    model = create_model(MUSK_ARCH, vocab_size=MUSK_VOCAB)
    if musk_weights is not None:
        musk_utils.load_model_and_may_interpolate(musk_weights, model, "model|module", "")
    return model


# ------------------------------------------------------------- shared-trunk forward

def _set_vision_only(module: nn.Module | None) -> None:
    if module is None:
        return
    for m in module.modules():
        if hasattr(m, "split_position"):
            m.split_position = -1


def _layer(layer, h, pad, rel):
    h, _ = layer(h, encoder_padding_mask=pad, attn_mask=None, rel_pos=rel,
                 multiway_split_position=-1, incremental_state=None)
    return h


def beit3_trunk(beit3, x: torch.Tensor, n_layers: int, taps=()):
    """MUSK vision embedding + encoder layers ``0..n_layers-1``; returns (h, pad, rel, {layer: output})."""
    enc = beit3.encoder
    _set_vision_only(beit3)
    h = beit3.vision_embed(x, None)
    pad = torch.zeros(h.shape[:2], dtype=torch.bool, device=h.device)
    h, _ = enc.forward_embedding(None, h, None)
    h = h * (1 - pad.unsqueeze(-1).type_as(h))
    rel = None
    if enc.relative_position is not None:
        rel = enc.relative_position(batch_size=h.size(0), qlen=h.size(1), klen=h.size(1))
    out = {}
    for i, layer in enumerate(enc.layers[:n_layers]):
        h = _layer(layer, h, pad, rel)
        if i in taps:
            out[i] = h
    return h, pad, rel, out


def beit3_tail(enc, layers, layer_norm, h, pad, rel) -> torch.Tensor:
    for layer in layers:
        h = _layer(layer, h, pad, rel)
    if layer_norm is not None:
        h = layer_norm(h)
    if enc.output_projection is not None:
        h = enc.output_projection(h)
    return h


class TMAplex(nn.Module):
    """Complete TMAplex model: MUSK backbone + TMAplex decoder head + frozen MUSK tail for TileFuse.

    Encoder blocks ``0..first_tuned_layer-1`` (frozen MUSK) run once and are shared: they yield
    taps 5, 11 and 17. Fine-tuned blocks 18..23 + LayerNorm yield the final tap and ``"tmaplex"``
    global embeddings; the frozen ``raw_tail`` (blocks 18..23 + LayerNorm) yields ``"raw"`` MUSK
    window embeddings used as the H&E representation in TileFuse.
    """

    TAPS = TAPS

    def __init__(self, visual: nn.Module, head: TMAplexHead, first_tuned_layer: int = FIRST_TUNED_LAYER,
                 raw_tail: tuple[nn.ModuleList, nn.Module] | None = None):
        super().__init__()
        assert all(t < first_tuned_layer for t in self.TAPS[:-1]), "frozen taps must lie in the shared trunk"
        self.visual = visual
        self.head = head
        self.first_tuned_layer = int(first_tuned_layer)
        if raw_tail is not None:
            self.raw_layers, self.raw_layer_norm = raw_tail
            _set_vision_only(self.raw_layers)
            _set_vision_only(self.raw_layer_norm)
        else:
            self.raw_layers = self.raw_layer_norm = None

    @property
    def has_raw_tail(self) -> bool:
        return self.raw_layers is not None

    def forward_all(self, x: torch.Tensor, embeddings: str = "raw"):
        """Return (B, 33, 9) subregional predictions and optional (B, 1024) window embeddings."""
        if embeddings not in ("raw", "tmaplex", "none"):
            raise ValueError(f"embeddings must be raw, tmaplex or none, got {embeddings!r}")
        if embeddings == "raw" and not self.has_raw_tail:
            raise ValueError("model was loaded without the frozen MUSK tail; use embeddings='tmaplex' or 'none'")
        beit3 = self.visual.beit3
        enc = beit3.encoder
        h, pad, rel, tapped = beit3_trunk(beit3, x, self.first_tuned_layer, self.TAPS[:-1])
        tok = beit3_tail(enc, enc.layers[self.first_tuned_layer:], enc.layer_norm, h, pad, rel)
        pred = self.head([tapped[i] for i in self.TAPS[:-1]] + [tok])
        if embeddings == "raw":
            return pred, beit3_tail(enc, self.raw_layers, self.raw_layer_norm, h, pad, rel)[:, 0, :]
        if embeddings == "tmaplex":
            return pred, tok[:, 0, :]
        return pred, None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_all(x, "none")[0]


# -------------------------------------------------------------------------- loading

def resolve_weights(weights: str | Path | None = None) -> Path:
    """Resolve a local ``.safetensors`` file or download from Hugging Face Hub."""
    spec = str(weights) if weights is not None else os.environ.get("TMAPLEX_WEIGHTS", "")
    if not spec:
        for candidate in (Path("weights") / DEFAULT_WEIGHTS_FILENAME,
                          Path("weights") / "tmaplex.safetensors"):
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            "Image inference requires an authorized TMAplex checkpoint. Pass --weights, "
            "set TMAPLEX_WEIGHTS, or place the file at weights/model.safetensors. "
            "The public code release includes reference maps and processed TCGA-STAD data."
        )

    if spec.startswith("hf_hub:"):
        from huggingface_hub import hf_hub_download

        repo_id = spec.split(":", 1)[1]
        return Path(hf_hub_download(repo_id=repo_id, filename=DEFAULT_WEIGHTS_FILENAME))

    p = Path(spec)
    if p.is_dir():
        for fn in (DEFAULT_WEIGHTS_FILENAME, "tmaplex.safetensors"):
            if (p / fn).is_file():
                return p / fn
        raise FileNotFoundError(f"no {DEFAULT_WEIGHTS_FILENAME} found inside directory: {p}")
    if p.is_file():
        return p
    if "/" in spec and not spec.endswith((".safetensors", ".pth", ".pt")):
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id=spec, filename=DEFAULT_WEIGHTS_FILENAME))
    raise FileNotFoundError(f"TMAplex weights not found: {spec}")


def read_weights(path: str | Path) -> tuple[dict, dict]:
    """Read (state_dict, metadata) from a standalone ``.safetensors`` release or ``.pth`` checkpoint."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors import safe_open
        from safetensors.torch import load_file

        state = load_file(str(path))
        with safe_open(str(path), framework="pt") as f:
            meta = dict(f.metadata() or {})
        return state, meta
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    meta = {"format": "full_checkpoint"}
    if isinstance(ck, dict):
        meta.update(epoch=str(ck.get("epoch", -1)), halo=str(ck.get("halo", HALO)))
    return dict(state), meta


def _split_state(state: dict) -> tuple[dict, dict, dict, dict]:
    vis = {k[len("visual."):]: v.float() for k, v in state.items() if k.startswith("visual.")}
    head = {k[len("head."):]: v.float() for k, v in state.items() if k.startswith("head.")}
    raw_l = {k[len("raw_layers."):]: v.float() for k, v in state.items() if k.startswith("raw_layers.")}
    raw_ln = {k[len("raw_layer_norm."):]: v.float() for k, v in state.items() if k.startswith("raw_layer_norm.")}
    extra = [k for k in state if not k.startswith(("visual.", "head.", "raw_layers.", "raw_layer_norm."))]
    if extra:
        raise ValueError(f"unexpected keys in TMAplex weights: {extra[:5]}")
    return vis, head, raw_l, raw_ln


def load_tmaplex(weights: str | Path | None = None, device: str = "cpu",
                 raw_embeddings: bool = True):
    """Load the complete standalone TMAplex model ready for inference.

    ``weights`` may be a local ``model.safetensors`` file, a folder containing it, a Hugging Face
    repo identifier (``hf_hub:<owner>/<repo>`` or ``<owner>/<repo>``), or ``None`` (checks
    ``$TMAPLEX_WEIGHTS`` and the local ``weights/`` directory).
    """
    resolved = resolve_weights(weights)
    state, meta = read_weights(resolved)
    vis_sd, head_sd, raw_l_sd, raw_ln_sd = _split_state(state)

    cfg = dict(HEAD_DEFAULTS)
    if meta.get("head_config"):
        cfg.update(json.loads(meta["head_config"]))
    if meta.get("halo"):
        cfg["halo"] = int(meta["halo"])
    check_head_state(head_sd, cfg)

    first = int(meta.get("first_tuned_layer", FIRST_TUNED_LAYER))
    visual = build_musk(None)
    missing, unexpected = visual.load_state_dict(vis_sd, strict=False)
    non_rel_missing = [k for k in missing if "relative_position_index" not in k]
    if non_rel_missing or unexpected:
        raise ValueError(f"incomplete backbone weights: missing={non_rel_missing[:5]}, unexpected={unexpected[:5]}")

    raw_tail = None
    if raw_embeddings:
        if not raw_l_sd or not raw_ln_sd:
            raise ValueError("checkpoint does not include raw_layers/raw_layer_norm; use embeddings='tmaplex' or 'none'")
        enc = visual.beit3.encoder
        raw_layers = copy.deepcopy(enc.layers[first:])
        raw_layer_norm = copy.deepcopy(enc.layer_norm)
        m1, u1 = raw_layers.load_state_dict(raw_l_sd, strict=False)
        m2, u2 = raw_layer_norm.load_state_dict(raw_ln_sd, strict=True)
        m1 = [k for k in m1 if "relative_position_index" not in k]
        if m1 or u1 or m2 or u2:
            raise ValueError(f"raw_tail state mismatch: {m1[:3]} {u1[:3]}")
        raw_tail = (raw_layers, raw_layer_norm)

    head = TMAplexHead(**cfg)
    head.load_state_dict(head_sd, strict=True)
    model = TMAplex(visual, head, first, raw_tail)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    info = {
        "weights": resolved.name,
        "weights_meta": meta,
        "model": MODEL_NAME,
        "first_tuned_layer": first,
        "halo": int(cfg["halo"]),
        "taps": list(TAPS),
    }
    return model, info
