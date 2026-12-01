#!/usr/bin/env python3
"""Export the complete, standalone TMAplex model weights (``model.safetensors``).

Combines the trained TMAplex checkpoint (complete visual backbone + TMAplex decoder head) with
the frozen MUSK top encoder blocks (layers 18..23 + LayerNorm, stored as ``raw_layers.*`` and
``raw_layer_norm.*``) into a single standalone ``.safetensors`` file so users can run
``tmaplex infer`` (including ``--embeddings raw`` for TileFuse) from one authorized local file.

Every tensor is verified to reconstruct the original ``float32`` training checkpoint and official
MUSK tail with ``max_abs_diff == 0.0``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tmaplex import MODEL_NAME, __version__  # noqa: E402
from tmaplex.constants import FIRST_TUNED_LAYER, HALO, MUSK_ARCH, N_MARKERS, TAPS, WIN  # noqa: E402
from tmaplex.model import HEAD_DEFAULTS, build_musk, check_head_state, load_tmaplex, sha256_file  # noqa: E402
from tmaplex.params import display_names, markers  # noqa: E402


def _lossless_pack(t: torch.Tensor, allow_compact: bool) -> torch.Tensor:
    t = t.detach().cpu().float().contiguous()
    if allow_compact:
        for dt in (torch.float16, torch.bfloat16):
            c = t.to(dt)
            if torch.equal(c.float(), t):
                return c.contiguous()
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="TMAplex training checkpoint (best.pth)")
    ap.add_argument("--musk", required=True, help="official MUSK model.safetensors")
    ap.add_argument("--out-dir", required=True, help="local output directory")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "model.safetensors"

    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    state = ck["model"]
    halo = int(ck.get("halo", HALO))
    cfg = {**HEAD_DEFAULTS, "halo": halo}
    head_sd = {k[len("head."):]: v for k, v in state.items() if k.startswith("head.")}
    check_head_state(head_sd, cfg)
    other = [k for k in state if not k.startswith(("head.", "visual."))]
    assert not other, f"unexpected checkpoint keys: {other[:5]}"

    musk = build_musk(a.musk)
    m_enc = musk.beit3.encoder
    raw_layers_sd = m_enc.layers[FIRST_TUNED_LAYER:].state_dict()
    raw_ln_sd = m_enc.layer_norm.state_dict()

    tuned_prefixes = tuple(f"visual.beit3.encoder.layers.{i}." for i in range(FIRST_TUNED_LAYER, len(m_enc.layers))) + (
        "visual.beit3.encoder.layer_norm.",
    )
    export_sd: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if "relative_position_index" in k:
            continue
        is_tuned = k.startswith("head.") or k.startswith(tuned_prefixes)
        export_sd[k] = _lossless_pack(v, allow_compact=not is_tuned)
    for k, v in raw_layers_sd.items():
        if "relative_position_index" in k:
            continue
        export_sd[f"raw_layers.{k}"] = _lossless_pack(v, allow_compact=True)
    for k, v in raw_ln_sd.items():
        export_sd[f"raw_layer_norm.{k}"] = _lossless_pack(v, allow_compact=True)

    meta = {
        "format": "tmaplex_standalone",
        "model": MODEL_NAME,
        "tmaplex_version": __version__,
        "musk_arch": MUSK_ARCH,
        "first_tuned_layer": str(FIRST_TUNED_LAYER),
        "taps": json.dumps(list(TAPS)),
        "halo": str(halo),
        "head_config": json.dumps(cfg),
        "markers": json.dumps(markers()),
    }
    from safetensors.torch import save_file

    save_file(export_sd, str(out_file), metadata=meta)

    # Verify exact standalone load & bit-for-bit parameter reconstruction
    loaded, _ = load_tmaplex(out_file, device="cpu", raw_embeddings=True)
    rebuilt_vis = loaded.visual.state_dict()
    rebuilt_head = loaded.head.state_dict()
    rebuilt_raw_l = loaded.raw_layers.state_dict()
    rebuilt_raw_ln = loaded.raw_layer_norm.state_dict()

    max_diff = 0.0
    for k, v in state.items():
        if "relative_position_index" in k or v.numel() == 0:
            continue
        ref = rebuilt_head[k[5:]] if k.startswith("head.") else rebuilt_vis[k[7:]]
        max_diff = max(max_diff, float((ref.float() - v.float()).abs().max()))
    for k, v in raw_layers_sd.items():
        if "relative_position_index" in k or v.numel() == 0:
            continue
        max_diff = max(max_diff, float((rebuilt_raw_l[k].float() - v.float()).abs().max()))
    for k, v in raw_ln_sd.items():
        max_diff = max(max_diff, float((rebuilt_raw_ln[k].float() - v.float()).abs().max()))
    assert max_diff == 0.0, f"standalone reconstruction max_abs_diff={max_diff} != 0.0"

    digest = sha256_file(out_file)
    size_bytes = out_file.stat().st_size
    n_params_total = int(sum(v.numel() for v in export_sd.values()))
    n_params_predictor = int(sum(v.numel() for k, v in export_sd.items() if k.startswith(("visual.", "head."))))

    hf_config = {
        "architectures": ["TMAplex"],
        "model_type": "tmaplex",
        "tmaplex_version": __version__,
        "backbone": MUSK_ARCH,
        "target_mpp": 0.5076,
        "window_px": WIN,
        "halo_px": halo,
        "crop_px": WIN + 2 * halo,
        "subregions_per_window": [3, 3],
        "region_um": 32.5,
        "num_markers": N_MARKERS,
        "taps": list(TAPS),
        "first_tuned_layer": FIRST_TUNED_LAYER,
        "markers": markers(),
        "display_names": display_names(),
    }
    (out_dir / "config.json").write_text(json.dumps(hf_config, indent=2, ensure_ascii=False) + "\n")

    card = {
        "model": MODEL_NAME,
        "tmaplex_version": __version__,
        "weights": out_file.name,
        "format": "tmaplex_standalone",
        "sha256": digest,
        "bytes": size_bytes,
        "n_parameters_predictor": n_params_predictor,
        "n_parameters_with_raw_tail": n_params_total,
        "halo_px": halo,
        "window_px": WIN,
        "region_um": 32.5,
        "taps": list(TAPS),
        "first_tuned_layer": FIRST_TUNED_LAYER,
        "held_out_tma_validation": {
            "n_patients": 23,
            "n_tumour_patients": 19,
            "n_cores": 36,
            "n_valid_regions": 49203,
            "mean_regional_pearson_r": 0.747,
            "median_protein_pearson_r": 0.765,
            "within_patient_pearson_r": 0.679,
            "within_core_pearson_r": 0.687,
            "tumour_patient_median_pearson_r": 0.876,
            "within_core_coexpression_mae": 0.037,
            "shared_blocks_coexpression_mae": 0.117,
        },
    }
    (out_dir / "MODEL_CARD.json").write_text(json.dumps(card, indent=2) + "\n")
    print(json.dumps({"out": str(out_file), "bytes": size_bytes, "MiB": round(size_bytes / 2**20, 2),
                      "sha256": digest, "max_abs_diff": max_diff}, indent=2))


if __name__ == "__main__":
    main()
