"""Command-line interface: ``tmaplex {infer, readouts, preview, tilefuse}``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__

SLIDE_SUFFIXES = {".svs", ".tif", ".tiff", ".ndpi", ".vms", ".vmu", ".scn", ".mrxs", ".svslide",
                  ".bif", ".dcm", ".png", ".jpg", ".jpeg"}


def _expand_slides(items: list[str]) -> list[Path]:
    out: list[Path] = []
    for it in items:
        if it.startswith("@"):
            out += [Path(l.strip()) for l in Path(it[1:]).read_text().splitlines() if l.strip()]
            continue
        p = Path(it)
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in SLIDE_SUFFIXES)
        else:
            out.append(p)
    return out


def _device(arg: str) -> str:
    if arg != "auto":
        return arg
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------------- infer

def cmd_infer(a) -> int:
    from .infer import infer_slide
    from .model import load_tmaplex

    slides = _expand_slides(a.slides)
    if not slides:
        print("no slides found", file=sys.stderr)
        return 2
    if a.name and len(slides) > 1:
        print("--name can only be used with a single slide", file=sys.stderr)
        return 2
    device = _device(a.device)
    precision = a.precision or ("bf16" if device.startswith("cuda") else "fp32")
    model, info = load_tmaplex(a.weights, device=device, raw_embeddings=(a.embeddings == "raw"))
    print(f"[tmaplex] model ready on {device} ({precision}); weights={info['weights']}", flush=True)
    results = []
    for s in slides:
        try:
            r = infer_slide(model, s, a.out, name=a.name, mpp=a.mpp, device=device, batch=a.batch,
                            workers=a.workers, embeddings=a.embeddings, precision=precision,
                            png=not a.no_png, png_all=a.png_all, overwrite=a.overwrite, stride=a.stride,
                            model_info=info)
        except Exception as exc:
            r = {"slide": s.name, "status": "failed", "error": repr(exc)}
            print(f"[tmaplex] FAILED {s}: {exc!r}", file=sys.stderr, flush=True)
        results.append(r)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "tmaplex_infer_summary.json").write_text(json.dumps(results, indent=2) + "\n")
    return 0 if all(r.get("status") in ("completed", "exists", "skipped") for r in results) else 1


# ---------------------------------------------------------------------- readouts

def _readout_worker(args):
    path, kw = args
    from .readouts import map_readouts

    return map_readouts(path, **kw)


def cmd_readouts(a) -> int:
    import pandas as pd

    from .readouts import aggregate, find_maps

    maps = find_maps(a.maps)
    if not maps:
        print("no maps found", file=sys.stderr)
        return 2
    kw = {"all_pairs": a.all_pairs, "radii": tuple(a.radius)}
    jobs = [(str(p), kw) for p in maps]
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(_readout_worker, jobs))
    else:
        rows = [_readout_worker(j) for j in jobs]
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[tmaplex] {len(df)} slides -> {out}", flush=True)
    if a.groups:
        g = pd.read_csv(a.groups, dtype=str)
        g = g[[a.slide_col, a.group_col]].rename(columns={a.slide_col: "slide_id"})
        merged = df.merge(g, on="slide_id", how="inner")
        missing = sorted(set(df.slide_id) - set(merged.slide_id))
        if missing:
            print(f"[tmaplex] {len(missing)} slides without a group are left out, e.g. {missing[:3]}",
                  file=sys.stderr)
        pat = aggregate(merged, a.group_col)
        pout = Path(a.patient_out) if a.patient_out else out.with_name(out.stem + "_by_" + a.group_col + ".csv")
        pat.to_csv(pout, index=False)
        print(f"[tmaplex] {len(pat)} {a.group_col} groups -> {pout}", flush=True)
    return 0


def cmd_preview(a) -> int:
    from .readouts import find_maps
    from .viz import save_previews

    for p in find_maps(a.maps):
        out = Path(a.out) if a.out else p.parent
        out.mkdir(parents=True, exist_ok=True)
        print(save_previews(p, out, overview=True, per_marker=a.png_all))
    return 0


# ---------------------------------------------------------------------- tilefuse

def _tilefuse_inputs(a, need_labels=True):
    import pandas as pd

    from .tilefuse import load_bags, patient_table

    t = pd.read_csv(a.table, dtype={a.id_col: str, a.slide_col: str})
    device = _device(a.device)
    bags = load_bags(t, a.maps_dir, a.emb_dir, a.id_col, a.slide_col, device)
    pt = None
    if need_labels:
        pt = patient_table(t, a.task, a.id_col, a.label_col, a.time_col, a.event_col,
                           a.fold_col if getattr(a, "fold_col", None) else None)
    return t, bags, pt, device


def _config(a, arm):
    from .tilefuse import TrainConfig

    return TrainConfig(arm=arm, task=a.task, epochs=a.epochs, lr=a.lr, weight_decay=a.weight_decay,
                       grad_accum=a.grad_accum, dropout=a.dropout, n_bins=a.n_bins, seed=a.seed)


def cmd_tilefuse_cv(a) -> int:
    from .tilefuse import ARMS, cross_validate

    arms = [x for x in a.arms.split(",") if x]
    if not set(arms) <= set(ARMS):
        print(f"unknown arm(s) {sorted(set(arms) - set(ARMS))}; choose from {ARMS}", file=sys.stderr)
        return 2
    _, bags, pt, device = _tilefuse_inputs(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    oof = pt[["patient_id", "fold"]].copy()
    for arm in arms:
        res = cross_validate(bags, pt, _config(a, arm), out / "models" if a.save_models else None, device)
        summaries.append(res["summary"])
        oof[arm] = res["oof"]
        print(json.dumps(res["summary"]), flush=True)
    oof.to_csv(out / "oof_predictions.csv", index=False)
    (out / "cv_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    return 0


def cmd_tilefuse_train(a) -> int:
    from .tilefuse import fit, save_model

    _, bags, pt, device = _tilefuse_inputs(a)
    cfg = _config(a, a.arm)
    model = fit(bags, pt, cfg, device)
    save_model(model, cfg, a.out, {"n_patients": int(len(pt)), "tmaplex_version": __version__})
    print(f"[tilefuse] model saved to {a.out}", flush=True)
    return 0


def cmd_tilefuse_predict(a) -> int:
    import numpy as np
    import pandas as pd

    from .tilefuse import load_bags, load_model, predict

    t = pd.read_csv(a.table, dtype={a.id_col: str, a.slide_col: str})
    device = _device(a.device)
    model, cfg = load_model(a.model, device)
    bags = load_bags(t, a.maps_dir, a.emb_dir, a.id_col, a.slide_col, device)
    uids = list(bags)
    pred, att = predict(model, bags, uids, cfg, return_attention=True)
    col = "probability" if cfg.task == "binary" else "risk"
    pd.DataFrame({a.id_col: uids, col: pred}).to_csv(a.out, index=False)
    if a.attention_out:
        np.savez_compressed(a.attention_out, **{u: v for u, v in att.items()})
    print(f"[tilefuse] {len(uids)} predictions -> {a.out}", flush=True)
    return 0


# --------------------------------------------------------------------------- main

def build_parser() -> argparse.ArgumentParser:
    from .tilefuse import ARMS

    ap = argparse.ArgumentParser(prog="tmaplex", description="TMAplex: virtual spatial proteomics from H&E")
    ap.add_argument("--version", action="version", version=f"tmaplex {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("infer", help="H&E whole-slide image(s) or patch(es) -> 33-protein regional maps")
    p.add_argument("slides", nargs="+", help="slide/image files, directories, or @list.txt")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--weights", help="local model.safetensors path, folder, or hf_hub:<owner>/<repo> "
                                     "(default: $TMAPLEX_WEIGHTS or weights/model.safetensors)")
    p.add_argument("--mpp", type=float, help="override scan resolution (um/px); required for plain PNG/JPEG patches")
    p.add_argument("--name", help="output stem (single slide only); default: slide file name")
    p.add_argument("--device", default="auto")
    p.add_argument("--precision", choices=["bf16", "fp32"], help="default bf16 on GPU, fp32 on CPU")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=4, help="slide-reading worker processes")
    p.add_argument("--stride", type=int, default=192,
                   help="window step in resampled pixels (192 = non-overlapping, as in the paper; 64 = "
                        "3x overlap, regions averaged)")
    p.add_argument("--embeddings", choices=["raw", "tmaplex", "none"], default="raw",
                   help="per-window embeddings to save: frozen MUSK (raw, default H&E input of TileFuse), "
                        "the fine-tuned TMAplex backbone, or none")
    p.add_argument("--no-png", action="store_true", help="do not write the overview preview")
    p.add_argument("--png-all", action="store_true", help="also write one PNG per protein")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_infer)

    p = sub.add_parser("readouts", help="maps -> CODEX-calibrated spatial readouts (slide and patient level)")
    p.add_argument("maps", nargs="+", help="map files or directories")
    p.add_argument("--out", required=True, help="slide-level CSV")
    p.add_argument("--groups", help="CSV mapping slides to patients (for patient-level readouts)")
    p.add_argument("--slide-col", default="slide_id")
    p.add_argument("--group-col", default="patient_id")
    p.add_argument("--patient-out", help="patient-level CSV (default: <out>_by_<group-col>.csv)")
    p.add_argument("--all-pairs", action="store_true", help="colocalisation for all 528 protein pairs")
    p.add_argument("--radius", type=int, nargs="+", default=[3], help="neighbourhood radius in regions (3 = 7x7)")
    p.add_argument("--workers", type=int, default=1)
    p.set_defaults(func=cmd_readouts)

    p = sub.add_parser("preview", help="render PNG previews of existing maps")
    p.add_argument("maps", nargs="+")
    p.add_argument("--out")
    p.add_argument("--png-all", action="store_true")
    p.set_defaults(func=cmd_preview)

    tf = sub.add_parser("tilefuse", help="TileFuse multiple-instance learning (tilefuse, he_only, concat)")
    tsub = tf.add_subparsers(dest="tcmd", required=True)

    def common(q, labels=True):
        q.add_argument("--table", required=True,
                       help="CSV with one row per slide: patient id, slide id (+ labels / fold)")
        q.add_argument("--maps-dir", required=True, help="directory with <slide_id>.maps.npz")
        q.add_argument("--emb-dir", help="directory with <slide_id>.emb.npz (default: --maps-dir)")
        q.add_argument("--id-col", default="patient_id")
        q.add_argument("--slide-col", default="slide_id")
        q.add_argument("--device", default="auto")
        if labels:
            q.add_argument("--task", choices=["binary", "survival"], required=True)
            q.add_argument("--label-col", default="label")
            q.add_argument("--time-col", default="time")
            q.add_argument("--event-col", default="event")
            q.add_argument("--epochs", type=int, default=20)
            q.add_argument("--lr", type=float, default=2e-4)
            q.add_argument("--weight-decay", type=float, default=1e-5)
            q.add_argument("--grad-accum", type=int, default=8)
            q.add_argument("--dropout", type=float, default=0.25)
            q.add_argument("--n-bins", type=int, default=4)
            q.add_argument("--seed", type=int, default=0)

    q = tsub.add_parser("cv", help="patient-level cross-validation (out-of-fold predictions)")
    common(q)
    q.add_argument("--fold-col", default="fold", help="integer fold; negative = training only")
    q.add_argument("--arms", default=",".join(ARMS), help=f"comma-separated subset of {', '.join(ARMS)}")
    q.add_argument("--save-models", action="store_true")
    q.add_argument("--out", required=True)
    q.set_defaults(func=cmd_tilefuse_cv)

    q = tsub.add_parser("train", help="train one model on all patients of the table")
    common(q)
    q.add_argument("--arm", choices=list(ARMS), default="tilefuse")
    q.add_argument("--out", required=True, help="model directory")
    q.set_defaults(func=cmd_tilefuse_train, fold_col=None)

    q = tsub.add_parser("predict", help="score new slides/patients with a trained model")
    common(q, labels=False)
    q.add_argument("--model", required=True)
    q.add_argument("--out", required=True, help="CSV of predictions")
    q.add_argument("--attention-out", help="optional NPZ with per-window attention weights")
    q.set_defaults(func=cmd_tilefuse_predict)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return int(a.func(a) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
