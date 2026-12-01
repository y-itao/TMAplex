#!/usr/bin/env python3
"""Download open-access TCGA diagnostic slides from the NCI Genomic Data Commons by file UUID.

    python examples/tcga_demo/download_gdc.py --uuid e0a4cd26-126f-4b2d-9db5-2976a4599de1 --out data/tcga
    python examples/tcga_demo/download_gdc.py --uuid-list examples/msi_tcga/tcga_stad_slides.csv --out data/tcga

The file is saved under its original GDC file name (e.g. ``TCGA-HU-A4GN-01Z-00-DX1.<id>.svs``)
and checked against the GDC md5 and size.  Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

GDC = "https://api.gdc.cancer.gov"


def metadata(uuid: str) -> dict:
    url = f"{GDC}/files/{uuid}?fields=file_name,file_size,md5sum,access,cases.submitter_id"
    with urllib.request.urlopen(url, timeout=60) as r:
        d = json.load(r)["data"]
    if d.get("access") != "open":
        raise SystemExit(f"{uuid}: not an open-access file")
    return d


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(uuid: str, out_dir: Path, retries: int = 3) -> Path:
    meta = metadata(uuid)
    dest = out_dir / meta["file_name"]
    if dest.exists() and dest.stat().st_size == int(meta["file_size"]) and md5(dest) == meta["md5sum"]:
        print(f"[gdc] exists {dest.name}")
        return dest
    out_dir.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(f"{GDC}/data/{uuid}", headers={"User-Agent": "tmaplex-demo/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, part.open("wb") as f:
                done, t0 = 0, time.time()
                while True:
                    b = r.read(8 << 20)
                    if not b:
                        break
                    f.write(b)
                    done += len(b)
                    sys.stdout.write(f"\r[gdc] {meta['file_name'][:40]} {done / 2**20:8.1f} / "
                                     f"{int(meta['file_size']) / 2**20:.1f} MB")
                    sys.stdout.flush()
            print()
            if part.stat().st_size != int(meta["file_size"]) or md5(part) != meta["md5sum"]:
                raise IOError("size/md5 mismatch")
            part.replace(dest)
            return dest
        except Exception as exc:  # retry on network errors
            print(f"\n[gdc] attempt {attempt} failed: {exc!r}")
            time.sleep(5 * attempt)
    raise SystemExit(f"could not download {uuid}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uuid", nargs="*", default=[], help="GDC file UUID(s)")
    ap.add_argument("--uuid-list", help="CSV with a file_id column (e.g. examples/msi_tcga/tcga_stad_slides.csv)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    uuids = list(a.uuid)
    if a.uuid_list:
        with open(a.uuid_list, newline="") as f:
            uuids += [r["file_id"] for r in csv.DictReader(f)]
    if not uuids:
        raise SystemExit("give --uuid or --uuid-list")
    for u in uuids:
        print(download(u, Path(a.out)))


if __name__ == "__main__":
    main()
