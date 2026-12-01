#!/usr/bin/env python3
"""Minimal test runner for environments without pytest:  python tests/run_tests.py

(With pytest installed, ``pytest tests`` runs the same tests.)
"""
from __future__ import annotations

import importlib.util
import sys
import time
import traceback
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    results = {"passed": 0, "failed": 0, "skipped": 0}
    for f in sorted(HERE.glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(f.stem, f)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception:
            print(f"ERROR importing {f.name}")
            traceback.print_exc()
            results["failed"] += 1
            continue
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            fn = getattr(mod, name)
            t0 = time.time()
            try:
                fn()
                results["passed"] += 1
                print(f"PASS {f.name}::{name} ({time.time() - t0:.1f}s)", flush=True)
            except unittest.SkipTest as e:
                results["skipped"] += 1
                print(f"SKIP {f.name}::{name} ({e})", flush=True)
            except Exception:
                results["failed"] += 1
                print(f"FAIL {f.name}::{name}", flush=True)
                traceback.print_exc()
    print(results)
    return 1 if results["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
