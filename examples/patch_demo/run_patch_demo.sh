#!/usr/bin/env bash
# Run the self-contained 2-patch TMAplex demo and verify against reference values.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

if [[ -n "${WEIGHTS:-}" ]]; then set -- "$@" --weights "$WEIGHTS"; fi
if [[ -n "${DEVICE:-}" ]]; then set -- "$@" --device "$DEVICE"; fi
if [[ -n "${OUT:-}" ]]; then set -- "$@" --out "$OUT"; fi

exec python examples/patch_demo/run_patch_demo.py "$@"
