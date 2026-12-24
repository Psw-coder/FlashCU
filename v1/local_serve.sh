#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${V1_PYTHON:-$ROOT/.venv-local/bin/python}"
exec "$PYTHON" "$ROOT/v1/local_v1.py" "${1:-serve}"
