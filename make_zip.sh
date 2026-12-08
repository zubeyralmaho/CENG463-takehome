#!/usr/bin/env bash
# Thin wrapper kept for convenience; the cross-platform logic lives in make_zip.py.
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
[ -x .venv/bin/python ] && PY=.venv/bin/python
exec "$PY" make_zip.py "$@"
