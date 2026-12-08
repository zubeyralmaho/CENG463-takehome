#!/usr/bin/env bash
# Reproduce every table and figure from scratch, then compile the report.
#   ./run_all.sh            full run (about 56 min on an Apple M4, 10 cores)
#   N_JOBS=4 ./run_all.sh   limit parallelism
# Requires: Python 3.13 and (for the PDF) tectonic or pdflatex/latexmk.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-.venv/bin/python}
if [ ! -x "$PY" ]; then
  python3.13 -m venv .venv
  .venv/bin/pip install -q -r requirements.txt
  PY=.venv/bin/python
fi
PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"   # absolute path
export PYTHONHASHSEED=0 MPLBACKEND=Agg

rm -rf results && mkdir -p results/tables results/figures results/artifacts
"$PY" src/download_data.py
cd src
for step in env_info q1_data_leakage q2_classifiers q3_regression q4_trees_ensembles q5_robustness_selection; do
  echo "=== $step ($(date +%H:%M:%S))"
  "$PY" -W ignore "$step.py"
done
echo "=== final_test_evaluation ($(date +%H:%M:%S))"
"$PY" -W ignore final_test_evaluation.py
cd ..

if command -v tectonic >/dev/null 2>&1; then
  (cd report && tectonic -X compile main.tex)
elif command -v latexmk >/dev/null 2>&1; then
  (cd report && latexmk -pdf -interaction=nonstopmode main.tex)
else
  echo "No LaTeX engine found: results are in results/, compile report/main.tex manually."
fi
echo "=== done ($(date +%H:%M:%S))"
