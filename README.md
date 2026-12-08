# CENG 463 Take-Home Midterm — code and results

Zübeyr Almaho (300201023). Repository / Colab link: https://github.com/zubeyralmaho/CENG463-takehome

All five questions run as plain Python scripts. Every table and figure in the report
is produced by the code into `results/`, and `report/main.tex` includes the files directly.

## Reproduce

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run_all.sh            # ~56 min on an Apple M4 (10 cores, 16 GB); N_JOBS=4 ./run_all.sh to limit cores
```

`run_all.sh` deletes `results/`, downloads and checksums the data, runs the scripts below in
order, runs the single final test evaluation, and compiles `report/main.pdf` (tectonic or latexmk).

On Windows (no bash) run the same steps by hand from the project folder:

```text
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python src\download_data.py
.venv\Scripts\python src\env_info.py
.venv\Scripts\python src\q1_data_leakage.py
.venv\Scripts\python src\q2_classifiers.py
.venv\Scripts\python src\q3_regression.py
.venv\Scripts\python src\q4_trees_ensembles.py
.venv\Scripts\python src\q5_robustness_selection.py
.venv\Scripts\python src\final_test_evaluation.py
```

(delete the `results` folder first for a from-scratch run). The submission archive is built with
`python make_zip.py` on any OS.

| Step | Script | Main outputs (`results/tables`, `results/figures`) |
|---|---|---|
| data | `src/download_data.py` | `data/raw/bank/bank-additional-full.csv`, `data/raw/housing/housing.csv` (SHA-256 pinned) |
| env | `src/env_info.py` | `environment` |
| Q1 | `src/q1_data_leakage.py` | audit, stratified vs random split, pipelines, two leakage demos, temporal/overlap checks |
| Q2 | `src/q2_classifiers.py` | Dummy/LogReg/NB/kNN tuning, validation metrics, confusion, ROC/PR, imbalance, error analysis |
| Q3 | `src/q3_regression.py` | housing audit, OLS/Ridge/Lasso/kNN/DT/RF, complexity + learning curves, coefficient paths, residuals |
| Q4 | `src/q4_trees_ensembles.py` | DT (Gini vs entropy, small tree, paths), RF/AdaBoost/GB studies, timing, MDI vs permutation |
| Q5 | `src/q5_robustness_selection.py` | fresh-seed CV, robustness (missing values, noise), paired bootstrap, MCDA + sensitivity, `q5_frozen.json` |
| test | `src/final_test_evaluation.py` | `q5_test_results`, `q5_test_ci`, `q3_test_results` (runs once; logs `TEST_EVALUATION_LOG.json`) |

Shared code: `src/common.py` (seed, paths, data loading, splits, preprocessing, metrics, table/figure
writers) and `src/models.py` (model builders, CV tuning). MCDA weights and ordinal scores:
`src/q5_mcda_config.json`.

## Protocol rules enforced in code

* Seed 463 everywhere; partitions 60/20/20 (classification stratified on `y`, regression on target
  quintiles); split indices saved in `results/artifacts/*_split.csv`.
* Only stateless cleaning before the split (exact-duplicate removal, `pdays`=999 → NaN, dropping the
  post-outcome `duration`). Imputation, scaling, encoding and discretisation are pipeline steps,
  refitted inside every CV training fold.
* Tuning: stratified 5-fold CV on the training partition; selection metric PR-AUC (classification) or
  RMSE (regression). Each selected classifier gets a decision threshold chosen by a second 5-fold CV on
  its own training data (max Macro-F1). The validation partition is used for diagnostics only.
* The test partitions can only be loaded with `load_*_test(final=True)`, which is called by
  `final_test_evaluation.py` after `q5_frozen.json` has been written. The script refuses a second run
  unless `--force` is given.

## Data

* Bank Marketing — Moro, Cortez & Rita (2014), UCI ML Repository, CC BY 4.0.
* California Housing — Pace & Barry (1997); CSV from Géron, *Hands-On ML* (handson-ml2 repository).

## Environment

Python 3.13.12, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2
(see `results/tables/environment.csv` for the hardware used).
