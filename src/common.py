"""Shared configuration, data loading, leakage-safe splits, preprocessing
pipelines, metrics and table/figure helpers for all five questions.

Design rules enforced here
--------------------------
* Only *stateless, row-wise* cleaning happens before the split (type casting,
  sentinel -> NaN, dropping exact duplicate rows). Every fitted transformation
  (imputation, scaling, encoding, discretisation) lives inside a scikit-learn
  ``Pipeline`` so it is re-fitted on the training data / training fold only.
* The partition is created once from a fixed seed and saved to
  ``results/artifacts/*_split.csv``. Development code can only reach the
  training and validation partitions; the test partition is returned only by
  ``load_*_test(final=True)``, which is called by ``final_test_evaluation.py``.
"""

from __future__ import annotations

import json
import os
import platform
import random
import re
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.impute import MissingIndicator, SimpleImputer  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import (  # noqa: E402
    KBinsDiscretizer,
    OneHotEncoder,
    StandardScaler,
)

# --------------------------------------------------------------------------
# Global configuration
# --------------------------------------------------------------------------
SEED = 463  # single global seed (course code); every random component uses it
N_JOBS = int(os.environ.get("N_JOBS", "-1"))
CV_FOLDS = 5
# Classification protocol: hyper-parameters are selected by mean CV PR-AUC (average precision,
# threshold-free, suited to the 11% positive class); the decision threshold of each selected
# model is then chosen by 5-fold CV on its own training data to maximise Macro-F1.
SELECTION_METRIC = "pr_auc"
THRESHOLD_GRID = np.round(np.arange(0.02, 0.99, 0.01), 2)

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGS = RESULTS / "figures"
ARTIFACTS = RESULTS / "artifacts"
for _d in (TABLES, FIGS, ARTIFACTS):
    _d.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*Bins whose width are too small.*")
warnings.filterwarnings("ignore", message=".*unknown categories.*")


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def cv_splitter(seed: int = SEED) -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)


# --------------------------------------------------------------------------
# Bank Marketing (classification, Q1/Q2/Q4/Q5)
# --------------------------------------------------------------------------
BANK_CSV = DATA_RAW / "bank" / "bank-additional-full.csv"
BANK_TARGET = "y"
BANK_NUMERIC = [
    "age", "campaign", "pdays", "previous",
    "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed",
]
BANK_CATEGORICAL = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]
BANK_FEATURES = BANK_NUMERIC + BANK_CATEGORICAL
# 'duration' is excluded from every valid model: it is only known after the
# call has ended (post-outcome information). It is used once, explicitly
# labelled INVALID, in the Q1 leakage demonstration.
BANK_LEAKY = "duration"
BANK_CLASS_NAMES = ["no", "yes"]
SPLIT_FRACTIONS = (0.60, 0.20, 0.20)  # train / validation / test


def load_bank_raw() -> pd.DataFrame:
    df = pd.read_csv(BANK_CSV, sep=";")
    df.insert(0, "row_order", np.arange(len(df)))  # file is in chronological order
    return df


def clean_bank(raw: pd.DataFrame) -> pd.DataFrame:
    """Stateless, row-wise cleaning only (safe before splitting)."""
    df = raw.copy()
    # Exact duplicate records (all original columns identical) are removed.
    orig_cols = [c for c in df.columns if c != "row_order"]
    df = df.loc[~df.duplicated(subset=orig_cols, keep="first")].copy()
    # pdays = 999 is a sentinel for "never contacted before" -> NaN; the
    # training-fitted imputer adds an explicit missing-indicator column.
    df["pdays"] = df["pdays"].astype(float).where(df["pdays"] != 999, np.nan)
    df[BANK_TARGET] = (df[BANK_TARGET] == "yes").astype(int)
    df[BANK_NUMERIC + [BANK_LEAKY]] = df[BANK_NUMERIC + [BANK_LEAKY]].astype(float)
    for c in BANK_CATEGORICAL:
        df[c] = df[c].astype(object)
    return df.reset_index(drop=True)


def make_split(y: np.ndarray, seed: int = SEED, stratify: bool = True,
               fractions=SPLIT_FRACTIONS) -> np.ndarray:
    """Return an array of partition labels ('train'/'val'/'test')."""
    idx = np.arange(len(y))
    f_tr, f_va, f_te = fractions
    strat = y if stratify else None
    idx_dev, idx_te = train_test_split(idx, test_size=f_te, random_state=seed, stratify=strat)
    strat_dev = y[idx_dev] if stratify else None
    idx_tr, idx_va = train_test_split(
        idx_dev, test_size=f_va / (f_tr + f_va), random_state=seed, stratify=strat_dev
    )
    part = np.empty(len(y), dtype=object)
    part[idx_tr], part[idx_va], part[idx_te] = "train", "val", "test"
    return part


def _bank_frame_with_split() -> pd.DataFrame:
    df = clean_bank(load_bank_raw())
    df["partition"] = make_split(df[BANK_TARGET].to_numpy(), SEED, stratify=True)
    out = ARTIFACTS / "bank_split.csv"
    if not out.exists():
        df[["row_order", "partition"]].to_csv(out, index=False)
    return df


def load_bank_dev(include_leaky: bool = False):
    """Training and validation partitions only (no test access)."""
    df = _bank_frame_with_split()
    cols = BANK_FEATURES + ([BANK_LEAKY] if include_leaky else [])
    tr, va = df[df.partition == "train"], df[df.partition == "val"]
    return (tr[cols].reset_index(drop=True), tr[BANK_TARGET].to_numpy(),
            va[cols].reset_index(drop=True), va[BANK_TARGET].to_numpy())


def load_bank_test(final: bool = False):
    if not final:
        raise PermissionError("Test partition is reserved for final_test_evaluation.py")
    df = _bank_frame_with_split()
    te = df[df.partition == "test"]
    return te[BANK_FEATURES].reset_index(drop=True), te[BANK_TARGET].to_numpy()


def bank_onehot() -> OneHotEncoder:
    # Categories seen < 20 times in the training data are merged into one
    # 'infrequent' column; categories unseen at fit time map to it as well
    # (or to all-zeros when a feature has no infrequent level).
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                         sparse_output=False)


def make_bank_preprocessor(kind: str = "linear", n_bins: int = 10,
                           strategy: str = "quantile", numeric=None,
                           categorical=None) -> ColumnTransformer:
    """Model-family specific, leakage-safe preprocessing.

    linear : median imputation (+ missing indicator) + standardisation for
             numeric columns; one-hot for categorical (LR, kNN, GaussianNB).
    tree   : median imputation (+ indicator), no scaling; one-hot categorical.
    binned : median imputation -> training-fitted discretisation into one-hot
             bins, plus a pdays missing indicator; one-hot categorical
             (Bernoulli / Multinomial Naive Bayes).
    """
    numeric = list(BANK_NUMERIC if numeric is None else numeric)
    categorical = list(BANK_CATEGORICAL if categorical is None else categorical)
    if kind == "linear":
        num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler())])
        return ColumnTransformer([("num", num, numeric),
                                  ("cat", bank_onehot(), categorical)])
    if kind == "tree":
        num = SimpleImputer(strategy="median", add_indicator=True)
        return ColumnTransformer([("num", num, numeric),
                                  ("cat", bank_onehot(), categorical)],
                                 verbose_feature_names_out=False)
    if kind == "binned":
        kw = dict(n_bins=n_bins, encode="onehot-dense", strategy=strategy, subsample=None)
        if strategy == "quantile":
            kw["quantile_method"] = "averaged_inverted_cdf"
        num = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("bins", KBinsDiscretizer(**kw))])
        return ColumnTransformer([("num", num, numeric),
                                  ("miss", MissingIndicator(features="all"), ["pdays"]),
                                  ("cat", bank_onehot(), categorical)])
    raise ValueError(kind)


# --------------------------------------------------------------------------
# California Housing (regression, Q3)
# --------------------------------------------------------------------------
HOUSING_CSV = DATA_RAW / "housing" / "housing.csv"
HOUSING_TARGET = "median_house_value"
HOUSING_NUMERIC = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
]
HOUSING_CATEGORICAL = ["ocean_proximity"]
HOUSING_FEATURES = HOUSING_NUMERIC + HOUSING_CATEGORICAL


def _housing_frame_with_split() -> pd.DataFrame:
    df = pd.read_csv(HOUSING_CSV)
    df.insert(0, "row_order", np.arange(len(df)))
    df["ocean_proximity"] = df["ocean_proximity"].astype(object)
    # Stratify the split on target quintiles so every partition covers the
    # full price range (incl. the capped top values).
    strata = pd.qcut(df[HOUSING_TARGET], 5, labels=False).to_numpy()
    part = make_split(strata, SEED, stratify=True)
    df["partition"] = part
    out = ARTIFACTS / "housing_split.csv"
    if not out.exists():
        df[["row_order", "partition"]].to_csv(out, index=False)
    return df


def load_housing_dev():
    df = _housing_frame_with_split()
    tr, va = df[df.partition == "train"], df[df.partition == "val"]
    return (tr[HOUSING_FEATURES].reset_index(drop=True), tr[HOUSING_TARGET].to_numpy(),
            va[HOUSING_FEATURES].reset_index(drop=True), va[HOUSING_TARGET].to_numpy())


def load_housing_test(final: bool = False):
    if not final:
        raise PermissionError("Test partition is reserved for final_test_evaluation.py")
    df = _housing_frame_with_split()
    te = df[df.partition == "test"]
    return te[HOUSING_FEATURES].reset_index(drop=True), te[HOUSING_TARGET].to_numpy()


def make_housing_preprocessor(scale: bool = True) -> ColumnTransformer:
    """Median imputation (+ indicator for total_bedrooms) and, for linear /
    distance-based models, standardisation; one-hot ocean_proximity with the
    first level dropped for linear models (avoids the dummy-variable trap) and
    levels with < 10 training rows (ISLAND) merged into 'infrequent'."""
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [("num", Pipeline(steps), HOUSING_NUMERIC),
         ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                               drop="first" if scale else None, sparse_output=False),
          HOUSING_CATEGORICAL)],
        verbose_feature_names_out=False,
    )


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def positive_scores(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def cls_metrics(y_true, y_pred, scores=None) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "precision_no": p[0], "recall_no": r[0], "f1_no": f[0],
        "precision_yes": p[1], "recall_yes": r[1], "f1_yes": f[1],
    }
    if scores is not None and len(np.unique(scores)) > 1:
        out["roc_auc"] = roc_auc_score(y_true, scores)
        out["pr_auc"] = average_precision_score(y_true, scores)
    elif scores is not None:  # constant scores (e.g. dummy): chance level
        out["roc_auc"] = 0.5
        out["pr_auc"] = float(np.mean(y_true))
    return out


def reg_metrics(y_true, y_pred) -> dict:
    err = np.asarray(y_true) - np.asarray(y_pred)
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((np.asarray(y_true) - np.mean(y_true)) ** 2)
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "R2": float(1 - ss_res / ss_tot)}


@contextmanager
def timer():
    t = {"start": time.perf_counter()}
    yield t
    t["seconds"] = time.perf_counter() - t["start"]


# --------------------------------------------------------------------------
# Output helpers: tables (CSV + LaTeX booktabs) and figures (PDF)
# --------------------------------------------------------------------------
def _tex_escape(s) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\~{}"),
                 ("^", r"\^{}")):
        s = s.replace(a, b)
    return s


def _fmt(v, floatfmt: str) -> str:
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "--"
        return format(v, floatfmt)
    if isinstance(v, (int, np.integer)):
        return f"{v:,d}".replace(",", "{,}")
    return _tex_escape(v)


def save_table(df: pd.DataFrame, name: str, caption: str, floatfmt: str = ".3f",
               index: bool = False, col_align: str | None = None, size: str = "small") -> None:
    """Write ``results/tables/<name>.csv`` and a LaTeX ``table`` environment
    ``results/tables/<name>.tex`` (label ``tab:<name>``)."""
    df.to_csv(TABLES / f"{name}.csv", index=index)
    caption = re.sub(r"(?<!\\)([_%#&])", r"\\\1", caption)  # escape raw _ % # & in captions
    d = df.reset_index() if index else df
    align = col_align or ("l" * 1 + "r" * (d.shape[1] - 1))
    lines = [r"\begin{table}[htbp]", r"\centering", rf"\{size}" if size else "",
             rf"\caption{{{caption}}}", rf"\label{{tab:{name}}}",
             r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
             rf"\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join(rf"\textbf{{{_tex_escape(c)}}}" for c in d.columns) + r" \\", r"\midrule"]
    for _, row in d.iterrows():
        lines.append(" & ".join(_fmt(v, floatfmt) for v in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    (TABLES / f"{name}.tex").write_text("\n".join(l for l in lines if l != ""))


def save_json(obj, name: str) -> None:
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    (ARTIFACTS / f"{name}.json").write_text(json.dumps(obj, indent=2, default=conv))


def load_json(name: str):
    return json.loads((ARTIFACTS / f"{name}.json").read_text())


# Fixed colour per model (colour follows the entity in every figure) plus a
# marker per model so identity never relies on colour alone.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GRAY = "#8a8984"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
MODEL_STYLE = {
    "Dummy": (GRAY, "x"),
    "LogReg": (PALETTE[0], "o"),
    "NaiveBayes": (PALETTE[1], "s"),
    "kNN": (PALETTE[2], "^"),
    "DecisionTree": (PALETTE[3], "D"),
    "RandomForest": (PALETTE[4], "v"),
    "AdaBoost": (PALETTE[5], "P"),
    "GradBoost": (PALETTE[6], "*"),
}
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "seq_blue", ["#f7fbff", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9,
        "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.edgecolor": "#b9b8b2", "axes.labelcolor": TEXT, "xtick.color": TEXT2,
        "ytick.color": TEXT2, "axes.grid": True, "grid.color": "#e6e5e0",
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.6, "lines.markersize": 5, "legend.frameon": False,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        "figure.constrained_layout.use": True,
    })


USD_K = matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:,.0f}k")


def save_fig(fig, name: str) -> None:
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(FIGS / f"{name}.png", dpi=130)
    plt.close(fig)


def environment_summary() -> dict:
    import sklearn
    import scipy
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
        "cpu_count": os.cpu_count(), "seed": SEED, "n_jobs": N_JOBS,
    }
    try:
        import subprocess
        info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                     capture_output=True, text=True).stdout.strip()
        mem = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
        info["ram_gb"] = round(int(mem) / 2**30, 1) if mem.strip() else None
    except Exception:  # non-macOS
        pass
    return info


style()
set_seeds()
