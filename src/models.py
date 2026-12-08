"""Model builders shared by Q2, Q4, Q5 and the final test evaluation.

Every builder returns an unfitted scikit-learn ``Pipeline`` (preprocessing +
model), so cross-validation always refits preprocessing inside each training
fold. Hyper-parameters are plain JSON-serialisable dicts, which lets Q5 and the
final evaluation rebuild the frozen configurations exactly.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import ParameterGrid, cross_val_predict, cross_validate
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from common import N_JOBS, SEED, SELECTION_METRIC, THRESHOLD_GRID, cv_splitter, make_bank_preprocessor

SCORING = {"macro_f1": "f1_macro", "roc_auc": "roc_auc", "pr_auc": "average_precision",
           "accuracy": "accuracy"}


class BalancedFit(ClassifierMixin, BaseEstimator):
    """Fit ``estimator`` with 'balanced' sample weights computed from the
    labels it is fitted on (i.e. from the training fold only). Used for the
    boosting models, which accept ``sample_weight`` but not ``class_weight``."""

    def __init__(self, estimator=None, balanced: bool = True):
        self.estimator = estimator
        self.balanced = balanced

    def fit(self, X, y):
        sw = compute_sample_weight("balanced", y) if self.balanced else None
        self.estimator_ = clone(self.estimator).fit(X, y, sample_weight=sw)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)

    def staged_predict_proba(self, X):
        yield from self.estimator_.staged_predict_proba(X)

    @property
    def feature_importances_(self):
        return self.estimator_.feature_importances_


class UnderSampled(ClassifierMixin, BaseEstimator):
    """Training-only random under-sampling of the majority class before
    fitting ``estimator`` (ratio = majority/minority rows kept). Because it
    happens inside ``fit``, it never touches validation folds or partitions."""

    def __init__(self, estimator=None, ratio: float = 1.0, random_state: int = SEED):
        self.estimator = estimator
        self.ratio = ratio
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        classes, counts = np.unique(y, return_counts=True)
        minority = classes[np.argmin(counts)]
        idx_min = np.flatnonzero(y == minority)
        idx_maj = np.flatnonzero(y != minority)
        keep = rng.choice(idx_maj, size=min(len(idx_maj), int(self.ratio * len(idx_min))), replace=False)
        idx = np.sort(np.concatenate([idx_min, keep]))
        Xs = X[idx] if not hasattr(X, "iloc") else X.iloc[idx]
        self.estimator_ = clone(self.estimator).fit(Xs, y[idx])
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)


class ThresholdTuned(ClassifierMixin, BaseEstimator):
    """Wrap a probabilistic pipeline with a decision threshold chosen by
    stratified 5-fold CV on the data passed to ``fit`` (out-of-fold P(yes),
    threshold maximising Macro-F1 over THRESHOLD_GRID); the pipeline is then
    refitted on all of that data. Nothing outside ``fit``'s data is used."""

    def __init__(self, estimator=None, cv_seed: int = SEED, n_jobs: int = 1):
        self.estimator = estimator
        self.cv_seed = cv_seed
        self.n_jobs = n_jobs

    def fit(self, X, y):
        y = np.asarray(y)
        oof = cross_val_predict(clone(self.estimator), X, y, cv=cv_splitter(self.cv_seed),
                                method="predict_proba", n_jobs=self.n_jobs)[:, 1]
        scores = [f1_score(y, (oof >= t).astype(int), average="macro") for t in THRESHOLD_GRID]
        self.threshold_ = float(THRESHOLD_GRID[int(np.argmax(scores))])
        self.oof_macro_f1_ = float(np.max(scores))
        t0 = time.perf_counter()
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.refit_time_ = time.perf_counter() - t0
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold_).astype(int)

    def __getitem__(self, key):  # pipeline-style access: model["pre"], model["m"]
        return self.estimator_[key]


def _pipe(pre, model) -> Pipeline:
    return Pipeline([("pre", pre), ("m", model)])


def build(name: str, params: dict | None = None, n_jobs: int = N_JOBS) -> Pipeline:
    p = dict(params or {})
    if name == "Dummy":
        return _pipe(make_bank_preprocessor("linear"), DummyClassifier(strategy="most_frequent"))
    if name == "LogReg":
        return _pipe(make_bank_preprocessor("linear"),
                     LogisticRegression(C=p.get("C", 1.0), class_weight=p.get("class_weight"),
                                        max_iter=5000))
    if name == "NaiveBayes":
        variant = p.get("variant", "bernoulli")
        if variant == "gaussian":
            return _pipe(make_bank_preprocessor("linear"),
                         GaussianNB(var_smoothing=p.get("var_smoothing", 1e-9),
                                    priors=None if p.get("fit_prior", True) else [0.5, 0.5]))
        cls = BernoulliNB if variant == "bernoulli" else MultinomialNB
        return _pipe(make_bank_preprocessor("binned", n_bins=p.get("n_bins", 10)),
                     cls(alpha=p.get("alpha", 1.0), fit_prior=p.get("fit_prior", True)))
    if name == "kNN":
        knn = KNeighborsClassifier(n_neighbors=p.get("n_neighbors", 15), weights=p.get("weights", "uniform"),
                                   p=p.get("p", 2), n_jobs=1)
        if p.get("undersample_ratio"):
            knn = UnderSampled(knn, ratio=p["undersample_ratio"])
        return _pipe(make_bank_preprocessor("linear"), knn)
    if name == "DecisionTree":
        return _pipe(make_bank_preprocessor("tree"),
                     DecisionTreeClassifier(criterion=p.get("criterion", "gini"), max_depth=p.get("max_depth"),
                                            min_samples_leaf=p.get("min_samples_leaf", 1),
                                            ccp_alpha=p.get("ccp_alpha", 0.0),
                                            class_weight=p.get("class_weight"), random_state=SEED))
    if name == "RandomForest":
        return _pipe(make_bank_preprocessor("tree"),
                     RandomForestClassifier(n_estimators=p.get("n_estimators", 300), max_depth=p.get("max_depth"),
                                            max_features=p.get("max_features", "sqrt"),
                                            min_samples_leaf=p.get("min_samples_leaf", 1),
                                            class_weight=p.get("class_weight"), n_jobs=n_jobs,
                                            random_state=SEED))
    if name == "AdaBoost":
        base = DecisionTreeClassifier(max_depth=p.get("base_depth", 1), random_state=SEED)
        ada = AdaBoostClassifier(estimator=base, n_estimators=p.get("n_estimators", 200),
                                 learning_rate=p.get("learning_rate", 1.0), random_state=SEED)
        return _pipe(make_bank_preprocessor("tree"), BalancedFit(ada, balanced=p.get("balanced", True)))
    if name == "GradBoost":
        gb = GradientBoostingClassifier(n_estimators=p.get("n_estimators", 200),
                                        learning_rate=p.get("learning_rate", 0.1),
                                        max_depth=p.get("max_depth", 3), subsample=p.get("subsample", 1.0),
                                        random_state=SEED)
        return _pipe(make_bank_preprocessor("tree"), BalancedFit(gb, balanced=p.get("balanced", True)))
    raise ValueError(name)


def final(name: str, params: dict | None = None, n_jobs: int = N_JOBS):
    """Deployed form of a selected configuration: the pipeline plus a CV-tuned
    decision threshold (the majority-class dummy needs no threshold)."""
    pipe = build(name, params, n_jobs=n_jobs)
    return pipe if name == "Dummy" else ThresholdTuned(pipe)


def describe(params: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items())


def tune(name: str, grid, X, y, n_jobs: int = N_JOBS, train_scores: bool = True,
         cv_seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """Exhaustive search: every configuration is scored with the *same*
    stratified 5-fold split of the training partition. Preprocessing is part of
    the pipeline, so it is refitted inside each training fold. Selection metric:
    mean CV PR-AUC (ties broken by the smaller CV standard deviation); Macro-F1
    and accuracy here are at the default threshold 0.5 and only reported."""
    configs = list(ParameterGrid(grid))

    def run(cfg):
        r = cross_validate(build(name, cfg, n_jobs=1), X, y, cv=cv_splitter(cv_seed), scoring=SCORING,
                           n_jobs=1, return_train_score=train_scores)
        rec = {"model": name, "params": json.dumps(cfg, sort_keys=True)} | cfg
        for k in SCORING:
            rec[f"cv_{k}_mean"] = r[f"test_{k}"].mean()
            rec[f"cv_{k}_std"] = r[f"test_{k}"].std()
            if train_scores:
                rec[f"train_{k}_mean"] = r[f"train_{k}"].mean()
        rec["fit_time_s"] = r["fit_time"].mean()
        return rec

    recs = Parallel(n_jobs=n_jobs)(delayed(run)(c) for c in configs)
    df = pd.DataFrame(recs).sort_values([f"cv_{SELECTION_METRIC}_mean", f"cv_{SELECTION_METRIC}_std"],
                                        ascending=[False, True]).reset_index(drop=True)
    return df, json.loads(df.loc[0, "params"])


def grid_table(grids: dict) -> pd.DataFrame:
    rows = []
    for model, grid in grids.items():
        for g in (grid if isinstance(grid, list) else [grid]):
            for k, v in g.items():
                rows.append((model, k, ", ".join("None" if x is None else str(x) for x in v)))
    return pd.DataFrame(rows, columns=["Model", "Hyper-parameter", "Values searched"])


def tune_staged(name: str, grid: dict, n_list, X, y, n_jobs: int = N_JOBS,
                cv_seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """CV tuning for boosting models: one fit with max(n_list) estimators per
    configuration and fold, scored at every n in n_list through
    ``staged_predict_proba`` (identical folds/metric to ``tune``)."""
    configs = list(ParameterGrid(grid))
    n_max, n_set = max(n_list), set(n_list)
    folds = list(cv_splitter(cv_seed).split(X, y))

    def run(cfg, k):
        tr, va = folds[k]
        pipe = build(name, cfg | {"n_estimators": n_max}, n_jobs=1).fit(X.iloc[tr], y[tr])
        Z, yv = pipe["pre"].transform(X.iloc[va]), y[va]
        out = []
        for i, proba in enumerate(pipe["m"].staged_predict_proba(Z), start=1):
            if i in n_set:
                p = proba[:, 1]
                pred = (p >= 0.5).astype(int)
                out.append({"params": json.dumps(cfg | {"n_estimators": i}, sort_keys=True), "fold": k,
                            "macro_f1": f1_score(yv, pred, average="macro"), "roc_auc": roc_auc_score(yv, p),
                            "pr_auc": average_precision_score(yv, p), "accuracy": accuracy_score(yv, pred)})
        return out

    recs = Parallel(n_jobs=n_jobs)(delayed(run)(c, k) for c in configs for k in range(len(folds)))
    raw = pd.DataFrame([r for rs in recs for r in rs])
    g = raw.groupby("params")
    df = pd.DataFrame({"model": name, "params": list(g.groups)})
    for k in SCORING:
        df[f"cv_{k}_mean"] = g[k].mean().values
        df[f"cv_{k}_std"] = g[k].std(ddof=0).values
    df = pd.concat([df, pd.DataFrame([json.loads(p) for p in df.params])], axis=1)
    df = df.sort_values([f"cv_{SELECTION_METRIC}_mean", f"cv_{SELECTION_METRIC}_std"],
                        ascending=[False, True]).reset_index(drop=True)
    return df, json.loads(df.loc[0, "params"])
