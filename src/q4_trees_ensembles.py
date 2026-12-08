"""Question 4 - Decision trees, bagging and boosting (Bank Marketing).

Same protocol as Q2: every candidate is tuned by the same stratified 5-fold CV
on the training partition (selection metric: Macro-F1), refitted on the full
training partition and examined on the validation partition. The strongest
non-tree classifier of Q2 is included as the reference. No test data is used.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, plot_tree

from common import (
    ARTIFACTS, BANK_CATEGORICAL, BANK_NUMERIC, GRAY, MODEL_STYLE, PALETTE, SEED,
    cls_metrics, load_bank_dev, load_json, make_bank_preprocessor, plt, positive_scores, save_fig, save_json,
    save_table,
)
from models import build, describe, final, grid_table, tune, tune_staged

GRIDS = {
    "DecisionTree": {"criterion": ["gini", "entropy"], "max_depth": [3, 4, 5, 6, 8, 10, 12, 15, None],
                     "min_samples_leaf": [1, 5, 10, 20, 50, 100], "ccp_alpha": [0.0, 1e-4, 3e-4, 1e-3],
                     "class_weight": [None, "balanced"]},
    # n_estimators and max_features=1.0 (plain bagging) are studied separately in rf_study();
    # 150 trees keep the 270 CV fits affordable (validation Macro-F1 is flat beyond ~100 trees).
    "RandomForest": {"n_estimators": [150], "max_depth": [4, 6, 8, 12, 16, None], "max_features": ["sqrt", 0.3, 0.6],
                     "min_samples_leaf": [1, 5, 20], "class_weight": [None, "balanced_subsample"]},
    # Boosting: n_estimators is scored from staged predictions of a single 700-estimator fit per fold.
    "AdaBoost": {"n_estimators": [10, 25, 50, 100, 200, 400, 700], "learning_rate": [0.03, 0.1, 0.3, 1.0],
                 "base_depth": [1, 2, 3, 4], "balanced": [False, True]},
    "GradBoost": {"n_estimators": [25, 50, 100, 200, 400, 700], "learning_rate": [0.01, 0.03, 0.1, 0.3],
                  "max_depth": [2, 3, 4, 5], "subsample": [0.8], "balanced": [False, True]},
}
TREE_MODELS = list(GRIDS)
ECON = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]


def original_feature(col: str) -> str:
    """Map a preprocessed column name back to the raw input it came from."""
    if col.startswith("missingindicator_"):
        return col.replace("missingindicator_", "")
    if col in BANK_NUMERIC:
        return col
    for c in sorted(BANK_CATEGORICAL, key=len, reverse=True):
        if col.startswith(c + "_"):
            return c
    return col


def fit_eval(pipe, Xtr, ytr, Xva, yva):
    """Fit the deployed form (pipeline + CV-tuned threshold) on the training partition and
    assess it on validation; fit time = the single final refit (excludes threshold CV)."""
    t0 = time.perf_counter(); pipe.fit(Xtr, ytr); fit_s = time.perf_counter() - t0
    fit_s = getattr(pipe, "refit_time_", fit_s)
    t0 = time.perf_counter(); pred = pipe.predict(Xva); sc = positive_scores(pipe, Xva)
    inf_s = time.perf_counter() - t0
    tr_pred, tr_sc = pipe.predict(Xtr), positive_scores(pipe, Xtr)
    m = cls_metrics(yva, pred, sc)
    return m | {"train_macro_f1": f1_score(ytr, tr_pred, average="macro"),
                "train_pr_auc": average_precision_score(ytr, tr_sc), "fit_s": fit_s, "infer_s": inf_s,
                "threshold": getattr(pipe, "threshold_", 0.5)}


# --------------------------------------------------------------------------
# (b) single tree
# --------------------------------------------------------------------------
def tree_study(res, best, Xtr, ytr, Xva, yva) -> None:
    d = res["DecisionTree"].copy()
    d["max_depth"] = d["max_depth"].fillna(99).astype(int)
    rows = []
    for crit in ("gini", "entropy"):
        s = d[d.criterion == crit].iloc[0]
        params = json.loads(s["params"])
        m = fit_eval(final("DecisionTree", params), Xtr, ytr, Xva, yva)
        rows.append((crit, describe({k: v for k, v in params.items() if k != "criterion"}),
                     f"{s.cv_pr_auc_mean:.3f} +/- {s.cv_pr_auc_std:.3f}", s.train_pr_auc_mean,
                     m["pr_auc"], m["macro_f1"], m["threshold"]))
    save_table(pd.DataFrame(rows, columns=["Criterion", "Best configuration", "CV PR-AUC", "CV-train PR-AUC",
                                           "Val PR-AUC", "Val Macro-F1", "Threshold"]),
               "q4_dt_criterion", "Gini vs entropy: best configuration per criterion (scikit-learn's "
               "'log\\_loss' criterion is identical to 'entropy'). Val Macro-F1 uses the CV-tuned threshold.",
               col_align="lp{5.5cm}rrrrr", size="scriptsize")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0))
    ax = axes[0]
    for crit, c, mk in (("gini", PALETTE[0], "o"), ("entropy", PALETTE[1], "s")):
        g = d[d.criterion == crit].groupby("max_depth")
        bi = g.cv_pr_auc_mean.idxmax()
        s = d.loc[bi].sort_values("max_depth")
        x = s.max_depth.replace(99, 20)
        ax.plot(x, s.cv_pr_auc_mean, color=c, marker=mk, label=f"{crit}: CV")
        ax.plot(x, s.train_pr_auc_mean, color=c, ls="--", lw=1.1, label=f"{crit}: training folds")
    ax.set_xticks([3, 4, 5, 6, 8, 10, 12, 15, 20], ["3", "4", "5", "6", "8", "10", "12", "15", "None"])
    ax.set_xlabel("max_depth (best other settings per point)"); ax.set_ylabel("PR-AUC"); ax.legend(fontsize=7)
    ax.set_title("Decision tree: depth vs PR-AUC")
    ax = axes[1]
    for leaf, c in zip(GRIDS["DecisionTree"]["min_samples_leaf"], PALETTE):
        s = d[(d.min_samples_leaf == leaf) & (d.ccp_alpha == 0) & (d.criterion == best["DecisionTree"]["criterion"])
              & (d.class_weight.fillna("None") == str(best["DecisionTree"]["class_weight"]))].sort_values("max_depth")
        ax.plot(s.max_depth.replace(99, 20), s.cv_pr_auc_mean, color=c, marker="o", ms=3, label=f"leaf={leaf}")
    ax.set_xticks([3, 4, 5, 6, 8, 10, 12, 15, 20], ["3", "4", "5", "6", "8", "10", "12", "15", "None"])
    ax.set_xlabel("max_depth (ccp_alpha=0)"); ax.set_title("min_samples_leaf as a complexity control (CV)")
    ax.legend(fontsize=6.5, ncols=2)
    save_fig(fig, "q4_dt_depth")

    # small, interpretable tree (depth 3) with the selected criterion/class weighting
    pre = make_bank_preprocessor("tree").fit(Xtr)
    Z = pre.transform(Xtr)
    names = list(pre.get_feature_names_out())
    small = DecisionTreeClassifier(max_depth=3, criterion=best["DecisionTree"]["criterion"],
                                   class_weight=best["DecisionTree"]["class_weight"], random_state=SEED).fit(Z, ytr)
    fig, ax = plt.subplots(figsize=(12, 5.2))
    plot_tree(small, feature_names=names, class_names=["no", "yes"], filled=True, rounded=True, impurity=True,
              proportion=False, fontsize=7, ax=ax)
    ax.set_title(f"Depth-3 tree ({best['DecisionTree']['criterion']}, class_weight="
                 f"{best['DecisionTree']['class_weight']}) fitted on the training partition")
    save_fig(fig, "q4_small_tree")
    m_small = cls_metrics(yva, small.predict(pre.transform(Xva)), small.predict_proba(pre.transform(Xva))[:, 1])

    t = small.tree_
    leaf_va = small.apply(pre.transform(Xva))
    rows = []

    def walk(node, conds):
        if t.children_left[node] == -1:
            raw_counts = np.bincount(ytr[small.apply(Z) == node], minlength=2)
            va_counts = np.bincount(yva[leaf_va == node], minlength=2)
            rows.append({"Leaf": node, "Path": " AND ".join(conds), "Train n": int(raw_counts.sum()),
                         "Train yes-rate": raw_counts[1] / raw_counts.sum(), "Val n": int(va_counts.sum()),
                         "Val yes-rate": va_counts[1] / max(va_counts.sum(), 1),
                         "Predicted": ["no", "yes"][int(np.argmax(t.value[node][0]))]})
            return
        f, thr = names[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], conds + [f"{f} <= {thr:.3g}"])
        walk(t.children_right[node], conds + [f"{f} > {thr:.3g}"])

    walk(0, [])
    save_table(pd.DataFrame(rows), "q4_tree_paths", "Root-to-leaf decision paths of the depth-3 tree "
               f"(validation Macro-F1 of this small tree: {m_small['macro_f1']:.3f}). One-hot columns are 0/1.",
               col_align="rp{7.5cm}rrrrl", size="scriptsize")


# --------------------------------------------------------------------------
# (c) random forest parameter studies
# --------------------------------------------------------------------------
def rf_study(best, Xtr, ytr, Xva, yva) -> None:
    base = dict(best["RandomForest"])
    pre = make_bank_preprocessor("tree").fit(Xtr)
    Ztr, Zva = pre.transform(Xtr), pre.transform(Xva)
    p_all = Ztr.shape[1]
    studies = {
        "n_estimators": [1, 5, 10, 25, 50, 100, 200, 300, 500],
        "max_depth": [2, 4, 6, 8, 10, 12, 16, 20, None],
        "max_features": [1, 3, 8, 16, 32, p_all],
    }
    recs = []
    for param, values in studies.items():
        for v in values:
            p = base | {param: v}
            rf = RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                        max_features=p["max_features"], min_samples_leaf=p["min_samples_leaf"],
                                        class_weight=p["class_weight"], n_jobs=-1, random_state=SEED,
                                        oob_score=p["n_estimators"] >= 25, bootstrap=True)
            rf.fit(Ztr, ytr)
            sc = rf.predict_proba(Zva)[:, 1]
            rec = {"param": param, "value": "None" if v is None else v,
                   "train_pr_auc": average_precision_score(ytr, rf.predict_proba(Ztr)[:, 1]),
                   "val_pr_auc": average_precision_score(yva, sc),
                   "train_macro_f1_05": f1_score(ytr, rf.predict(Ztr), average="macro"),
                   "val_macro_f1_05": f1_score(yva, rf.predict(Zva), average="macro"),
                   "oob_accuracy": getattr(rf, "oob_score_", np.nan)}
            if param == "max_features" or (param == "n_estimators" and v == base["n_estimators"]):
                # correlation between individual trees' predicted probabilities
                T = np.array([est.predict_proba(Zva)[:, 1] for est in rf.estimators_[:150]])
                C = np.corrcoef(T)
                rec["mean_tree_corr"] = C[np.triu_indices_from(C, 1)].mean()
                rec["mean_single_tree_auc"] = np.mean([roc_auc_score(yva, r) for r in T[:50]])
                rec["forest_auc"] = roc_auc_score(yva, sc)
            recs.append(rec)
    df = pd.DataFrame(recs)
    df.to_csv(ARTIFACTS / "q4_rf_study.csv", index=False)
    corr = df[df.param == "max_features"][["value", "train_pr_auc", "val_pr_auc", "mean_tree_corr",
                                           "mean_single_tree_auc", "forest_auc"]]
    corr.columns = ["max_features (of %d)" % p_all, "Train PR-AUC", "Val PR-AUC", "Mean tree corr.",
                    "Mean single-tree ROC-AUC", "Forest ROC-AUC"]
    save_table(df.drop(columns=["mean_tree_corr", "mean_single_tree_auc", "forest_auc"]).rename(columns={
        "param": "Parameter", "value": "Value", "train_pr_auc": "Train PR-AUC", "val_pr_auc": "Val PR-AUC",
        "train_macro_f1_05": "Train Macro-F1 @0.5", "val_macro_f1_05": "Val Macro-F1 @0.5",
        "oob_accuracy": "OOB accuracy"}), "q4_rf_study",
        "Random forest one-at-a-time parameter studies around the selected configuration (training vs "
        "validation partition).", size="scriptsize")
    save_table(corr, "q4_rf_correlation", "Random forest: effect of max_features on tree correlation "
               "(mean pairwise Pearson correlation of 150 trees' validation probabilities) and accuracy "
               f"(other settings: {describe({k: v for k, v in base.items() if k != 'max_features'})}).",
               size="scriptsize")

    fig, axes = plt.subplots(1, 4, figsize=(12, 2.8))
    for ax, param in zip(axes[:3], studies):
        s = df[df.param == param]
        x = np.arange(len(s))
        ax.plot(x, s.train_pr_auc, color=GRAY, ls="--", marker="o", ms=3, label="training")
        ax.plot(x, s.val_pr_auc, color=PALETTE[4], marker="o", ms=3, label="validation")
        ax.set_xticks(x, [str(v) for v in s.value], rotation=45 if param != "max_features" else 0)
        ax.set_xlabel(param); ax.set_title(f"RF: {param}")
    axes[0].set_ylabel("PR-AUC"); axes[0].legend(fontsize=7)
    s = df[df.param == "max_features"]
    ax = axes[3]
    vals = s.value.astype(int).to_numpy()
    ax.plot(vals, s.mean_tree_corr, color=PALETTE[4], marker="v")
    ax.set_xscale("log"); ax.set_xticks(vals, [str(v) for v in vals]); ax.minorticks_off()
    ax.set_xlabel("max_features (log scale)"); ax.set_ylabel("Mean pairwise tree correlation")
    ax.set_title("RF: tree correlation vs max_features")
    save_fig(fig, "q4_rf_params")


# --------------------------------------------------------------------------
# (d) boosting: performance vs number of estimators and learning rate
# --------------------------------------------------------------------------
def boosting_curves(best, Xtr, ytr, Xva, yva) -> None:
    """Performance vs ensemble size for three learning rates (other settings as selected),
    from staged predictions of one 1000-estimator fit; random forest as bagging reference.
    Row 1: PR-AUC (threshold-free); row 2: Macro-F1 at the default threshold 0.5."""
    pre = make_bank_preprocessor("tree").fit(Xtr)
    Ztr, Zva = pre.transform(Xtr), pre.transform(Xva)
    n_max, step = 1000, 10
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), sharex="col")
    recs = []

    def scores(proba, y):
        return average_precision_score(y, proba), f1_score(y, (proba >= 0.5).astype(int), average="macro")

    for col, name, lrs in ((0, "AdaBoost", (0.1, 0.3, 1.0)), (1, "GradBoost", (0.03, 0.1, 0.3))):
        for lr_, c in zip(lrs, PALETTE[:3]):
            p = best[name] | {"learning_rate": lr_, "n_estimators": n_max}
            m = build(name, p)["m"].fit(Ztr, ytr)
            tr = [scores(pp[:, 1], ytr) for i, pp in enumerate(m.staged_predict_proba(Ztr)) if (i + 1) % step == 0]
            va = [scores(pp[:, 1], yva) for i, pp in enumerate(m.staged_predict_proba(Zva)) if (i + 1) % step == 0]
            x = np.arange(step, step * len(va) + 1, step)
            for row in (0, 1):
                axes[row, col].plot(x, [v[row] for v in va], color=c, label=f"lr={lr_} validation")
                axes[row, col].plot(x, [t[row] for t in tr], color=c, ls="--", lw=1, label=f"lr={lr_} training")
            recs += [{"model": name, "learning_rate": lr_, "n_estimators": int(n), "train_pr_auc": a[0],
                      "val_pr_auc": b[0], "train_macro_f1_05": a[1], "val_macro_f1_05": b[1]}
                     for n, a, b in zip(x, tr, va)]
        other = describe({k: v for k, v in best[name].items() if k not in ("learning_rate", "n_estimators")})
        axes[0, col].set_title(f"{name} ({other})", fontsize=8)
        axes[1, col].set_xlabel("Number of estimators")
        axes[0, col].legend(fontsize=6, ncols=2)
    p = dict(best["RandomForest"])
    rf = RandomForestClassifier(n_estimators=500, max_depth=p["max_depth"], max_features=p["max_features"],
                                min_samples_leaf=p["min_samples_leaf"], class_weight=p["class_weight"], n_jobs=-1,
                                random_state=SEED).fit(Ztr, ytr)
    probs_tr = np.cumsum([e.predict_proba(Ztr)[:, 1] for e in rf.estimators_], axis=0)
    probs_va = np.cumsum([e.predict_proba(Zva)[:, 1] for e in rf.estimators_], axis=0)
    ks = np.array([1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500])
    for row in (0, 1):
        ax = axes[row, 2]
        ax.plot(ks, [scores(probs_va[k - 1] / k, yva)[row] for k in ks], color=PALETTE[4], marker="v", ms=3,
                label="validation")
        ax.plot(ks, [scores(probs_tr[k - 1] / k, ytr)[row] for k in ks], color=PALETTE[4], ls="--", lw=1,
                label="training")
        ax.set_xscale("log")
    axes[0, 2].set_title("Random forest (bagging), reference", fontsize=8); axes[0, 2].legend(fontsize=7)
    axes[1, 2].set_xlabel("Number of trees (log)")
    axes[0, 0].set_ylabel("PR-AUC"); axes[1, 0].set_ylabel("Macro-F1 @ threshold 0.5")
    save_fig(fig, "q4_boosting_curves")
    pd.DataFrame(recs).to_csv(ARTIFACTS / "q4_boosting_curves.csv", index=False)


# --------------------------------------------------------------------------
# (e) comparison, timing, importance
# --------------------------------------------------------------------------
def comparison(res, best, ref_name, ref_params, ref_cv, Xtr, ytr, Xva, yva):
    rows, fitted = [], {}
    for name in TREE_MODELS + [ref_name]:
        params = ref_params if name == ref_name else best[name]
        pipe = final(name, params)
        m = fit_eval(pipe, Xtr, ytr, Xva, yva)
        fitted[name] = pipe
        cv = ref_cv if name == ref_name else res[name].iloc[0]
        rows.append({"Model": name + (" (Q2 ref.)" if name == ref_name else ""),
                     "CV PR-AUC": f"{cv['cv_pr_auc_mean']:.3f} +/- {cv['cv_pr_auc_std']:.3f}",
                     "Threshold": m["threshold"], "Val Macro-F1": m["macro_f1"], "Val Accuracy": m["accuracy"],
                     "Val PR-AUC": m["pr_auc"], "Val ROC-AUC": m["roc_auc"], "Train Macro-F1": m["train_macro_f1"],
                     "Train PR-AUC": m["train_pr_auc"], "Fit time (s)": m["fit_s"],
                     "Inference (ms / 1k rows)": 1000 * m["infer_s"] / len(yva) * 1000})
    df = pd.DataFrame(rows)
    save_table(df, "q4_comparison", "Trees, ensembles and the Q2 reference on the validation partition "
               "(deployed form: selected configuration + threshold tuned by 5-fold CV on the training partition). "
               "Fit time = one refit on the full training partition (24,705 rows; excludes the threshold search); "
               "inference = validation partition. Hardware: see Table~\\ref{tab:environment}.", size="scriptsize")
    cfg = pd.DataFrame([(n, describe(best[n])) for n in TREE_MODELS] + [(ref_name, describe(ref_params))],
                       columns=["Model", "Selected configuration (max CV PR-AUC)"])
    save_table(cfg, "q4_selected", "Configurations selected by 5-fold CV for Q4.", col_align="lp{10cm}",
               size="scriptsize")
    return fitted


def importance(fitted, Xtr, ytr, Xva, yva) -> None:
    recs = []
    perm = {}
    for name in ("DecisionTree", "RandomForest", "AdaBoost", "GradBoost"):
        pipe = fitted[name]
        names = pipe["pre"].get_feature_names_out()
        mdi = pd.Series(pipe["m"].feature_importances_, index=names)
        mdi = mdi.groupby([original_feature(c) for c in names]).sum()
        pi = permutation_importance(pipe, Xva, yva, scoring={"macro_f1": "f1_macro", "pr_auc": "average_precision"},
                                    n_repeats=10, random_state=SEED, n_jobs=-1)
        perm[name] = pi
        for j, f in enumerate(Xva.columns):
            recs.append({"model": name, "feature": f, "mdi": mdi.get(f, 0.0),
                         "perm_f1_mean": pi["macro_f1"].importances_mean[j], "perm_f1_std": pi["macro_f1"].importances_std[j],
                         "perm_ap_mean": pi["pr_auc"].importances_mean[j], "perm_ap_std": pi["pr_auc"].importances_std[j]})
    df = pd.DataFrame(recs)
    df.to_csv(ARTIFACTS / "q4_importance.csv", index=False)
    wide = []
    for name in ("RandomForest", "GradBoost"):
        s = df[df.model == name].copy()
        s["mdi_rank"] = s.mdi.rank(ascending=False).astype(int)
        s["perm_rank"] = s.perm_ap_mean.rank(ascending=False).astype(int)
        wide.append(s)
    w = pd.concat(wide)[["model", "feature", "mdi", "mdi_rank", "perm_ap_mean", "perm_ap_std", "perm_f1_mean",
                         "perm_rank"]].sort_values(["model", "mdi_rank"])
    w.columns = ["Model", "Feature", "MDI", "MDI rank", "Perm. drop PR-AUC", "s.d.", "Perm. drop Macro-F1", "Perm. rank"]
    save_table(w, "q4_importance", "Built-in impurity importance (MDI, summed over one-hot columns) vs permutation "
               "importance on the validation partition (10 repeats; drop in PR-AUC and Macro-F1).",
               floatfmt=".4f", size="tiny")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, name in zip(axes, ("RandomForest", "GradBoost")):
        s = df[df.model == name].sort_values("mdi")
        y = np.arange(len(s))
        mdi_n = s.mdi / s.mdi.sum()
        perm_n = s.perm_ap_mean.clip(lower=0) / s.perm_ap_mean.clip(lower=0).sum()
        ax.barh(y + 0.2, mdi_n, height=0.38, color=GRAY, label="MDI (normalised)")
        ax.barh(y - 0.2, perm_n, height=0.38, color=MODEL_STYLE[name][0], label="Permutation, PR-AUC drop (normalised)")
        ax.set_yticks(y, s.feature, fontsize=7); ax.set_title(name); ax.legend(fontsize=7, loc="lower right")
        ax.grid(axis="y", visible=False)
    save_fig(fig, "q4_importance")

    # (i) correlated economic indicators: individual vs joint permutation
    rng = np.random.default_rng(SEED)
    rows = []
    for name in ("RandomForest", "GradBoost"):
        pipe = fitted[name]
        base = cls_metrics(yva, pipe.predict(Xva), positive_scores(pipe, Xva))["pr_auc"]
        joint = []
        for _ in range(10):
            Xp = Xva.copy()
            perm_idx = rng.permutation(len(Xp))
            Xp[ECON] = Xva[ECON].to_numpy()[perm_idx]
            joint.append(base - cls_metrics(yva, pipe.predict(Xp), positive_scores(pipe, Xp))["pr_auc"])
        indiv = df[(df.model == name) & (df.feature.isin(ECON))].perm_ap_mean
        rows.append((name, base, indiv.sum(), indiv.max(), np.mean(joint), np.std(joint)))
    save_table(pd.DataFrame(rows, columns=["Model", "Val PR-AUC", "Sum of individual drops", "Largest individual drop",
                                           "Joint drop (5 permuted together)", "Joint s.d."]),
               "q4_group_permutation", "Permutation importance of the five correlated macro-economic indicators "
               f"({', '.join(ECON)}): individually vs permuted jointly (validation PR-AUC drop, 10 repeats).",
               floatfmt=".4f", size="scriptsize")

    # (ii) a pure-noise continuous feature: MDI vs permutation
    Xtr_n = Xtr.assign(random_noise=np.random.default_rng(SEED).standard_normal(len(Xtr)))
    Xva_n = Xva.assign(random_noise=np.random.default_rng(SEED + 1).standard_normal(len(Xva)))
    from sklearn.pipeline import Pipeline
    rows = []
    for name in ("RandomForest", "GradBoost"):
        base_pipe = fitted[name]
        pre = make_bank_preprocessor("tree", numeric=BANK_NUMERIC + ["random_noise"])
        pipe = Pipeline([("pre", pre), ("m", clone(base_pipe["m"]))]).fit(Xtr_n, ytr)
        names = pipe["pre"].get_feature_names_out()
        mdi = pd.Series(pipe["m"].feature_importances_, index=names).groupby(
            [original_feature(c) for c in names]).sum()
        pi = permutation_importance(pipe, Xva_n, yva, scoring="average_precision", n_repeats=10, random_state=SEED,
                                    n_jobs=-1)
        pim = pd.Series(pi.importances_mean, index=Xva_n.columns)
        rows.append((name, mdi["random_noise"], int(mdi.rank(ascending=False)["random_noise"]), len(mdi),
                     pim["random_noise"], int(pim.rank(ascending=False)["random_noise"])))
    save_table(pd.DataFrame(rows, columns=["Model", "MDI of noise", "MDI rank", "# features", "Perm. drop PR-AUC",
                                           "Perm. rank"]),
               "q4_noise_importance", "Control experiment: an added N(0,1) noise column (no relation to the target).",
               floatfmt=".4f")


def main() -> None:
    Xtr, ytr, Xva, yva = load_bank_dev()
    q2 = load_json("q2_best")
    ref_name = q2["finalised_candidate"]
    ref_params = q2["best_params"][ref_name]
    ref_cv = pd.read_csv(ARTIFACTS / f"q2_cv_{ref_name}.csv").iloc[0]
    save_table(grid_table(GRIDS), "q4_search_spaces", "Q4 search spaces (same 5-fold CV protocol and "
               "selection metric, PR-AUC, as Q2; boosting ensemble sizes are scored from staged predictions).",
               col_align="llp{8cm}", size="scriptsize")
    res, best = {}, {}
    reuse = "--reuse-tuning" in sys.argv  # development only: reload saved CV results instead of re-tuning
    for name, grid in GRIDS.items():
        t0 = time.perf_counter()
        path = ARTIFACTS / f"q4_cv_{name}.csv"
        if reuse and path.exists():
            res[name] = pd.read_csv(path)
            best[name] = json.loads(res[name].loc[0, "params"])
        elif name in ("AdaBoost", "GradBoost"):
            g = {k: v for k, v in grid.items() if k != "n_estimators"}
            res[name], best[name] = tune_staged(name, g, grid["n_estimators"], Xtr, ytr)
        else:
            res[name], best[name] = tune(name, grid, Xtr, ytr, train_scores=True)
        res[name].to_csv(path, index=False)
        print(f"{name}: {len(res[name])} configs in {time.perf_counter() - t0:.0f}s, best {best[name]}", flush=True)
    save_json({"best_params": best, "reference": ref_name,
               "selection_rule": "max mean 5-fold CV PR-AUC on training partition; threshold by 5-fold CV "
                                 "(max Macro-F1) on the training partition"}, "q4_best")
    tree_study(res, best, Xtr, ytr, Xva, yva)
    rf_study(best, Xtr, ytr, Xva, yva)
    boosting_curves(best, Xtr, ytr, Xva, yva)
    fitted = comparison(res, best, ref_name, ref_params, ref_cv, Xtr, ytr, Xva, yva)
    importance(fitted, Xtr, ytr, Xva, yva)
    print("Q4 done")


if __name__ == "__main__":
    main()
