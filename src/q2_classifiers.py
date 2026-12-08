"""Question 2 - Classification algorithms and error analysis (Bank Marketing).

Protocol: hyper-parameters are chosen by stratified 5-fold CV on the training
partition (selection metric: Macro-F1). The selected configuration of each
family is refitted on the full training partition and assessed once on the
validation partition. The test partition is not accessed.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from common import (
    ARTIFACTS, BANK_CLASS_NAMES, GRAY, MODEL_STYLE, PALETTE, SEQ_CMAP, TEXT2, cls_metrics,
    load_bank_dev, plt, positive_scores, save_fig, save_json, save_table,
)
from models import build, describe, final, grid_table, tune

GRIDS = {
    "LogReg": {"C": [0.001, 0.01, 0.1, 1, 10, 100, 1000], "class_weight": [None, "balanced"]},
    "NaiveBayes": [
        {"variant": ["bernoulli", "multinomial"], "n_bins": [5, 10, 20, 40, 80, 120, 200],
         "alpha": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0, 200.0, 500.0], "fit_prior": [True, False]},
        {"variant": ["gaussian"], "var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1], "fit_prior": [True, False]},
    ],
    "kNN": {"n_neighbors": [1, 3, 5, 9, 15, 31, 51, 101, 201, 401], "weights": ["uniform", "distance"],
            "p": [1, 2]},
}
MODELS = ["Dummy", "LogReg", "NaiveBayes", "kNN"]


def evaluate(name, params, Xtr, ytr, Xva, yva, tuned_threshold: bool = True):
    """Fit on the training partition, assess on validation. With tuned_threshold the
    deployed form is used (threshold chosen by 5-fold CV on the training partition)."""
    pipe = final(name, params) if tuned_threshold else build(name, params)
    t0 = time.perf_counter(); pipe.fit(Xtr, ytr); fit_s = time.perf_counter() - t0
    fit_s = getattr(pipe, "refit_time_", fit_s)  # time of the single final fit
    t0 = time.perf_counter(); pred = pipe.predict(Xva); scores = positive_scores(pipe, Xva)
    inf_s = time.perf_counter() - t0
    thr = getattr(pipe, "threshold_", 0.5)
    return pipe, pred, scores, cls_metrics(yva, pred, scores) | {"fit_s": fit_s, "infer_s": inf_s, "threshold": thr}


def tuning_figure(res: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    d = res["LogReg"]
    ax = axes[0]
    for cw, c, mk in ((None, PALETTE[0], "o"), ("balanced", PALETTE[1], "s")):
        s = d[d.class_weight.isna()] if cw is None else d[d.class_weight == cw]
        s = s.sort_values("C")
        ax.errorbar(s.C, s.cv_pr_auc_mean, yerr=s.cv_pr_auc_std, marker=mk, color=c, capsize=2,
                    label=f"class_weight={cw}")
    ax.set_xscale("log"); ax.set_xlabel("C (inverse regularisation)"); ax.set_ylabel("CV PR-AUC")
    ax.set_title("Logistic regression"); ax.legend(fontsize=6.5, loc="lower right")

    d = res["NaiveBayes"]
    ax = axes[1]
    styles = {("bernoulli", True): (PALETTE[0], "o", "-"), ("bernoulli", False): (PALETTE[0], "o", "--"),
              ("multinomial", True): (PALETTE[1], "s", "-"), ("multinomial", False): (PALETTE[1], "s", "--")}
    for (var, fp), (c, mk, ls) in styles.items():
        s = d[(d.variant == var) & (d.fit_prior == fp)]
        s = s.loc[s.groupby("alpha").cv_pr_auc_mean.idxmax()].sort_values("alpha")
        ax.plot(s.alpha, s.cv_pr_auc_mean, marker=mk, color=c, ls=ls,
                label=f"{var}, {'fitted' if fp else 'uniform'} prior")
    g = d[d.variant == "gaussian"].cv_pr_auc_mean.max()
    ax.axhline(g, color=GRAY, ls=":", label="GaussianNB (best)")
    ax.set_xscale("log"); ax.set_xlabel("alpha (Laplace/Lidstone smoothing); best n_bins per point")
    ax.set_title("Naive Bayes"); ax.legend(fontsize=6, loc="lower left")

    d = res["kNN"]
    ax = axes[2]
    for (w, p_), (c, mk, ls) in {("uniform", 2): (PALETTE[0], "o", "-"), ("distance", 2): (PALETTE[0], "o", "--"),
                                 ("uniform", 1): (PALETTE[2], "^", "-"), ("distance", 1): (PALETTE[2], "^", "--")}.items():
        s = d[(d.weights == w) & (d.p == p_)].sort_values("n_neighbors")
        ax.plot(s.n_neighbors, s.cv_pr_auc_mean, marker=mk, color=c, ls=ls,
                label=f"{w}, {'Euclidean' if p_ == 2 else 'Manhattan'}")
    ax.set_xscale("log"); ax.set_xlabel("k (neighbours)"); ax.set_title("k-nearest neighbours")
    ax.legend(fontsize=6.5, loc="lower right")
    fig.suptitle("5-fold CV PR-AUC (selection metric) on the training partition; error bars = fold s.d.")
    save_fig(fig, "q2_tuning")


def curves_figure(outputs: dict, yva) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for name, (_, _, scores, m) in outputs.items():
        c, mk = MODEL_STYLE[name]
        fpr, tpr, _ = roc_curve(yva, scores)
        axes[0].plot(fpr, tpr, color=c, label=f"{name} (AUC {m['roc_auc']:.3f})")
        if name != "Dummy":  # a constant score has no PR curve; its AP equals the prevalence line
            pr, rc, _ = precision_recall_curve(yva, scores)
            axes[1].plot(rc, pr, color=c, label=f"{name} (AP {m['pr_auc']:.3f})", drawstyle="steps-post")
    axes[0].plot([0, 1], [0, 1], color=GRAY, ls=":", lw=1)
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate"); axes[0].set_title("ROC (validation)")
    axes[1].axhline(yva.mean(), color=GRAY, ls=":", lw=1)
    axes[1].text(0.02, yva.mean() + 0.02, f"Dummy / prevalence = {yva.mean():.3f}", color=TEXT2, fontsize=7)
    axes[1].set_xlabel("Recall ('yes')"); axes[1].set_ylabel("Precision ('yes')"); axes[1].set_title("Precision-recall (validation)")
    for ax in axes:
        ax.legend(fontsize=7, loc="lower right" if ax is axes[0] else "upper right")
    save_fig(fig, "q2_roc_pr")


def confusion_figure(outputs: dict, yva, name="q2_confusion") -> None:
    n = len(outputs)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.6))
    for ax, (model, (_, pred, _, _)) in zip(np.atleast_1d(axes), outputs.items()):
        cm = confusion_matrix(yva, pred, labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=BANK_CLASS_NAMES).plot(ax=ax, cmap=SEQ_CMAP, colorbar=False,
                                                                         values_format=",d")
        ax.set_title(model); ax.grid(False)
        if ax is not np.atleast_1d(axes)[0]:
            ax.set_ylabel("")
    fig.suptitle("Confusion matrices on the validation partition (rows = true class)", y=1.05)
    save_fig(fig, name)


def imbalance_study(best: dict, Xtr, ytr, Xva, yva) -> pd.DataFrame:
    """Controlled interventions at the default threshold 0.5: the selected
    configuration with the imbalance handling switched off / on; plus the
    deployed form (selected configuration + threshold tuned by 5-fold CV on the
    training partition)."""
    conds = []
    lr = {k: v for k, v in best["LogReg"].items() if k != "class_weight"}
    conds += [("LogReg", "none (class_weight=None)", lr | {"class_weight": None}),
              ("LogReg", "class_weight=balanced", lr | {"class_weight": "balanced"})]
    nb = {k: v for k, v in best["NaiveBayes"].items() if k != "fit_prior"}
    conds += [("NaiveBayes", "none (fitted class prior)", nb | {"fit_prior": True}),
              ("NaiveBayes", "uniform class prior", nb | {"fit_prior": False})]
    kn = dict(best["kNN"])
    conds += [("kNN", "none (all training rows)", kn),
              ("kNN", "training-only under-sampling 1:1", kn | {"undersample_ratio": 1.0})]
    rows = []
    for name, cond, params in conds:
        _, pred, scores, m = evaluate(name, params, Xtr, ytr, Xva, yva, tuned_threshold=False)
        cm = confusion_matrix(yva, pred, labels=[0, 1])
        rows.append((name, cond + " @0.5", m["accuracy"], m["macro_f1"], m["recall_no"], m["recall_yes"],
                     m["precision_yes"], int(cm[1, 0]), int(cm[0, 1])))
    for name in ("LogReg", "NaiveBayes", "kNN"):
        _, pred, _, m = evaluate(name, best[name], Xtr, ytr, Xva, yva, tuned_threshold=True)
        cm = confusion_matrix(yva, pred, labels=[0, 1])
        rows.append((name, f"selected config + CV-tuned threshold ({m['threshold']:.2f})",
                     m["accuracy"], m["macro_f1"], m["recall_no"], m["recall_yes"], m["precision_yes"],
                     int(cm[1, 0]), int(cm[0, 1])))
    df = pd.DataFrame(rows, columns=["Model", "Condition", "Accuracy", "Macro-F1", "Recall no", "Recall yes",
                                     "Precision yes", "FN", "FP"])
    df = df.sort_values("Model", kind="stable").reset_index(drop=True)
    save_table(df, "q2_imbalance", "Class-imbalance interventions (validation partition). FN = missed "
               "subscribers, FP = non-subscribers predicted 'yes'.", size="scriptsize", col_align="llrrrrrrr")

    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    x = np.arange(len(df))
    w = 0.27
    for j, (col, c) in enumerate((("Accuracy", GRAY), ("Recall yes", PALETTE[0]), ("Macro-F1", PALETTE[1]))):
        ax.bar(x + (j - 1) * w, df[col], width=w * 0.92, color=c, label=col)
    def short(c):
        for key, lab in (("threshold", "tuned threshold"), ("class_weight=None", "no weighting"),
                         ("balanced", "class weights"), ("fitted class prior", "fitted prior"),
                         ("uniform class prior", "uniform prior"), ("all training rows", "all rows"),
                         ("under-sampling", "under-sampled")):
            if key in c:
                return lab
        return c[:14]
    ax.set_xticks(x, [f"{m}\n{short(c)}" for m, c in zip(df.Model, df.Condition)], fontsize=6.5)
    ax.set_ylim(0, 1); ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    ax.grid(axis="x", visible=False)
    save_fig(fig, "q2_imbalance")
    return df


def error_analysis(name, params, Xtr, ytr, Xva, yva) -> None:
    pipe, pred, scores, _ = evaluate(name, params, Xtr, ytr, Xva, yva)
    df = Xva.copy()
    df["y_true"], df["y_pred"], df["p_yes"] = yva, pred, scores
    df["error"] = np.where(pred == yva, "correct", np.where(yva == 1, "FN", "FP"))
    df.to_csv(ARTIFACTS / "q2_validation_predictions.csv", index=False)
    cols = ["age", "job", "contact", "month", "poutcome", "pdays", "previous", "campaign", "euribor3m",
            "nr.employed", "y_true", "p_yes"]
    fn = df[df.error == "FN"].nsmallest(10, "p_yes")
    fp = df[df.error == "FP"].nlargest(10, "p_yes")
    ex = pd.concat([fn.assign(type="FN"), fp.assign(type="FP")])
    ex.insert(0, "val_row", ex.index)
    ex = ex[["val_row", "type"] + cols]
    save_table(ex, "q2_misclassified", f"The 10 most confident false negatives and false positives of the "
               f"finalised candidate ({name}) on the validation partition (pdays: NaN = never contacted).",
               floatfmt=".3f", size="scriptsize")

    seg = df.assign(
        pdays_contacted=np.where(df.pdays.isna(), "never", "before"),
        age_group=pd.cut(df.age, [0, 25, 35, 50, 60, 120], labels=["<=25", "26-35", "36-50", "51-60", ">60"]),
        nr_employed_band=pd.cut(df["nr.employed"], [0, 5100, 5200, 6000], labels=["<5100", "5100-5200", ">5200"]),
        campaign_band=pd.cut(df.campaign, [0, 1, 3, 100], labels=["1", "2-3", ">=4"]),
    )
    rows = []
    for col in ("poutcome", "contact", "pdays_contacted", "nr_employed_band", "age_group", "campaign_band", "month"):
        for lev, g in seg.groupby(col, observed=True):
            pos, neg = g[g.y_true == 1], g[g.y_true == 0]
            rows.append((col, str(lev), len(g), g.y_true.mean(), (pos.error == "FN").mean() if len(pos) else np.nan,
                         (neg.error == "FP").mean() if len(neg) else np.nan, (g.error != "correct").mean()))
    save_table(pd.DataFrame(rows, columns=["Segment", "Level", "n", "Pos. rate", "FN rate (of yes)",
                                           "FP rate (of no)", "Error rate"]),
               "q2_error_segments", f"Validation error rates of {name} by input segment.",
               size="scriptsize", floatfmt=".3f")

    fig, ax = plt.subplots(figsize=(5, 2.8))
    bins = np.linspace(0, 1, 41)
    for lab, c in (("correct", GRAY), ("FN", PALETTE[0]), ("FP", PALETTE[1])):
        ax.hist(df.loc[df.error == lab, "p_yes"], bins=bins, color=c, alpha=0.8, label=lab, log=True)
    ax.axvline(0.5, color=TEXT2, ls=":", lw=1)
    ax.set_xlabel("Predicted P(yes)"); ax.set_ylabel("Validation rows (log)"); ax.legend()
    ax.set_title(f"{name}: score distribution by outcome")
    save_fig(fig, "q2_error_scores")


def main() -> None:
    Xtr, ytr, Xva, yva = load_bank_dev()
    save_table(grid_table(GRIDS), "q2_search_spaces", "Q2 search spaces (5-fold stratified CV on the "
               "training partition; selection metric: mean PR-AUC).", col_align="llp{8cm}", size="scriptsize")
    res, best = {}, {"Dummy": {}}
    for name, grid in GRIDS.items():
        t0 = time.perf_counter()
        res[name], best[name] = tune(name, grid, Xtr, ytr, train_scores=False)
        res[name].to_csv(ARTIFACTS / f"q2_cv_{name}.csv", index=False)
        print(f"{name}: {len(res[name])} configs in {time.perf_counter() - t0:.0f}s, best {best[name]}")
    tuning_figure(res)

    dummy_cv, _ = tune("Dummy", {}, Xtr, ytr, train_scores=False)
    cv_rows = []
    for name in MODELS:
        r = dummy_cv.iloc[0] if name == "Dummy" else res[name].iloc[0]
        cv_rows.append((name, describe(best[name]) or "most_frequent",
                        f"{r.cv_pr_auc_mean:.3f} +/- {r.cv_pr_auc_std:.3f}",
                        f"{r.cv_roc_auc_mean:.3f} +/- {r.cv_roc_auc_std:.3f}",
                        f"{r.cv_macro_f1_mean:.3f} +/- {r.cv_macro_f1_std:.3f}",
                        f"{r.cv_accuracy_mean:.3f} +/- {r.cv_accuracy_std:.3f}"))
    save_table(pd.DataFrame(cv_rows, columns=["Model", "Selected configuration", "CV PR-AUC (selection)",
                                              "CV ROC-AUC", "CV Macro-F1 @0.5", "CV Accuracy @0.5"]),
               "q2_cv_best", "Selected configuration per model family (5-fold CV on the training partition, "
               "mean +/- s.d. over folds; Macro-F1 and accuracy at the default threshold 0.5).",
               col_align="lp{5cm}rrrr", size="scriptsize")

    outputs = {}
    for name in MODELS:
        outputs[name] = evaluate(name, best[name], Xtr, ytr, Xva, yva)[0:4]
    val = pd.DataFrame([{"Model": n} | {k: o[3][k] for k in ("threshold", "accuracy", "macro_f1", "balanced_acc",
                                                              "roc_auc", "pr_auc", "fit_s", "infer_s")}
                        for n, o in outputs.items()])
    val.columns = ["Model", "Threshold", "Accuracy", "Macro-F1", "Balanced acc.", "ROC-AUC", "PR-AUC", "Fit (s)",
                   "Inference (s)"]
    save_table(val, "q2_validation", "Validation-partition results of the selected configurations, each refitted "
               "on the training partition with its decision threshold chosen by 5-fold CV on the training "
               "partition (max Macro-F1). ROC-AUC/PR-AUC are threshold-free.")
    per = pd.DataFrame([(n, cls, o[3][f"precision_{cls}"], o[3][f"recall_{cls}"], o[3][f"f1_{cls}"],
                         int((yva == (cls == "yes")).sum())) for n, o in outputs.items() for cls in ("no", "yes")],
                       columns=["Model", "Class", "Precision", "Recall", "F1", "Support"])
    save_table(per, "q2_per_class", "Per-class precision, recall and F1 on the validation partition.")
    confusion_figure(outputs, yva)
    curves_figure({k: v for k, v in outputs.items()}, yva)

    imbalance_study(best, Xtr, ytr, Xva, yva)
    chosen = max(("LogReg", "NaiveBayes", "kNN"), key=lambda n: res[n].iloc[0].cv_pr_auc_mean)
    error_analysis(chosen, best[chosen], Xtr, ytr, Xva, yva)
    save_json({"best_params": best, "finalised_candidate": chosen,
               "selection_rule": "max mean 5-fold CV PR-AUC on training partition; threshold by 5-fold CV "
                                 "(max Macro-F1) on the training partition"}, "q2_best")
    print("Q2 done. Finalised candidate:", chosen, json.dumps(best[chosen]))


if __name__ == "__main__":
    main()
