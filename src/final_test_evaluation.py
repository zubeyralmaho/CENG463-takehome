"""Single, final evaluation on the untouched test partitions (Q5e and Q3).

Inputs are frozen before this script runs:
  * results/artifacts/q5_frozen.json  (classification candidates + selection rule)
  * results/artifacts/q3_best.json    (regression candidates)
Nothing computed here feeds back into any choice. The script writes a log and
refuses to run a second time unless ``--force`` is given (use it only for an
exact, from-scratch reproduction of the whole pipeline, e.g. run_all.sh).
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from common import (
    ARTIFACTS, BANK_CLASS_NAMES, SEED, SEQ_CMAP, cls_metrics, load_bank_dev, load_bank_test, load_housing_dev,
    load_housing_test, load_json, plt, positive_scores, reg_metrics, save_fig, save_json, save_table,
)
from models import final
from q3_regression import BASE as Q3_MODELS
from q5_robustness_selection import _macro_f1_batch, paired_bootstrap

LOG = ARTIFACTS / "TEST_EVALUATION_LOG.json"


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classification() -> dict:
    frozen = load_json("q5_frozen")
    Xtr, ytr, Xva, yva = load_bank_dev()
    Xdev, ydev = pd.concat([Xtr, Xva], ignore_index=True), np.concatenate([ytr, yva])
    Xte, yte = load_bank_test(final=True)
    rob = pd.read_csv(ARTIFACTS / "q5_robustness_raw.csv")
    val_f1 = rob[(rob.scenario == "missing values") & (rob.severity == 0)].set_index("model").macro_f1

    rows, preds = [], {}
    for name, params in [("Dummy", {})] + list(frozen["candidates"].items()):
        pipe = final(name, params).fit(Xdev, ydev)  # frozen configuration + threshold rule, refit on train + val
        pred = pipe.predict(Xte)
        m = cls_metrics(yte, pred, positive_scores(pipe, Xte))
        preds[name] = pred
        rows.append({"Model": name + (" (selected)" if name == frozen["selected_model"] else ""),
                     "Threshold": getattr(pipe, "threshold_", np.nan),
                     "Val Macro-F1 (train fit)": val_f1.get(name, np.nan), "Test Macro-F1": m["macro_f1"],
                     "Test Accuracy": m["accuracy"], "Test Balanced acc.": m["balanced_acc"],
                     "Test ROC-AUC": m["roc_auc"], "Test PR-AUC": m["pr_auc"], "Test Recall yes": m["recall_yes"],
                     "Test Precision yes": m["precision_yes"]})
    save_table(pd.DataFrame(rows), "q5_test_results",
               f"Final, single evaluation on the untouched test partition (n = {len(yte):,}). Frozen "
               "configurations refitted on training + validation; each threshold re-chosen by the frozen rule "
               "(5-fold CV on training + validation, max Macro-F1).", size="scriptsize")

    sel = frozen["selected_model"]
    fig, ax = plt.subplots(figsize=(3.2, 3.0))
    ConfusionMatrixDisplay(confusion_matrix(yte, preds[sel], labels=[0, 1]), display_labels=BANK_CLASS_NAMES).plot(
        ax=ax, cmap=SEQ_CMAP, colorbar=False, values_format=",d")
    ax.set_title(f"{sel}: test confusion matrix"); ax.grid(False)
    save_fig(fig, "q5_test_confusion")

    # uncertainty of the reported test numbers (descriptive only)
    rng = np.random.default_rng(SEED)
    y_b, p_b = yte.astype(bool), preds[sel].astype(bool)
    f1s = []
    for _ in range(20):
        idx = rng.integers(0, len(yte), (500, len(yte)))
        f1s.append(_macro_f1_batch(y_b[idx], p_b[idx]))
    f1s = np.concatenate(f1s)
    top, second = frozen["top_two_by_cv"]["top"], frozen["top_two_by_cv"]["second"]
    other = second if sel == top else top
    d = paired_bootstrap(yte, preds[sel], preds[other])
    ci = pd.DataFrame([
        (f"Test Macro-F1 of {sel}", cls_metrics(yte, preds[sel])["macro_f1"], np.percentile(f1s, 2.5),
         np.percentile(f1s, 97.5)),
        (f"Delta Macro-F1 {sel} - {other}", cls_metrics(yte, preds[sel])["macro_f1"] -
         cls_metrics(yte, preds[other])["macro_f1"], np.percentile(d, 2.5), np.percentile(d, 97.5))],
        columns=["Quantity", "Point estimate", "95% CI low", "95% CI high"])
    save_table(ci, "q5_test_ci", "Bootstrap 95% intervals on the test partition (10,000 resamples of test calls; "
               "descriptive, not used for any decision).", floatfmt=".4f")
    return {"selected_model": sel, "n_test": int(len(yte))}


def regression() -> dict:
    best = load_json("q3_best")["best_params"]
    Xtr, ytr, Xva, yva = load_housing_dev()
    Xdev, ydev = pd.concat([Xtr, Xva], ignore_index=True), np.concatenate([ytr, yva])
    Xte, yte = load_housing_test(final=True)
    rows = []
    for name, make in Q3_MODELS.items():
        model = make().set_params(**{f"m__{k}": v for k, v in best[name].items()})
        model.fit(Xdev, ydev)
        m = reg_metrics(yte, model.predict(Xte))
        rows.append({"Model": name, "Test MAE": m["MAE"], "Test RMSE": m["RMSE"], "Test R2": m["R2"]})
    save_table(pd.DataFrame(rows), "q3_test_results", f"Q3 final evaluation on the untouched housing test partition "
               f"(n = {len(yte):,}; frozen hyper-parameters refitted on training + validation; USD).", floatfmt=",.3f")
    return {"n_test": int(len(yte))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-run although a test evaluation is already logged")
    args = ap.parse_args()
    if LOG.exists() and not args.force:
        raise SystemExit(f"Test set already evaluated ({LOG}). Refusing to evaluate again.")
    log = {"evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "q5_frozen_sha256": sha(ARTIFACTS / "q5_frozen.json"), "q3_best_sha256": sha(ARTIFACTS / "q3_best.json")}
    log["classification"] = classification()
    log["regression"] = regression()
    save_json(log, LOG.stem)
    print("Final test evaluation done:", log)


if __name__ == "__main__":
    main()
