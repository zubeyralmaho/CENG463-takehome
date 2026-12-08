"""Question 5 - Robustness, statistical comparison and model selection.

Candidates are the frozen configurations selected in Q2 and Q4 (hyper-
parameters are NOT re-tuned here). Everything in this script uses the training
and validation partitions only. It ends by writing the frozen candidate list
and the frozen selection rule to results/artifacts/q5_frozen.json, which is
the only input of final_test_evaluation.py.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_validate

from common import (
    ARTIFACTS, BANK_FEATURES, BANK_NUMERIC, GRAY, MODEL_STYLE, PALETTE, SEED, TEXT2, cls_metrics, cv_splitter,
    load_bank_dev, load_json, plt, positive_scores, save_fig, save_json, save_table,
)
from models import SCORING, describe, final

CANDIDATES = ["LogReg", "NaiveBayes", "kNN", "DecisionTree", "RandomForest", "AdaBoost", "GradBoost"]
LINEAR_PROB = {"LogReg", "NaiveBayes"}
ENSEMBLES = {"RandomForest", "AdaBoost", "GradBoost"}
CV_SEED = SEED + 1  # fresh fold assignment, different from the tuning folds
MISSING_RATES = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
NOISE_SCALES = [0.0, 0.10, 0.25, 0.50, 1.00]
N_CORRUPTION_DRAWS = 5
B_F1, B_AP = 10_000, 2_000
CONFIG = Path(__file__).with_name("q5_mcda_config.json")


def frozen_params() -> dict:
    q2, q4 = load_json("q2_best")["best_params"], load_json("q4_best")["best_params"]
    return {n: (q2 | q4)[n] for n in CANDIDATES}


# --------------------------------------------------------------------------
# (a) cross-validation with a fresh fold seed
# --------------------------------------------------------------------------
def cv_compare(params, Xtr, ytr) -> pd.DataFrame:
    recs = []
    for name in ["Dummy"] + CANDIDATES:
        r = cross_validate(final(name, params.get(name, {}), n_jobs=1), Xtr, ytr, cv=cv_splitter(CV_SEED),
                           scoring=SCORING, n_jobs=-1)
        for k in range(len(r["fit_time"])):
            recs.append({"model": name, "fold": k + 1} | {m: r[f"test_{m}"][k] for m in SCORING})
        print(f"  CV {name}: {r['test_macro_f1'].mean():.3f}", flush=True)
    folds = pd.DataFrame(recs)
    folds.to_csv(ARTIFACTS / "q5_cv_folds.csv", index=False)
    g = folds.groupby("model", sort=False)
    tab = pd.DataFrame({
        "Model": list(g.groups),
        "Family": ["baseline" if n == "Dummy" else "linear/probabilistic" if n in LINEAR_PROB else
                   "ensemble" if n in ENSEMBLES else "instance-based" if n == "kNN" else "single tree" for n in g.groups],
        "CV Macro-F1": [f"{a:.3f} +/- {b:.3f}" for a, b in zip(g.macro_f1.mean(), g.macro_f1.std(ddof=1))],
        "Min fold": g.macro_f1.min().values, "Max fold": g.macro_f1.max().values,
        "CV PR-AUC": [f"{a:.3f} +/- {b:.3f}" for a, b in zip(g.pr_auc.mean(), g.pr_auc.std(ddof=1))],
        "CV ROC-AUC": [f"{a:.3f} +/- {b:.3f}" for a, b in zip(g.roc_auc.mean(), g.roc_auc.std(ddof=1))],
    })
    save_table(tab, "q5_cv", f"Frozen candidates in deployed form: 5-fold stratified CV on the training partition "
               f"with a fresh fold seed ({CV_SEED}); the decision threshold is re-tuned inside each outer training "
               "fold (nested 5-fold CV); mean +/- s.d. (ddof=1) over folds.", size="scriptsize")

    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    order = CANDIDATES
    for i, name in enumerate(order):
        v = folds[folds.model == name].sort_values("fold").macro_f1.to_numpy()
        c, mk = MODEL_STYLE[name]
        ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, color=c, marker=mk, s=22, zorder=3)
        ax.hlines(v.mean(), i - 0.3, i + 0.3, color=TEXT2, lw=1.5)
    for k in range(1, 6):  # paired structure: same fold across models
        v = [folds[(folds.model == n) & (folds.fold == k)].macro_f1.iloc[0] for n in order]
        ax.plot(np.arange(len(order)) + np.linspace(-0.15, 0.15, 5)[k - 1], v, color="#d8d7d2", lw=0.7, zorder=1)
    ax.axhline(folds[folds.model == "Dummy"].macro_f1.mean(), color=GRAY, ls="--", lw=1)
    ax.text(len(order) - 0.5, folds[folds.model == "Dummy"].macro_f1.mean() + 0.005, "majority baseline",
            color=TEXT2, fontsize=7, ha="right")
    ax.set_xticks(range(len(order)), order); ax.set_ylabel("Macro-F1 per fold")
    ax.set_title("5-fold CV Macro-F1 (bar = mean; grey lines connect the same fold)")
    ax.grid(axis="x", visible=False)
    save_fig(fig, "q5_cv_folds")
    return folds


# --------------------------------------------------------------------------
# (b) robustness on the validation partition
# --------------------------------------------------------------------------
def mask_missing(X: pd.DataFrame, rate: float, rng) -> pd.DataFrame:
    """MCAR masking of input cells: numeric -> NaN (imputed by the fitted
    pipeline), categorical -> 'unknown' (the dataset's own missing code).
    Note: a masked pdays becomes indistinguishable from 'never contacted'."""
    Xc = X.copy()
    M = rng.random(X.shape) < rate
    for j, c in enumerate(X.columns):
        if M[:, j].any():
            Xc.loc[M[:, j], c] = np.nan if c in BANK_NUMERIC else "unknown"
    return Xc


def add_noise(X: pd.DataFrame, scale: float, rng, train_std: pd.Series) -> pd.DataFrame:
    Xc = X.copy()
    for c in BANK_NUMERIC:
        Xc[c] = Xc[c] + rng.normal(0.0, scale * train_std[c], len(Xc))
    return Xc


def robustness(fitted, Xtr, Xva, yva) -> pd.DataFrame:
    train_std = Xtr[BANK_NUMERIC].std()
    # Pre-generate every corrupted copy once, so all models see identical inputs.
    sets = []
    for r in MISSING_RATES:
        for d in range(N_CORRUPTION_DRAWS if r > 0 else 1):
            sets.append(("missing values", r, d, mask_missing(Xva, r, np.random.default_rng(SEED + 100 * d + int(r * 1000)))))
    for s in NOISE_SCALES:
        for d in range(N_CORRUPTION_DRAWS if s > 0 else 1):
            sets.append(("numeric noise", s, d, add_noise(Xva, s, np.random.default_rng(SEED + 7 + 100 * d + int(s * 1000)),
                                                         train_std)))
    recs = []
    for name, pipe in fitted.items():
        for scen, sev, d, Xc in sets:
            pred = pipe.predict(Xc)
            m = cls_metrics(yva, pred, positive_scores(pipe, Xc))
            recs.append({"model": name, "scenario": scen, "severity": sev, "draw": d, "macro_f1": m["macro_f1"],
                         "pr_auc": m["pr_auc"], "recall_yes": m["recall_yes"]})
    df = pd.DataFrame(recs)
    df.to_csv(ARTIFACTS / "q5_robustness_raw.csv", index=False)
    agg = df.groupby(["scenario", "model", "severity"]).macro_f1.agg(["mean", "std"]).reset_index()
    for scen, levels, lab in (("missing values", MISSING_RATES, "rate"), ("numeric noise", NOISE_SCALES, "sigma")):
        s = agg[agg.scenario == scen]
        piv = s.pivot(index="model", columns="severity", values="mean").reindex(["Dummy"] + CANDIDATES)
        piv.columns = [f"{lab}={c:g}" for c in piv.columns]
        save_table(piv.reset_index().rename(columns={"model": "Model"}),
                   f"q5_robust_{'missing' if scen.startswith('missing') else 'noise'}",
                   f"Validation Macro-F1 under {scen} (mean of {N_CORRUPTION_DRAWS} corruption draws; identical "
                   "corrupted inputs for every model)." + (" Numeric noise: Gaussian with s.d. = sigma x training "
                                                           "s.d. of each numeric input." if lab == "sigma" else
                                                           " MCAR masking of all 19 inputs."), size="scriptsize")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, scen, xlabel in ((axes[0], "missing values", "Share of input cells masked (MCAR)"),
                             (axes[1], "numeric noise", "Noise s.d. / training s.d.")):
        s = agg[agg.scenario == scen]
        for name in CANDIDATES:
            v = s[s.model == name].sort_values("severity")
            c, mk = MODEL_STYLE[name]
            ax.errorbar(v.severity, v["mean"], yerr=v["std"], color=c, marker=mk, ms=4, capsize=2, label=name)
        dm = s[s.model == "Dummy"]["mean"].mean()
        ax.axhline(dm, color=GRAY, ls="--", lw=1)
        ax.text(s.severity.max(), dm + 0.005, "majority baseline", color=TEXT2, fontsize=7, ha="right")
        ax.set_xlabel(xlabel); ax.set_ylabel("Validation Macro-F1"); ax.set_title(f"Robustness: {scen}")
    axes[1].legend(fontsize=7, ncols=2, loc="lower left")
    save_fig(fig, "q5_robustness")
    return df


# --------------------------------------------------------------------------
# (c) paired bootstrap on the validation partition
# --------------------------------------------------------------------------
def _macro_f1_batch(y, p):
    tp = (y & p).sum(1); fp = (~y & p).sum(1); fn = (y & ~p).sum(1); tn = (~y & ~p).sum(1)
    f1_pos = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    f1_neg = np.where(2 * tn + fp + fn > 0, 2 * tn / np.maximum(2 * tn + fp + fn, 1), 0.0)
    return (f1_pos + f1_neg) / 2


def paired_bootstrap(y, pred_a, pred_b, B=B_F1, seed=SEED, chunk=500):
    y, a, b = y.astype(bool), pred_a.astype(bool), pred_b.astype(bool)
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, B, chunk):
        idx = rng.integers(0, len(y), (min(chunk, B - start), len(y)))
        out.append(_macro_f1_batch(y[idx], a[idx]) - _macro_f1_batch(y[idx], b[idx]))
    return np.concatenate(out)


def bootstrap(fitted, Xva, yva, cv_mean) -> dict:
    preds = {n: p.predict(Xva) for n, p in fitted.items()}
    scores = {n: positive_scores(p, Xva) for n, p in fitted.items()}
    ranked = cv_mean.sort_values(ascending=False).index.tolist()
    top = ranked[0]
    rows = []
    for other in [n for n in ranked if n != top]:
        d = paired_bootstrap(yva, preds[top], preds[other])
        obs = cls_metrics(yva, preds[top])["macro_f1"] - cls_metrics(yva, preds[other])["macro_f1"]
        rows.append({"Comparison": f"{top} - {other}", "Observed delta": obs, "Bootstrap mean": d.mean(),
                     "95% CI low": np.percentile(d, 2.5), "95% CI high": np.percentile(d, 97.5),
                     "Share of resamples <= 0": (d <= 0).mean()})
    tab = pd.DataFrame(rows)
    save_table(tab, "q5_bootstrap_f1", f"Paired bootstrap of the validation Macro-F1 difference between the "
               f"best model by CV ({top}) and every other candidate. Sampling unit: validation call (row); "
               f"{B_F1:,} resamples of n = {len(yva):,}; percentile intervals; seed {SEED}.", floatfmt=".4f",
               size="scriptsize")

    # second, threshold-free comparison for the top-2 pair (PR-AUC)
    second = ranked[1]
    rng = np.random.default_rng(SEED + 5)
    d_ap = []
    for _ in range(B_AP):
        idx = rng.integers(0, len(yva), len(yva))
        d_ap.append(average_precision_score(yva[idx], scores[top][idx]) -
                    average_precision_score(yva[idx], scores[second][idx]))
    d_ap = np.array(d_ap)
    d_f1 = paired_bootstrap(yva, preds[top], preds[second])
    pair = pd.DataFrame([
        ("Macro-F1", B_F1, cls_metrics(yva, preds[top])["macro_f1"] - cls_metrics(yva, preds[second])["macro_f1"],
         np.percentile(d_f1, 2.5), np.percentile(d_f1, 97.5), (d_f1 <= 0).mean()),
        ("PR-AUC", B_AP, average_precision_score(yva, scores[top]) - average_precision_score(yva, scores[second]),
         np.percentile(d_ap, 2.5), np.percentile(d_ap, 97.5), (d_ap <= 0).mean())],
        columns=["Metric", "Resamples", "Observed delta", "95% CI low", "95% CI high", "Share <= 0"])
    save_table(pair, "q5_bootstrap_pair", f"Paired bootstrap for the top-2 models by CV Macro-F1: {top} - {second} "
               "(validation partition, sampling unit = call).", floatfmt=".4f")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.0), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    y = np.arange(len(tab))[::-1]
    ax.errorbar(tab["Observed delta"], y, xerr=[tab["Observed delta"] - tab["95% CI low"],
                                               tab["95% CI high"] - tab["Observed delta"]],
                fmt="o", color=PALETTE[0], capsize=3)
    ax.axvline(0, color=GRAY, ls="--", lw=1)
    ax.set_yticks(y, tab.Comparison, fontsize=7); ax.set_xlabel("Delta validation Macro-F1 (95% bootstrap CI)")
    ax.set_title("Paired bootstrap vs best CV model"); ax.grid(axis="y", visible=False)
    ax = axes[1]
    ax.hist(d_f1, bins=60, color=PALETTE[0], alpha=0.85)
    ax.axvline(0, color=GRAY, ls="--", lw=1)
    for q in (2.5, 97.5):
        ax.axvline(np.percentile(d_f1, q), color=TEXT2, ls=":", lw=1)
    ax.set_xlabel(f"Delta Macro-F1, {top} - {second}"); ax.set_ylabel("Resamples")
    ax.set_title(f"Bootstrap distribution (B = {B_F1:,})")
    save_fig(fig, "q5_bootstrap")
    return {"top": top, "second": second}


# --------------------------------------------------------------------------
# (d) multi-criteria selection with sensitivity analysis
# --------------------------------------------------------------------------
def mcda(cv_mean, rob, timing) -> tuple[str, pd.DataFrame]:
    cfg = json.loads(CONFIG.read_text())
    miss = rob[rob.scenario == "missing values"]
    clean = miss[miss.severity == 0].set_index("model").macro_f1
    retention = (miss[miss.severity > 0].groupby(["model", "severity"]).macro_f1.mean()
                 .div(clean, level="model").groupby("model").mean())
    raw = pd.DataFrame({
        "performance": cv_mean[CANDIDATES],
        "robustness": retention[CANDIDATES],
        "interpretability": pd.Series(cfg["interpretability"])[CANDIDATES],
        "training_cost": timing["fit_s"][CANDIDATES],
        "inference_cost": timing["infer_ms_per_1k"][CANDIDATES],
        "implementation_complexity": pd.Series(cfg["implementation_complexity"])[CANDIDATES],
    })
    norm = pd.DataFrame(index=raw.index)
    for c, spec in cfg["criteria"].items():
        v = np.log10(raw[c]) if spec["scale"] == "log" else raw[c].astype(float)
        s = (v - v.min()) / (v.max() - v.min()) if v.max() > v.min() else v * 0 + 1
        norm[c] = s if spec["direction"] == "max" else 1 - s
    w = pd.Series(cfg["weights"])[norm.columns]
    w = w / w.sum()
    score = norm @ w
    table = raw.copy()
    table.columns = ["CV Macro-F1", "Robustness (retention)", "Interpretability (1-5)", "Train time (s)",
                     "Inference (ms/1k)", "Complexity (1-5)"]
    table["Weighted score"] = score
    table["Rank"] = score.rank(ascending=False).astype(int)
    table = table.sort_values("Rank")
    save_table(table.reset_index().rename(columns={"index": "Model"}), "q5_mcda",
               "Multi-criteria selection table (validation/CV evidence only). Criteria are min-max normalised "
               "(times on a log10 scale; cost and complexity reversed) and combined with the weights "
               f"{', '.join(f'{k}={v:.2f}' for k, v in w.items())} (src/q5\\_mcda\\_config.json).",
               floatfmt=".3f", size="scriptsize")
    winner = score.idxmax()

    # sensitivity: one-at-a-time halving/doubling, named scenarios, random weights
    scen = [("default weights", w)]
    for c in w.index:
        for f in (0.5, 2.0):
            ww = w.copy(); ww[c] *= f
            scen.append((f"{c} x{f:g}", ww / ww.sum()))
    eq = pd.Series(1.0, index=w.index)
    scen.append(("equal weights", eq / eq.sum()))
    perf_only = pd.Series(0.0, index=w.index); perf_only["performance"] = 1
    scen.append(("performance only", perf_only))
    no_cost = w.copy(); no_cost[["training_cost", "inference_cost", "implementation_complexity"]] = 0
    scen.append(("performance + robustness + interpretability", no_cost / no_cost.sum()))
    rows = []
    for nm, ww in scen:
        s = norm @ ww
        top2 = s.sort_values(ascending=False)
        rows.append((nm, top2.index[0], top2.iloc[0], top2.index[1], top2.iloc[0] - top2.iloc[1]))
    sens = pd.DataFrame(rows, columns=["Weight scenario", "Winner", "Score", "Runner-up", "Margin"])
    save_table(sens, "q5_sensitivity", "Sensitivity of the selected model to the criteria weights.", floatfmt=".3f",
               size="scriptsize")

    rng = np.random.default_rng(SEED)
    wins = {}
    for label, alpha in (("uniform Dirichlet(1,...,1)", np.ones(len(w))), ("Dirichlet centred on defaults (20 w)", 20 * w.values)):
        W = rng.dirichlet(alpha, 10_000)
        win = norm.values @ W.T
        wins[label] = pd.Series(np.bincount(win.argmax(0), minlength=len(norm)) / W.shape[0], index=norm.index)
    wf = pd.DataFrame(wins)
    save_table(wf.reset_index().rename(columns={"index": "Model"}), "q5_weight_sampling",
               "Share of 10,000 random weight vectors under which each model ranks first.", floatfmt=".3f")
    fig, ax = plt.subplots(figsize=(7, 2.8))
    x = np.arange(len(wf))
    for j, (col, c) in enumerate(zip(wf.columns, (PALETTE[0], PALETTE[1]))):
        ax.bar(x + (j - 0.5) * 0.38, wf[col], width=0.36, color=c, label=col)
    ax.set_xticks(x, wf.index); ax.set_ylabel("Share of weight draws won"); ax.legend(fontsize=7)
    ax.set_title("Weight-sensitivity: how often each candidate is selected"); ax.grid(axis="x", visible=False)
    save_fig(fig, "q5_weight_sensitivity")
    return winner, table


def main() -> None:
    Xtr, ytr, Xva, yva = load_bank_dev()
    params = frozen_params()
    save_table(pd.DataFrame([(n, describe(params[n])) for n in CANDIDATES], columns=["Candidate", "Frozen configuration"]),
               "q5_candidates", "Frozen candidates (selected in Q2/Q4 by CV Macro-F1; not re-tuned).",
               col_align="lp{11cm}", size="scriptsize")
    print("Q5 (a) CV ...", flush=True)
    folds = cv_compare(params, Xtr, ytr)
    cv_mean = folds.groupby("model").macro_f1.mean()

    fitted, timing = {}, {}
    for name in ["Dummy"] + CANDIDATES:
        pipe = final(name, params.get(name, {}))
        t0 = time.perf_counter(); pipe.fit(Xtr, ytr); fit_s = time.perf_counter() - t0
        fit_s = getattr(pipe, "refit_time_", fit_s)
        inf = []
        for _ in range(3):
            t0 = time.perf_counter(); pipe.predict_proba(Xva); inf.append(time.perf_counter() - t0)
        fitted[name] = pipe
        timing[name] = {"fit_s": fit_s, "infer_ms_per_1k": 1e3 * np.median(inf) / len(Xva) * 1e3}
    timing = pd.DataFrame(timing).T
    print("Q5 (b) robustness ...", flush=True)
    rob = robustness(fitted, Xtr, Xva, yva)
    print("Q5 (c) bootstrap ...", flush=True)
    pair = bootstrap({n: p for n, p in fitted.items() if n != "Dummy"}, Xva, yva, cv_mean[CANDIDATES])
    print("Q5 (d) MCDA ...", flush=True)
    winner, table = mcda(cv_mean, rob, timing)

    cfg_bytes = CONFIG.read_bytes()
    frozen = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "candidates": {n: params[n] for n in CANDIDATES},
        "baseline": "Dummy (most_frequent)",
        "selected_model": winner,
        "selection_rule": "highest weighted multi-criteria score with the default weights in q5_mcda_config.json "
                          "(computed from CV / validation evidence only)",
        "decision_threshold": "chosen by 5-fold stratified CV on the fitting data (max Macro-F1 over 0.02..0.98)",
        "validation_thresholds": {n: getattr(p, "threshold_", 0.5) for n, p in fitted.items()},
        "final_training_data": "training + validation partitions (frozen hyper-parameters)",
        "mcda_config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
        "top_two_by_cv": pair,
        "features": BANK_FEATURES,
    }
    save_json(frozen, "q5_frozen")
    print("Q5 done. Selected:", winner)


if __name__ == "__main__":
    main()
