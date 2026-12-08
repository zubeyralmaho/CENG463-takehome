"""Question 1 - Data preparation, leakage and experimental design (Bank Marketing).

Outputs (results/tables, results/figures):
  q1_dataset_summary, q1_feature_audit, q1_partition_sizes, q1_strat_vs_random,
  q1_rare_levels, q1_pipeline_steps, q1_leakage_duration, q1_leakage_selection,
  q1_temporal_check, q1_overlap  (tables)
  q1_class_distribution, q1_positive_rate_over_time, q1_numeric_corr,
  q1_strat_vs_random, q1_leakage_selection  (figures)
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import (
    ARTIFACTS, BANK_FEATURES, BANK_LEAKY, BANK_NUMERIC, BANK_TARGET, GRAY, PALETTE,
    SEED, TEXT2, cls_metrics, clean_bank, cv_splitter, load_bank_dev, load_bank_raw,
    make_bank_preprocessor, make_split, plt, positive_scores, save_fig, save_json, save_table,
)

N_SPLIT_SEEDS = 1000


def lr(class_weight="balanced"):
    return LogisticRegression(C=1.0, class_weight=class_weight, max_iter=2000)


# --------------------------------------------------------------------------
# (a) audit
# --------------------------------------------------------------------------
def audit(raw: pd.DataFrame, clean: pd.DataFrame, Xtr: pd.DataFrame) -> None:
    orig = [c for c in raw.columns if c != "row_order"]
    y = (raw[BANK_TARGET] == "yes").astype(int)
    n_dup = int(raw.duplicated(subset=orig).sum())
    x_cols = [c for c in orig if c not in (BANK_TARGET, BANK_LEAKY)]
    dup_x = raw.duplicated(subset=x_cols, keep=False)
    conflict = (raw[dup_x].groupby(x_cols)[BANK_TARGET].nunique() > 1).sum()
    summary = pd.DataFrame([
        ("Source", "UCI Bank Marketing, bank-additional-full.csv (Moro et al., 2014)"),
        ("Domain / unit", "Portuguese bank telemarketing calls, May 2008 - Nov 2010; one row = one call"),
        ("Target", "y: client subscribed a term deposit (yes/no)"),
        ("Rows (raw)", f"{len(raw):,}"),
        ("Exact duplicate rows (removed)", f"{n_dup}"),
        ("Rows after de-duplication", f"{len(clean):,}"),
        ("Rows sharing identical inputs (w/o duration)", f"{int(dup_x.sum()):,}"),
        ("  of which groups with conflicting labels", f"{int(conflict)}"),
        ("Input columns (raw)", f"{len(orig) - 1} (10 numeric incl. duration, 10 categorical)"),
        ("Inputs used by valid models", f"{len(BANK_FEATURES)} (9 numeric, 10 categorical)"),
        ("NaN cells (raw file)", f"{int(raw.isna().sum().sum())}"),
        ("Class 'no'", f"{int((y == 0).sum()):,} ({(y == 0).mean():.1%})"),
        ("Class 'yes'", f"{int((y == 1).sum()):,} ({(y == 1).mean():.1%})"),
        ("Majority-class accuracy", f"{max(y.mean(), 1 - y.mean()):.3f}"),
    ], columns=["Property", "Value"])
    save_table(summary, "q1_dataset_summary", "Bank Marketing dataset summary.", col_align="ll")

    corr = Xtr[BANK_NUMERIC].corr()  # training partition only
    rows = []
    for c in [c for c in orig if c != BANK_TARGET]:
        s = raw[c]
        flags = []
        if c in BANK_NUMERIC + [BANK_LEAKY]:
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            out = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).mean() if iqr > 0 else 0.0
            rng = f"{s.min():g} to {s.max():g}"
            top = f"median {s.median():g}; skew {s.skew():.1f}"
            if c == BANK_LEAKY:
                flags.append("post-outcome (known after call): excluded, used only in leakage demo")
                flags.append(f"{int((s == 0).sum())} rows with duration=0 are all 'no'")
            if c == "pdays":
                flags.append(f"999 sentinel = never contacted ({(s == 999).mean():.1%}) -> NaN + indicator")
            elif out > 0.01:
                flags.append(f"heavy tail: {out:.1%} beyond 1.5 IQR")
            if c in corr:
                hi = [o for o in corr.columns if o != c and abs(corr.loc[c, o]) > 0.9]
                if hi:
                    flags.append("|r|>0.9 with " + ", ".join(hi))
            typ, unk = "numeric", "--"
        else:
            vc = s.value_counts()
            rng = f"{vc.size} levels"
            top = f"top '{vc.index[0]}' {vc.iloc[0] / len(s):.1%}"
            nunk = int((s == "unknown").sum())
            unk = f"{nunk:,} ({nunk / len(s):.1%})" if nunk else "0"
            if nunk:
                flags.append("'unknown' kept as own level")
            rare = vc[vc < 20]
            if len(rare):
                flags.append("rare: " + ", ".join(f"{k}={v}" for k, v in rare.items()))
            typ = "categorical"
        rows.append((c, typ, int(s.nunique()), int(s.isna().sum()), unk, rng, top, "; ".join(flags)))
    audit_df = pd.DataFrame(rows, columns=["Feature", "Type", "Unique", "NaN", "'unknown'",
                                           "Range / levels", "Centre / mode", "Audit flags"])
    save_table(audit_df, "q1_feature_audit",
               "Dataset audit (full file, descriptive only; correlations from the training partition).",
               col_align="llrrrllp{6cm}", size="scriptsize")

    # class distribution
    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    counts = y.value_counts().sort_index()
    ax.bar(["no", "yes"], counts.values, color=[GRAY, PALETTE[0]], width=0.6)
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}\n({v / len(y):.1%})", ha="center", va="bottom", fontsize=8, color=TEXT2)
    ax.set_ylabel("Calls"); ax.set_title("Target distribution"); ax.set_ylim(0, counts.max() * 1.2)
    ax.grid(axis="x", visible=False)
    save_fig(fig, "q1_class_distribution")

    # positive rate along the (chronological) file order
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    block = 1000
    yy = y.to_numpy()
    rates = [yy[i:i + block].mean() for i in range(0, len(yy), block)]
    ax.plot(np.arange(len(rates)) * block + block / 2, rates, marker="o", color=PALETTE[0])
    ax.axhline(yy.mean(), color=GRAY, ls="--", lw=1)
    ax.text(len(yy) * 0.01, yy.mean() + 0.01, f"overall {yy.mean():.3f}", color=TEXT2, fontsize=8)
    ax.set_xlabel("Row position in file (chronological, May 2008 to Nov 2010)")
    ax.set_ylabel("Share of 'yes'"); ax.set_title("Positive rate per block of 1,000 consecutive calls")
    save_fig(fig, "q1_positive_rate_over_time")

    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(corr.values[i, j]) > 0.6 else "#0b0b0b")
    ax.grid(False); fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Numeric inputs: correlation (training partition)")
    save_fig(fig, "q1_numeric_corr")


# --------------------------------------------------------------------------
# (b) stratified vs ordinary random partitioning
# --------------------------------------------------------------------------
def split_deviation(y: np.ndarray, seeds, stratify: bool) -> pd.DataFrame:
    p = y.mean()
    recs = []
    for s in seeds:
        part = make_split(y, int(s), stratify=stratify)
        recs.append({k: (y[part == k].mean() - p) * 100 for k in ("train", "val", "test")}
                    | {"test_pos": int(y[part == "test"].sum())})
    return pd.DataFrame(recs)


def strat_vs_random(clean: pd.DataFrame) -> None:
    y = clean[BANK_TARGET].to_numpy()
    seeds = np.arange(N_SPLIT_SEEDS)
    # partition sizes for the fixed seed, both methods
    rows = []
    for method, strat in (("stratified", True), ("random", False)):
        part = make_split(y, SEED, stratify=strat)
        for k in ("train", "val", "test"):
            m = part == k
            rows.append((method, k, int(m.sum()), m.mean(), int(y[m].sum()), y[m].mean(),
                         (y[m].mean() - y.mean()) * 100))
    sizes = pd.DataFrame(rows, columns=["Method", "Partition", "Rows", "Share", "Positives",
                                        "Positive rate", "Deviation (pp)"])
    save_table(sizes, "q1_partition_sizes",
               f"Partition sizes and class proportions for seed {SEED} (60/20/20).", floatfmt=".4f")

    # small-sample scenario: a stratified subsample of the cleaned data
    res, dist = [], {}
    for n in (len(y), 1000, 300):
        if n == len(y):
            ys = y
        else:
            idx, _ = train_test_split(np.arange(len(y)), train_size=n, random_state=SEED, stratify=y)
            ys = y[idx]
        for method, strat in (("stratified", True), ("random", False)):
            d = split_deviation(ys, seeds, strat)
            dist[(n, method)] = d["test"].to_numpy()
            exp_pos = ys.mean() * round(0.2 * n)
            res.append({
                "n": n, "Method": method,
                "Mean |dev| train (pp)": d["train"].abs().mean(),
                "Mean |dev| val (pp)": d["val"].abs().mean(),
                "Mean |dev| test (pp)": d["test"].abs().mean(),
                "95th pct |dev| test (pp)": d["test"].abs().quantile(0.95),
                "Max |dev| test (pp)": d["test"].abs().max(),
                "Splits with test positives off by >25%": (np.abs(d["test_pos"] - exp_pos) > 0.25 * exp_pos).mean(),
            })
    save_table(pd.DataFrame(res), "q1_strat_vs_random",
               f"Class-proportion deviation of each partition from the full-sample positive rate "
               f"over {N_SPLIT_SEEDS} split seeds (pp = percentage points).", floatfmt=".3f")

    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.6), sharey=False)
    for ax, n in zip(axes, (len(y), 1000, 300)):
        bins = np.linspace(min(dist[(n, "random")].min(), -0.1), max(dist[(n, "random")].max(), 0.1), 40)
        ax.hist(dist[(n, "random")], bins=bins, color=PALETTE[1], alpha=0.75, label="random")
        ax.hist(dist[(n, "stratified")], bins=bins, color=PALETTE[0], alpha=0.85, label="stratified")
        ax.set_title(f"n = {n:,}"); ax.set_xlabel("Test positive rate - overall (pp)")
    axes[0].set_ylabel(f"Split seeds (of {N_SPLIT_SEEDS})"); axes[0].legend()
    fig.suptitle("Test-partition class-proportion deviation: stratified vs random", y=1.04)
    save_fig(fig, "q1_strat_vs_random")

    # rare categorical levels: stratifying on y does not protect them
    levels = [("education", "illiterate"), ("default", "yes"), ("month", "dec")]
    masks = {lv: (clean[lv[0]] == lv[1]).to_numpy() for lv in levels}
    rows = []
    for method, strat in (("stratified", True), ("random", False)):
        absent = {lv: 0 for lv in levels}
        unseen = {lv: 0 for lv in levels}
        for s in seeds:
            is_tr = make_split(y, int(s), stratify=strat) == "train"
            for lv, mask in masks.items():
                in_tr = (mask & is_tr).sum()
                absent[lv] += in_tr == 0
                unseen[lv] += (in_tr == 0) and (mask & ~is_tr).sum() > 0
        for lv in levels:
            rows.append((f"{lv[0]}={lv[1]}", int(masks[lv].sum()), method, absent[lv] / len(seeds),
                         unseen[lv] / len(seeds)))
    save_table(pd.DataFrame(rows, columns=["Level", "Rows", "Method", "P(absent from train)",
                                           "P(unseen level at val/test)"]),
               "q1_rare_levels", "Coverage of rare categorical levels over "
               f"{N_SPLIT_SEEDS} split seeds (target stratification only).", floatfmt=".3f")


# --------------------------------------------------------------------------
# (c) pipeline documentation + unknown-category check
# --------------------------------------------------------------------------
def pipeline_steps(Xtr: pd.DataFrame, ytr: np.ndarray, Xva: pd.DataFrame) -> None:
    rows = []
    for kind, models, num_desc in (
        ("linear", "LogReg, kNN, GaussianNB", "median impute + missing indicator (pdays) -> StandardScaler"),
        ("binned", "Bernoulli/Multinomial NB", "median impute -> quantile bins (one-hot) + pdays missing indicator"),
        ("tree", "DecisionTree, RF, AdaBoost, GradBoost", "median impute + missing indicator; no scaling"),
    ):
        pre = make_bank_preprocessor(kind).fit(Xtr)  # training partition only
        rows.append((kind, models, num_desc,
                     "one-hot; levels < 20 training rows and unseen levels -> 'infrequent'",
                     pre.transform(Xtr.head(5)).shape[1]))
    save_table(pd.DataFrame(rows, columns=["Pipeline", "Used by", "Numeric", "Categorical", "Output dim"]),
               "q1_pipeline_steps", "Preprocessing pipelines (all fitted on training data / training folds only).",
               col_align="llp{4.5cm}p{4cm}r", size="scriptsize")

    # sanity check: a category never seen in training must not break inference
    probe = Xva.head(3).copy()
    probe.loc[:, "job"] = "never-seen-job"
    probe.loc[:, "age"] = np.nan
    pipe = Pipeline([("pre", make_bank_preprocessor("linear")), ("m", lr())]).fit(Xtr, ytr)
    out = pipe.predict_proba(probe)
    assert np.isfinite(out).all()


# --------------------------------------------------------------------------
# (d) controlled leakage demonstrations (INVALID procedures, labelled)
# --------------------------------------------------------------------------
def leakage_duration() -> None:
    Xtr, ytr, Xva, yva = load_bank_dev(include_leaky=True)
    scoring = {"macro_f1": "f1_macro", "roc_auc": "roc_auc", "pr_auc": "average_precision"}
    variants = {
        "VALID: without duration": BANK_NUMERIC,
        "INVALID: with post-outcome 'duration'": BANK_NUMERIC + [BANK_LEAKY],
    }
    rows = []
    for name, num in variants.items():
        pipe = Pipeline([("pre", make_bank_preprocessor("linear", numeric=num)), ("m", lr())])
        cv = cross_validate(pipe, Xtr, ytr, cv=cv_splitter(), scoring=scoring, n_jobs=-1)
        pipe.fit(Xtr, ytr)
        m = cls_metrics(yva, pipe.predict(Xva), positive_scores(pipe, Xva))
        row = {"Procedure": name}
        for k in scoring:
            row[f"CV {k}"] = f"{cv['test_' + k].mean():.3f} +/- {cv['test_' + k].std():.3f}"
        row |= {"Val macro_f1": m["macro_f1"], "Val roc_auc": m["roc_auc"], "Val pr_auc": m["pr_auc"]}
        rows.append(row)
        if BANK_LEAKY in num:
            # deployment simulation: before the call, duration is unknown -> it
            # can only be imputed (training median).
            Xdep = Xva.copy()
            Xdep[BANK_LEAKY] = np.nan
            m2 = cls_metrics(yva, pipe.predict(Xdep), positive_scores(pipe, Xdep))
            rows.append({"Procedure": "INVALID model, duration unavailable at prediction time",
                         "CV macro_f1": "--", "CV roc_auc": "--", "CV pr_auc": "--",
                         "Val macro_f1": m2["macro_f1"], "Val roc_auc": m2["roc_auc"],
                         "Val pr_auc": m2["pr_auc"]})
    save_table(pd.DataFrame(rows), "q1_leakage_duration",
               "Leakage demonstration 1: post-outcome feature. Logistic regression (C=1, balanced), "
               "5-fold CV on the training partition and validation partition.",
               col_align="lrrrrrr", size="scriptsize")


def leakage_selection(Xtr: pd.DataFrame, ytr: np.ndarray, Xva: pd.DataFrame, yva: np.ndarray) -> None:
    """Feature selection + scaling fitted on all rows before CV (INVALID) vs inside the CV
    pipeline (VALID), with 1,000 pure-noise columns added, at several sample sizes."""
    # small subsamples contain constant one-hot columns -> harmless F-test warnings
    warnings.filterwarnings("ignore", message="Features .* are constant")
    warnings.filterwarnings("ignore", message="invalid value encountered in divide")
    n_noise, k, reps = 1000, 20, 10
    sizes = (100, 250, 500, 1000, 2500)
    noise_cols = [f"noise_{i}" for i in range(n_noise)]

    def with_noise(X, rng):
        Z = pd.DataFrame(rng.standard_normal((len(X), n_noise)), columns=noise_cols)
        return pd.concat([X.reset_index(drop=True), Z], axis=1)

    def valid_pipe():
        pre = ColumnTransformer([("real", make_bank_preprocessor("linear"), BANK_FEATURES),
                                 ("noise", "passthrough", noise_cols)])
        return Pipeline([("pre", pre), ("scale", StandardScaler()),
                         ("select", SelectKBest(f_classif, k=k)), ("m", lr())])

    recs = []
    for n in sizes:
        for r in range(reps):
            rng = np.random.default_rng(SEED + 1000 * r + n)
            idx, _ = train_test_split(np.arange(len(ytr)), train_size=n, random_state=SEED + r, stratify=ytr)
            Xs, ys = with_noise(Xtr.iloc[idx], rng), ytr[idx]
            cv = cv_splitter(SEED + r)
            # VALID: everything inside the cross-validated pipeline
            v = cross_validate(valid_pipe(), Xs, ys, cv=cv, scoring=["roc_auc", "f1_macro"])
            # INVALID: preprocessing + scaling + selection fitted on ALL n rows first
            front = Pipeline(valid_pipe().steps[:-1]).fit(Xs, ys)
            Zs = front.transform(Xs)
            iv = cross_validate(lr(), Zs, ys, cv=cv, scoring=["roc_auc", "f1_macro"])
            # Truly held-out estimate: final model fitted on the n rows, scored on the
            # validation partition (fresh noise columns, as noise carries no signal).
            final = valid_pipe().fit(Xs, ys)
            Xv = with_noise(Xva, np.random.default_rng(SEED + 7 + r))
            s = positive_scores(final, Xv)
            names = final[:-2].get_feature_names_out()[final.named_steps["select"].get_support()]
            n_noise_sel = int(sum(c.startswith("noise__") for c in names))
            recs.append({"n": n, "rep": r,
                         "valid_cv_auc": v["test_roc_auc"].mean(), "invalid_cv_auc": iv["test_roc_auc"].mean(),
                         "valid_cv_f1": v["test_f1_macro"].mean(), "invalid_cv_f1": iv["test_f1_macro"].mean(),
                         "heldout_auc": roc_auc_score(yva, s),
                         "heldout_f1": f1_score(yva, final.predict(Xv), average="macro"),
                         "noise_selected": n_noise_sel})
    df = pd.DataFrame(recs)
    df.to_csv(ARTIFACTS / "q1_leakage_selection_raw.csv", index=False)
    g = df.groupby("n")
    tab = pd.DataFrame({
        "n (training rows)": list(g.groups.keys()),
        "VALID CV ROC-AUC": [f"{a:.3f} +/- {b:.3f}" for a, b in zip(g.valid_cv_auc.mean(), g.valid_cv_auc.std())],
        "INVALID CV ROC-AUC": [f"{a:.3f} +/- {b:.3f}" for a, b in zip(g.invalid_cv_auc.mean(), g.invalid_cv_auc.std())],
        "Held-out ROC-AUC": [f"{a:.3f} +/- {b:.3f}" for a, b in zip(g.heldout_auc.mean(), g.heldout_auc.std())],
        "VALID CV Macro-F1": g.valid_cv_f1.mean().values,
        "INVALID CV Macro-F1": g.invalid_cv_f1.mean().values,
        "Held-out Macro-F1": g.heldout_f1.mean().values,
        f"Noise feats in top-{k}": g.noise_selected.mean().values,
    })
    save_table(tab, "q1_leakage_selection",
               f"Leakage demonstration 2: scaling + SelectKBest(k={k}) fitted on all rows before CV "
               f"(INVALID) vs inside each training fold (VALID). {n_noise} pure-noise columns added; "
               f"mean +/- s.d. over {reps} subsamples.", size="scriptsize", floatfmt=".3f")

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    for col, lab, c, mk, ls in (("invalid_cv_auc", "INVALID: selection on all rows (CV)", PALETTE[7], "s", "-"),
                                ("valid_cv_auc", "VALID: selection inside folds (CV)", PALETTE[0], "o", "-"),
                                ("heldout_auc", "Held-out validation partition", GRAY, "^", "--")):
        m, s = g[col].mean(), g[col].std()
        ax.errorbar(m.index, m.values, yerr=s.values, label=lab, color=c, marker=mk, ls=ls, capsize=3)
    ax.set_xscale("log"); ax.set_xlabel("Training rows n (log scale)"); ax.set_ylabel("ROC-AUC")
    ax.set_title(f"Selection leakage with {n_noise} noise features")
    ax.legend(loc="lower right")
    save_fig(fig, "q1_leakage_selection")


# --------------------------------------------------------------------------
# (e) evidence for failure modes: temporal ordering and duplicate overlap
# --------------------------------------------------------------------------
def temporal_check(clean: pd.DataFrame) -> None:
    dev = clean[clean.partition.isin(["train", "val"])].sort_values("row_order").reset_index(drop=True)
    y = dev[BANK_TARGET].to_numpy()
    cut = int(0.75 * len(dev))
    chrono = (np.arange(len(dev)) < cut)
    idx_tr, _ = train_test_split(np.arange(len(dev)), train_size=0.75, random_state=SEED, stratify=y)
    rand = np.zeros(len(dev), bool); rand[idx_tr] = True
    rows = []
    for name, tr in (("random (stratified) 75/25", rand), ("chronological 75/25", chrono)):
        pipe = Pipeline([("pre", make_bank_preprocessor("linear")), ("m", lr())])
        pipe.fit(dev.loc[tr, BANK_FEATURES], y[tr])
        Xe = dev.loc[~tr, BANK_FEATURES]
        m = cls_metrics(y[~tr], pipe.predict(Xe), positive_scores(pipe, Xe))
        rows.append((name, int(tr.sum()), int((~tr).sum()), y[tr].mean(), y[~tr].mean(),
                     m["accuracy"], m["macro_f1"], m["roc_auc"], m["pr_auc"]))
    save_table(pd.DataFrame(rows, columns=["Split of dev data", "Train rows", "Eval rows", "Train pos. rate",
                                           "Eval pos. rate", "Accuracy", "Macro-F1", "ROC-AUC", "PR-AUC"]),
               "q1_temporal_check", "Random vs chronological split of the development data "
               "(training + validation partitions only; test untouched). LogReg (C=1, balanced).",
               size="scriptsize")


def overlap_check(clean: pd.DataFrame) -> None:
    key = pd.util.hash_pandas_object(clean[BANK_FEATURES], index=False)
    tr = set(key[clean.partition == "train"])
    va_mask = clean.partition == "val"
    shared = key[va_mask].isin(tr)
    save_table(pd.DataFrame([("Validation rows", int(va_mask.sum())),
                             ("Validation rows whose 19 inputs also occur in training", int(shared.sum())),
                             ("Share", f"{shared.mean():.2%}")], columns=["Quantity", "Value"]),
               "q1_overlap", "Input-level overlap between training and validation partitions.",
               col_align="lr")


def main() -> None:
    raw = load_bank_raw()
    clean = clean_bank(raw)
    clean["partition"] = make_split(clean[BANK_TARGET].to_numpy(), SEED, stratify=True)
    Xtr, ytr, Xva, yva = load_bank_dev()
    assert len(Xtr) == (clean.partition == "train").sum()
    audit(raw, clean, Xtr)
    strat_vs_random(clean)
    pipeline_steps(Xtr, ytr, Xva)
    leakage_duration()
    leakage_selection(Xtr, ytr, Xva, yva)
    temporal_check(clean)
    overlap_check(clean)
    save_json({"seed": SEED, "fractions": [0.6, 0.2, 0.2],
               "sizes": clean.partition.value_counts().to_dict()}, "q1_split_info")
    print("Q1 done:", clean.partition.value_counts().to_dict())


if __name__ == "__main__":
    main()
