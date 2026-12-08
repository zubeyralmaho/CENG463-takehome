"""Question 3 - Numerical regression, regularisation and generalisation
(California Housing, target = median_house_value in USD).

Protocol: 60/20/20 split stratified on target quintiles (seed 463). Tuning by
5-fold CV on the training partition (selection metric: RMSE). Diagnostics on
the validation partition. The test partition is used only by
final_test_evaluation.py.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, learning_curve
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor

from common import (
    ARTIFACTS, GRAY, USD_K, HOUSING_NUMERIC, HOUSING_TARGET, N_JOBS, PALETTE, SEED, TEXT2, load_housing_dev,
    make_housing_preprocessor, plt, reg_metrics, save_fig, save_json, save_table,
)
from models import grid_table

CAP = 500001.0  # censoring value of the target in the source data
KF = KFold(n_splits=5, shuffle=True, random_state=SEED)
RIDGE_ALPHAS = np.logspace(-2, 5, 29)
LASSO_ALPHAS = np.logspace(-2, 5, 29)
GRIDS = {
    "Ridge": {"m__alpha": RIDGE_ALPHAS.round(4).tolist()},
    "Lasso": {"m__alpha": LASSO_ALPHAS.round(4).tolist()},
    "kNN": {"m__n_neighbors": [3, 5, 10, 20, 40, 80], "m__weights": ["uniform", "distance"]},
    "DecisionTree": {"m__max_depth": [4, 6, 8, 10, 12, 15, None], "m__min_samples_leaf": [1, 5, 20, 50]},
    "RandomForest": {"m__max_features": [0.33, 0.6, 1.0], "m__min_samples_leaf": [1, 3, 10],
                     "m__max_depth": [None, 20]},
}
MODEL_COLOR = {"Dummy": GRAY, "OLS": PALETTE[0], "Ridge": PALETTE[1], "Lasso": PALETTE[2], "kNN": PALETTE[7],
               "DecisionTree": PALETTE[3], "RandomForest": PALETTE[4]}


def pipe(model, scale=True, poly=None) -> Pipeline:
    steps = [("pre", make_housing_preprocessor(scale=scale))]
    if poly:
        steps.append(("poly", PolynomialFeatures(poly, include_bias=False)))
    return Pipeline(steps + [("m", model)])


BASE = {
    "Dummy": lambda: pipe(DummyRegressor(strategy="mean")),
    "OLS": lambda: pipe(LinearRegression()),
    "Ridge": lambda: pipe(Ridge()),
    "Lasso": lambda: pipe(Lasso(max_iter=50000, tol=1e-4)),
    "kNN": lambda: pipe(KNeighborsRegressor()),
    "DecisionTree": lambda: pipe(DecisionTreeRegressor(random_state=SEED), scale=False),
    "RandomForest": lambda: pipe(RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=1), scale=False),
}


# --------------------------------------------------------------------------
# (a) audit
# --------------------------------------------------------------------------
def audit(Xtr, ytr) -> None:
    full = Xtr.assign(**{HOUSING_TARGET: ytr})
    rows = []
    for c in HOUSING_NUMERIC + [HOUSING_TARGET]:
        s = full[c]
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        out = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).mean()
        mx = s.max()
        rows.append((c, int(s.isna().sum()), s.min(), s.median(), mx, s.skew(), out,
                     int((s == mx).sum())))
    save_table(pd.DataFrame(rows, columns=["Variable", "Missing", "Min", "Median", "Max", "Skew",
                                           "Share beyond 1.5 IQR", "Rows at max"]),
               "q3_audit", "California Housing audit (training partition, n = "
               f"{len(Xtr):,}). 'Rows at max' reveals censoring (target cap 500,001; age cap 52).",
               floatfmt=".3g", size="scriptsize")
    sizes = pd.read_csv(ARTIFACTS / "housing_split.csv").partition.value_counts().reindex(["train", "val", "test"])
    save_table(pd.DataFrame({"Partition": sizes.index, "Rows": sizes.values,
                             "Share": sizes.values / sizes.sum()}), "q3_partition_sizes",
               f"Housing partitions (seed {SEED}; stratified on target quintiles).", floatfmt=".3f")
    vc = Xtr["ocean_proximity"].value_counts()
    save_table(pd.DataFrame({"ocean_proximity": vc.index, "Rows (train)": vc.values}),
               "q3_categories", "Levels of the categorical predictor (training partition).")

    corr = full[HOUSING_NUMERIC + [HOUSING_TARGET]].corr()
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(corr.values[i, j]) > 0.6 else "#0b0b0b")
    ax.grid(False); fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Correlation (training partition)")
    save_fig(fig, "q3_corr")

    # variance inflation factors (numeric predictors, median-imputed, training partition)
    Z = full[HOUSING_NUMERIC].fillna(full[HOUSING_NUMERIC].median())
    vif = []
    for c in HOUSING_NUMERIC:
        others = Z.drop(columns=c)
        r2 = LinearRegression().fit(others, Z[c]).score(others, Z[c])
        vif.append((c, 1 / (1 - r2)))
    save_table(pd.DataFrame(vif, columns=["Predictor", "VIF"]), "q3_vif",
               "Variance inflation factors of the numeric predictors (training partition).", floatfmt=".1f")

    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
    axes[0].hist(ytr, bins=60, color=PALETTE[0])
    axes[0].axvline(CAP, color=PALETTE[7], ls="--", lw=1)
    axes[0].text(CAP, axes[0].get_ylim()[1] * 0.9, f" cap: {int((ytr >= CAP).sum())} rows", color=TEXT2,
                 fontsize=7, ha="right")
    axes[0].set_xlabel("median_house_value (USD)"); axes[0].set_ylabel("Districts"); axes[0].set_title("Target")
    axes[0].xaxis.set_major_formatter(USD_K)
    axes[1].hist(np.log10(ytr), bins=60, color=PALETTE[0])
    axes[1].set_xlabel("log10(median_house_value)"); axes[1].set_title("Target, log scale")
    save_fig(fig, "q3_target_distribution")


# --------------------------------------------------------------------------
# (b, d) models, tuning, Ridge/Lasso analysis
# --------------------------------------------------------------------------
def tune_all(Xtr, ytr):
    fitted, cvres, best = {}, {}, {}
    for name, make in BASE.items():
        if name in GRIDS:
            gs = GridSearchCV(make(), GRIDS[name], cv=KF, scoring="neg_root_mean_squared_error",
                              n_jobs=N_JOBS, return_train_score=True)
            gs.fit(Xtr, ytr)
            cvres[name] = pd.DataFrame(gs.cv_results_)
            best[name] = {k.replace("m__", ""): v for k, v in gs.best_params_.items()}
            model = make().set_params(**gs.best_params_)
        else:
            model, best[name] = make(), {}
        fitted[name] = model
    return fitted, cvres, best


def one_se_alpha(d: pd.DataFrame) -> float:
    """Largest alpha whose mean CV RMSE is within one standard error
    (fold s.d. / sqrt(5)) of the minimum (the '1-SE rule')."""
    a = d["param_m__alpha"].astype(float).to_numpy()
    m, s = -d["mean_test_score"].to_numpy(), d["std_test_score"].to_numpy()
    i = np.argmin(m)
    return float(a[m <= m[i] + s[i] / np.sqrt(KF.get_n_splits())].max())


def ridge_lasso_figures(cvres, Xtr, ytr, best) -> dict:
    a1se = {n: one_se_alpha(cvres[n]) for n in ("Ridge", "Lasso")}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0))
    for ax, name in zip(axes, ("Ridge", "Lasso")):
        d = cvres[name]
        a = d["param_m__alpha"].astype(float).to_numpy()
        m, s = -d["mean_test_score"].to_numpy(), d["std_test_score"].to_numpy()
        tr = -d["mean_train_score"].to_numpy()
        o = np.argsort(a)
        ax.plot(a[o], m[o], color=MODEL_COLOR[name], marker="o", ms=3, label="CV validation folds")
        ax.fill_between(a[o], (m - s)[o], (m + s)[o], color=MODEL_COLOR[name], alpha=0.15, lw=0)
        ax.plot(a[o], tr[o], color=GRAY, ls="--", label="CV training folds")
        i = np.argmin(m)
        ax.axvline(a[i], color=TEXT2, ls=":", lw=1)
        ax.axvline(a1se[name], color=TEXT2, ls="--", lw=1)
        ax.text(a[i], ax.get_ylim()[1], f" min: {a[i]:.3g}", color=TEXT2, fontsize=7, va="top")
        ax.text(a1se[name], ax.get_ylim()[1] * 0.97, f" 1-SE: {a1se[name]:.3g}", color=TEXT2, fontsize=7, va="top")
        ax.set_xscale("log"); ax.set_xlabel("alpha"); ax.set_ylabel("RMSE (USD)"); ax.set_title(f"{name}: 5-fold CV")
        ax.yaxis.set_major_formatter(USD_K)
        ax.legend(fontsize=7)
    save_fig(fig, "q3_ridge_lasso_cv")

    pre = make_housing_preprocessor().fit(Xtr)
    Z = pre.transform(Xtr)
    names = pre.get_feature_names_out()
    corr_group = ["total_rooms", "total_bedrooms", "population", "households"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=False)
    for ax, (name, est, alphas) in zip(axes, (("Ridge", Ridge, np.logspace(-2, 6, 50)),
                                              ("Lasso", Lasso, np.logspace(-2, 5, 60)))):
        coefs = np.array([est(alpha=a, max_iter=50000).fit(Z, ytr).coef_ if name == "Lasso"
                          else est(alpha=a).fit(Z, ytr).coef_ for a in alphas])
        for j, f in enumerate(names):
            hl = f in corr_group
            ci = corr_group.index(f) if hl else None
            ax.plot(alphas, coefs[:, j], color=PALETTE[ci] if hl else "#c9c8c2", lw=1.8 if hl else 0.9,
                    label=f if hl else None, zorder=3 if hl else 1)
        ax.axvline(best[name]["alpha"], color=TEXT2, ls=":", lw=1)
        ax.axvline(a1se[name], color=TEXT2, ls="--", lw=1)
        ax.set_xscale("log"); ax.set_xlabel("alpha"); ax.set_ylabel("Coefficient (USD per 1 s.d.)")
        ax.yaxis.set_major_formatter(USD_K)
        ax.set_title(f"{name} coefficient path")
    axes[0].legend(fontsize=7, title="correlated group", title_fontsize=7)
    save_fig(fig, "q3_coef_paths")

    ols = LinearRegression().fit(Z, ytr)
    rid = Ridge(alpha=best["Ridge"]["alpha"]).fit(Z, ytr)
    las = Lasso(alpha=best["Lasso"]["alpha"], max_iter=50000).fit(Z, ytr)
    rid1 = Ridge(alpha=a1se["Ridge"]).fit(Z, ytr)
    las1 = Lasso(alpha=a1se["Lasso"], max_iter=50000).fit(Z, ytr)
    fits = {"OLS": ols, f"Ridge min ({best['Ridge']['alpha']:.3g})": rid, f"Ridge 1-SE ({a1se['Ridge']:.3g})": rid1,
            f"Lasso min ({best['Lasso']['alpha']:.3g})": las, f"Lasso 1-SE ({a1se['Lasso']:.3g})": las1}
    coef = pd.DataFrame({"Feature": names} | {k: v.coef_ for k, v in fits.items()})
    coef.loc[len(coef)] = ["# zero coefficients"] + [int((np.abs(v.coef_) < 1e-8).sum()) for v in fits.values()]
    coef.loc[len(coef)] = ["L1 norm"] + [np.abs(v.coef_).sum() for v in fits.values()]
    coef.loc[len(coef)] = ["L2 norm"] + [np.linalg.norm(v.coef_) for v in fits.values()]
    save_table(coef, "q3_coefficients", "Standardised coefficients (USD per one training s.d. of the "
               "predictor) fitted on the full training partition; alpha in brackets ('min' = CV-optimal, "
               "'1-SE' = largest alpha within one standard error).", floatfmt=",.0f", size="scriptsize")

    # stability of coefficients under bootstrap resampling of the training rows
    rng = np.random.default_rng(SEED)
    B = 200
    recs = []
    for b in range(B):
        idx = rng.integers(0, len(ytr), len(ytr))
        for name, est in (("OLS", LinearRegression()), ("Ridge 1-SE", Ridge(alpha=a1se["Ridge"])),
                          ("Lasso 1-SE", Lasso(alpha=a1se["Lasso"], max_iter=50000))):
            c = est.fit(Z[idx], ytr[idx]).coef_
            recs += [{"model": name, "feature": f, "coef": c[j]} for j, f in enumerate(names) if f in corr_group]
    boot = pd.DataFrame(recs)
    summ = boot.groupby(["feature", "model"]).coef.agg(["mean", "std", lambda s: (np.abs(s) < 1e-8).mean()])
    summ.columns = ["Mean coef", "Bootstrap s.d.", "Share of zeros"]
    save_table(summ.reset_index().rename(columns={"feature": "Feature", "model": "Model"}), "q3_coef_bootstrap",
               f"Coefficient stability of the correlated predictors over {B} bootstrap resamples of the "
               "training partition (preprocessing fixed).", floatfmt=",.2f", size="scriptsize")
    fig, ax = plt.subplots(figsize=(7, 3))
    pos = 0
    ticks, labels = [], []
    for f in corr_group:
        for k, (name, c) in enumerate((("OLS", PALETTE[0]), ("Ridge 1-SE", PALETTE[1]), ("Lasso 1-SE", PALETTE[2]))):
            v = boot[(boot.feature == f) & (boot.model == name)].coef
            bp = ax.boxplot(v, positions=[pos], widths=0.6, patch_artist=True, showfliers=False)
            for patch in bp["boxes"]:
                patch.set_facecolor(c); patch.set_alpha(0.7)
            pos += 1
        ticks.append(pos - 2); labels.append(f); pos += 1
    ax.set_xticks(ticks, labels); ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_ylabel("Coefficient (USD per 1 s.d.)"); ax.yaxis.set_major_formatter(USD_K)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, alpha=0.7, label=n) for n, c in
                       (("OLS", PALETTE[0]), ("Ridge 1-SE", PALETTE[1]), ("Lasso 1-SE", PALETTE[2]))], ncols=3)
    ax.set_title(f"Bootstrap distribution ({B} resamples) of correlated-predictor coefficients")
    ax.grid(axis="x", visible=False)
    save_fig(fig, "q3_coef_bootstrap")
    return a1se


# --------------------------------------------------------------------------
# (c) complexity and learning curves
# --------------------------------------------------------------------------
def complexity_curves(Xtr, ytr, Xva, yva, best) -> None:
    rows = []
    for d in (1, 2, 3, 4):
        p = pipe(LinearRegression(), poly=d)
        cv = cross_validate(p, Xtr, ytr, cv=KF, scoring="neg_root_mean_squared_error", return_train_score=True,
                            n_jobs=N_JOBS)
        p.fit(Xtr, ytr)
        rows.append({"family": "polynomial OLS", "complexity": d, "n_features": p["poly"].n_output_features_,
                     "train_rmse": reg_metrics(ytr, p.predict(Xtr))["RMSE"],
                     "cv_rmse": -cv["test_score"].mean(), "cv_rmse_std": cv["test_score"].std(),
                     "val_rmse": reg_metrics(yva, p.predict(Xva))["RMSE"]})
    for depth in list(range(1, 21)) + [25, 30]:
        p = pipe(DecisionTreeRegressor(max_depth=depth, random_state=SEED), scale=False)
        cv = cross_validate(p, Xtr, ytr, cv=KF, scoring="neg_root_mean_squared_error", n_jobs=N_JOBS)
        p.fit(Xtr, ytr)
        rows.append({"family": "decision tree", "complexity": depth, "n_features": np.nan,
                     "train_rmse": reg_metrics(ytr, p.predict(Xtr))["RMSE"],
                     "cv_rmse": -cv["test_score"].mean(), "cv_rmse_std": cv["test_score"].std(),
                     "val_rmse": reg_metrics(yva, p.predict(Xva))["RMSE"]})
    df = pd.DataFrame(rows)
    df.to_csv(ARTIFACTS / "q3_complexity.csv", index=False)
    poly = df[df.family == "polynomial OLS"]
    save_table(poly[["complexity", "n_features", "train_rmse", "cv_rmse", "cv_rmse_std", "val_rmse"]]
               .rename(columns={"complexity": "Degree", "n_features": "Features", "train_rmse": "Train RMSE",
                                "cv_rmse": "CV RMSE", "cv_rmse_std": "CV s.d.", "val_rmse": "Validation RMSE"}),
               "q3_poly_complexity", "Polynomial-degree complexity study (OLS on standardised inputs; USD).",
               floatfmt=",.0f")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0))
    ax = axes[0]
    ax.plot(poly.complexity, poly.train_rmse, marker="o", color=GRAY, ls="--", label="training")
    ax.errorbar(poly.complexity, poly.cv_rmse, yerr=poly.cv_rmse_std, marker="s", color=PALETTE[0], capsize=3,
                label="5-fold CV")
    ax.plot(poly.complexity, poly.val_rmse, marker="^", color=PALETTE[1], label="validation partition")
    ax.set_yscale("log"); ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("Polynomial degree")
    ax.set_ylabel("RMSE (USD, log scale)"); ax.set_title("Polynomial regression"); ax.legend(fontsize=7)
    tree = df[df.family == "decision tree"]
    ax = axes[1]
    ax.plot(tree.complexity, tree.train_rmse, marker="o", ms=3, color=GRAY, ls="--", label="training")
    ax.plot(tree.complexity, tree.cv_rmse, marker="s", ms=3, color=PALETTE[0], label="5-fold CV")
    ax.fill_between(tree.complexity, tree.cv_rmse - tree.cv_rmse_std, tree.cv_rmse + tree.cv_rmse_std,
                    color=PALETTE[0], alpha=0.15, lw=0)
    ax.plot(tree.complexity, tree.val_rmse, marker="^", ms=3, color=PALETTE[1], label="validation partition")
    ax.set_xlabel("max_depth"); ax.set_ylabel("RMSE (USD)"); ax.set_title("Decision-tree regressor"); ax.legend(fontsize=7)
    ax.yaxis.set_major_formatter(USD_K)
    save_fig(fig, "q3_complexity")

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    sizes = np.linspace(0.05, 1.0, 10)
    for name, model, c in (("OLS", pipe(LinearRegression()), PALETTE[0]),
                           ("DecisionTree", pipe(DecisionTreeRegressor(random_state=SEED, **best["DecisionTree"]),
                                                 scale=False), PALETTE[3]),
                           ("RandomForest", pipe(RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=1,
                                                                       **best["RandomForest"]), scale=False),
                            PALETTE[4])):
        n, tr, va = learning_curve(model, Xtr, ytr, train_sizes=sizes, cv=KF, n_jobs=N_JOBS,
                                   scoring="neg_root_mean_squared_error", shuffle=True, random_state=SEED)
        ax.plot(n, -tr.mean(1), color=c, ls="--", lw=1.2)
        ax.plot(n, -va.mean(1), color=c, marker="o", ms=3, label=name)
    ax.plot([], [], color=GRAY, ls="--", label="training (dashed)")
    ax.set_xlabel("Training rows"); ax.set_ylabel("RMSE (USD)"); ax.set_title("Learning curves (5-fold CV; solid = CV)")
    ax.yaxis.set_major_formatter(USD_K)
    ax.legend(fontsize=7)
    save_fig(fig, "q3_learning_curves")


# --------------------------------------------------------------------------
# (e) metrics, diagnostic plots, large residuals
# --------------------------------------------------------------------------
def evaluate(fitted, cvres, best, Xtr, ytr, Xva, yva):
    rows, preds = [], {}
    for name, model in fitted.items():
        cv = cross_validate(model, Xtr, ytr, cv=KF, n_jobs=N_JOBS,
                            scoring={"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error",
                                     "R2": "r2"})
        t0 = time.perf_counter(); model.fit(Xtr, ytr); fit_s = time.perf_counter() - t0
        preds[name] = model.predict(Xva)
        trm, vam = reg_metrics(ytr, model.predict(Xtr)), reg_metrics(yva, preds[name])
        rows.append({"Model": name, "Configuration": ", ".join(f"{k}={v}" for k, v in best[name].items()) or "--",
                     "Train RMSE": trm["RMSE"],
                     "CV RMSE": f"{-cv['test_RMSE'].mean():,.0f} +/- {cv['test_RMSE'].std():,.0f}",
                     "CV R2": f"{cv['test_R2'].mean():.3f}",
                     "Val MAE": vam["MAE"], "Val RMSE": vam["RMSE"], "Val R2": vam["R2"], "Fit (s)": fit_s})
    df = pd.DataFrame(rows)
    save_table(df, "q3_results", "Regression results (USD). Tuning by 5-fold CV RMSE on the training partition; "
               "validation = held-out validation partition.", floatfmt=",.3f", col_align="lp{3.2cm}rrrrrrr",
               size="scriptsize")
    return preds


def diagnostic_plots(preds, Xva, yva) -> None:
    lin = min(("OLS", "Ridge", "Lasso"), key=lambda n: reg_metrics(yva, preds[n])["RMSE"])
    nonlin = min(("kNN", "DecisionTree", "RandomForest"), key=lambda n: reg_metrics(yva, preds[n])["RMSE"])
    capped = yva >= CAP
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.4))
    for col, name in enumerate((lin, nonlin)):
        p = preds[name]
        ax = axes[0, col]
        ax.scatter(p[~capped], yva[~capped], s=4, alpha=0.35, color=MODEL_COLOR[name], lw=0, label="uncapped")
        ax.scatter(p[capped], yva[capped], s=6, alpha=0.6, color=TEXT2, marker="x", lw=0.6,
                   label=f"capped target (= {int(CAP):,})")
        lim = [min(p.min(), yva.min()), max(p.max(), yva.max())]
        ax.plot(lim, lim, color=TEXT2, ls=":", lw=1)
        ax.set_xlabel("Predicted (USD)"); ax.set_ylabel("Actual (USD)"); ax.set_title(f"{name}: predicted vs actual")
        ax.xaxis.set_major_formatter(USD_K); ax.yaxis.set_major_formatter(USD_K)
        ax.legend(fontsize=7, loc="upper left")
        ax = axes[1, col]
        r = yva - p
        ax.scatter(p[~capped], r[~capped], s=4, alpha=0.35, color=MODEL_COLOR[name], lw=0)
        ax.scatter(p[capped], r[capped], s=6, alpha=0.6, color=TEXT2, marker="x", lw=0.6)
        ax.axhline(0, color=TEXT2, ls=":", lw=1)
        ax.set_xlabel("Predicted (USD)"); ax.set_ylabel("Residual = actual - predicted (USD)")
        ax.set_title(f"{name}: residuals vs predicted")
        ax.xaxis.set_major_formatter(USD_K); ax.yaxis.set_major_formatter(USD_K)
    save_fig(fig, "q3_diagnostics")

    rows = []
    for name in (lin, nonlin):
        r = yva - preds[name]
        top = np.argsort(-np.abs(r))[:10]
        d = Xva.iloc[top].copy()
        d.insert(0, "model", name)
        d.insert(1, "val_row", top)
        d["actual"], d["predicted"], d["residual"] = yva[top], preds[name][top], r[top]
        rows.append(d)
    big = pd.concat(rows)
    big = big[["model", "val_row", "longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms",
               "population", "households", "median_income", "ocean_proximity", "actual", "predicted", "residual"]]
    save_table(big, "q3_large_residuals", f"Ten largest absolute validation residuals of {lin} and {nonlin} "
               "(USD; NaN total_bedrooms = missing in source).", floatfmt=",.2f", size="tiny")

    # residual summary by segment (best non-linear model)
    r = yva - preds[nonlin]
    seg = pd.DataFrame({"ocean_proximity": Xva.ocean_proximity.values, "capped": np.where(capped, "capped", "not capped"),
                        "income_band": pd.cut(Xva.median_income, [0, 2, 4, 6, 8, 16]).astype(str).values,
                        "resid": r, "abs": np.abs(r)})
    out = []
    for col in ("capped", "ocean_proximity", "income_band"):
        for lev, g in seg.groupby(col):
            out.append((col, lev, len(g), g.resid.mean(), g["abs"].mean(), np.sqrt((g.resid ** 2).mean())))
    save_table(pd.DataFrame(out, columns=["Segment", "Level", "n", "Mean residual", "MAE", "RMSE"]),
               "q3_residual_segments", f"Validation residuals of {nonlin} by segment (USD).", floatfmt=",.0f")


def main() -> None:
    Xtr, ytr, Xva, yva = load_housing_dev()
    print("housing partitions:", len(Xtr), len(Xva))
    audit(Xtr, ytr)
    save_table(grid_table({k: {p.replace("m__", ""): v for p, v in g.items()} for k, g in GRIDS.items()}),
               "q3_search_spaces", "Q3 search spaces (5-fold CV on the training partition, selection: RMSE).",
               col_align="llp{9cm}", size="scriptsize")
    fitted, cvres, best = tune_all(Xtr, ytr)
    print("best:", best)
    a1se = ridge_lasso_figures(cvres, Xtr, ytr, best)
    complexity_curves(Xtr, ytr, Xva, yva, best)
    preds = evaluate(fitted, cvres, best, Xtr, ytr, Xva, yva)
    diagnostic_plots(preds, Xva, yva)
    save_json({"best_params": best, "one_se_alpha": a1se,
               "selection_rule": "min mean 5-fold CV RMSE on training partition"}, "q3_best")
    print("Q3 done")


if __name__ == "__main__":
    main()
