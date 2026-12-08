"""Question 3 - Numerical regression, regularisation and generalisation.

Dataset: California Housing (1990 U.S. census, block groups, 20,640 rows).
Target: MedHouseVal = median house value in units of $100,000.
Split: 60/20/20 train/validation/test (seed 42) BEFORE any fitting.
Model selection uses 5-fold CV on the training partition and/or the
validation partition. The test partition is evaluated once at the end for the
already-frozen models (reported separately and never used for choices).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import DATA_DIR, SEED, Timer, plt, save_fig, save_json, save_table

df = pd.read_csv(DATA_DIR / "california_housing.csv")
TARGET = "MedHouseVal"
FEATS = [c for c in df.columns if c != TARGET]

# ---------------------------------------------------------------------------
# (a) Partition first; descriptive audit on the full data (no fitting),
#     correlations and outlier plots on the TRAINING partition
# ---------------------------------------------------------------------------
X, y = df[FEATS], df[TARGET]
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, random_state=SEED)
save_table(pd.DataFrame({"partition": ["train", "validation", "test"],
                         "n": [len(y_tr), len(y_val), len(y_test)],
                         "target_mean": [y_tr.mean(), y_val.mean(), y_test.mean()]}),
           "q3_split_sizes")

audit = []
for c in FEATS + [TARGET]:
    s = df[c]
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    audit.append({"variable": c, "missing": int(s.isna().sum()), "mean": s.mean(),
                  "std": s.std(), "min": s.min(), "median": s.median(), "max": s.max(),
                  "skew": s.skew(),
                  "outliers_%(3IQR)": 100 * ((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).mean()})
audit = pd.DataFrame(audit)
save_table(audit, "q3_audit", float_fmt="%.3f")
n_capped = int((df[TARGET] >= 5.0).sum())
n_dup = int(df.duplicated().sum())
save_table(pd.DataFrame({"quantity": ["rows", "duplicate rows", "target values >= 5.0 (censored at 5.00001)",
                                      "HouseAge == 52 (top-coded)"],
                         "value": [len(df), n_dup, n_capped, int((df.HouseAge == 52).sum())]}),
           "q3_audit_summary")

corr = X_tr.assign(**{TARGET: y_tr}).corr()
save_table(corr.reset_index().rename(columns={"index": "var"}), "q3_correlation", float_fmt="%.2f")
pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(FEATS) for b in FEATS[i + 1:]]
pairs = pd.DataFrame(pairs, columns=["feature_1", "feature_2", "pearson_r"])
pairs = pairs.reindex(pairs.pearson_r.abs().sort_values(ascending=False).index).head(6)
save_table(pairs, "q3_high_corr_pairs", float_fmt="%.3f")

fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
ax[0].hist(y_tr, bins=60, color="#4C72B0")
ax[0].set(title="Target distribution (train)", xlabel="MedHouseVal ($100k)", ylabel="count")
im = ax[1].imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
ax[1].set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
ax[1].set_yticks(range(len(corr)), corr.columns, fontsize=7)
ax[1].grid(False)
ax[1].set_title("Pearson correlation (train)")
fig.colorbar(im, ax=ax[1], fraction=0.046)
ax[2].boxplot([StandardScaler().fit_transform(X_tr)[:, i] for i in range(len(FEATS))],
              tick_labels=FEATS, showfliers=True, flierprops={"markersize": 1})
ax[2].tick_params(axis="x", rotation=90, labelsize=7)
ax[2].set_title("Standardised features (outliers)")
save_fig(fig, "q3_audit")

# ---------------------------------------------------------------------------
# (b)+(d) Models; Ridge/Lasso alpha tuned by 5-fold CV on train
# ---------------------------------------------------------------------------
cv = KFold(5, shuffle=True, random_state=SEED)


def lin(est):
    """Linear model with StandardScaler inside the pipeline (scaling fitted on training rows only)."""
    return Pipeline([("scale", StandardScaler()), ("reg", est)])


alphas_ridge = np.logspace(-3, 3.5, 27)
alphas_lasso = np.logspace(-4, 0, 25)
ridge_gs = GridSearchCV(lin(Ridge()), {"reg__alpha": alphas_ridge}, cv=cv,
                        scoring="neg_root_mean_squared_error", n_jobs=-1).fit(X_tr, y_tr)
lasso_gs = GridSearchCV(lin(Lasso(max_iter=50000)), {"reg__alpha": alphas_lasso}, cv=cv,
                        scoring="neg_root_mean_squared_error", n_jobs=-1).fit(X_tr, y_tr)
tree_gs = GridSearchCV(DecisionTreeRegressor(random_state=SEED),
                       {"max_depth": [4, 6, 8, 10, 12, 15], "min_samples_leaf": [1, 5, 20, 50]},
                       cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(X_tr, y_tr)
rf_gs = GridSearchCV(RandomForestRegressor(random_state=SEED, n_estimators=200, n_jobs=-1),
                     {"max_features": [0.33, 0.5, 1.0], "min_samples_leaf": [1, 3]},
                     cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1).fit(X_tr, y_tr)
poly_gs = GridSearchCV(Pipeline([("poly", PolynomialFeatures(include_bias=False)),
                                 ("scale", StandardScaler()), ("reg", Ridge())]),
                       {"poly__degree": [2, 3], "reg__alpha": [0.1, 1, 10, 100]},
                       cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(X_tr, y_tr)

models = {
    "Dummy (mean)": DummyRegressor(strategy="mean"),
    "OLS": lin(LinearRegression()),
    "Ridge": ridge_gs.best_estimator_,
    "Lasso": lasso_gs.best_estimator_,
    "Poly+Ridge": poly_gs.best_estimator_,
    "DecisionTree": tree_gs.best_estimator_,
    "RandomForest": rf_gs.best_estimator_,
}
best_cfg = {"Ridge": ridge_gs.best_params_, "Lasso": lasso_gs.best_params_,
            "Poly+Ridge": poly_gs.best_params_, "DecisionTree": tree_gs.best_params_,
            "RandomForest": rf_gs.best_params_}
save_json(best_cfg, "q3_best_params")
print(best_cfg)


def metrics(y_true, p):
    """MAE, RMSE and R^2 (target units: $100,000)."""
    return {"MAE": mean_absolute_error(y_true, p),
            "RMSE": np.sqrt(mean_squared_error(y_true, p)),
            "R2": r2_score(y_true, p)}


rows, val_preds = [], {}
for name, m in models.items():
    with Timer() as t:
        m.fit(X_tr, y_tr)
    ptr, pv = m.predict(X_tr), m.predict(X_val)
    val_preds[name] = pv
    mt, mv = metrics(y_tr, ptr), metrics(y_val, pv)
    rows.append({"model": name, "train_RMSE": mt["RMSE"], "train_R2": mt["R2"],
                 "val_MAE": mv["MAE"], "val_RMSE": mv["RMSE"], "val_R2": mv["R2"],
                 "val_MAE_$": mv["MAE"] * 100_000, "val_RMSE_$": mv["RMSE"] * 100_000,
                 "fit_s": t.elapsed})
res = pd.DataFrame(rows)
save_table(res, "q3_validation_metrics", float_fmt="%.4f")
print(res.to_string())

# CV curves for alpha + coefficient paths ------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
ax[0].semilogx(alphas_ridge, -ridge_gs.cv_results_["mean_test_score"], marker=".", label="Ridge")
ax[0].semilogx(alphas_lasso, -lasso_gs.cv_results_["mean_test_score"], marker=".", label="Lasso")
ax[0].set(xlabel="alpha", ylabel="5-fold CV RMSE ($100k)", title="Regularisation strength (CV on train)")
ax[0].legend()
Xs = StandardScaler().fit_transform(X_tr)
coef_r = np.array([Ridge(alpha=a).fit(Xs, y_tr).coef_ for a in alphas_ridge])
coef_l = np.array([Lasso(alpha=a, max_iter=50000).fit(Xs, y_tr).coef_ for a in alphas_lasso])
for j, f in enumerate(FEATS):
    ax[1].semilogx(alphas_ridge, coef_r[:, j], label=f)
    ax[2].semilogx(alphas_lasso, coef_l[:, j], label=f)
ax[1].axvline(ridge_gs.best_params_["reg__alpha"], color="k", ls="--", lw=0.8)
ax[2].axvline(lasso_gs.best_params_["reg__alpha"], color="k", ls="--", lw=0.8)
ax[1].set(title="Ridge coefficient path (standardised X)", xlabel="alpha", ylabel="coefficient")
ax[2].set(title="Lasso coefficient path", xlabel="alpha")
ax[2].legend(fontsize=6, ncol=2)
save_fig(fig, "q3_regularisation")

coef_tab = pd.DataFrame({
    "feature": FEATS,
    "OLS": models["OLS"].named_steps["reg"].coef_,
    "Ridge": models["Ridge"].named_steps["reg"].coef_,
    "Lasso": models["Lasso"].named_steps["reg"].coef_,
    "Lasso(alpha=0.05)": Lasso(alpha=0.05, max_iter=50000).fit(Xs, y_tr).coef_,
    "Lasso(alpha=0.2)": Lasso(alpha=0.2, max_iter=50000).fit(Xs, y_tr).coef_,
})
save_table(coef_tab, "q3_coefficients", float_fmt="%.4f")

# Correlated predictors: bootstrap instability of AveRooms/AveBedrms coefficients
rng = np.random.default_rng(SEED)
boot = {"OLS": [], "Ridge(alpha=100)": [], "Lasso(alpha=0.01)": []}
idx_r, idx_b = FEATS.index("AveRooms"), FEATS.index("AveBedrms")
for b in range(200):
    i = rng.integers(0, len(y_tr), len(y_tr))
    Xb, yb = Xs[i], y_tr.values[i]
    for k, est in [("OLS", LinearRegression()), ("Ridge(alpha=100)", Ridge(alpha=100)),
                   ("Lasso(alpha=0.01)", Lasso(alpha=0.01, max_iter=50000))]:
        c = est.fit(Xb, yb).coef_
        boot[k].append((c[idx_r], c[idx_b]))
inst = []
for k, v in boot.items():
    v = np.array(v)
    inst.append({"estimator": k, "AveRooms_mean": v[:, 0].mean(), "AveRooms_sd": v[:, 0].std(),
                 "AveBedrms_mean": v[:, 1].mean(), "AveBedrms_sd": v[:, 1].std(),
                 "corr_of_coefs": np.corrcoef(v[:, 0], v[:, 1])[0, 1]})
save_table(pd.DataFrame(inst), "q3_correlated_coef_bootstrap", float_fmt="%.4f")

# ---------------------------------------------------------------------------
# (c) Complexity curves and learning curve
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
depths = list(range(1, 21))
tr_e, va_e = [], []
for d in depths:
    m = DecisionTreeRegressor(max_depth=d, random_state=SEED).fit(X_tr, y_tr)
    tr_e.append(np.sqrt(mean_squared_error(y_tr, m.predict(X_tr))))
    va_e.append(np.sqrt(mean_squared_error(y_val, m.predict(X_val))))
ax[0].plot(depths, tr_e, marker="o", label="train")
ax[0].plot(depths, va_e, marker="o", label="validation")
ax[0].set(xlabel="max_depth", ylabel="RMSE ($100k)", title="Decision tree: complexity curve")
ax[0].legend()
cx = pd.DataFrame({"max_depth": depths, "train_RMSE": tr_e, "val_RMSE": va_e})
save_table(cx, "q3_tree_depth_curve")

degs = [1, 2, 3, 4]
tr_p, va_p = [], []
for d in degs:
    m = Pipeline([("poly", PolynomialFeatures(d, include_bias=False)), ("scale", StandardScaler()),
                  ("reg", LinearRegression())]).fit(X_tr, y_tr)
    tr_p.append(np.sqrt(mean_squared_error(y_tr, m.predict(X_tr))))
    va_p.append(np.sqrt(mean_squared_error(y_val, m.predict(X_val))))
ax[1].plot(degs, tr_p, marker="o", label="train")
ax[1].plot(degs, va_p, marker="o", label="validation")
ax[1].set_yscale("log")
ax[1].set(xlabel="polynomial degree (OLS, no reg.)", ylabel="RMSE (log scale)",
          title="Polynomial OLS: complexity curve")
ax[1].legend()
save_table(pd.DataFrame({"degree": degs, "train_RMSE": tr_p, "val_RMSE": va_p}), "q3_poly_curve")

sizes, tr_s, va_s = learning_curve(
    RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1,
                          **{k: v for k, v in rf_gs.best_params_.items()}),
    X_tr, y_tr, train_sizes=np.linspace(0.1, 1.0, 6), cv=cv,
    scoring="neg_root_mean_squared_error", n_jobs=1)
sizes2, tr_s2, va_s2 = learning_curve(lin(LinearRegression()), X_tr, y_tr,
                                      train_sizes=np.linspace(0.1, 1.0, 6), cv=cv,
                                      scoring="neg_root_mean_squared_error")
ax[2].plot(sizes, -tr_s.mean(1), "o-", c="C0", label="RF train")
ax[2].plot(sizes, -va_s.mean(1), "o--", c="C0", label="RF CV")
ax[2].plot(sizes2, -tr_s2.mean(1), "s-", c="C3", label="OLS train")
ax[2].plot(sizes2, -va_s2.mean(1), "s--", c="C3", label="OLS CV")
ax[2].set(xlabel="training examples", ylabel="RMSE ($100k)", title="Learning curves (5-fold CV)")
ax[2].legend(fontsize=7)
save_fig(fig, "q3_complexity")

# ---------------------------------------------------------------------------
# (e) Diagnostics for the best validation model + linear reference
# ---------------------------------------------------------------------------
best_name = res.loc[res.val_RMSE.idxmin(), "model"]
fig, ax = plt.subplots(2, 2, figsize=(9, 7))
for r, name in enumerate([best_name, "Ridge"]):
    pv = val_preds[name]
    ax[r, 0].scatter(y_val, pv, s=3, alpha=0.3)
    ax[r, 0].plot([0, 5.2], [0, 5.2], "k--", lw=0.8)
    ax[r, 0].set(xlabel="actual ($100k)", ylabel="predicted", title=f"{name}: predicted vs actual (val)")
    ax[r, 1].scatter(pv, y_val - pv, s=3, alpha=0.3)
    ax[r, 1].axhline(0, color="k", lw=0.8)
    ax[r, 1].set(xlabel="predicted ($100k)", ylabel="residual (actual - pred)",
                 title=f"{name}: residuals vs predicted (val)")
save_fig(fig, "q3_residuals")

resid = y_val - val_preds[best_name]
big = X_val.assign(actual=y_val, predicted=val_preds[best_name], residual=resid)
big = big.reindex(resid.abs().sort_values(ascending=False).index).head(8)
save_table(big.reset_index().rename(columns={"index": "row_id"}), "q3_large_residuals", float_fmt="%.3f")
# residual summary by segment
rs = pd.DataFrame({
    "segment": ["actual >= 5.0 (censored)", "actual < 5.0", "AveOccup > 6", "Population > 5000",
                "all validation"],
    "n": [int((y_val >= 5).sum()), int((y_val < 5).sum()), int((X_val.AveOccup > 6).sum()),
          int((X_val.Population > 5000).sum()), len(y_val)],
    "mean_residual": [resid[y_val >= 5].mean(), resid[y_val < 5].mean(),
                      resid[X_val.AveOccup > 6].mean(), resid[X_val.Population > 5000].mean(),
                      resid.mean()],
    "MAE": [resid[y_val >= 5].abs().mean(), resid[y_val < 5].abs().mean(),
            resid[X_val.AveOccup > 6].abs().mean(), resid[X_val.Population > 5000].abs().mean(),
            resid.abs().mean()],
})
save_table(rs, "q3_residual_segments")
print(big.to_string())
print(rs.to_string())

# Diagnostic (validation only, not part of the frozen test comparison):
# does clipping the extreme feature values fix the polynomial model?
# Clip limits are the 1st/99th percentiles of the TRAINING rows (Winsorizer.fit).
class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip every column to the [lower, upper] quantiles learned on the training data."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_, self.hi_ = np.quantile(X, self.lower, axis=0), np.quantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


poly_clip_gs = GridSearchCV(Pipeline([("clip", Winsorizer()), ("poly", PolynomialFeatures(include_bias=False)),
                                      ("scale", StandardScaler()), ("reg", Ridge())]),
                            {"poly__degree": [2, 3], "reg__alpha": [0.1, 1, 10, 100]},
                            cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(X_tr, y_tr)
clip_rows = []
for name, m in [("Poly+Ridge (no clipping)", models["Poly+Ridge"]),
                ("Poly+Ridge (features clipped to train 1-99%)", poly_clip_gs.best_estimator_)]:
    clip_rows.append({"model": name, "train_RMSE": metrics(y_tr, m.predict(X_tr))["RMSE"],
                      **{f"val_{k}": v for k, v in metrics(y_val, m.predict(X_val)).items()}})
clip_df = pd.DataFrame(clip_rows)
clip_df["selected_params"] = [str(poly_gs.best_params_), str(poly_clip_gs.best_params_)]
save_table(clip_df, "q3_poly_clipped")
print(clip_df.to_string())

# Final single evaluation on the test partition of the frozen models
test_rows = []
for name, m in models.items():
    test_rows.append({"model": name, **metrics(y_test, m.predict(X_test))})
save_table(pd.DataFrame(test_rows), "q3_test_metrics")
print(pd.DataFrame(test_rows).to_string())
