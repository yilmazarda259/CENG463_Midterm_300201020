"""Question 4 - Decision trees, bagging and boosting (Adult task).

Same protocol as Question 2: fit on TRAIN, select on VALIDATION Macro-F1.
"""
import itertools

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import export_text, plot_tree

from common import NUM_COLS, CAT_COLS, SEED, TAB_DIR, Timer, load_json, plt, save_fig, save_json, save_table, split_adult
from models import build

X_train, X_val, X_test, y_train, y_val, y_test = split_adult()
del X_test, y_test  # never used in Q4


def score(m, X, y):
    """Macro-F1 and accuracy of a fitted model on (X, y)."""
    p = m.predict(X)
    return f1_score(y, p, average="macro"), accuracy_score(y, p)


def run_grid(name, grid):
    """Fit every grid configuration on train and score it on train and validation."""
    rows = []
    for vals in itertools.product(*grid.values()):
        params = dict(zip(grid, vals))
        m = build(name, params)
        with Timer() as t:
            m.fit(X_train, y_train)
        tr_f1, tr_acc = score(m, X_train, y_train)
        va_f1, va_acc = score(m, X_val, y_val)
        rows.append({"model": name, **params, "train_macro_f1": tr_f1, "val_macro_f1": va_f1,
                     "val_accuracy": va_acc, "fit_s": t.elapsed})
    df = pd.DataFrame(rows)
    print(name, "best:", df.loc[df.val_macro_f1.idxmax()].to_dict())
    return df


# ---------------------------------------------------------------------------
# (b) Single decision tree
# ---------------------------------------------------------------------------
dt_grid = {"criterion": ["gini", "entropy", "log_loss"],
           "max_depth": [3, 5, 8, 12, 20, None],
           "min_samples_leaf": [1, 5, 20, 50],
           "ccp_alpha": [0.0, 1e-4, 5e-4, 2e-3],
           "class_weight": [None, "balanced"]}
dt = run_grid("DecisionTree", dt_grid)
save_table(dt, "q4_dt_grid")
crit = dt.groupby("criterion")[["val_macro_f1"]].agg(["max", "mean"]).reset_index()
crit.columns = ["criterion", "best_val_macro_f1", "mean_val_macro_f1_over_grid"]
save_table(crit, "q4_dt_criterion")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
sub = dt[(dt.min_samples_leaf == 1) & (dt.ccp_alpha == 0) & (dt.class_weight.isna())].copy()
sub["depth"] = sub.max_depth.fillna(30)
for c, d in sub.groupby("criterion"):
    ax[0].plot(d.depth, d.val_macro_f1, "o-", label=f"{c} val")
d = sub[sub.criterion == "gini"]
ax[0].plot(d.depth, d.train_macro_f1, "k--", label="gini train")
ax[0].set(xlabel="max_depth (30 = None)", ylabel="Macro-F1", title="Tree depth (leaf=1, ccp=0)")
ax[0].legend(fontsize=7)
sub = dt[(dt.criterion == "gini") & (dt.max_depth.isna()) & (dt.class_weight.isna())]
for a, d in sub.groupby("ccp_alpha"):
    ax[1].plot(d.min_samples_leaf, d.val_macro_f1, "o-", label=f"ccp_alpha={a}")
ax[1].set(xscale="log", xlabel="min_samples_leaf", title="Unlimited depth: leaf size x pruning (gini)")
ax[1].legend(fontsize=7)
save_fig(fig, "q4_dt_tuning")

best_dt = dt.loc[dt.val_macro_f1.idxmax(), list(dt_grid)].to_dict()
best_dt = {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in best_dt.items()}
if best_dt["max_depth"] is not None:
    best_dt["max_depth"] = int(best_dt["max_depth"])
best_dt["min_samples_leaf"] = int(best_dt["min_samples_leaf"])

# small, interpretable tree for visualisation (depth 3)
small = build("DecisionTree", {"max_depth": 3, "criterion": "gini"}).fit(X_train, y_train)
fn = small.named_steps["pre"].get_feature_names_out()
fn = [f.replace("num__", "").replace("cat__", "") for f in fn]
fig, ax = plt.subplots(figsize=(14, 5.5))
plot_tree(small.named_steps["clf"], feature_names=fn, class_names=["<=50K", ">50K"], filled=True,
          proportion=True, rounded=True, fontsize=7, ax=ax, impurity=True)
save_fig(fig, "q4_small_tree")
(TAB_DIR / "q4_small_tree_rules.txt").write_text(
    export_text(small.named_steps["clf"], feature_names=fn, show_weights=True))
small_f1, small_acc = score(small, X_val, y_val)
print("small tree val", small_f1, small_acc)

# ---------------------------------------------------------------------------
# (c) Random forest
# ---------------------------------------------------------------------------
rf_grid = {"n_estimators": [25, 50, 100, 200, 400],
           "max_depth": [8, 16, None],
           "max_features": ["sqrt", 0.3, 0.6, None],
           "min_samples_leaf": [1, 3]}
rf = run_grid("RandomForest", rf_grid)
save_table(rf, "q4_rf_grid")
best_rf = rf.loc[rf.val_macro_f1.idxmax(), list(rf_grid)].to_dict()
best_rf = {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in best_rf.items()}
for k in ("n_estimators", "min_samples_leaf"):
    best_rf[k] = int(best_rf[k])
if best_rf["max_depth"] is not None:
    best_rf["max_depth"] = int(best_rf["max_depth"])

fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
s = rf[(rf.max_features == "sqrt") & (rf.min_samples_leaf == 1)].copy()
s["md"] = s.max_depth.fillna(0).astype(int).astype(str).replace("0", "None")
for md, d in s.groupby("md"):
    ax[0].plot(d.n_estimators, d.val_macro_f1, "o-", label=f"depth {md} val")
    ax[0].plot(d.n_estimators, d.train_macro_f1, "x:", label=f"depth {md} train")
ax[0].set(xscale="log", xlabel="n_estimators", ylabel="Macro-F1", title="RF: trees x depth (max_features=sqrt)")
ax[0].legend(fontsize=6)
s = rf[(rf.n_estimators == 200) & (rf.min_samples_leaf == 1)].copy()
s["mf"] = s.max_features.map(lambda v: "None" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
s["md"] = s.max_depth.fillna(0).astype(int).astype(str).replace("0", "None")
for md, d in s.groupby("md"):
    ax[1].plot(d.mf, d.val_macro_f1, "o-", label=f"depth {md} val")
    ax[1].plot(d.mf, d.train_macro_f1, "x:", label=f"depth {md} train")
ax[1].set(xlabel="max_features", title="RF: max_features (200 trees)")
ax[1].legend(fontsize=6)

# tree correlation & variance vs max_features (depth None, 100 trees)
corr_rows = []
for mf in ["sqrt", 0.3, 0.6, None]:
    m = build("RandomForest", {"n_estimators": 100, "max_features": mf}).fit(X_train, y_train)
    Xv = m.named_steps["pre"].transform(X_val)
    P = np.array([t.predict_proba(Xv)[:, 1] for t in m.named_steps["clf"].estimators_])
    C = np.corrcoef(P)
    iu = np.triu_indices_from(C, 1)
    tree_f1 = [f1_score(y_val, (p >= 0.5).astype(int), average="macro") for p in P]
    corr_rows.append({"max_features": str(mf), "mean_pairwise_tree_corr": np.nanmean(C[iu]),
                      "mean_single_tree_val_f1": np.mean(tree_f1),
                      "sd_single_tree_val_f1": np.std(tree_f1),
                      "forest_val_f1": score(m, X_val, y_val)[0]})
corr_df = pd.DataFrame(corr_rows)
save_table(corr_df, "q4_rf_tree_correlation")
ax[2].plot(corr_df.max_features, corr_df.mean_pairwise_tree_corr, "o-", label="mean tree-tree corr")
ax[2].plot(corr_df.max_features, corr_df.mean_single_tree_val_f1, "s-", label="single tree val F1")
ax[2].plot(corr_df.max_features, corr_df.forest_val_f1, "^-", label="forest val F1")
ax[2].set(xlabel="max_features", title="Decorrelation effect (100 trees)")
ax[2].legend(fontsize=7)
save_fig(fig, "q4_rf_study")

# ---------------------------------------------------------------------------
# (d) Boosting
# ---------------------------------------------------------------------------
ada_grid = {"n_estimators": [50, 100, 200, 400], "learning_rate": [0.05, 0.1, 0.5, 1.0],
            "base_depth": [1, 2]}
ada = run_grid("AdaBoost", ada_grid)
save_table(ada, "q4_ada_grid")
gb_grid = {"n_estimators": [50, 100, 200, 400], "learning_rate": [0.03, 0.1, 0.3],
           "max_depth": [2, 3, 5], "subsample": [1.0, 0.8]}
gb = run_grid("GradientBoosting", gb_grid)
save_table(gb, "q4_gb_grid")


def best_of(df, grid, ints=("n_estimators", "base_depth", "max_depth")):
    """Parameters of the best validation Macro-F1 row, with integer parameters cast back to int."""
    b = df.loc[df.val_macro_f1.idxmax(), list(grid)].to_dict()
    return {k: (int(v) if k in ints else float(v)) for k, v in b.items()}


best_ada = best_of(ada, ada_grid)
best_gb = best_of(gb, gb_grid)

# staged curves: performance vs number of estimators for several learning rates
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
stage_rows = []
for lr in [0.05, 0.1, 0.5, 1.0]:
    m = build("AdaBoost", {"n_estimators": 600, "learning_rate": lr,
                           "base_depth": best_ada["base_depth"]}).fit(X_train, y_train)
    Xt, Xv = m.named_steps["pre"].transform(X_train), m.named_steps["pre"].transform(X_val)
    tr = [f1_score(y_train, p, average="macro") for p in m.named_steps["clf"].staged_predict(Xt)]
    va = [f1_score(y_val, p, average="macro") for p in m.named_steps["clf"].staged_predict(Xv)]
    ax[0].plot(range(1, len(va) + 1), va, label=f"lr={lr} val")
    ax[0].plot(range(1, len(tr) + 1), tr, ":", lw=0.8, label=f"lr={lr} train")
    stage_rows.append({"model": "AdaBoost", "learning_rate": lr, "best_stage": int(np.argmax(va) + 1),
                       "best_val_f1": max(va), "val_f1_at_600": va[-1], "train_f1_at_600": tr[-1]})
ax[0].set(xlabel="n_estimators", ylabel="Macro-F1", title=f"AdaBoost (depth-{best_ada['base_depth']} stumps)")
ax[0].legend(fontsize=6, ncol=2)
for lr in [0.03, 0.1, 0.3, 1.0]:
    m = build("GradientBoosting", {"n_estimators": 600, "learning_rate": lr,
                                   "max_depth": best_gb["max_depth"],
                                   "subsample": best_gb["subsample"]}).fit(X_train, y_train)
    Xt, Xv = m.named_steps["pre"].transform(X_train), m.named_steps["pre"].transform(X_val)
    tr = [f1_score(y_train, p, average="macro") for p in m.named_steps["clf"].staged_predict(Xt)]
    va = [f1_score(y_val, p, average="macro") for p in m.named_steps["clf"].staged_predict(Xv)]
    ax[1].plot(range(1, len(va) + 1), va, label=f"lr={lr} val")
    ax[1].plot(range(1, len(tr) + 1), tr, ":", lw=0.8, label=f"lr={lr} train")
    stage_rows.append({"model": "GradientBoosting", "learning_rate": lr, "best_stage": int(np.argmax(va) + 1),
                       "best_val_f1": max(va), "val_f1_at_600": va[-1], "train_f1_at_600": tr[-1]})
ax[1].set(xlabel="n_estimators", title=f"Gradient Boosting (max_depth={best_gb['max_depth']})")
ax[1].legend(fontsize=6, ncol=2)
save_fig(fig, "q4_boosting_staged")
save_table(pd.DataFrame(stage_rows), "q4_boosting_staged")

# ---------------------------------------------------------------------------
# (a)+(e) Final comparison incl. strongest non-tree model from Q2
# ---------------------------------------------------------------------------
q2 = load_json("q2_final_candidate")
finals = {"DecisionTree": best_dt, "RandomForest": best_rf, "AdaBoost": best_ada,
          "GradientBoosting": best_gb, q2["best_q2_model"]: q2["params"]}
save_json(finals, "q4_best_params")
comp, fitted = [], {}
for name, params in finals.items():
    m = build(name, params)
    with Timer() as t:
        m.fit(X_train, y_train)
    with Timer() as ti:
        p = m.predict(X_val)
    fitted[name] = m
    tr_f1, tr_acc = score(m, X_train, y_train)
    comp.append({"model": name, "params": str(params), "train_macro_f1": tr_f1,
                 "val_macro_f1": f1_score(y_val, p, average="macro"),
                 "val_accuracy": accuracy_score(y_val, p), "train_time_s": t.elapsed,
                 "inference_time_s(3000 rows)": ti.elapsed})
comp = pd.DataFrame(comp)
save_table(comp, "q4_comparison")
print(comp.to_string())

# Feature importance: built-in (impurity, aggregated to original columns) vs
# permutation importance on the VALIDATION partition (original columns).
imp_rows = []
for name in ["DecisionTree", "RandomForest", "GradientBoosting", "AdaBoost"]:
    m = fitted[name]
    names_enc = m.named_steps["pre"].get_feature_names_out()
    fi = m.named_steps["clf"].feature_importances_
    agg = {}
    for n_enc, v in zip(names_enc, fi):
        base = n_enc.split("__", 1)[1]
        orig = next(c for c in NUM_COLS + CAT_COLS if base == c or base.startswith(c + "_"))
        agg[orig] = agg.get(orig, 0) + v
    pi = permutation_importance(m, X_val, y_val, scoring="f1_macro", n_repeats=10,
                                random_state=SEED, n_jobs=-1)
    for j, c in enumerate(X_val.columns):
        imp_rows.append({"model": name, "feature": c, "impurity_importance": agg.get(c, 0.0),
                         "perm_importance_mean": pi.importances_mean[j],
                         "perm_importance_sd": pi.importances_std[j]})
imp = pd.DataFrame(imp_rows)
save_table(imp, "q4_feature_importance")
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
order = imp[imp.model == "RandomForest"].sort_values("perm_importance_mean").feature
for ax, name in zip(axes, ["DecisionTree", "RandomForest", "GradientBoosting", "AdaBoost"]):
    d = imp[imp.model == name].set_index("feature").loc[order]
    yy = np.arange(len(d))
    ax.barh(yy - 0.2, d.impurity_importance / d.impurity_importance.sum(), 0.4, label="impurity (normalised)")
    ax.barh(yy + 0.2, d.perm_importance_mean / max(d.perm_importance_mean.clip(lower=0).sum(), 1e-9), 0.4,
            xerr=d.perm_importance_sd / max(d.perm_importance_mean.clip(lower=0).sum(), 1e-9),
            label="permutation on val (normalised)")
    ax.set_yticks(yy, d.index, fontsize=7)
    ax.set_title(name, fontsize=9)
axes[0].legend(fontsize=6)
save_fig(fig, "q4_feature_importance")
pivot = imp.pivot_table(index="feature", columns="model",
                        values=["impurity_importance", "perm_importance_mean"])
print(pivot.round(4).to_string())
