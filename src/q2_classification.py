"""Question 2 - Classification algorithms and error analysis (Adult task).

Protocol: every candidate is fitted on the TRAIN partition (9,000 rows) and
scored on the VALIDATION partition (3,000 rows); selection metric = Macro-F1.
The test partition is not touched here.
"""
import ast
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score,
                             precision_recall_curve, roc_auc_score, roc_curve)

from common import (Timer, plt, save_fig, save_json,
                    save_table, split_adult)
from models import build, oversample

X_train, X_val, X_test, y_train, y_val, y_test = split_adult()
del X_test, y_test  # never used in Q2


def evaluate(model, X=X_val, y=y_val):
    """Return validation metrics, hard predictions and P(>50K) for a fitted model."""
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {"accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"),
            "roc_auc": roc_auc_score(y, proba) if len(np.unique(proba)) > 1 else 0.5,
            "pr_auc": average_precision_score(y, proba)}, pred, proba


# ---------------------------------------------------------------------------
# (a)+(b) Hyper-parameter grids
# ---------------------------------------------------------------------------
GRIDS = {
    "LogReg": {"C": [0.001, 0.01, 0.1, 1, 10, 100],
               "class_weight": [None, "balanced"],
               "representation": ["standard", "log1p"]},
    "GaussianNB": {"var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1, 0.3, 0.6, 1.0, 2.0],
                   "representation": ["standard", "log1p"]},
    "CategoricalNB": {"alpha": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0],
                      "n_bins": [5, 10, 20, 30]},
    "kNN": {"n_neighbors": [1, 3, 5, 11, 21, 31, 51, 75],
            "weights": ["uniform", "distance"],
            "p": [1, 2],
            "representation": ["standard", "log1p"]},
}

rows = []
for name, grid in GRIDS.items():
    keys = list(grid)
    for vals in itertools.product(*grid.values()):
        params = dict(zip(keys, vals))
        m = build(name, params)
        with Timer() as t:
            m.fit(X_train, y_train)
        met, _, _ = evaluate(m)
        tr_f1 = f1_score(y_train, m.predict(X_train), average="macro")
        rows.append({"model": name, "params": str(params), **met,
                     "train_macro_f1": tr_f1, "fit_s": t.elapsed})
        print(name, params, round(met["macro_f1"], 4))
grid_df = pd.DataFrame(rows)
save_table(grid_df, "q2_grid_results_all")

best = {}
for name in GRIDS:
    g = grid_df[grid_df.model == name]
    r = g.loc[g.macro_f1.idxmax()]
    best[name] = ast.literal_eval(r.params)  # params were stored as str(dict)
# Naive Bayes: one family, two representations -> keep the better variant
nb_best_name = max(["GaussianNB", "CategoricalNB"],
                   key=lambda n: grid_df[grid_df.model == n].macro_f1.max())
best_params = {"Dummy": {}, "LogReg": best["LogReg"], nb_best_name: best[nb_best_name],
               "kNN": best["kNN"]}
# also keep the other NB variant for reporting
best_params_all = {**best_params, **{k: best[k] for k in ["GaussianNB", "CategoricalNB"]}}
save_json({"best_params": best_params, "nb_variant": nb_best_name,
           "all_best": best_params_all}, "q2_best_params")

# Tuning curves -------------------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(13, 3))
g = grid_df[grid_df.model == "LogReg"].copy()
g["C"] = g.params.map(lambda s: ast.literal_eval(s)["C"])
g["cfg"] = g.params.map(lambda s: f"cw={ast.literal_eval(s)['class_weight']}, {ast.literal_eval(s)['representation']}")
for cfg, d in g.groupby("cfg"):
    axes[0].semilogx(d.C, d.macro_f1, marker="o", label=cfg)
axes[0].set(title="Logistic Regression", xlabel="C (inverse reg. strength)", ylabel="val Macro-F1")
axes[0].legend(fontsize=6)
g = grid_df[grid_df.model == "GaussianNB"].copy()
g["vs"] = g.params.map(lambda s: ast.literal_eval(s)["var_smoothing"])
g["rep"] = g.params.map(lambda s: ast.literal_eval(s)["representation"])
for rep, d in g.groupby("rep"):
    axes[1].semilogx(d.vs, d.macro_f1, marker="o", label=rep)
axes[1].set(title="Gaussian NB (one-hot + scaled)", xlabel="var_smoothing")
axes[1].legend(fontsize=6)
g = grid_df[grid_df.model == "CategoricalNB"].copy()
g["alpha"] = g.params.map(lambda s: ast.literal_eval(s)["alpha"])
g["bins"] = g.params.map(lambda s: ast.literal_eval(s)["n_bins"])
for b, d in g.groupby("bins"):
    axes[2].semilogx(d.alpha, d.macro_f1, marker="o", label=f"{b} bins")
axes[2].set(title="Categorical NB (binned)", xlabel="alpha (Laplace smoothing)")
axes[2].legend(fontsize=6)
g = grid_df[grid_df.model == "kNN"].copy()
for key in ["n_neighbors", "weights", "p", "representation"]:
    g[key] = g.params.map(lambda s, k=key: ast.literal_eval(s)[k])
for (w, p_), d in g[g.representation == "standard"].groupby(["weights", "p"]):
    axes[3].plot(d.n_neighbors, d.macro_f1, marker="o", label=f"{w}, p={p_}")
axes[3].set(title="k-NN (standard repr.)", xlabel="k")
axes[3].legend(fontsize=6)
save_fig(fig, "q2_tuning_curves")

# ---------------------------------------------------------------------------
# (c) Finalised candidates: full metric set on validation
# ---------------------------------------------------------------------------
final_rows, perclass_rows, preds, probas, fitted = [], [], {}, {}, {}
for name, params in best_params_all.items():
    m = build(name, params)
    with Timer() as t:
        m.fit(X_train, y_train)
    with Timer() as ti:
        met, pred, proba = evaluate(m)
    fitted[name], preds[name], probas[name] = m, pred, proba
    final_rows.append({"model": name, "params": str(params), **met,
                       "fit_s": t.elapsed, "predict_s": ti.elapsed})
    rep = classification_report(y_val, pred, output_dict=True, zero_division=0)
    for cls, lab in [("0", "<=50K"), ("1", ">50K")]:
        perclass_rows.append({"model": name, "class": lab,
                              "precision": rep[cls]["precision"], "recall": rep[cls]["recall"],
                              "f1": rep[cls]["f1-score"], "support": rep[cls]["support"]})
final_df = pd.DataFrame(final_rows)
save_table(final_df, "q2_validation_metrics")
save_table(pd.DataFrame(perclass_rows), "q2_per_class_metrics")
print(final_df.to_string())

names = list(best_params_all)
fig, axes = plt.subplots(1, len(names), figsize=(3 * len(names), 2.8))
for ax, n in zip(axes, names):
    cm = confusion_matrix(y_val, preds[n])
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["<=50K", ">50K"])
    ax.set_yticks([0, 1], ["<=50K", ">50K"])
    ax.set_title(n, fontsize=9)
    ax.set_xlabel("predicted")
    ax.grid(False)
axes[0].set_ylabel("true")
save_fig(fig, "q2_confusion_matrices")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for n in names:
    if n == "Dummy":
        continue
    fpr, tpr, _ = roc_curve(y_val, probas[n])
    pr, rc, _ = precision_recall_curve(y_val, probas[n])
    ax[0].plot(fpr, tpr, label=f"{n} (AUC={roc_auc_score(y_val, probas[n]):.3f})")
    ax[1].plot(rc, pr, label=f"{n} (AP={average_precision_score(y_val, probas[n]):.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
ax[1].axhline(y_val.mean(), color="k", ls="--", lw=0.8, label="prevalence")
ax[0].set(xlabel="FPR", ylabel="TPR", title="ROC (validation)")
ax[1].set(xlabel="Recall (>50K)", ylabel="Precision", title="Precision-Recall (validation)")
ax[0].legend(fontsize=7)
ax[1].legend(fontsize=7)
save_fig(fig, "q2_roc_pr")

# Threshold analysis on validation: best Q2 model and Logistic Regression.
# k-NN (k=31) only outputs multiples of 1/31, so its curve is a step function;
# LogReg gives continuous scores and shows the real effect of moving the threshold.
# This is an analysis only: the frozen Q5 candidates keep the default 0.5.
best_model = final_df[final_df.model != "Dummy"].sort_values("macro_f1").iloc[-1].model
ths = np.linspace(0.05, 0.95, 91)
fig, ax = plt.subplots(figsize=(4.5, 3))
thr_rows = []
for name in dict.fromkeys([best_model, "LogReg"]):
    f1s = [f1_score(y_val, (probas[name] >= t).astype(int), average="macro") for t in ths]
    ax.plot(ths, f1s, label=name)
    b = int(np.argmax(f1s))
    for label, t in [("default 0.5", 0.5), ("best on validation", ths[b])]:
        p = (probas[name] >= t).astype(int)
        thr_rows.append({"model": name, "threshold": label, "value": round(float(t), 2),
                         "macro_f1": f1_score(y_val, p, average="macro"),
                         "recall_>50K": recall_score(y_val, p), "precision_>50K": precision_score(y_val, p)})
    if name == best_model:
        save_table(pd.DataFrame({"threshold": ths, "macro_f1": f1s}).iloc[::10], "q2_threshold_curve")
ax.axvline(0.5, color="k", ls="--", lw=0.8)
ax.set(xlabel="decision threshold on P(>50K)", ylabel="val Macro-F1", title="Threshold sensitivity (validation)")
ax.legend(fontsize=7)
save_fig(fig, "q2_threshold")
save_table(pd.DataFrame(thr_rows), "q2_threshold_summary")

# ---------------------------------------------------------------------------
# (d) Class imbalance: controlled interventions (train-only)
# ---------------------------------------------------------------------------
imb_rows = []
for name in ["LogReg", "kNN", nb_best_name]:
    base = {k: v for k, v in best_params_all[name].items() if k != "class_weight"}
    variants = [("none", base, False)]
    if name == "LogReg":
        variants.append(("class_weight=balanced", {**base, "class_weight": "balanced"}, False))
    variants.append(("random oversampling (train only)", base, True))
    for label, params, ros in variants:
        if name == "LogReg" and label == "none":
            params = {**base, "class_weight": None}
        m = build(name, params)
        if ros:
            Xr, yr = oversample(X_train, y_train)
            m.fit(Xr, yr)
        else:
            m.fit(X_train, y_train)
        pred = m.predict(X_val)
        cm = confusion_matrix(y_val, pred)
        rep = classification_report(y_val, pred, output_dict=True, zero_division=0)
        imb_rows.append({"model": name, "intervention": label,
                         "accuracy": accuracy_score(y_val, pred),
                         "macro_f1": f1_score(y_val, pred, average="macro"),
                         "recall_<=50K": rep["0"]["recall"], "recall_>50K": rep["1"]["recall"],
                         "precision_>50K": rep["1"]["precision"],
                         "FN(>50K missed)": int(cm[1, 0]), "FP": int(cm[0, 1])})
imb_df = pd.DataFrame(imb_rows)
save_table(imb_df, "q2_imbalance")
print(imb_df.to_string())

# ---------------------------------------------------------------------------
# (e) Error analysis of the finalised candidate on VALIDATION examples
# ---------------------------------------------------------------------------
m = fitted[best_model]
val = X_val.copy()
val["true"] = y_val.values
val["pred"] = preds[best_model]
val["p_>50K"] = probas[best_model]
val["error"] = np.where((val.true == 1) & (val.pred == 0), "FN",
                        np.where((val.true == 0) & (val.pred == 1), "FP", "ok"))
err = val[val.error != "ok"].copy()
err["confidence"] = np.abs(err["p_>50K"] - 0.5) + 0.5


def tag(r):
    """Rule-based pattern tags for one misclassified validation row (used to group errors)."""
    t = []
    if r.error == "FN":
        if r["marital-status"] != "Married-civ-spouse":
            t.append("not married-civ-spouse")
        if r["capital-gain"] == 0:
            t.append("no capital gain")
        if r["education-num"] <= 9:
            t.append("<= HS education")
    else:
        if r["marital-status"] == "Married-civ-spouse":
            t.append("married-civ-spouse")
        if r["education-num"] >= 13:
            t.append(">= Bachelors")
        if r["capital-gain"] > 0:
            t.append("capital gain > 0")
        if r["hours-per-week"] >= 45:
            t.append("long hours")
    if pd.isna(r["occupation"]):
        t.append("occupation missing")
    return "; ".join(t) or "other"


err["pattern_tags"] = err.apply(tag, axis=1)
sample = pd.concat([err[err.error == "FN"].nlargest(6, "confidence"),
                    err[err.error == "FP"].nlargest(6, "confidence")])
cols = ["error", "p_>50K", "age", "education-num", "marital-status", "occupation",
        "relationship", "sex", "capital-gain", "capital-loss", "hours-per-week",
        "pattern_tags"]
save_table(sample[cols], "q2_error_examples", float_fmt="%.3f")

# segment-level error rates on validation (input characteristics)
seg = pd.DataFrame({
    "married_civ_spouse": val["marital-status"] == "Married-civ-spouse",
    "capital_gain>0": val["capital-gain"] > 0,
    "education>=Bachelors(13)": val["education-num"] >= 13,
    "hours>=45": val["hours-per-week"] >= 45,
    "occupation_missing": val["occupation"].isna(),
    "age<30": val["age"] < 30,
})
seg_rows = []
for c in seg:
    for flag in [True, False]:
        mask = seg[c] == flag
        d = val[mask]
        seg_rows.append({"segment": c, "value": flag, "n": int(mask.sum()),
                         "positive_rate": d.true.mean(),
                         "error_rate": (d.error != "ok").mean(),
                         "FN_rate_among_pos": ((d.error == "FN").sum() / max((d.true == 1).sum(), 1)),
                         "FP_rate_among_neg": ((d.error == "FP").sum() / max((d.true == 0).sum(), 1))})
seg_df = pd.DataFrame(seg_rows)
save_table(seg_df, "q2_error_segments", float_fmt="%.3f")
err_summary = err.groupby("error").agg(n=("error", "size"), mean_conf=("confidence", "mean"))
save_table(err_summary.reset_index(), "q2_error_summary")
tag_counts = err.assign(tag=err.pattern_tags.str.split("; ")).explode("tag") \
    .groupby(["error", "tag"]).size().rename("count").reset_index() \
    .sort_values(["error", "count"], ascending=[True, False])
save_table(tag_counts, "q2_error_tag_counts")
print(seg_df.to_string())
print(err_summary)
print(tag_counts.to_string())
print("best Q2 model:", best_model, best_params_all[best_model])
save_json({"best_q2_model": best_model, "params": best_params_all[best_model]}, "q2_final_candidate")
