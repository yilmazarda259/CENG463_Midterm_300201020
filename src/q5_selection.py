"""Question 5 - Robustness, statistical comparison and model selection.

Steps (a)-(d) use only TRAIN (cross-validation) and VALIDATION data.
The selection rule and all hyper-parameters are frozen (written to
results/models/q5_frozen_protocol.json) BEFORE step (e), which is the single
evaluation on the untouched test partition.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate

from common import (NUM_COLS, CAT_COLS, SEED, Timer, load_json, plt, save_fig, save_json,
                    save_table, split_adult)
from models import build

X_train, X_val, X_test, y_train, y_val, y_test = split_adult()

q2 = load_json("q2_best_params")
q4 = load_json("q4_best_params")
CANDIDATES = {
    "LogReg": q2["all_best"]["LogReg"],
    q2["nb_variant"]: q2["all_best"][q2["nb_variant"]],
    "kNN": q2["all_best"]["kNN"],
    "DecisionTree": q4["DecisionTree"],
    "RandomForest": q4["RandomForest"],
    "AdaBoost": q4["AdaBoost"],
    "GradientBoosting": q4["GradientBoosting"],
}

# ---------------------------------------------------------------------------
# (a) 5-fold stratified CV on the training partition (frozen hyper-parameters)
# ---------------------------------------------------------------------------
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
cv_rows, fold_scores = [], {}
for name, params in CANDIDATES.items():
    r = cross_validate(build(name, params), X_train, y_train, cv=cv,
                       scoring=["f1_macro", "accuracy", "roc_auc"], n_jobs=5)
    fold_scores[name] = r["test_f1_macro"]
    cv_rows.append({"model": name, "cv_macro_f1_mean": r["test_f1_macro"].mean(),
                    "cv_macro_f1_std": r["test_f1_macro"].std(ddof=1),
                    "cv_accuracy_mean": r["test_accuracy"].mean(),
                    "cv_accuracy_std": r["test_accuracy"].std(ddof=1),
                    "cv_roc_auc_mean": r["test_roc_auc"].mean(),
                    "fold_scores": " ".join(f"{s:.3f}" for s in r["test_f1_macro"])})
cv_df = pd.DataFrame(cv_rows)
save_table(cv_df, "q5_cv_scores")
print(cv_df.to_string())
fig, ax = plt.subplots(figsize=(7, 3))
ax.boxplot(list(fold_scores.values()), tick_labels=list(fold_scores))
for i, s in enumerate(fold_scores.values(), 1):
    ax.scatter(np.full(5, i), s, s=8, c="k", zorder=3)
ax.set(ylabel="Macro-F1 (5 folds)", title="5-fold stratified CV on training partition")
ax.tick_params(axis="x", rotation=20, labelsize=7)
save_fig(fig, "q5_cv_boxplot")

# Fit every frozen candidate once on TRAIN; validation predictions + timing
fitted, val_pred, val_proba, timing = {}, {}, {}, {}
for name, params in CANDIDATES.items():
    m = build(name, params)
    with Timer() as t:
        m.fit(X_train, y_train)
    with Timer() as ti:
        val_pred[name] = m.predict(X_val)
    val_proba[name] = m.predict_proba(X_val)[:, 1]
    fitted[name] = m
    timing[name] = (t.elapsed, ti.elapsed)

# ---------------------------------------------------------------------------
# (b) Robustness: identical corruptions of the validation set for all models
# ---------------------------------------------------------------------------
train_std = X_train[NUM_COLS].std()
rng = np.random.default_rng(SEED)
Z = rng.standard_normal((len(X_val), len(NUM_COLS)))       # one fixed noise draw
U = rng.random((len(X_val), len(NUM_COLS) + len(CAT_COLS)))  # one fixed mask draw
severities = [0.0, 0.1, 0.25, 0.5, 1.0]
miss_rates = [0.0, 0.1, 0.2, 0.4]


def noisy(sev):
    """Validation copy with Gaussian noise (sev x training sd) on numeric columns; same draw Z for all models."""
    Xc = X_val.copy()
    Xc[NUM_COLS] = (Xc[NUM_COLS].values + sev * Z * train_std.values).clip(min=0)
    Xc[NUM_COLS] = Xc[NUM_COLS].round()
    return Xc


def masked(rate):
    """Validation copy with values set missing completely at random; same mask U for all models."""
    Xc = X_val.copy()
    cols = NUM_COLS + CAT_COLS
    for j, c in enumerate(cols):
        Xc.loc[U[:, j] < rate, c] = np.nan
    return Xc


rob_rows = []
for sev in severities:
    Xc = noisy(sev)
    for name, m in fitted.items():
        rob_rows.append({"scenario": "gaussian noise (x train sd)", "severity": sev, "model": name,
                         "macro_f1": f1_score(y_val, m.predict(Xc), average="macro")})
for rate in miss_rates:
    Xc = masked(rate)
    for name, m in fitted.items():
        rob_rows.append({"scenario": "MCAR missing rate", "severity": rate, "model": name,
                         "macro_f1": f1_score(y_val, m.predict(Xc), average="macro")})
rob = pd.DataFrame(rob_rows)
rob_wide = rob.pivot_table(index=["scenario", "severity"], columns="model", values="macro_f1").reset_index()
save_table(rob_wide, "q5_robustness")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for k, (sc, d) in enumerate(rob.groupby("scenario", sort=False)):
    for name, dd in d.groupby("model"):
        ax[k].plot(dd.severity, dd.macro_f1, "o-", label=name)
    ax[k].set(xlabel="severity", ylabel="validation Macro-F1", title=sc)
ax[0].legend(fontsize=6)
save_fig(fig, "q5_robustness")
noise = rob[rob.scenario.str.startswith("gaussian")]
clean = noise[noise.severity == 0].set_index("model").macro_f1
robust_score = noise[noise.severity > 0].groupby("model").macro_f1.mean() / clean  # retained share

# ---------------------------------------------------------------------------
# (c) Paired bootstrap CI of Macro-F1 differences on validation predictions
# ---------------------------------------------------------------------------
B = 5000
rng_b = np.random.default_rng(SEED)
yv = y_val.values
boot_idx = rng_b.integers(0, len(yv), (B, len(yv)))


def paired_boot(a, b):
    """Paired bootstrap of Macro-F1(a) - Macro-F1(b) over validation rows (same indices for both models)."""
    pa, pb = val_pred[a], val_pred[b]
    d = np.array([f1_score(yv[i], pa[i], average="macro") - f1_score(yv[i], pb[i], average="macro")
                  for i in boot_idx])
    obs = f1_score(yv, pa, average="macro") - f1_score(yv, pb, average="macro")
    return {"model_A": a, "model_B": b, "observed_diff(A-B)": obs,
            "ci95_low": np.quantile(d, 0.025), "ci95_high": np.quantile(d, 0.975),
            "P(diff<=0)": (d <= 0).mean(), "B": B, "unit": "validation example"}, d


val_f1 = {n: f1_score(yv, p, average="macro") for n, p in val_pred.items()}
ranked = sorted(val_f1, key=val_f1.get, reverse=True)
best_ens = max(["RandomForest", "AdaBoost", "GradientBoosting"], key=val_f1.get)
pairs = [(ranked[0], ranked[1]), (best_ens, "LogReg")]
if (best_ens, "LogReg") == (ranked[0], ranked[1]):
    pairs = pairs[:1]
boot_rows, dists = [], {}
for a, b in pairs:
    r, d = paired_boot(a, b)
    boot_rows.append(r)
    dists[f"{a} - {b}"] = d
boot_df = pd.DataFrame(boot_rows)
save_table(boot_df, "q5_paired_bootstrap")
print(boot_df.to_string())
fig, ax = plt.subplots(figsize=(6, 3))
for k, d in dists.items():
    ax.hist(d, bins=60, alpha=0.5, label=k)
ax.axvline(0, color="k", lw=0.8)
ax.set(xlabel="Macro-F1 difference (bootstrap)", ylabel="count",
       title=f"Paired bootstrap on validation (B={B})")
ax.legend(fontsize=7)
save_fig(fig, "q5_bootstrap")

# ---------------------------------------------------------------------------
# (d) Multi-criteria selection table + weight sensitivity
# ---------------------------------------------------------------------------
# Ordinal judgements (1 = worst, 5 = best) fixed a priori, before test data:
INTERP = {"LogReg": 5, "GaussianNB": 4, "CategoricalNB": 4, "kNN": 2, "DecisionTree": 4,
          "RandomForest": 2, "AdaBoost": 2, "GradientBoosting": 1}
IMPL = {"LogReg": 5, "GaussianNB": 5, "CategoricalNB": 4, "kNN": 4, "DecisionTree": 5,
        "RandomForest": 4, "AdaBoost": 3, "GradientBoosting": 3}
mc = pd.DataFrame({
    "model": list(CANDIDATES),
    "val_macro_f1": [val_f1[n] for n in CANDIDATES],
    "cv_macro_f1": [cv_df.set_index("model").loc[n, "cv_macro_f1_mean"] for n in CANDIDATES],
    "robust_retained": [robust_score[n] for n in CANDIDATES],
    "train_s": [timing[n][0] for n in CANDIDATES],
    "infer_s": [timing[n][1] for n in CANDIDATES],
    "interpretability(1-5)": [INTERP[n] for n in CANDIDATES],
    "implementation(1-5)": [IMPL[n] for n in CANDIDATES],
})


def minmax(s, higher_better=True):
    """Min-max normalise a criterion to [0, 1]; flip it when lower raw values are better."""
    s = s.astype(float)
    r = (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0 + 1
    return r if higher_better else 1 - r


crit = pd.DataFrame({
    "performance": minmax(0.5 * mc.val_macro_f1 + 0.5 * mc.cv_macro_f1),
    "robustness": minmax(mc.robust_retained),
    "interpretability": minmax(mc["interpretability(1-5)"]),
    "cost": minmax(np.log10(mc.train_s + mc.infer_s), higher_better=False),
    "implementation": minmax(mc["implementation(1-5)"]),
})
crit.index = mc.model
W0 = pd.Series({"performance": 0.40, "robustness": 0.20, "interpretability": 0.15,
                "cost": 0.15, "implementation": 0.10})
mc["weighted_score"] = (crit * W0).sum(axis=1).values
mc = mc.sort_values("weighted_score", ascending=False)
save_table(mc, "q5_multicriteria")
save_table(crit.reset_index(), "q5_criteria_normalised", float_fmt="%.3f")
selected = mc.iloc[0].model
print(mc.to_string())

sens = []
for c in W0.index:
    for f in [0.0, 0.5, 1.5, 2.0]:
        w = W0.copy()
        w[c] *= f
        w /= w.sum()
        sc = (crit * w).sum(axis=1)
        sens.append({"varied": c, "factor": f, "winner": sc.idxmax(),
                     "runner_up": sc.sort_values().index[-2], "margin": sc.max() - sc.sort_values().iloc[-2]})
sens = pd.DataFrame(sens)
save_table(sens, "q5_sensitivity_oat", float_fmt="%.3f")
rng_w = np.random.default_rng(SEED)
Wr = rng_w.dirichlet(np.ones(len(W0)) * 2, size=5000)
winners = pd.Series((crit.values @ Wr.T).argmax(0)).map(dict(enumerate(crit.index)))
win_freq = winners.value_counts(normalize=True).rename("share_of_5000_random_weightings")
save_table(win_freq.reset_index().rename(columns={"index": "model"}), "q5_sensitivity_dirichlet",
           float_fmt="%.3f")
# performance-weight sweep
sweep = []
for wp in np.linspace(0, 1, 21):
    rest = W0.drop("performance")
    w = pd.concat([pd.Series({"performance": wp}), rest / rest.sum() * (1 - wp)])
    sc = (crit * w[crit.columns]).sum(axis=1)
    sweep.append({"w_performance": wp, **sc.to_dict()})
sweep = pd.DataFrame(sweep)
fig, ax = plt.subplots(figsize=(6, 3.2))
for n in crit.index:
    ax.plot(sweep.w_performance, sweep[n], label=n)
ax.axvline(W0["performance"], color="k", ls="--", lw=0.8)
ax.set(xlabel="weight on predictive performance (others rescaled)", ylabel="weighted score",
       title="Sensitivity of the multi-criteria score")
ax.legend(fontsize=6)
save_fig(fig, "q5_sensitivity")
print(sens.to_string())
print(win_freq)

# ---------------------------------------------------------------------------
# FREEZE: write protocol before touching the test set
# ---------------------------------------------------------------------------
save_json({"candidates": CANDIDATES, "weights": W0.to_dict(), "selected_model": selected,
           "rule": "highest weighted multi-criteria score; candidates refit on train+validation "
                   "with frozen hyper-parameters; default threshold 0.5"}, "q5_frozen_protocol")

# ---------------------------------------------------------------------------
# (e) ONE final evaluation on the untouched test set
# ---------------------------------------------------------------------------
X_dev = pd.concat([X_train, X_val])
y_dev = pd.concat([y_train, y_val])
test_rows = []
test_pred = {}
for name, params in {"Dummy": {}, **CANDIDATES}.items():
    m = build(name, params).fit(X_dev, y_dev)
    p = m.predict(X_test)
    pr = m.predict_proba(X_test)[:, 1]
    test_pred[name] = p
    rep = classification_report(y_test, p, output_dict=True, zero_division=0)
    test_rows.append({"model": name, "selected": "YES" if name == selected else "",
                      "accuracy": accuracy_score(y_test, p),
                      "macro_f1": f1_score(y_test, p, average="macro"),
                      "roc_auc": roc_auc_score(y_test, pr) if len(np.unique(pr)) > 1 else 0.5,
                      "pr_auc": average_precision_score(y_test, pr),
                      "recall_>50K": rep["1"]["recall"], "precision_>50K": rep["1"]["precision"],
                      "recall_<=50K": rep["0"]["recall"]})
test_df = pd.DataFrame(test_rows)
yt = y_test.values
bi = np.random.default_rng(SEED).integers(0, len(yt), (2000, len(yt)))
sel_boot = [f1_score(yt[i], test_pred[selected][i], average="macro") for i in bi]
test_df["macro_f1_ci95"] = ""
test_df.loc[test_df.model == selected, "macro_f1_ci95"] = \
    f"[{np.quantile(sel_boot, .025):.3f}, {np.quantile(sel_boot, .975):.3f}]"
save_table(test_df, "q5_test_results")
print(test_df.to_string())
