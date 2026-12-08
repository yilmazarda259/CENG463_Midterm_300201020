"""Question 1 - Data preparation, leakage and experimental design.

Outputs (results/tables, results/figures):
  q1_audit_table, q1_dataset_summary, q1_split_sizes, q1_stratification,
  q1_leakage_demo, q1_class_distribution.png, q1_protocol_diagram.png
"""
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import (CAT_COLS, NUM_COLS, POS_LABEL, SEED, TARGET, load_adult_full,
                    load_adult_subsample, make_preprocessor, plt, save_fig,
                    save_table, split_adult)

# ---------------------------------------------------------------------------
# (a) Dataset audit
# ---------------------------------------------------------------------------
full = load_adult_full()
sub = load_adult_subsample()

rows = []
for c in full.columns:
    s = full[c]
    is_num = pd.api.types.is_numeric_dtype(s)
    row = {
        "feature": c,
        "type": "numeric" if is_num else ("target" if c == TARGET else "categorical"),
        "missing": int(s.isna().sum()),
        "missing_%": 100 * s.isna().mean(),
        "n_unique": int(s.nunique()),
        "min": s.min() if is_num else "",
        "median": s.median() if is_num else "",
        "max": s.max() if is_num else "",
    }
    notes = []
    if is_num:
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        out = ((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).mean() * 100
        row["extreme_%(3IQR)"] = out
        if (s == 0).mean() > 0.8:
            notes.append(f"{100*(s==0).mean():.1f}% zeros")
        if c == "capital-gain":
            notes.append(f"{int((s==99999).sum())} rows = 99999 (cap code)")
        if c == "hours-per-week":
            notes.append(f"{int((s==99).sum())} rows = 99 (cap)")
        if c == "age":
            notes.append(f"{int((s==90).sum())} rows = 90 (top-coded)")
        if c == "fnlwgt":
            notes.append("census sampling weight, not a personal attribute")
        if c == "education-num":
            notes.append("1:1 with 'education'")
    else:
        row["extreme_%(3IQR)"] = np.nan
        vc = s.value_counts(normalize=True)
        rare = int((s.value_counts() < 30).sum())
        if rare:
            notes.append(f"{rare} levels with <30 rows")
        notes.append(f"top level {vc.index[0]} = {100*vc.iloc[0]:.1f}%")
        if c == "education":
            notes.append("dropped: redundant with education-num")
        if c in ("relationship",):
            notes.append("overlaps with sex/marital-status (Husband/Wife)")
        if c in ("race", "sex", "native-country"):
            notes.append("sensitive attribute (fairness risk)")
    row["notes"] = "; ".join(notes)
    rows.append(row)
audit = pd.DataFrame(rows)
save_table(audit, "q1_audit_table", float_fmt="%.2f")

n_dup_full = int(full.duplicated().sum())
n_dup_sub = int(sub.duplicated().sum())
conflict = full.drop(columns=TARGET).duplicated(keep=False)
n_conflict_groups = int(full[conflict].groupby(list(full.columns.drop(TARGET)),
                                               dropna=False, observed=True)[TARGET]
                        .nunique().gt(1).sum())
summary = pd.DataFrame({
    "quantity": ["rows (full)", "rows (subsample used)", "features used (num/cat)",
                 "positive class '>50K' (full) %", "positive class (subsample) %",
                 "exact duplicate rows (full)", "exact duplicate rows (subsample)",
                 "duplicate feature vectors with conflicting labels (groups, full)",
                 "rows with >=1 missing value (full) %"],
    "value": [len(full), len(sub), f"{len(NUM_COLS)}/{len(CAT_COLS)}",
              round(100 * (full[TARGET] == POS_LABEL).mean(), 2),
              round(100 * (sub[TARGET] == POS_LABEL).mean(), 2),
              n_dup_full, n_dup_sub, n_conflict_groups,
              round(100 * full.isna().any(axis=1).mean(), 2)],
})
save_table(summary, "q1_dataset_summary")

fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
full[TARGET].value_counts().plot.bar(ax=ax[0], color=["#4C72B0", "#DD8452"])
ax[0].set_title("Class distribution (full, n=48,842)")
ax[0].tick_params(axis="x", rotation=0)
miss = full.isna().mean().mul(100)
miss[miss > 0].plot.barh(ax=ax[1], color="#55A868")
ax[1].set_xlabel("% missing")
ax[1].set_title("Missing values per column")
save_fig(fig, "q1_class_distribution")

# ---------------------------------------------------------------------------
# (b) Partitions + stratified vs random sampling
# ---------------------------------------------------------------------------
X_train, X_val, X_test, y_train, y_val, y_test = split_adult()
sizes = pd.DataFrame({
    "partition": ["train", "validation", "test", "total"],
    "n": [len(y_train), len(y_val), len(y_test), len(y_train) + len(y_val) + len(y_test)],
    "positive_%": [100 * y_train.mean(), 100 * y_val.mean(), 100 * y_test.mean(),
                   100 * pd.concat([y_train, y_val, y_test]).mean()],
})
save_table(sizes, "q1_split_sizes", float_fmt="%.3f")

y_all = (sub[TARGET] == POS_LABEL).astype(int).values
p_all = y_all.mean()


def deviation_study(y, n_rep=500, test_size=0.2):
    """Max class-share deviation (pp) of the two parts of repeated 80/20 splits, stratified vs random."""
    out = {"stratified": [], "random": []}
    idx = np.arange(len(y))
    for r in range(n_rep):
        for mode in out:
            strat = y if mode == "stratified" else None
            tr, te = train_test_split(idx, test_size=test_size, stratify=strat,
                                      random_state=r)
            dev = max(abs(y[tr].mean() - y.mean()), abs(y[te].mean() - y.mean()))
            out[mode].append(100 * dev)
    return out


strat_rows = []
rng = np.random.default_rng(SEED)
for label, n in [("full subsample", len(y_all)), ("small sample", 300), ("tiny sample", 60)]:
    yy = y_all if n == len(y_all) else y_all[rng.choice(len(y_all), n, replace=False)]
    res = deviation_study(yy)
    for mode, devs in res.items():
        devs = np.array(devs)
        strat_rows.append({"setting": f"{label} (n={n})", "sampling": mode,
                           "mean_abs_dev_pp": devs.mean(), "p95_abs_dev_pp": np.quantile(devs, 0.95),
                           "max_abs_dev_pp": devs.max()})
strat_df = pd.DataFrame(strat_rows)
save_table(strat_df, "q1_stratification", float_fmt="%.3f")

fig, ax = plt.subplots(figsize=(5, 2.8))
for i, mode in enumerate(["random", "stratified"]):
    d = strat_df[strat_df.sampling == mode]
    ax.bar(np.arange(len(d)) + i * 0.38, d.mean_abs_dev_pp, width=0.38, label=mode)
ax.set_xticks(np.arange(3) + 0.19)
ax.set_xticklabels(strat_df.setting.unique(), fontsize=8)
ax.set_ylabel("mean |class-share deviation| (pp)")
ax.set_title("Stratified vs random split (500 seeds, 80/20)")
ax.legend()
save_fig(fig, "q1_stratification")

# ---------------------------------------------------------------------------
# (c) Leakage-safe preprocessing: show the fitted pipeline on the training set
# ---------------------------------------------------------------------------
pre = make_preprocessor()
Xt = pre.fit_transform(X_train)
unseen = {c: sorted(set(X_val[c].dropna()) - set(X_train[c].dropna())) for c in CAT_COLS}
pre_info = pd.DataFrame({
    "item": ["encoded feature dimension (fit on train)",
             "unknown categories in validation (handled by infrequent/ignore)",
             "train median imputation value: none needed for numeric (no NaN)",
             "categorical NaN -> explicit 'Missing' level"],
    "value": [Xt.shape[1], str({k: v for k, v in unseen.items() if v}) or "none",
              int(X_train[NUM_COLS].isna().sum().sum()),
              int(X_train[CAT_COLS].isna().sum().sum())],
})
save_table(pre_info, "q1_preprocessing_info")

# ---------------------------------------------------------------------------
# (d) Controlled leakage demonstration  (INVALID procedures are labelled)
# ---------------------------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
Xtr = X_train.reset_index(drop=True)
ytr = y_train.reset_index(drop=True)
leak_rows = []


def cv_scores(scenario, model, X, y):
    """5-fold CV on the training partition; adds one row to the leakage table."""
    r = cross_validate(model, X, y, cv=cv, scoring=["f1_macro", "roc_auc"], n_jobs=-1)
    leak_rows.append({"scenario": scenario,
                      "cv_macro_f1_mean": r["test_f1_macro"].mean(),
                      "cv_macro_f1_std": r["test_f1_macro"].std(),
                      "cv_roc_auc_mean": r["test_roc_auc"].mean(),
                      "cv_roc_auc_std": r["test_roc_auc"].std()})


# Scenario A: feature selection on all rows with 2000 pure-noise features.
# The real signal is removed on purpose (only noise is available), so an honest
# procedure can only reach chance level (ROC-AUC ~ 0.5).
rng = np.random.default_rng(SEED)
noise = rng.normal(size=(len(ytr), 2000))
valid_A = Pipeline([("scale", StandardScaler()),
                    ("select", SelectKBest(f_classif, k=20)),
                    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])
cv_scores("A: 2000 noise-only features, top-20 selection inside CV (VALID)", valid_A, noise, ytr)
sel_all = SelectKBest(f_classif, k=20).fit(StandardScaler().fit_transform(noise), ytr)
noise_sel = noise[:, sel_all.get_support()]
invalid_A = Pipeline([("scale", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])
cv_scores("A: 2000 noise-only features, top-20 selection on ALL rows (INVALID)", invalid_A, noise_sel, ytr)

# Scenario B: imputation/scaling/one-hot encoding fitted on all rows (real features).
valid_B = Pipeline([("pre", make_preprocessor()), ("clf", LogisticRegression(max_iter=2000))])
cv_scores("B: real features, preprocessing inside CV (VALID)", valid_B, Xtr, ytr)
Xpre_all = make_preprocessor().fit_transform(Xtr)
cv_scores("B: real features, imputation/scaling/encoding on ALL rows (INVALID)",
          LogisticRegression(max_iter=2000), Xpre_all, ytr)

# Scenario C: target-derived feature = mean target of a fine-grained group
# computed on ALL rows, including the row itself (target encoding leakage).
grp_cols = ["occupation", "education-num", "sex", "marital-status"]
age_bin = pd.cut(Xtr["age"], [0, 25, 35, 45, 55, 65, 100]).astype(str)
key = Xtr[grp_cols].astype(object).fillna("NA").astype(str).agg("|".join, axis=1) + "|" + age_bin + "|" + \
    (Xtr["hours-per-week"] // 10).astype(str)
te_all = ytr.groupby(key).transform("mean")
X_leak = Xtr.copy()
X_leak["te_leaky"] = te_all.values


def pre_with(extra):
    """Same preprocessing as common.make_preprocessor, plus extra numeric columns."""
    return ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]),
         NUM_COLS + extra),
        ("cat", Pipeline([("i", SimpleImputer(strategy="constant", fill_value="Missing")),
                          ("o", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                              min_frequency=10, sparse_output=False))]),
         CAT_COLS)])


invalid_C = Pipeline([("pre", pre_with(["te_leaky"])), ("clf", LogisticRegression(max_iter=2000))])
cv_scores("C: target-encoded group mean computed on ALL rows (INVALID)", invalid_C, X_leak, ytr)

# valid counterpart: encoding learned inside each training fold only
fold_scores, fold_auc = [], []
for tr_i, va_i in cv.split(Xtr, ytr):
    k_tr, k_va = key.iloc[tr_i], key.iloc[va_i]
    means = ytr.iloc[tr_i].groupby(k_tr).mean()
    prior = ytr.iloc[tr_i].mean()
    Xa, Xb = Xtr.iloc[tr_i].copy(), Xtr.iloc[va_i].copy()
    # out-of-fold encoding for the training rows themselves (inner 5-fold)
    te_tr = pd.Series(np.nan, index=Xa.index)
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for a, b in inner.split(Xa, ytr.iloc[tr_i]):
        mm = ytr.iloc[tr_i].iloc[a].groupby(k_tr.iloc[a]).mean()
        te_tr.iloc[b] = k_tr.iloc[b].map(mm).fillna(prior).values
    Xa["te_leaky"] = te_tr.values
    Xb["te_leaky"] = k_va.map(means).fillna(prior).values
    mdl = Pipeline([("pre", pre_with(["te_leaky"])), ("clf", LogisticRegression(max_iter=2000))])
    mdl.fit(Xa, ytr.iloc[tr_i])
    fold_scores.append(f1_score(ytr.iloc[va_i], mdl.predict(Xb), average="macro"))
    fold_auc.append(roc_auc_score(ytr.iloc[va_i], mdl.predict_proba(Xb)[:, 1]))
leak_rows.append({"scenario": "C: same group target encoding learned in training fold only (VALID)",
                  "cv_macro_f1_mean": np.mean(fold_scores), "cv_macro_f1_std": np.std(fold_scores),
                  "cv_roc_auc_mean": np.mean(fold_auc), "cv_roc_auc_std": np.std(fold_auc)})
leak_df = pd.DataFrame(leak_rows)
save_table(leak_df, "q1_leakage_demo")

fig, ax = plt.subplots(figsize=(7, 3))
colors = ["#C44E52" if "INVALID" in s else "#4C72B0" for s in leak_df.scenario]
ax.barh(range(len(leak_df)), leak_df.cv_macro_f1_mean, xerr=leak_df.cv_macro_f1_std, color=colors)
ax.set_yticks(range(len(leak_df)))
ax.set_yticklabels([s.replace(" (", "\n(") for s in leak_df.scenario], fontsize=6.5)
ax.invert_yaxis()
ax.set_xlabel("5-fold CV Macro-F1 on training partition (mean ± sd)")
ax.set_title("Controlled leakage demonstration (red = deliberately INVALID)")
save_fig(fig, "q1_leakage_demo")

# ---------------------------------------------------------------------------
# (e) Experimental protocol diagram
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.5, 7.2))
ax.set_xlim(0, 12)
ax.set_ylim(0, 10.4)
ax.axis("off")
ax.grid(False)


def box(x, y, w, h, text, dashed=False, bold_first=False):
    """Draw one black-and-white box of the protocol diagram (dashed = test data)."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc="white", ec="black", lw=1.1, ls="--" if dashed else "-"))
    lines = text.split("\n")
    if bold_first:
        ax.text(x + w / 2, y + h - 0.32, lines[0], ha="center", va="center", fontsize=8.5,
                fontweight="bold")
        ax.text(x + w / 2, y + (h - 0.45) / 2, "\n".join(lines[1:]), ha="center", va="center",
                fontsize=7.8, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, linespacing=1.35)


def arrow(x1, y1, x2, y2, dashed=False):
    """Draw one black arrow of the protocol diagram."""
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color="black", mutation_scale=11,
                                linestyle="--" if dashed else "-"))


# 1) data
box(0.3, 9.0, 3.4, 1.1, "Adult / Census Income\n48,842 rows, 14 features", bold_first=True)
box(4.3, 9.0, 3.4, 1.1, "Stratified subsample\nn = 15,000 (seed 42)", bold_first=True)
box(8.3, 9.0, 3.4, 1.1, "Stratified 60/20/20 split\nseed 42, before any fitting", bold_first=True)
arrow(3.75, 9.55, 4.25, 9.55)
arrow(7.75, 9.55, 8.25, 9.55)
# 2) partitions (bus from the split box)
ax.plot([10.0, 10.0], [8.95, 8.55], color="black", lw=1.0)
ax.plot([2.0, 10.0], [8.55, 8.55], color="black", lw=1.0)
for xc in (2.0, 6.0, 10.0):
    arrow(xc, 8.55, xc, 8.05, dashed=(xc == 10.0))
box(0.3, 6.9, 3.4, 1.1, "Training set\n9,000 rows", bold_first=True)
box(4.3, 6.9, 3.4, 1.1, "Validation set\n3,000 rows", bold_first=True)
box(8.3, 6.9, 3.4, 1.1, "Test set\n3,000 rows, locked", dashed=True, bold_first=True)
# 3) development (train + validation only)
box(0.3, 3.9, 3.4, 2.4, "Fit on training rows only\nimpute, scale, one-hot\n(min_frequency = 10,\nunknown -> infrequent), model\n\n5-fold stratified CV inside\nthe training set (Q1d, Q5a)",
    bold_first=True)
box(4.3, 3.9, 3.4, 2.4, "Model selection\ngrids scored on validation\n(Q2, Q4), metric: Macro-F1\n\nvalidation-only analyses:\nerrors, permutation importance,\nrobustness, paired bootstrap",
    bold_first=True)
arrow(2.0, 6.85, 2.0, 6.35)
arrow(6.0, 6.85, 6.0, 6.35)
arrow(3.75, 5.1, 4.25, 5.1)
ax.text(4.0, 5.3, "fitted\nmodels", ha="center", va="bottom", fontsize=6.5)
box(8.3, 3.9, 3.4, 2.4, "Not used during\ndevelopment\n\nno tuning, no threshold\nchoice, no feature selection\non test data", dashed=True)
arrow(10.0, 6.85, 10.0, 6.35, dashed=True)
# 4) freeze and final evaluation
box(0.3, 1.0, 7.4, 2.2, "Freeze (Q5d)\nhyper-parameters, weights and selection rule\nsaved to q5_frozen_protocol.json\nrefit all candidates on train + validation (12,000 rows)",
    bold_first=True)
box(8.3, 1.0, 3.4, 2.2, "Final evaluation (Q5e)\nonce, on the test set\nreport metrics,\nno changes afterwards", dashed=True,
    bold_first=True)
arrow(6.0, 3.85, 6.0, 3.25)
arrow(2.0, 3.85, 2.0, 3.25)
arrow(7.75, 2.1, 8.25, 2.1)
arrow(10.0, 3.85, 10.0, 3.25, dashed=True)
ax.plot([8.3, 8.9], [0.45, 0.45], color="black", lw=1.0, ls="--")
ax.text(9.0, 0.45, "test data (used once)", va="center", fontsize=7)
ax.plot([4.7, 5.3], [0.45, 0.45], color="black", lw=1.0)
ax.text(5.4, 0.45, "development data", va="center", fontsize=7)
save_fig(fig, "q1_protocol_diagram")

print(audit.to_string())
print(summary.to_string())
print(sizes.to_string())
print(strat_df.to_string())
print(pre_info.to_string())
print(leak_df.to_string())
